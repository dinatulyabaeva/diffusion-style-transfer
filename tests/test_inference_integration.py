"""Exercise real Diffusers callbacks on tiny random CPU models.

These regression checks download no model weights and produce no project images.
They cover both adapter APIs, ControlNet, classifier-free guidance and DDIM.
"""
import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "diffusers", "peft")), "Requires model dependencies")
class InferenceIntegration(unittest.TestCase):
    def test_controlnet_schedules_use_the_weight_of_the_current_step(self):
        import torch
        from diffusers import AutoencoderKL, ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline, UNet2DConditionModel
        from diffusers.models.embeddings import ImageProjection
        from peft import LoraConfig
        from PIL import Image
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        from src.common import adapter_callback, schedule_values

        torch.set_num_threads(1)
        for method in ("control_only", "ip_adapter", "lora"):
            with self.subTest(method=method):
                torch.manual_seed(2026)
                unet = UNet2DConditionModel(
                    sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
                    block_out_channels=(16, 32), norm_num_groups=8, cross_attention_dim=24,
                    attention_head_dim=4, down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                )
                controlnet = ControlNetModel.from_unet(unet, conditioning_embedding_out_channels=(8, 16))
                vae = AutoencoderKL(
                    in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(16, 32),
                    norm_num_groups=8, layers_per_block=1,
                    down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
                    up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
                )
                pipe = StableDiffusionControlNetPipeline(
                    vae=vae, text_encoder=None, tokenizer=None, unet=unet, controlnet=controlnet,
                    scheduler=DDIMScheduler(num_train_timesteps=1000, clip_sample=False, steps_offset=1),
                    safety_checker=None, feature_extractor=None, requires_safety_checker=False,
                )
                pipe.set_progress_bar_config(disable=True)
                extra = {}
                if method == "lora":
                    unet.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=["to_q", "to_k", "to_v", "to_out.0"]), adapter_name="style")
                if method == "ip_adapter":
                    vision = CLIPVisionModelWithProjection(CLIPVisionConfig(
                        image_size=16, patch_size=4, hidden_size=16, intermediate_size=32,
                        num_hidden_layers=1, num_attention_heads=4, projection_dim=16,
                    ))
                    pipe.register_modules(image_encoder=vision)
                    projection = ImageProjection(image_embed_dim=16, cross_attention_dim=24, num_image_text_embeds=4)
                    state = {"image_proj": {k.replace("image_embeds", "proj"): v for k, v in projection.state_dict().items()}, "ip_adapter": {}}
                    key_id = 1
                    for name in unet.attn_processors:
                        if name.endswith("attn1.processor"):
                            continue
                        attention = unet.get_submodule(name.removesuffix(".processor"))
                        hidden_size = attention.to_q.out_features
                        for part in ("k", "v"):
                            state["ip_adapter"][f"{key_id}.to_{part}_ip.weight"] = torch.randn(hidden_size, 24) * 0.02
                        key_id += 2
                    pipe.load_ip_adapter(state, subfolder="", weight_name="synthetic.safetensors")
                    extra["ip_adapter_image"] = Image.new("RGB", (16, 16), (90, 130, 170))

                seen = []
                control_calls = []
                def on_unet(module, inputs):
                    if method == "ip_adapter":
                        processor = next(p for p in unet.attn_processors.values() if hasattr(p, "scale"))
                        seen.append(float(processor.scale[0]))
                    elif method == "lora":
                        layer = next(p for p in unet.modules() if hasattr(p, "scaling") and "style" in p.scaling)
                        seen.append(float(layer.scaling["style"]))
                    else:
                        seen.append(0.0)
                def on_control(module, inputs):
                    control_calls.append(1)
                handles = [unet.register_forward_pre_hook(on_unet), controlnet.register_forward_pre_hook(on_control)]
                initial = torch.randn(1, 4, 8, 8)
                prompt = torch.randn(1, 5, 24)
                outputs = []
                weights = schedule_values(4, 0.6, "linear_up", 0.3)
                setter, callback = adapter_callback(method, weights)
                for _ in range(2):
                    setter(pipe, weights[0])
                    with torch.inference_mode():
                        output = pipe(
                            prompt_embeds=prompt, negative_prompt_embeds=torch.zeros_like(prompt),
                            image=Image.new("RGB", (16, 16)), height=16, width=16,
                            num_inference_steps=4, guidance_scale=7.5, controlnet_conditioning_scale=0.8,
                            latents=initial.clone(), eta=0.0, generator=torch.Generator("cpu").manual_seed(42),
                            callback_on_step_end=callback, callback_on_step_end_tensor_inputs=["latents"],
                            output_type="latent", **extra,
                        ).images
                    outputs.append(output)
                for handle in handles:
                    handle.remove()
                expected = ([0.0] * 4 if method == "control_only" else weights) * 2
                self.assertEqual(len(seen), 8)
                self.assertEqual(len(control_calls), 8)
                for actual, expected_value in zip(seen, expected):
                    self.assertAlmostEqual(actual, expected_value)
                torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
