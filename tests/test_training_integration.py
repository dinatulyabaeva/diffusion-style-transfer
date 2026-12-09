"""CPU regression of real LoRA backpropagation and Diffusers serialization.

Uses tiny random networks and downloads no pretrained weights. This checks API
compatibility and frozen parameters; it provides no trained project results.
"""
import tempfile
import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'diffusers', 'peft')), 'Requires the model dependencies')
class LoraIntegration(unittest.TestCase):
    def test_backward_and_serialization(self):
        import torch
        from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import LoraConfig, get_peft_model_state_dict
        from stage2.train import TARGETS

        torch.set_num_threads(1)
        torch.manual_seed(2026)
        for rank in (4, 16):
            with self.subTest(rank=rank):
                config = dict(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
                              block_out_channels=(16, 32), norm_num_groups=8, cross_attention_dim=24,
                              attention_head_dim=4, down_block_types=('CrossAttnDownBlock2D', 'DownBlock2D'),
                              up_block_types=('UpBlock2D', 'CrossAttnUpBlock2D'))
                unet = UNet2DConditionModel(**config)
                base = {k: v.detach().clone() for k, v in unet.state_dict().items()}
                unet.requires_grad_(False)
                unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights='gaussian',
                                           target_modules=TARGETS, bias='none'))
                unet.enable_gradient_checkpointing()
                frozen = {k: p.detach().clone() for k, p in unet.named_parameters() if not p.requires_grad}
                adapter = {k: p.detach().clone() for k, p in unet.named_parameters() if p.requires_grad}
                self.assertTrue(adapter)
                self.assertTrue(all('.lora_' in k for k in adapter))
                trainable = [p for p in unet.parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW(trainable, lr=1e-3)
                vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                                    block_out_channels=(16, 32), norm_num_groups=8, layers_per_block=1,
                                    down_block_types=('DownEncoderBlock2D', 'DownEncoderBlock2D'),
                                    up_block_types=('UpDecoderBlock2D', 'UpDecoderBlock2D'))
                vae.requires_grad_(False).eval()
                with torch.no_grad():
                    posterior = vae.encode(torch.randn(1, 3, 16, 16)).latent_dist
                    clean = posterior.sample() * vae.config.scaling_factor
                scheduler = DDPMScheduler(num_train_timesteps=1000, clip_sample=False, steps_offset=1)
                noise = torch.randn_like(clean)
                timestep = torch.tensor([500], dtype=torch.long)
                noisy = scheduler.add_noise(clean, noise, timestep)
                embedding = torch.randn(1, 5, 24)
                unet.train()
                loss = torch.nn.functional.mse_loss(unet(noisy, timestep, embedding).sample, noise)
                loss.backward()
                self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in trainable))
                self.assertTrue(all(p.grad is None for p in vae.parameters()))
                optimizer.step()
                for name, param in unet.named_parameters():
                    if name in frozen:
                        self.assertTrue(torch.equal(param, frozen[name]), name)
                        self.assertIsNone(param.grad)
                self.assertTrue(any(not torch.equal(p, adapter[k]) for k, p in unet.named_parameters() if k in adapter))
                unet.eval()
                with torch.no_grad():
                    expected = unet(noisy, timestep, embedding).sample
                with tempfile.TemporaryDirectory() as directory:
                    StableDiffusionPipeline.save_lora_weights(
                        directory,
                        unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
                        safe_serialization=True,
                    )
                    other = UNet2DConditionModel(**config)
                    other.load_state_dict(base)
                    other.eval()
                    pipeline = StableDiffusionPipeline(
                        vae=vae, text_encoder=None, tokenizer=None, unet=other,
                        scheduler=scheduler, safety_checker=None, feature_extractor=None,
                        requires_safety_checker=False,
                    )
                    pipeline.load_lora_weights(directory, adapter_name='style')
                    pipeline.set_adapters(['style'], adapter_weights=[1.0])
                    with torch.no_grad():
                        actual = pipeline.unet(noisy, timestep, embedding).sample
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                    pipeline.set_adapters(['style'], adapter_weights=[0.0])
                    with torch.no_grad():
                        no_style = pipeline.unet(noisy, timestep, embedding).sample
                    self.assertFalse(torch.allclose(actual, no_style))


if __name__ == '__main__':
    unittest.main()
