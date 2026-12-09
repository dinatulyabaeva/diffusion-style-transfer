"""Reproduce LoRA adapter resets after a real Accelerate offload cycle on CPU."""
import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "peft", "accelerate")),
    "Requires model dependencies",
)
class OffloadAdapterContextTests(unittest.TestCase):
    def test_adapter_reset_after_warmup_and_repeated_generation(self):
        import torch
        from accelerate import cpu_offload
        from peft import LoraConfig, get_peft_model

        torch.set_num_threads(1)
        for context in (torch.inference_mode, torch.no_grad):
            with self.subTest(context=context.__name__):
                torch.manual_seed(2026)
                model = get_peft_model(
                    torch.nn.Sequential(torch.nn.Linear(4, 4)),
                    LoraConfig(r=2, lora_alpha=2, target_modules=["0"]),
                    adapter_name="style",
                ).eval()
                cpu_offload(model, execution_device=torch.device("cpu"))
                model.set_adapter("style")
                inputs = torch.ones(1, 4)
                with context():
                    first = model(inputs)

                adapter_parameters = [
                    parameter for name, parameter in model.named_parameters()
                    if "lora_" in name
                ]
                self.assertTrue(adapter_parameters)
                self.assertTrue(all(parameter.device.type == "meta" for parameter in adapter_parameters))
                self.assertFalse(first.requires_grad)

                if context is torch.inference_mode:
                    self.assertTrue(all(torch.is_inference(parameter) for parameter in adapter_parameters))
                    with self.assertRaisesRegex(RuntimeError, "Setting requires_grad=True on inference tensor"):
                        model.set_adapter("style")
                else:
                    self.assertFalse(any(torch.is_inference(parameter) for parameter in adapter_parameters))
                    for _ in range(2):
                        model.set_adapter("style")
                        with context():
                            repeated = model(inputs)
                        self.assertFalse(repeated.requires_grad)
                        torch.testing.assert_close(first, repeated, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
