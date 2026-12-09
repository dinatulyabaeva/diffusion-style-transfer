"""Regression checks for the stage-2 comparison protocol."""
import tempfile
import unittest
from pathlib import Path

from src.common import read_json, schedule_values, write_json
from src.plan_experiments import experiment_configs
from stage2.experiment import coverage, environments_match


class ExperimentChecks(unittest.TestCase):
    def test_predeclared_grid_and_common_conditions(self):
        base = read_json(Path(__file__).resolve().parents[1] / "configs/baseline.json")
        configs = experiment_configs(base)
        self.assertEqual(len(configs), 14)
        self.assertEqual(len({config["experiment"] for config in configs}), 14)
        for config in configs:
            for key in ("photos_manifest", "seeds", "negative_prompt", "controlnet_model", "controlnet_scale", "steps"):
                self.assertEqual(config[key], base[key])
            weights = schedule_values(config["steps"], config["adapter_scale"], config["schedule"], config["schedule_delta"])
            self.assertAlmostEqual(sum(weights) / len(weights), config["adapter_scale"])

    def test_coverage_requires_every_seed_of_each_photo(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photos.json"
            write_json(path, {"images": [{"id": 1, "split": "dev"}, {"id": 2, "split": "test"}]})
            config = {"photos_manifest": str(path), "seeds": [17, 42]}
            rows = [{"photo_id": 1, "seed": 17, "split": "dev"}]
            self.assertFalse(coverage(config, rows, "dev"))
            rows.append({"photo_id": 1, "seed": 42, "split": "dev"})
            self.assertTrue(coverage(config, rows, "dev"))
            self.assertFalse(coverage(config, rows, "test"))
            rows.append({"photo_id": 3, "seed": 42, "split": "dev"})
            with self.assertRaises(ValueError):
                coverage(config, rows, "dev")

    def test_reconnected_host_keeps_comparison_compatible(self):
        env = {"packages": {"torch": "test-version"}, "gpu": "test-gpu", "gpu_vram_bytes": 100, "cuda": "test-cuda", "python": "3.13", "platform": "old-kernel"}
        environments_match([{"environment": env}, {"environment": {**env, "platform": "new-kernel"}}])
        with self.assertRaises(ValueError):
            environments_match([{"environment": env}, {"environment": {**env, "gpu": "another-gpu"}}])


if __name__ == "__main__":
    unittest.main()
