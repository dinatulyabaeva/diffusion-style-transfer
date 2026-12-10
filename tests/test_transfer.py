"""Offline checks for moving completed LoRA training between runtimes."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from stage2.transfer import export_bundle, import_bundle


def put(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, bytes):
        data = json.dumps(data).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        root = Path(tmp.name)
        self.source, self.target = root / "source", root / "target"
        self.source.mkdir()
        self.target.mkdir()
        self.archive = root / "stage2_transfer.zip"
        os.chdir(self.source)
        self.env = dict(packages={"torch": "2.14.1"}, gpu="Tesla T4", gpu_vram_bytes=15000,
                        cuda="13.0", python="3.13.16", platform="colab")
        self.sample = Path("outputs/stage2/control_only/000000116208_s42.png")
        self.latent = Path("data/latents/116208_s42_512.npy")
        put(self.latent, b"fixed-noise")
        for dataset, img in (("coco", "images/000000116208.png"), ("style", "train/wikiart_000155.png")):
            base = Path("data") / dataset
            row = dict(path=str(base / img), sha256=put(base / img, b"source-image"))
            if dataset == "coco":
                row["edges"] = "data/coco/edges/000000116208.png"
                put(row["edges"], b"canny")
            put(base / "manifest.json", {"images": [row]})
        put("data/style/reference.png", b"reference")
        put("data/style/train/metadata.jsonl", b"{}\n")
        for rank in (4, 16):
            out = Path(f"outputs/lora_r{rank}")
            digest = put(out / "pytorch_lora_weights.safetensors", f"rank={rank}".encode())
            put(out / "train_run.json", dict(status="completed", rank=rank, train_steps=1000,
                                              weights_sha256=digest))
            put(out / "loss.csv", b"step,loss\n1000,0.1\n")
        put(self.sample.parent / "run.json", {"environment": self.env})
        put(self.sample.with_suffix(".json"), dict(image_sha256=put(self.sample, b"result"),
                                                   split="dev", output_path=str(self.sample)))

    def test_resume_zip_on_same_runtime_with_new_kernel(self):
        export_bundle(self.archive)
        os.chdir(self.target)
        import_bundle(self.archive, dict(self.env, platform="new-kernel"))
        self.assertEqual(self.sample.read_bytes(), b"result")
        self.assertEqual(self.latent.read_bytes(), b"fixed-noise")
        self.assertEqual(json.loads((self.sample.parent / "run.json").read_text())["environment"], self.env)

    def test_unpacked_dataset_on_another_gpu_keeps_training_separate_from_old_runs(self):
        export_bundle(self.archive)
        dataset = self.target.parent / "input"
        with ZipFile(self.archive) as archive:
            archive.extractall(dataset / "style-transfer")
        os.chdir(self.target)
        import_bundle(dataset, dict(self.env, gpu="Other GPU"))
        self.assertFalse(list(Path("outputs/stage2").rglob("*.png")))
        self.assertEqual(self.latent.read_bytes(), b"fixed-noise")
        for rank in (4, 16):
            path = Path(f"outputs/lora_r{rank}/pytorch_lora_weights.safetensors")
            self.assertEqual(path.read_bytes(), f"rank={rank}".encode())

    def test_damaged_weights_cannot_be_exported(self):
        put("outputs/lora_r16/pytorch_lora_weights.safetensors", b"corrupt")
        with self.assertRaises((ValueError, RuntimeError)):
            export_bundle(self.archive)
        self.assertFalse(self.archive.exists())

    def test_export_omits_secrets_caches_and_optimizer(self):
        excluded = {".git/config", "data/.cache/wikiart-first-shard.parquet",
                    "outputs/lora_r4/checkpoint.pt", ".env", "private/token.json"}
        for name in excluded:
            put(name, b"private")
        export_bundle(self.archive)
        with ZipFile(self.archive) as archive:
            self.assertIn("transfer_manifest.json", archive.namelist())
            self.assertTrue(excluded.isdisjoint(archive.namelist()))


if __name__ == "__main__":
    unittest.main()
