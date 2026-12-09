"""Run the predeclared comparison using the stored stage-1 inputs.

Each inference process exits before DINO is loaded. Completed PNG/JSON pairs are
verified and reused. Historical stage-1 images retain their own directory. All
formal stage-2 configurations, including IP-Adapter 0.6, use a fresh baseline.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import tempfile
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from src.common import (
    canny_edges, canonical_hash, latent_for, read_json, schedule_values, sha256,
    verify_files, write_json,
)
from src.plan_experiments import experiment_configs

RESULTS = Path("results/stage2")
RUNS = Path("outputs/stage2")
CONFIGS = Path("configs/stage2")
BASELINE_ID = "ip_const_0.6"
BASELINE_SOURCES = (
    Path("reproducibility/stage1/run.json"),
    Path("outputs/ip_const_0.6/run.json"),
)
INDEX_FIELDS = [
    "split", "config", "method", "photo_id", "seed", "image_path", "source_path",
    "reference_path", "edge_f1", "dino_cosine", "seconds", "nsfw_flagged",
]
METRIC_SOURCES = ("src/evaluate.py", "src/metrics.py", "src/common.py")


def require_project_root() -> None:
    if not Path("configs/baseline.json").is_file():
        raise RuntimeError("Run this command from the project directory containing configs/baseline.json")


@contextmanager
def exclusive_run():
    """Prevent two processes from generating or updating the same results."""
    RUNS.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(str(RUNS.resolve()).encode()).hexdigest()
    lock_path = Path(tempfile.gettempdir()) / f"style-experiment-{identity}.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another stage-2 experiment command is still running") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def baseline_run() -> dict:
    for path in BASELINE_SOURCES:
        if path.is_file():
            return read_json(path)
    raise FileNotFoundError("Restore the saved stage-1 run.json with the preparation notebook")


def verify_inputs() -> dict:
    """Verify exact data, prompts, Canny pixels, model revisions and latent files."""
    archived = baseline_run()
    cfg = read_json("configs/baseline.json")
    if cfg != archived["config"]:
        raise ValueError("configs/baseline.json differs from the original run configuration")
    if sha256(cfg["photos_manifest"]) != archived["manifest_sha256"]:
        raise ValueError("The photograph manifest differs from the original run")
    manifest = read_json(cfg["photos_manifest"])
    rows = manifest["images"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate photograph IDs in the manifest")
    if sum(r["split"] == "dev" for r in rows) != 5 or sum(r["split"] == "test" for r in rows) != 20:
        raise ValueError("Expected the original 5 dev and 20 test photographs")
    verify_files(rows)
    edge_hashes = {}
    for row in rows:
        if not row.get("prompt"):
            raise ValueError(f"Missing prompt for photograph {row['id']}")
        with Image.open(row["path"]) as source, Image.open(row["edges"]) as stored:
            actual = canny_edges(source, cfg["canny_low"], cfg["canny_high"], cfg["canny_sigma"])
            if not np.array_equal(actual, np.asarray(stored.convert("L"))):
                raise ValueError(f"The saved Canny map differs from preprocessing: {row['edges']}")
        edge_hashes[row["edges"]] = sha256(row["edges"])
    frozen_edges = Path("reproducibility/stage1/edge_hashes.json")
    if frozen_edges.exists() and edge_hashes != read_json(frozen_edges):
        raise ValueError("Canny file hashes differ from the stage-1 snapshot")
    style = read_json("data/style/manifest.json")
    verify_files(style["images"])
    if sha256(cfg["style_reference"]) != archived["style_reference_sha256"]:
        raise ValueError("The IP-Adapter reference image changed")
    lock = read_json("models.lock.json")
    for name, revision in archived["model_revisions"].items():
        if lock.get(name) != revision:
            raise ValueError(f"The model revision changed: {name}")
    noises = []
    for row in rows:
        for seed in cfg["seeds"]:
            _, path = latent_for(row["id"], seed, cfg["resolution"])
            noises.append({"photo_id": row["id"], "seed": seed, "path": str(path), "sha256": sha256(path)})
    if noises != archived["noise"] or canonical_hash(noises) != archived["all_noise_hash"]:
        raise ValueError("Latent tensors differ from the saved stage-1 tensors")
    verified = {
        "stage1_fingerprint": archived["fingerprint"],
        "photos_manifest_sha256": sha256(cfg["photos_manifest"]),
        "style_manifest_sha256": sha256("data/style/manifest.json"),
        "style_reference_sha256": sha256(cfg["style_reference"]),
        "model_revisions": lock, "all_noise_hash": canonical_hash(noises),
        "edge_hashes": edge_hashes, "n_dev_photos": 5, "n_test_photos": 20,
        "n_train_artworks": sum(row["split"] == "train" for row in style["images"]),
        "n_held_out_artworks": sum(row["split"] == "val" for row in style["images"]),
        "n_noise_tensors": len(noises),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    snapshot = RESULTS / "verified_inputs.json"
    if snapshot.exists() and read_json(snapshot) != verified:
        raise RuntimeError("Input provenance changed after stage-2 preparation. Preserve the existing experiment before creating a new one.")
    write_json(snapshot, verified)
    print("Verified 25 photographs, Canny maps, 75 latent tensors and the style dataset", flush=True)
    return cfg


def prepare_configs(base: dict) -> dict[str, dict]:
    configs = {}
    for config in experiment_configs(base):
        values = schedule_values(config["steps"], config["adapter_scale"], config["schedule"], config["schedule_delta"])
        if not math.isclose(sum(values) / len(values), config["adapter_scale"], abs_tol=1e-12):
            raise ValueError("The discrete mean adapter weight changed")
        config_id = config["experiment"]
        config["experiment"] = f"stage2/{config_id}"
        path = CONFIGS / f"{config_id}.json"
        if path.exists() and read_json(path) != config:
            raise ValueError(f"A generated configuration was edited: {path}")
        write_json(path, config)
        configs[config_id] = config
    return configs


def check_lora(config: dict) -> None:
    if config["method"] != "lora":
        return
    folder = Path(config["lora_path"])
    info = read_json(folder / "train_run.json")
    expected_rank = int(folder.name.rsplit("r", 1)[1])
    if info.get("status") != "completed" or info.get("rank") != expected_rank or info.get("train_steps") != 1000:
        raise ValueError(f"Complete the planned 1,000-step training before comparison: {folder}")
    if sha256(folder / "pytorch_lora_weights.safetensors") != info.get("weights_sha256"):
        raise ValueError(f"Trained LoRA weights were changed: {folder}")


def generated_records(config_id: str, config: dict) -> tuple[dict | None, list[dict]]:
    out = RUNS / config_id
    if not (out / "run.json").exists():
        return None, []
    run = read_json(out / "run.json")
    if run["config"] != config:
        raise ValueError(f"Run parameters changed: {out}")
    if sha256(config["photos_manifest"]) != run["manifest_sha256"]:
        raise ValueError(f"Source manifest changed after generation: {out}")
    if run["model_revisions"] != read_json("models.lock.json"):
        raise ValueError(f"Model versions changed after generation: {out}")
    for filename, digest in run["implementation_sha256"].items():
        if sha256(Path("src") / filename) != digest:
            raise ValueError(f"Inference code changed after generation: src/{filename}")
    for filename, digest in run.get("lora_files", {}).items():
        if sha256(filename) != digest:
            raise ValueError(f"LoRA weights changed after generation: {filename}")
    photos = {row["id"]: row for row in read_json(config["photos_manifest"])["images"]}
    noises = {(row["photo_id"], row["seed"]): row for row in run["noise"]}
    records = []
    for path in sorted(out.glob("*_s*.json")):
        record = read_json(path)
        key = (record["photo_id"], record["seed"])
        if key not in noises or record["fingerprint"] != run["fingerprint"]:
            raise ValueError(f"Foreign image metadata: {path}")
        photo = photos[record["photo_id"]]
        if record["source_path"] != photo["path"] or record["prompt"] != photo["prompt"] or record["split"] != photo["split"]:
            raise ValueError(f"Image conditions differ from the manifest: {path}")
        if record["latent_sha256"] != noises[key]["sha256"]:
            raise ValueError(f"Image used a different initial noise: {path}")
        expected = out / f"{record['photo_id']:012d}_s{record['seed']}.png"
        if Path(record["output_path"]) != expected or path.stem != expected.stem:
            raise ValueError(f"Noncanonical output path: {path}")
        if sha256(expected) != record["image_sha256"]:
            raise ValueError(f"Generated image was changed: {expected}")
        if record["unet_forward_calls"] != config["steps"] or record["controlnet_forward_calls"] != config["steps"]:
            raise ValueError(f"Unexpected number of model calls: {path}")
        records.append(record)
    return run, records


def coverage(config: dict, records: list[dict], split: str) -> bool:
    photos = read_json(config["photos_manifest"])["images"]
    expected = {(row["id"], seed) for row in photos if row["split"] == split for seed in config["seeds"]}
    actual = {(row["photo_id"], row["seed"]) for row in records if row["split"] == split}
    if not actual <= expected:
        raise ValueError("Unexpected image IDs or seeds in the result directory")
    return actual == expected


def metric_provenance(run: dict, records: list[dict]) -> dict:
    return {
        "fingerprint": run["fingerprint"],
        "image_metadata_hash": canonical_hash(records),
        "metric_implementation": {name: sha256(name) for name in METRIC_SOURCES},
    }


def evaluate(config_id: str, config: dict, device: str) -> None:
    run, records = generated_records(config_id, config)
    if not records:
        return
    out = RUNS / config_id
    current = metric_provenance(run, records)
    audit_path = out / "evaluation_audit.json"
    if audit_path.is_file():
        saved = read_json(audit_path)
        if saved.get("inputs") == current and (out / "metrics.csv").exists() and saved.get("metrics_sha256") == sha256(out / "metrics.csv"):
            print(f"Metrics already complete: {config_id}", flush=True)
            return
    subprocess.run([sys.executable, "-m", "src.evaluate", "--run-dir", str(out), "--device", device], check=True)
    summary = read_json(out / "summary.json")
    if summary["metrics_status"] != "EDGE_AND_DINO_COMPUTED":
        raise ValueError(f"DINO is missing from {out}")
    write_json(audit_path, {"inputs": current, "metrics_sha256": sha256(out / "metrics.csv")})


def environments_match(runs: list[dict]) -> None:
    """Kernel version is recorded, while hardware and numerical libraries must agree."""
    compared = ("packages", "gpu", "gpu_vram_bytes", "cuda", "python")
    signatures = {canonical_hash({k: run["environment"][k] for k in compared}) for run in runs}
    if len(signatures) > 1:
        raise ValueError("Stage-2 runs use different GPU/software environments. Repeat comparisons in one environment and preserve the previous run separately.")


def export_index(configs: dict[str, dict]) -> None:
    index = []
    runs = []
    status = {}
    for config_id, config in configs.items():
        run, records = generated_records(config_id, config)
        if run is None:
            status[config_id] = {"dev_complete": False, "test_complete": False, "images": 0, "metrics_complete": False}
            continue
        runs.append(run)
        out = RUNS / config_id
        status[config_id] = {"dev_complete": coverage(config, records, "dev"), "test_complete": coverage(config, records, "test"), "images": len(records), "metrics_complete": False}
        audit_path = out / "evaluation_audit.json"
        if not audit_path.exists():
            continue
        audit = read_json(audit_path)
        if audit.get("inputs") != metric_provenance(run, records) or sha256(out / "metrics.csv") != audit.get("metrics_sha256"):
            continue
        with (out / "metrics.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        metrics = {(int(row["photo_id"]), int(row["seed"])): row for row in rows}
        expected_keys = {(record["photo_id"], record["seed"]) for record in records}
        if len(rows) != len(metrics) or set(metrics) != expected_keys:
            raise ValueError(f"Metric rows do not match the generated images: {out}")
        for record in records:
            measured = metrics[(record["photo_id"], record["seed"])]
            if measured["split"] != record["split"]:
                raise ValueError(f"Metric split mismatch in {out}")
            if not record["nsfw_flagged"]:
                for name in ("edge_f1", "dino_cosine"):
                    if not measured[name] or not math.isfinite(float(measured[name])):
                        raise ValueError(f"Missing {name} in {out}")
            index.append({
                "split": record["split"], "config": config_id, "method": config["method"],
                "photo_id": record["photo_id"], "seed": record["seed"],
                "image_path": record["output_path"], "source_path": record["source_path"],
                "reference_path": config["style_reference"], "edge_f1": measured["edge_f1"],
                "dino_cosine": measured["dino_cosine"], "seconds": record["seconds"],
                "nsfw_flagged": record["nsfw_flagged"],
            })
        status[config_id]["metrics_complete"] = True
    environments_match(runs)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "generations.csv"
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(index)
    tmp.replace(path)
    write_json(RESULTS / "experiment_status.json", status)
    print(f"Saved {path} with {len(index)} measured images", flush=True)


def run_config(config_id: str, config: dict, split: str, device: str) -> None:
    check_lora(config)
    _, records = generated_records(config_id, config)
    if not coverage(config, records, split):
        subprocess.run([
            sys.executable, "-m", "src.run_baseline", "--config", str(CONFIGS / f"{config_id}.json"),
            "--split", split,
        ], check=True)
    evaluate(config_id, config, device)
    _, records = generated_records(config_id, config)
    if not coverage(config, records, split):
        raise RuntimeError(f"The {split} run is incomplete: {config_id}")


def test_ids(configs: dict[str, dict]) -> list[str]:
    selection_path = RESULTS / "selection.json"
    selection = read_json(selection_path)
    finalists = []
    for method in ("ip_adapter", "lora"):
        config_id = selection[method]
        if config_id not in configs or configs[config_id]["method"] != method:
            raise ValueError(f"Invalid {method} selection: {config_id}")
        finalists.append(config_id)
    configs_to_run = list(dict.fromkeys(["control_only", BASELINE_ID, *finalists]))
    frozen = RESULTS / "test_selection.json"
    payload = {"selection_sha256": sha256(selection_path), "configs": configs_to_run}
    if frozen.exists() and read_json(frozen)["configs"] != configs_to_run:
        raise ValueError("Finalists changed after test generation started. Keep the original selection to avoid selecting on test results.")
    for config_id, config in configs.items():
        _, records = generated_records(config_id, config)
        if not coverage(config, records, "dev"):
            raise RuntimeError(f"Finish all development experiments first: {config_id}")
    if not frozen.exists():
        write_json(frozen, payload)
    return configs_to_run


def demo(configs: dict[str, dict], photo_id: int, seed: int, device: str) -> None:
    photos = read_json("data/coco/manifest.json")["images"]
    selected_photo = next((row for row in photos if row["id"] == photo_id), None)
    if selected_photo is None:
        raise ValueError("--photo-id must occur in data/coco/manifest.json")
    if seed not in (17, 42, 123):
        raise ValueError("Use one of the preserved seeds: 17, 42, 123")
    selection_path = RESULTS / "selection.json"
    selection = read_json(selection_path) if selection_path.exists() else {"ip_adapter": BASELINE_ID, "lora": "lora_r4_const_0.8"}
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    details = {"photo_id": photo_id, "seed": seed, "source_path": selected_photo["path"], "reference_path": "data/style/reference.png", "results": []}
    for method in ("ip_adapter", "lora"):
        config_id = selection[method]
        config = deepcopy(configs[config_id])
        if config["method"] != method:
            raise ValueError(f"Invalid demo selection for {method}")
        check_lora(config)
        config["experiment"] = f"stage2_demo/{stamp}/{config_id}"
        config["warmup"] = False
        path = Path("configs/stage2_demo") / stamp / f"{config_id}.json"
        write_json(path, config)
        subprocess.run([sys.executable, "-m", "src.run_baseline", "--config", str(path), "--photo-id", str(photo_id), "--seed", str(seed)], check=True)
        out = Path("outputs") / config["experiment"]
        subprocess.run([sys.executable, "-m", "src.evaluate", "--run-dir", str(out), "--device", device], check=True)
        with (out / "metrics.csv").open(encoding="utf-8", newline="") as handle:
            metric = next(csv.DictReader(handle))
        details["results"].append({"config": config_id, "method": method, "image_path": str(out / f"{photo_id:012d}_s{seed}.png"), "metrics": metric})
    write_json(RESULTS / "demo/latest.json", details)
    print(json.dumps(details, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "dev", "test", "index", "evaluate", "demo"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Device for DINO, generation always uses CUDA")
    parser.add_argument("--config", action="append", dest="config_ids", help="Resume selected configurations; repeat to select several")
    parser.add_argument("--photo-id", type=int, default=106912)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    require_project_root()
    with exclusive_run():
        configs = prepare_configs(verify_inputs())
        if args.command == "verify":
            print(f"Prepared {len(configs)} configurations. Mean weights are preserved by both linear schedules.", flush=True)
            return
        if args.command == "index":
            export_index(configs)
            return
        if args.command == "demo":
            demo(configs, args.photo_id, args.seed, args.device)
            return
        selected = args.config_ids or list(configs)
        if args.command == "test":
            allowed = test_ids(configs)
            selected = args.config_ids or allowed
            if not set(selected) <= set(allowed):
                raise ValueError("Test generation is limited to the frozen finalists, control and baseline")
        if not set(selected) <= set(configs):
            raise ValueError("Unknown configuration ID. See configs/stage2")
        for config_id in selected:
            print(f"\n{args.command}: {config_id}", flush=True)
            if args.command == "evaluate":
                evaluate(config_id, configs[config_id], args.device)
            else:
                run_config(config_id, configs[config_id], args.command, args.device)
            export_index(configs)


if __name__ == "__main__":
    main()
