"""Blind visual review, dev-only selection, paired statistics and final report.

Run from the root of the project. "baseline-review" works on the stage 1 archive alone.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from src.plan_experiments import experiment_configs

OUT = Path("results/stage2")
BASE = "ip_const_0.6"
CONTROL = "control_only"
VISUAL_SEED = 42
STYLE = ["palette", "brush", "light"]
NOTES = ["retained", "appeared"]
METRICS = ["edge_f1", "dino_cosine", "style"]
DEV = [c["experiment"] for c in experiment_configs({})]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


@lru_cache(maxsize=1024)
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flagged(row):
    return str(row.get("nsfw_flagged", "false")).lower() in {"true", "1", "yes"}


def test_configs():
    picked = load(OUT / "selection.json")
    choices = [picked["lora"], picked["ip_adapter"]]
    if (
        any(v not in DEV for v in choices)
        or not choices[0].startswith("lora_")
        or not choices[1].startswith("ip_")
    ):
        raise ValueError("Некорректный выбор двух семейств в selection.json.")
    return list(dict.fromkeys([CONTROL, BASE, *choices[::-1]]))


def get_rows(split, configs, baseline_archive=False):
    cfg = load("configs/baseline.json")
    photos = [p for p in load(cfg["photos_manifest"])["images"] if p["split"] == split]
    if baseline_archive:
        archived = Path("outputs") / BASE
        rows = []
        for r in read_csv(archived / "metrics.csv"):
            if r["split"] != split:
                continue
            ident = f"{int(r['photo_id']):012d}_s{r['seed']}"
            rec = load(archived / (ident + ".json"))
            if digest(rec["output_path"]) != rec["image_sha256"]:
                raise ValueError("Изменено изображение baseline: " + ident)
            rows.append(
                dict(
                    r,
                    config=BASE,
                    image_path=rec["output_path"],
                    source_path=rec["source_path"],
                    reference_path=cfg["style_reference"],
                )
            )
    else:
        rows = [
            r
            for r in read_csv(OUT / "generations.csv")
            if r["split"] == split and r["config"] in configs
        ]
    actual = {(r["config"], int(r["photo_id"]), int(r["seed"])) for r in rows}
    expected = {(c, p["id"], int(s)) for c in configs for p in photos for s in cfg["seeds"]}
    if not expected or actual != expected or len(rows) != len(actual):
        raise ValueError(
            f"{split}: требуются полные парные результаты, получено {len(rows)} строк, "
            f"ожидается {len(expected)}. Отсутствуют {len(expected - actual)}, лишние {len(actual - expected)}."
        )
    sources = {p["id"]: p for p in photos}
    for r in rows:
        meta = load(Path(r["image_path"]).with_suffix(".json"))
        if (
            int(meta["photo_id"]) != int(r["photo_id"])
            or int(meta["seed"]) != int(r["seed"])
            or Path(meta["experiment"]).name != r["config"]
            or meta["split"] != r["split"]
            or flagged(meta) != flagged(r)
        ):
            raise ValueError("Строка индекса относится к другому результату: " + r["image_path"])
        if digest(r["image_path"]) != meta["image_sha256"]:
            raise ValueError("Изменено изображение после расчёта метрик: " + r["image_path"])
        if digest(r["source_path"]) != sources[int(r["photo_id"])]["sha256"]:
            raise ValueError("Изменена исходная фотография: " + r["source_path"])
        r["photo_id"], r["seed"] = int(r["photo_id"]), int(r["seed"])
        for metric in ("edge_f1", "dino_cosine", "seconds"):
            if r[metric] == "" and flagged(r) and metric != "seconds":
                r[metric] = None
                continue
            value = float(r[metric])
            if not math.isfinite(value) or metric == "seconds" and value < 0:
                raise ValueError(f"Недопустимое значение {metric} для {r['image_path']}")
            r[metric] = value
    return rows


def review_material(rows):
    heldout = sorted(
        p["path"] for p in load("data/style/manifest.json")["images"] if p["split"] == "val"
    )
    if len(heldout) != 5:
        raise ValueError("Требуются пять отложенных картин в манифесте.")
    excluded = {r["photo_id"] for r in rows if r["seed"] == VISUAL_SEED and flagged(r)}
    entries = []
    ref = load("configs/baseline.json")["style_reference"]
    refs_hash = "|".join(digest(x) for x in [ref, *heldout])
    for r in rows:
        if r["seed"] != VISUAL_SEED or r["photo_id"] in excluded:
            continue
        key = "|".join(
            [
                r["split"],
                r["config"],
                str(r["photo_id"]),
                str(VISUAL_SEED),
                digest(r["image_path"]),
                digest(r["source_path"]),
                refs_hash,
            ]
        )
        ident = hashlib.sha256(("style-review-v1|" + key).encode()).hexdigest()[:16]
        entries.append((ident, r))
    if not entries:
        raise ValueError("Нет полных пар изображений для визуальной оценки.")
    return sorted(entries), ref, heldout


def preview_html(rows, out, stem):
    entries, ref, heldout = review_material(rows)
    assets = {}

    def asset(path, size=442):
        k = (str(path), size)
        if k not in assets:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((size, size), Image.Resampling.LANCZOS)
                b = io.BytesIO()
                im.save(b, format="JPEG", quality=89)
            assets[k] = base64.b64encode(b.getvalue()).decode("ascii")
        return list(assets).index(k)

    refs = [asset(p, 330) for p in [ref, *heldout]]
    cards = [[ident, asset(r["source_path"]), asset(r["image_path"])] for ident, r in entries]
    payload = {"assets": list(assets.values()), "refs": refs, "cards": cards, "stem": stem}
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{stem}.html"
    target.write_text(template.replace("/*DATA*/ null", json.dumps(payload)), encoding="utf-8")
    print(
        f"{target} — {len(entries)} оценок при seed {VISUAL_SEED}. Откройте в браузере и выгрузите CSV."
    )


def read_ratings(rows, path):
    entries, _, _ = review_material(rows)
    mapping = dict(entries)
    delivered = read_csv(path)
    if len(delivered) != len(mapping) or {r.get("id") for r in delivered} != set(mapping):
        raise ValueError(
            "Оценки неполны или относятся к другой форме. Совпасть должны все анонимные ID."
        )
    raters = {r.get("rater", "").strip() for r in delivered}
    if len(raters) != 1 or "" in raters:
        raise ValueError("Для этого протокола укажите одного оценщика для всей формы.")
    scores = {}
    for value in delivered:
        row = mapping[value["id"]]
        try:
            rated = {k: int(value[k]) for k in STYLE}
            if not all(1 <= v <= 5 for v in rated.values()):
                raise ValueError
        except (KeyError, ValueError, TypeError) as err:
            raise ValueError("Ожидаются три целые оценки от 1 до 5: " + value["id"]) from err
        if not all((value.get(k) or "").strip() for k in NOTES):
            raise ValueError("Заполните обе заметки об объектах: " + value["id"])
        scores[(row["config"], row["photo_id"])] = {
            **rated,
            "style": mean(rated.values()),
            **{k: value[k].strip() for k in NOTES},
        }
    return scores


def paired_stats(rows, ratings):
    """Match all methods on photo and seed; aggregate to photo before bootstrap."""
    excluded = {(r["photo_id"], r["seed"]) for r in rows if flagged(r)}
    samples = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        photo, seed, config = r["photo_id"], r["seed"], r["config"]
        samples[config]["seconds"][photo].append(r["seconds"])
        if (photo, seed) not in excluded:
            for k in ("edge_f1", "dino_cosine"):
                samples[config][k][photo].append(r[k])
    for (config, photo), rating in ratings.items():
        for k in [*STYLE, "style"]:
            samples[config][k][photo].append(rating[k])
    per_photo = {
        c: {k: {p: mean(v) for p, v in vals.items()} for k, vals in keys.items()}
        for c, keys in samples.items()
    }
    for c, keys in per_photo.items():
        if not all(keys.get(k) for k in METRICS):
            raise ValueError(f"Нет полных наблюдений для оценки {c}")
    return per_photo


def interval(seq):
    data = np.asarray(list(seq), dtype=float)
    rng = np.random.default_rng(2026)
    boot = rng.choice(data, size=(2000, len(data)), replace=True).mean(axis=1)
    return (float(data.mean()), *map(float, np.quantile(boot, [0.025, 0.975])))


def summaries(per_photo):
    output = []
    for cfg, metrics in per_photo.items():
        for k, values in metrics.items():
            ordered = sorted(values)
            center, low, high = interval(values[p] for p in ordered)
            base = per_photo[BASE][k]
            d, dl, dh = interval(values[p] - base[p] for p in ordered)
            output.append(
                dict(
                    config=cfg,
                    metric=k,
                    mean=center,
                    ci_low=low,
                    ci_high=high,
                    n_photos=len(ordered),
                    delta_vs_baseline=d,
                    delta_low=dl,
                    delta_high=dh,
                )
            )
    return output


def choose(per_photo):
    picked, details = {}, []
    for family, prefix in [("ip_adapter", "ip_"), ("lora", "lora_")]:
        cfgs = sorted(c for c in per_photo if c.startswith(prefix))
        values = {c: {k: mean(per_photo[c][k].values()) for k in METRICS} for c in cfgs}
        for c, axes in values.items():
            rank = []
            for k in METRICS:
                others = [values[o][k] for o in cfgs if o != c]
                relative = sum(float(x < axes[k]) + 0.5 * (x == axes[k]) for x in others)
                rank.append(relative / len(others) if others else 1.0)
            axes["rank_score"] = mean(rank)
            details.append(dict(config=c, family=family, **axes))
        picked[family] = min(
            cfgs, key=lambda c: (-values[c]["rank_score"], -values[c]["dino_cosine"], c)
        )
    return picked, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("review", "baseline-review"):
        p = sub.add_parser(name)
        p.add_argument("--split", choices=["dev", "test"], required=True)
    p = sub.add_parser("select")
    p.add_argument("--ratings", required=True)
    p = sub.add_parser("report")
    p.add_argument("--ratings", required=True)
    p.add_argument("--author", default="")
    p.add_argument("--output", type=Path, default=Path("report/stage2_report.pdf"))
    args = parser.parse_args()
    if args.action in {"review", "baseline-review"}:
        archived = args.action == "baseline-review"
        configs = [BASE] if archived else (DEV if args.split == "dev" else test_configs())
        rows = get_rows(args.split, configs, baseline_archive=archived)
        stem = f"{'baseline' if archived else 'review'}_{args.split}"
        preview_html(rows, OUT, stem)
    elif args.action == "select":
        rows = get_rows("dev", DEV)
        ratings = read_ratings(rows, args.ratings)
        per_photo = paired_stats(rows, ratings)
        picked, ranking = choose(per_photo)
        write_csv(OUT / "dev_summary.csv", summaries(per_photo))
        write_csv(OUT / "dev_ranking.csv", ranking)
        if Path(args.ratings).resolve() != (OUT / "ratings_dev.csv").resolve():
            (OUT / "ratings_dev.csv").write_bytes(Path(args.ratings).read_bytes())
        dump(OUT / "selection.json", picked)
        print(picked)
    elif args.action == "report":
        dev = get_rows("dev", DEV)
        dev_rated = read_ratings(dev, OUT / "ratings_dev.csv")
        dev_stats = paired_stats(dev, dev_rated)
        selected, _ = choose(dev_stats)
        if selected != load(OUT / "selection.json"):
            raise ValueError("Выбранные методы не соответствуют зафиксированному отбору на dev.")
        test = get_rows("test", test_configs())
        rated = read_ratings(test, args.ratings)
        test_stats = paired_stats(test, rated)
        dev_summary = summaries(dev_stats)
        test_summary = summaries(test_stats)
        write_csv(OUT / "test_summary.csv", test_summary)
        if Path(args.ratings).resolve() != (OUT / "ratings_test.csv").resolve():
            (OUT / "ratings_test.csv").write_bytes(Path(args.ratings).read_bytes())
        from .report import build_pdf

        build_pdf(args.output, args.author, selected, dev, dev_summary, test, test_summary, rated)


if __name__ == "__main__":
    main()
