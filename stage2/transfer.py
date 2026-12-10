"""Move a completed pair of LoRAs and a resumable experiment between runtimes.

The export path needs only the Python standard library. No Python code, pickle,
credentials, model cache or optimizer state is taken from the source project.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from zipfile import ZipFile, ZIP_STORED, is_zipfile

MANIFEST = 'transfer_manifest.json'
WEIGHT = 'pytorch_lora_weights.safetensors'
ENV_KEYS = ('packages', 'python', 'gpu', 'gpu_vram_bytes', 'cuda')
RUN = Path('outputs/stage2')
RESULTS = Path('results/stage2')
IMAGE = re.compile(r'\d{12}_s\d+\.(png|json)')
TRAIN_FILES = {WEIGHT, 'train_run.json', 'loss.csv'}
RUN_FILES = {'run.json', 'summary.json', 'metrics.csv', 'evaluation_audit.json', 'visual_review.csv'}
ANALYSIS_FILES = {'generations.csv', 'experiment_status.json', 'verified_inputs.json',
                  'selection.json', 'test_selection.json', 'ratings_dev.csv', 'ratings_test.csv',
                  'dev_summary.csv', 'dev_ranking.csv', 'test_summary.csv',
                  'uploaded_ratings_dev.csv', 'uploaded_ratings_test.csv'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def allowed(name):
    p = PurePosixPath(name)
    if (not name or str(p) != name or p.is_absolute() or '\\' in name
            or any(s.startswith('.') or ':' in s for s in p.parts)):
        return False
    parent = p.parent.as_posix()
    if parent in {'outputs/lora_r4', 'outputs/lora_r16'}:
        return p.name in TRAIN_FILES
    if parent in {'data/style', 'data/coco'}:
        return p.name == 'manifest.json' or name == 'data/style/reference.png'
    if parent in {'data/style/train', 'data/style/val', 'data/coco/images', 'data/coco/edges'}:
        return p.suffix == '.png' or name == 'data/style/train/metadata.jsonl'
    if parent == 'data/latents':
        return p.suffix == '.npy'
    if parent == 'results/stage2':
        return p.name in ANALYSIS_FILES
    if parent.startswith('results/stage2/recovery/before_lora_offload/'):
        return (len(p.parts) == 6 and
                (p.name in RUN_FILES or p.name in {'complete.json', 'manifest.json'}
                 or (p.suffix == '.json' and bool(IMAGE.fullmatch(p.name)))))
    if len(p.parts) == 4 and p.parts[:2] == ('outputs', 'stage2'):
        return p.name in RUN_FILES or bool(IMAGE.fullmatch(p.name))
    return False


def core(root):
    """Check published weights and the exact images used by the run."""
    required = set()
    for rank in (4, 16):
        folder = root / f'outputs/lora_r{rank}'
        info = load(folder / 'train_run.json')
        if (info.get('status'), info.get('rank'), info.get('train_steps')) != ('completed', rank, 1000):
            raise ValueError(f'Обучение LoRA r={rank} не завершено. Проверьте аккаунт Drive и каталог проекта.')
        if digest(folder / WEIGHT) != info['weights_sha256']:
            raise ValueError(f'Не совпадает SHA-256 весов LoRA r={rank}. Исходные файлы оставлены на месте.')
        required.update(folder / name for name in TRAIN_FILES)
        print(f'LoRA r={rank} — 1000 шагов, контрольная сумма весов подтверждена.', flush=True)
    for name in ('style', 'coco'):
        manifest = root / 'data' / name / 'manifest.json'
        required.add(manifest)
        for item in load(manifest)['images']:
            for key in ('path', 'edges'):
                if key in item:
                    rel = item[key]
                    if not allowed(rel) or not rel.startswith(f'data/{name}/'):
                        raise ValueError(f'Недопустимый путь в манифесте: {rel}')
                    path = root / rel
                    if key == 'path' and digest(path) != item['sha256']:
                        raise ValueError(f'Изменено исходное изображение {rel}')
                    required.add(path)
    required.update([root / 'data/style/reference.png', root / 'data/style/train/metadata.jsonl'])
    latents = list((root / 'data/latents').glob('*.npy'))
    if not latents:
        raise ValueError('В исходном каталоге нет сохранённых шумов data/latents.')
    required.update(latents)
    for path in required:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'Не найден файл проекта или обнаружена внешняя ссылка: {path}')
    return required


def collect(root):
    paths = core(root)
    counts = {'dev': 0, 'test': 0}
    for header in (root / RUN).glob('*/run.json'):
        folder = header.parent
        for name in RUN_FILES:
            path = folder / name
            if path.is_file():
                paths.add(path)
        for meta in folder.glob('*_s*.json'):
            if not IMAGE.fullmatch(meta.name):
                continue
            row = load(meta)
            png = meta.with_suffix('.png')
            if not png.is_file() or digest(png) != row['image_sha256']:
                raise ValueError(f'Неполная пара файлов или изменённое изображение: {png}')
            paths.update([png, meta])
            counts[row['split']] += 1
    for name in ANALYSIS_FILES:
        path = root / RESULTS / name
        if path.is_file():
            paths.add(path)
    for path in (root / RESULTS / 'recovery/before_lora_offload').glob('*/*'):
        if path.is_file() and allowed(path.relative_to(root).as_posix()):
            paths.add(path)
    return paths, counts


def export_bundle(output):
    root = Path.cwd()
    output = Path(output).absolute()
    if output.suffix.lower() != '.zip':
        raise ValueError('Для экспорта укажите имя с расширением .zip.')
    paths, counts = collect(root)
    print(f"Проверено изображений dev {counts['dev']}/210, test {counts['test']}.", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.zip.part')
    try:
        hashes = {}
        with ZipFile(temp, 'w', compression=ZIP_STORED) as archive:
            for path in sorted(paths):
                name = path.relative_to(root).as_posix()
                if not allowed(name) or path.is_symlink() or not path.resolve().is_relative_to(root):
                    raise ValueError(f'Недопустимый путь: {name}')
                data = path.read_bytes()
                hashes[name] = hashlib.sha256(data).hexdigest()
                archive.writestr(name, data)
            archive.writestr(MANIFEST, json.dumps(dict(version=1, counts=counts, files=hashes),
                                                  ensure_ascii=False, sort_keys=True, indent=2))
        with ZipFile(temp) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f'Ошибка записи ZIP: {bad}')
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(f'Архив проверен и записан в {output} ({output.stat().st_size / 1e6:.1f} МБ).', flush=True)
    return counts


@contextmanager
def bundled_files(source):
    source = Path(source)
    if source.is_dir():
        options = list(source.rglob(MANIFEST))
        for path in source.rglob('*.zip'):
            if is_zipfile(path):
                with ZipFile(path) as z:
                    if MANIFEST in z.namelist():
                        options.append(path)
        if len(options) != 1:
            raise ValueError(f'Число найденных копий проекта — {len(options)}. Подключите только один архив переноса или его распакованную папку.')
        source = options[0]
    if source.name == MANIFEST:
        base = source.parent.resolve()
        def open_input(name):
            p = base / name
            if not p.resolve().is_relative_to(base) or p.is_symlink():
                raise ValueError(f'Внешняя ссылка в наборе: {name}')
            return p.open('rb')
        yield load(source), open_input
    else:
        with ZipFile(source) as z:
            if len(set(z.namelist())) != len(z.namelist()) or z.getinfo(MANIFEST).file_size > 4_000_000:
                raise ValueError('Недопустимый манифест или повтор пути в ZIP.')
            yield json.loads(z.read(MANIFEST)), z.open


def import_bundle(source, current_env):
    root = Path.cwd()
    with bundled_files(source) as (manifest, reader), tempfile.TemporaryDirectory(dir=root) as tmp:
        if manifest.get('version') != 1 or not isinstance(manifest.get('files'), dict):
            raise ValueError('Нужен архив, созданный командой stage2.transfer export.')
        stage = Path(tmp)
        total = 0
        for name, expected in manifest['files'].items():
            if not allowed(name):
                raise ValueError(f'Недопустимый путь в архиве: {name}')
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with reader(name) as src, path.open('xb') as out:
                while chunk := src.read(1024 * 1024):
                    total += len(chunk)
                    if total > 2_000_000_000 or out.tell() + len(chunk) > 120_000_000:
                        raise ValueError('Размер архива превышает ожидаемый для этого проекта.')
                    out.write(chunk)
            if digest(path) != expected:
                raise ValueError(f'Не совпадает SHA-256 файла {name}. Загрузите исходный архив заново.')
        included, counts = collect(stage)
        if {p.relative_to(stage).as_posix() for p in included} != set(manifest['files']) or counts != manifest['counts']:
            raise ValueError('Состав архива не соответствует манифесту.')
        differences = set()
        for header in (stage / RUN).glob('*/run.json'):
            old = load(header)['environment']
            differences.update(key for key in ENV_KEYS if old.get(key) != current_env[key])
        archive_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
        archived = root / 'previous_runs' / archive_id
        targets = []
        for name, expected in manifest['files'].items():
            base = archived if differences and name.startswith(('outputs/stage2/', 'results/stage2/')) else root
            dest = base / name
            if not dest.resolve().is_relative_to(root) or dest.is_symlink():
                raise ValueError(f'Недопустимый путь назначения: {name}')
            if dest.exists():
                if digest(dest) != expected:
                    raise ValueError(f'В рабочей папке есть более новая или другая копия {name}. Сохраните текущий прогресс отдельно.')
            else:
                targets.append((stage / name, dest))
        for path, dest in targets:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, dest)
        if differences:
            print('Среды различаются по полям ' + ', '.join(sorted(differences)) + '.', flush=True)
            print(f'Прежние результаты ({sum(counts.values())}) сохранены в {archived}. '
                  'Сравнение dev начнётся заново на том же наборе входов. Повторное обучение не требуется.', flush=True)
        else:
            print(f"Восстановлено dev {counts['dev']}/210, test {counts['test']}. Готовые пары пройдут проверку при продолжении.", flush=True)
        return not differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('export').add_argument('--output', required=True, type=Path)
    commands.add_parser('import').add_argument('--input', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'export':
        export_bundle(args.output)
        return
    import torch
    from src.run_baseline import environment
    from stage2.recover_offload import recover
    if not torch.cuda.is_available():
        raise RuntimeError('Для импорта с проверкой совместимости включите GPU в Kaggle.')
    import_bundle(args.input, environment(torch))
    recover()


if __name__ == '__main__':
    main()
