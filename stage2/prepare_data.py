"""Restore the precise stage-1 selection using its saved manifests and checksums."""
from __future__ import annotations

import argparse
import io
import json
import shutil
from pathlib import Path

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.common import canny_edges, edge_rgb, latent_for, read_json, sha256, square_image

SNAPSHOT = Path('reproducibility/stage1')
S3 = 'https://s3.amazonaws.com/images.cocodataset.org'
WIKIART_REVISION = 'd559852d2b232e0fcf195e775866964f0564f2b5'
WIKIART_SHARD = 'data/train-00000-of-00072.parquet'
WIKIART_SHA256 = '04a2de8091c0e25704f736bb64073366ca0db1bc50a6104288188f19d694d069'


def checked(path, expected):
    path = Path(path)
    if not path.is_file():
        return False
    if sha256(path) != expected:
        raise ValueError(f'Файл изменён, его нужно сохранить отдельно перед восстановлением: {path}')
    return True


def install_image(image, path, expected):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.restore.png')
    image.save(tmp, format='PNG')
    if sha256(tmp) != expected:
        tmp.unlink()
        raise ValueError(f'Контрольная сумма {path} отличается от этапа 1. '
                         'Установите requirements-stage2.txt и повторите подготовку.')
    tmp.replace(path)


def download(session, url, path, expected):
    path = Path(path)
    if checked(path, expected):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    with session.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with tmp.open('wb') as stream:
            for block in response.iter_content(1024 * 1024):
                stream.write(block)
    if sha256(tmp) != expected:
        tmp.unlink()
        raise ValueError(f'Загруженные байты отличаются от зафиксированного источника: {path}')
    tmp.replace(path)


def copy_manifest(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if checked(destination, sha256(source)):
        return
    shutil.copyfile(source, destination)


def restore_photos(session):
    original = SNAPSHOT / 'coco_manifest.json'
    manifest = read_json(original)
    edges = read_json(SNAPSHOT / 'edge_hashes.json')
    for row in manifest['images']:
        path, raw = Path(row['path']), Path(row['raw_path'])
        if not checked(path, row['sha256']):
            download(session, f'{S3}/val2017/{raw.name}', raw, row['raw_sha256'])
            with Image.open(raw) as image:
                install_image(square_image(image, 512), path, row['sha256'])
        if not checked(row['edges'], edges[row['edges']]):
            with Image.open(path) as image:
                install_image(edge_rgb(canny_edges(image)), row['edges'], edges[row['edges']])
    copy_manifest(original, 'data/coco/manifest.json')
    run = read_json(SNAPSHOT / 'run.json')
    for row in run['noise']:
        _, path = latent_for(row['photo_id'], row['seed'], run['config']['resolution'])
        checked(path, row['sha256'])
    print('COCO и 75 начальных шумов совпали с первым этапом.', flush=True)


def restore_style(session):
    original = SNAPSHOT / 'style_manifest.json'
    manifest = read_json(original)
    missing = {row['row_idx']: row for row in manifest['images']
               if not checked(row['path'], row['sha256'])}
    if missing:
        import pyarrow.parquet as pq
        shard = Path('data/.cache/wikiart-first-shard.parquet')
        url = f'https://huggingface.co/datasets/huggan/wikiart/resolve/{WIKIART_REVISION}/{WIKIART_SHARD}?download=true'
        print('Загрузка одного фрагмента WikiArt, 522 МБ. Используются 45 сохранённых индексов.', flush=True)
        download(session, url, shard, WIKIART_SHA256)
        offset = 0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=['image']):
            for index, value in enumerate(batch.column('image').to_pylist(), offset):
                if index not in missing:
                    continue
                row = missing.pop(index)
                with Image.open(io.BytesIO(value['bytes'])) as image:
                    # The Dataset Viewer served a JPEG re-encoding, including its
                    # compression artifacts. Reproduce it before the original crop.
                    encoded = io.BytesIO()
                    image.save(encoded, format='JPEG')
                encoded.seek(0)
                with Image.open(encoded) as image:
                    install_image(square_image(image, 512), row['path'], row['sha256'])
            offset += batch.num_rows
            if not missing:
                break
        if missing:
            raise RuntimeError(f'Сохранённые индексы отсутствуют в первом фрагменте: {sorted(missing)}')
    ref = manifest['reference']
    if not checked(ref['path'], ref['sha256']):
        source = next(row for row in manifest['images'] if row['id'] == ref['source_id'])
        Path(ref['path']).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source['path'], ref['path'])
        checked(ref['path'], ref['sha256'])
    copy_manifest(original, 'data/style/manifest.json')
    copy_manifest(SNAPSHOT / 'train_metadata.jsonl', 'data/style/train/metadata.jsonl')
    print('Все 45 картин и стилевой референс совпали с первым этапом.', flush=True)


def restore(only='all'):
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    with session:
        if only in {'wikiart', 'all'}:
            restore_style(session)
        if only in {'coco', 'all'}:
            restore_photos(session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['all', 'wikiart', 'coco'], default='all')
    args = parser.parse_args()
    restore(args.only)


if __name__ == '__main__':
    main()
