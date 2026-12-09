"""Migrate validated stage-2 metadata after the one-line LoRA CPU-offload fix."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from src.common import canonical_hash, read_json, sha256, write_json
from .experiment import exclusive_run, require_project_root

OLD_RUNNER = '98571eccf0534a53e4a6b801f61fd068ae41f2ccaccc79fc413ad7e0b1bd6b70'
NEW_RUNNER = 'aa7492f285360b6d01fc4ba1647e7399ebf00b68e09696f2460f7c12410f92e6'
COMMON = '8d27b9fb77443d3a4f1e09386ff3b19d155e4e6d30bfbf8ba63688635642a628'
BACKUP = Path('results/stage2/recovery/before_lora_offload')
SIGNATURE_KEYS = ('config', 'manifest_sha256', 'style_reference_sha256',
                  'model_revisions', 'environment', 'all_noise_hash', 'implementation_sha256')


def fingerprint(run):
    signature = {key: deepcopy(run[key]) for key in SIGNATURE_KEYS}
    signature['environment'].pop('platform', None)
    if run['config']['method'] == 'lora':
        signature['lora_files'] = run['lora_files']
    return canonical_hash(signature)


def verify_code():
    runner = Path('src/run_baseline.py')
    if sha256(runner) != NEW_RUNNER or sha256('src/common.py') != COMMON:
        raise ValueError('Recovery requires the exact published runner fix and original common.py.')
    old = runner.read_bytes().replace(
        b'with (torch.no_grad() if method == "lora" else torch.inference_mode()):',
        b'with torch.inference_mode():')
    import hashlib
    if hashlib.sha256(old).hexdigest() != OLD_RUNNER:
        raise ValueError('The runner differs from the verified one-line correction.')
    BACKUP.mkdir(parents=True, exist_ok=True)
    target = BACKUP / 'original_run_baseline.py'
    if target.exists() and target.read_bytes() != old:
        raise ValueError('The saved original runner was modified.')
    if not target.exists():
        temporary = target.with_suffix('.py.tmp')
        temporary.write_bytes(old)
        temporary.replace(target)


def validate_original(run, records, output):
    expected = {'run_baseline.py': OLD_RUNNER, 'common.py': COMMON}
    if run['implementation_sha256'] != expected or fingerprint(run) != run['fingerprint']:
        raise ValueError(f'Original implementation or fingerprint differs: {output}')
    method = run['config']['method']
    if method not in {'ip_adapter', 'control_only', 'lora'}:
        raise ValueError(f'Unsupported method: {output}')
    if run['config']['experiment'] != f'stage2/{output.name}':
        raise ValueError(f'Unexpected experiment path: {output}')
    if method == 'lora' and records:
        raise ValueError('Completed LoRA images require a separate comparison; automatic migration is limited to the empty failed run.')
    for name, row in records.items():
        expected_image = output / (Path(name).stem + '.png')
        if row['fingerprint'] != run['fingerprint'] or Path(row['output_path']) != expected_image:
            raise ValueError(f'Unexpected metadata: {output / name}')
        if sha256(expected_image) != row['image_sha256']:
            raise ValueError(f'Generated image was modified: {expected_image}')
    recorded = {Path(name).with_suffix('.png').name for name in records}
    if {p.name for p in output.glob('*_s*.png')} != recorded:
        raise ValueError(f'Incomplete image/metadata pairs: {output}')


def snapshot(output, backup):
    manifest_path = backup / 'manifest.json'
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        for name, digest in manifest['files'].items():
            if sha256(backup / name) != digest:
                raise ValueError(f'Original backup changed: {backup / name}')
        return manifest
    files = [output / 'run.json', *sorted(output.glob('*_s*.json'))]
    files += [output / name for name in ('metrics.csv', 'summary.json', 'evaluation_audit.json', 'visual_review.csv')
              if (output / name).is_file()]
    backup.mkdir(parents=True, exist_ok=True)
    manifest = {'output': str(output), 'files': {p.name: sha256(p) for p in files}}
    for path in files:
        destination = backup / path.name
        if destination.exists() and destination.read_bytes() != path.read_bytes():
            raise ValueError(f'Incomplete backup conflicts with current data: {destination}')
        if not destination.exists():
            temporary = destination.with_suffix(destination.suffix + '.tmp')
            temporary.write_bytes(path.read_bytes())
            temporary.replace(destination)
    write_json(manifest_path, manifest)
    return manifest


def migrate(output):
    backup = BACKUP / output.name
    complete = backup / 'complete.json'
    current = read_json(output / 'run.json')
    if complete.exists():
        snapshot(output, backup)
        done = read_json(complete)
        if fingerprint(current) != current['fingerprint'] or current['fingerprint'] != done['new_fingerprint'] or current['implementation_sha256'] != {
            'run_baseline.py': NEW_RUNNER, 'common.py': COMMON}:
            raise ValueError(f'Recovered run changed unexpectedly: {output}')
        return 0
    if current['implementation_sha256'] == {'run_baseline.py': NEW_RUNNER, 'common.py': COMMON} and not (backup / 'manifest.json').exists():
        if fingerprint(current) != current['fingerprint']:
            raise ValueError(f'Invalid corrected run fingerprint: {output}')
        return 0
    if not (backup / 'manifest.json').exists():
        records = {p.name: read_json(p) for p in sorted(output.glob('*_s*.json'))}
        validate_original(current, records, output)
    manifest = snapshot(output, backup)
    if manifest['output'] != str(output):
        raise ValueError('Backup belongs to another output directory.')
    old = read_json(backup / 'run.json')
    records = {name: read_json(backup / name) for name in manifest['files'] if '_s' in name and name.endswith('.json')}
    validate_original(old, records, output)
    updated = deepcopy(old)
    updated['implementation_sha256']['run_baseline.py'] = NEW_RUNNER
    updated['fingerprint'] = fingerprint(updated)
    provenance = {'fingerprint': old['fingerprint'], 'implementation_sha256': old['implementation_sha256'],
                  'backup': str(backup), 'reason': 'LoRA offload context correction; IP/control execution is identical.'}
    updated['recovery_provenance'] = provenance
    targets = {name: {**row, 'fingerprint': updated['fingerprint'], 'generation_provenance': provenance}
               for name, row in records.items()}
    # Header is installed last. Any interruption resumes from the immutable snapshot.
    targets['run.json'] = updated
    for name, value in targets.items():
        current_value = read_json(output / name)
        original = read_json(backup / name)
        if current_value != original and current_value != value:
            raise ValueError(f'File changed during recovery: {output / name}')
    for name, value in targets.items():
        write_json(output / name, value)
    write_json(complete, {'old_fingerprint': old['fingerprint'], 'new_fingerprint': updated['fingerprint'],
                          'preserved_images': len(records)})
    print(f'{output.name}: сохранены {len(records)} изображений, исходные метаданные в {backup}', flush=True)
    return len(records)


def recover():
    require_project_root()
    with exclusive_run():
        verify_code()
        count = 0
        for path in sorted(Path('outputs/stage2').glob('*/run.json')):
            count += migrate(path.parent)
        print(f'Восстановление завершено. Сохранено изображений: {count}. Можно продолжить stage2.experiment dev.', flush=True)


if __name__ == '__main__':
    recover()
