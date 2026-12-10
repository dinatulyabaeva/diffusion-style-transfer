"""Train the two SD 1.5 style adapters from the archived WikiArt split (one GPU)."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
ACCUMULATION = 4
TARGETS = ['to_k', 'to_q', 'to_v', 'to_out.0']
WEIGHTS = 'pytorch_lora_weights.safetensors'


def digest(path):
    with Path(path).open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def settings(root, rank, steps):
    """Verify original pixels, captions and the disjoint split before loading any models."""
    from PIL import Image

    manifest = root / 'data/style/manifest.json'
    data = json.loads(manifest.read_text(encoding='utf-8'))
    rows = [r for r in data['images'] if r['split'] == 'train']
    held_out = {r['sha256'] for r in data['images'] if r['split'] != 'train'}
    hashes = [r['sha256'] for r in rows]
    if not 30 <= len(rows) <= 100 or len(set(hashes)) != len(rows) or set(hashes) & held_out:
        raise ValueError('Некорректное разбиение WikiArt. Проверьте манифест первого этапа.')
    for r in rows:
        p = root / r['path']
        if r['style'] != data['style'] or not r['text'].strip() or digest(p) != r['sha256']:
            raise ValueError(f'Картина или подпись отличается от манифеста: {p}')
        with Image.open(p) as image:
            if image.size != (512, 512):
                raise ValueError(f'Ожидается изображение 512×512: {p}')
    model = json.loads((root / 'configs/baseline.json').read_text())['base_model']
    revision = json.loads((root / 'models.lock.json').read_text())[model]
    cfg = dict(base_model=model, revision=revision, rank=rank, alpha=rank, train_steps=steps,
               seed=SEED, train_images=len(rows), manifest_sha256=digest(manifest),
               resolution=512, target_modules=TARGETS, trainable_component='unet_lora_only',
               batch_size=1, accumulation_steps=ACCUMULATION, mixed_precision='fp16',
               gradient_checkpointing=True, learning_rate=0.0001, optimizer='AdamW',
               lr_schedule='constant', weight_decay=0.01, max_grad_norm=1.0,
               training_script_sha256=digest(Path(__file__)))
    return rows, cfg


def sample_order(count, start, stop):
    """A deterministic shuffle per epoch, independent of LoRA rank or resumption."""
    cached_epoch = None
    for microstep in range(start, stop):
        epoch, offset = divmod(microstep, count)
        if cached_epoch != epoch:
            permutation = list(range(count))
            random.Random(SEED + epoch).shuffle(permutation)
            cached_epoch = epoch
        yield microstep, permutation[offset]


def cache_examples(rows, cfg, device):
    import numpy as np
    import torch
    from diffusers import AutoencoderKL
    from PIL import Image
    from transformers import CLIPTextModel, CLIPTokenizer

    pretrained = dict(pretrained_model_name_or_path=cfg['base_model'], revision=cfg['revision'])
    vae = AutoencoderKL.from_pretrained(**pretrained, subfolder='vae', torch_dtype=torch.float32)
    vae.requires_grad_(False).eval().to(device)
    tokenizer = CLIPTokenizer.from_pretrained(**pretrained, subfolder='tokenizer')
    encoder = CLIPTextModel.from_pretrained(**pretrained, subfolder='text_encoder', torch_dtype=torch.float16)
    encoder.requires_grad_(False).eval().to(device)
    embeddings, examples = {}, []
    with torch.no_grad():
        for row in rows:
            with Image.open(ROOT / row['path']) as image:
                x = torch.from_numpy(np.asarray(image.convert('RGB'), dtype=np.float32))
            x = x.permute(2, 0, 1).unsqueeze(0).to(device) / 127.5 - 1
            posterior = vae.encode(x).latent_dist
            caption = row['text']
            if caption not in embeddings:
                tokens = tokenizer(caption, padding='max_length', truncation=True,
                                   max_length=tokenizer.model_max_length, return_tensors='pt')
                embeddings[caption] = encoder(tokens.input_ids.to(device))[0].cpu()
            examples.append((posterior.mean.cpu(), posterior.std.cpu(), embeddings[caption]))
    return examples, float(vae.config.scaling_factor)


def write_loss(output, history):
    tmp = output / 'loss.tmp.csv'
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'loss'])
        writer.writerows(enumerate(history, 1))
    tmp.replace(output / 'loss.csv')


@contextmanager
def exclusive(output):
    # Local lock works even if output is on Colab's mounted Google Drive.
    lock_id = hashlib.sha256(str(output.resolve()).encode()).hexdigest()
    with (Path(tempfile.gettempdir()) / f'style-lora-{lock_id}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Этот ранг уже обучается в текущей среде: {output}') from exc
        yield


def train(rows, cfg, output, checkpoint_every):
    import torch
    from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    marker = output / 'train_run.json'
    weight_path = output / WEIGHTS
    identity = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    old = json.loads(marker.read_text()) if marker.exists() else {}
    if old and old['fingerprint'] != identity:
        raise ValueError(f'Параметры, манифест или код обучения изменились. Сохраните старый каталог: {output}')
    if old.get('status') == 'completed' and weight_path.is_file() and digest(weight_path) == old['weights_sha256']:
        print(f'Уже обучен и проверен: {weight_path}')
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Для обучения выберите среду Colab с GPU и запустите ячейку повторно.')
    state_path = output / 'checkpoint.pt'
    if not old and (state_path.exists() or weight_path.exists()):
        raise ValueError(f'В {output} есть веса другого запуска без train_run.json. Сохраните их в отдельном каталоге.')
    device = torch.device('cuda')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    versions = {k: importlib.metadata.version(k) for k in ('torch','diffusers','transformers','peft','accelerate','safetensors','numpy','Pillow')}
    session = dict(utc=datetime.now(timezone.utc).isoformat(), gpu=torch.cuda.get_device_name(device),
                   python=platform.python_version(), cuda=torch.version.cuda, packages=versions)
    record = dict(cfg, fingerprint=identity, status='running', sessions=old.get('sessions', []) + [session])
    atomic_json(marker, record)
    print(f"Ранг {cfg['rank']}, {len(rows)} картин, цель {cfg['train_steps']} обновлений. Подготовка признаков…", flush=True)
    examples, latent_scale = cache_examples(rows, cfg, device)
    torch.cuda.empty_cache()
    model_id, revision = cfg['base_model'], cfg['revision']
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder='scheduler', revision=revision)
    if scheduler.config.prediction_type != 'epsilon':
        raise ValueError(f"Для этой конфигурации SD 1.5 ожидается epsilon, получено {scheduler.config.prediction_type}")
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder='unet', revision=revision,
                                               torch_dtype=torch.float16).to(device)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=cfg['rank'], lora_alpha=cfg['alpha'], init_lora_weights='gaussian',
                                target_modules=cfg['target_modules'], bias='none'))
    trainable = []
    for name, param in unet.named_parameters():
        if param.requires_grad:
            if '.lora_' not in name:
                raise RuntimeError(f'Неожиданный обучаемый параметр: {name}')
            param.data = param.data.float()
            trainable.append(param)
    if not trainable:
        raise RuntimeError('Обучаемые параметры LoRA отсутствуют.')
    record['trainable_parameters'] = sum(p.numel() for p in trainable)
    atomic_json(marker, record)
    unet.train()
    unet.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(trainable, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    scaler = torch.amp.GradScaler('cuda')
    history, elapsed = [], 0.0
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        if state['fingerprint'] != identity or state['step'] != len(state['history']):
            raise ValueError('Сохранённое состояние не соответствует запуску.')
        if set(state['adapter']) != set(get_peft_model_state_dict(unet)):
            raise ValueError('Неполный набор параметров LoRA в checkpoint.pt.')
        set_peft_model_state_dict(unet, state['adapter'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        history, elapsed = state['history'], state['elapsed']
        del state
        print(f'Продолжение с шага {len(history)}.', flush=True)
    started = time.monotonic()
    for step in range(len(history), cfg['train_steps']):
        # On an fp16 overflow retry the same minibatches with a smaller loss scale.
        for attempt in range(24):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for k, index in sample_order(len(rows), step * ACCUMULATION, (step + 1) * ACCUMULATION):
                generator = torch.Generator(device=device).manual_seed(SEED + k)
                mean, std, embedding = examples[index]
                mean, std = mean.to(device), std.to(device)
                draw = torch.randn(mean.shape, device=device, generator=generator)
                clean = (mean + std * draw) * latent_scale
                noise = torch.randn(clean.shape, device=device, generator=generator)
                timestep = torch.randint(scheduler.config.num_train_timesteps, (1,), device=device, generator=generator)
                noisy = scheduler.add_noise(clean, noise, timestep).to(torch.float16)
                with torch.autocast('cuda', dtype=torch.float16):
                    predicted = unet(noisy, timestep, embedding.to(device)).sample
                loss = torch.nn.functional.mse_loss(predicted.float(), noise)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Неконечное значение функции потерь на шаге {step + 1}.')
                scaler.scale(loss / ACCUMULATION).backward()
                losses.append(loss.detach())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, cfg['max_grad_norm'])
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
        else:
            raise FloatingPointError(f'Переполнение fp16 на шаге {step + 1}.')
        history.append(torch.stack(losses).mean().item())
        if (step + 1) % 10 == 0 or step == 0:
            print(f"{step + 1}/{cfg['train_steps']}  loss={history[-1]:.5f}", flush=True)
        if (step + 1) % checkpoint_every == 0 or step + 1 == cfg['train_steps']:
            tmp = output / 'checkpoint.tmp.pt'
            state = dict(fingerprint=identity, step=step+1, history=history,
                         elapsed=elapsed + time.monotonic() - started,
                         adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(unet).items()},
                         optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
            torch.save(state, tmp)
            tmp.replace(state_path)
            write_loss(output, history)
            atomic_json(marker, dict(record, completed_steps=len(history)))
    with tempfile.TemporaryDirectory(dir=output) as temp:
        adapter = {k:v.detach().cpu() for k,v in get_peft_model_state_dict(unet).items()}
        StableDiffusionPipeline.save_lora_weights(temp, unet_lora_layers=convert_state_dict_to_diffusers(adapter),
                                                  safe_serialization=True)
        saved = load_file(str(Path(temp) / WEIGHTS))
        if not saved or len(saved) != len(adapter) or not all(torch.isfinite(v).all() for v in saved.values()):
            raise RuntimeError('Не удалось проверить сохранённые веса LoRA.')
        os.replace(Path(temp) / WEIGHTS, weight_path)
    write_loss(output, history)
    atomic_json(marker, dict(record, status='completed', weights_sha256=digest(weight_path),
                             completed_steps=len(history), trainable_parameters=sum(p.numel() for p in trainable),
                             train_loop_seconds=elapsed + time.monotonic() - started))
    print(f'Сохранено {len(history)} шагов: {weight_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank', type=int, choices=[4,16], required=True)
    parser.add_argument('--verify-only', action='store_true', help='Check inputs without loading any weights')
    parser.add_argument('--smoke', action='store_true', help='Two updates in separate outputs/smoke_training directory')
    parser.add_argument('--checkpoint-every', type=int, default=25)
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error('--checkpoint-every must be positive')
    rows, cfg = settings(ROOT, args.rank, 2 if args.smoke else 1000)
    if args.verify_only:
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return
    dest = ROOT / 'outputs'
    if args.smoke:
        dest = dest / 'smoke_training'
    output = dest / f'lora_r{args.rank}'
    output.mkdir(parents=True, exist_ok=True)
    with exclusive(output):
        train(rows, cfg, output, args.checkpoint_every)


if __name__ == '__main__':
    main()
