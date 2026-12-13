import argparse
import json
import multiprocessing as mp
import os
import queue
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = ('mod1', 'mod2', 'mod3')


def records(data, smoke):
    tasks = []
    for n in (2, 3):
        for scale in (2, 4, 8):
            folder = data / f'{n}-Modal' / f'x{scale}'
            mods = MODES[:n]
            groups = [{p.name for p in (folder / mod).glob('*.png')} for mod in mods]
            if not groups[0] or any(g != groups[0] for g in groups[1:]):
                raise ValueError(f'Missing or unpaired inputs: {folder}')
            names = sorted(groups[0])
            if smoke:
                names = names[:1]
            for name in names:
                tasks.append((n, scale, name))
    return tasks


def worker(device_id, jobs, results, out_dir, worker_id, run_dir, steps, data):
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = device_id
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    import cv2
    import torch
    from flexisr.data import prepare, read_image
    from flexisr.infer import Fusion, colorize, save_image
    if not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable on {device_id}')
    device = torch.device('cuda:0')
    engine = Fusion(run_dir, device)
    gates = []

    def record_gate(module, inputs, value):
        gates.append(value.float().sigmoid().mean())

    if engine.lcr.gate is not None:
        engine.lcr.gate.register_forward_hook(record_gate)
    while True:
        task = jobs.get()
        if task is None:
            break
        n, scale, name = task
        target = out_dir / f'{n}-Modal' / f'x{scale}' / name
        started = time.monotonic()
        try:
            if target.is_file():
                img = cv2.imread(str(target), cv2.IMREAD_COLOR)
                if img is not None and img.shape == (256, 256, 3):
                    results.put({'task': task, 'status': 'existing', 'worker': worker_id})
                    continue
            folder = data / f'{n}-Modal' / f'x{scale}'
            imgs = [read_image(folder / mod / name) for mod in MODES[:n]]
            y, imgs = prepare(imgs, scale, True)
            gates.clear()
            out = engine(torch.tensor(y, device=device)[None].float() / 255, steps, 3407, scale)
            pred = out[0, 0].mul(255).round().byte().cpu().numpy()
            colored = not (n == 2 and name.startswith('CT-MRI-'))
            img = colorize(pred, imgs[1], colored, True, engine.chroma)
            tmp = target.with_name(target.stem + f'.worker{worker_id}.tmp.png')
            save_image(tmp, img)
            os.replace(tmp, target)
            results.put({'task': task, 'status': 'ok', 'worker': worker_id,
                         'gate': torch.stack(gates).mean().item() if gates else None,
                         'gate_t0': gates[-1].item() if gates else None,
                         'seconds': round(time.monotonic() - started, 3)})
        except Exception:
            results.put({'task': task, 'status': 'error', 'worker': worker_id,
                         'error': traceback.format_exc()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=ROOT / 'Dataset')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpus', nargs='+', required=True)
    p.add_argument('--workers-per-gpu', type=int, default=2)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--run', type=Path, default=ROOT / 'weights')
    p.add_argument('--steps', type=int, default=100)
    args = p.parse_args()
    if not 2 <= args.steps <= 100:
        p.error('steps must be in [2, 100]')
    if args.workers_per_gpu < 1:
        p.error('workers-per-gpu must be positive')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tasks = records(args.data.resolve(), args.smoke)
    ctx = mp.get_context('spawn')
    jobs, results = ctx.Queue(), ctx.Queue()
    devices = [gpu for gpu in args.gpus for _ in range(args.workers_per_gpu)]
    procs = [ctx.Process(target=worker, args=(gpu, jobs, results, out, i, args.run, args.steps, args.data.resolve()))
             for i, gpu in enumerate(devices)]
    for proc in procs:
        proc.start()
    for task in tasks:
        jobs.put(task)
    for _ in procs:
        jobs.put(None)
    start = time.monotonic()
    seen = errors = 0
    with (out / 'progress.jsonl').open('a', encoding='utf-8') as log:
        while seen < len(tasks):
            try:
                result = results.get(timeout=5)
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    break
                continue
            seen += 1
            errors += result['status'] == 'error'
            log.write(json.dumps(result, ensure_ascii=False) + '\n')
            log.flush()
            if seen % 25 == 0 or seen == len(tasks) or result['status'] == 'error':
                print(f'{seen}/{len(tasks)} errors={errors} elapsed={time.monotonic()-start:.1f}s', flush=True)
    for proc in procs:
        proc.join()
    failed_workers = sum(p.exitcode != 0 for p in procs)
    print(f'finished={seen} expected={len(tasks)} errors={errors} failed_workers={failed_workers}', flush=True)
    if errors or seen != len(tasks) or failed_workers:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
