#!/usr/bin/env python3
"""Fine-tune GeoPT-8L (Transolver backbone) on preprocessed DrivAerML surface data.

Adapts the official GeoPT finetune recipe to surface-only 4-output prediction
(pMeanTrim + 3-component wall shear stress) on a small DrivAerML subset.
Uses the upstream GeoPT model/loss/normalizer code from /data/aero_work/repo/GeoPT.
"""
import argparse
import csv
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

# --- lightweight timm stub so we do not need the full timm package -----------
try:
    from timm.models.layers import trunc_normal_  # noqa: F401
except Exception:
    import torch.nn.init as _init
    _timm = types.ModuleType('timm')
    _models = types.ModuleType('timm.models')
    _layers = types.ModuleType('timm.models.layers')

    def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
        return _init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)

    _layers.trunc_normal_ = trunc_normal_
    _models.layers = _layers
    _timm.models = _models
    sys.modules.setdefault('timm', _timm)
    sys.modules.setdefault('timm.models', _models)
    sys.modules.setdefault('timm.models.layers', _layers)

GEOPT_DIR = os.environ.get('GEOPT_DIR', '/data/aero_work/repo/GeoPT')
sys.path.insert(0, GEOPT_DIR)

from models import Transolver  # noqa: E402
from utils.normalizer import UnitTransformer  # noqa: E402


def build_model(n_layers=8, checkpoint=False, out_dim=4):
    args = types.SimpleNamespace(
        model='Transolver', task='GeoPT_finetune', geotype='unstructured',
        space_dim=3, fun_dim=11, out_dim=out_dim,
        n_hidden=256, n_heads=8, n_layers=n_layers, mlp_ratio=2,
        slice_num=32, dropout=0.0, act='gelu', checkpoint=int(checkpoint),
        unified_pos=False, shapelist=None,
    )
    return Transolver.Model(args)


def load_geopt(model, ckpt):
    sd = torch.load(ckpt, map_location='cpu')
    cur = model.state_dict()
    keep = {}
    for k, v in sd.items():
        if k in cur and cur[k].shape == v.shape and ('mlp2' not in k and 'ln_3' not in k):
            keep[k] = v
    cur.update(keep)
    model.load_state_dict(cur)
    return len(keep), len(sd)


def load_split(data_dir, runs):
    xs, ys, ws, metas = [], [], [], []
    for r in runs:
        rid = int(r.replace('run_', ''))
        x = np.load(Path(data_dir) / f'x_{rid}.npy')
        y = np.load(Path(data_dir) / f'y_{rid}.npy')
        w = np.load(Path(data_dir) / f'w_{rid}.npy')
        meta = json.loads((Path(data_dir) / f'meta_{rid}.json').read_text())
        xs.append(x); ys.append(y); ws.append(w); metas.append(meta)
    return xs, ys, ws, metas


def forward(model, x, v_cache):
    # x: [B, N, 7] -> coords [B,N,3], features concat [x(7), dynamics(4)] = 11
    return model(x[:, :, :3], torch.cat((x, v_cache), dim=-1))


def make_v(x):
    b, n, _ = x.shape
    v = torch.ones((b, n, 4), device=x.device, dtype=x.dtype)
    v[:, :, 0] = 1.0
    v[:, :, 1] = 0.0
    v[:, :, 2] = 0.0
    v[:, :, 3] = 0.3
    return v


@torch.no_grad()
def evaluate(model, xs, ys, ws, metas, mean, std, device, max_points=None):
    model.eval()
    per_run = []
    for x0, y0, w0, meta in zip(xs, ys, ws, metas):
        if max_points and len(x0) > max_points:
            sel = np.linspace(0, len(x0) - 1, max_points).astype(np.int64)
            x0, y0, w0 = x0[sel], y0[sel], w0[sel]
        x = torch.from_numpy(x0[None]).to(device)
        y = torch.from_numpy(y0[None]).to(device)
        v = make_v(x)
        out = forward(model, x, v)[0]
        pred = out * std.view(1, 4) + mean.view(1, 4)
        p_pred, p_true = pred[:, 0], y[0, :, 0]
        w_pred, w_true = pred[:, 1:], y[0, :, 1:]
        p_l2 = float(torch.norm(p_pred - p_true) / torch.norm(p_true))
        w_l2 = float(torch.norm(w_pred - w_true) / torch.norm(w_true))
        all_l2 = float(torch.norm(pred - y[0]) / torch.norm(y[0]))
        nx = x0[:, 4].astype(np.float64)
        wgt = w0.astype(np.float64)
        qa = meta['q_inf'] * meta['aRef']
        cd_pred = float((wgt * (p_pred.cpu().numpy().astype(np.float64) * nx
                                - w_pred[:, 0].cpu().numpy().astype(np.float64))).sum() / qa)
        cd_true = meta['cd_sampled_from_fields']
        cd_ref = meta['cd_ref_csv']
        per_run.append({
            'run': f"run_{meta['run_id']}",
            'pressure_l2': p_l2, 'wss_l2': w_l2, 'all_l2': all_l2,
            'cd_pred': cd_pred, 'cd_ref_csv': cd_ref, 'cd_true_sampled': cd_true,
            'cd_are': abs(cd_pred - cd_ref) / abs(cd_ref),
        })
    agg = {
        'pressure_l2': float(np.mean([r['pressure_l2'] for r in per_run])),
        'wss_l2': float(np.mean([r['wss_l2'] for r in per_run])),
        'all_l2': float(np.mean([r['all_l2'] for r in per_run])),
        'cd_mare': float(np.mean([r['cd_are'] for r in per_run])),
    }
    return agg, per_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='/data/aero_work/data_np')
    ap.add_argument('--train-runs', required=True)
    ap.add_argument('--val-runs', default='')
    ap.add_argument('--test-runs', required=True)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--train-points', type=int, default=16000)
    ap.add_argument('--eval-points', type=int, default=70000)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-5)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--finetune', default='', help='GeoPT checkpoint path or empty for from-scratch')
    ap.add_argument('--n-layers', type=int, default=8)
    ap.add_argument('--checkpoint', type=int, default=0, help='gradient checkpointing in Transolver blocks')
    ap.add_argument('--save-dir', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval-every', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda')
    save_dir = Path(args.save_dir); save_dir.mkdir(parents=True, exist_ok=True)

    train_runs = [r.strip() for r in args.train_runs.split(',') if r.strip()]
    val_runs = [r.strip() for r in args.val_runs.split(',') if r.strip()]
    test_runs = [r.strip() for r in args.test_runs.split(',') if r.strip()]
    t_load = time.time()
    tr_x, tr_y, _, _ = load_split(args.data_dir, train_runs)
    va_x, va_y, va_w, va_m = load_split(args.data_dir, val_runs) if val_runs else ([], [], [], [])
    te_x, te_y, te_w, te_m = load_split(args.data_dir, test_runs)
    print(f'loaded train {len(tr_x)} val {len(va_x)} test {len(te_x)} runs in {time.time()-t_load:.1f}s')

    # output normalizer from training set (same UnitTransformer as GeoPT)
    y_all = torch.from_numpy(np.stack(tr_y, axis=0)).float()
    normalizer = UnitTransformer(y_all)
    mean = normalizer.mean.view(1, 1, 4).to(device)
    std = normalizer.std.view(1, 1, 4).to(device)

    model = build_model(args.n_layers, args.checkpoint).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    loaded = None
    if args.finetune:
        n_loaded, n_total = load_geopt(model, args.finetune)
        loaded = {'path': args.finetune, 'loaded_tensors': n_loaded, 'total_tensors': n_total}
        model.to(device)
    print(f'model layers={args.n_layers} params={n_params} pretrained={loaded}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(tr_x) * args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch, pct_start=0.3)

    tr_x_t = [torch.from_numpy(x).float() for x in tr_x]
    tr_y_t = [torch.from_numpy(y).float() for y in tr_y]
    rng = np.random.default_rng(args.seed)
    csv_path = save_dir / 'history.csv'
    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'epoch_time_s', 'elapsed_s', 'max_mem_gb'])
    t0 = time.time()
    best = None
    for ep in range(args.epochs):
        te = time.time()
        model.train()
        perm = rng.permutation(len(tr_x_t))
        train_loss = 0.0
        nstep = 0
        for ri in perm:
            n = tr_x_t[ri].shape[0]
            k = min(args.train_points, n)
            idx = torch.from_numpy(rng.choice(n, size=k, replace=False))
            x = tr_x_t[ri][idx][None].to(device)
            y = tr_y_t[ri][idx][None].to(device)
            v = make_v(x)
            out = forward(model, x, v)
            pred = out * std + mean
            target = y
            diff = pred - target
            loss = torch.norm(diff.reshape(1, -1), p=2) / torch.norm(target.reshape(1, -1), p=2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler.last_epoch < args.epochs * steps_per_epoch - 1:
                scheduler.step()
            train_loss += float(loss.item()); nstep += 1
        train_loss /= max(1, nstep)
        dt = time.time() - te
        mem = torch.cuda.max_memory_allocated() / 1e9
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([ep + 1, f'{train_loss:.6f}', f'{dt:.2f}', f'{time.time()-t0:.1f}', f'{mem:.2f}'])
        print(f'epoch {ep+1}/{args.epochs} loss={train_loss:.5f} time={dt:.1f}s mem={mem:.2f}GB', flush=True)
        if args.eval_every and (ep + 1) % args.eval_every == 0 and va_x:
            agg, _ = evaluate(model, va_x, va_y, va_w, va_m, mean, std, device, args.eval_points)
            print(f'  val: {agg}', flush=True)
    total_time = time.time() - t0
    max_mem = torch.cuda.max_memory_allocated() / 1e9
    max_mem_reserved = torch.cuda.max_memory_reserved() / 1e9

    torch.save(model.state_dict(), save_dir / 'model.pt')
    meta_out = {
        'args': vars(args), 'n_params': n_params, 'loaded_pretrained': loaded,
        'train_runs': train_runs, 'val_runs': val_runs, 'test_runs': test_runs,
        'normalizer_mean': normalizer.mean.view(4).tolist(), 'normalizer_std': normalizer.std.view(4).tolist(),
        'train_time_s': total_time, 'max_mem_alloc_gb': max_mem, 'max_mem_reserved_gb': max_mem_reserved,
        'device': torch.cuda.get_device_name(0),
    }
    results = {'meta': meta_out}
    if va_x:
        agg, per = evaluate(model, va_x, va_y, va_w, va_m, mean, std, device, args.eval_points)
        results['val'] = {'agg': agg, 'per_run': per}
        print('VAL', json.dumps(agg))
    agg, per = evaluate(model, te_x, te_y, te_w, te_m, mean, std, device, args.eval_points)
    results['test'] = {'agg': agg, 'per_run': per}
    print('TEST', json.dumps(agg))
    for r in per:
        print('  ', r)
    (save_dir / 'metrics.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f'saved {save_dir} total_time={total_time:.1f}s max_mem={max_mem:.2f}GB reserved={max_mem_reserved:.2f}GB')


if __name__ == '__main__':
    main()
