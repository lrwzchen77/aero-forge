"""GeoPT-8L 精度消融训练脚本（基于课程官方 examples/train.py 扩展）。

在保持官方 Medium 划分、8,192 均匀随机面元、验证/测试评测口径不变的前提下，
新增可开关的训练策略，用于定位场预测精度的提升空间：

  --scheduler cosine            余弦退火 + 线性预热（官方为常数 lr）
  --loss area / area_shear      面积加权 MSE / 面积加权 + 剪切通道加权 MSE
  --val-every 5                 每 N epoch 在验证集选点，保存最优 checkpoint
  --seed / --epochs / --split   可覆盖配置

示例：
  python train_ablation.py --config official/config.yaml --save-name abl_A \
      --epochs 100 --scheduler cosine --loss mse --val-every 5 --seed 42
  python train_ablation.py --config official/config.yaml --mode eval \
      --eval-split test --save-name abl_A --epochs 100 --scheduler cosine --loss mse
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parent / "official"))
from train import build_model, compute_norm, load_split, make_features  # noqa: E402


def load_cache(work_dir, run_ids):
    data = {}
    missing = []
    for rid in run_ids:
        path = work_dir / "cache" / f"run_{rid}.npz"
        if not path.exists():
            missing.append(rid)
            continue
        arr = np.load(path)
        data[rid] = {
            k: torch.tensor(arr[k], dtype=torch.float32)
            for k in ("x", "normal", "y", "area")
        }
    if missing:
        raise FileNotFoundError(f"缺少 {len(missing)} 辆车的缓存，请先运行 prepare.py：{missing[:5]}")
    return data


def move_batch(item, device="cuda"):
    x = item["x"].unsqueeze(0).to(device)
    normal = item["normal"].unsqueeze(0).to(device)
    y = item["y"].unsqueeze(0).to(device)
    area = item["area"].unsqueeze(0).to(device)
    return x, make_features(x, normal), y, area


def lr_at_epoch(epoch, base_lr, epochs, scheduler, warmup):
    if scheduler == "none":
        return base_lr
    if epoch < warmup:
        return base_lr * (0.1 + 0.9 * (epoch + 1) / max(1, warmup))
    progress = (epoch - warmup) / max(1, epochs - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def loss_fn(pred, target, area, kind, shear_weight, area_power=1.0):
    sq = (pred - target) ** 2  # (N, 4)
    if kind == "mse":
        return sq.mean()
    power = 0.5 if kind.startswith("area_soft") else area_power
    weights = (area / area.mean().clamp_min(1e-12)).pow(power)
    if kind in ("area", "area_soft"):
        return (sq.mean(dim=-1) * weights).mean()
    if kind in ("area_shear", "area_soft_shear"):
        cw = torch.tensor([1.0, shear_weight, shear_weight, shear_weight],
                          device=sq.device, dtype=sq.dtype)
        return ((sq * cw).mean(dim=-1) * weights).mean()
    raise ValueError(f"unknown loss kind: {kind}")


def evaluate(model, data, mean, std, run_ids, pred_dir=None, cache_dir=None):
    model.eval()
    p_l2s, s_l2s, runs = [], [], {}
    if pred_dir is not None:
        pred_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for rid in run_ids:
            x, fx, y, _ = move_batch(data[rid])
            out = model(x, fx) * std + mean
            p_true, tau_true = y[..., :1], y[..., 1:]
            p_pred, tau_pred = out[..., :1], out[..., 1:]
            p_l2 = (torch.linalg.norm(p_pred - p_true) / torch.linalg.norm(p_true)).item()
            s_l2 = (torch.linalg.norm(tau_pred - tau_true) / torch.linalg.norm(tau_true)).item()
            p_l2s.append(p_l2)
            s_l2s.append(s_l2)
            runs[f"run_{rid}"] = {"pressure_rel_l2": p_l2, "shear_rel_l2": s_l2}
            if pred_dir is not None:
                ref = np.load(cache_dir / f"run_{rid}.npz")
                np.savez(
                    pred_dir / f"run_{rid}.npz",
                    x=data[rid]["x"].numpy(),
                    normal=data[rid]["normal"].numpy(),
                    y_true=y[0].cpu().numpy(),
                    y_pred=out[0].cpu().numpy(),
                    cell_id=ref["cell_id"],
                    area=ref["area"],
                    ncell=ref["ncell"],
                )
    return {
        "runs": runs,
        "pressure_rel_l2": p_l2s,
        "shear_rel_l2": s_l2s,
        "pressure_rel_l2_mean": float(np.mean(p_l2s)),
        "pressure_rel_l2_std": float(np.std(p_l2s)),
        "shear_rel_l2_mean": float(np.mean(s_l2s)),
        "shear_rel_l2_std": float(np.std(s_l2s)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("official/config.yaml"))
    ap.add_argument("--mode", choices=("train", "eval"), default="train")
    ap.add_argument("--eval-split", choices=("val", "test"), default="val")
    ap.add_argument("--split", default=None, help="覆盖数据划分（medium / full）")
    ap.add_argument("--save-name", default="abl_A")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scheduler", choices=("none", "cosine"), default="none")
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--loss", choices=("mse", "area", "area_shear", "area_soft", "area_soft_shear"),
                    default="mse")
    ap.add_argument("--shear-weight", type=float, default=2.0)
    ap.add_argument("--area-power", type=float, default=1.0)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--pred-dir", type=Path, default=None, help="覆盖预测输出目录")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_dir = args.config.resolve().parent
    work_dir = Path(cfg["work_dir"])
    cache_dir = work_dir / "cache"
    split_name = args.split or cfg["split"]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    split = load_split(base_dir, cfg, split_name)
    train_ids = sorted(int(s.split("_")[-1]) for s in split["train"])
    val_ids = sorted(int(s.split("_")[-1]) for s in split["val"])
    eval_ids = sorted(int(s.split("_")[-1]) for s in split[args.eval_split])

    train_data = load_cache(work_dir, train_ids)
    val_data = load_cache(work_dir, val_ids)
    eval_data = load_cache(work_dir, eval_ids) if args.mode == "eval" else {}

    norm_path = work_dir / "results" / f"{args.save_name}_norm.json"
    if args.mode == "eval":
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        mean = torch.tensor(norm["mean"], dtype=torch.float32, device="cuda")
        std = torch.tensor(norm["std"], dtype=torch.float32, device="cuda")
    else:
        mean, std = [t.cuda() for t in compute_norm(train_data)]
        norm_path.parent.mkdir(parents=True, exist_ok=True)
        norm_path.write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist()}, indent=2),
                             encoding="utf-8")

    model = build_model(cfg, Path(cfg["geopt_path"]))
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.save_name}.pt"
    best_path = ckpt_dir / f"{args.save_name}_best.pt"

    if args.mode == "eval":
        use = best_path if best_path.exists() else ckpt_path
        model.load_state_dict(torch.load(use, map_location="cuda", weights_only=True))
        pred_dir = args.pred_dir or work_dir / "predictions" / args.save_name / args.eval_split
        metrics = evaluate(model, eval_data, mean, std, eval_ids, pred_dir, cache_dir)
        out = work_dir / "results" / f"{args.save_name}_{args.eval_split}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[{args.save_name}/{args.eval_split}] pressure L2={metrics['pressure_rel_l2_mean']:.6f} "
              f"shear L2={metrics['shear_rel_l2_mean']:.6f} -> {out}", flush=True)
        return

    base_lr = float(cfg["train"]["lr"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr,
                                  weight_decay=float(cfg["train"].get("weight_decay", 0.01)))
    log, best_score = [], float("inf")
    for epoch in range(args.epochs):
        lr = lr_at_epoch(epoch, base_lr, args.epochs, args.scheduler, args.warmup_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        order = torch.randperm(len(train_ids)).tolist()
        total_loss, t0 = 0.0, time.time()
        for idx in order:
            x, fx, y, area = move_batch(train_data[train_ids[idx]])
            target = (y - mean) / std
            optimizer.zero_grad()
            pred = model(x, fx)
            loss = loss_fn(pred, target, area, args.loss, args.shear_weight, args.area_power)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        epoch_loss = total_loss / len(order)
        entry = {"epoch": epoch, "train_loss": epoch_loss, "lr": lr,
                 "seconds": time.time() - t0}
        do_val = (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs
        if do_val:
            vm = evaluate(model, val_data, mean, std, val_ids)
            entry["val_pressure_l2"] = vm["pressure_rel_l2_mean"]
            entry["val_shear_l2"] = vm["shear_rel_l2_mean"]
            score = vm["pressure_rel_l2_mean"] + vm["shear_rel_l2_mean"]
            if score < best_score:
                best_score = score
                torch.save(model.state_dict(), best_path)
            entry["val_best_score"] = best_score
        log.append(entry)
        torch.save(model.state_dict(), ckpt_path)
        (work_dir / "results" / f"{args.save_name}_train_log.json").write_text(
            json.dumps(log, indent=2), encoding="utf-8")
        print(f"epoch {epoch+1}/{args.epochs} loss={epoch_loss:.5f} lr={lr:.2e} "
              + (f"val(p={entry['val_pressure_l2']:.4f}, s={entry['val_shear_l2']:.4f}, "
                 f"best={best_score:.4f})" if do_val else "")
              + f" {entry['seconds']:.1f}s", flush=True)
    print(f"saved {ckpt_path} and {best_path}", flush=True)


if __name__ == "__main__":
    main()
