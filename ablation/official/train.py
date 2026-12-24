"""GeoPT 8L 参考训练与评估脚本。

准备数据：
    python prepare.py --config config.yaml --split medium

训练与评估：
    python train.py --config config.yaml --mode train
    python train.py --config config.yaml --mode eval --eval-split val
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml


def load_split(base_dir, cfg, split):
    path = base_dir / cfg.get("splits_dir", "splits") / f"{split}.json"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_cache(work_dir, run_ids):
    data = {}
    missing = []
    for rid in run_ids:
        path = work_dir / "cache" / f"run_{rid}.npz"
        if not path.exists():
            missing.append(rid)
            continue
        arr = np.load(path)
        data[rid] = {k: torch.tensor(arr[k], dtype=torch.float32) for k in ("x", "normal", "y")}
    if missing:
        raise FileNotFoundError(
            f"缺少 {len(missing)} 辆车的缓存，请先运行 prepare.py：{missing[:5]}"
        )
    return data


def build_model(cfg, geopt_path):
    sys.path.insert(0, str(geopt_path))
    from models.Transolver import Model

    m = cfg["model"]
    args = SimpleNamespace(
        fun_dim=m["fun_dim"],
        space_dim=m["space_dim"],
        n_hidden=m["n_hidden"],
        act=m["act"],
        n_heads=m["n_heads"],
        dropout=m["dropout"],
        mlp_ratio=m["mlp_ratio"],
        out_dim=m["out_dim"],
        slice_num=m["slice_num"],
        n_layers=m["n_layers"],
        geotype=m["geotype"],
        shapelist=None,
        checkpoint=False,
    )
    model = Model(args)
    pretrained = torch.load(
        Path(cfg["data_root"]) / m["pretrained"],
        map_location="cpu",
        weights_only=True,
    )
    state = model.state_dict()
    filtered = {
        k: v for k, v in pretrained.items()
        if k in state and v.shape == state[k].shape
        and "mlp2" not in k and "ln_3" not in k
    }
    model.load_state_dict(filtered, strict=False)
    print(f"loaded {len(filtered)}/{len(pretrained)} pretrained tensors", flush=True)
    return model.cuda()


def make_features(x, normal):
    # 与 GeoPT DrivAerML 约定一致：[位置, 0, 法向, 来流方向特征]
    zeros = x[:, :, :1] * 0
    freestream = torch.tensor(
        [1.0, 0.0, 0.0, 0.3], device=x.device, dtype=x.dtype
    ).view(1, 1, 4).expand(*x.shape[:2], 4)
    return torch.cat([x, zeros, normal, freestream], dim=-1)


def compute_norm(train_data):
    total = sum(d["y"].shape[0] for d in train_data.values())
    mean = sum(d["y"].sum(0) for d in train_data.values()) / total
    sq = sum((d["y"] ** 2).sum(0) for d in train_data.values()) / total
    std = torch.sqrt(torch.clamp(sq - mean ** 2, min=1e-12))
    return mean, std


def move_batch(item, device="cuda"):
    x = item["x"].unsqueeze(0).to(device)
    normal = item["normal"].unsqueeze(0).to(device)
    y = item["y"].unsqueeze(0).to(device)
    return x, make_features(x, normal), y


def evaluate(model, data, mean, std, run_ids, work_dir, split_name):
    model.eval()
    metrics = {"runs": {}, "pressure_rel_l2": [], "shear_rel_l2": []}
    pred_dir = work_dir / "predictions" / split_name
    pred_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for rid in run_ids:
            item = data[rid]
            x, fx, y = move_batch(item)
            out = model(x, fx) * std + mean
            p_true, tau_true = y[..., :1], y[..., 1:]
            p_pred, tau_pred = out[..., :1], out[..., 1:]
            p_l2 = (torch.linalg.norm(p_pred - p_true) / torch.linalg.norm(p_true)).item()
            tau_l2 = (
                torch.linalg.norm(tau_pred - tau_true) / torch.linalg.norm(tau_true)
            ).item()
            metrics["pressure_rel_l2"].append(p_l2)
            metrics["shear_rel_l2"].append(tau_l2)
            metrics["runs"][f"run_{rid}"] = {
                "pressure_rel_l2": p_l2,
                "shear_rel_l2": tau_l2,
            }
            np.savez(
                pred_dir / f"run_{rid}.npz",
                x=item["x"].numpy(),
                normal=item["normal"].numpy(),
                y_true=y[0].cpu().numpy(),
                y_pred=out[0].cpu().numpy(),
                cell_id=np.load(work_dir / "cache" / f"run_{rid}.npz")["cell_id"],
                area=np.load(work_dir / "cache" / f"run_{rid}.npz")["area"],
                ncell=np.load(work_dir / "cache" / f"run_{rid}.npz")["ncell"],
            )
    for key in ("pressure_rel_l2", "shear_rel_l2"):
        metrics[key + "_mean"] = float(np.mean(metrics[key]))
        metrics[key + "_std"] = float(np.std(metrics[key]))
    print(
        f"[{split_name}] pressure relative L2 = {metrics['pressure_rel_l2_mean']:.6f} "
        f"(±{metrics['pressure_rel_l2_std']:.6f}), "
        f"shear relative L2 = {metrics['shear_rel_l2_mean']:.6f} "
        f"(±{metrics['shear_rel_l2_std']:.6f})",
        flush=True,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--eval-split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_dir = args.config.resolve().parent
    work_dir = Path(cfg["work_dir"])
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    split = load_split(base_dir, cfg, cfg["split"])
    train_ids = sorted(int(s.split("_")[-1]) for s in split["train"])
    eval_ids = sorted(int(s.split("_")[-1]) for s in split[args.eval_split])
    train_data = load_cache(work_dir, train_ids)
    eval_data = load_cache(work_dir, eval_ids)

    mean, std = compute_norm(train_data)
    if args.mode == "eval":
        mean = torch.tensor(json.loads((work_dir / "norm.json").read_text())["mean"], dtype=torch.float32).cuda()
        std = torch.tensor(json.loads((work_dir / "norm.json").read_text())["std"], dtype=torch.float32).cuda()
    else:
        mean, std = mean.cuda(), std.cuda()
        (work_dir / "norm.json").write_text(json.dumps({
            "mean": mean.tolist(), "std": std.tolist()
        }, indent=2), encoding="utf-8")

    model = build_model(cfg, Path(cfg["geopt_path"]))
    save_name = cfg["train"]["save_name"]
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{save_name}.pt"

    if args.mode == "eval":
        model.load_state_dict(torch.load(ckpt_path, map_location="cuda", weights_only=True))
        metrics = evaluate(model, eval_data, mean, std, eval_ids, work_dir, args.eval_split)
        result_path = work_dir / "results" / f"{save_name}_{args.eval_split}.json"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"saved {result_path}", flush=True)
        return

    train_cfg = cfg["train"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    epochs = int(train_cfg["epochs"])
    log = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_ids)).tolist()
        total_loss = 0.0
        t0 = time.time()
        for step, idx in enumerate(order):
            rid = train_ids[idx]
            x, fx, y = move_batch(train_data[rid])
            target = (y - mean) / std
            optimizer.zero_grad()
            pred = model(x, fx)
            loss = ((pred - target) ** 2).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if (step + 1) % 20 == 0 or step + 1 == len(order):
                print(
                    f"epoch {epoch} [{step+1}/{len(order)}] "
                    f"loss={total_loss/(step+1):.5f} {time.time()-t0:.1f}s",
                    flush=True,
                )
        epoch_loss = total_loss / len(order)
        log.append({"epoch": epoch, "train_loss": epoch_loss, "seconds": time.time() - t0})
        print(f"epoch {epoch} done loss={epoch_loss:.5f}", flush=True)
        if (epoch + 1) % int(train_cfg.get("checkpoint_every", 5)) == 0 or epoch + 1 == epochs:
            torch.save(model.state_dict(), ckpt_path)
        (work_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), ckpt_path)
    print(f"saved {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
