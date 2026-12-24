"""按参考划分从 DrivAerML 表面文件中抽样训练单元。

示例：
    python prepare.py --config config.yaml --split medium
"""

import argparse
import base64
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

DATA_ROOT = None
CACHE_DIR = None
SAMPLE_CELLS = 8192


def parse_vtp(path):
    """读取 VTP 中需要的点、连接关系与表面场。"""
    data = {}
    wanted = {
        "Points", "connectivity", "offsets",
        "pMeanTrim", "wallShearStressMeanTrim",
    }
    with path.open("rb") as stream:
        for line in stream:
            if b"<DataArray" not in line:
                continue
            match = re.search(b"Name='([^']+)'", line)
            if not match or match.group(1).decode() not in wanted:
                continue
            name = match.group(1).decode()
            buf = bytearray()
            for part in stream:
                if b"</DataArray" in part:
                    break
                buf.extend(part.strip())
            raw = base64.b64decode(buf)
            dtype = "<i4" if name in ("connectivity", "offsets") else "<f4"
            data[name] = np.frombuffer(raw, dtype, offset=8)
    return data


def sample_surface(data, seed, sample_cells):
    """从 VTP 数组抽样表面单元，返回位置、法向、标签、面积与单元编号。"""
    points = data["Points"].reshape(-1, 3)
    conn = data["connectivity"]
    offsets = data["offsets"]
    labels = np.column_stack([
        data["pMeanTrim"],
        data["wallShearStressMeanTrim"].reshape(-1, 3),
    ]).astype(np.float32)

    ncell = len(offsets)
    sample = np.random.default_rng(seed).choice(
        ncell, min(sample_cells, ncell), replace=False
    )
    starts = np.r_[0, offsets][sample]
    lengths = offsets[sample] - starts

    within = np.arange(int(lengths.sum())) - np.repeat(
        np.cumsum(lengths) - lengths, lengths
    )
    vidx = conn[np.repeat(starts, lengths) + within]
    vertices = points[vidx].astype(np.float64)

    group_start = np.r_[0, np.cumsum(lengths)[:-1]]
    centers = np.add.reduceat(vertices, group_start, axis=0) / lengths[:, None]

    flat = np.arange(len(vertices))
    ends = flat + 1 == np.repeat(np.cumsum(lengths), lengths)
    next_idx = np.where(ends, np.repeat(group_start, lengths), flat + 1)
    crosssum = np.add.reduceat(
        np.cross(vertices, vertices[next_idx]), group_start, axis=0
    )
    norm = np.linalg.norm(crosssum, axis=1, keepdims=True)
    normals = crosssum / np.maximum(norm, 1e-12)
    areas = 0.5 * norm[:, 0]

    return {
        "x": centers.astype(np.float32),
        "normal": normals.astype(np.float32),
        "y": labels[sample],
        "cell_id": sample.astype(np.int32),
        "area": areas.astype(np.float32),
        "ncell": np.int32(ncell),
    }


def sample_run(run_id):
    dst = CACHE_DIR / f"run_{run_id}.npz"
    if dst.exists():
        return run_id, "cached"

    data = parse_vtp(DATA_ROOT / f"run_{run_id}" / f"boundary_{run_id}.vtp")
    result = sample_surface(data, run_id, SAMPLE_CELLS)
    np.savez(dst, **result)
    return run_id, "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--split", help="scarce / medium / full，默认取配置中的 split")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    global DATA_ROOT, CACHE_DIR, SAMPLE_CELLS
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_dir = args.config.resolve().parent
    DATA_ROOT = Path(cfg["data_root"])
    CACHE_DIR = Path(cfg["work_dir"]) / "cache"
    SAMPLE_CELLS = int(cfg.get("sample_cells", 8192))
    split = args.split or cfg["split"]
    split_file = base_dir / cfg.get("splits_dir", "splits") / f"{split}.json"
    manifest = yaml.safe_load(split_file.read_text(encoding="utf-8"))

    runs = sorted({
        int(name.split("_")[-1])
        for part in ("train", "val", "test")
        for name in manifest[part]
    })
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"split={split} 共 {len(runs)} 辆车，缓存目录 {CACHE_DIR}", flush=True)

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=min(args.workers, len(runs))) as pool:
        futures = [pool.submit(sample_run, rid) for rid in runs]
        for future in as_completed(futures):
            rid, status = future.result()
            done += 1
            if done % 10 == 0 or done == len(runs):
                print(f"[{done}/{len(runs)}] run_{rid} {status} {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
