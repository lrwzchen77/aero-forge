"""对单辆车（DrivAerML VTP 或整车 STL）做表面场推理并输出交付结果。

示例：
    python infer.py --config config.yaml --run-id 4
    python infer.py --config config.yaml --stl candidate.stl --area-ref 2.17
"""

import argparse
import gzip
import hashlib
import itertools
import json
import re
import struct
import tempfile
from pathlib import Path

import numpy as np
import yaml

from calc_cd import drag_summary, load_a_ref
from prepare import parse_vtp, sample_surface


VERTEX_LINE = re.compile(rb"vertex[ \t]+([^\r\n]+)")
PART_LINE = re.compile(rb"(?im)^[ \t]*(solid|endsolid)(?:[ \t]+([^\r\n]*))?[ \t]*\r?$")
IGNORE_PART_PREFIXES = ("domain", "ctrlsurface")


def _part_key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _open_binary(path):
    return gzip.open(path, "rb") if str(path).lower().endswith(".gz") else open(path, "rb")


def _tri_geometry(tri):
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(norm[:, None], 1e-12)
    area = 0.5 * norm
    center = tri.mean(axis=1)
    return center, normal, area


def _triangles(path):
    """按文件顺序分块读取，ASCII 分区过滤规则与 GeoCheck 一致。"""
    with _open_binary(path) as stream:
        head = stream.read(1024)
    if not (head.lstrip().lower().startswith(b"solid") and b"\x00" not in head):
        record = np.dtype([("normal", "<f4", 3), ("verts", "<f4", (3, 3)), ("attr", "<u2")])
        with _open_binary(path) as stream:
            header = stream.read(84)
            if len(header) != 84:
                raise ValueError("STL 文件头不完整")
            count = struct.unpack_from("<I", header, 80)[0]
            while count:
                size = min(count, 100000)
                raw = stream.read(size * record.itemsize)
                if len(raw) != size * record.itemsize:
                    raise ValueError("二进制 STL 数据不完整")
                yield np.frombuffer(raw, dtype=record)["verts"].astype(np.float64)
                count -= size
        return

    included = False
    pending = np.empty((0, 3))
    with _open_binary(path) as stream:
        while block := stream.read(1 << 23):
            if not block.endswith(b"\n"):
                block += stream.readline()
            pos = 0
            for match in itertools.chain(PART_LINE.finditer(block), [None]):
                if included:
                    segment = block[pos:match.start() if match else None]
                    lines = VERTEX_LINE.findall(segment)
                    if lines:
                        values = np.fromstring(b" ".join(lines), sep=" ")
                        if values.size != 3 * len(lines):
                            raise ValueError("STL 顶点格式错误")
                        verts = np.vstack((pending, values.reshape(-1, 3)))
                        end = len(verts) // 3 * 3
                        pending = verts[end:].copy()
                        if end:
                            yield verts[:end].reshape(-1, 3, 3)
                if match:
                    if len(pending):
                        raise ValueError("ASCII STL 分区中三角形不完整")
                    pos = match.end()
                    name = (match[2] or b"").decode(errors="replace")
                    included = (match[1].lower() == b"solid" and
                                not _part_key(name).startswith(IGNORE_PART_PREFIXES))
    if len(pending):
        raise ValueError("ASCII STL 文件末尾三角形不完整")


def mesh_geometry(path, cache):
    """缓存每面中心、绕序法向和面积。按文件内容区分改形版本。"""
    cache.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    target = cache / f"mesh-v1-{digest}.bin"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp) / "geometry.bin"
            with stage.open("wb") as stream:
                for tri in _triangles(path):
                    x, normal, area = _tri_geometry(tri)
                    if not np.isfinite(tri).all():
                        raise ValueError("STL 包含非有限坐标")
                    np.column_stack((x, normal, area)).astype("<f4").tofile(stream)
                if not stream.tell():
                    raise ValueError("没有可用车身面元")
            stage.replace(target)
    return np.memmap(target, mode="r", dtype="<f4").reshape(-1, 7)


def surface_bins(x, normal):
    """以 25 cm 体素和法向主轴的正负方向给表面分组。"""
    ijk = np.floor(x.astype(float) / 0.25).astype(np.int32) + 32
    if np.any((ijk < 0) | (ijk >= 64)):
        raise ValueError("坐标超出车模范围，请检查原点和米制单位")
    axis = np.argmax(abs(normal), axis=1)
    positive = normal[np.arange(len(x)), axis] > 0
    return ((ijk[:, 0] * 64 + ijk[:, 1]) * 64 + ijk[:, 2]) * 6 + axis * 2 + positive


def training_counts(work_dir, split_file):
    """只使用训练集位置和法向，不访问验证集、测试集或物理标签。"""
    runs = json.loads(split_file.read_text())["train"]
    counts = np.zeros(64 ** 3 * 6, dtype=np.int64)
    for name in runs:
        with np.load(work_dir / "cache" / f"{name}.npz") as data:
            np.add.at(counts, surface_bins(data["x"], data["normal"]), 1)
    return counts


def sample_stl(mesh, seed, sample_cells, counts):
    # VTP 法向指向车内。用整车有向体积判断整体绕序，不依赖 facet normal。
    area = mesh[:, 6].astype(float)
    center = (mesh[:, :3].min(0) + mesh[:, :3].max(0)) / 2
    volume = sum(np.einsum("ij,ij,i->", block[:, :3] - center, block[:, 3:6],
                           block[:, 6], dtype=np.float64) for block in np.array_split(mesh, 32)) / 3
    if not np.isfinite(volume) or abs(volume) < 1e-10:
        raise ValueError("无法判断法向，请检查车模是否闭合、三角面绕序是否一致")
    sign = -1 if volume > 0 else 1
    n = len(mesh)
    if n <= sample_cells:
        idx = np.arange(n)
        weights = area
    else:
        bins = np.concatenate([surface_bins(b[:, :3], sign * b[:, 3:6])
                               for b in np.array_split(mesh, 32)])
        totals = np.bincount(bins, weights=area, minlength=len(counts))
        density = np.divide(counts, totals, out=np.zeros_like(totals), where=totals > 0)
        prob = area * density[bins]
        if prob.sum() == 0:
            raise ValueError("车模与训练数据没有重叠区域，请检查坐标系")
        # 混入 10% 面积采样，保证训练集中未出现的表面也有机会被抽到。
        prob = 0.9 * prob / prob.sum() + 0.1 * area / area.sum()
        cdf = prob.cumsum()
        cdf[-1] = 1.0
        rng = np.random.default_rng(seed)
        idx = np.searchsorted(cdf, (np.arange(sample_cells) + rng.random(sample_cells))
                              / sample_cells, side="right")
        weights = area[idx] / (sample_cells * prob[idx])
    return dict(x=mesh[idx, :3], normal=sign * mesh[idx, 3:6], area=area[idx],
                cell_id=idx.astype(np.int32), ncell=np.int32(n),
                integration_weight=weights, normals_flipped=bool(sign < 0))


def main():
    import torch
    from train import build_model, make_features

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--run-id", type=int, help="DrivAerML run 编号")
    parser.add_argument("--stl", type=Path, help="整车 STL 文件（支持 .stl.gz）")
    parser.add_argument("--output", type=Path, help="输出 npz 路径")
    parser.add_argument("--area-ref", type=float, help="计算 Cd 用的参考面积")
    parser.add_argument("--seed", type=int, help="STL 采样随机种子")
    args = parser.parse_args()

    if (args.run_id is None) == (args.stl is None):
        parser.error("请且仅请指定 --run-id 或 --stl 之一")

    if args.stl and args.area_ref is None:
        parser.error("STL 推理需要 --area-ref（单位 m²）")
    if args.run_id is not None and (args.seed is not None or args.area_ref is not None):
        parser.error("DrivAerML 使用固定采样和逐车 aRef，--seed 和 --area-ref 仅用于 STL")
    if args.output and args.output.suffix != ".npz":
        parser.error("--output 需要 .npz 后缀")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_dir = args.config.resolve().parent
    work_dir = Path(cfg["work_dir"])
    sample_cells = int(cfg.get("sample_cells", 8192))
    velocity = float(cfg.get("evaluation", {}).get("velocity", 38.889))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))

    if args.run_id is not None:
        cache = work_dir / "cache" / f"run_{args.run_id}.npz"
        if cache.exists():
            with np.load(cache) as data:
                item = {key: data[key] for key in ("x", "normal", "area", "cell_id", "ncell")}
            if len(item["area"]) != min(sample_cells, int(item["ncell"])):
                raise ValueError(f"{cache} 的采样数与配置不符，请检查 work_dir")
        else:
            data_root = cfg["data_root"]
            vtp = Path(data_root) / f"run_{args.run_id}" / f"boundary_{args.run_id}.vtp"
            item = sample_surface(parse_vtp(vtp), args.run_id, sample_cells)
        area_ref = load_a_ref(cfg["data_root"], args.run_id)
        item["integration_weight"] = item["area"].astype(float) * (int(item["ncell"]) / len(item["area"]))
        label = f"run_{args.run_id}"
    else:
        area_ref = args.area_ref
        split = base_dir / cfg.get("splits_dir", "splits") / f"{cfg['split']}.json"
        counts = training_counts(work_dir, split)
        mesh = mesh_geometry(args.stl, work_dir / "stl_cache")
        item = sample_stl(mesh, seed, sample_cells, counts)
        label = re.sub(r"(?i)\.stl(?:\.gz)?$", "", args.stl.name)

    norm_data = json.loads((work_dir / "norm.json").read_text(encoding="utf-8"))
    mean = torch.tensor(norm_data["mean"], dtype=torch.float32, device="cuda")
    std = torch.tensor(norm_data["std"], dtype=torch.float32, device="cuda")

    model = build_model(cfg, Path(cfg["geopt_path"]))
    checkpoint = work_dir / "checkpoints" / f"{cfg['train']['save_name']}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
    model.eval()

    x = torch.tensor(item["x"], dtype=torch.float32, device="cuda").unsqueeze(0)
    normal = torch.tensor(item["normal"], dtype=torch.float32, device="cuda").unsqueeze(0)
    with torch.no_grad():
        out = model(x, make_features(x, normal)) * std + mean
    y_pred = out[0].cpu().numpy().astype(np.float32)

    drag = drag_summary(y_pred, item["normal"], item["integration_weight"], velocity, area_ref)
    out_path = args.output or (work_dir / "inference" / f"{label}.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        x=item["x"],
        normal=item["normal"],
        area=item["area"],
        cell_id=item["cell_id"],
        ncell=item["ncell"],
        y_pred=y_pred,
        integration_weight=item["integration_weight"],
        area_ref=area_ref,
    )

    summary = {
        "label": label,
        "output": str(out_path),
        "n_points": int(len(y_pred)),
        "ncell": int(item["ncell"]),
        "checkpoint": str(checkpoint),
    }
    summary.update(drag)
    if args.stl:
        summary.update(seed=seed, normals_flipped=item["normals_flipped"])
    summary_path = out_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
