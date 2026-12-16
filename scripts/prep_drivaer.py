#!/usr/bin/env python3
"""Preprocess one DrivAerML run (surface-only) into GeoPT-style sampled arrays.

Reads the native boundary_<id>.vtp (base64 inline arrays), derives face centers,
unit inward normals (fluid-domain outward) and uses the published cell areas,
then samples N faces deterministically and applies the same coordinate transform
as GeoPT's data_preprocess/DrivAerML_process.py so the official GeoPT-8L
checkpoint can be fine-tuned directly.

Outputs under --out:
  x_<id>.npy       (N, 7)  [px,py,pz, 0, nx,ny,nz] in transformed coordinates
  y_<id>.npy       (N, 4)  [pMeanTrim, wss_x, wss_y, wss_z] (raw physical units)
  w_<id>.npy       (N,)    Monte-Carlo area weights: area_i * (M / N)
  meta_<id>.json   per-run reference values (full-mesh Cd, sampled Cd, stats)
"""
import argparse
import base64
import csv
import json
import re
from pathlib import Path

import numpy as np

Q_INF = 756.1772  # 0.5 * U_inf^2 with U_inf = 38.889 m/s, verified from pMeanTrim/CpMeanTrim
TARGET_LEN = 5.0


def parse_vtp(path):
    data = Path(path).read_bytes()

    def arr(name, dtype):
        m = re.search(rb"<DataArray([^>]*Name='" + name.encode() + rb"'[^>]*)>", data)
        if m is None:
            raise KeyError(name)
        s = data.find(b'>', m.start()) + 1
        e = data.find(b'</DataArray>', s)
        raw = base64.b64decode(data[s:e])
        # VTK header_type='UInt64': 8-byte block header precedes inline payload
        return np.frombuffer(raw[8:], dtype=dtype)

    pts = arr('Points', np.float32).reshape(-1, 3)
    conn = arr('connectivity', np.int32).astype(np.int64)
    offs = arr('offsets', np.int32).astype(np.int64)
    p = arr('pMeanTrim', np.float32)
    wss = arr('wallShearStressMeanTrim', np.float32).reshape(-1, 3)
    return pts, conn, offs, p, wss


def face_geometry(pts, conn, offs):
    end = offs
    counts = np.diff(np.concatenate([[0], end]))
    starts = end - counts
    coords = pts[conn].astype(np.float64)
    pos = np.arange(len(conn), dtype=np.int64)
    is_last = (pos + 1) == np.repeat(end, counts)
    next_pos = pos + 1
    next_pos[is_last] = np.repeat(starts, counts)[is_last]
    cross = np.cross(coords, coords[next_pos])
    area_vec = 0.5 * np.add.reduceat(cross, starts, axis=0)
    area_mag = np.linalg.norm(area_vec, axis=1)
    normal = area_vec / np.maximum(area_mag[:, None], 1e-12)
    center = np.add.reduceat(coords, starts, axis=0) / counts[:, None]
    return center, normal, area_mag


def transform(center, normal, target_len=TARGET_LEN):
    """Replicate GeoPT data_preprocess/DrivAerML_process.py::transform exactly."""
    pos = np.empty_like(center)
    nrm = np.empty_like(normal)
    pos[:, 0] = center[:, 0]
    pos[:, 1] = center[:, 2]
    pos[:, 2] = center[:, 1]
    nrm[:, 0] = normal[:, 0]
    nrm[:, 1] = normal[:, 2]
    nrm[:, 2] = normal[:, 1]
    bound_max = pos.max(0)
    bound_min = pos.min(0)
    pos[:, 1] -= bound_min[1]
    length = float(bound_max[0] - bound_min[0])
    scale = float(target_len / length)
    pos *= scale
    z_avg = float(np.mean(pos[:, 0]))
    pos[:, 0] -= z_avg
    return pos, nrm, scale


def read_ref(run_dir, run_id):
    ref = {}
    with open(Path(run_dir) / f'geo_ref_{run_id}.csv', newline='') as f:
        row = next(csv.DictReader(f))
    ref['aRef'] = float(row['aRef'])
    ref['aRefRef'] = float(row['aRefRef'])
    ref['lRef'] = float(row['lRef'])
    with open(Path(run_dir) / f'force_mom_{run_id}.csv', newline='') as f:
        row = next(csv.DictReader(f))
    ref['cd_ref'] = float(row['Cd'])
    with open(Path(run_dir) / f'force_mom_constref_{run_id}.csv', newline='') as f:
        row = next(csv.DictReader(f))
    ref['cd_ref_const'] = float(row['Cd'])
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True, help='directory with boundary_<id>.vtp and csv/npy files')
    ap.add_argument('--run-id', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-samples', type=int, default=50000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pts, conn, offs, p, wss = parse_vtp(run_dir / f'boundary_{args.run_id}.vtp')
    center, normal, area_mag = face_geometry(pts, conn, offs)
    area_pub = np.load(run_dir / f'boundary_cell_area_{args.run_id}.npy')
    n_faces = len(p)
    if len(area_pub) != n_faces:
        raise ValueError(f'cell area length mismatch {len(area_pub)} vs {n_faces}')

    ref = read_ref(run_dir, args.run_id)
    # Full-mesh reference Cd with our normal orientation (inward = fluid->solid winding)
    Fp = np.sum(p.astype(np.float64)[:, None] * normal * area_mag[:, None], axis=0)
    Ftau = np.sum(wss.astype(np.float64) * area_mag[:, None], axis=0)
    cd_full = float((Fp[0] - Ftau[0]) / (Q_INF * ref['aRef']))
    cd_full_const = float((Fp[0] - Ftau[0]) / (Q_INF * ref['aRefRef']))

    # Deterministic systematic area-weighted sample (low-variance surface integral):
    # place N equally spaced points on the cumulative-area axis of all faces.
    cdf = np.cumsum(area_mag)
    total_area = float(cdf[-1])
    u = (np.arange(args.n_samples) + 0.5) / args.n_samples * total_area
    idx = np.searchsorted(cdf, u).astype(np.int64)
    idx = np.clip(idx, 0, n_faces - 1)
    w_const = np.float32(total_area / args.n_samples)
    w_area = np.full(len(idx), w_const, dtype=np.float32)
    cd_sampled = float(np.sum(w_area.astype(np.float64) * (p[idx] * normal[idx, 0] - wss[idx, 0])) / (Q_INF * ref['aRef']))

    pos_t, nrm_t, scale = transform(center[idx], normal[idx])
    x = np.concatenate([pos_t, np.zeros((len(idx), 1)), nrm_t], axis=1).astype(np.float32)
    y = np.concatenate([p[idx, None], wss[idx]], axis=1).astype(np.float32)

    np.save(out / f'x_{args.run_id}.npy', x)
    np.save(out / f'y_{args.run_id}.npy', y)
    np.save(out / f'w_{args.run_id}.npy', w_area)
    meta = {
        'run_id': args.run_id,
        'n_faces_total': int(n_faces),
        'n_samples': int(args.n_samples),
        'seed': args.seed,
        'q_inf': Q_INF,
        'u_inf': float(np.sqrt(2 * Q_INF)),
        'aRef': ref['aRef'],
        'aRefRef': ref['aRefRef'],
        'cd_ref_csv': ref['cd_ref'],
        'cd_ref_csv_constref': ref['cd_ref_const'],
        'cd_full_from_fields': cd_full,
        'cd_full_from_fields_constref': cd_full_const,
        'cd_sampled_from_fields': cd_sampled,
        'area_rel_err': float(abs(area_mag.sum() - area_pub.sum()) / area_pub.sum()),
        'transform_scale': scale,
        'p_min': float(p.min()), 'p_max': float(p.max()),
        'wss_abs_max': float(np.abs(wss).max()),
        'p_mean': float(p.mean()),
        'wss_abs_mean': float(np.abs(wss).mean()),
    }
    (out / f'meta_{args.run_id}.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == '__main__':
    main()
