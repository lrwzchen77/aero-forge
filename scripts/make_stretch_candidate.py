#!/usr/bin/env python3
"""Create a smooth rear-stretch candidate STL from an ASCII multi-solid car STL.

Body parts are deformed with a C1 smooth displacement field along +X:
  dx(x) = delta * smoothstep((x - x0) / (xmax - x0))   for x > x0
Wheel/tire parts are translated *rigidly* by the displacement evaluated at the
part's x-centre so the wheels keep their shape/span while following the body.
With x0 ahead of the front axle, the front tires stay fixed and Vehicle_Length
increases by delta while mesh topology/seams remain unchanged.

Usage: python make_stretch_candidate.py baseline.stl candidate.stl [delta_m] [x0_m]
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

VERTEX = re.compile(r'^(\s*vertex\s+)([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$')
SOLID = re.compile(r'^\s*solid\s+(.*?)\s*$')
WHEEL_HINTS = ('tire', 'brakedisc', 'rim', 'wheelsupport')


def part_key(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    delta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.050
    x0_arg = float(sys.argv[4]) if len(sys.argv) > 4 else None
    xmin, xmax = float('inf'), float('-inf')
    part_xs = defaultdict(list)
    cur = ''
    with open(src, 'r', errors='replace') as f:
        for line in f:
            ms = SOLID.match(line)
            if ms:
                cur = ms.group(1); continue
            m = VERTEX.match(line)
            if m:
                x = float(m.group(2))
                if x < xmin: xmin = x
                if x > xmax: xmax = x
                part_xs[cur].append(x)
    x0 = xmin if x0_arg is None else x0_arg
    span = xmax - x0
    def field(x):
        s = min(1.0, max(0.0, (x - x0) / span))
        return delta * (s * s * (3.0 - 2.0 * s))

    wheel_centers = {}
    for name, xs in part_xs.items():
        if any(h in part_key(name) for h in WHEEL_HINTS):
            wheel_centers[name] = 0.5 * (min(xs) + max(xs))
    mid = 0.5 * (xmin + xmax)
    groups = {flag: [x for x in wheel_centers.values() if (x < mid) == flag] for flag in (True, False)}
    group_dx = {flag: field(sum(v) / len(v)) if v else 0.0 for flag, v in groups.items()}
    part_dx = {name: group_dx[xc < mid] for name, xc in wheel_centers.items()}
    print(f'x range [{xmin:.4f}, {xmax:.4f}] x0={x0:.3f} delta={delta*1000:.1f} mm, rigid wheel parts={len(part_dx)}')
    cur = ''
    moved = 0
    with open(src, 'r', errors='replace') as fin, open(dst, 'w') as fout:
        for line in fin:
            ms = SOLID.match(line)
            if ms:
                cur = ms.group(1)
                fout.write(line); continue
            mv = VERTEX.match(line)
            if mv:
                x = float(mv.group(2)); y = float(mv.group(3)); z = float(mv.group(4))
                if cur in part_dx:
                    dx = part_dx[cur]
                else:
                    s = min(1.0, max(0.0, (x - x0) / span))
                    dx = delta * (s * s * (3.0 - 2.0 * s))
                fout.write(f'{mv.group(1)}{x + dx:.9f} {y:.9f} {z:.9f}\n')
                moved += 1
            else:
                fout.write(line)
    print(f'wrote {dst} ({dst.stat().st_size/1e6:.1f} MB), vertices={moved}')


if __name__ == '__main__':
    main()
