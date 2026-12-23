#!/usr/bin/env python3
"""Generate a local rear-overhang +50 mm candidate from the official case_2a baseline STL.gz.

Only vertices with x > x0 in vehicle parts are displaced smoothly along +X:
    dx(x) = delta * smoothstep((x - x0) / (xmax_vehicle - x0))
Domain boundary parts (domain*, CTRL_SURFACE*) and all parts with x <= x0 stay
unchanged; triangle and vertex ordering is preserved for --ordered-stl checks.
"""
import gzip
import re
import sys
from pathlib import Path

VERTEX = re.compile(r'^(\s*vertex\s+)([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$')
SOLID = re.compile(r'^\s*solid\s+(.*?)\s*$')
EXCLUDE = ('domain', 'ctrl_surface')


def is_excluded(name):
    k = name.lower().replace('_', '')
    return any(k.startswith(e) for e in EXCLUDE)


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    delta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.050
    x0 = float(sys.argv[4]) if len(sys.argv) > 4 else 3.610
    xmax = float(sys.argv[5]) if len(sys.argv) > 5 else 3.805

    opener = gzip.open if src.suffix == '.gz' else open
    cur = ''
    moved = 0
    total = 0
    with opener(src, 'rt', errors='replace') as fin, open(dst, 'w') as fout:
        for line in fin:
            ms = SOLID.match(line)
            if ms:
                cur = ms.group(1)
                fout.write(line)
                continue
            mv = VERTEX.match(line)
            if mv:
                total += 1
                x = float(mv.group(2))
                if not is_excluded(cur) and x > x0:
                    s = min(1.0, (x - x0) / (xmax - x0))
                    dx = delta * s * s * (3.0 - 2.0 * s)
                    fout.write(f'{mv.group(1)}{x + dx:.9f} {mv.group(3)} {mv.group(4)}\n')
                    moved += 1
                else:
                    fout.write(line)
            else:
                fout.write(line)
    print(f'wrote {dst}: {dst.stat().st_size/1e6:.1f} MB, vertices={total}, moved={moved}')


if __name__ == '__main__':
    main()
