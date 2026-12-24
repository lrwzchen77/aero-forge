#!/usr/bin/env bash
# 在模力方舟镜像上复用预装的沐曦 PyTorch。
set -euo pipefail
cd "$(dirname "$0")"
base=/opt/conda/bin/python
if [[ ! -x "$base" ]]; then
    echo "未找到 $base，请在课程的沐曦容器中执行。" >&2
    exit 1
fi
root=${AERO_SETUP_ROOT:-/data/aerodynamics-validation}
py="$root/env/bin/python"
mkdir -p "$root"
if [[ ! -x "$py" ]]; then
    "$base" -m venv --system-site-packages "$root/env"
fi

echo "检查 GPU、共享数据和预训练权重"
"$py" - <<'PY'
import json
from pathlib import Path
import torch
import yaml

if not torch.cuda.is_available():
    raise SystemExit("PyTorch 未检测到 GPU，请用 mx-smi 检查容器的 GPU 分配。")
torch.ones(1, device="cuda:0").sum().item()
print(torch.cuda.get_device_name(0), torch.__version__)
cfg = yaml.safe_load(Path("config.yaml").read_text())
root = Path(cfg["data_root"])
split = json.loads((Path(cfg["splits_dir"]) / (cfg["split"] + ".json")).read_text())
runs = set().union(*(split[key] for key in ("train", "val", "test")))
files = [root / cfg["model"]["pretrained"], root / "force_mom_all.csv",
         root / "baseline/DrivAer_Notchback_baseline_geometry.stl.gz"]
for run in sorted(runs):
    i = run.removeprefix("run_")
    files.extend([root / run / f"boundary_{i}.vtp", root / run / f"geo_ref_{i}.csv"])
for path in files:
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"共享文件缺失或为空，请检查数据挂载：{path}")
print(f"{cfg['split']} 划分的 {len(runs)} 辆车已就绪")
PY

# 镜像已包含 timm 的依赖，禁止 pip 替换厂商提供的 torch。
"$py" -m pip install --disable-pip-version-check --no-deps timm==1.0.32

rev=b2221543223e2442617bcd151c2c57aefb717133
src="$root/GeoPT"
if [[ ! -f "$src/models/Transolver.py" || ! -f "$src/layers/Physics_Attention.py" ]]; then
    tmp=$(mktemp -d "$root/download.XXXXXX")
    trap 'rm -f "$tmp/geopt.zip"; rmdir "$tmp"' EXIT
    wget -nv --timeout=30 --tries=3 -O "$tmp/geopt.zip" \
        "https://codeload.github.com/Physics-Scaling/GeoPT/zip/$rev"
fi

"$py" - "$src" "$rev" "${tmp:-}/geopt.zip" <<'PY'
import hashlib
import sys
import zipfile
from pathlib import Path

src, rev, archive = sys.argv[1:]
checks = {
    "models/Transolver.py": "3f4b41c42e4fddaedaa0a783381d33a9ccf756abd51fcff351f2b5a06efed3be",
    "layers/Physics_Attention.py": "5abe8468db2d92bcdc99aa54deaf6e9762c50e51dbde055c06c3bf218898cdf3",
}
for name, digest in checks.items():
    path = Path(src) / name
    if path.exists():
        data = path.read_bytes()
    else:
        with zipfile.ZipFile(archive) as z:
            data = z.read(f"GeoPT-{rev}/{name}")
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{path} 与 GeoPT {rev} 不一致，请核对源码。已有文件不会被覆盖。")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
PY

"$py" - <<'PY'
from pathlib import Path
import yaml
from train import build_model

cfg = yaml.safe_load(Path("config.yaml").read_text())
build_model(cfg, Path(cfg["geopt_path"]))
print("环境检查通过，可以运行 prepare.py。")
PY
