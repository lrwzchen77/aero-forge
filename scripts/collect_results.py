#!/usr/bin/env python3
"""Fetch lesson-04 baseline results from the C550 instance into remote_results/.

Usage (password only via environment variable, never stored in the repo):
    AERO_SSH_PWD=xxx python scripts/collect_results.py

Downloads the GeoPT-8L / from-scratch metrics, training histories, per-run
dataset reference metadata and logs produced under /data/aero_work.
"""
import json
import os
from pathlib import Path

import paramiko

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)

HOST = os.environ.get("AERO_SSH_HOST", "36.150.116.130")
PORT = int(os.environ.get("AERO_SSH_PORT", "32222"))
USER = os.environ.get("AERO_SSH_USER", "root+vm-dNDMfArKeoTL19q2")
PWD = os.environ.get("AERO_SSH_PWD") or os.environ["C550_PWD"]
REMOTE = os.environ.get("AERO_REMOTE", "/data/aero_work")

FILES = [
    ("runs/geopt8l_e200/metrics.json", "geopt8l_e200_metrics.json"),
    ("runs/geopt8l_e200/history.csv", "geopt8l_e200_history.csv"),
    ("runs/scratch8l_e200/metrics.json", "scratch8l_e200_metrics.json"),
    ("runs/scratch8l_e200/history.csv", "scratch8l_e200_history.csv"),
    ("runs/geopt8l_e200.log", "geopt8l_e200_run.log"),
    ("runs/scratch8l_e200.log", "scratch8l_e200_run.log"),
    ("data_np/summary.json", "dataset_meta_summary.json"),
    ("figs/training_metrics.png", "training_metrics.png"),
    ("figs/training_metrics.pdf", "training_metrics.pdf"),
    ("figs/cd_scatter.png", "cd_scatter.png"),
]

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PWD,
               timeout=25, allow_agent=False, look_for_keys=False)
sftp = client.open_sftp()

fetched = []
for rel, name in FILES:
    try:
        sftp.get(f"{REMOTE}/{rel}", str(OUT / name))
        fetched.append((rel, (OUT / name).stat().st_size))
    except FileNotFoundError:
        print(f"[skip] {rel}")

# per-run dataset metadata (sample Cd vs full-mesh Cd validation)
try:
    names = [n for n in sftp.listdir(f"{REMOTE}/data_np") if n.startswith("meta_") and n.endswith(".json")]
except FileNotFoundError:
    names = []

for n in sorted(names):
    local = OUT / "meta" / n
    local.parent.mkdir(parents=True, exist_ok=True)
    try:
        sftp.get(f"{REMOTE}/data_np/{n}", str(local))
    except FileNotFoundError:
        pass

sftp.close()
client.close()

print("=== fetched ===")
for rel, size in fetched:
    print(f"  {rel}: {size} bytes")
print(f"  per-run meta files: {len(names)}")
