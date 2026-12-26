"""Runs on Kaggle. Installs the uploaded repo, then runs one job per GPU. No logic here."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

source = next(Path("/kaggle/input").rglob("jobs.json")).parent
work = Path("/kaggle/working/queryrl")
shutil.copytree(source, work, dirs_exist_ok=True)
os.chdir(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[train]"], check=True)

queues = json.loads(Path("jobs.json").read_text())  # one list of commands per GPU
running = [
    subprocess.Popen(" && ".join(commands), shell=True,
                     env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
    for gpu, commands in enumerate(queues)
]
codes = [p.wait() for p in running]
if any(codes):
    raise SystemExit(f"a job failed: {codes}")
