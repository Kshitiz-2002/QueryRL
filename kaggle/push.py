"""Send one run to Kaggle (always private).

    python kaggle/push.py smoke "python -m queryrl.smoke --out outputs/smoke"
    python kaggle/push.py sft "<commands for GPU 0>" "<commands for GPU 1>"

Afterwards:  kaggle kernels status <user>/queryrl-smoke
             kaggle kernels output <user>/queryrl-smoke -p outputs/kaggle-smoke
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

BUILD = Path("kaggle/build")


def kaggle(*args, check=True):
    return subprocess.run([sys.executable, "-m", "kaggle", *args], check=check,
                          capture_output=True, text=True)


def main():
    name, *queues = sys.argv[1:]
    user = next(line.split(":", 1)[1].strip()
                for line in kaggle("config", "view").stdout.splitlines() if "username" in line)
    if BUILD.exists():
        shutil.rmtree(BUILD)
    data, kernel = BUILD / "dataset", BUILD / "kernel"
    kernel.mkdir(parents=True)
    # Only committed code, plus the processed data, which is not in git.
    data.mkdir()
    subprocess.run(["git", "archive", "-o", str(BUILD / "src.zip"), "HEAD"], check=True)
    shutil.unpack_archive(BUILD / "src.zip", data)
    shutil.copytree("data/processed", data / "data/processed")
    (data / "jobs.json").write_text(json.dumps([[q] for q in queues]))
    slug = f"{user}/queryrl-{name}-src"
    (data / "dataset-metadata.json").write_text(json.dumps(
        {"id": slug, "title": f"queryrl-{name}-src", "licenses": [{"name": "Apache 2.0"}]}))
    # `datasets create` is private unless --public is given.
    created = kaggle("datasets", "create", "-p", str(data), "-r", "zip", check=False)
    if created.returncode or "already" in created.stdout:
        kaggle("datasets", "version", "-p", str(data), "-r", "zip", "-m", "update")
    shutil.copy("kaggle/run.py", kernel / "run.py")
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/queryrl-{name}", "title": f"queryrl-{name}", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [slug],
    }))
    print(kaggle("kernels", "push", "-p", str(kernel), "--accelerator", "NvidiaTeslaT4").stdout)


if __name__ == "__main__":
    main()
