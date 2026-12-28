"""Runs a step on a machine of local.toml: remote.py MACHINE [--busy-ok] SCRIPT [ARGUMENTS]

    remote.py spark training/train.py small

Copies the code and the data to the machine's folder, runs it there with uv, and brings
back models/. It touches nothing outside that folder but the caches of uv and Hugging Face.
Without uv there, it installs it in the folder. It stops if the
GPU is in use, unless --busy-ok.
"""

import subprocess
import sys

from common import ROOT
from config import LOCAL

arguments = sys.argv[1:]
busy_ok = "--busy-ok" in arguments
name, *command = [a for a in arguments if a != "--busy-ok"]
machine = LOCAL["machines"][name]
host, folder = machine["ssh"], machine["dir"]


def ssh(script: str, **options):
    return subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", host, script], check=True, **options)


if not busy_ok:
    # The average of a few seconds: one reading says little.
    used = ssh("for i in 1 2 3 4 5; do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; sleep 1; done",
               capture_output=True, text=True).stdout.split()
    average = sum(map(int, used)) / len(used)
    if average > 30:
        raise SystemExit(f"{name}: the GPU is {average:.0f}% in use. Wait, or add --busy-ok to share it.")
ssh(f"mkdir -p {folder}/models")
subprocess.run(["rsync", "-a", "--delete", "--exclude=.venv", "--exclude=.git", "--exclude=/models", "--exclude=/local.toml", "--exclude=.env",
                "--exclude=__pycache__", "--filter=P .uv", "--filter=P .venv", f"{ROOT}/", f"{host}:{folder}/"], check=True)
ssh(f"""cd {folder} && export UV_PROJECT_ENVIRONMENT=.venv
export PATH=$PWD/.uv:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.10.0/install.sh | env UV_INSTALL_DIR=$PWD/.uv UV_NO_MODIFY_PATH=1 sh
nice -n 10 uv run --group train python {' '.join(command)}""")
subprocess.run(["rsync", "-a", f"{host}:{folder}/models/", f"{ROOT}/models/"], check=True)
