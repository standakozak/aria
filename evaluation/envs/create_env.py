"""Create a conda environment from an environment-*.yml file using only the channels listed in the file.

`conda env create -f` still contacts the `defaults` channels from .condarc, which fails with
CondaToSNonInteractiveError when the Anaconda Terms of Service are not accepted. This script runs
`conda create --override-channels` with the conda dependencies, then `pip install` with the pip ones.

Usage (with the Python of the conda base installation, which ships ruamel.yaml):
    $(conda info --base)/bin/python evaluation/envs/create_env.py evaluation/envs/environment-fusion.yml
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ruamel.yaml import YAML


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("yml", type=Path)
    p.add_argument("--name", help="Override the environment name from the file")
    a = p.parse_args()

    spec = YAML(typ="safe").load(a.yml.read_text())
    name = a.name or spec["name"]
    channels = [c for c in spec.get("channels", []) if c != "nodefaults"] or ["conda-forge"]
    conda_deps, pip_deps = [], []
    for dep in spec.get("dependencies", []):
        if isinstance(dep, dict):
            pip_deps += dep.get("pip", [])
        else:
            conda_deps.append(str(dep))

    conda = shutil.which("conda") or str(Path(sys.executable).parent / "conda")
    cmd = [conda, "create", "-y", "-n", name, "--override-channels"]
    for c in channels:
        cmd += ["-c", c]
    subprocess.run(cmd + conda_deps, check=True)

    if pip_deps:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("\n".join(pip_deps) + "\n")
        subprocess.run([conda, "run", "--no-capture-output", "-n", name, "python", "-m", "pip", "install", "-r", f.name],
                       check=True)
        Path(f.name).unlink()
    print(f"Created conda environment {name}")


if __name__ == "__main__":
    main()
