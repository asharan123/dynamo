# SPDX-License-Identifier: Apache-2.0
"""Capture GPU/runtime/network facts without allocating GPUs or downloading weights."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess


def command(argv):
    if not shutil.which(argv[0]):
        return dict(argv=argv, available=False)
    try:
        p = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        return dict(argv=argv, available=True, returncode=p.returncode, output=p.stdout)
    except subprocess.TimeoutExpired:
        return dict(argv=argv, available=True, error="timeout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--model-revision", help="Immutable checkpoint revision, if known")
    parser.add_argument("--runtime-image", help="Container image with immutable digest, if known")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    packages = {}
    for name in ("torch", "vllm", "ai-dynamo", "aisimulate", "nixl", "aiperf"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    facts = dict(host=platform.node(), platform=platform.platform(), python=platform.python_version(),
                 packages=packages, commands=[command(c) for c in (
                     ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,pci.bus_id,uuid", "--format=csv"],
                     ["nvidia-smi", "topo", "-m"], ["ip", "-details", "link", "show"],
                     ["fi_info", "-l"], ["ibv_devinfo"], ["lspci", "-nn"],
                 )])
    facts["operator_supplied_identity"] = dict(model_revision=args.model_revision, runtime_image=args.runtime_image)
    if os.environ.get("SLURM_JOB_ID"):
        facts["allocation"] = command(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]])
    if args.model_config:
        data = args.model_config.read_bytes()
        facts["model_config"] = dict(path=str(args.model_config), sha256=hashlib.sha256(data).hexdigest(),
                                     config=json.loads(data))
    destination = args.out / f"inventory-{platform.node()}.json"
    if destination.exists():
        parser.error(f"Refusing to replace existing inventory: {destination}")
    destination.write_text(json.dumps(facts, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
