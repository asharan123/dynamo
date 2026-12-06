# SPDX-License-Identifier: Apache-2.0
"""Rerun primary + supplemental CPU simulations in a fresh directory."""

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "2026-12-05-primary-grid"
DYNAMO = HERE.parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Must not already exist")
    parser.add_argument("--ais-root", type=Path, default=DYNAMO.parent)
    parser.add_argument("--python", type=Path, help="Python in the run_hpn-created environment")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--run", action="store_true", help="Execute; omission only prints the plan")
    parser.add_argument("--smoke", action="store_true", help="With --run, check fresh-directory wiring on two paired cases")
    args = parser.parse_args()
    ais = args.ais_root.resolve()
    python = (args.python or ais / ".hpn-venv/bin/python").absolute()
    out = args.output_dir.resolve()
    plan = dict(ais_root=str(ais), dynamo_root=str(DYNAMO), python=str(python), output=str(out),
                primary_configurations=432, primary_runs=1296, supplemental_runs=616,
                capacity="Fresh 18-workload three-seed search with doubled-horizon checks",
                source_files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              (ARCHIVE / "study.py", HERE / "experiments.py", HERE / "analyze.py", HERE / "build_report.py", Path(__file__))},
                driver_python=sys.version)
    print(json.dumps(plan, indent=2), flush=True)
    if not args.run:
        return
    if out.exists() or args.jobs < 1:
        parser.error("Use a fresh output directory and at least one job")
    if importlib.util.find_spec("matplotlib") is None:
        parser.error("Invoke reproduce.py with the matching environment's Python, which must include matplotlib")
    revision = subprocess.check_output(["git", "-C", str(ais), "rev-parse", "HEAD"], text=True).strip()
    if revision != "edcbc713ed65bf1c66a2fb3969523ee3cf77fc1a":
        parser.error("This study requires AISimulate edcbc713; use a separate checkout/worktree")
    stamp = Path(str(python.parent.parent) + ".source")
    if not stamp.exists() or stamp.read_text().strip() != revision:
        parser.error("First build the matching environment with run_hpn.sh; its source stamp must match")
    # Establish the actual environment paths used by the embedded interpreter.
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env["PYTHONPATH"] = subprocess.check_output(
        [str(python), "-E", "-c", "import sys; print(':'.join(p for p in sys.path[1:] if p))"], text=True).strip()
    env["PYO3_PYTHON"] = str(python)
    env["HPN_AISIMULATE_SOURCE"] = revision
    env["HPN_DYNAMO_SOURCE"] = subprocess.check_output(["git", "-C", str(DYNAMO), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([str(python), "-E", "-c",
                    "import importlib.util; import aisimulate_core.sdk; assert importlib.util.find_spec('matplotlib') is not None"], check=True)
    out.mkdir(parents=True)
    (out / "reproduction-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    with (out / "build.log").open("w") as log:
        subprocess.run(["cargo", "build", "--release", "-p", "dynamo-mocker", "--features", "ais-live",
                        "--example", "hpn_replay"], cwd=DYNAMO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    # Reuse the original canonical config preparation, with explicit checkout roots.
    primary = load("reproduced_primary", ARCHIVE / "study.py")
    primary.AIS, primary.DYNAMO = ais, DYNAMO
    template = primary.prepare()
    systems = ARCHIVE / "systems"
    primary.HERE = out / "primary"
    primary.HERE.mkdir()
    (primary.HERE / "systems").symlink_to(systems, target_is_directory=True)
    shutil.copy2(ARCHIVE / "study.py", primary.HERE / "study.py")
    primary.prepare = lambda: deepcopy(template)
    primary.environment = lambda: dict(env)
    study = primary.Study(argparse.Namespace(requests=1000, jobs=args.jobs))
    extended = load("reproduced_supplemental", HERE / "experiments.py")
    smoke_task = extended.matrix()[0]
    extended.primary, extended.PRIMARY, extended.HERE = primary, primary.HERE, out / "supplemental"
    extended.HERE.mkdir()
    if args.smoke:
        runner = extended.Runner()
        results = [runner.run(dict(smoke_task, weight=weight)) for weight in (0, 1)]
        analysis = load("smoke_analysis", HERE / "analyze.py")
        reduced = [analysis.reduce_run(row, extended.HERE) for row in results]
        pairs = analysis.pair(reduced)
        assert len(pairs) == 1 and all(r["summary"]["requests"] == 1000 for r in results)
        (out / "smoke-validation.json").write_text(json.dumps(dict(status="passed", paired_cases=2,
            comparison=pairs[0], plan=plan), indent=2) + "\n")
        print("Fresh-directory native smoke passed:", out, flush=True)
        return
    study.saturation()
    study.grid()
    original_argv = sys.argv
    try:
        sys.argv = ["experiments.py", "--jobs", str(args.jobs)]
        extended.main()
        analysis = load("reproduced_analysis", HERE / "analyze.py")
        analysis.PRIMARY, analysis.HERE = primary.HERE, extended.HERE
        sys.argv = ["analyze.py"]
        analysis.main()
        report = load("reproduced_report", HERE / "build_report.py")
        report.HERE = extended.HERE
        report.main()
    finally:
        sys.argv = original_argv
    print("Complete CPU reproduction:", out, flush=True)


if __name__ == "__main__":
    main()
