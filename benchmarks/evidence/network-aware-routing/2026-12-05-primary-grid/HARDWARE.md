<!-- SPDX-License-Identifier: Apache-2.0 -->

# Remote A100 40 GB and transfer collection

Run the inventory first inside the actual serving container/environment on an
allocated GPU node. It needs Python 3.10+ and standard site inspection utilities;
missing optional utilities are recorded. It does not install packages, download
weights, reserve GPUs, or launch serving. Keep the existing site's NCCL/OFI setup.

From the Dynamo checkout:

```bash
export HPN_TOOLS="$PWD/benchmarks/evidence/network-aware-routing/2026-12-05-primary-grid"
export HPN_RUN=/absolute/shared/path/to/a/new/hpn-measurements
python "$HPN_TOOLS/hardware_inventory.py" --out "$HPN_RUN"
```

If the model is already present, add `--model-config /path/to/Qwen3-32B/config.json`.
Add `--model-revision <immutable-commit>` and `--runtime-image <image@sha256:...>`
when known; these are recorded as operator-supplied identities, not verified facts.
Keep its immutable checkpoint revision or local snapshot identity alongside the
inventory. A config hash does not establish the weights revision. Send the
inventory JSON back to the agent to resolve collection inputs from observed
facts. It includes host and interface identities, so review it before publishing.

## TP-4 GPU transfer probe

`transfer_probe.py` requires CUDA PyTorch with NCCL and the site's working
inter-node GPU communication stack. It verifies four A100 SXM 40 GB GPUs per
node. `pair` and `duplex` need two distinct nodes; `incast` needs three. Each
logical worker's transfer is evenly sharded across four GPU ranks. Sizes are
16 MiB, 256 MiB, 1 GiB and 4 GiB **per worker**, with three warmups and ten
recorded repetitions. The 4 GiB case matches a cold 16,384-token Qwen3-32B KV
transfer with 262,144 bytes per token. Contents are checked after timing.

The script uses NCCL point-to-point, which can select different transports.
These are GPU transfer microbenchmarks; their results do not qualify NIXL or
the actual serving connector. Incast reports aggregate transfer completion,
not a fairness estimate or each flow's completion time. Duplex reports the sum
of both directions; divide by two only when interpreting symmetric traffic.
Each sample retains per-rank durations and uses the maximum across ranks as
the round duration; it includes host submission and device synchronization.

Inside an existing two-node Slurm allocation with a shared checkout/output path,
use one launcher task per node. Set account, partition, container and CPU binding
through your site's allocation workflow. The following does not request a new
allocation:

```bash
export HPN_MASTER="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
mkdir -p "$HPN_RUN/pair-logs"
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV
export NCCL_DEBUG_FILE="$HPN_RUN/pair-logs/nccl.%h.%p.log"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --gpus-per-node=4 --gpu-bind=none \
  torchrun --nnodes=2 --nproc-per-node=4 --max-restarts=0 \
  --rdzv-backend=c10d --rdzv-endpoint="$HPN_MASTER:29500" \
  --rdzv-id="$SLURM_JOB_ID-pair" \
  "$HPN_TOOLS/transfer_probe.py" --pattern pair --out "$HPN_RUN/pair.json"
```

For duplex, use a fresh log directory, rendezvous ID and output filename, and
change `--pattern duplex`. For incast, use a three-node allocation and set
`--nodes=3 --ntasks=3 --nnodes=3 --pattern incast`, again with fresh logs/output.
Run each pattern in at least three separate launches to inspect variation.
Run `hardware_inventory.py` once per allocated node as well. The tools refuse to
overwrite existing JSON evidence. Keep process stderr/stdout and all NCCL logs.

Identify the actual NIC/provider and GPU-to-NIC mapping from the inventory and
NCCL NET logs before calling this a Slingshot measurement. Socket fallback is
a separate result, not Slingshot RDMA evidence. The probe does not set a network
provider or alter site transport configuration. Repeat with the intended rank
placement to assess the nominal 2–2, 3–1 and single-NIC bandwidth assumptions.
See [PyTorch P2P semantics](https://docs.pytorch.org/docs/2.9/distributed.html#torch.distributed.batch_isend_irecv)
and [NCCL logging controls](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-debug-file).

**Validation status:** CPU topology checks and CLI parsing pass locally. GPU,
multi-node and Slingshot execution remain untested until run on the target.

## Actual model forward timing: staged collection

The existing simulations use A100 80 GB operation measurements. Neither the
nominal 40 GB system overlay nor a bandwidth ratio turns those into measured
40 GB forward timings. Do not replace the simulator tables with TTFT or the
network probe output.

Follow the AISimulate checkout's canonical
`docs/perf-model/fpm-self-service/implementation.md` six-stage procedure.
`onboarding-checkpoint.json` records stage 1 and separate pending prefill/decode
TP-4 configurations. Resume it first using a source-compatible AISimulate:

```bash
aisimulate onboard resume --checkpoint "$HPN_TOOLS/onboarding-checkpoint.json"
aisimulate onboard --help
aisimulate onboard init --help
```

The inventory and checkpoint/model metadata resolve the next step. The runtime
version, immutable checkpoint pin, dtype/quantization, CUDA graph settings,
target specification and collection executor must describe the actual remote
deployment. The packaged `a100_sxm` specification describes 80 GB; the existing
nominal overlay is evidence of a sensitivity configuration, not a measured
40 GB hardware profile. Resolve target capacity/topology explicitly.

Prepare and review **separate** prefill and decode TP-4 inputs with their exact
worker settings. The study used prefill token budget 40,960, decode token budget
2,048, sequence bound 256 and memory fraction 0.90; these are simulation inputs,
not verified remote settings. Inspect runtime support before choosing them.
Per the repository onboarding procedure, exact draft profile acceptance is
required before collection; no profile has been marked accepted in this branch.

After those inputs are resolved, the agent will use `onboard plan`, preview
`onboard collect-fpm`, verify bounded prefill/decode collection, collect the
needed batch/token/cache coordinates and initialized-worker memory evidence,
validate collection, and finalize fresh simulation inputs. Every step updates
the checkpoint with its actual result. The new direct-FPM timings need their
own replay integration/coverage checks; this branch does not silently replace
the current op-level timing provider. Matched serving validation is a separate
accuracy check. TTFT SLO remains undecided.

## Reproduce the nominal simulation study

Use matching AISimulate `edcbc713ed65bf1c66a2fb3969523ee3cf77fc1a` and this Dynamo
branch. The harness expects `<root>/dynamo` and `<root>/aisimulate` and builds
`<root>/.hpn-venv`. Here the Dynamo checkout is nested inside AISimulate and the
existing `aisimulate -> .` symlink provides that layout. On a different layout,
set up sibling checkouts as documented in `lib/mocker/examples/hpn_calibration/README.md`.

Create a fresh neighboring directory and copy only `study.py` and `summarize.py`
into it before reproducing; retained results bind the original source and
binary hashes and will reject reuse with a new checkout/build. Keep the directory
at the same depth under `benchmarks/evidence/network-aware-routing/`.

`study.py` locates AISimulate in the Dynamo checkout's parent, matching this
experiment machine. Reproduce in that nested layout (`<ais-root>/dynamo`, with
`<ais-root>/aisimulate -> .`) or adapt the two checkout constants in a fresh
copy of this evidence directory. The existing harness setup script supports
the symlink layout. First prepare and build a single-request config, then
execute the study. Run from this evidence directory:

```bash
python - <<'PY'
import study
config = study.prepare()
config['trace'] = str(study.DYNAMO / 'lib/mocker/examples/hpn_calibration/single_16k.jsonl')
config['out_dir'] = 'smoke'
study.save(study.HERE / 'smoke.json', config)
PY
bash ../../../../lib/mocker/examples/hpn_calibration/run_hpn.sh "$PWD/smoke.json"
python study.py all --jobs 4 --requests 1000
python summarize.py
```

Use a fresh evidence directory when binary, script, overlay, source or input
hashes change. Existing evidence is rejected rather than reused after a change.
The current source hashes identify the actual measured source before this
evidence-only commit. `cases/` retains raw records locally and is ignored by Git;
tracked JSONL/JSON/CSV evidence contains the summaries and provenance.
