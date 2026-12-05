# SPDX-License-Identifier: Apache-2.0
"""Measure inter-node GPU transfers on an allocated TP-4 topology using torchrun.

This measures NCCL P2P over the transport the site configures. It does not assert
that NCCL selected Slingshot RDMA, NIXL equivalence, or max-min fairness.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import platform
import statistics
import time


def edges(pattern, nodes, tp=4):
    expected = 3 if pattern == "incast" else 2
    if nodes != expected:
        raise ValueError(f"{pattern} requires exactly {expected} nodes with {tp} GPUs each")
    node_pairs = {"pair": [(0, 1)], "incast": [(0, 2), (1, 2)],
                  "duplex": [(0, 1), (1, 0)]}[pattern]
    return [(s * tp + shard, d * tp + shard) for s, d in node_pairs for shard in range(tp)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", choices=("pair", "incast", "duplex"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New rank-zero output file on shared storage")
    parser.add_argument("--sizes-mib", type=int, nargs="+", default=[16, 256, 1024, 4096])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 3 or args.warmup < 1 or min(args.sizes_mib) < 1:
        parser.error("Positive sizes, at least one warmup and three repetitions are required")
    import torch
    import torch.distributed as dist

    local = int(os.environ["LOCAL_RANK"])
    if int(os.environ["LOCAL_WORLD_SIZE"]) != 4:
        parser.error("Launch with --nproc-per-node=4")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        plan = edges(args.pattern, world // 4)
        gpu = torch.cuda.get_device_properties(local)
        identity = dict(rank=rank, host=platform.node(), local_rank=local, gpu=gpu.name,
                        memory_bytes=gpu.total_memory, torch=torch.__version__,
                        cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                        transport_environment={k: v for k, v in os.environ.items()
                                               if k.startswith(("NCCL_", "FI_", "UCX_"))})
        identities = [None] * world
        dist.all_gather_object(identities, identity)
        hosts = [identities[i * 4]["host"] for i in range(world // 4)]
        if len(set(hosts)) != world // 4 or any(
            identities[i]["host"] != hosts[i // 4] for i in range(world)
        ):
            raise RuntimeError("Ranks do not describe distinct four-GPU nodes")
        if any("A100" not in x["gpu"] or "SXM" not in x["gpu"] or
               not 38 * 2**30 <= x["memory_bytes"] <= 41 * 2**30 for x in identities):
            raise RuntimeError("This campaign requires A100 SXM 40 GB on every rank")
        exists = torch.tensor([int(args.out.exists()) if rank == 0 else 0], device="cuda")
        dist.all_reduce(exists)
        if exists.item():
            raise RuntimeError(f"Refusing to replace {args.out}")
        result = dict(pattern=args.pattern, tp=4, edges=plan, identities=identities,
                      units="decimal GB/s; MiB input sizes", samples=[],
                      qualification="NCCL P2P; Slingshot transport requires independent log verification")
        for size in args.sizes_mib:
            shard_bytes = size * 2**20 // 4
            outgoing = [(s, d) for s, d in plan if s == rank]
            incoming = [(s, d) for s, d in plan if d == rank]
            required = shard_bytes * (bool(outgoing) + len(incoming))
            free, _ = torch.cuda.mem_get_info()
            can_fit = torch.tensor([int(required < free * 0.8)], device="cuda")
            dist.all_reduce(can_fit, op=dist.ReduceOp.MIN)
            if not can_fit.item():
                raise RuntimeError(f"Insufficient free memory for {size} MiB transfers")
            send = torch.full((shard_bytes,), rank % 251, dtype=torch.uint8, device="cuda") if outgoing else None
            receives = {s: torch.empty(shard_bytes, dtype=torch.uint8, device="cuda") for s, _ in incoming}
            elapsed = []
            per_rank = []
            for repeat in range(args.warmup + args.repeats):
                torch.cuda.synchronize()
                dist.barrier()
                started = time.perf_counter()
                operations = [dist.P2POp(dist.isend, send, d) for _, d in outgoing]
                operations += [dist.P2POp(dist.irecv, receives[s], s) for s, _ in incoming]
                for request in dist.batch_isend_irecv(operations):
                    request.wait()
                torch.cuda.synchronize()
                duration = time.perf_counter() - started
                durations = [None] * world
                dist.all_gather_object(durations, duration)
                if repeat >= args.warmup:
                    elapsed.append(max(durations))
                    per_rank.append(durations)
            correct = all(bool(torch.all(buffer == s % 251).item()) for s, buffer in receives.items())
            correct_all = torch.tensor([int(correct)], device="cuda")
            dist.all_reduce(correct_all, op=dist.ReduceOp.MIN)
            if not correct_all.item():
                raise RuntimeError("Transfer payload validation failed")
            pairs = len(plan) // 4
            row = dict(size_mib_per_worker=size, bytes_per_tp_rank=shard_bytes,
                       seconds=elapsed, per_rank_seconds=per_rank,
                       median_seconds=statistics.median(elapsed),
                       aggregate_GBps=pairs * size * 2**20 / statistics.median(elapsed) / 1e9,
                       payload_verified=True)
            result["samples"].append(row)
            if rank == 0:
                print(json.dumps(row), flush=True)
            del send, receives
            torch.cuda.empty_cache()
        if rank == 0:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
