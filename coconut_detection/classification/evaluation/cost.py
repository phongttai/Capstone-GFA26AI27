"""Parameters, FLOPs (torch.utils.flop_counter: a multiply-add counts as 2 FLOPs) and latency of a classifier at
its input size, batch 1, on the current device (docs/baseline_decision.md B: "tham số, FLOPs, FPS")."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from shared.run import environment


@torch.no_grad()
def classifier_cost(model: torch.nn.Module, image_size: int, device: str, warmup: int = 10, repeats: int = 50) -> dict:
    model = model.eval().to(device)
    x = torch.zeros(1, 3, image_size, image_size, device=device)
    with FlopCounterMode(display=False) as fc:
        model(x)
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    for _ in range(warmup):
        model(x)
    sync()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(x)
        sync()
        ts.append(time.perf_counter() - t0)
    return {"params_m": sum(p.numel() for p in model.parameters()) / 1e6, "gflops": fc.get_total_flops() / 1e9,
            "input": [1, 3, image_size, image_size], "device": environment().get("gpu", "cpu"),
            "latency_ms": {"mean": float(np.mean(ts) * 1e3), "median": float(np.median(ts) * 1e3)},
            "fps": 1.0 / float(np.mean(ts))}
