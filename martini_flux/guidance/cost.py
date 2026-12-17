"""Cost accounting: forward/backward counts, decodes, reward evaluations, latency, VRAM."""

from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager

import torch


class CostMeter:
    def __init__(self):
        self.counts: Counter = Counter()
        self.seconds = 0.0
        self.peak_vram_gb = 0.0

    def count(self, key: str, n: int = 1) -> None:
        self.counts[key] += int(n)

    def reset(self) -> None:
        self.counts.clear()
        self.seconds = 0.0
        self.peak_vram_gb = 0.0

    @contextmanager
    def track(self):
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            yield self
        finally:
            if cuda:
                torch.cuda.synchronize()
                self.peak_vram_gb = max(self.peak_vram_gb, torch.cuda.max_memory_allocated() / 2**30)
            self.seconds += time.perf_counter() - t0

    def snapshot(self, prefix: str = "") -> dict:
        d = {f"{prefix}{k}": int(v) for k, v in self.counts.items()}
        d[f"{prefix}seconds"] = round(self.seconds, 4)
        d[f"{prefix}peak_vram_gb"] = round(self.peak_vram_gb, 3)
        return d
