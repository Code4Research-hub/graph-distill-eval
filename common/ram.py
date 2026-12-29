"""Host-RAM helpers shared by adapters whose originals build big dense matrices (guards predict an OOM only when a matrix ALONE cannot fit)."""
from __future__ import annotations


class PredictedMemoryError(MemoryError):
    """Raised by OUR guard before the original runs (oom_type PredictedMemoryError); a real allocation failure stays a plain MemoryError."""


def total_ram_bytes():
    """RAM this process can use at most: the smaller of the machine's MemTotal and a container (cgroup v2/v1) limit."""
    cands = []
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                cands.append(int(line.split()[1]) * 1024)
    except OSError:
        pass
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(f).read().strip()
            if v.isdigit() and int(v) < 1 << 60:
                cands.append(int(v))
        except OSError:
            pass
    return min(cands) if cands else None


def gib(b):
    return f"{b / 2**30:.1f} GiB" if b >= 2**30 else f"{b / 2**20:.2f} MiB"
