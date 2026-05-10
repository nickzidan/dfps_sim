"""ctypes wrapper for Linux perf_event_open — reads INSTRUCTIONS and CPU_CYCLES counters.

NOTE: This module only works on Linux with appropriate permissions (CAP_PERFMON or perf_event_paranoid <= 1).
On macOS/Windows it will raise RuntimeError at import-time usage.
"""

import ctypes
import ctypes.util
import struct
import os
import sys

# perf_event_attr constants
PERF_TYPE_HARDWARE = 0
PERF_COUNT_HW_CPU_CYCLES = 0
PERF_COUNT_HW_INSTRUCTIONS = 1

# perf_event_open syscall number (x86_64)
_NR_PERF_EVENT_OPEN = 298


class _PerfEventAttr(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("wakeup_events", ctypes.c_uint32),
        ("bp_type", ctypes.c_uint32),
        ("bp_addr", ctypes.c_uint64),
        ("bp_len", ctypes.c_uint64),
    ]


def _perf_event_open(attr, pid, cpu, group_fd, flags):
    if sys.platform != "linux":
        raise RuntimeError("perf_event_open is only available on Linux")
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    fd = libc.syscall(_NR_PERF_EVENT_OPEN, ctypes.byref(attr), pid, cpu, group_fd, flags)
    if fd < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, f"perf_event_open failed: {os.strerror(errno)}")
    return fd


class PerfCounter:
    """Read a single HW performance counter for the calling thread."""

    def __init__(self, event: int = PERF_COUNT_HW_INSTRUCTIONS, cpu: int = -1):
        attr = _PerfEventAttr()
        attr.type = PERF_TYPE_HARDWARE
        attr.size = ctypes.sizeof(attr)
        attr.config = event
        attr.flags = 0
        self._fd = _perf_event_open(attr, pid=0, cpu=cpu, group_fd=-1, flags=0)

    def read(self) -> int:
        data = os.read(self._fd, 8)
        return struct.unpack("Q", data)[0]

    def close(self):
        os.close(self._fd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def read_ipc(n_instructions_counter: PerfCounter, n_cycles_counter: PerfCounter) -> float:
    """Compute IPC from two open counters."""
    instr = n_instructions_counter.read()
    cycles = n_cycles_counter.read()
    return instr / cycles if cycles > 0 else 0.0
