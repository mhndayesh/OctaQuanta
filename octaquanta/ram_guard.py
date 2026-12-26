"""
ram_guard.py
============
OS-level hard host-RAM cap (default **40.0 GiB**) so no script or model loader
in this repo can ever eat all 64 GB of system RAM or crash Windows.

On Windows: uses `kernel32.CreateJobObjectW` + `SetInformationJobObject`
(`JobObjectExtendedLimitInformation = 9`) with:
  - `JOB_OBJECT_LIMIT_PROCESS_MEMORY` (`0x00000100`)
  - `JOB_OBJECT_LIMIT_JOB_MEMORY`     (`0x00000200`)
  - `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (`0x00002000`)

Any allocation past `max_gb` immediately fails with `MemoryError` (instead of
thrashing pagefile / freezing Windows!).
"""

from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
from ctypes import wintypes
from typing import Dict, Optional

DEFAULT_MAX_RAM_GB = 40.0
_JOB_HANDLE: Optional[int] = None
_ACTIVE_CAP_GB: Optional[float] = None


if sys.platform == "win32":
    _JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
    _JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    _JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
    ]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    _kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    _psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD
    ]


def enforce_ram_cap(max_gb: float = DEFAULT_MAX_RAM_GB, kill_on_close: bool = True) -> Dict[str, object]:
    """Enforce a hard OS-level process + job RAM cap in GiB (idempotent per process)."""
    global _JOB_HANDLE, _ACTIVE_CAP_GB
    limit_bytes = int(float(max_gb) * (1024 ** 3))

    if _ACTIVE_CAP_GB is not None:
        return {"enforced": True, "cap_gb": _ACTIVE_CAP_GB, "backend": "win32_job" if sys.platform == "win32" else "rlimit_as", "reused": True}

    if sys.platform == "win32":
        job = _kernel32.CreateJobObjectW(None, None)
        if not job:
            err = ctypes.get_last_error()
            return {"enforced": False, "cap_gb": max_gb, "backend": "win32_job", "error": f"CreateJobObjectW failed: {err}"}

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        flags = _JOB_OBJECT_LIMIT_PROCESS_MEMORY | _JOB_OBJECT_LIMIT_JOB_MEMORY
        if kill_on_close:
            flags |= _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        info.BasicLimitInformation.LimitFlags = flags
        info.ProcessMemoryLimit = limit_bytes
        info.JobMemoryLimit = limit_bytes

        ok = _kernel32.SetInformationJobObject(
            job, _JOB_OBJECT_EXTENDED_LIMIT_INFO, ctypes.byref(info), ctypes.sizeof(info)
        )
        if not ok:
            err = ctypes.get_last_error()
            return {"enforced": False, "cap_gb": max_gb, "backend": "win32_job", "error": f"SetInformationJobObject failed: {err}"}

        ok = _kernel32.AssignProcessToJobObject(job, _kernel32.GetCurrentProcess())
        if not ok:
            err = ctypes.get_last_error()
            return {"enforced": False, "cap_gb": max_gb, "backend": "win32_job", "error": f"AssignProcessToJobObject failed: {err}"}

        _JOB_HANDLE = job
        _ACTIVE_CAP_GB = float(max_gb)
        return {"enforced": True, "cap_gb": _ACTIVE_CAP_GB, "backend": "win32_job", "reused": False}

    # POSIX fallback
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
        _ACTIVE_CAP_GB = float(max_gb)
        return {"enforced": True, "cap_gb": _ACTIVE_CAP_GB, "backend": "rlimit_as", "reused": False}
    except Exception as e:
        return {"enforced": False, "cap_gb": max_gb, "backend": "rlimit_as", "error": str(e)}


def get_ram_usage_gb() -> Dict[str, float]:
    """Return current process private/RSS RAM and system free/total RAM in GiB."""
    gb = float(1024 ** 3)
    if sys.platform == "win32":
        pmc = _PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        _psapi.GetProcessMemoryInfo(_kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)

        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        _kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))

        return {
            "proc_private_gb": round(pmc.PrivateUsage / gb, 2),
            "proc_peak_commit_gb": round(pmc.PeakPagefileUsage / gb, 2),
            "proc_rss_gb": round(pmc.WorkingSetSize / gb, 2),
            "sys_free_gb": round(ms.ullAvailPhys / gb, 2),
            "sys_total_gb": round(ms.ullTotalPhys / gb, 2),
        }
    if sys.platform == "linux":
        tot_kb = avail_kb = 0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        tot_kb = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
        except Exception:
            pass
        return {
            "proc_private_gb": 0.0,
            "proc_peak_commit_gb": 0.0,
            "proc_rss_gb": 0.0,
            "sys_free_gb": round(avail_kb / (1024 ** 2), 2),
            "sys_total_gb": round(tot_kb / (1024 ** 2), 2),
        }
    if sys.platform == "darwin":
        tot_b = 0
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip()
            tot_b = int(out)
        except Exception:
            pass
        return {
            "proc_private_gb": 0.0,
            "proc_peak_commit_gb": 0.0,
            "proc_rss_gb": 0.0,
            "sys_free_gb": 0.0,
            "sys_total_gb": round(tot_b / gb, 2),
        }
    return {"proc_private_gb": 0.0, "proc_peak_commit_gb": 0.0, "proc_rss_gb": 0.0, "sys_free_gb": 0.0, "sys_total_gb": 0.0}


def _self_test() -> None:
    res = enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    stats = get_ram_usage_gb()
    print(f"[1] enforce_ram_cap(40.0): {res}")
    print(f"    RAM stats: {stats}")
    assert res["enforced"], f"Failed to enforce RAM cap: {res}"

    # Verify real OS enforcement with a 512 MiB child subprocess trying to allocate 1 GiB
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    code = (
        f"import sys; sys.path.insert(0, {repo_root!r}); "
        "from octaquanta.ram_guard import enforce_ram_cap; "
        "r = enforce_ram_cap(0.5); "
        "assert r['enforced'], r; "
        "\ntry:\n"
        "    x = bytearray(1024 * 1024 * 1024)\n"
        "    print('FAIL_NO_MEMORY_ERROR')\n"
        "    sys.exit(2)\n"
        "except MemoryError:\n"
        "    print('PASS_BLOCKED_BY_OS_MEMORY_ERROR')\n"
        "    sys.exit(0)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    print(f"[2] 512 MiB cap test rc={proc.returncode} out={proc.stdout.strip()!r} err={proc.stderr.strip()!r}")
    assert proc.returncode == 0 and "PASS_BLOCKED_BY_OS_MEMORY_ERROR" in proc.stdout, "OS RAM cap did NOT block 1 GiB alloc!"
    print("ALL RAM GUARD TESTS PASSED!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        _self_test()
