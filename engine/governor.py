"""Process budgets, Windows GPU attribution and hysteresis for desktop workloads."""

import asyncio
import ctypes as C
import os
import re
import time
from collections import defaultdict, deque
from contextlib import suppress

import psutil

from .config import HIDDEN


class CpuBudget:
    """One Windows Job Object shared by all native inference children."""

    def __init__(self, percent):
        self.job = None
        self.mode = "thread limits"
        self.processes = {}
        self.owners = {}
        self.percent = percent
        if os.name != "nt":
            return
        self.kernel = C.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.restype = C.c_void_p
        self.kernel.OpenProcess.restype = C.c_void_p
        handle = self.kernel.CreateJobObjectW(None, None)
        if handle:
            self.job = C.c_void_p(handle)
            # JobObjectCpuRateControlInformation, ENABLE | HARD_CAP, hundredths of one percent.
            spec = (C.c_uint32 * 2)(5, int(percent * 100))
            if self.kernel.SetInformationJobObject(self.job, 15, C.byref(spec), C.sizeof(spec)):
                self.mode = "Windows hard cap"
                # Close orphaned workers as well if the service exits unexpectedly.
                # ExtendedLimitInformation for the 64-bit Windows runtime.
                if C.sizeof(C.c_void_p) == 8:
                    limits = (C.c_uint32 * 36)()
                    limits[4] = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                    self.kernel.SetInformationJobObject(self.job, 9, C.byref(limits), C.sizeof(limits))
            else:
                self.close()

    def close(self):
        if self.job:
            self.kernel.CloseHandle(self.job)
            self.job = None

    def attach(self, pid):
        child = psutil.Process(pid)
        if os.name == "nt":
            assigned = False
            if self.job:
                handle = self.kernel.OpenProcess(0x100 | 1, False, pid)
                if handle:
                    try:
                        assigned = bool(
                            self.kernel.AssignProcessToJobObject(self.job, C.c_void_p(handle))
                        )
                    finally:
                        self.kernel.CloseHandle(C.c_void_p(handle))
            if not assigned:
                # A restrictive parent job can prevent nesting. Limit all such processes
                # to the same subset of logical processors and expose this degraded mode.
                cores = psutil.Process().cpu_affinity()
                child.cpu_affinity(cores[-max(1, int(len(cores) * self.percent / 100)) :])
                self.mode = "CPU affinity fallback"
        else:
            with suppress(psutil.Error):
                child.nice(10)
        self.processes[pid] = child
        self.owners[pid] = pid
        child.cpu_percent()

    async def spawn(self, *args, **kwargs):
        flags = HIDDEN | (0x4000 if os.name == "nt" else 0)  # BELOW_NORMAL_PRIORITY_CLASS
        launch = asyncio.create_task(
            asyncio.create_subprocess_exec(*args, creationflags=flags, **kwargs)
        )
        try:
            proc = await asyncio.shield(launch)
            self.attach(proc.pid)
            return proc
        except BaseException:
            if not launch.cancelled():
                proc = await launch
                with suppress(ProcessLookupError):
                    proc.kill()
                    await proc.wait()
            raise

    def tree(self, pid):
        known = {
            p: proc for p, proc in self.processes.items() if p != pid and self.owners.get(p) == pid
        }
        if root := self.processes.get(pid):
            with suppress(psutil.Error):
                known.update({c.pid: c for c in root.children(recursive=True)})
        return list(known.values())

    async def reap(self, children):
        for child in reversed(children):
            with suppress(psutil.Error):
                child.kill()
        if children:
            await asyncio.to_thread(psutil.wait_procs, children, timeout=3)

    def usage(self, records, pid):
        cpu = rss = 0
        for member, (percent, memory) in records.items():
            if self.owners.get(member) == pid:
                cpu += percent
                rss += memory
        return cpu, rss

    def sample(self):
        # Include descendants (e.g. a Python console launcher) in attribution.
        records = {}
        for pid, proc in list(self.processes.items()):
            try:
                if not proc.is_running():
                    self.processes.pop(pid, None)
                    continue
                for child in proc.children(recursive=True) if self.owners.get(pid) == pid else ():
                    if child.pid not in self.processes:
                        self.processes[child.pid] = child
                        self.owners[child.pid] = pid
                        child.cpu_percent()
                records[pid] = (proc.cpu_percent() / (psutil.cpu_count() or 1), proc.memory_info().rss)
            except psutil.Error:
                self.processes.pop(pid, None)
        self.owners = {p: owner for p, owner in self.owners.items() if p in self.processes}
        return records


class CounterValue(C.Structure):
    _fields_ = [("status", C.c_uint32), ("value", C.c_double)]


class CounterRow(C.Structure):
    _fields_ = [("name", C.c_wchar_p), ("reading", CounterValue)]


class GpuCounters:
    """Aggregate WDDM usage by physical adapter and engine, omitting our worker PIDs."""

    def __init__(self):
        self.query = C.c_void_p()
        self.counter = C.c_void_p()
        if os.name != "nt":
            return
        try:
            self.pdh = C.WinDLL("pdh")
            if self.pdh.PdhOpenQueryW(None, 0, C.byref(self.query)):
                return
            if self.pdh.PdhAddEnglishCounterW(
                self.query, r"\GPU Engine(*)\Utilization Percentage", 0, C.byref(self.counter)
            ):
                self.close()
            else:
                self.pdh.PdhCollectQueryData(self.query)
        except (OSError, AttributeError):
            self.close()

    def close(self):
        if self.query.value:
            self.pdh.PdhCloseQuery(self.query)
            self.query = C.c_void_p()

    def read(self, owned):
        if not self.query.value or self.pdh.PdhCollectQueryData(self.query):
            return None
        size, count = C.c_uint32(), C.c_uint32()
        args = (self.counter, 0x200, C.byref(size), C.byref(count))  # PDH_FMT_DOUBLE
        get = self.pdh.PdhGetFormattedCounterArrayW
        get(*args, None)
        if not 0 < size.value < 64 * 1024**2:
            return None
        buf = C.create_string_buffer(size.value)
        if get(*args, buf):
            return None
        totals = defaultdict(float)
        for row in C.cast(buf, C.POINTER(CounterRow * count.value)).contents:
            if row.reading.status > 1:
                continue
            m = re.match(r"pid_(\d+)_(.*?_eng_\d+)_", row.name or "")
            if m and int(m[1]) not in owned:
                totals[m[2]] += row.reading.value
        return round(min(100, max(totals.values())), 1) if totals else None


class Pressure:
    def __init__(self):
        self.since = {}
        self.recovery = {}
        self.reasons = set()
        self.history = deque(maxlen=900)
        self.seen_cuda = False
        self.health = True

    def update(self, hw, cfg, now=None):
        now = time.monotonic() if now is None else now
        gpu = hw.get("gpu") or {}
        self.seen_cuda |= bool(gpu)
        self.health = not (self.seen_cuda and not gpu)
        temp = int(gpu["temp"]) if str(gpu.get("temp")).isdigit() else 0
        free = gpu.get("free", float("inf"))
        ram = hw["available"]
        cpu = hw.get("cpu", 0)
        external = hw.get("competing_gpu")

        def rule(key, high, safe, delay=0):
            if high:
                self.recovery.pop(key, None)
                if now - self.since.setdefault(key, now) >= delay:
                    self.reasons.add(key)
            else:
                self.since.pop(key, None)
                if not safe:
                    self.recovery.pop(key, None)
                elif now - self.recovery.setdefault(key, now) >= 15:
                    self.reasons.discard(key)

        rule(
            "Other GPU workload",
            external is not None and external >= cfg.competing_gpu_percent,
            external is None or external < cfg.competing_gpu_percent * 0.75,
            5,
        )
        rule("GPU telemetry lost", not self.health, self.health)
        rule("CPU pressure", cpu >= 75, cpu < 65, 5)
        rule("RAM reserve", ram < cfg.reserve_ram, ram >= cfg.reserve_ram + 1)
        rule("VRAM reserve", free < cfg.reserve_vram, free >= cfg.reserve_vram + 0.25)
        rule("GPU temperature", temp >= 80, temp < 75)
        rule("GPU cooldown", temp >= 85, temp < 75)
        self.history.append(
            {
                "at": int(time.time()),
                "cpu": cpu,
                "managed": hw.get("managed_cpu", 0),
                "gpu": float(gpu["usage"]) if str(gpu.get("usage")).isdigit() else None,
                "other": external,
                "temp": temp or None,
                "ram": round(ram, 2),
                "vram": gpu.get("free"),
            }
        )
