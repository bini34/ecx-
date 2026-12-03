"""M06 Windows resource sampling for one sequential, isolated training worker.

No dependency, background service or persistent system setting is installed.
Process samples are observations, not exact per-fit peaks; Windows also supplies
process-lifetime working-set/pagefile high-water marks.
"""
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, asdict
import os
from pathlib import Path
import shutil


@dataclass(frozen=True)
class ResourceLimits:
    before_available_bytes: int = 256 * 1024**2
    before_commit_headroom_bytes: int = 3 * 1024**3
    before_disk_free_bytes: int = 3 * 1024**3
    stop_available_bytes: int = 128 * 1024**2
    stop_commit_headroom_bytes: int = 2 * 1024**3
    stop_disk_free_bytes: int = 1024**3
    worker_private_bytes: int = 2 * 1024**3
    worker_working_set_bytes: int = 1536 * 1024**2
    worker_timeout_seconds: int = 900
    sample_interval_seconds: float = .2

    def before(self, sample):
        for name, minimum in [('available_physical_bytes', self.before_available_bytes),
                              ('commit_headroom_bytes', self.before_commit_headroom_bytes),
                              ('disk_free_bytes', self.before_disk_free_bytes)]:
            if sample[name] < minimum:
                raise RuntimeError(f'Pre-fit resource gate: {name} below {minimum}')

    def during(self, sample):
        for name, minimum in [('available_physical_bytes', self.stop_available_bytes),
                              ('commit_headroom_bytes', self.stop_commit_headroom_bytes),
                              ('disk_free_bytes', self.stop_disk_free_bytes)]:
            if sample[name] < minimum:
                return f'{name} below {minimum}'
        for name, maximum in [('process_private_bytes', self.worker_private_bytes),
                              ('process_working_set_bytes', self.worker_working_set_bytes)]:
            if sample.get(name, 0) > maximum:
                return f'{name} above {maximum}'
        return None

    def record(self):
        return asdict(self)


class WindowsResources:
    def __init__(self, disk_path):
        if os.name != 'nt':
            raise RuntimeError('Real M06 execution requires the recorded Windows resource monitor')
        self.disk_path = Path(disk_path)
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.psapi = ctypes.WinDLL('psapi', use_last_error=True)
        self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        self.kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        self.kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        self.kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        self.kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self.kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        self.psapi.GetPerformanceInfo.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        self.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]

    def process_tree(self, root_pid):
        """Include descendants of a venv launcher, not merely its small stub PID."""
        class Entry(ctypes.Structure):
            _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD),
                ('th32ProcessID', wintypes.DWORD), ('th32DefaultHeapID', ctypes.c_size_t),
                ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', wintypes.LONG),
                ('dwFlags', wintypes.DWORD), ('szExeFile', wintypes.WCHAR * 260)]
        snapshot = self.kernel.CreateToolhelp32Snapshot(2, 0)
        if not snapshot or snapshot == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        parents = {}
        try:
            item = Entry()
            item.dwSize = ctypes.sizeof(item)
            good = self.kernel.Process32FirstW(snapshot, ctypes.byref(item))
            while good:
                parents[int(item.th32ProcessID)] = int(item.th32ParentProcessID)
                good = self.kernel.Process32NextW(snapshot, ctypes.byref(item))
        finally:
            self.kernel.CloseHandle(snapshot)
        found = [int(root_pid)] if root_pid in parents else []
        for pid in found:
            found.extend(child for child, parent in parents.items() if parent == pid and child not in found)
        return found

    def is_running(self, pid):
        handle = self.kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not self.kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                raise ctypes.WinError(ctypes.get_last_error())
            return code.value == 259
        finally:
            self.kernel.CloseHandle(handle)

    def terminate_worker_tree(self, root_pid):
        """Stop only this owned worker tree, children before the launcher."""
        for pid in reversed(self.process_tree(root_pid)):
            handle = self.kernel.OpenProcess(0x0001 | 0x1000, False, pid)
            if not handle:
                if not self.is_running(pid):
                    continue
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                code = wintypes.DWORD()
                if not self.kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                    raise ctypes.WinError(ctypes.get_last_error())
                if code.value == 259 and not self.kernel.TerminateProcess(handle, 75):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                self.kernel.CloseHandle(handle)

    def sample(self, pid=None):
        size = ctypes.c_size_t
        class Performance(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD)] + [(name, size) for name in
                ['CommitTotal', 'CommitLimit', 'CommitPeak', 'PhysicalTotal', 'PhysicalAvailable',
                 'SystemCache', 'KernelTotal', 'KernelPaged', 'KernelNonpaged', 'PageSize']] + [
                ('HandleCount', wintypes.DWORD), ('ProcessCount', wintypes.DWORD), ('ThreadCount', wintypes.DWORD)]
        info = Performance()
        info.cb = ctypes.sizeof(info)
        if not self.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        page = int(info.PageSize)
        result = dict(available_physical_bytes=int(info.PhysicalAvailable) * page,
            committed_bytes=int(info.CommitTotal) * page, commit_limit_bytes=int(info.CommitLimit) * page,
            commit_headroom_bytes=int(info.CommitLimit - info.CommitTotal) * page,
            disk_free_bytes=shutil.disk_usage(self.disk_path).free)
        if pid is not None:
            class ProcessMemory(ctypes.Structure):
                _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                    (name, size) for name in ['PeakWorkingSetSize', 'WorkingSetSize',
                    'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage']]
            measurements = []
            for child_pid in self.process_tree(pid):
                handle = self.kernel.OpenProcess(0x0400 | 0x0010, False, child_pid)
                if not handle:
                    if not self.is_running(child_pid):
                        continue
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    memory = ProcessMemory()
                    memory.cb = ctypes.sizeof(memory)
                    if not self.psapi.GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.cb):
                        if not self.is_running(child_pid):
                            continue
                        raise ctypes.WinError(ctypes.get_last_error())
                    measurements.append(dict(pid=child_pid, process_private_bytes=int(memory.PrivateUsage),
                        process_working_set_bytes=int(memory.WorkingSetSize),
                        process_lifetime_peak_working_set_bytes=int(memory.PeakWorkingSetSize),
                        process_lifetime_peak_pagefile_bytes=int(memory.PeakPagefileUsage)))
                finally:
                    self.kernel.CloseHandle(handle)
            if not measurements:
                raise OSError('Worker tree exited before resource sampling')
            result.update({key: sum(row[key] for row in measurements) for key in measurements[0] if key != 'pid'})
            result['process_ids'] = [row['pid'] for row in measurements]
            result['process_tree'] = measurements
        return result
