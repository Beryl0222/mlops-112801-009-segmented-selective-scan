"""工作区记账。

约定：工作区限制只适用于常驻续流状态和被要求输出的区间以外的活跃数据。
因此导出的续流状态与请求的读出结果走 ``exempt`` 通道，不计入工作区；
分块过程中的块内数组、映射表等活跃临时量走普通记账。

实现不拦截每一次 NumPy 分配，而是由引擎在每个分块的生命周期内显式登记，
使长输入的峰值工作区可观测、可断言，而不是事后用 tracemalloc 猜。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from .errors import WorkspaceExceeded


def nbytes(array) -> int:
    return int(np.asarray(array).nbytes)


@dataclass
class WorkspaceBudget:
    limit_bytes: int
    _current: int = field(default=0, init=False)
    _peak: int = field(default=0, init=False)
    _exempt_current: int = field(default=0, init=False)
    _exempt_peak: int = field(default=0, init=False)
    _active: dict[int, int] = field(default_factory=dict, init=False)
    _exempt: dict[int, int] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def _add(self, store: dict[int, int], size: int) -> None:
        key = id(store)
        with self._lock:
            store[key] = store.get(key, 0) + size

    def hold(self, array, *, exempt: bool = False):
        """登记一块活跃数组，返回该数组以便链式使用。"""
        size = nbytes(array)
        with self._lock:
            if exempt:
                self._exempt[id(array)] = size
                self._exempt_current += size
                self._exempt_peak = max(self._exempt_peak, self._exempt_current)
            else:
                self._active[id(array)] = size
                self._current += size
                self._peak = max(self._peak, self._current)
                if self._current > self.limit_bytes:
                    raise WorkspaceExceeded(
                        f"工作区 {self._current} B 超出预算 {self.limit_bytes} B"
                    )
        return array

    def release(self, array, *, exempt: bool = False) -> None:
        with self._lock:
            store = self._exempt if exempt else self._active
            size = store.pop(id(array), 0)
            if exempt:
                self._exempt_current -= size
            else:
                self._current -= size

    class _Scope:
        def __init__(self, budget: "WorkspaceBudget", exempt: bool):
            self.budget = budget
            self.exempt = exempt
            self.arrays: list = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            for arr in self.arrays:
                self.budget.release(arr, exempt=self.exempt)
            self.arrays.clear()

        def track(self, array):
            self.budget.hold(array, exempt=self.exempt)
            self.arrays.append(array)
            return array

    def scope(self, *, exempt: bool = False) -> "WorkspaceBudget._Scope":
        """返回上下文管理器，退出时统一释放本作用域登记的数组。"""
        return WorkspaceBudget._Scope(self, exempt)

    @property
    def peak_bytes(self) -> int:
        return self._peak

    @property
    def current_bytes(self) -> int:
        return self._current

    @property
    def exempt_peak_bytes(self) -> int:
        return self._exempt_peak

    def assert_within(self) -> None:
        if self._peak > self.limit_bytes:
            raise WorkspaceExceeded(
                f"峰值工作区 {self._peak} B 超出预算 {self.limit_bytes} B"
            )

    def audit(self) -> dict[str, int]:
        """供维护人员核对的工作区账目。"""
        return {
            "limit_bytes": self.limit_bytes,
            "peak_bytes": self._peak,
            "current_bytes": self._current,
            "exempt_peak_bytes": self._exempt_peak,
            "exempt_current_bytes": self._exempt_current,
            "headroom_bytes": self.limit_bytes - self._peak,
        }
