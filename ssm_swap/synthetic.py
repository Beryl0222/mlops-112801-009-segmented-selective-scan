"""长流分块压力场景的合成帧源与负载驱动。

数据由 PCG64 按 (seed, 流号, 区间编号) 派生，分段访问、逐块生成，
帧持久来源只在分块生命周期内存在，不缓存整条轨迹。

每第 9977 帧插入 reset，每第 2724 帧为已知 elapse，
每第 4765 帧先为 unknown，可随后通过 :meth:`SyntheticFrameSource.fill` 补齐。
输入依赖字段按 binary16 生成（交换格式），入口处再提升到 binary64 计算。
"""

from __future__ import annotations

from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from .events import ELAPSE, OBSERVED, RESET, UNKNOWN, Event
from .models import SSMGroup, SSMModel
from .scan import ScanResult, run_scan
from .state import ContinuationState
from .workspace import WorkspaceBudget

RESET_PERIOD = 9977
ELAPSE_PERIOD = 2724
UNKNOWN_PERIOD = 4765


def _rng(seed: int, stream_index: int, block_index: int) -> np.random.Generator:
    seq = np.random.SeedSequence([int(seed), int(stream_index), int(block_index)])
    return np.random.Generator(np.random.PCG64(seq))


def _fp16_complex(rng: np.random.Generator, width: int, real_only_mask: np.ndarray) -> np.ndarray:
    """按 binary16 生成 drive/output 复数列，实 pole 位置虚部强制为零。"""
    re = rng.normal(0.0, 1.0, width).astype(np.float16).astype(np.float64)
    im = rng.normal(0.0, 1.0, width).astype(np.float16).astype(np.float64)
    im[real_only_mask] = 0.0
    return re + 1j * im


@dataclass
class LoadConfig:
    frames: int
    streams: int
    states: int
    seed: int
    workspace_bytes: int
    window_intervals: list[tuple[int, int]]
    chunk_size: int = 256
    long_gap_frame: int = 12000
    long_gap_dt: float = 4096.0

    @classmethod
    def from_payload(cls, payload: dict, chunk_size: int = 256) -> "LoadConfig":
        load = payload["load"]
        return cls(
            frames=int(load["frames"]),
            streams=int(load["streams"]),
            states=int(load["states"]),
            seed=int(load["seed"]),
            workspace_bytes=int(load["workspace_bytes"]),
            window_intervals=[tuple(x) for x in load["window_intervals"]],
            chunk_size=chunk_size,
        )


def build_load_model(config: LoadConfig, name: str = "load") -> SSMModel:
    """构造含近零实 pole 与复 pole 的压力模型，pole 实部非正。"""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([config.seed, 0xB0])))
    half = config.states // 2
    # 复 pole：衰减慢、带频率；其中一个压到近零。
    re_complex = -rng.uniform(1e-7, 1e-3, half)
    re_complex[0] = -3e-9
    im_complex = rng.uniform(0.05, 2.0, half)
    complex_poles = re_complex + 1j * im_complex
    # 实 pole：含一个近零衰减，验证长时间差不产生无意义消减。
    re_real = -rng.uniform(1e-6, 5.0, config.states - half)
    re_real[0] = -1e-9
    real_poles = re_real + 0j
    poles = np.concatenate([complex_poles, real_poles]).astype(np.complex128)
    initial = np.zeros(config.states, dtype=np.complex128)
    group = SSMGroup(id="pressure", poles=poles, initial=initial)
    return SSMModel(name, [group])


class SyntheticFrameSource:
    """按块产事件的持久帧源；unknown 帧先占位，fill 后补齐为 observed。"""

    def __init__(self, config: LoadConfig, model: SSMModel, stream_index: int,
                 stream_name: Optional[str] = None):
        self.config = config
        self.model = model
        self.stream_index = stream_index
        self.stream = stream_name or f"s{stream_index}"
        self.group = model.group("pressure")
        self._filled: set[int] = set()
        self._real_mask = self.group.poles.imag == 0.0

    def kind_at(self, frame: int) -> str:
        if frame % RESET_PERIOD == 0 and frame > 0:
            return RESET
        if frame % ELAPSE_PERIOD == 0:
            return ELAPSE
        if frame % UNKNOWN_PERIOD == 0:
            return UNKNOWN if frame not in self._filled else OBSERVED
        return OBSERVED

    def fill(self, frame: int) -> None:
        if frame % UNKNOWN_PERIOD != 0:
            raise ValueError(f"帧 {frame} 不是 unknown 占位帧，无需补齐")
        self._filled.add(frame)

    def _event(self, frame: int, rng: np.random.Generator) -> Event:
        kind = self.kind_at(frame)
        common = dict(model=self.model.name, stream=self.stream,
                      group=self.group.id, frame=frame)
        if kind == RESET:
            return Event(kind=RESET, dt=0.0, **common)
        if kind == UNKNOWN:
            return Event(kind=UNKNOWN, **common)
        if kind == ELAPSE:
            dt = self.config.long_gap_dt if frame == self.config.long_gap_frame else \
                float(rng.uniform(0.05, 0.5))
            return Event(kind=ELAPSE, dt=dt, **common)
        dt = float(rng.uniform(0.05, 0.5))
        width = self.group.width
        drive = _fp16_complex(rng, width, self._real_mask)
        output = _fp16_complex(rng, width, self._real_mask)
        gate = float(rng.uniform(0.1, 1.0))
        return Event(kind=OBSERVED, dt=dt, drive=drive, output=output, gate=gate, **common)

    def iter_blocks(self, block_size: int,
                    start: int = 0, end: Optional[int] = None) -> Iterator[list[Event]]:
        end = self.config.frames if end is None else end
        block_index = 0
        for lo in range(start, end, block_size):
            hi = min(lo + block_size, end)
            rng = _rng(self.config.seed, self.stream_index, block_index)
            yield [self._event(f, rng) for f in range(lo, hi)]
            block_index += 1


def run_load(
    config: LoadConfig,
    model: SSMModel,
    *,
    executor: Optional[Executor] = None,
    fill_unknown: bool = True,
    readout_windows: bool = True,
) -> tuple[ScanResult, WorkspaceBudget, dict]:
    """按分块驱动整条长流，返回扫描结果、工作区账目与观测信息。

    每条流独立地从帧 0 开始，按块惰性生成并逐块续流：块间用
    :class:`ContinuationState` 显式交接，帧号始终连续，不会把块边界误判成缺帧。
    活跃工作区只保留当前块数组与常驻续流状态；窗口读出结果登记为 exempt。
    """
    budget = WorkspaceBudget(config.workspace_bytes)
    sources = [SyntheticFrameSource(config, model, i) for i in range(config.streams)]
    if fill_unknown:
        for source in sources:
            for f in range(config.frames):
                if source.kind_at(f) == UNKNOWN:
                    source.fill(f)

    block_size = config.chunk_size * 4
    # 全局窗口请求，按块裁剪：只请求落在当前块帧范围内的帧，
    # 避免把未来窗口误报为跨越未决区间。
    window_request: dict[tuple[str, str], list[int]] = {}
    if readout_windows:
        for source in sources:
            window_request[(source.stream, "pressure")] = [
                f for lo, hi in config.window_intervals
                for f in range(lo, hi)
                if source.kind_at(f) == OBSERVED
            ]

    entries: dict[tuple[str, str], ContinuationState] = {}
    chunk_records: list = []
    last_result: Optional[ScanResult] = None
    merged_pending: dict[tuple[str, str], list[int]] = {}
    observations = {"blocks": 0, "chunks": 0, "segments": 0}
    all_frames: list = []

    for block_index in range(0, config.frames, block_size):
        hi = min(block_index + block_size, config.frames)
        block_request = {
            key: [f for f in frames if block_index <= f < hi]
            for key, frames in window_request.items()
        }
        block_request = {k: v for k, v in block_request.items() if v}
        # 每块按流分别生成、分别续流，保证各流帧号连续、身份不混接。
        block_events: list[Event] = []
        for source in sources:
            rng = _rng(config.seed, source.stream_index, block_index // block_size)
            block_events.extend(
                source._event(f, rng) for f in range(block_index, hi)
            )
        result = run_scan(
            model, block_events,
            requested_frames=block_request or None,
            chunk_sizes=(config.chunk_size,),
            entries=entries or None,
            executor=executor,
            budget=budget,
        )
        entries = dict(result.continuations)
        chunk_records.extend(result.chunk_records)
        # 被要求输出的窗口结果属于"输出区间"，按约定走 exempt 通道，不计入活跃工作区；
        # 它们在汇总进最终结果后即从工作区账上释放，账外仍由调用方持有。
        exempt_arrays = []
        for frame_result in result.frames:
            if frame_result.state is not None:
                exempt_arrays.append(budget.hold(frame_result.state, exempt=True))
        all_frames.extend(result.frames)
        for arr in exempt_arrays:
            budget.release(arr, exempt=True)
        for key, frames in result.pending.items():
            merged_pending.setdefault(key, []).extend(frames)
        observations["blocks"] += 1
        observations["chunks"] += len(result.chunk_records)
        observations["segments"] = max(observations["segments"], len(result.segments))
        last_result = result

    assert last_result is not None
    # 汇总各块结果，便于维护人员核对独立区间的运算量与窗口读出。
    merged = ScanResult(
        frames=sorted(all_frames, key=lambda r: (r.stream, r.group, r.frame)),
        continuations=entries,
        segments=last_result.segments,
        pending=merged_pending,
        chunk_records=chunk_records,
        budget=budget,
    )
    budget.assert_within()
    return merged, budget, observations
