"""选择性扫描主引擎。

时间轴按 (模型, 流, 组) 独立组织。每个组的帧序列被切成若干*可认证段*：

* unknown 或缺帧会截断连续性，其后在补齐之前不能建立连续状态；
* reset 不推进时间，以模型初态开启一段全新链路，早先的缺帧不影响新段；
* elapse 是 drive=0 的已知推进，只保留演化；
* observed 携带输入依赖的步长、衰减、注入量与读出/门控。

段内把逐帧仿射映射 x -> A x + b 分块，块内用向量 NumPy 顺序复合，
块间用结合律复合。注入执行器时各块可在线程池上并行处理，
两条执行路径的数学算子完全相同，因此离线分块与在线续流兑现同一
误差与帧位置契约。
"""

from __future__ import annotations

from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from . import numerics as nm
from .errors import IdentityMismatchError, PendingFrameError
from .events import OBSERVED, RESET, UNKNOWN, Event
from .models import SSMGroup, SSMModel
from .state import ContinuationState, initial_prefix, segment_prefix
from .workspace import WorkspaceBudget


# --------------------------------------------------------------------------- #
# 规划与执行产物
# --------------------------------------------------------------------------- #

@dataclass
class StepChunk:
    """一个分块：连续帧上的仿射映射原料，绝不跨段。"""

    stream: str
    group: str
    segment_id: int
    start_frame: int
    events: list[Event]
    detail: bool = False  # 是否需要逐帧复合映射（用于请求帧的读出）

    @property
    def end_frame(self) -> int:
        return self.events[-1].frame

    @property
    def size(self) -> int:
        return len(self.events)


@dataclass
class SegmentPlan:
    stream: str
    group: str
    segment_id: int
    start_frame: int
    start_state: np.ndarray
    start_prefix: str
    events: list[Event] = field(default_factory=list)
    opened_by_reset: bool = False
    reset_frame: Optional[int] = None
    closed_by_unknown: Optional[int] = None
    chunks: list[StepChunk] = field(default_factory=list)

    @property
    def end_frame(self) -> int:
        return self.events[-1].frame if self.events else self.start_frame - 1

    @property
    def frame_set(self) -> set[int]:
        return {e.frame for e in self.events}


@dataclass
class FrameResult:
    stream: str
    group: str
    frame: int
    certified: bool
    state: Optional[np.ndarray] = None
    readout: Optional[float] = None
    segment_id: Optional[int] = None
    pending_reason: Optional[str] = None


@dataclass
class ScanResult:
    frames: list[FrameResult]
    continuations: dict[tuple[str, str], ContinuationState]
    segments: list[SegmentPlan]
    pending: dict[tuple[str, str], list[int]]
    chunk_records: list[tuple[str, str, int, int, int]]
    budget: Optional[WorkspaceBudget] = None

    def continuation(self, stream: str, group: str) -> ContinuationState:
        return self.continuations[(stream, group)]

    def certified_frames(self) -> dict[tuple[str, str], list[int]]:
        out: dict[tuple[str, str], list[int]] = {}
        for r in self.frames:
            if r.certified:
                out.setdefault((r.stream, r.group), []).append(r.frame)
        return out

    def audit(self) -> dict:
        out: dict = {
            "chunks": len(self.chunk_records),
            "segments": len(self.segments),
            "chunk_records": [
                {"stream": s, "group": g, "segment": seg, "start_frame": f, "size": n}
                for s, g, seg, f, n in self.chunk_records
            ],
            "pending": {f"{s}/{g}": frames for (s, g), frames in self.pending.items()},
            "continuations": {
                f"{s}/{g}": {
                    "next_frame": c.next_frame,
                    "prefix": c.prefix,
                    "model": c.model_name,
                    "certified": c.certified,
                }
                for (s, g), c in self.continuations.items()
            },
        }
        if self.budget is not None:
            out["workspace"] = self.budget.audit()
        return out


# --------------------------------------------------------------------------- #
# 分块原料 -> 逐帧映射与块复合映射
# --------------------------------------------------------------------------- #

def _event_maps(group: SSMGroup, events: Sequence[Event]):
    """向量化生成一整块内每帧的 (A_k, b_k) 对角仿射映射。"""
    n = len(events)
    width = group.width
    A = np.empty((n, width), dtype=nm.COMPLEX_DT)
    Bb = np.zeros((n, width), dtype=nm.COMPLEX_DT)
    for k, event in enumerate(events):
        if event.kind == RESET:
            # reset 是段首恒等帧：状态替换已在段起点完成，这里不推进时间。
            A[k] = 1.0
            continue
        A[k] = nm.decay_factor(poles=group.poles, dt=event.dt)
        if event.kind == OBSERVED:
            Bb[k] = nm.injection_coeff(group.poles, event.dt) * event.drive
        # elapse: b 保持 0，只保留演化。
    return A, Bb


class _NullScope:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def track(self, array):
        return array


def _process_chunk(chunk: StepChunk, group: SSMGroup, budget: Optional[WorkspaceBudget]):
    """块内顺序复合，返回 (每帧复合映射或 None, 块总映射)。"""
    scope = budget.scope() if budget is not None else _NullScope()
    with scope:
        A, Bb = scope.track(_event_maps(group, chunk.events))
        width = group.width
        if chunk.detail:
            cum_A = scope.track(np.empty_like(A))
            cum_b = scope.track(np.empty_like(A))
        acc_A = scope.track(np.ones(width, dtype=nm.COMPLEX_DT))
        acc_b = scope.track(np.zeros(width, dtype=nm.COMPLEX_DT))
        for k in range(A.shape[0]):
            acc_A, acc_b = nm.compose((acc_A, acc_b), (A[k], Bb[k]))
            if chunk.detail:
                cum_A[k] = acc_A
                cum_b[k] = acc_b
        total = (acc_A.copy(), acc_b.copy())
    if chunk.detail:
        return cum_A, cum_b, total
    return None, None, total


# --------------------------------------------------------------------------- #
# 规划：事件 -> 可认证段
# --------------------------------------------------------------------------- #

def _dedupe(events: Sequence[Event]) -> list[Event]:
    by_frame: dict[int, Event] = {}
    order: list[int] = []
    for event in events:
        if event.frame not in by_frame:
            order.append(event.frame)
        by_frame[event.frame] = event  # 后到的补齐事件替换先前（unknown -> observed）
    return [by_frame[f] for f in order]


def plan_segments(
    events: Sequence[Event],
    model: SSMModel,
    entries: Optional[dict[tuple[str, str], ContinuationState]] = None,
) -> tuple[list[SegmentPlan], dict[tuple[str, str], list[int]]]:
    entries = entries or {}
    grouped: dict[tuple[str, str], list[Event]] = {}
    for event in events:
        grouped.setdefault((event.stream, event.group), []).append(event)

    plans: list[SegmentPlan] = []
    pending: dict[tuple[str, str], list[int]] = {}
    seg_counter = 0

    for (stream, group_id), stream_events in sorted(grouped.items()):
        group = model.group(group_id)
        deduped = _dedupe(sorted(stream_events, key=lambda e: e.frame))
        key = (stream, group_id)
        entry = entries.get(key)
        if entry is not None:
            if (entry.model_fingerprint != model.fingerprint
                    or entry.stream != stream or entry.group != group_id):
                raise IdentityMismatchError("续流入口与当前模型/流/组身份不符")
            current_state = entry.state.copy()
            expect_frame = entry.next_frame
        else:
            current_state = group.initial.copy()
            expect_frame = 0

        segment: Optional[SegmentPlan] = None
        reset_anchor: Optional[int] = None
        broken = False  # unknown/缺帧之后、reset 之前：链路不可认证

        def open_segment(first_frame: int, state: np.ndarray,
                         reset_frame: Optional[int]) -> SegmentPlan:
            nonlocal seg_counter
            plan = SegmentPlan(
                stream=stream, group=group_id, segment_id=seg_counter,
                start_frame=first_frame, start_state=state.copy(),
                start_prefix=initial_prefix(model.fingerprint, stream, group_id),
                opened_by_reset=reset_frame is not None,
                reset_frame=reset_frame,
            )
            seg_counter += 1
            plans.append(plan)
            return plan

        for event in deduped:
            if event.frame > expect_frame:
                missing = list(range(expect_frame, event.frame))
                pending.setdefault(key, []).extend(missing)
                if segment is not None:
                    segment.closed_by_unknown = missing[0]
                    segment = None
                broken = True
            expect_frame = event.frame + 1

            if event.kind == UNKNOWN:
                pending.setdefault(key, []).append(event.frame)
                if segment is not None:
                    segment.closed_by_unknown = event.frame
                    segment = None
                broken = True
                continue

            if event.kind == RESET:
                # reset 不推进时间；以模型初态开启全新可认证段，与早先缺帧脱钩。
                current_state = group.initial.copy()
                reset_anchor = event.frame
                segment = open_segment(event.frame, current_state, reset_anchor)
                broken = False
                continue

            if broken:
                # 缺帧/unknown 之后、reset 之前：传递无依据，不能认证，只登记等待。
                pending.setdefault(key, []).append(event.frame)
                continue

            if segment is None:
                segment = open_segment(event.frame, current_state, reset_anchor)
            segment.events.append(event)

    return plans, pending


def _split_chunks(plan: SegmentPlan, sizes: Sequence[int], detail_frames: set[int]) -> None:
    plan.chunks = []
    i = 0
    cursor = 0
    n = len(plan.events)
    while cursor < n:
        size = sizes[i % len(sizes)]
        if size <= 0:
            raise ValueError("分块大小必须为正")
        piece = plan.events[cursor:cursor + size]
        plan.chunks.append(
            StepChunk(
                stream=plan.stream, group=plan.group, segment_id=plan.segment_id,
                start_frame=piece[0].frame, events=piece,
                detail=any(e.frame in detail_frames for e in piece),
            )
        )
        cursor += size
        i += 1


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #

def _replay_until(group: SSMGroup, plan: SegmentPlan, frame: int) -> np.ndarray:
    x = plan.start_state.copy()
    for event in plan.events:
        if event.kind == RESET:
            x = group.initial.copy()
            continue
        x = nm.step(group.poles, x, event.dt,
                    event.drive if event.kind == OBSERVED else None)
        if event.frame == frame:
            return x
    raise PendingFrameError(f"重放未找到帧 {frame}")


def run_scan(
    model: SSMModel,
    events: Sequence[Event],
    *,
    requested_frames: Optional[dict[tuple[str, str], Sequence[int]]] = None,
    chunk_sizes: Sequence[int] = (256,),
    entries: Optional[dict[tuple[str, str], ContinuationState]] = None,
    executor: Optional[Executor] = None,
    budget: Optional[WorkspaceBudget] = None,
) -> ScanResult:
    """执行一次扫描。离线批量与在线续流走同一个入口和同一套算子。

    requested_frames 只决定哪些帧产出读出/事件状态，不影响状态递推；
    跨越未决区间的帧不会被提前确认，而以 certified=False 返回。
    """
    requested = {k: set(v) for k, v in (requested_frames or {}).items()}
    plans, pending = plan_segments(events, model, entries=entries)

    own_executor = executor is None
    executor = executor or ThreadPoolExecutor(max_workers=1)
    results: list[FrameResult] = []
    chunk_records: list[tuple[str, str, int, int, int]] = []
    continuations: dict[tuple[str, str], ContinuationState] = {}

    try:
        for plan in plans:
            group = model.group(plan.group)
            want = requested.get((plan.stream, plan.group), set())
            _split_chunks(plan, chunk_sizes, want)

            futures = [executor.submit(_process_chunk, c, group, budget) for c in plan.chunks]
            processed = [f.result() for f in futures]
            for chunk in plan.chunks:
                chunk_records.append(
                    (plan.stream, plan.group, plan.segment_id, chunk.start_frame, chunk.size)
                )

            state = plan.start_state.copy()
            frame_state: dict[int, np.ndarray] = {}
            for chunk, (cum_A, cum_b, total) in zip(plan.chunks, processed):
                if chunk.detail:
                    for k, event in enumerate(chunk.events):
                        frame_state[event.frame] = cum_A[k] * state + cum_b[k]
                state = total[0] * state + total[1]
            # 前缀由规范锚点与段末帧号唯一确定，与切块/调用边界无关。
            prefix = segment_prefix(
                model.fingerprint, plan.stream, plan.group,
                plan.end_frame, plan.reset_frame,
            )

            for frame in sorted(plan.frame_set):
                if frame not in want:
                    continue
                event = next(e for e in plan.events if e.frame == frame)
                x = frame_state.get(frame)
                if x is None:
                    x = _replay_until(group, plan, frame)
                value = nm.readout(group.poles, x, event.output, event.gate) \
                    if event.kind == OBSERVED else None
                results.append(FrameResult(
                    stream=plan.stream, group=plan.group, frame=frame,
                    certified=True, state=x.copy(), readout=value,
                    segment_id=plan.segment_id,
                ))

            continuations[(plan.stream, plan.group)] = ContinuationState(
                model_fingerprint=model.fingerprint, model_name=model.name,
                stream=plan.stream, group=plan.group,
                next_frame=plan.end_frame + 1, prefix=prefix,
                state=state.copy(), certified=True,
            )
    finally:
        if own_executor:
            executor.shutdown(wait=True)

    for key, frames in requested.items():
        known = {r.frame for r in results if (r.stream, r.group) == key}
        for frame in sorted(frames):
            if frame in known:
                continue
            reason = ("frame not yet observed" if frame in pending.get(key, [])
                      else "unresolved interval blocks certification")
            results.append(FrameResult(
                stream=key[0], group=key[1], frame=frame,
                certified=False, pending_reason=reason,
            ))

    results.sort(key=lambda r: (r.stream, r.group, r.frame))
    return ScanResult(
        frames=results, continuations=continuations, segments=plans,
        pending=pending, chunk_records=chunk_records, budget=budget,
    )
