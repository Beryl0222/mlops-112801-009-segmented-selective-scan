"""低延迟续流入口。

与离线批量共用 :func:`ssm_swap.scan.run_scan` 的同一套算子和契约，
额外在入口处强制检查续流状态的模型身份、流/组、相邻帧位置与前缀链接。
试算的同一帧序号不代表沿用了相同的模型或状态身份——身份不符直接拒绝。
"""

from __future__ import annotations

from concurrent.futures import Executor
from typing import Optional, Sequence

from .events import Event
from .models import SSMModel
from .scan import ScanResult, run_scan
from .state import ContinuationState
from .workspace import WorkspaceBudget
from .errors import IncompatibleSpliceError


def _check_entry(model: SSMModel, entry: ContinuationState, events: Sequence[Event]) -> None:
    if entry.model_fingerprint != model.fingerprint:
        from .errors import IdentityMismatchError

        raise IdentityMismatchError(
            f"续流状态属于模型 {entry.model_name}({entry.model_fingerprint[:8]})，"
            f"当前模型 {model.name}({model.fingerprint[:8]})，禁止拼接"
        )
    if not entry.certified:
        raise IncompatibleSpliceError("未认证的状态不能用于续流")
    # 同一调用里不允许夹带其他流/组的事件，避免把不同身份的计算误接到一起。
    foreign = [e for e in events
               if e.stream != entry.stream or e.group != entry.group]
    if foreign:
        from .errors import IdentityMismatchError

        raise IdentityMismatchError(
            f"续流条带夹带了异流/异组事件：期望 {entry.stream}/{entry.group}，"
            f"发现 {foreign[0].stream}/{foreign[0].group}"
        )
    frames = sorted(e.frame for e in events)
    if frames and frames[0] != entry.next_frame:
        raise IncompatibleSpliceError(
            f"续流位置不连续：状态下一帧 {entry.next_frame}，新条带首帧 {frames[0]}"
        )


def continue_stream(
    model: SSMModel,
    entry: ContinuationState,
    events: Sequence[Event],
    *,
    requested_frames: Optional[dict[tuple[str, str], Sequence[int]]] = None,
    chunk_sizes: Sequence[int] = (64,),
    executor: Optional[Executor] = None,
    budget: Optional[WorkspaceBudget] = None,
) -> ScanResult:
    """从一份以前取得且尚有效的状态续流处理新条带。"""
    _check_entry(model, entry, events)
    key = (entry.stream, entry.group)
    return run_scan(
        model,
        events,
        requested_frames=requested_frames,
        chunk_sizes=chunk_sizes,
        entries={key: entry},
        executor=executor,
        budget=budget,
    )


def splice_results(
    model: SSMModel, first: ContinuationState, second: ContinuationState
) -> ContinuationState:
    """把调用方保留的两段计算结果拼起来；身份/位置/前缀不符即拒绝。"""
    first.splice_compatible(second)
    return second
