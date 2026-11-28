"""ssm_swap：可接进声学模型的选择性扫描与续流算子。

公开入口（均可替换模型参数与时间切分）：

* :class:`SSMModel` / :func:`load_models` —— 模型登记与身份指纹；
* :class:`Event` / :func:`build_event` / :func:`events_from_payload` —— 时间轴事件；
* :func:`run_scan` —— 离线批量分块扫描（可注入线程池真实并行）；
* :func:`continue_stream` —— 低延迟续流，与批量路径同一误差/位置契约；
* :class:`ContinuationState` —— 可序列化的续流边界（含模型与前缀身份）；
* :class:`WorkspaceBudget` —— 活跃工作区记账；
* :func:`reference_sequential` / :func:`error_metrics` —— 高精度顺序核验；
* :class:`SyntheticFrameSource` / :func:`run_load` —— 长流分块压力场景。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .errors import (
    EventValidationError,
    IdentityMismatchError,
    IncompatibleSpliceError,
    PendingFrameError,
    SSMSwapError,
    WorkspaceExceeded,
)
from .events import (
    ELAPSE,
    OBSERVED,
    RESET,
    UNKNOWN,
    Event,
    build_event,
    events_from_payload,
)
from .models import SSMGroup, SSMModel, load_models
from .numerics import (
    decay_factor,
    error_metrics,
    injection_coeff,
    readout,
    reference_readout,
    reference_sequential,
    step,
    within_contract,
)
from .scan import FrameResult, ScanResult, StepChunk, plan_segments, run_scan
from .state import ContinuationState
from .streaming import continue_stream, splice_results
from .synthetic import (
    LoadConfig,
    SyntheticFrameSource,
    build_load_model,
    run_load,
)
from .workspace import WorkspaceBudget

__all__ = [    # 模型与事件
    "SSMModel", "SSMGroup", "load_models",
    "Event", "build_event", "events_from_payload",
    "OBSERVED", "ELAPSE", "RESET", "UNKNOWN",
    # 扫描与续流
    "run_scan", "continue_stream", "splice_results",
    "plan_segments", "ScanResult", "FrameResult", "StepChunk",
    "ContinuationState",
    # 数值与工作区
    "decay_factor", "injection_coeff", "step", "readout",
    "reference_sequential", "reference_readout",
    "error_metrics", "within_contract",
    "WorkspaceBudget",
    # 压力场景
    "LoadConfig", "SyntheticFrameSource", "build_load_model", "run_load",
    # 异常
    "SSMSwapError", "EventValidationError", "IdentityMismatchError",
    "IncompatibleSpliceError", "PendingFrameError", "WorkspaceExceeded",
    # 高层入口
    "load_exchange", "run_exchange",
]


def load_exchange(path: str | Path) -> dict[str, Any]:
    """读取交换 JSON（合成数据，不受信任来源，调用方应隔离目录后传入路径）。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_exchange(
    payload: Mapping[str, Any],
    *,
    model_name: Optional[str] = None,
    stream_model: Optional[Mapping[str, str]] = None,
    executor=None,
    budget: Optional[WorkspaceBudget] = None,
) -> dict[str, ScanResult]:
    """按交换文件的 requests 段逐条执行，帧列表与分块切分都来自请求。

    每条请求按其声明的模型版本解析事件；同一帧序号在不同模型下是不同身份，
    不会被混接。请求帧只登记到该流实际涉及的组，避免产生幽灵未认证帧。
    """
    models = load_models(payload)
    out: dict[str, ScanResult] = {}
    for request in payload["requests"]:
        name = request["model"] if model_name is None else model_name
        model = models[name]
        stream = str(request["stream"])
        # 按请求的模型身份重新解析该模型下的全部事件。
        model_events = events_from_payload(
            {"stream_events": payload["stream_events"]},
            {name: model},
            stream_model=stream_model,
        )
        selected = [e for e in model_events if e.stream == stream]
        groups_present = {e.group for e in selected}
        requested = {(stream, g): list(request["frames"]) for g in groups_present}
        out[f"{name}/{stream}"] = run_scan(
            model, selected,
            requested_frames=requested,
            chunk_sizes=tuple(request["chunks"]),
            executor=executor,
            budget=budget,
        )
    return out
