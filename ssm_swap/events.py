"""时间轴事件：observed / elapse / reset / unknown。

observed：分段常值输入推进一帧，带 drive、output、gate；
elapse：drive 为零的已知推进，只保留状态演化，不交声学值；
reset：不推进时间，把组恢复到模型初态，开启新的可认证连续段；
unknown：缺帧，无法判断传递和读出，截断后续连续性直到补齐。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

from .errors import EventValidationError
from .models import SSMGroup, _to_complex_vector

OBSERVED = "observed"
ELAPSE = "elapse"
RESET = "reset"
UNKNOWN = "unknown"
KINDS = frozenset((OBSERVED, ELAPSE, RESET, UNKNOWN))


@dataclass(frozen=True)
class Event:
    model: str
    stream: str
    group: str
    frame: int
    kind: str
    dt: float = 0.0
    drive: Optional[np.ndarray] = None  # complex128, shape (P,)
    output: Optional[np.ndarray] = None  # complex128, shape (P,)
    gate: float = 0.0

    @property
    def advances_time(self) -> bool:
        return self.kind in (OBSERVED, ELAPSE)


def _check_width(vec: np.ndarray, group: SSMGroup, label: str, frame: int) -> None:
    if vec.shape != group.poles.shape:
        raise EventValidationError(
            f"帧 {frame} 的 {label} 宽度 {vec.shape} 与组 {group.id} 宽度 {group.poles.shape} 不符"
        )


def build_event(raw: Mapping[str, Any], model_name: str, group: SSMGroup) -> Event:
    """从交换字典构造并校验一个事件，binary16 输入在此统一升为 binary64。"""
    kind = raw["kind"]
    if kind not in KINDS:
        raise EventValidationError(f"未知事件类型 {kind!r}")
    frame = int(raw["frame"])
    if frame < 0:
        raise EventValidationError("帧号不能为负")

    common = dict(model=model_name, stream=str(raw["stream"]), group=group.id, frame=frame, kind=kind)

    if kind == UNKNOWN:
        return Event(**common)

    if kind == RESET:
        # reset 不推进时间。
        return Event(**common, dt=0.0)

    dt = float(raw["dt"])
    if not np.isfinite(dt) or dt < 0.0:
        raise EventValidationError(f"帧 {frame} 的 dt 必须有限且非负，得到 {dt}")

    if kind == ELAPSE:
        return Event(**common, dt=dt)

    # observed：输入依赖字段按 binary16 交换，计算前转 binary64。
    drive = _to_complex_vector(raw["drive"]).astype(np.complex128)
    output = _to_complex_vector(raw["output"]).astype(np.complex128)
    gate = np.float64(raw["gate"]).item()
    _check_width(drive, group, "drive", frame)
    _check_width(output, group, "output", frame)
    if not np.isfinite(gate):
        raise EventValidationError(f"帧 {frame} 的 gate 必须有限")
    for index, pole in enumerate(group.poles):
        if pole.imag == 0.0:
            if drive[index].imag != 0.0 or output[index].imag != 0.0:
                raise EventValidationError(
                    f"帧 {frame} 的实 pole #{index} 的 drive/output 虚部必须为零"
                )
    if not np.all(np.isfinite(drive)) or not np.all(np.isfinite(output)):
        raise EventValidationError(f"帧 {frame} 的输入字段必须有限")
    return Event(**common, dt=dt, drive=drive, output=output, gate=gate)


def events_from_payload(
    payload: Mapping[str, Any],
    models: Mapping[str, "SSMModel"],
    stream_model: Optional[Mapping[str, str]] = None,
) -> list[Event]:
    """解析交换文件中的 stream_events 段。

    事件字典本身不带模型身份，由 ``stream_model`` 按流显式指定；
    未指定时回退到登记中的第一个模型（夹具的事件流只在该模型下使用）。
    """
    stream_model = dict(stream_model or {})
    default_model = next(iter(models))
    events: list[Event] = []
    for raw in payload["stream_events"]:
        stream = str(raw["stream"])
        model_name = stream_model.get(stream, default_model)
        if model_name not in models:
            raise EventValidationError(f"流 {stream} 绑定的模型 {model_name} 未登记")
        group = models[model_name].group(str(raw["group"]))
        events.append(build_event(raw, model_name, group))
    return events
