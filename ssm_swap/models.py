"""模型登记：分组对角 pole、模型初态与身份指纹。

复数按 [实部, 虚部] 存储；虚部非零者代表正频状态及其共轭伙伴，
虚部为零者表示一个独立实 pole（此时 drive/output/初态虚部必须为零）。
pole 与计算状态至少 binary64；输入依赖字段允许 binary16，入口处统一转 binary64。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

from .errors import EventValidationError

_COMPLEX_DT = np.complex128
_REAL_DT = np.float64


def _to_complex_vector(rows: Iterable[Iterable[float]]) -> np.ndarray:
    arr = np.asarray([list(row) for row in rows], dtype=_REAL_DT)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise EventValidationError("复数字段必须是 [实部, 虚部] 二元组的序列")
    return (arr[:, 0] + 1j * arr[:, 1]).astype(_COMPLEX_DT, copy=False)


@dataclass(frozen=True)
class SSMGroup:
    """一个组内的对角 pole 向量与模型初态。"""

    id: str
    poles: np.ndarray  # complex128, shape (P,)
    initial: np.ndarray  # complex128, shape (P,)

    def __post_init__(self) -> None:
        if self.poles.shape != self.initial.shape or self.poles.ndim != 1:
            raise EventValidationError(f"组 {self.id} 的 pole 与初态形状必须一致")
        if not np.all(np.isfinite(self.poles)):
            raise EventValidationError(f"组 {self.id} 的 pole 必须有限")
        if np.any(self.poles.real > 0.0):
            raise EventValidationError(f"组 {self.id} 存在实部为正的 pole，衰减必须非正")
        # 实 pole 的初态虚部必须为零。
        real_mask = self.poles.imag == 0.0
        if np.any(self.initial[real_mask].imag != 0.0):
            raise EventValidationError(f"组 {self.id} 的实 pole 初态虚部必须为零")

    @property
    def width(self) -> int:
        return self.poles.shape[0]

    def is_real_pole(self, index: int) -> bool:
        return self.poles[index].imag == 0.0


class SSMModel:
    """一次交换中使用的模型版本，含若干组与可认证的模型指纹。"""

    def __init__(self, name: str, groups: Iterable[SSMGroup]):
        self.name = name
        self.groups: dict[str, SSMGroup] = {}
        for group in groups:
            if group.id in self.groups:
                raise EventValidationError(f"模型 {name} 中组 {group.id} 重复")
            self.groups[group.id] = group
        if not self.groups:
            raise EventValidationError(f"模型 {name} 至少需要一个组")
        self._fingerprint = hashlib.blake2b(
            self._canonical().encode("utf-8"), digest_size=16
        ).hexdigest()

    def _canonical(self) -> str:
        payload = []
        for gid, group in self.groups.items():
            payload.append(
                (
                    gid,
                    [(float(p.real), float(p.imag)) for p in group.poles],
                    [(float(x.real), float(x.imag)) for x in group.initial],
                )
            )
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @property
    def fingerprint(self) -> str:
        """模型身份：pole 与初态的规范哈希，宽度相同也不会撞身份。"""
        return self._fingerprint

    def group(self, group_id: str) -> SSMGroup:
        if group_id not in self.groups:
            raise EventValidationError(f"模型 {self.name} 没有组 {group_id}")
        return self.groups[group_id]

    @classmethod
    def from_dict(cls, name: str, payload: Mapping[str, Any]) -> "SSMModel":
        groups = []
        for raw in payload["groups"]:
            groups.append(
                SSMGroup(
                    id=str(raw["id"]),
                    poles=_to_complex_vector(raw["poles"]),
                    initial=_to_complex_vector(raw["initial"]),
                )
            )
        return cls(name, groups)


def load_models(payload: Mapping[str, Any]) -> dict[str, SSMModel]:
    """解析交换文件中的 models 段。"""
    return {
        str(name): SSMModel.from_dict(str(name), spec)
        for name, spec in payload["models"].items()
    }
