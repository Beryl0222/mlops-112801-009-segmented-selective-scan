"""可交换的续流状态。

一份续流状态携带的不仅是数值向量，还包括拼接兼容所需的全部身份：
模型指纹、流标识、组标识、下一帧位置、所属前缀哈希。
仅凭数值长度相同不允许拼接（模型 X/Y pole 不同即身份不同）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .errors import IdentityMismatchError, IncompatibleSpliceError


def _chain_prefix(parent: str, model_fp: str, stream: str, group: str, frame: int) -> str:
    payload = json.dumps(
        [parent, model_fp, stream, group, frame], separators=(",", ":"), sort_keys=True
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def initial_prefix(model_fp: str, stream: str, group: str) -> str:
    return _chain_prefix("model-initial", model_fp, stream, group, -1)


def segment_prefix(
    model_fp: str,
    stream: str,
    group: str,
    end_frame: int,
    reset_frame: int | None = None,
) -> str:
    """段前缀：只依赖模型身份、流/组、reset 锚点与段末帧号。

    非 reset 段从模型初态锚定；reset 段以 reset 帧号为锚点。
    该值与切块方式、调用次数无关，因此一次性批量与多段续流得到同一身份。
    """
    anchor = reset_frame if reset_frame is not None else -1
    base = _chain_prefix(
        "reset" if reset_frame is not None else "model-initial",
        model_fp, stream, group, anchor,
    )
    return _chain_prefix(base, model_fp, stream, group, end_frame)


@dataclass(frozen=True)
class ContinuationState:
    """处理完 frame 之后、位于 next_frame 的可认证状态。"""

    model_fingerprint: str
    model_name: str
    stream: str
    group: str
    next_frame: int
    prefix: str
    state: np.ndarray  # complex128, shape (P,)
    certified: bool = True

    def splice_compatible(self, other: "ContinuationState") -> None:
        """检查另一份状态能否接在本状态之后，不行就抛错。"""
        if self.model_fingerprint != other.model_fingerprint:
            raise IdentityMismatchError(
                f"模型身份不同：{self.model_name}({self.model_fingerprint[:8]}) "
                f"vs {other.model_name}({other.model_fingerprint[:8]})"
            )
        if self.stream != other.stream or self.group != other.group:
            raise IdentityMismatchError(
                f"流/组身份不同：{self.stream}/{self.group} vs {other.stream}/{other.group}"
            )
        if other.next_frame != self.next_frame:
            raise IncompatibleSpliceError(
                f"相邻帧位置不连续：本状态下一帧 {self.next_frame}，"
                f"续流段起点 {other.next_frame - 1}（其下一帧 {other.next_frame}）"
            )
        if other.prefix != self.prefix:
            raise IncompatibleSpliceError("前缀链接不一致，两份状态不属于同一条可认证链路")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "model_fingerprint": self.model_fingerprint,
            "stream": self.stream,
            "group": self.group,
            "next_frame": self.next_frame,
            "prefix": self.prefix,
            "certified": self.certified,
            "state": [[float(z.real), float(z.imag)] for z in self.state],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ContinuationState":
        rows = np.asarray(payload["state"], dtype=np.float64)
        state = (rows[:, 0] + 1j * rows[:, 1]).astype(np.complex128)
        return cls(
            model_fingerprint=str(payload["model_fingerprint"]),
            model_name=str(payload["model"]),
            stream=str(payload["stream"]),
            group=str(payload["group"]),
            next_frame=int(payload["next_frame"]),
            prefix=str(payload["prefix"]),
            state=state,
            certified=bool(payload.get("certified", True)),
        )
