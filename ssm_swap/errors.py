"""选择性扫描交换算子的异常类型。"""

from __future__ import annotations


class SSMSwapError(Exception):
    """本包所有错误的基类。"""


class EventValidationError(SSMSwapError):
    """事件字段不符合《交换约定》（维度、虚部、dt、pole 符号等）。"""


class IdentityMismatchError(SSMSwapError):
    """模型版本、流、组或前缀身份不一致，禁止拼接两份状态。"""


class IncompatibleSpliceError(SSMSwapError):
    """相邻帧位置不连续或前缀链接不上，续流无依据。"""


class PendingFrameError(SSMSwapError):
    """目标帧跨越 unknown/缺帧区间，尚未取得可认证状态或读出。"""


class WorkspaceExceeded(SSMSwapError):
    """活跃工作区超出登记的字节预算。"""
