"""命令行维护入口：核对 pending 帧、续流边界、模型身份与误差。

用法（隔离模式）：

    python -I -m ssm_swap.audit fixtures/stream_state.json
    python -I -m ssm_swap.audit fixtures/stream_state.json --load-scale

输出 JSON，便于维护人员检查哪些帧仍在等数据、可用于续流的边界、
模型身份指纹，以及长跨度/近零衰减下的状态与读出误差。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    LoadConfig,
    build_load_model,
    error_metrics,
    load_models,
    reference_readout,
    reference_sequential,
    run_exchange,
    run_load,
    step,
)


def audit_exchange(payload: dict[str, Any]) -> dict[str, Any]:
    results = run_exchange(payload)
    models = load_models(payload)
    report: dict[str, Any] = {
        "models": {
            name: {"fingerprint": model.fingerprint,
                   "groups": {gid: g.width for gid, g in model.groups.items()}}
            for name, model in models.items()
        },
        "requests": {},
    }
    for key, result in results.items():
        report["requests"][key] = {
            "frames": [
                {"frame": f.frame, "certified": f.certified,
                 "readout": f.readout,
                 "pending_reason": f.pending_reason}
                for f in result.frames
            ],
            "pending": {f"{s}/{g}": frames for (s, g), frames in result.pending.items()},
            "continuations": {
                f"{s}/{g}": {"next_frame": c.next_frame, "prefix": c.prefix,
                             "model": c.model_name, "certified": c.certified}
                for (s, g), c in result.continuations.items()
            },
            "segments": [
                {"id": p.segment_id, "start": p.start_frame, "end": p.end_frame,
                 "reset_frame": p.reset_frame, "chunks": len(p.chunks)}
                for p in result.segments
            ],
        }
    return report


def audit_precision(payload: dict[str, Any], frames: int = 3000) -> dict[str, Any]:
    """长跨度 + 近零衰减的高精度顺序核验。"""
    model = load_models(payload)["X"]
    group = model.group("slow")
    rng = np.random.Generator(np.random.PCG64(2026))
    seq_frames = []
    for i in range(frames):
        dt = 4096.0 if i == frames // 2 else float(rng.uniform(0.05, 0.5))
        re = rng.normal(size=group.width)
        im = np.zeros(group.width)
        if group.width > 1:
            im[:-1] = rng.normal(size=group.width - 1)  # 末位实 pole 虚部为零
        drive = re + 1j * im
        seq_frames.append((dt, drive))
    ref = reference_sequential(group.poles, group.initial, seq_frames)
    x = group.initial.copy()
    seq = []
    for dt, drive in seq_frames:
        x = step(group.poles, x, dt, drive)
        seq.append(x.copy())
    abs_err, rel_err = error_metrics(ref, np.stack(seq))
    # 抽一帧做读出核验。
    sample = frames // 2 + 3
    output_re = rng.normal(size=group.width)
    output_im = np.zeros(group.width)
    if group.width > 1:
        output_im[:-1] = 0.5
    output = output_re + 1j * output_im
    gate = 0.625
    from .numerics import readout

    got_ro = readout(group.poles, seq[sample], output, gate)
    ref_ro = reference_readout(group.poles, ref[sample], output, gate)
    return {
        "frames": frames,
        "max_abs_error": abs_err,
        "max_rel_error": rel_err,
        "abs_tol": 1e-8,
        "rel_tol": 1e-7,
        "contract_satisfied": abs_err <= 1e-8 or rel_err <= 1e-7,
        "readout_abs_error": abs(got_ro - ref_ro),
        "near_zero_pole_finite": bool(np.isfinite(seq[-1][1])),
        "near_zero_pole_value": [seq[-1][1].real, seq[-1][1].imag],
    }


def audit_load_scale(payload: dict[str, Any]) -> dict[str, Any]:
    config = LoadConfig.from_payload(payload)
    model = build_load_model(config)
    result, budget, info = run_load(config, model)
    full_trajectory_bytes = (
        config.frames * config.streams * model.group("pressure").width
        * np.dtype(np.complex128).itemsize
    )
    return {
        "config": config.__dict__,
        "observations": info,
        "segments": len(result.segments),
        "chunks": len(result.chunk_records),
        "window_frames": len(result.frames),
        "uncertified_frames": sum(not f.certified for f in result.frames),
        "continuations": {
            f"{s}/{g}": c.next_frame for (s, g), c in result.continuations.items()
        },
        "full_trajectory_bytes": full_trajectory_bytes,
        "workspace": budget.audit(),
        "within_budget": budget.peak_bytes <= config.workspace_bytes,
        "no_full_trajectory_storage": budget.peak_bytes < full_trajectory_bytes // 4,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="选择性扫描交换算子维护审计")
    parser.add_argument("payload", type=Path, help="交换 JSON 文件路径")
    parser.add_argument("--load-scale", action="store_true",
                        help="额外运行长流分块压力场景审计")
    parser.add_argument("--precision-frames", type=int, default=3000)
    args = parser.parse_args(argv)

    payload = json.loads(args.payload.read_text(encoding="utf-8"))
    report = {
        "exchange": audit_exchange(payload),
        "precision": audit_precision(payload, frames=args.precision_frames),
    }
    if args.load_scale:
        report["load_scale"] = audit_load_scale(payload)
    json.dump(report, sys.stdout, ensure_ascii=False, indent=2, default=_json_default)
    sys.stdout.write("\n")
    return 0


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"不可序列化的类型 {type(obj)!r}")


if __name__ == "__main__":
    raise SystemExit(main())
