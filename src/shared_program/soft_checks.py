"""Record non-fatal numeric, leakage, contract, and invariant checks during training and evaluation without halting execution. Failed checks emit warnings, log to stderr, append JSON lines to sensors.jsonl when an output directory is set, and accumulate in a process-wide summary tally for downstream auditability and reproducibility, while structural shape and type errors continue to raise immediately."""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

_LOCK = threading.Lock()
_TALLY: Dict[str, Dict[str, Any]] = {}
_OUT_DIR: Optional[Path] = None


class SoftCheckWarning(UserWarning):
    pass


def set_out_dir(path) -> None:
    global _OUT_DIR
    with _LOCK:
        _OUT_DIR = Path(path) if path else None


def _sensor_path() -> Optional[Path]:
    with _LOCK:
        out_dir = _OUT_DIR
    base = out_dir or (Path(os.environ["OUT_DIR"]) if os.environ.get("OUT_DIR") else None)
    return base / "sensors.jsonl" if base else None


def _sanitize_nonfinite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, list):
        return [_sanitize_nonfinite(item) for item in value]
    return value


def _plain(value: Any) -> Any:
    try:
        import torch
        if isinstance(value, torch.Tensor):
            tensor_cpu = value.detach().cpu()
            value = float(tensor_cpu.item()) if tensor_cpu.numel() == 1 else tensor_cpu.tolist()
    except Exception:
        pass
    try:
        import numpy as np
        if isinstance(value, np.generic):
            value = value.item()
        elif isinstance(value, np.ndarray):
            value = value.item() if value.size == 1 else value.tolist()
    except Exception:
        pass
    return _sanitize_nonfinite(value)


def check(name: str, ok: bool, *, value: Any = None, detail: str = "") -> bool:
    """Record one evaluation of a check; on failure log it and carry on. Returns ok."""
    ok = bool(ok)
    value = _plain(value)
    with _LOCK:
        row = _TALLY.setdefault(name, {"evaluations": 0, "failures": 0, "first_failure": None,
                                       "last_value": None, "max_abs_value": None})
        row["evaluations"] += 1
        row["last_value"] = value
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            abs_val = abs(value)
            row["max_abs_value"] = abs_val if row["max_abs_value"] is None else max(row["max_abs_value"], abs_val)
        if ok:
            return True
        row["failures"] += 1
        n_failures = row["failures"]
        if row["first_failure"] is None:
            row["first_failure"] = {"time": time.time(), "value": value, "detail": detail}
    msg = f"[soft-check] {name} failed (value={value!r}) {detail}".rstrip()
    warnings.warn(msg, SoftCheckWarning, stacklevel=2)  # Python shows each call site once by default
    if n_failures in (1, 10, 100, 1000, 10000):
        print(f"{msg} [failure #{n_failures}]", file=sys.stderr, flush=True)
    path = _sensor_path()
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"t": time.time(), "sensor": "soft_check", "name": name, "ok": False,
                                     "value": value, "detail": detail}, default=str) + "\n")
        except OSError:
            pass
    return False


def summary() -> Dict[str, Any]:
    with _LOCK:
        rows = {k: dict(v) for k, v in sorted(_TALLY.items())}
    return {"failed_checks": sorted(k for k, v in rows.items() if v["failures"]),
            "total_failures": sum(v["failures"] for v in rows.values()), "checks": rows}


def reset() -> None:
    with _LOCK:
        _TALLY.clear()
