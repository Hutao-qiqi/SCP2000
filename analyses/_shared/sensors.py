"""Lightweight JSON-lines telemetry recorder for neural network training and inference diagnostics.

Registers forward hooks on top-level model modules to capture losses, gradient
norms, activation RMS scales, mixing parameters, weight drift, input-prediction
quantiles, and peak GPU memory into a persistent log file. Non-raising error
handling preserves numerical execution integrity while enabling reproducible
post-hoc auditing of optimization stability.
"""
from __future__ import annotations

import json
import math
import os
import re
import time

QS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
_PARAM_RE = re.compile(r"gate|scale|alpha|beta|temp|lambda|weight_.*mix", re.I)
_SEEN_ERR: set = set()


def _path():
    return os.path.join(os.environ.get("OUT_DIR") or ".", "sensors.jsonl")


def _write(rec: dict):
    try:
        p = _path()
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=_num) + "\n")
            f.flush()
    except Exception:
        pass


def _num(x):
    try:
        return float(x)
    except Exception:
        return str(x)[:80]


def _err(step, where, ex):
    k = (where, ex.__class__.__name__)
    if k in _SEEN_ERR:
        return
    _SEEN_ERR.add(k)
    _write({"step": step, "t": time.time(), "sensor_error": f"{where}: {ex.__class__.__name__}: {str(ex)[:200]}"})


def _to_float(x):
    """float of a python number / 0-d tensor / numpy scalar; nan stays nan."""
    try:
        if hasattr(x, "detach"):
            x = x.detach()
            if x.numel() != 1:
                x = x.float().mean()
            return float(x.item())
        return float(x)
    except Exception:
        return float("nan")


def log_sensor(step, **values):
    """Free-form record: log_sensor(step, val_pearson=0.4, lr=1e-4). Never raises."""
    try:
        _write({"step": int(step), "t": time.time(), "values": {k: _to_float(v) for k, v in values.items()}})
    except Exception as ex:
        _err(step, "log_sensor", ex)


def _tensors(o):
    if hasattr(o, "detach"):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _tensors(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _tensors(v)


def _rms(o):
    tot, n = 0.0, 0
    for t in _tensors(o):
        if t.is_floating_point() or t.is_complex():
            t = t.detach().float()
            tot += float((t * t).sum().item())
            n += t.numel()
    return math.sqrt(tot / n) if n else None


def _quant(o, limit=200_000):
    import torch
    ts = [t.detach().float().flatten() for t in _tensors(o) if t.is_floating_point()]
    if not ts:
        return None
    x = torch.cat([t.cpu() for t in ts])
    if x.numel() > limit:
        x = x[torch.randperm(x.numel())[:limit]]
    nan = torch.isnan(x) | torch.isinf(x)
    frac_nan = float(nan.float().mean().item()) if x.numel() else 0.0
    x = x[~nan]
    if x.numel() == 0:
        return {"frac_nan": frac_nan}
    q = torch.quantile(x, torch.tensor(QS)) if x.numel() < 16_000_000 else x.sort().values[[int(p * (x.numel() - 1)) for p in QS]]
    return {"q": [round(float(v), 6) for v in q], "mean": float(x.mean()), "std": float(x.std()) if x.numel() > 1 else 0.0,
            "frac_nan": frac_nan}


class Sensors:
    def __init__(self, model=None, every: int = 50, modules=None):
        self.model, self.every = model, max(1, int(every))
        self._out: dict = {}
        self._hooks = []
        self._ref: dict = {}
        self._mods = {}
        try:
            if model is not None:
                kids = dict(model.named_children()) if modules is None else {n: dict(model.named_modules())[n] for n in modules}
                self._mods = kids
                for name, m in kids.items():
                    self._hooks.append(m.register_forward_hook(self._hook(name)))
        except Exception as ex:
            _err(-1, "init", ex)

    def _hook(self, name):
        def h(_m, _i, out):
            try:
                self._out[name] = _rms(out)
            except Exception as ex:
                _err(-1, "hook", ex)
        return h

    def step(self, step, losses=None, inputs=None, preds=None, **values):
        try:
            step = int(step)
            if step % self.every and step != 0:
                return
            import torch
            with torch.no_grad():
                rec = {"step": step, "t": time.time()}
                if losses is not None:
                    ls = {k: _to_float(v) for k, v in (losses.items() if isinstance(losses, dict) else [("loss", losses)])}
                    ls["total"] = sum(v for v in ls.values() if not math.isnan(v)) if ls else float("nan")
                    if any(math.isnan(v) or math.isinf(v) for v in ls.values()):
                        ls["total"] = float("nan")
                    rec["losses"] = ls
                if values:
                    rec["values"] = {k: _to_float(v) for k, v in values.items()}
                if self.model is not None:
                    by, g2 = {}, 0.0
                    for name, m in self._mods.items() or [("model", self.model)]:
                        s = 0.0
                        for p in m.parameters():
                            if p.grad is not None:
                                s += float(p.grad.detach().float().pow(2).sum().item())
                        by[name] = math.sqrt(s)
                        g2 += s
                    rec["grad_norm"] = math.sqrt(g2)
                    rec["grad_norm_by_module"] = by
                    om = {k: v for k, v in self._out.items() if v is not None}
                    rec["out_mag"] = om
                    tot = sum(om.values())
                    rec["contrib"] = {k: (v / tot if tot else 0.0) for k, v in om.items()}
                    params, delta = {}, {}
                    for name, p in self.model.named_parameters():
                        if p.numel() <= 16 and _PARAM_RE.search(name):
                            params[name] = [round(float(x), 6) for x in p.detach().float().flatten().tolist()]
                    for name, m in self._mods.items():
                        vec = [p.detach().float().flatten() for p in m.parameters()]
                        if not vec:
                            continue
                        cur = torch.cat(vec)
                        if name not in self._ref:
                            self._ref[name] = (cur.clone().cpu(), float(cur.norm().item()))
                        ref, nrm = self._ref[name]
                        delta[name] = float((cur.cpu() - ref).norm().item()) / (nrm + 1e-12)
                    rec["params"] = params
                    rec["param_delta"] = delta
                if inputs is not None:
                    rec["inputs_q"] = _quant(inputs)
                if preds is not None:
                    rec["preds_q"] = _quant(preds)
                if torch.cuda.is_available():
                    rec["cuda_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                _write(rec)
        except Exception as ex:
            _err(step, "step", ex)

    def close(self):
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks = []
