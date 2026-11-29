"""Process state and model weight layout guards for live-lab transactions.

Captures lightweight snapshots of torch/CUDA runtime flags, SHA-256-digested
environment variables, ``sys.path``, and model parameter storage layout without
importing ``torch`` at module load or initializing CUDA before the engine does.
"""
from __future__ import annotations

import hashlib
import os
import sys

_HEX_PREFIX = 12


def _sha256_prefix(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogateescape")).hexdigest()[:_HEX_PREFIX]


def _read_attr_or_call(obj, name: str):
    val = getattr(obj, name)
    return val() if callable(val) else val


def parameter_layout(model) -> tuple[tuple[str, int, tuple[int, ...], tuple[int, ...], str], ...]:
    """Capture ``(name, data_ptr, shape, stride, dtype)`` for ``model.named_parameters()``."""
    if model is None:
        return ()
    rows = []
    for name, param in model.named_parameters():
        ptr = int(_read_attr_or_call(param, "data_ptr"))
        shape = tuple(int(dim) for dim in _read_attr_or_call(param, "shape"))
        stride = tuple(int(step) for step in _read_attr_or_call(param, "stride"))
        dtype = str(getattr(param, "dtype"))
        rows.append((str(name), ptr, shape, stride, dtype))
    return tuple(rows)


def _safe_flag(fn):
    try:
        return fn()
    except Exception as exc:
        return f"unreadable: {type(exc).__name__}"


def _read_cuda_stream(torch_mod):
    cuda = getattr(torch_mod, "cuda")
    is_available = getattr(cuda, "is_available")
    if not is_available():
        return None
    is_initialized = getattr(cuda, "is_initialized", None)
    if not (callable(is_initialized) and is_initialized()):
        return None
    return cuda.current_stream().cuda_stream


def _read_torch_flags(torch_mod) -> dict[str, object]:
    if torch_mod is None:
        return {}
    readers = {
        "default_dtype": lambda: str(torch_mod.get_default_dtype()),
        "matmul_precision": lambda: torch_mod.get_float32_matmul_precision(),
        "tf32_matmul": lambda: bool(torch_mod.backends.cuda.matmul.allow_tf32),
        "fp16_reduced_precision_reduction": lambda: bool(
            torch_mod.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        ),
        "bf16_reduced_precision_reduction": lambda: bool(
            torch_mod.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
        "tf32_cudnn": lambda: bool(torch_mod.backends.cudnn.allow_tf32),
        "cudnn_deterministic": lambda: bool(torch_mod.backends.cudnn.deterministic),
        "cudnn_benchmark": lambda: bool(torch_mod.backends.cudnn.benchmark),
        "deterministic_algorithms": lambda: bool(torch_mod.are_deterministic_algorithms_enabled()),
        "grad_enabled": lambda: bool(torch_mod.is_grad_enabled()),
        "inference_mode": lambda: bool(torch_mod.is_inference_mode_enabled()),
        "cuda_stream": lambda: _read_cuda_stream(torch_mod),
    }
    return {name: _safe_flag(fn) for name, fn in readers.items()}


def fingerprint_process_state(torch_mod=None, environ=None, path=None) -> dict:
    """Snapshot torch/CUDA flags, SHA-256 env digests (never raw values), and ``sys.path``."""
    resolved_torch = sys.modules.get("torch") if torch_mod is None else torch_mod
    env_map = os.environ if environ is None else environ
    path_seq = sys.path if path is None else path
    return {
        "flags": _read_torch_flags(resolved_torch),
        "env": {
            str(k): _sha256_prefix(str(v))
            for k, v in sorted(env_map.items(), key=lambda kv: str(kv[0]))
        },
        "path": _sha256_prefix("\0".join(str(item) for item in path_seq)),
    }


def drift(before: dict, after: dict) -> dict[str, list[str]]:
    """Compare two process-state snapshots into human-readable ``flags``, ``env``, ``path`` diffs."""
    b_flags = (before or {}).get("flags") or {}
    a_flags = (after or {}).get("flags") or {}
    flag_diffs = []
    if b_flags:
        for name in sorted(set(b_flags) | set(a_flags)):
            was = b_flags.get(name, "<absent>")
            now = a_flags.get(name, "<absent>")
            if name == "cuda_stream" and was is None and now == 0:
                continue
            if was != now or (name in b_flags) != (name in a_flags):
                flag_diffs.append(f"{name} {was} -> {now}")

    b_env = (before or {}).get("env") or {}
    a_env = (after or {}).get("env") or {}
    env_diffs = []
    for name in sorted(set(b_env) | set(a_env)):
        if name not in b_env:
            env_diffs.append(f"{name} added")
        elif name not in a_env:
            env_diffs.append(f"{name} removed")
        elif b_env[name] != a_env[name]:
            env_diffs.append(f"{name} changed")

    path_diffs = (
        ["sys.path changed"]
        if (before or {}).get("path") != (after or {}).get("path")
        else []
    )
    return {"flags": flag_diffs, "env": env_diffs, "path": path_diffs}


class ProcessStateGuard:
    """Guard ensuring torch/CUDA flags and ``sys.path`` stay invariant across transactions."""

    def __init__(self, torch_mod=None, environ=None, path=None):
        self._torch_mod = torch_mod
        self._environ = environ
        self._path = path
        self.ref: dict | None = None

    def now(self) -> dict:
        return fingerprint_process_state(
            torch_mod=self._torch_mod, environ=self._environ, path=self._path
        )

    def reference(self) -> dict:
        if self.ref is None:
            self.ref = self.now()
        return self.ref

    def reset_reference(self) -> dict:
        self.ref = self.now()
        return self.ref

    def moved(self) -> dict[str, list[str]] | None:
        if self.ref is None:
            return None
        cur = self.now()
        d = drift(self.ref, cur)
        # Latch lazy torch flags or clean None -> 0 CUDA stream init so subsequent edits still trip.
        if not self.ref.get("flags") and cur.get("flags"):
            self.ref["flags"] = dict(cur["flags"])
        elif (
            self.ref["flags"].get("cuda_stream") is None
            and cur.get("flags", {}).get("cuda_stream") == 0
        ):
            self.ref["flags"]["cuda_stream"] = 0
        return d

    def verify(self) -> str:
        d = self.moved()
        if d is None:
            return "ok"
        fatal = d["flags"] + d["path"]
        if fatal:
            raise RuntimeError(f"process state drifted: {'; '.join(fatal)}")
        return "ok"


def _normalize_models(models) -> dict:
    if models is None:
        return {}
    if isinstance(models, dict):
        return dict(models)
    if hasattr(models, "named_parameters"):
        return {"model": models}
    out = {}
    for idx, item in enumerate(models):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            out[item[0]] = item[1]
        else:
            out[f"model_{idx}"] = item
    return out


class WeightIntegrityGuard:
    """Guard ensuring model parameter storage pointers, shapes, strides, and dtypes stay fixed."""

    def __init__(self, models=None):
        self.models: dict = _normalize_models(models)
        self.ref: dict[str, tuple] | None = None

    def reference(self) -> dict[str, tuple]:
        if self.ref is None:
            self.ref = {name: parameter_layout(model) for name, model in self.models.items()}
        return self.ref

    def reset_reference(self) -> dict[str, tuple]:
        self.ref = {name: parameter_layout(model) for name, model in self.models.items()}
        return self.ref

    def moved(self) -> list[str] | None:
        if self.ref is None:
            return None
        diffs: list[str] = []
        for model_name, base_layout in self.ref.items():
            if model_name not in self.models:
                diffs.append(f"{model_name}: model missing")
                continue
            cur_layout = parameter_layout(self.models[model_name])
            base_by_name = {row[0]: row for row in base_layout}
            cur_by_name = {row[0]: row for row in cur_layout}
            for pname, (_, b_ptr, b_shape, b_stride, b_dtype) in base_by_name.items():
                if pname not in cur_by_name:
                    diffs.append(f"{model_name}.{pname} disappeared")
                    continue
                _, c_ptr, c_shape, c_stride, c_dtype = cur_by_name[pname]
                if c_ptr != b_ptr:
                    diffs.append(f"{model_name}.{pname} data_ptr {b_ptr:#x} -> {c_ptr:#x}")
                if c_shape != b_shape:
                    diffs.append(f"{model_name}.{pname} shape {b_shape} -> {c_shape}")
                if c_stride != b_stride:
                    diffs.append(f"{model_name}.{pname} stride {b_stride} -> {c_stride}")
                if c_dtype != b_dtype:
                    diffs.append(f"{model_name}.{pname} dtype {b_dtype} -> {c_dtype}")
            for pname in cur_by_name:
                if pname not in base_by_name:
                    diffs.append(f"{model_name}.{pname} added")
            if not diffs and cur_layout != base_layout:
                diffs.append(f"{model_name}: parameter layout order changed")
        return diffs

    def verify(self) -> str:
        diffs = self.moved()
        if diffs:
            raise RuntimeError(f"weight integrity violated: {'; '.join(diffs)}")
        return "ok"
