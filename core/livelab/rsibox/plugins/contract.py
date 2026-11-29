"""Shared 6-seam native engine plugin contract and RSIBox dev-mode gate.

Zero hard imports of ``torch``, ``sglang``, ``vllm``, or ``fastapi`` at import time.
"""
from __future__ import annotations

import importlib
import os
import tempfile
from typing import Any, Mapping, Protocol, runtime_checkable

from .. import server as _server

ENV_DEV_MODE, ENV_STATE_DIR, ENV_TOKEN, ENV_URL = "RSIBOX_DEV_MODE", "RSIBOX_STATE_DIR", "RSIBOX_TOKEN", "RSIBOX_URL"
SEAM_NAMES: tuple[str, ...] = (
    "config_hot_swap", "weight_transport", "code_hot_swap",
    "graph_swizzle_or_recapture", "state_guard_and_reset", "quiesce_resume_hooks",
)
verify_bearer_auth = _server.verify_bearer_token


def import_optional(mod_name: str) -> Any | None:
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        return None


def is_dev_mode(environ: Mapping[str, str] | None = None) -> bool:
    return str((os.environ if environ is None else environ).get(ENV_DEV_MODE, "")).strip() == "1"


def resolve_token(environ: Mapping[str, str] | None = None) -> str:
    return (os.environ if environ is None else environ).get(ENV_TOKEN) or _server.generate_token()


def resolve_state_dir(default_prefix: str = "rsibox-plugin-", environ: Mapping[str, str] | None = None) -> str:
    if configured := (os.environ if environ is None else environ).get(ENV_STATE_DIR):
        os.makedirs(configured, mode=0o700, exist_ok=True)
        return os.path.abspath(configured)
    return tempfile.mkdtemp(prefix=default_prefix)


def emit_box_file(state_dir: str | os.PathLike | None, *, url: str, lab: str, token: str | None = None, port: int | None = None, host: str | None = None, pid: int | None = None, extra: dict[str, Any] | None = None, environ: Mapping[str, str] | None = None) -> tuple[str, str | None]:
    tok = token or resolve_token(environ)
    return tok, _server.write_box_file(state_dir, url=url, token=tok, lab=lab, pid=pid, host=host, port=port, extra=extra)


def maybe_emit_plugin_box(state_dir: str | None, *, engine: str, url: str | None, environ: Mapping[str, str]) -> str | None:
    if not (eff_dir := state_dir or environ.get(ENV_STATE_DIR)):
        return None
    return emit_box_file(eff_dir, url=url or environ.get(ENV_URL) or f"{engine}://local", lab=engine, environ=environ, extra={"engine": engine, "seams": list(SEAM_NAMES)})[1]


@runtime_checkable
class LiveRuntimeContract(Protocol):
    def config_hot_swap(self, updates: dict[str, Any]) -> dict[str, Any]: ...
    def weight_transport(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]: ...
    def code_hot_swap(self, plan: dict[str, Any]) -> dict[str, Any]: ...
    def graph_swizzle_or_recapture(self, spec: dict[str, Any]) -> dict[str, Any]: ...
    def state_guard_and_reset(self, kind: str = "state") -> dict[str, Any]: ...
    def quiesce_resume_hooks(self) -> Any: ...


def make_registration(engine: str, active: bool, mode: str, *, seams: tuple[str, ...] = (), box_file: str | None = None, **details: Any) -> dict[str, Any]:
    return {"ok": active or mode == "noop", "engine": engine, "active": active, "mode": mode, "seams": list(seams), "box_file": box_file, **details}


def default_quiesce_hooks(engine_name: str, target: Any = None) -> dict[str, Any]:
    return {"warmup_for_snapshot": lambda: None, "quiesce_for_snapshot": lambda: {"ok": True, "engine": engine_name, "target": target is not None}, "resume_after_restore": lambda receipt=None: {"ok": True, "engine": engine_name, "receipt": receipt}}


def apply_live_config(target: Any, updates: Mapping[str, Any] | None) -> dict[str, Any]:
    """Update mutable scalar config attributes on ``target`` and return previous values."""
    if not isinstance(updates, Mapping) or not updates:
        return {"ok": False, "error": "updates must be a non-empty mapping", "updated": {}}
    cfg_objs = [o for o in (target, getattr(target, "server_args", None), getattr(target, "scheduler_config", None), getattr(target, "config", None)) if o is not None]
    updated, rejected = {}, {}
    for key, value in updates.items():
        if not isinstance(key, str) or not key or key.startswith("_"):
            rejected[str(key)] = "invalid config key"
            continue
        for obj in cfg_objs:
            if isinstance(obj, dict) and key in obj:
                updated[key], obj[key] = {"previous": obj[key], "value": value}, value
                break
            if hasattr(obj, key) and not callable(getattr(obj, key)):
                updated[key] = {"previous": getattr(obj, key), "value": value}
                setattr(obj, key, value)
                break
        else:
            rejected[key] = "attribute not present on runtime config"
    return {"ok": not rejected, "updated": updated, "rejected": rejected}


def register_with_live_runtime(live_runtime: Any, *, engine: str, seams: Mapping[str, Any], rpcs: Mapping[str, Any] | None = None, quiesce_hooks: Any = None, weight_transport: Any = None) -> list[str]:
    """Register seams, RPCs, weight transport, and quiesce hooks on an upstream ``live_runtime``."""
    registered: list[str] = []
    if rpcs and callable(reg_rpc := getattr(live_runtime, "register_rpc", None)):
        for name, fn in rpcs.items():
            reg_rpc(name, fn)
            registered.append(f"rpc:{name}")
    elif rpcs and callable(reg_rpcs := getattr(live_runtime, "register_rpcs", None)):
        reg_rpcs(dict(rpcs))
        registered.extend(f"rpc:{name}" for name in rpcs)
    for attr, label, val in (("register_weight_transport", "seam:weight_transport", weight_transport), ("register_quiesce_hooks", "seam:quiesce_resume_hooks", quiesce_hooks)):
        if val is not None and callable(fn := getattr(live_runtime, attr, None)):
            fn(val)
            registered.append(label)
    if callable(reg_seams := getattr(live_runtime, "register_seams", None)):
        reg_seams(dict(seams))
        registered.extend(f"seam:{name}" for name in seams)
    elif callable(reg_plugin := getattr(live_runtime, "register_plugin", None)):
        reg_plugin(name="rsibox", engine=engine, seams=dict(seams))
        registered.append("plugin:rsibox")
    return registered
