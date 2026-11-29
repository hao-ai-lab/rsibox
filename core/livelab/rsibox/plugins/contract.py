"""Shared 6-seam native engine plugin contract and RSIBox dev-mode gate.

Zero hard imports of ``torch``, ``sglang``, ``vllm``, or ``fastapi`` at import time.
Plugins stay inert and return immediately unless ``RSIBOX_DEV_MODE=1``.
"""
from __future__ import annotations

import importlib
import inspect
import json
import os
import types
from typing import Any, Mapping, Protocol, runtime_checkable

from .. import server as _server

ENV_DEV_MODE, ENV_STATE_DIR, ENV_TOKEN, ENV_URL = "RSIBOX_DEV_MODE", "RSIBOX_STATE_DIR", "RSIBOX_TOKEN", "RSIBOX_URL"
SEAM_NAMES: tuple[str, ...] = ("config_hot_swap", "weight_transport", "code_hot_swap", "graph_swizzle_or_recapture", "state_guard_and_reset", "quiesce_resume_hooks")
ALLOWED_LIVE_CONFIG_KEYS: frozenset[str] = frozenset({
    "max_num_running_reqs", "max_num_scheduled_tokens", "scheduling_policy",
    "max_running_requests", "max_num_seqs", "max_prefill_tokens", "disable_radix_cache", "schedule_conservativeness",
})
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


def emit_box_file(state_dir: str | os.PathLike | None, *, url: str, lab: str, token: str | None = None, port: int | None = None, host: str | None = None, pid: int | None = None, extra: dict[str, Any] | None = None, environ: Mapping[str, str] | None = None) -> tuple[str, str | None]:
    tok = token or resolve_token(environ)
    return tok, _server.write_box_file(state_dir, url=url, token=tok, lab=lab, pid=pid, host=host, port=port, extra=extra)


def maybe_emit_plugin_box(state_dir: str | None, *, engine: str, url: str | None, environ: Mapping[str, str], preserve_http: bool = False) -> str | None:
    if not (eff_dir := state_dir or environ.get(ENV_STATE_DIR)):
        return None
    existing_path = os.path.join(eff_dir, _server.BOX_FILE)
    if preserve_http and os.path.isfile(existing_path):
        try:
            with open(existing_path, encoding="utf-8") as handle:
                if str(json.load(handle).get("url", "")).startswith(("http://", "https://")):
                    return existing_path
        except (OSError, ValueError):
            pass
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


def _apply_allowlisted_config(target: Any, updates: Mapping[str, Any], allowed_keys: frozenset[str]) -> dict[str, Any]:
    cfg_objs = [o for o in (target, getattr(target, "server_args", None), getattr(target, "scheduler_config", None), getattr(target, "config", None)) if o is not None]
    updated, rejected = {}, {}
    for key, value in updates.items():
        if not isinstance(key, str) or key not in allowed_keys:
            rejected[str(key)] = "unsupported live config key"
        elif not isinstance(value, (int, float, bool, str)):
            rejected[key] = "live config value must be scalar (int/float/bool/str)"
        else:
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


def apply_live_config(target: Any, updates: Mapping[str, Any] | None, *, allowed_keys: frozenset[str] = ALLOWED_LIVE_CONFIG_KEYS) -> dict[str, Any]:
    """Delegate live config updates to native engine hooks or apply allowlisted scalar keys."""
    if not isinstance(updates, Mapping) or not updates:
        return {"ok": False, "error": "updates must be a non-empty mapping", "updated": {}}
    if callable(native_fn := getattr(target, "apply_live_config", None)):
        try:
            res = native_fn(dict(updates))
        except (ValueError, TypeError) as exc:
            return {"ok": False, "updated": {}, "rejected": dict(updates), "error": str(exc)}
        if inspect.isawaitable(res):
            if hasattr(res, "close"):
                res.close()
            return {"ok": False, "updated": {}, "rejected": dict(updates), "error": "async apply_live_config requires await"}
        return {"ok": True, "updated": res, "rejected": {}}
    if callable(getattr(target, "set_internal_state", None)):
        io_mod = import_optional("sglang.srt.managers.io_struct")
        req_cls = getattr(io_mod, "SetInternalStateReq", None) if io_mod is not None else None
        req = req_cls(server_args=dict(updates)) if callable(req_cls) else types.SimpleNamespace(server_args=dict(updates))
        try:
            out = target.set_internal_state(req)
        except (ValueError, TypeError) as exc:
            return {"ok": False, "updated": {}, "rejected": dict(updates), "error": str(exc)}
        ok = bool(out.get("updated") if isinstance(out, Mapping) else getattr(out, "updated", out))
        msg = out.get("message") if isinstance(out, Mapping) else getattr(out, "message", None)
        return {"ok": ok, "updated": dict(updates) if ok else {}, "rejected": {} if ok else dict(updates), **({"message": msg} if msg else ({} if ok else {"error": "set_internal_state rejected update"}))}
    return _apply_allowlisted_config(target, updates, allowed_keys)


async def apply_live_config_async(target: Any, updates: Mapping[str, Any] | None, *, allowed_keys: frozenset[str] = ALLOWED_LIVE_CONFIG_KEYS) -> dict[str, Any]:
    """Async variant of ``apply_live_config`` supporting ``async def EngineClient.apply_live_config``."""
    if isinstance(updates, Mapping) and updates and callable(native_fn := getattr(target, "apply_live_config", None)):
        try:
            res = native_fn(dict(updates))
            return {"ok": True, "updated": (await res if inspect.isawaitable(res) else res), "rejected": {}}
        except (ValueError, TypeError) as exc:
            return {"ok": False, "updated": {}, "rejected": dict(updates), "error": str(exc)}
    return apply_live_config(target, updates, allowed_keys=allowed_keys)
