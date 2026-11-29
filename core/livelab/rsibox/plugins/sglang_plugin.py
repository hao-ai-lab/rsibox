"""Native SGLang plugin (``sglang.srt.plugins`` entry point) and forward-reload helpers.

Zero hard imports of ``torch`` or ``sglang`` at module load time; ``register()`` stays inert and returns immediately unless ``RSIBOX_DEV_MODE=1``.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import hmac
import json
import os
import sys
from typing import Any, Mapping
import weakref

from kernel import coordinator as _coord, locate as _locate, session as _session, state_guard as _state_guard

from .. import lab as _lab
from . import contract as _contract

_ENGINE_SESSIONS: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
_FALLBACK_SESSIONS: OrderedDict[int, dict[str, Any]] = OrderedDict()
_MAX_FALLBACK_SESSIONS = 64
_SGLANG_RPC_TARGET = "sglang.srt.managers.scheduler.Scheduler.handle_rpc_request"


def _build_rebuild_fn(engine: Any, custom_rebuild: Any = None):
    if callable(custom_rebuild):
        return custom_rebuild
    tier_a, recapture = getattr(engine, "tier_a_swap", None), getattr(engine, "recapture", None)
    if not callable(tier_a) and not callable(recapture):
        return None
    def _rebuild(txn: str, spec: dict[str, Any]) -> dict[str, Any]:
        if callable(tier_a) and isinstance(res := tier_a(txn=txn, spec=spec), dict) and (res.get("applied") or res.get("ok")):
            return {"ok": True, "ranks": res.get("ranks") or [{"rank": 0, "ok": True, "mode": "tier_a"}]}
        if callable(recapture) and isinstance(res := recapture(txn=txn, spec=spec), dict):
            ok = bool(res.get("ok", True))
            return {"ok": ok, "error": res.get("error"), "ranks": res.get("ranks") or [{"rank": 0, "ok": ok}]}
        return {"ok": False, "error": "no compatible Tier-A or R1 rebuild handler", "ranks": []}
    return _rebuild


def _get_engine_runtime(engine: Any, mod_name: str | None = None, rebuild: Any = None) -> dict[str, Any]:
    try:
        rt = _ENGINE_SESSIONS.get(engine)
    except TypeError:
        rt = _FALLBACK_SESSIONS.get(id(engine))
        if rt is not None:
            _FALLBACK_SESSIONS.move_to_end(id(engine))
    if rt is not None:
        if mod_name and mod_name not in rt["session"].modules:
            rt["session"].modules.append(mod_name)
            rt["session"].expected[-1] = rt["session"]._fingerprint()
        if rebuild is not None or (rt["co"].rebuild is None and _build_rebuild_fn(engine) is not None):
            rt["co"].rebuild = _build_rebuild_fn(engine, rebuild)
        return rt
    s_guard = _state_guard.ProcessStateGuard()
    models = getattr(engine, "models", None)
    model_map = ({k: v for k, v in models.items() if hasattr(v, "named_parameters")} if isinstance(models, dict) else ({"model": m} if (m := getattr(engine, "model", None)) is not None and hasattr(m, "named_parameters") else {}))
    w_guard = _state_guard.WeightIntegrityGuard(model_map) if model_map else None

    def _reset_engine() -> list[str]:
        cleared = ["state_guard", *(["cache"] if callable(flush := getattr(engine, "flush_cache", None)) and (flush() or True) else [])]
        s_guard.reset_reference()
        if w_guard is not None:
            w_guard.reset_reference()
        return cleared

    participant = _coord.LocalParticipant("rank0", scope={"engine": engine}, resets={"state": _reset_engine, "R3": _reset_engine}, state_guard=s_guard, weight_guard=w_guard)
    gap_fn = getattr(engine, "run_in_step_gap", None)
    co = _lab.RecaptureCoordinator([participant], gap_fn if callable(gap_fn) else (lambda fn: fn()), rebuild=_build_rebuild_fn(engine, rebuild))
    rt = {"co": co, "participant": participant, "session": _session.Session(co, [mod_name] if mod_name else []), "state_guard": s_guard, "weight_guard": w_guard}
    try:
        _ENGINE_SESSIONS[engine] = rt
    except TypeError:
        while len(_FALLBACK_SESSIONS) >= _MAX_FALLBACK_SESSIONS:
            _FALLBACK_SESSIONS.popitem(last=False)
        _FALLBACK_SESSIONS[id(engine)] = rt
    return rt


def _resolve_module_for_path(engine: Any, path: str, module: str | None) -> str | None:
    if module:
        return module if module in sys.modules else None
    target_real = os.path.realpath(path)
    for name, mod in list(sys.modules.items()):
        if (mod_file := getattr(mod, "__file__", None)) and name != "__main__" and os.path.realpath(mod_file) == target_real:
            return name
    model_mod = getattr(type(getattr(engine, "model", None)), "__module__", None)
    for hint in (getattr(engine, "_rsibox_forward_module", None), getattr(engine, "forward_module", None), None if model_mod == "builtins" else model_mod):
        if isinstance(hint, str) and hint in sys.modules:
            return hint
    return None


def rpc_txn(target: Any, **kwargs: Any) -> dict[str, Any]:
    rt, op = _get_engine_runtime(target), kwargs.get("op", "install")
    if op == "uninstall":
        return rt["session"].uninstall(kwargs.get("txn"))
    if op == "prove":
        txn_id = kwargs.get("txn") or (rt["session"].stack[-1] if rt["session"].stack else None)
        return rt["co"].prove(txn_id, golden=kwargs.get("golden")) if txn_id else {"ok": False, "error": "no committed transaction to prove"}
    return rt["session"].install(kwargs.get("plan") or kwargs, edit_time=kwargs.get("edit_time"))


def rpc_config(target: Any, **kwargs: Any) -> dict[str, Any]:
    return _contract.apply_live_config(target, kwargs.get("updates") if isinstance(kwargs.get("updates"), Mapping) else kwargs)


def rpc_reset(target: Any, **kwargs: Any) -> dict[str, Any]:
    kind = kwargs.get("kind", "state")
    reply = _get_engine_runtime(target)["participant"].reset(kind)
    return {"ok": bool(reply.get("ok")), "kind": kind, "reply": reply}


def rpc_status(target: Any, **_kwargs: Any) -> dict[str, Any]:
    rt = _get_engine_runtime(target)
    return {**rt["session"].status(), "seams": list(_contract.SEAM_NAMES), "state_guard_drift": rt["state_guard"].moved()}


def _json_rpc(fn):
    return lambda scheduler, **kwargs: json.dumps(fn(scheduler, **kwargs), default=str)


def register(registry: Any = None, *, environ: Mapping[str, str] | None = None, state_dir: str | None = None, url: str | None = None) -> dict[str, Any]:
    """``sglang.srt.plugins`` entry point. Inert and returns immediately unless ``RSIBOX_DEV_MODE=1``."""
    if not _contract.is_dev_mode(environ):
        return _contract.make_registration("sglang", False, "noop", reason=f"{_contract.ENV_DEV_MODE}!=1")
    env = os.environ if environ is None else environ
    rpcs = {"rsibox_txn": _json_rpc(rpc_txn), "rsibox_config": _json_rpc(rpc_config), "rsibox_reset": _json_rpc(rpc_reset), "rsibox_status": _json_rpc(rpc_status)}
    box_file = _contract.maybe_emit_plugin_box(state_dir, engine="sglang", url=url, environ=env)
    lr = registry if registry is not None and callable(getattr(registry, "register_rpc", None)) else _contract.import_optional("sglang.srt.plugins.live_runtime")
    if lr is not None and callable(getattr(lr, "register_rpc", None)):
        registered = []
        for name, fn in rpcs.items():
            lr.register_rpc(name, fn)
            registered.append(f"rpc:{name}")
        if callable(reg_wt := getattr(lr, "register_weight_transport", None)):
            reg_wt("rsibox", lambda *, context=None, payload=None: list((payload or {}).get("weights", ())) if isinstance(payload, Mapping) else [])
            registered.append("weight_transport:rsibox")
        for attr, label in (("register_quiesce_hook", "quiesce_hook"), ("register_resume_hook", "resume_hook")):
            if callable(reg := getattr(lr, attr, None)):
                reg(lambda _tags=frozenset(): None)
                registered.append(label)
        return _contract.make_registration("sglang", True, "live_runtime", seams=_contract.SEAM_NAMES, box_file=box_file, registered=registered, rpcs=sorted(rpcs))
    if (hr := _contract.import_optional("sglang.srt.plugins.hook_registry")) is not None and hasattr(hr, "HookRegistry") and hasattr(hr, "HookType"):
        def _around_rpc(original_fn, scheduler, recv_req, *args, **kwargs):
            if (method := getattr(recv_req, "method", None)) in rpcs:
                msg = rpcs[method](scheduler, **(getattr(recv_req, "parameters", None) or {}))
                io_mod = _contract.import_optional("sglang.srt.managers.io_struct")
                return io_mod.RpcReqOutput(success=True, message=msg) if (io_mod is not None and hasattr(io_mod, "RpcReqOutput")) else {"success": True, "message": msg}
            return original_fn(scheduler, recv_req, *args, **kwargs)

        hr.HookRegistry.register(_SGLANG_RPC_TARGET, _around_rpc, hr.HookType.AROUND)
        return _contract.make_registration("sglang", True, "hook_registry", seams=_contract.SEAM_NAMES, box_file=box_file, hooks=[_SGLANG_RPC_TARGET])
    return _contract.make_registration("sglang", False, "unavailable", box_file=box_file, reason="neither live_runtime nor hook_registry is available")


def _verify_guards(rt: dict[str, Any]) -> None:
    rt["state_guard"].verify()
    if rt["weight_guard"] is not None:
        rt["weight_guard"].verify()

def hot_reload_forward(engine: Any, path: str | os.PathLike, sha256: str | None = None, *, module: str | None = None, targets: Any = "auto", rebuild: Any = None, accept: tuple[str, ...] | list[str] = ()) -> dict[str, Any]:
    """Hot-swap a model forward or kernel implementation inside a step gap with SHA-256 verification, witness instrumentation, and state/weight guards."""
    file_path = os.fspath(path)
    with open(file_path, "rb") as handle:
        raw_bytes = handle.read()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if sha256 is not None and not hmac.compare_digest(actual_sha.lower(), str(sha256).strip().lower()):
        return {"ok": False, "outcome": "refused", "codes": ["sha256_mismatch"], "expected_sha256": sha256, "actual_sha256": actual_sha, "error": f"sha256 mismatch for {file_path}"}
    if not (mod_name := _resolve_module_for_path(engine, file_path, module)):
        return {"ok": False, "outcome": "refused", "codes": ["module_not_loaded"], "error": f"no loaded module matches {file_path}"}
    rt = _get_engine_runtime(engine, mod_name=mod_name, rebuild=rebuild)
    live_src = rt["participant"]._live_source(mod_name)
    if live_src is None and (mod_file := getattr(sys.modules[mod_name], "__file__", None)) and os.path.isfile(mod_file):
        with open(mod_file, encoding="utf-8") as handle:
            live_src = handle.read()
    plan: dict[str, Any] = {"modules": {mod_name: {"source": raw_bytes.decode("utf-8"), "targets": targets, **({"base_hash": _locate.text_hash(live_src)} if live_src is not None else {})}}, "accept": list(accept)}
    if isinstance(rebuild, (list, tuple)) or rebuild is True or (rebuild is None and rt["co"].rebuild is not None):
        plan["rebuild"] = list(rebuild) if isinstance(rebuild, (list, tuple)) else ["R1"]
    res = rt["session"].install(plan)
    rec, outcome = res.get("receipt"), res.get("outcome") or "refused"
    if outcome == "committed":
        _verify_guards(rt)
    return {"ok": outcome == "committed", "outcome": outcome, "txn": res.get("txn"), "module": mod_name, "path": os.path.abspath(file_path), "sha256": actual_sha, "state_guard": "ok", "receipt": rec, "mechanisms": list(rec.get("actual_recipes", [])) if rec else [], "codes": [] if outcome == "committed" else (rec["decisions"]["blocking"] if rec else sorted({f["check"] for f in res.get("findings", [])})), "findings": list(rec.get("findings", [])) if rec else list(res.get("findings", []))}

def prove_forward(engine: Any, txn_id: str | None = None, *, golden: Any = None) -> dict[str, Any]:
    rt = _get_engine_runtime(engine)
    if not (target_txn := txn_id or (rt["session"].stack[-1] if rt["session"].stack else None)):
        return {"ok": False, "proven": False, "error": "no active hot_reload_forward transaction"}
    proof = rt["co"].prove(target_txn, golden=golden)
    rec = proof.get("receipt") or {}
    return {"ok": bool(proof.get("ok")), "proven": bool(proof.get("ok")), "txn": target_txn, "witness": rec.get("witness") or {}, "findings": rec.get("findings") or [], "receipt": rec}

def restore_forward(engine: Any, txn_id: str | None = None) -> dict[str, Any]:
    rt = _get_engine_runtime(engine)
    if not rt["session"].stack:
        return {"ok": False, "undone": [], "error": "no active hot_reload_forward transaction"}
    res = rt["session"].uninstall(txn_id)
    _verify_guards(rt)
    return {"ok": bool(res.get("ok")), "undone": list(res.get("undone", [])), "state": rt["session"].state(), "findings": list(res.get("findings", [])), "state_guard": "ok"}
