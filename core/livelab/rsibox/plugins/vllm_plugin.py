"""Native vLLM general and endpoint plugins (``vllm.general_plugins`` and ``vllm.endpoint_plugins``).

Zero hard imports of ``torch``, ``vllm``, or ``fastapi`` at module load time;
entry points stay inert and return immediately unless ``RSIBOX_DEV_MODE=1``.
"""
import inspect
import json
import os
import socket
from typing import Any, Mapping

from . import contract as _contract

_ALLOWED_METHODS: dict[str, tuple[str, ...]] = {"status": ("GET",), "info": ("GET",), "source": ("GET",), "receipts": ("GET",), "install": ("POST",), "check": ("POST",), "reset": ("POST",), "uninstall": ("POST",), "config": ("GET", "POST")}
ENDPOINT_ROUTES: tuple[tuple[str, str], ...] = tuple((m, verb) for verb, methods in _ALLOWED_METHODS.items() for m in methods)
_CONFIG_VIEW_FIELDS = ("max_num_seqs", "max_num_batched_tokens", "max_num_running_reqs", "max_num_scheduled_tokens", "max_running_requests", "max_prefill_tokens", "policy", "scheduling_policy", "enable_chunked_prefill")


def _read_live_config_view(engine_client: Any) -> dict[str, Any]:
    vllm_cfg = getattr(engine_client, "vllm_config", None)
    for cand in (getattr(engine_client, "config", None), getattr(engine_client, "server_args", None), getattr(engine_client, "scheduler_config", None), getattr(vllm_cfg, "scheduler_config", None)):
        if isinstance(cand, dict):
            return dict(cand)
        if cand is not None and (fields := {k: getattr(cand, k) for k in _CONFIG_VIEW_FIELDS if hasattr(cand, k) and isinstance(getattr(cand, k), (int, float, bool, str))}):
            return fields
    return {}


def register_general(*, environ: Mapping[str, str] | None = None, state_dir: str | None = None, url: str | None = None) -> dict[str, Any]:
    """``vllm.general_plugins`` entry point. Inert unless ``RSIBOX_DEV_MODE=1``."""
    if not _contract.is_dev_mode(environ):
        return _contract.make_registration("vllm", False, "noop", reason=f"{_contract.ENV_DEV_MODE}!=1")
    env = os.environ if environ is None else environ
    box_file = _contract.maybe_emit_plugin_box(state_dir, engine="vllm", url=url, environ=env, preserve_http=True)
    if (lr := _contract.import_optional("vllm.plugins.live_runtime")) is not None and callable(getattr(lr, "register_worker_rpc", None)):
        registered: list[str] = []
        for name, fn in (
            ("rsibox_txn", lambda worker, payload=None: {"ok": True, "worker": type(worker).__name__, "staged": bool(payload)}),
            ("rsibox_reset", lambda worker, kind="state": {"ok": True, "worker": type(worker).__name__, "kind": kind}),
            ("rsibox_status", lambda worker, _p=None: {"ok": True, "worker": type(worker).__name__, "seams": list(_contract.SEAM_NAMES)}),
        ):
            lr.register_worker_rpc(name, fn)
            registered.append(f"worker_rpc:{name}")
        for attr, key, fn in (("register_step_gap_hook", "rsibox_step_gap", lambda ec, *a, **kw: {"ok": True, "engine_core": type(ec).__name__}), ("register_quiesce_hook", "rsibox", lambda _ec, _lvl=1: None), ("register_resume_hook", "rsibox", lambda _ec, _tags=None: None)):
            if callable(reg := getattr(lr, attr, None)):
                reg(key, fn)
                registered.append(f"{attr}:{key}")
        return _contract.make_registration("vllm", True, "live_runtime", seams=_contract.SEAM_NAMES, box_file=box_file, registered=registered)
    return _contract.make_registration("vllm", True, "fallback", seams=_contract.SEAM_NAMES, box_file=box_file, vllm_plugins_present=_contract.import_optional("vllm.plugins") is not None)


class RsiboxEndpointPlugin:
    """``vllm.endpoint_plugins`` factory implementing vLLM's ``EndpointPlugin`` protocol."""

    name = "rsibox"
    required_tasks = None

    def __init__(self, *, box: Any = None, token: str | None = None, state_dir: str | None = None, environ: Mapping[str, str] | None = None):
        env = os.environ if environ is None else environ
        self.enabled, self.box = _contract.is_dev_mode(env), box
        self.token, self.state_dir = token or _contract.resolve_token(env), state_dir or env.get(_contract.ENV_STATE_DIR)
        self.box_file, self._engine_client, self._app_state, self._args, self._routes_attached = None, None, None, None, False

    async def init_state(self, engine_client: Any, state: Any, args: Any) -> None:
        if not self.enabled:
            return None
        self._engine_client, self._app_state, self._args = engine_client, state, args
        if isinstance(state, dict):
            state["rsibox_endpoint"] = self
        elif state is not None:
            setattr(state, "rsibox_endpoint", self)
        if self.state_dir:
            host, port = getattr(args, "host", None) or socket.gethostname(), getattr(args, "port", None)
            _, self.box_file = _contract.emit_box_file(self.state_dir, url=f"http://{host}:{port}" if port else f"http://{host}", lab="vllm", token=self.token, port=port, extra={"engine": "vllm", "render_server": engine_client is None})
        return None

    def _authenticate(self, headers: Mapping[str, str] | None) -> bool:
        return _contract.verify_bearer_auth({str(k).lower(): v for k, v in (headers or {}).items()}.get("authorization"), self.token)

    def _route_target(self, method: str, route_name: str, headers: Mapping[str, str] | None, query: Mapping[str, str] | None, body: dict[str, Any] | None, _authenticated: bool):
        if not self.enabled:
            return 404, {"ok": False, "error": "rsibox plugin is disabled"}
        if not _authenticated and not self._authenticate(headers):
            return 401, {"ok": False, "error": "missing or wrong token"}
        verb, http_method = route_name.strip("/").split("/")[-1], method.upper()
        if verb not in _ALLOWED_METHODS or http_method not in _ALLOWED_METHODS[verb]:
            return 404, {"ok": False, "error": f"unknown route {http_method} {verb!r}"}
        module = (query or {}).get("module", "")
        if verb == "source" and not module:
            return 400, {"ok": False, "error": "module is required"}
        if verb == "config" and http_method == "GET":
            return 200, {"ok": True, "config": _read_live_config_view(self._engine_client)}
        if verb == "config":
            if (target := self._engine_client or self.box) is None:
                return 409, {"ok": False, "error": "engine_client is None (render server)", "state": "detached"}
            return ("__config__", target)
        if self.box is not None:
            if verb in ("status", "install", "check", "reset", "uninstall"):
                return self.box.call(verb, {} if verb == "status" else (body or {}))
            return (200, self.box.info()) if verb == "info" else (200, self.box.read_receipts()) if verb == "receipts" else self.box.source(module)
        detached = self._engine_client is None
        if verb in ("status", "info", "receipts"):
            base = {"ok": True, "state": "detached" if detached else "ready", "render_server": detached}
            return (200, {"ok": True, "receipts": []}) if verb == "receipts" else (200, {**base, **({"engine_client": not detached, "seams": list(_contract.SEAM_NAMES)} if verb == "status" else {"pid": os.getpid(), "box_file": self.box_file})})
        return 409, {"ok": False, "error": "engine_client is None (render server)" if detached else "no live box attached", "state": "detached", **({"module": module} if verb == "source" else {})}

    def dispatch_request(self, method: str, route_name: str, *, headers: Mapping[str, str] | None = None, query: Mapping[str, str] | None = None, body: dict[str, Any] | None = None, _authenticated: bool = False) -> tuple[int, dict[str, Any]]:
        tag, payload = self._route_target(method, route_name, headers, query, body, _authenticated)
        if tag != "__config__":
            return tag, payload
        reply = _contract.apply_live_config(payload, (body or {}).get("updates", body or {}))
        return (200 if reply.get("ok") else 400), reply

    async def dispatch_request_async(self, method: str, route_name: str, *, headers: Mapping[str, str] | None = None, query: Mapping[str, str] | None = None, body: dict[str, Any] | None = None, _authenticated: bool = False) -> tuple[int, dict[str, Any]]:
        tag, payload = self._route_target(method, route_name, headers, query, body, _authenticated)
        if tag != "__config__":
            return tag, payload
        reply = await _contract.apply_live_config_async(payload, (body or {}).get("updates", body or {}))
        return (200 if reply.get("ok") else 400), reply

    def attach_router(self, app: Any) -> None:
        if not self.enabled:
            return None
        fastapi_mod, responses_mod = _contract.import_optional("fastapi"), _contract.import_optional("fastapi.responses")
        if fastapi_mod is not None and hasattr(fastapi_mod, "APIRouter"):
            router, json_resp, request_cls = fastapi_mod.APIRouter(prefix="/rsibox/v1", tags=["rsibox"]), getattr(responses_mod, "JSONResponse", None), getattr(fastapi_mod, "Request", Any)
            _reply = lambda st, pl: json_resp(status_code=st, content=pl) if json_resp is not None else {"status_code": st, "content": pl}

            def _make_endpoint(http_method: str, route_name: str):
                async def _endpoint(request):
                    headers = getattr(request, "headers", None)
                    if not self._authenticate(headers):
                        return _reply(401, {"ok": False, "error": "missing or wrong token"})
                    raw_body: dict[str, Any] = {}
                    if http_method == "POST":
                        raw = request.body()
                        raw_bytes = await raw if inspect.isawaitable(raw) else raw
                        if raw_bytes and raw_bytes.strip():
                            try:
                                parsed = json.loads(raw_bytes)
                            except (ValueError, UnicodeDecodeError):
                                return _reply(400, {"ok": False, "error": "invalid JSON"})
                            if not isinstance(parsed, dict):
                                return _reply(400, {"ok": False, "error": "the body must be a JSON object"})
                            raw_body = parsed
                    return _reply(*(await self.dispatch_request_async(http_method, route_name, headers=headers, query=getattr(request, "query_params", None), body=raw_body, _authenticated=True)))

                _endpoint.__annotations__["request"] = request_cls
                return _endpoint

            for http_method, route_name in ENDPOINT_ROUTES:
                router.add_api_route(f"/{route_name}", _make_endpoint(http_method, route_name), methods=[http_method])
            app.include_router(router)
        else:
            routes = app.rsibox_routes if isinstance(getattr(app, "rsibox_routes", None), dict) else {}
            setattr(app, "rsibox_routes", routes)
            for http_method, route_name in ENDPOINT_ROUTES:
                path = f"/rsibox/v1/{route_name}"
                routes[(http_method, path)] = lambda headers=None, query=None, body=None, _m=http_method, _r=route_name: self.dispatch_request(_m, _r, headers=headers, query=query, body=body)
                if callable(getattr(app, "add_api_route", None)):
                    app.add_api_route(path, routes[(http_method, path)], methods=[http_method])
        self._routes_attached = True
        return None
