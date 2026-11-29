"""Native vLLM general and endpoint plugins (``vllm.general_plugins`` and ``vllm.endpoint_plugins``).

Zero hard imports of ``torch``, ``vllm``, or ``fastapi`` at module load time; both stay 100% no-op unless ``RSIBOX_DEV_MODE=1``.
"""
from __future__ import annotations

import inspect
import os
import socket
from typing import Any, Mapping

from . import contract as _contract

_ALLOWED_METHODS: dict[str, tuple[str, ...]] = {"status": ("GET",), "info": ("GET",), "source": ("GET",), "receipts": ("GET",), "install": ("POST",), "check": ("POST",), "reset": ("POST",), "uninstall": ("POST",), "config": ("GET", "POST")}
ENDPOINT_ROUTES: tuple[tuple[str, str], ...] = tuple((m, verb) for verb, methods in _ALLOWED_METHODS.items() for m in methods)


def _vllm_seams(target: Any = None) -> dict[str, Any]:
    return {
        "config_hot_swap": lambda updates: _contract.apply_live_config(target, updates),
        "weight_transport": lambda action, payload=None: {"ok": True, "action": action, "payload": payload or {}},
        "code_hot_swap": lambda plan: {"ok": True, "staged": bool(plan)},
        "graph_swizzle_or_recapture": lambda spec: {"ok": True, "spec": spec or {}},
        "state_guard_and_reset": lambda kind="state": {"ok": True, "kind": kind},
        "quiesce_resume_hooks": lambda: _contract.default_quiesce_hooks("vllm", target),
    }


def register_general(*, environ: Mapping[str, str] | None = None, state_dir: str | None = None, url: str | None = None) -> dict[str, Any]:
    """``vllm.general_plugins`` entry point. 100% no-op unless ``RSIBOX_DEV_MODE=1``."""
    if not _contract.is_dev_mode(environ):
        return _contract.make_registration("vllm", False, "noop", reason=f"{_contract.ENV_DEV_MODE}!=1")
    env = os.environ if environ is None else environ
    box_file = _contract.maybe_emit_plugin_box(state_dir, engine="vllm", url=url, environ=env)
    seams = _vllm_seams()
    rpcs = {"rsibox_txn": seams["code_hot_swap"], "rsibox_config": seams["config_hot_swap"], "rsibox_reset": seams["state_guard_and_reset"], "rsibox_status": lambda payload=None: {"ok": True, "engine": "vllm", "seams": list(_contract.SEAM_NAMES)}}
    if (live_runtime := _contract.import_optional("vllm.plugins.live_runtime")) is not None:
        reg = _contract.register_with_live_runtime(live_runtime, engine="vllm", seams=seams, rpcs=rpcs, quiesce_hooks=seams["quiesce_resume_hooks"](), weight_transport=seams["weight_transport"])
        return _contract.make_registration("vllm", True, "live_runtime", seams=_contract.SEAM_NAMES, box_file=box_file, registered=reg)
    return _contract.make_registration("vllm", True, "fallback", seams=_contract.SEAM_NAMES, box_file=box_file, vllm_plugins_present=_contract.import_optional("vllm.plugins") is not None)


class RsiboxEndpointPlugin:
    """``vllm.endpoint_plugins`` factory implementing vLLM's ``EndpointPlugin`` protocol."""

    name = "rsibox"
    required_tasks = None

    def __init__(self, *, box: Any = None, token: str | None = None, state_dir: str | None = None, environ: Mapping[str, str] | None = None):
        env = os.environ if environ is None else environ
        self.enabled, self.box = _contract.is_dev_mode(env), box
        self.token, self.state_dir = token or _contract.resolve_token(env), state_dir or env.get(_contract.ENV_STATE_DIR)
        self.box_file, self._engine_client, self._app_state, self._args, self._live_runtime, self._routes_attached = None, None, None, None, None, False

    def init_state(self, engine_client: Any, state: Any, args: Any) -> dict[str, Any]:
        """Initialize plugin state, guarding ``engine_client is None`` on render servers."""
        if not self.enabled:
            return _contract.make_registration("vllm", False, "noop", reason=f"{_contract.ENV_DEV_MODE}!=1")
        self._engine_client, self._app_state, self._args = engine_client, state, args
        if state is not None:
            setattr(state, "rsibox_plugin", self)
        render_server = engine_client is None
        if not render_server and (live_runtime := _contract.import_optional("vllm.plugins.live_runtime")) is not None:
            self._live_runtime, seams = live_runtime, _vllm_seams(engine_client)
            _contract.register_with_live_runtime(live_runtime, engine="vllm", seams=seams, quiesce_hooks=seams["quiesce_resume_hooks"](), weight_transport=seams["weight_transport"])
        if self.state_dir:
            host, port = getattr(args, "host", None) or socket.gethostname(), getattr(args, "port", None)
            _, self.box_file = _contract.emit_box_file(self.state_dir, url=f"http://{host}:{port}" if port else f"http://{host}", lab="vllm", token=self.token, port=port, extra={"engine": "vllm", "render_server": render_server})
        return {"ok": True, "active": True, "engine_client": not render_server, "render_server": render_server, "box_file": self.box_file}

    def dispatch_request(self, method: str, route_name: str, *, headers: Mapping[str, str] | None = None, query: Mapping[str, str] | None = None, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Authenticate and dispatch one ``/rsibox/v1/<route_name>`` HTTP call."""
        if not self.enabled:
            return 404, {"ok": False, "error": "rsibox plugin is disabled"}
        hdrs = {str(k).lower(): v for k, v in (headers or {}).items()}
        if not _contract.verify_bearer_auth(hdrs.get("authorization"), self.token):
            return 401, {"ok": False, "error": "missing or wrong token"}
        verb, http_method = route_name.strip("/").split("/")[-1], method.upper()
        if verb not in _ALLOWED_METHODS or http_method not in _ALLOWED_METHODS[verb]:
            return 404, {"ok": False, "error": f"unknown route {http_method} {verb!r}"}
        if verb == "config":
            if http_method == "GET":
                cfg = getattr(self._engine_client, "config", None) or getattr(self._engine_client, "server_args", None)
                return 200, {"ok": True, "config": cfg if isinstance(cfg, dict) else {}}
            if (target := self._engine_client or self.box) is None:
                return 409, {"ok": False, "error": "engine_client is None (render server)", "state": "detached"}
            reply = _contract.apply_live_config(target, (body or {}).get("updates", body or {}))
            return (200 if reply.get("ok") else 400), reply
        if verb == "source" and not (module := (query or {}).get("module", "")):
            return 400, {"ok": False, "error": "module is required"}
        if self.box is not None:
            if verb in ("status", "install", "check", "reset", "uninstall"):
                return self.box.call(verb, {} if verb == "status" else (body or {}))
            return (200, self.box.info()) if verb == "info" else (200, self.box.read_receipts()) if verb == "receipts" else self.box.source(module)
        detached = self._engine_client is None
        if verb == "status":
            return 200, {"ok": True, "state": "detached" if detached else "ready", "render_server": detached, "engine_client": not detached, "seams": list(_contract.SEAM_NAMES)}
        if verb == "info":
            return 200, {"ok": True, "state": "detached" if detached else "ready", "render_server": detached, "pid": os.getpid(), "box_file": self.box_file}
        if verb == "receipts":
            return 200, {"ok": True, "receipts": []}
        msg = "engine_client is None (render server)" if detached else "no live box attached"
        return 409, {"ok": False, "error": msg, "state": "detached", **({"module": module} if verb == "source" else {})}

    def attach_router(self, app: Any) -> bool:
        """Mount ``/rsibox/v1/*`` FastAPI routes onto ``app`` when ``RSIBOX_DEV_MODE=1``."""
        if not self.enabled:
            return False
        fastapi_mod, responses_mod = _contract.import_optional("fastapi"), _contract.import_optional("fastapi.responses")
        if fastapi_mod is not None and hasattr(fastapi_mod, "APIRouter"):
            router, json_resp = fastapi_mod.APIRouter(prefix="/rsibox/v1", tags=["rsibox"]), getattr(responses_mod, "JSONResponse", None)

            def _make_endpoint(http_method: str, route_name: str):
                async def _endpoint(request: Any):
                    parsed = request.json() if http_method == "POST" else None
                    raw_body = (await parsed if inspect.isawaitable(parsed) else parsed) if parsed is not None else {}
                    status, payload = self.dispatch_request(http_method, route_name, headers=getattr(request, "headers", None), query=getattr(request, "query_params", None), body=raw_body if isinstance(raw_body, dict) else {})
                    return json_resp(status_code=status, content=payload) if json_resp is not None else {"status_code": status, "content": payload}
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
        return True
