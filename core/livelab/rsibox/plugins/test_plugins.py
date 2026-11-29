"""Unit tests for RSIBox native upstream engine plugins (stdlib-only, zero GPU/torch deps)."""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest

from kernel import toy_lab
from rsibox import box as _box
from rsibox.plugins import contract, sglang_plugin, vllm_plugin


def _fake_model_with_param(ptr: int = 0x1000):
    param = types.SimpleNamespace(data_ptr=lambda: ptr, shape=(4, 4), stride=(4, 1), dtype="torch.bfloat16")
    return types.SimpleNamespace(named_parameters=lambda: [("proj.weight", param)])


class ZeroImportIsolationTests(unittest.TestCase):
    def test_import_plugins_without_torch_sglang_vllm_fastapi(self):
        """Importing `rsibox.plugins` never imports `torch`, `sglang`, `vllm`, or `fastapi`."""
        livelab_root = Path(__file__).resolve().parents[2]
        blocker = (
            "import builtins, sys\n"
            "FORBIDDEN = {'torch', 'sglang', 'vllm', 'fastapi'}\n"
            "real_import = builtins.__import__\n"
            "def guarded(name, *args, **kwargs):\n"
            "    if name.split('.')[0] in FORBIDDEN:\n"
            "        raise AssertionError(f'forbidden import: {name}')\n"
            "    return real_import(name, *args, **kwargs)\n"
            "builtins.__import__ = guarded\n"
            "import rsibox.plugins\n"
            "from rsibox.plugins import contract, sglang_plugin, vllm_plugin\n"
            "assert not (FORBIDDEN & set(sys.modules))\n"
            "print('isolated_ok')\n"
        )
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(livelab_root)}
        proc = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-c", blocker],
            env=env, capture_output=True, text=True, check=True, timeout=30,
        )
        self.assertEqual(proc.stdout.strip(), "isolated_ok")


class DisabledByDefaultTests(unittest.TestCase):
    def test_noop_when_dev_mode_unset_or_non_one(self):
        """All entry points stay inert unless `RSIBOX_DEV_MODE=1`."""
        with tempfile.TemporaryDirectory() as tmp:
            for env in ({}, {"RSIBOX_DEV_MODE": "0"}, {"RSIBOX_DEV_MODE": "true"}, {"RSIBOX_STATE_DIR": tmp}):
                s_res = sglang_plugin.register(environ=env, state_dir=tmp)
                self.assertEqual((s_res["active"], s_res["mode"]), (False, "noop"))

                v_res = vllm_plugin.register_general(environ=env, state_dir=tmp)
                self.assertEqual((v_res["active"], v_res["mode"]), (False, "noop"))

                ep = vllm_plugin.RsiboxEndpointPlugin(state_dir=tmp, environ=env)
                self.assertFalse(ep.enabled)
                state = types.SimpleNamespace()
                self.assertIsNone(asyncio.run(ep.init_state(object(), state, types.SimpleNamespace(host="node", port=8000))))
                self.assertFalse(hasattr(state, "rsibox_endpoint"))

                app = types.SimpleNamespace()
                self.assertIsNone(ep.attach_router(app))
                self.assertFalse(hasattr(app, "rsibox_routes"))
                self.assertEqual(os.listdir(tmp), [])


class ConfigSafetyTests(unittest.TestCase):
    def test_apply_live_config_enforces_allowlist_and_delegates(self):
        target = types.SimpleNamespace(server_args=types.SimpleNamespace(max_running_requests=32, secret_token="abc"))
        bad = contract.apply_live_config(target, {"secret_token": "hijack"})
        self.assertFalse(bad["ok"])
        self.assertEqual(target.server_args.secret_token, "abc")
        self.assertIn("secret_token", bad["rejected"])

        bad_type = contract.apply_live_config(target, {"max_running_requests": [1, 2]})
        self.assertFalse(bad_type["ok"])

        good = contract.apply_live_config(target, {"max_running_requests": 64})
        self.assertTrue(good["ok"])
        self.assertEqual(target.server_args.max_running_requests, 64)

        delegated_calls = []
        native = types.SimpleNamespace(apply_live_config=lambda vals: (delegated_calls.append(vals) or vals))
        self.assertTrue(contract.apply_live_config(native, {"max_num_seqs": 16})["ok"])
        self.assertEqual(delegated_calls, [{"max_num_seqs": 16}])

        # SGLang SetInternalStateReq wrapper (fallback SimpleNamespace & real SetInternalStateReq class)
        seen_reqs = []

        class FakeSetInternalStateReq:
            def __init__(self, *, server_args):
                self.server_args = server_args

        saved_io = sys.modules.get("sglang.srt.managers.io_struct")
        self.addCleanup(lambda: sys.modules.pop("sglang.srt.managers.io_struct", None) if saved_io is None else sys.modules.__setitem__("sglang.srt.managers.io_struct", saved_io))
        io_mod = types.ModuleType("sglang.srt.managers.io_struct")
        io_mod.SetInternalStateReq = FakeSetInternalStateReq
        sys.modules["sglang.srt.managers.io_struct"] = io_mod

        def _set_state(req):
            seen_reqs.append(req)
            ok = req.server_args.get("max_running_requests", 0) > 0
            return types.SimpleNamespace(updated=ok)

        sgl_sched = types.SimpleNamespace(set_internal_state=_set_state)
        self.assertTrue(contract.apply_live_config(sgl_sched, {"max_running_requests": 32})["ok"])
        self.assertIsInstance(seen_reqs[-1], FakeSetInternalStateReq)
        self.assertEqual(seen_reqs[-1].server_args, {"max_running_requests": 32})
        rejected = contract.apply_live_config(sgl_sched, {"max_running_requests": -1})
        self.assertFalse(rejected["ok"])

        # Async apply_live_config: sync caller closes coroutine cleanly (no RuntimeWarning); async caller awaits it
        async def _async_cfg(vals):
            return {"max_num_seqs": vals["max_num_seqs"]}

        async_engine = types.SimpleNamespace(apply_live_config=_async_cfg)
        sync_res = contract.apply_live_config(async_engine, {"max_num_seqs": 8})
        self.assertFalse(sync_res["ok"])
        async_res = asyncio.run(contract.apply_live_config_async(async_engine, {"max_num_seqs": 8}))
        self.assertEqual((async_res["ok"], async_res["updated"]), (True, {"max_num_seqs": 8}))


class SglangPluginTests(unittest.TestCase):
    def _install_fake_sglang(self, with_live_runtime: bool):
        saved = {k: sys.modules.get(k) for k in list(sys.modules) if k == "sglang" or k.startswith("sglang.")}

        def restore():
            for k in [m for m in sys.modules if m == "sglang" or m.startswith("sglang.")]:
                sys.modules.pop(k, None)
            for k, v in saved.items():
                if v is not None:
                    sys.modules[k] = v

        self.addCleanup(restore)
        for name in ("sglang", "sglang.srt", "sglang.srt.plugins", "sglang.srt.managers", "sglang.srt.managers.scheduler", "sglang.srt.managers.io_struct"):
            sys.modules[name] = types.ModuleType(name)

        class FakeScheduler:
            def handle_rpc_request(self, recv_req):
                return {"success": True, "message": f"orig:{recv_req.method}"}

        class RpcReqOutput:
            def __init__(self, success: bool, message: str):
                self.success, self.message = success, message

        sys.modules["sglang.srt.managers.scheduler"].Scheduler = FakeScheduler
        sys.modules["sglang.srt.managers.io_struct"].RpcReqOutput = RpcReqOutput

        if with_live_runtime:
            lr = types.ModuleType("sglang.srt.plugins.live_runtime")
            lr.rpcs, lr.weight_transports, lr.quiesce_hooks, lr.resume_hooks = {}, {}, [], []

            def register_rpc(name, fn):
                assert isinstance(name, str) and callable(fn)
                lr.rpcs[name] = fn

            def register_weight_transport(name, fn):
                assert isinstance(name, str) and callable(fn)
                lr.weight_transports[name] = fn

            def register_quiesce_hook(fn):
                assert callable(fn)
                lr.quiesce_hooks.append(fn)

            def register_resume_hook(fn):
                assert callable(fn)
                lr.resume_hooks.append(fn)

            lr.register_rpc = register_rpc
            lr.register_weight_transport = register_weight_transport
            lr.register_quiesce_hook = register_quiesce_hook
            lr.register_resume_hook = register_resume_hook
            sys.modules["sglang.srt.plugins.live_runtime"] = lr
            return lr

        hr = types.ModuleType("sglang.srt.plugins.hook_registry")

        class HookType:
            BEFORE, AFTER, AROUND, REPLACE = "before", "after", "around", "replace"

        class HookRegistry:
            _hooks = {}

            @classmethod
            def register(cls, target, hook, hook_type=HookType.AFTER):
                parts = target.rsplit(".", 1)
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    raise ValueError(f"Invalid target path (need at least module.attr): {target}")
                cls._hooks.setdefault(target, []).append((hook_type, hook))

            @classmethod
            def apply_hooks(cls):
                for target, entries in cls._hooks.items():
                    mod_path, attr_name = target.rsplit(".", 1)
                    cls_path, meth = mod_path.rsplit(".", 1)
                    # Resolve Scheduler.handle_rpc_request directly as upstream pkgutil.resolve_name does
                    pkg_mod = importlib.import_module(cls_path)
                    owner = getattr(pkg_mod, attr_name if False else meth)
                    orig = getattr(owner, "handle_rpc_request")
                    for htype, fn in entries:
                        if htype == HookType.AROUND:
                            setattr(owner, "handle_rpc_request", lambda self, req, _o=orig, _f=fn: _f(_o, self, req))

        hr.HookType = HookType
        hr.HookRegistry = HookRegistry
        sys.modules["sglang.srt.plugins.hook_registry"] = hr
        return hr

    def test_register_prefers_live_runtime_exact_signatures_and_0600_box_json(self):
        lr = self._install_fake_sglang(with_live_runtime=True)
        with tempfile.TemporaryDirectory() as tmp:
            res = sglang_plugin.register(environ={"RSIBOX_DEV_MODE": "1", "RSIBOX_STATE_DIR": tmp}, url="http://host:30000")
            self.assertTrue(res["active"])
            self.assertEqual(res["mode"], "live_runtime")
            self.assertEqual(set(lr.rpcs), {"rsibox_txn", "rsibox_config", "rsibox_reset", "rsibox_status"})
            self.assertIn("rsibox", lr.weight_transports)
            self.assertEqual((len(lr.quiesce_hooks), len(lr.resume_hooks)), (1, 1))

            # SGLang Scheduler calls handler(scheduler, **params) and expects JSON string back
            sched = types.SimpleNamespace(server_args=types.SimpleNamespace(max_running_requests=32))
            cfg_json = lr.rpcs["rsibox_config"](sched, max_running_requests=64)
            self.assertIsInstance(cfg_json, str)
            self.assertTrue(json.loads(cfg_json)["ok"])
            self.assertEqual(sched.server_args.max_running_requests, 64)
            st_json = lr.rpcs["rsibox_status"](sched)
            self.assertEqual(json.loads(st_json)["seams"], list(contract.SEAM_NAMES))
            self.assertEqual(lr.weight_transports["rsibox"](context=object(), payload={"weights": ["w"]}), ["w"])
            lr.quiesce_hooks[0](frozenset({"weights"}))
            lr.resume_hooks[0](frozenset({"weights"}))

            box_path = os.path.join(tmp, "box.json")
            self.assertEqual(stat.S_IMODE(os.stat(box_path).st_mode), 0o600)
            self.assertEqual(json.loads(Path(box_path).read_text(encoding="utf-8"))["lab"], "sglang")

    def test_register_falls_back_to_dotted_hook_registry_without_value_error(self):
        hr = self._install_fake_sglang(with_live_runtime=False)
        res = sglang_plugin.register(environ={"RSIBOX_DEV_MODE": "1"})
        self.assertTrue(res["active"])
        self.assertEqual(res["mode"], "hook_registry")
        self.assertEqual(res["hooks"], ["sglang.srt.managers.scheduler.Scheduler.handle_rpc_request"])
        hr.HookRegistry.apply_hooks()

        sched = sys.modules["sglang.srt.managers.scheduler"].Scheduler()
        sched.server_args = types.SimpleNamespace(max_running_requests=16)
        out_rsibox = sched.handle_rpc_request(types.SimpleNamespace(method="rsibox_config", parameters={"max_running_requests": 48}))
        self.assertTrue(out_rsibox.success)
        self.assertTrue(json.loads(out_rsibox.message)["ok"])
        self.assertEqual(sched.server_args.max_running_requests, 48)
        out_other = sched.handle_rpc_request(types.SimpleNamespace(method="other_rpc", parameters={}))
        self.assertEqual(out_other["message"], "orig:other_rpc")

    def test_hot_reload_forward_sha256_witness_guards_tier_a_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod_name = "_rsibox_test_sglang_fwd_mod"
            mod_path = Path(tmp) / f"{mod_name}.py"
            mod_path.write_text("class DummyModel:\n    def forward(self, x):\n        return x + 1\n", encoding="utf-8")
            sys.path.insert(0, tmp)
            self.addCleanup(lambda: sys.path.remove(tmp) if tmp in sys.path else None)
            self.addCleanup(lambda: sys.modules.pop(mod_name, None))

            model = importlib.import_module(mod_name).DummyModel()
            model.named_parameters = _fake_model_with_param().named_parameters
            recapture_calls = []
            engine = types.SimpleNamespace(model=model, tier_a_swap=lambda txn, spec: (recapture_calls.append(txn) or {"applied": True}))

            new_src = "class DummyModel:\n    def forward(self, x):\n        return x + 10\n"
            patch_path = Path(tmp) / "patched_fwd.py"
            patch_path.write_text(new_src, encoding="utf-8")
            good_sha = hashlib.sha256(new_src.encode("utf-8")).hexdigest()

            bad = sglang_plugin.hot_reload_forward(engine, patch_path, sha256="0" * 64)
            self.assertEqual((bad["ok"], bad["codes"]), (False, ["sha256_mismatch"]))
            self.assertEqual(model.forward(5), 6)

            ok = sglang_plugin.hot_reload_forward(engine, patch_path, sha256=good_sha)
            self.assertTrue(ok["ok"], ok)
            self.assertEqual((len(recapture_calls), model.forward(5)), (1, 15))
            self.assertTrue(sglang_plugin.prove_forward(engine)["proven"])
            restored = sglang_plugin.restore_forward(engine)
            self.assertEqual((restored["ok"], restored["state"], model.forward(5)), (True, "base", 6))

    def test_hot_reload_forward_r1_recapture_and_weight_guard_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod_name = "_rsibox_test_sglang_r1_mod"
            (Path(tmp) / f"{mod_name}.py").write_text("class M:\n    def forward(self, x):\n        return x * 2\n", encoding="utf-8")
            sys.path.insert(0, tmp)
            self.addCleanup(lambda: sys.path.remove(tmp) if tmp in sys.path else None)
            self.addCleanup(lambda: sys.modules.pop(mod_name, None))

            ptr_box = [0x2000]
            param = types.SimpleNamespace(data_ptr=lambda: ptr_box[0], shape=(2, 2), stride=(2, 1), dtype="torch.bfloat16")
            model = importlib.import_module(mod_name).M()
            model.named_parameters = lambda: [("w", param)]
            r1_calls = []
            engine = types.SimpleNamespace(model=model, recapture=lambda txn, spec: (r1_calls.append(txn) or {"ok": True, "ranks": [{"rank": 0, "ok": True}]}))
            patch_path = Path(tmp) / "p.py"
            patch_path.write_text("class M:\n    def forward(self, x):\n        return x * 3\n", encoding="utf-8")

            ok = sglang_plugin.hot_reload_forward(engine, patch_path)
            self.assertTrue(ok["ok"], ok)
            self.assertEqual((len(r1_calls), model.forward(4)), (1, 12))
            ptr_box[0] = 0x9000
            with self.assertRaises(RuntimeError):
                sglang_plugin.restore_forward(engine)


class VllmPluginTests(unittest.TestCase):
    def _install_fake_vllm_live_runtime(self):
        saved = {k: sys.modules.get(k) for k in list(sys.modules) if k == "vllm" or k.startswith("vllm.")}

        def restore():
            for k in [m for m in sys.modules if m == "vllm" or m.startswith("vllm.")]:
                sys.modules.pop(k, None)
            for k, v in saved.items():
                if v is not None:
                    sys.modules[k] = v

        self.addCleanup(restore)
        sys.modules["vllm"] = types.ModuleType("vllm")
        sys.modules["vllm.plugins"] = types.ModuleType("vllm.plugins")
        lr = types.ModuleType("vllm.plugins.live_runtime")
        lr.worker_rpcs, lr.step_gap_hooks, lr.weight_transports, lr.quiesce_hooks, lr.resume_hooks = {}, {}, {}, {}, {}
        lr.register_worker_rpc = lambda name, fn: lr.worker_rpcs.__setitem__(name, fn)
        lr.register_step_gap_hook = lambda name, fn: lr.step_gap_hooks.__setitem__(name, fn)
        lr.register_weight_transport = lambda name, fn: lr.weight_transports.__setitem__(name, fn)
        lr.register_quiesce_hook = lambda name, fn: lr.quiesce_hooks.__setitem__(name, fn)
        lr.register_resume_hook = lambda name, fn: lr.resume_hooks.__setitem__(name, fn)
        sys.modules["vllm.plugins.live_runtime"] = lr
        return lr

    def _install_fake_fastapi(self):
        saved = {k: sys.modules.get(k) for k in ("fastapi", "fastapi.responses")}

        def restore():
            for k, v in saved.items():
                sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v)

        self.addCleanup(restore)

        class FakeRequest:
            pass

        class FakeAPIRouter:
            def __init__(self, prefix="", tags=None):
                self.prefix, self.routes = prefix, []

            def add_api_route(self, path, endpoint, methods=None):
                for method in (methods or ["GET"]):
                    self.routes.append((method, self.prefix + path, endpoint))

        class FakeJSONResponse:
            def __init__(self, status_code, content):
                self.status_code, self.content = status_code, content

        fa, fa_resp = types.ModuleType("fastapi"), types.ModuleType("fastapi.responses")
        fa.APIRouter, fa.Request, fa_resp.JSONResponse = FakeAPIRouter, FakeRequest, FakeJSONResponse
        sys.modules["fastapi"], sys.modules["fastapi.responses"] = fa, fa_resp
        return FakeRequest, FakeJSONResponse

    def test_register_general_exact_signatures_and_preserve_http_box_json(self):
        lr = self._install_fake_vllm_live_runtime()
        res = vllm_plugin.register_general(environ={"RSIBOX_DEV_MODE": "1"})
        self.assertTrue(res["active"])
        self.assertEqual(res["mode"], "live_runtime")
        self.assertEqual(set(lr.worker_rpcs), {"rsibox_txn", "rsibox_reset", "rsibox_status"})
        self.assertIn("rsibox_step_gap", lr.step_gap_hooks)
        self.assertIn("rsibox", lr.quiesce_hooks)
        self.assertIn("rsibox", lr.resume_hooks)
        worker = types.SimpleNamespace()
        self.assertTrue(lr.worker_rpcs["rsibox_status"](worker)["ok"])
        self.assertTrue(lr.step_gap_hooks["rsibox_step_gap"](types.SimpleNamespace())["ok"])

        # Fallback when live_runtime is absent + preserve http:// box.json from RsiboxEndpointPlugin
        sys.modules.pop("vllm.plugins.live_runtime", None)
        with tempfile.TemporaryDirectory() as tmp:
            ep = vllm_plugin.RsiboxEndpointPlugin(state_dir=tmp, token="ep-tok", environ={"RSIBOX_DEV_MODE": "1"})
            asyncio.run(ep.init_state(None, {}, types.SimpleNamespace(host="api-node", port=8000)))
            fb = vllm_plugin.register_general(environ={"RSIBOX_DEV_MODE": "1", "RSIBOX_STATE_DIR": tmp})
            self.assertEqual(fb["mode"], "fallback")
            saved_box = json.loads(Path(tmp, "box.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_box["url"], "http://api-node:8000")
            self.assertEqual(saved_box["token"], "ep-tok")

    def test_endpoint_plugin_async_init_auth_before_json_and_all_routes(self):
        fake_req_cls, _ = self._install_fake_fastapi()
        with tempfile.TemporaryDirectory() as tmp:
            ep = vllm_plugin.RsiboxEndpointPlugin(state_dir=tmp, token="secret-tok", environ={"RSIBOX_DEV_MODE": "1"})
            self.assertEqual((ep.name, ep.required_tasks), ("rsibox", None))
            self.assertTrue(inspect.iscoroutinefunction(ep.init_state))

            # Render server: engine_client=None, both attribute State and dict state
            state = types.SimpleNamespace()
            self.assertIsNone(asyncio.run(ep.init_state(None, state, types.SimpleNamespace(host="render-host", port=8000))))
            self.assertIs(state.rsibox_endpoint, ep)
            self.assertEqual(stat.S_IMODE(os.stat(ep.box_file).st_mode), 0o600)

            app = types.SimpleNamespace(routers=[])
            app.include_router = lambda r: app.routers.append(r)
            self.assertIsNone(ep.attach_router(app))
            mounted = {(m, p): fn for r in app.routers for m, p, fn in r.routes}

            # Verify FastAPI parameter annotation is real Request class (not string 'Any')
            self.assertIs(mounted[("POST", "/rsibox/v1/install")].__annotations__["request"], fake_req_cls)

            # Auth MUST run BEFORE reading/parsing body
            body_called = []

            def fail_if_read():
                body_called.append(True)
                raise AssertionError("body() must not be called on 401")

            req_401 = types.SimpleNamespace(headers={"authorization": "Bearer wrong"}, query_params={}, body=fail_if_read)
            resp_401 = asyncio.run(mounted[("POST", "/rsibox/v1/install")](req_401))
            self.assertEqual((resp_401.status_code, body_called), (401, []))

            auth_hdr = {"Authorization": "Bearer secret-tok"}
            # Empty body -> {}, Invalid JSON -> 400
            req_empty = types.SimpleNamespace(headers=auth_hdr, query_params={}, body=lambda: b"")
            self.assertEqual(asyncio.run(mounted[("POST", "/rsibox/v1/install")](req_empty)).status_code, 409)
            req_bad_json = types.SimpleNamespace(headers=auth_hdr, query_params={}, body=lambda: b"{bad")
            resp_bad_json = asyncio.run(mounted[("POST", "/rsibox/v1/install")](req_bad_json))
            self.assertEqual((resp_bad_json.status_code, resp_bad_json.content["error"]), (400, "invalid JSON"))

            # Live Box dispatch over all 9 verbs + allowlisted config
            box_inst = _box.Box(toy_lab.ToyLab, spec="toy", state_dir=tmp)
            self.addCleanup(box_inst.close)
            box_inst.boot()
            ep.box = box_inst
            ep._engine_client = types.SimpleNamespace(config={"max_num_seqs": 16})

            self.assertEqual(ep.dispatch_request("GET", "info", headers=auth_hdr)[0], 200)
            src_st, src_body = ep.dispatch_request("GET", "source", headers=auth_hdr, query={"module": "toy.ops"})
            self.assertEqual((src_st, src_body["ok"]), (200, True))
            self.assertEqual(ep.dispatch_request("GET", "check", headers=auth_hdr)[0], 404)
            self.assertEqual(ep.dispatch_request("POST", "check", headers=auth_hdr, body={})[0], 200)

            edited = src_body["text"].replace("x * STEP_SCALE", "x * (STEP_SCALE + 2)")
            ins_st, ins_body = ep.dispatch_request("POST", "install", headers=auth_hdr, body={"patch": {"files": {"toy.ops": edited}}})
            self.assertEqual((ins_st, ins_body["ok"], ins_body["outcome"]), (200, True, "committed"))
            self.assertEqual(ep.dispatch_request("POST", "reset", headers=auth_hdr, body={"kind": "state"})[0], 200)
            self.assertEqual(ep.dispatch_request("GET", "receipts", headers=auth_hdr)[0], 200)
            self.assertEqual(ep.dispatch_request("POST", "config", headers=auth_hdr, body={"updates": {"bad_attr": 1}})[0], 400)
            cfg_st, cfg_body = ep.dispatch_request("POST", "config", headers=auth_hdr, body={"updates": {"max_num_seqs": 32}})
            self.assertEqual((cfg_st, cfg_body["ok"], ep._engine_client.config["max_num_seqs"]), (200, True, 32))
            self.assertEqual(ep.dispatch_request("POST", "uninstall", headers=auth_hdr, body={})[0], 200)

            # AsyncLLM.apply_live_config (async def) + GET /config via vllm_config.scheduler_config
            async def _async_apply(vals):
                return {"max_num_seqs": vals["max_num_seqs"]}

            ep._engine_client = types.SimpleNamespace(
                apply_live_config=_async_apply,
                vllm_config=types.SimpleNamespace(scheduler_config=types.SimpleNamespace(max_num_seqs=64, policy="fcfs")),
            )
            req_get_cfg = types.SimpleNamespace(headers=auth_hdr, query_params={})
            get_cfg_resp = asyncio.run(mounted[("GET", "/rsibox/v1/config")](req_get_cfg))
            self.assertEqual((get_cfg_resp.status_code, get_cfg_resp.content["config"]["max_num_seqs"]), (200, 64))
            req_post_cfg = types.SimpleNamespace(headers=auth_hdr, query_params={}, body=lambda: json.dumps({"updates": {"max_num_seqs": 128}}).encode())
            post_cfg_resp = asyncio.run(mounted[("POST", "/rsibox/v1/config")](req_post_cfg))
            self.assertEqual((post_cfg_resp.status_code, post_cfg_resp.content["ok"], post_cfg_resp.content["updated"]), (200, True, {"max_num_seqs": 128}))

    def test_endpoint_plugin_fallback_router_without_fastapi(self):
        ep = vllm_plugin.RsiboxEndpointPlugin(token="tok-fallback", environ={"RSIBOX_DEV_MODE": "1"})
        app = types.SimpleNamespace()
        self.assertIsNone(ep.attach_router(app))
        self.assertIn(("GET", "/rsibox/v1/status"), app.rsibox_routes)
        st, body = app.rsibox_routes[("GET", "/rsibox/v1/status")](headers={"Authorization": "Bearer tok-fallback"})
        self.assertEqual((st, body["ok"]), (200, True))
        self.assertEqual(app.rsibox_routes[("GET", "/rsibox/v1/status")](headers={"Authorization": "Bearer bad"})[0], 401)


class EntryPointMetadataTests(unittest.TestCase):
    def test_pyproject_entry_points_resolve_cleanly(self):
        repo_root = Path(__file__).resolve().parents[4]
        eps = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["entry-points"]
        expected = {
            "sglang.srt.plugins": ("rsibox.plugins.sglang_plugin", "register"),
            "vllm.general_plugins": ("rsibox.plugins.vllm_plugin", "register_general"),
            "vllm.endpoint_plugins": ("rsibox.plugins.vllm_plugin", "RsiboxEndpointPlugin"),
        }
        for group, (mod_name, attr_name) in expected.items():
            self.assertEqual(eps[group]["rsibox"], f"{mod_name}:{attr_name}")
            self.assertTrue(callable(getattr(importlib.import_module(mod_name), attr_name)))


if __name__ == "__main__":
    unittest.main()
