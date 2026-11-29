"""Unit tests for RSIBox native upstream engine plugins (stdlib-only, zero GPU/torch deps)."""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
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
    param = types.SimpleNamespace(
        data_ptr=lambda: ptr,
        shape=(4, 4),
        stride=(4, 1),
        dtype="torch.bfloat16",
    )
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
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertEqual(proc.stdout.strip(), "isolated_ok")


class DisabledByDefaultTests(unittest.TestCase):
    def test_noop_when_dev_mode_unset_or_non_one(self):
        """All entry points stay 100% no-op unless `RSIBOX_DEV_MODE=1`."""
        with tempfile.TemporaryDirectory() as tmp:
            for env in ({}, {"RSIBOX_DEV_MODE": "0"}, {"RSIBOX_DEV_MODE": "true"}, {"RSIBOX_STATE_DIR": tmp}):
                s_res = sglang_plugin.register(environ=env, state_dir=tmp)
                self.assertEqual((s_res["active"], s_res["mode"]), (False, "noop"))

                v_res = vllm_plugin.register_general(environ=env, state_dir=tmp)
                self.assertEqual((v_res["active"], v_res["mode"]), (False, "noop"))

                ep = vllm_plugin.RsiboxEndpointPlugin(state_dir=tmp, environ=env)
                self.assertFalse(ep.enabled)
                state = types.SimpleNamespace()
                init_res = ep.init_state(object(), state, types.SimpleNamespace(host="node", port=8000))
                self.assertEqual((init_res["active"], init_res["mode"]), (False, "noop"))
                self.assertFalse(hasattr(state, "rsibox_plugin"))

                app = types.SimpleNamespace()
                self.assertFalse(ep.attach_router(app))
                self.assertFalse(hasattr(app, "rsibox_routes"))
                self.assertEqual(os.listdir(tmp), [])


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

        sglang_mod = types.ModuleType("sglang")
        srt_mod = types.ModuleType("sglang.srt")
        plugins_mod = types.ModuleType("sglang.srt.plugins")
        sys.modules["sglang"] = sglang_mod
        sys.modules["sglang.srt"] = srt_mod
        sys.modules["sglang.srt.plugins"] = plugins_mod

        if with_live_runtime:
            lr = types.ModuleType("sglang.srt.plugins.live_runtime")
            lr.rpcs = {}
            lr.seams = {}
            lr.weight_transports = []
            lr.quiesce_hooks = []
            lr.register_rpc = lambda name, fn: lr.rpcs.__setitem__(name, fn)
            lr.register_seams = lambda mapping: lr.seams.update(mapping)
            lr.register_weight_transport = lambda wt: lr.weight_transports.append(wt)
            lr.register_quiesce_hooks = lambda qh: lr.quiesce_hooks.append(qh)
            sys.modules["sglang.srt.plugins.live_runtime"] = lr
            return lr

        hr = types.ModuleType("sglang.srt.plugins.hook_registry")
        hr.registered = {}

        def plugin_hook(name):
            def _dec(fn):
                hr.registered[name] = fn
                return fn

            return _dec

        class HookRegistry:
            def register(self, name, fn):
                hr.registered[name] = fn

        hr.plugin_hook = plugin_hook
        hr.HookRegistry = HookRegistry
        hr.get_hook_registry = HookRegistry
        sys.modules["sglang.srt.plugins.hook_registry"] = hr
        return hr

    def test_register_prefers_live_runtime_and_writes_0600_box_json(self):
        lr = self._install_fake_sglang(with_live_runtime=True)
        with tempfile.TemporaryDirectory() as tmp:
            res = sglang_plugin.register(
                environ={"RSIBOX_DEV_MODE": "1", "RSIBOX_STATE_DIR": tmp},
                url="http://127.0.0.1:30000",
            )
            self.assertTrue(res["active"])
            self.assertEqual(res["mode"], "live_runtime")
            self.assertEqual(set(lr.rpcs), {"rsibox_txn", "rsibox_config", "rsibox_reset", "rsibox_status"})
            self.assertEqual(set(lr.seams), set(contract.SEAM_NAMES))
            self.assertEqual(len(lr.weight_transports), 1)
            self.assertEqual(len(lr.quiesce_hooks), 1)

            box_path = os.path.join(tmp, "box.json")
            self.assertTrue(os.path.isfile(box_path))
            mode = stat.S_IMODE(os.stat(box_path).st_mode)
            self.assertEqual(mode, 0o600)
            payload = json.loads(Path(box_path).read_text(encoding="utf-8"))
            self.assertEqual(payload["lab"], "sglang")
            self.assertTrue(payload["token"])

            # Verify rsibox_config and rsibox_status RPCs execute cleanly
            cfg_target = types.SimpleNamespace(server_args=types.SimpleNamespace(max_running_requests=32))
            cfg_reply = lr.rpcs["rsibox_config"](cfg_target, {"max_running_requests": 64})
            self.assertTrue(cfg_reply["ok"])
            self.assertEqual(cfg_target.server_args.max_running_requests, 64)
            st_reply = lr.rpcs["rsibox_status"](cfg_target)
            self.assertTrue(st_reply["ok"])
            self.assertEqual(st_reply["seams"], list(contract.SEAM_NAMES))

    def test_register_falls_back_to_hook_registry(self):
        hr = self._install_fake_sglang(with_live_runtime=False)
        res = sglang_plugin.register(environ={"RSIBOX_DEV_MODE": "1"})
        self.assertTrue(res["active"])
        self.assertEqual(res["mode"], "hook_registry")
        self.assertEqual(
            set(hr.registered),
            {"rsibox_txn", "rsibox_config", "rsibox_reset", "rsibox_status", "quiesce_resume_hooks"},
        )

    def test_hot_reload_forward_sha256_witness_guards_tier_a_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod_name = "_rsibox_test_sglang_fwd_mod"
            mod_path = Path(tmp) / f"{mod_name}.py"
            orig_src = (
                "class DummyModel:\n"
                "    def forward(self, x):\n"
                "        return x + 1\n"
            )
            mod_path.write_text(orig_src, encoding="utf-8")
            sys.path.insert(0, tmp)
            self.addCleanup(lambda: sys.path.remove(tmp) if tmp in sys.path else None)
            self.addCleanup(lambda: sys.modules.pop(mod_name, None))

            mod = importlib.import_module(mod_name)
            model = mod.DummyModel()
            fake_param = _fake_model_with_param()
            model.named_parameters = fake_param.named_parameters
            recapture_calls = []
            engine = types.SimpleNamespace(
                model=model,
                tier_a_swap=lambda txn, spec: (recapture_calls.append(txn) or {"applied": True}),
            )

            new_src = (
                "class DummyModel:\n"
                "    def forward(self, x):\n"
                "        return x + 10\n"
            )
            patch_path = Path(tmp) / "patched_fwd.py"
            patch_path.write_text(new_src, encoding="utf-8")
            good_sha = hashlib.sha256(new_src.encode("utf-8")).hexdigest()

            bad = sglang_plugin.hot_reload_forward(engine, patch_path, sha256="0" * 64)
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["codes"], ["sha256_mismatch"])
            self.assertEqual(model.forward(5), 6)

            ok = sglang_plugin.hot_reload_forward(engine, patch_path, sha256=good_sha)
            self.assertTrue(ok["ok"], ok)
            self.assertEqual(ok["outcome"], "committed")
            self.assertEqual(ok["state_guard"], "ok")
            self.assertEqual(len(recapture_calls), 1)
            self.assertEqual(model.forward(5), 15)

            proof = sglang_plugin.prove_forward(engine)
            self.assertTrue(proof["proven"], proof)

            restored = sglang_plugin.restore_forward(engine)
            self.assertTrue(restored["ok"], restored)
            self.assertEqual(restored["state"], "base")
            self.assertEqual(model.forward(5), 6)

    def test_hot_reload_forward_r1_recapture_and_weight_guard_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod_name = "_rsibox_test_sglang_r1_mod"
            mod_path = Path(tmp) / f"{mod_name}.py"
            mod_path.write_text("class M:\n    def forward(self, x):\n        return x * 2\n", encoding="utf-8")
            sys.path.insert(0, tmp)
            self.addCleanup(lambda: sys.path.remove(tmp) if tmp in sys.path else None)
            self.addCleanup(lambda: sys.modules.pop(mod_name, None))

            mod = importlib.import_module(mod_name)
            ptr_box = [0x2000]
            param = types.SimpleNamespace(data_ptr=lambda: ptr_box[0], shape=(2, 2), stride=(2, 1), dtype="torch.bfloat16")
            model = mod.M()
            model.named_parameters = lambda: [("w", param)]
            r1_calls = []
            engine = types.SimpleNamespace(
                model=model,
                recapture=lambda txn, spec: (r1_calls.append(txn) or {"ok": True, "ranks": [{"rank": 0, "ok": True}]}),
            )
            patch_path = Path(tmp) / "p.py"
            patch_path.write_text("class M:\n    def forward(self, x):\n        return x * 3\n", encoding="utf-8")

            ok = sglang_plugin.hot_reload_forward(engine, patch_path)
            self.assertTrue(ok["ok"], ok)
            self.assertEqual(len(r1_calls), 1)
            self.assertEqual(model.forward(4), 12)

            # Mutate parameter pointer externally -> restore_forward must trip WeightIntegrityGuard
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
        vllm_mod = types.ModuleType("vllm")
        plugins_mod = types.ModuleType("vllm.plugins")
        lr = types.ModuleType("vllm.plugins.live_runtime")
        lr.rpcs = {}
        lr.seams = {}
        lr.register_rpc = lambda name, fn: lr.rpcs.__setitem__(name, fn)
        lr.register_seams = lambda mapping: lr.seams.update(mapping)
        sys.modules["vllm"] = vllm_mod
        sys.modules["vllm.plugins"] = plugins_mod
        sys.modules["vllm.plugins.live_runtime"] = lr
        return lr

    def _install_fake_fastapi(self):
        saved = {k: sys.modules.get(k) for k in ("fastapi", "fastapi.responses")}

        def restore():
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        self.addCleanup(restore)

        class FakeAPIRouter:
            def __init__(self, prefix="", tags=None):
                self.prefix = prefix
                self.routes = []

            def add_api_route(self, path, endpoint, methods=None):
                for method in (methods or ["GET"]):
                    self.routes.append((method, self.prefix + path, endpoint))

        class FakeJSONResponse:
            def __init__(self, status_code, content):
                self.status_code = status_code
                self.content = content

        fa = types.ModuleType("fastapi")
        fa.APIRouter = FakeAPIRouter
        fa_resp = types.ModuleType("fastapi.responses")
        fa_resp.JSONResponse = FakeJSONResponse
        sys.modules["fastapi"] = fa
        sys.modules["fastapi.responses"] = fa_resp
        return FakeAPIRouter, FakeJSONResponse

    def test_register_general_live_runtime_and_fallback(self):
        lr = self._install_fake_vllm_live_runtime()
        res = vllm_plugin.register_general(environ={"RSIBOX_DEV_MODE": "1"})
        self.assertTrue(res["active"])
        self.assertEqual(res["mode"], "live_runtime")
        self.assertEqual(set(lr.seams), set(contract.SEAM_NAMES))

        sys.modules.pop("vllm.plugins.live_runtime", None)
        fb = vllm_plugin.register_general(environ={"RSIBOX_DEV_MODE": "1"})
        self.assertTrue(fb["active"])
        self.assertEqual(fb["mode"], "fallback")

    def test_endpoint_plugin_render_server_guard_auth_and_all_routes(self):
        self._install_fake_fastapi()
        with tempfile.TemporaryDirectory() as tmp:
            ep = vllm_plugin.RsiboxEndpointPlugin(
                state_dir=tmp,
                token="secret-tok",
                environ={"RSIBOX_DEV_MODE": "1"},
            )
            self.assertEqual(ep.name, "rsibox")
            self.assertIsNone(ep.required_tasks)

            # Render server: engine_client is None must not crash
            state = types.SimpleNamespace()
            init_res = ep.init_state(None, state, types.SimpleNamespace(host="render-host", port=8000))
            self.assertTrue(init_res["ok"])
            self.assertTrue(init_res["render_server"])
            self.assertFalse(init_res["engine_client"])
            self.assertIs(state.rsibox_plugin, ep)
            self.assertEqual(stat.S_IMODE(os.stat(init_res["box_file"]).st_mode), 0o600)

            app = types.SimpleNamespace(routers=[])
            app.include_router = lambda r: app.routers.append(r)
            self.assertTrue(ep.attach_router(app))
            mounted = {(m, p): fn for r in app.routers for m, p, fn in r.routes}
            expected_paths = {
                ("GET", "/rsibox/v1/status"),
                ("GET", "/rsibox/v1/info"),
                ("GET", "/rsibox/v1/source"),
                ("GET", "/rsibox/v1/receipts"),
                ("POST", "/rsibox/v1/install"),
                ("POST", "/rsibox/v1/check"),
                ("POST", "/rsibox/v1/reset"),
                ("POST", "/rsibox/v1/uninstall"),
                ("POST", "/rsibox/v1/config"),
                ("GET", "/rsibox/v1/config"),
            }
            self.assertEqual(set(mounted), expected_paths)

            # Unauthenticated -> 401
            req_bad = types.SimpleNamespace(headers={"authorization": "Bearer wrong"}, query_params={})
            resp_401 = asyncio.run(mounted[("GET", "/rsibox/v1/status")](req_bad))
            self.assertEqual(resp_401.status_code, 401)

            # Authenticated render-server status -> 200 detached, install -> 409
            auth_hdr = {"Authorization": "Bearer secret-tok"}
            req_ok = types.SimpleNamespace(headers=auth_hdr, query_params={})
            resp_200 = asyncio.run(mounted[("GET", "/rsibox/v1/status")](req_ok))
            self.assertEqual((resp_200.status_code, resp_200.content["render_server"]), (200, True))
            req_post = types.SimpleNamespace(headers=auth_hdr, query_params={}, json=lambda: {})
            resp_409 = asyncio.run(mounted[("POST", "/rsibox/v1/install")](req_post))
            self.assertEqual(resp_409.status_code, 409)

            # Live Box dispatch over all 9 verbs + config
            box_inst = _box.Box(toy_lab.ToyLab, spec="toy", state_dir=tmp)
            self.addCleanup(box_inst.close)
            box_inst.boot()
            ep.box = box_inst
            ep._engine_client = types.SimpleNamespace(config={"max_num_seqs": 16})

            self.assertEqual(ep.dispatch_request("GET", "info", headers=auth_hdr)[0], 200)
            src_st, src_body = ep.dispatch_request("GET", "source", headers=auth_hdr, query={"module": "toy.ops"})
            self.assertEqual((src_st, src_body["ok"]), (200, True))
            self.assertEqual(ep.dispatch_request("GET", "check", headers=auth_hdr)[0], 404)  # sanity on bad verb
            chk_st, chk_body = ep.dispatch_request("POST", "check", headers=auth_hdr, body={})
            self.assertEqual((chk_st, chk_body["ok"]), (200, True))

            edited = src_body["text"].replace("x * STEP_SCALE", "x * (STEP_SCALE + 2)")
            ins_st, ins_body = ep.dispatch_request(
                "POST", "install", headers=auth_hdr, body={"patch": {"files": {"toy.ops": edited}}}
            )
            self.assertEqual((ins_st, ins_body["ok"], ins_body["outcome"]), (200, True, "committed"))
            self.assertEqual(ep.dispatch_request("POST", "reset", headers=auth_hdr, body={"kind": "state"})[0], 200)
            self.assertEqual(ep.dispatch_request("GET", "receipts", headers=auth_hdr)[0], 200)
            cfg_st, cfg_body = ep.dispatch_request(
                "POST", "config", headers=auth_hdr, body={"updates": {"max_num_seqs": 32}}
            )
            self.assertEqual((cfg_st, cfg_body["ok"]), (200, True))
            self.assertEqual(ep._engine_client.config["max_num_seqs"], 32)
            und_st, und_body = ep.dispatch_request("POST", "uninstall", headers=auth_hdr, body={})
            self.assertEqual((und_st, und_body["ok"]), (200, True))

    def test_endpoint_plugin_fallback_router_without_fastapi(self):
        ep = vllm_plugin.RsiboxEndpointPlugin(token="tok-fallback", environ={"RSIBOX_DEV_MODE": "1"})
        app = types.SimpleNamespace()
        self.assertTrue(ep.attach_router(app))
        self.assertIn(("GET", "/rsibox/v1/status"), app.rsibox_routes)
        st, body = app.rsibox_routes[("GET", "/rsibox/v1/status")](headers={"Authorization": "Bearer tok-fallback"})
        self.assertEqual((st, body["ok"]), (200, True))
        st_401, _ = app.rsibox_routes[("GET", "/rsibox/v1/status")](headers={"Authorization": "Bearer bad"})
        self.assertEqual(st_401, 401)


class EntryPointMetadataTests(unittest.TestCase):
    def test_pyproject_entry_points_resolve_cleanly(self):
        repo_root = Path(__file__).resolve().parents[4]
        data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        eps = data["project"]["entry-points"]
        expected = {
            "sglang.srt.plugins": ("rsibox.plugins.sglang_plugin", "register"),
            "vllm.general_plugins": ("rsibox.plugins.vllm_plugin", "register_general"),
            "vllm.endpoint_plugins": ("rsibox.plugins.vllm_plugin", "RsiboxEndpointPlugin"),
        }
        for group, (mod_name, attr_name) in expected.items():
            spec = eps[group]["rsibox"]
            self.assertEqual(spec, f"{mod_name}:{attr_name}")
            mod = importlib.import_module(mod_name)
            self.assertTrue(callable(getattr(mod, attr_name)))


if __name__ == "__main__":
    unittest.main()
