"""CPU unit and integration tests for `kernel.state_guard`."""
import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest

from kernel import coordinator as C
from kernel import findings as F
from kernel import locate as L
from kernel import session as SS
from kernel import state_guard as SG
from kernel import toy

_HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeTensor:
    def __init__(self, data_ptr=0x1000, shape=(4, 4), stride=(4, 1), dtype="torch.float32"):
        self._ptr = data_ptr
        self.shape = shape
        self._stride = stride
        self.dtype = dtype

    def data_ptr(self):
        return self._ptr

    def stride(self):
        return self._stride


class _AttrTensor:
    """Fake tensor exposing `data_ptr` and `stride` as plain attributes (duck-typed)."""

    def __init__(self, data_ptr=0x2000, shape=(2, 3), stride=(3, 1), dtype="float16"):
        self.data_ptr = data_ptr
        self.shape = shape
        self.stride = stride
        self.dtype = dtype


class _FakeModel:
    def __init__(self, params):
        self.params = dict(params)

    def named_parameters(self):
        return list(self.params.items())


def _make_fake_torch(
    *,
    tf32_matmul=True,
    tf32_cudnn=True,
    matmul_precision="high",
    grad_enabled=True,
    inference_mode=False,
    cuda_available=False,
    cuda_initialized=False,
    cuda_stream=0xCAFE,
):
    stream_calls = [0]
    cuda_ns = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        is_initialized=lambda: cuda_initialized,
    )

    def current_stream():
        stream_calls[0] += 1
        is_init = getattr(cuda_ns, "is_initialized", None)
        if cuda_available and not (callable(is_init) and is_init()):
            raise AssertionError("current_stream() must not be called before CUDA is initialized")
        return types.SimpleNamespace(cuda_stream=cuda_stream)

    cuda_ns.current_stream = current_stream
    torch_mod = types.SimpleNamespace(
        get_default_dtype=lambda: "torch.float32",
        get_float32_matmul_precision=lambda: matmul_precision,
        are_deterministic_algorithms_enabled=lambda: False,
        is_grad_enabled=lambda: grad_enabled,
        is_inference_mode_enabled=lambda: inference_mode,
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                matmul=types.SimpleNamespace(
                    allow_tf32=tf32_matmul,
                    allow_fp16_reduced_precision_reduction=True,
                    allow_bf16_reduced_precision_reduction=True,
                )
            ),
            cudnn=types.SimpleNamespace(
                allow_tf32=tf32_cudnn,
                deterministic=False,
                benchmark=False,
            ),
        ),
        cuda=cuda_ns,
    )
    return torch_mod, stream_calls


def _toy_plan(old_sub, new_sub):
    src = toy.source("ops").replace(old_sub, new_sub, 1)
    base_hash = L.text_hash(toy.source("ops"))
    return {"modules": {"toy.ops": {"source": src, "base_hash": base_hash}}}


class StateGuardUnitTests(unittest.TestCase):
    def test_zero_torch_import_at_module_load(self):
        src = Path(SG.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=SG.__file__)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("torch", imported)

    def test_parameter_layout_duck_typed_and_none(self):
        self.assertEqual(SG.parameter_layout(None), ())
        m = _FakeModel({"w1": _FakeTensor(0x1234, (4, 8), (8, 1), "torch.bfloat16"),
                        "b1": _AttrTensor(0x5678, (8,), (1,), "float16")})
        self.assertEqual(
            SG.parameter_layout(m),
            (
                ("w1", 0x1234, (4, 8), (8, 1), "torch.bfloat16"),
                ("b1", 0x5678, (8,), (1,), "float16"),
            ),
        )

    def test_fingerprint_cuda_uninitialized_never_calls_current_stream(self):
        fake_torch, calls = _make_fake_torch(cuda_available=True, cuda_initialized=False)
        snap = SG.fingerprint_process_state(torch_mod=fake_torch, environ={}, path=["/a"])
        self.assertEqual(calls[0], 0)
        self.assertIsNone(snap["flags"]["cuda_stream"])

        # Missing is_initialized on mock cuda must also never call current_stream().
        del fake_torch.cuda.is_initialized
        snap_missing = SG.fingerprint_process_state(torch_mod=fake_torch, environ={}, path=["/a"])
        self.assertEqual(calls[0], 0)
        self.assertIsNone(snap_missing["flags"]["cuda_stream"])

        fake_torch_init, calls_init = _make_fake_torch(
            cuda_available=True, cuda_initialized=True, cuda_stream=0xABCD
        )
        snap_init = SG.fingerprint_process_state(torch_mod=fake_torch_init, environ={}, path=["/a"])
        self.assertEqual(calls_init[0], 1)
        self.assertEqual(snap_init["flags"]["cuda_stream"], 0xABCD)

    def test_lazy_torch_import_and_default_cuda_stream_init_do_not_false_drift(self):
        # 1) reference() before torch is imported (flags == {}), then torch appears lazily.
        fake_torch, _ = _make_fake_torch(cuda_available=True, cuda_initialized=False)
        guard = SG.ProcessStateGuard(environ={}, path=["/a"])
        had_torch = "torch" in sys.modules
        orig_torch = sys.modules.pop("torch", None)
        try:
            guard.reference()
            self.assertEqual(guard.ref["flags"], {})
            sys.modules["torch"] = fake_torch
            self.assertEqual(guard.verify(), "ok")
            # Subsequent flag mutation after lazy torch load IS caught.
            fake_torch.backends.cuda.matmul.allow_tf32 = False
            with self.assertRaises(RuntimeError):
                guard.verify()
        finally:
            if had_torch:
                sys.modules["torch"] = orig_torch
            else:
                sys.modules.pop("torch", None)

        # 2) CUDA initialized later to default stream (None -> 0) is clean; non-default trips.
        ft, _ = _make_fake_torch(cuda_available=True, cuda_initialized=False, cuda_stream=0)
        g2 = SG.ProcessStateGuard(torch_mod=ft, environ={}, path=["/a"])
        g2.reference()
        self.assertIsNone(g2.ref["flags"]["cuda_stream"])
        ft.cuda.is_initialized = lambda: True
        self.assertEqual(g2.verify(), "ok")
        ft.cuda.current_stream = lambda: types.SimpleNamespace(cuda_stream=0xBEEF)
        with self.assertRaises(RuntimeError) as ctx:
            g2.verify()
        self.assertIn("cuda_stream 0 ->", str(ctx.exception))

    def test_missing_torch_attributes_record_unreadable_deterministically(self):
        partial_torch = types.SimpleNamespace(is_grad_enabled=lambda: True)
        g = SG.ProcessStateGuard(torch_mod=partial_torch, environ={}, path=["/a"])
        ref = g.reference()
        self.assertTrue(ref["flags"]["grad_enabled"])
        self.assertEqual(ref["flags"]["tf32_matmul"], "unreadable: AttributeError")
        self.assertEqual(g.verify(), "ok")

    def test_env_changes_are_digest_only_and_advisory_while_flags_and_path_fail(self):
        secret = "sensitive-env-value-alpha"
        env = {"SENSITIVE_VAR": secret, "KEEP": "1"}
        path = ["/repo/a", "/repo/b"]
        fake_torch, _ = _make_fake_torch()
        guard = SG.ProcessStateGuard(torch_mod=fake_torch, environ=env, path=path)
        self.assertIsNone(guard.moved())
        self.assertEqual(guard.verify(), "ok")

        snap = guard.reference()
        self.assertEqual(len(snap["env"]["SENSITIVE_VAR"]), 12)
        self.assertNotIn(secret, repr(snap))

        # Mutate env only -> advisory in moved(), verify() stays "ok", zero raw value leak.
        env["SENSITIVE_VAR"] = "sensitive-env-value-beta"
        env["NEW_FLAG"] = "true"
        del env["KEEP"]
        moved = guard.moved()
        self.assertEqual(moved["env"], ["KEEP removed", "NEW_FLAG added", "SENSITIVE_VAR changed"])
        self.assertNotIn("sensitive-env-value", repr(moved))
        self.assertEqual(guard.verify(), "ok")

        # Mutate TF32 / precision / grad / path -> verify() raises RuntimeError.
        fake_torch.backends.cuda.matmul.allow_tf32 = False
        fake_torch.is_grad_enabled = lambda: False
        path.append("/tmp/injected")
        with self.assertRaises(RuntimeError) as ctx:
            guard.verify()
        msg = str(ctx.exception)
        self.assertIn("process state drifted:", msg)
        self.assertIn("tf32_matmul True -> False", msg)
        self.assertIn("grad_enabled True -> False", msg)
        self.assertIn("sys.path changed", msg)

        guard.reset_reference()
        self.assertEqual(guard.verify(), "ok")

    def test_weight_integrity_guard_catches_ptr_shape_stride_dtype_and_disappear(self):
        w = _FakeTensor(0x1000, (4, 4), (4, 1), "torch.float32")
        b = _FakeTensor(0x2000, (4,), (1,), "torch.float32")
        model = _FakeModel({"layer.weight": w, "layer.bias": b})
        wg = SG.WeightIntegrityGuard({"m": model})
        self.assertIsNone(wg.moved())
        self.assertEqual(wg.verify(), "ok")

        wg.reference()
        self.assertEqual(wg.verify(), "ok")

        w._ptr = 0x3000
        w.shape = (8, 2)
        w._stride = (2, 1)
        w.dtype = "torch.float16"
        del model.params["layer.bias"]
        with self.assertRaises(RuntimeError) as ctx:
            wg.verify()
        msg = str(ctx.exception)
        self.assertIn("m.layer.weight data_ptr 0x1000 -> 0x3000", msg)
        self.assertIn("m.layer.weight shape (4, 4) -> (8, 2)", msg)
        self.assertIn("m.layer.weight stride (4, 1) -> (2, 1)", msg)
        self.assertIn("m.layer.weight dtype torch.float32 -> torch.float16", msg)
        self.assertIn("m.layer.bias disappeared", msg)

        wg.reset_reference()
        self.assertEqual(wg.verify(), "ok")


class CoordinatorStateGuardTests(unittest.TestCase):
    def setUp(self):
        self.pkg = f"sg_toy_{id(self)}"
        toy.load_copy(self.pkg)
        self.engine = sys.modules[f"{self.pkg}.engine"].Engine()
        self.orig_path = list(sys.path)

    def tearDown(self):
        sys.path[:] = self.orig_path
        for name in list(sys.modules):
            if name == self.pkg or name.startswith(self.pkg + "."):
                sys.modules.pop(name, None)

    def _make_participant(self, *, checks=None, state_guard=None, weight_guard=None, extra_scope=None):
        scope = {"engine": self.engine, **(extra_scope or {})}
        return C.LocalParticipant(
            "p0",
            alias={"toy": self.pkg},
            scope=scope,
            checks=checks,
            state_guard=state_guard,
            weight_guard=weight_guard,
        )

    def test_tf32_and_sys_path_drift_caught_on_commit_and_poisons_session(self):
        fake_torch, _ = _make_fake_torch()
        sg = SG.ProcessStateGuard(torch_mod=fake_torch)
        lp = self._make_participant(state_guard=sg, extra_scope={"ftorch": fake_torch, "sys_mod": sys})
        co = C.StepGapCoordinator([lp], gap=lambda fn: fn())
        base_src = {"toy.ops": toy.source("ops"), "toy.engine": toy.source("engine")}
        sess = SS.Session(co, ("toy.ops", "toy.engine"), base_sources=base_src)

        plan = _toy_plan("return x + 1", "return x + 5")
        plan["repairs"] = [{
            "declares": ["ftorch", "sys_mod"],
            "cell": "ftorch.backends.cuda.matmul.allow_tf32 = False\nsys_mod.path.append('/tmp/bad')",
        }]
        res = sess.install(plan)
        self.assertFalse(res["ok"])
        self.assertEqual(res["outcome"], "rolled_back")
        self.assertEqual(res["state"], "poisoned")
        self.assertTrue(res["recovery_required"])
        checks = {f["check"] for f in res["receipt"]["findings"]}
        self.assertIn("process_state_drifted", checks)
        # Session.poisoned() must not hold duplicate process_state_drifted entries for p0.
        p0_drift = [f for f in sess.poisoned() if f.get("check") == "process_state_drifted"]
        self.assertEqual(len(p0_drift), 1, sess.poisoned())
        # Code was rolled back even though commit cell ran.
        self.assertEqual(sys.modules[f"{self.pkg}.ops"].activate(2), 3)
        # Subsequent install is refused until respawn.
        res2 = sess.install(_toy_plan("return x + 1", "return x + 2"))
        self.assertEqual(res2["outcome"], "refused")
        self.assertEqual(res2["findings"][0]["check"], "session_poisoned")

    def test_weight_drift_caught_on_commit_and_respawn_recovers(self):
        tensor = _FakeTensor(0x4000, (4, 4), (4, 1), "torch.float32")
        model = _FakeModel({"proj.weight": tensor})
        wg = SG.WeightIntegrityGuard({"m": model})
        lp = self._make_participant(weight_guard=wg, extra_scope={"w": tensor})
        co = C.StepGapCoordinator([lp], gap=lambda fn: fn())
        base_src = {"toy.ops": toy.source("ops"), "toy.engine": toy.source("engine")}
        sess = SS.Session(co, ("toy.ops", "toy.engine"), base_sources=base_src)

        plan = _toy_plan("return x + 1", "return x + 9")
        plan["repairs"] = [{"declares": ["w"], "cell": "w._ptr = 0x9000"}]
        res = sess.install(plan)
        self.assertFalse(res["ok"])
        self.assertEqual(res["outcome"], "rolled_back")
        self.assertEqual(res["state"], "poisoned")
        checks = {f["check"] for f in res["receipt"]["findings"]}
        self.assertIn("weight_layout_changed", checks)
        self.assertEqual(sys.modules[f"{self.pkg}.ops"].activate(2), 3)

        # Respawn with clean model and guard recovers cleanly.
        tensor2 = _FakeTensor(0x4000, (4, 4), (4, 1), "torch.float32")
        lp2 = self._make_participant(weight_guard=SG.WeightIntegrityGuard({"m": _FakeModel({"proj.weight": tensor2})}))
        co2 = C.StepGapCoordinator([lp2], gap=lambda fn: fn())
        rec = sess.recovered(co2, base_sources=base_src)
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["state"], "base")
        clean_res = sess.install(_toy_plan("return x + 1", "return x + 2"))
        self.assertTrue(clean_res["ok"], clean_res)

    def test_drift_caught_on_refused_prepare_and_refused_commit(self):
        fake_torch, _ = _make_fake_torch()
        sg = SG.ProcessStateGuard(torch_mod=fake_torch)

        def mutating_check(module, items):
            fake_torch.is_grad_enabled = lambda: False
            return [F.finding("outside_changes", "mutated", "clean")]

        lp = self._make_participant(checks=[mutating_check], state_guard=sg)
        co = C.StepGapCoordinator([lp], gap=lambda fn: fn())
        base_src = {"toy.ops": toy.source("ops"), "toy.engine": toy.source("engine")}
        sess = SS.Session(co, ("toy.ops", "toy.engine"), base_sources=base_src)

        res = sess.install(_toy_plan("return x + 1", "return x + 3"))
        self.assertFalse(res["ok"])
        self.assertEqual(res["outcome"], "aborted")
        self.assertEqual(res["state"], "poisoned")
        self.assertTrue(res["recovery_required"])
        checks = {f["check"] for f in res["receipt"]["findings"]}
        self.assertIn("process_state_drifted", checks)

        # Refused commit (unaccepted repair_not_undoable + weight mutation) also catches drift.
        tensor = _FakeTensor(0x5000, (2, 2), (2, 1), "torch.float32")
        wg = SG.WeightIntegrityGuard({"m": _FakeModel({"w": tensor})})
        lp_c = self._make_participant(weight_guard=wg, extra_scope={"w": tensor, "ext": []})
        p = lp_c.prepare({
            **_toy_plan("return x + 1", "return x + 4"),
            "repairs": [{"declares": [], "cell": "ext.append(1)\nw._ptr = 0x6000"}],
        })
        self.assertTrue(p["ok"], p)
        c = lp_c.commit(p["txn"])
        self.assertFalse(c["ok"])
        self.assertIn("weight_layout_changed", {f["check"] for f in c["findings"]})
        self.assertFalse(lp_c.at_base()["ok"])

    def test_drift_caught_on_undo_poisons_session(self):
        fake_torch, _ = _make_fake_torch()
        sg = SG.ProcessStateGuard(torch_mod=fake_torch)
        lp = self._make_participant(state_guard=sg)
        co = C.StepGapCoordinator([lp], gap=lambda fn: fn())
        base_src = {"toy.ops": toy.source("ops"), "toy.engine": toy.source("engine")}
        sess = SS.Session(co, ("toy.ops", "toy.engine"), base_sources=base_src)

        ins = sess.install(_toy_plan("return x + 1", "return x + 7"))
        self.assertTrue(ins["ok"], ins)

        # Mutate process state between commit and uninstall -> undo catches it and poisons session.
        fake_torch.backends.cudnn.allow_tf32 = False
        un = sess.uninstall()
        self.assertFalse(un["ok"])
        self.assertEqual(un["state"], "poisoned")
        self.assertTrue(un["recovery_required"])
        self.assertIn("process_state_drifted", {f["check"] for f in sess.poisoned()})

    def test_cancelled_gap_abort_drift_poisons_coordinator_and_session(self):
        fake_torch, _ = _make_fake_torch()
        sg = SG.ProcessStateGuard(torch_mod=fake_torch)
        lp = self._make_participant(state_guard=sg)

        def fail_gap(fn):
            fake_torch.backends.cuda.matmul.allow_tf32 = False
            raise TimeoutError("gap timed out before phase 2 started")

        co = C.StepGapCoordinator([lp], gap=fail_gap)
        base_src = {"toy.ops": toy.source("ops"), "toy.engine": toy.source("engine")}
        sess = SS.Session(co, ("toy.ops", "toy.engine"), base_sources=base_src)

        res = sess.install(_toy_plan("return x + 1", "return x + 6"))
        self.assertFalse(res["ok"])
        self.assertEqual(res["outcome"], "aborted")
        self.assertEqual(res["state"], "poisoned")
        self.assertTrue(res["recovery_required"])
        p0_drift = [f for f in sess.poisoned() if f.get("check") == "process_state_drifted"]
        self.assertEqual(len(p0_drift), 1, sess.poisoned())

    @unittest.skipUnless(_HAS_TORCH, "torch not installed")
    def test_real_torch_module_and_flags(self):
        import torch

        mod = torch.nn.Linear(4, 2)
        wg = SG.WeightIntegrityGuard({"linear": mod})
        sg = SG.ProcessStateGuard(torch_mod=torch)
        wg.reference()
        sg.reference()
        self.assertEqual(wg.verify(), "ok")
        self.assertEqual(sg.verify(), "ok")

        orig_grad = torch.is_grad_enabled()
        try:
            torch.set_grad_enabled(not orig_grad)
            with self.assertRaises(RuntimeError):
                sg.verify()
        finally:
            torch.set_grad_enabled(orig_grad)

        with torch.no_grad():
            mod.weight.data = torch.empty_like(mod.weight)
        with self.assertRaises(RuntimeError) as ctx:
            wg.verify()
        self.assertIn("linear.weight data_ptr", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
