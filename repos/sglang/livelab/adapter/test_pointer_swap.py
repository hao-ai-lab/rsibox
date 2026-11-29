"""Unit tests for SGLang Tier-A CUDA/HIP pointer swapping, GraphReplayGuard, and guards."""
from __future__ import annotations

import contextlib
import gc
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from adapter import agent, graph_guard as GG, pointer_swap as PS, recapture as R1
from kernel import jit as KJ, journal as J, witness as W


class _FakeKernelNodeParams:
    def __init__(self, func, *, shared=0, block=(128, 1, 1), grid=(4, 1, 1), extra=0):
        self.func, self.sharedMemBytes = func, shared
        self.blockDimX, self.blockDimY, self.blockDimZ = block
        self.gridDimX, self.gridDimY, self.gridDimZ = grid
        self.extra = extra


class _FakeCudaDriver:
    class CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_INVALID_VALUE = 1
        HIP_ERROR_NOT_SUPPORTED = 801

    class CUgraphNodeType:
        CU_GRAPH_NODE_TYPE_KERNEL = 0
        CU_GRAPH_NODE_TYPE_MEMCPY = 1
        CU_GRAPH_NODE_TYPE_MEMSET = 2
        CU_GRAPH_NODE_TYPE_GRAPH = 4

    CUgraph = staticmethod(int)
    CUgraphExec = staticmethod(int)
    CUfunction = staticmethod(int)

    def __init__(self, graphs_nodes: dict[int, list[SimpleNamespace]]):
        self.graphs_nodes = graphs_nodes
        self.nodes_by_id = {n.node_id: n for nl in graphs_nodes.values() for n in nl}
        self.exec_params: dict[tuple[int, int], int] = {}
        self.func_names: dict[int, bytes] = {}
        self.exec_calls, self.tmpl_calls = 0, 0
        self.fail_exec_on_call: int | None = None
        self.fail_exec_code: int = 1
        self.fail_undo_get_node: int | None = None

    def cuGraphGetNodes(self, gh: int, count: int = 0):
        nodes = self.graphs_nodes.get(int(gh), [])
        return (0, None, len(nodes)) if count == 0 else (0, [n.node_id for n in nodes[:count]], len(nodes))

    def cuGraphNodeGetType(self, nid: int):
        return 0, self.nodes_by_id[int(nid)].ntype

    def cuGraphKernelNodeGetParams(self, nid: int):
        if self.fail_undo_get_node == int(nid) and self.exec_calls >= 2:
            return 1, None
        p = self.nodes_by_id[int(nid)].params
        return 0, _FakeKernelNodeParams(
            p.func, shared=p.sharedMemBytes,
            block=(p.blockDimX, p.blockDimY, p.blockDimZ),
            grid=(p.gridDimX, p.gridDimY, p.gridDimZ), extra=p.extra,
        )

    def cuGraphExecKernelNodeSetParams(self, eh: int, nid: int, params):
        self.exec_calls += 1
        if self.fail_exec_on_call is not None and self.exec_calls >= self.fail_exec_on_call:
            return (self.fail_exec_code,)
        self.exec_params[(int(eh), int(nid))] = int(params.func)
        return (0,)

    def cuGraphKernelNodeSetParams(self, nid: int, params):
        self.tmpl_calls += 1
        p = self.nodes_by_id[int(nid)].params
        p.func, p.sharedMemBytes = int(params.func), int(params.sharedMemBytes)
        p.blockDimX, p.blockDimY, p.blockDimZ = int(params.blockDimX), int(params.blockDimY), int(params.blockDimZ)
        return (0,)

    def cuFuncGetName(self, fh: int):
        return (0, self.func_names[int(fh)]) if int(fh) in self.func_names else (1, None)


class _FakeRawHipLib:
    def __init__(self, driver: _FakeCudaDriver, *, with_exec_set: bool = True, supports_swap: bool = True):
        self._d = driver
        self.supports_pointer_swap = supports_swap
        self.hipGraphGetNodes = driver.cuGraphGetNodes
        self.hipGraphNodeGetType = driver.cuGraphNodeGetType
        self.hipGraphKernelNodeGetParams = driver.cuGraphKernelNodeGetParams
        self.hipGraphKernelNodeSetParams = driver.cuGraphKernelNodeSetParams
        if with_exec_set:
            self.hipGraphExecKernelNodeSetParams = driver.cuGraphExecKernelNodeSetParams


class _FakeCompiledKernel:
    def __init__(self, func: int, *, shared=1024, num_warps=4, warp_size=32, sig="sig0", global_scratch=0, name="k"):
        self.function = func
        self.src = SimpleNamespace(signature=sig, constants={1: 4}, attrs={0: "align16"})
        self.metadata = SimpleNamespace(
            shared=shared, num_warps=num_warps, warp_size=warp_size, name=name,
            global_scratch_size=global_scratch, global_scratch_align=1,
            profile_scratch_size=0, num_ctas=1,
        )


class _FakeCUDAGraphObj:
    def __init__(self, gh: int, eh: int, *, keep_graph: bool = True):
        self._gh, self._eh, self._keep_graph = gh, eh, keep_graph

    def raw_cuda_graph(self):
        return self._gh if self._keep_graph else 0

    def raw_cuda_graph_exec(self):
        return self._eh if self._keep_graph else 0


@dataclass(frozen=True)
class _ShapeKey:
    num_tokens: int
    batch_size: int
    uniform: bool = True
    has_lora: bool = False


@dataclass
class _UnhashableDesc:
    num_tokens: int
    batch_size: int
    flags: list | None = None
    __hash__ = None


class _FakeFullCudaGraphBackend:
    def __init__(self, graphs: dict, outputs: dict | None = None):
        self._graphs = graphs
        self._outputs = outputs or {}
        self.replay_calls: list = []

    def replay(self, bs_key, *args, **kwargs):
        self.replay_calls.append(bs_key)
        return f"replayed:{bs_key}"


class _FakeDecodeGraphRunner:
    def __init__(self, graphs: dict, *, capture_bs=None, has_capture_attr: bool = False):
        self.backend = _FakeFullCudaGraphBackend(graphs)
        if has_capture_attr:
            self.capture_bs = list(capture_bs or [])
            self.max_bs = max(self.capture_bs, default=0)
        self.recapture_calls = 0
        self.sync_calls = 0

    def sync(self):
        self.sync_calls += 1

    def replay(self, key, *args, **kwargs):
        return self.backend.replay(key, *args, **kwargs)

    def capture(self):
        return self.capture_decode_graphs(getattr(self, "capture_bs", None))

    def capture_decode_graphs(self, sizes=None):
        self.recapture_calls += 1
        target = list(sizes) if sizes is not None else [1, 4, 8]
        is_sk = self._has_shape_keys()
        for s in target:
            k = _ShapeKey(num_tokens=s, batch_size=s) if is_sk else s
            if not is_sk:
                self.backend._graphs[s] = _FakeCUDAGraphObj(900 + s, 1900 + s)
            else:
                self.backend._graphs[k] = SimpleNamespace(cudagraph=_FakeCUDAGraphObj(900 + s, 1900 + s))
        if hasattr(self, "capture_bs"):
            self.capture_bs = sorted(set(getattr(self, "capture_bs", ())) | set(target))
            self.max_bs = max(self.capture_bs, default=0)
        return len(target)

    def _has_shape_keys(self):
        return any(isinstance(k, _ShapeKey) for k in self.backend._graphs)


class _FakeTensor:
    def __init__(self, shape, dtype="float16", ptr=0x1000):
        self.shape, self.dtype, self._ptr = shape, dtype, ptr

    def data_ptr(self):
        return self._ptr

    def stride(self):
        return (self.shape[-1], 1)

    def is_contiguous(self):
        return True

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


class _FakeModule:
    def __init__(self, ptr: int = 0xCAFE):
        self._w = _FakeTensor((4, 4), "float16", ptr)

    def named_parameters(self):
        yield "weight", self._w


def _make_jit_snapshot(jit_mod, old_k, *, wk="jit.k"):
    class _FakeJIT:
        def __init__(self):
            self.fn = jit_mod._triton_fn
            self.__name__ = "toy_kernel"
            self._src = "def _fn(x):\n    return x + 1\n"
            self.raw_src = ["def _fn(x):\n", "    return x + 1\n"]
            self.starting_line_number = 1
            self.def_file_line_number = 1
            self.hash = "h0"
            self.used_global_vals = {}
            self.pre_run_hooks = []
            self.cache = {}
            self.device_caches = {0: ({"k0": old_k}, {}, None, None, None)}

        def _unsafe_update_src(self, src):
            self._src = src

    jf = _FakeJIT()
    jit_mod.toy_kernel = jf
    staged = [SimpleNamespace(
        jits=[({"jf": jf, "affected": [jf]}, wk)],
        adds=(), pending_adds=(), removes=(), imports=(), jit_adds=(), swaps=(),
    )]
    return jf, PS.snapshot_triton_commit(staged, [])


class _FakeJitModule:
    def __init__(self):
        self.__name__ = "fake_triton_mod"
        self.__file__ = __file__

        def _fn(x):
            return x + 1

        self._triton_fn = _fn
        self.toy_kernel = None


def _reset_agent_state():
    agent._STATE.update({
        "participant": None, "recapture": None, "graph_guard": None,
        "faults": {}, "hooks": [], "plans": {},
        "txn_graph_affect": set(), "txn_pre_epoch": {}, "txn_jit_snapshots": {},
        "pointer_swap_driver": None, "pointer_swap_compiler": None,
    })


@contextlib.contextmanager
def _cuda_torch_env():
    ver = getattr(sys.modules.get("torch"), "version", None)
    if ver is not None and hasattr(ver, "hip"):
        with mock.patch.object(ver, "hip", None):
            yield
    else:
        yield


class SglangPointerSwapTests(unittest.TestCase):
    def setUp(self):
        _reset_agent_state()

    def tearDown(self):
        _reset_agent_state()
        PS.disable_keep_graph()

    def test_tier_a_pointer_swap_shape_key_witness_gc_and_subms_undo(self):
        k1, k4, k8 = _ShapeKey(1, 1), _ShapeKey(4, 4), _ShapeKey(8, 8)
        gmap = {
            k1: SimpleNamespace(cudagraph=_FakeCUDAGraphObj(101, 201)),
            k4: SimpleNamespace(cudagraph=_FakeCUDAGraphObj(104, 204)),
            k8: SimpleNamespace(cudagraph=_FakeCUDAGraphObj(108, 208)),
        }
        runner = _FakeDecodeGraphRunner(gmap, capture_bs=[1, 4, 8], has_capture_attr=True)
        driver = _FakeCudaDriver({
            101: [SimpleNamespace(node_id=1, ntype=0, params=_FakeKernelNodeParams(0xAAA1, shared=1024, block=(128, 1, 1)))],
            104: [SimpleNamespace(node_id=2, ntype=0, params=_FakeKernelNodeParams(0xAAA1, shared=1024, block=(128, 1, 1)))],
            108: [SimpleNamespace(node_id=3, ntype=0, params=_FakeKernelNodeParams(0xAAA1, shared=1024, block=(128, 1, 1))),
                  SimpleNamespace(node_id=4, ntype=1, params=None)],
        })
        old_k = _FakeCompiledKernel(0xAAA1, shared=1024, num_warps=4, warp_size=32)
        new_k = _FakeCompiledKernel(0xBBB2, shared=2048, num_warps=8, warp_size=32)
        jit_mod = _FakeJitModule()
        jf, snap = _make_jit_snapshot(jit_mod, old_k)
        self.assertTrue(snap["eligible"])

        guard = GG.GraphReplayGuard()
        GG.install_replay_guard(runner, guard)
        journal, witness = J.Journal(), W.Witness()
        rec = R1.Recapture(guard=guard)

        mark = journal.mark("t1")
        # Selective sizes=[8] keeps only bs=8 graph & leaves bs=1,4 eager
        with _cuda_torch_env():
            rep = rec.run(
                runner, "t1", journal, witness, sizes=[8],
                jit_snapshot=snap, pointer_swap_driver=driver,
                pointer_swap_compiler=lambda _r, _nk=new_k: _nk,
            )
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["tier"], "A")
        self.assertEqual(rep["backend"], "cuda")
        self.assertEqual(rep["patched_nodes"], 1)
        self.assertEqual(rep["patched_graphs"], 1)
        self.assertEqual(rep["eager"], [1, 4])
        self.assertEqual(runner.recapture_calls, 0)
        self.assertEqual(driver.exec_params[(208, 3)], 0xBBB2)
        self.assertEqual(driver.nodes_by_id[3].params.func, 0xBBB2)
        self.assertEqual(driver.nodes_by_id[3].params.sharedMemBytes, 2048)
        self.assertEqual(driver.nodes_by_id[3].params.blockDimX, 256)
        self.assertEqual(runner.capture_bs, [8])
        self.assertNotIn(k1, runner.backend._graphs)
        self.assertIs(jf.device_caches[0][0]["k0"], new_k)

        # Kernel pinning preserves new_k against GC while graph lives
        self.assertIn((108, 208), PS._PINNED)
        new_k_id = id(new_k)
        del new_k
        gc.collect()
        self.assertTrue(any(id(k) == new_k_id for k in PS._PINNED[(108, 208)]))

        # Capture witness hit during swap + generation-matched replay witness crediting
        self.assertGreater(witness.capture_counts.get("jit.k", 0), 0)
        witness.counts.clear()
        self.assertEqual(runner.replay(k8), f"replayed:{k8}")
        self.assertGreaterEqual(witness.counts.get("jit.k", 0), 1)
        self.assertGreaterEqual(witness.counts.get(W.launch_key("jit.k", KJ.label(jf)), 0), 1)

        # Undo restores node params, capture_bs, popped entries, device_caches, and guards, and unpins new_k
        journal.undo_to(mark)
        self.assertFalse(any(id(k) == new_k_id for k in PS._PINNED.get((108, 208), ())))
        self.assertEqual(driver.exec_params[(208, 3)], 0xAAA1)
        self.assertEqual(driver.nodes_by_id[3].params.func, 0xAAA1)
        self.assertEqual(driver.nodes_by_id[3].params.sharedMemBytes, 1024)
        self.assertEqual(driver.nodes_by_id[3].params.blockDimX, 128)
        self.assertEqual(runner.capture_bs, [1, 4, 8])
        self.assertIn(k1, runner.backend._graphs)
        self.assertIs(jf.device_caches[0][0]["k0"], old_k)
        witness.counts.clear()
        self.assertEqual(runner.replay(k8), f"replayed:{k8}")
        self.assertEqual(witness.counts.get("jit.k", 0), 0)  # undone generation must NOT credit!

        # Releasing graph kernels unpins
        self.assertEqual(PS.release_graph_kernels(runner.backend._graphs[k8]), 1)

    def test_fail_closed_fallbacks_keep_graph_abi_and_rocm_hip(self):
        old_k = _FakeCompiledKernel(0xAAA1, shared=1024, num_warps=4, warp_size=32)
        jit_mod = _FakeJitModule()
        _, snap = _make_jit_snapshot(jit_mod, old_k)

        # 1. keep_graph=False -> fallback_reason="keep_graph_unavailable" -> R1 recapture
        runner_nokg = _FakeDecodeGraphRunner({4: _FakeCUDAGraphObj(104, 204, keep_graph=False)}, capture_bs=[4], has_capture_attr=True)
        guard, journal, witness = GG.GraphReplayGuard(), J.Journal(), W.Witness()
        journal.mark("t_nokg")
        rep = R1.Recapture(guard=guard).run(
            runner_nokg, "t_nokg", journal, witness, jit_snapshot=snap,
            pointer_swap_driver=_FakeCudaDriver({}),
        )
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["tier"], "C")
        self.assertEqual(rep["fallback_reason"], "keep_graph_unavailable")
        self.assertEqual(runner_nokg.recapture_calls, 1)

        # 2. ABI mismatch (global_scratch_size grew) -> fail closed to R1
        runner_abi = _FakeDecodeGraphRunner({4: _FakeCUDAGraphObj(104, 204)}, capture_bs=[4], has_capture_attr=True)
        drv_abi = _FakeCudaDriver({104: [SimpleNamespace(node_id=1, ntype=0, params=_FakeKernelNodeParams(0xAAA1, block=(128, 1, 1)))]})
        bad_abi_k = _FakeCompiledKernel(0xBBB2, global_scratch=512)
        journal.mark("t_abi")
        rep_abi = R1.Recapture(guard=guard).run(
            runner_abi, "t_abi", journal, witness, jit_snapshot=snap,
            pointer_swap_driver=drv_abi, pointer_swap_compiler=lambda _r: bad_abi_k,
        )
        self.assertTrue(rep_abi["ok"], rep_abi)
        self.assertEqual(rep_abi["tier"], "C")
        self.assertIn("abi_mismatch: global_scratch_size_changed:0->512", rep_abi["fallback_reason"])
        self.assertEqual(drv_abi.exec_calls, 0)
        self.assertEqual(runner_abi.recapture_calls, 1)

        # 3. ROCm/HIP detection: missing hipGraphExecKernelNodeSetParams OR HIP_ERROR_NOT_SUPPORTED -> fail closed
        fake_hip_torch = types.ModuleType("torch")
        fake_hip_torch.version = SimpleNamespace(hip="6.2")
        prev_torch = sys.modules.get("torch")
        sys.modules["torch"] = fake_hip_torch
        try:
            self.assertEqual(PS.detect_backend(), "hip")
            base_drv = _FakeCudaDriver({104: [SimpleNamespace(node_id=1, ntype=0, params=_FakeKernelNodeParams(0xAAA1, block=(128, 1, 1)))]})
            hip_missing = _FakeRawHipLib(base_drv, with_exec_set=False)
            res_missing = PS.try_pointer_swap(runner_abi, "t_hip1", journal, witness, guard, jit_snapshot=snap, driver=hip_missing)
            self.assertFalse(res_missing["applied"])
            self.assertEqual(res_missing["fallback_reason"], "hip_pointer_swap_unsupported")

            # HIP exports hipGraphExecKernelNodeSetParams, but returns HIP_ERROR_NOT_SUPPORTED (801)
            base_drv.fail_exec_on_call, base_drv.fail_exec_code = 1, 801
            hip_801 = _FakeRawHipLib(base_drv, with_exec_set=True)
            runner_hip_801 = _FakeDecodeGraphRunner({4: _FakeCUDAGraphObj(104, 204)}, capture_bs=[4], has_capture_attr=True)
            journal.mark("t_hip2")
            rep_hip = R1.Recapture(guard=guard).run(
                runner_hip_801, "t_hip2", journal, witness, jit_snapshot=snap,
                pointer_swap_driver=hip_801,
                pointer_swap_compiler=lambda _r: _FakeCompiledKernel(0xBBB2),
            )
            self.assertTrue(rep_hip["ok"], rep_hip)
            self.assertEqual(rep_hip["tier"], "C")
            self.assertEqual(rep_hip["fallback_reason"], "hip_pointer_swap_unsupported")
            self.assertEqual(runner_hip_801.recapture_calls, 1)

            # HIP supports hipGraphExecKernelNodeSetParams cleanly -> Tier-A succeeds
            base_drv.fail_exec_on_call, base_drv.exec_calls = None, 0
            runner_hip_ok = _FakeDecodeGraphRunner({4: _FakeCUDAGraphObj(104, 204)}, capture_bs=[4], has_capture_attr=True)
            journal.mark("t_hip3")
            rep_hip_ok = R1.Recapture(guard=guard).run(
                runner_hip_ok, "t_hip3", journal, witness, jit_snapshot=snap,
                pointer_swap_driver=hip_801,
                pointer_swap_compiler=lambda _r: _FakeCompiledKernel(0xCCC3),
            )
            self.assertTrue(rep_hip_ok["ok"])
            self.assertEqual(rep_hip_ok["tier"], "A")
            self.assertEqual(rep_hip_ok["backend"], "hip")
            self.assertEqual(base_drv.exec_params[(204, 1)], 0xCCC3)
        finally:
            if prev_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = prev_torch

    def test_keep_graph_patching_and_poisoned_rollback(self):
        class _FakeTorchGraph:
            def __init__(self, keep_graph: bool = False):
                self.keep_graph = keep_graph
                self.instantiated = False
                self._has_graph_exec = False

            def capture_end(self):
                return None

            def raw_cuda_graph(self):
                return 77

            def raw_cuda_graph_exec(self):
                return 88 if self.instantiated else 0

            def instantiate(self):
                self.instantiated = True
                self._has_graph_exec = True

        self.assertTrue(PS.enable_keep_graph(_FakeTorchGraph))
        self.assertTrue(PS.enable_keep_graph(_FakeTorchGraph))  # idempotent
        self.assertTrue(PS.is_keep_graph_enabled())
        g = _FakeTorchGraph()
        self.assertTrue(g.keep_graph)
        g.capture_end()
        self.assertTrue(g.instantiated)
        self.assertTrue(PS.disable_keep_graph())
        self.assertFalse(PS.is_keep_graph_enabled())

        # Partial patch failure where undo fails poisons guard
        old_k = _FakeCompiledKernel(0xAAA1, num_warps=4, warp_size=32)
        jit_mod = _FakeJitModule()
        _, snap = _make_jit_snapshot(jit_mod, old_k)
        runner = _FakeDecodeGraphRunner({4: _FakeCUDAGraphObj(104, 204)}, capture_bs=[4], has_capture_attr=True)
        drv = _FakeCudaDriver({
            104: [
                SimpleNamespace(node_id=1, ntype=0, params=_FakeKernelNodeParams(0xAAA1, block=(128, 1, 1))),
                SimpleNamespace(node_id=2, ntype=0, params=_FakeKernelNodeParams(0xAAA1, block=(128, 1, 1))),
            ]
        })
        drv.fail_exec_on_call = 2
        drv.fail_undo_get_node = 1
        guard, journal, witness = GG.GraphReplayGuard(), J.Journal(), W.Witness()
        journal.mark("t_poison")
        rep = R1.Recapture(guard=guard).run(
            runner, "t_poison", journal, witness, jit_snapshot=snap,
            pointer_swap_driver=drv, pointer_swap_compiler=lambda _r: _FakeCompiledKernel(0xBBB2),
        )
        self.assertFalse(rep["ok"])
        self.assertTrue(rep.get("poisoned"))
        self.assertTrue(journal.poisoned)
        self.assertEqual(guard.pool_epoch_for("DECODE"), 1)

    def test_graph_replay_guard_aba_free_epochs_and_input_sig(self):
        guard = GG.GraphReplayGuard()
        k4 = GG.graph_key("DECODE", _ShapeKey(4, 4))
        ku = GG.graph_key("DECODE", _UnhashableDesc(4, 4, flags=[1]))
        self.assertIsInstance(ku[1], tuple)
        kp = GG.graph_key("PREFILL", 8)
        sig1 = GG.input_signature(_FakeTensor((4, 16), "float16", 0x1000))
        sig2 = GG.input_signature(_FakeTensor((4, 16), "float16", 0x2000))
        guard.stamp(k4, sig1)
        guard.stamp(kp)
        guard.check_before_replay(k4, sig1)

        # Input sig drift raises StaleGraphReplayError
        with self.assertRaises(GG.StaleGraphReplayError) as ctx:
            guard.check_before_replay(k4, sig2)
        self.assertEqual(ctx.exception.reason, "input_sig_mismatch")

        # ABA prevention: epoch 0 -> bump (1) -> restore (0) -> bump (2, NOT 1!)
        e1 = guard.bump_code_epoch("commit1")
        self.assertEqual(e1, 1)
        guard.stamp(k4, sig1)  # stamped at epoch 1
        self.assertEqual(guard.restore_code_epoch(0, "undo1"), 0)
        e2 = guard.bump_code_epoch("commit2")
        self.assertEqual(e2, 2)
        with self.assertRaises(GG.StaleGraphReplayError) as ctx2:
            guard.check_before_replay(k4, sig1)
        self.assertEqual(ctx2.exception.reason, "epoch_mismatch")
        self.assertEqual(ctx2.exception.expected_epoch, (2, 0))
        self.assertEqual(ctx2.exception.actual_epoch, (1, 0))

        # Per-mode pool_epoch isolates DECODE from PREFILL
        guard.stamp(k4, sig1)
        guard.stamp(kp)
        guard.bump_pool_epoch("decode_reset", modes=("DECODE",))
        guard.check_before_replay(kp)  # PREFILL remains valid
        with self.assertRaises(GG.StaleGraphReplayError):
            guard.check_before_replay(k4, sig1)

    def test_agent_integration_process_and_weight_guards_and_tier_a_rpc(self):
        with tempfile.TemporaryDirectory() as td:
            mod_path = Path(td) / "toy_mod.py"
            mod_path.write_text("def fn():\n    return 1\n", encoding="utf-8")
            mod = types.ModuleType("sglang.srt.layers.toy_mod")
            mod.__file__ = str(mod_path)
            exec(compile(mod_path.read_text(encoding="utf-8"), str(mod_path), "exec", dont_inherit=True), mod.__dict__)
            sys.modules["sglang.srt.layers.toy_mod"] = mod
            try:
                old_k = _FakeCompiledKernel(0xAAA1, shared=1024, num_warps=4, warp_size=32)
                jit_mod = _FakeJitModule()
                jf, _ = _make_jit_snapshot(jit_mod, old_k)
                gmap = {4: _FakeCUDAGraphObj(104, 204)}
                gr = _FakeDecodeGraphRunner(gmap, capture_bs=[4], has_capture_attr=True)
                drv = _FakeCudaDriver({104: [SimpleNamespace(node_id=1, ntype=0, params=_FakeKernelNodeParams(0xAAA1, block=(128, 1, 1)))]})
                model = _FakeModule(0xCAFE)
                sched = SimpleNamespace(
                    tp_rank=0, flush_cache=lambda: True,
                    tp_worker=SimpleNamespace(model_runner=SimpleNamespace(
                        tp_rank=0, random_seed=0, model=model, decode_cuda_graph_runner=gr,
                    )),
                )
                lp = agent.participant(sched)
                self.assertIsNotNone(lp.state_guard)
                self.assertIsNotNone(lp.weight_guard)
                self.assertEqual(agent.rpc(sched, "ping")["ok"], True)

                # ProcessStateGuard detects sys.path mutation on commit and poisons session
                prep_bad_p = agent.rpc(sched, "prepare", {"modules": {"sglang.srt.layers.toy_mod": {"source": "def fn():\n    return 2\n"}}})
                self.assertTrue(prep_bad_p["ok"], prep_bad_p)
                sys.path.append("/tmp/bogus_rsibox_dir")
                try:
                    com_bad_p = agent.rpc(sched, "commit", {"txn": prep_bad_p["txn"]})
                    self.assertFalse(com_bad_p["ok"])
                    self.assertTrue(lp.at_base()["poisoned"])
                    self.assertTrue(any(f.get("check") == "process_state_drifted" for f in com_bad_p.get("findings", ())))
                finally:
                    sys.path[:] = [p for p in sys.path if p != "/tmp/bogus_rsibox_dir"]

                # WeightIntegrityGuard detects weight data_ptr mutation on commit and poisons session
                _reset_agent_state()
                lp_w = agent.participant(sched)
                prep_bad_w = agent.rpc(sched, "prepare", {"modules": {"sglang.srt.layers.toy_mod": {"source": "def fn():\n    return 2\n"}}})
                self.assertTrue(prep_bad_w["ok"], prep_bad_w)
                model._w._ptr = 0xDEAD
                com_bad_w = agent.rpc(sched, "commit", {"txn": prep_bad_w["txn"]})
                self.assertFalse(com_bad_w["ok"])
                self.assertTrue(lp_w.at_base()["poisoned"])
                self.assertTrue(any(f.get("check") == "weight_layout_changed" for f in com_bad_w.get("findings", ())))

                # Reset agent for clean end-to-end Tier-A prepare/commit/recapture/undo via agent.rpc
                _reset_agent_state()
                model._w._ptr = 0xCAFE
                agent._STATE["pointer_swap_driver"] = drv
                agent._STATE["pointer_swap_compiler"] = lambda _r: _FakeCompiledKernel(0xBBB2)
                lp2 = agent.participant(sched)

                # Attach fake JIT swap spec on staged item before commit
                prep = agent.rpc(sched, "prepare", {"modules": {"sglang.srt.layers.toy_mod": {"source": "def fn():\n    return 3\n"}}})
                self.assertTrue(prep["ok"], prep)
                staged_list, _, _ = lp2._staged[prep["txn"]]
                staged_list[0].jits.append((
                    {"jf": jf, "q": "toy_kernel", "text": {"src": "def _fn(x):\n    return x + 2\n", "raw_src": ["def _fn(x):\n", "    return x + 2\n"], "start": 1, "def_line": 1}, "affected": [jf], "tuners": [], "callers": []},
                    "jit.toy",
                ))
                self.assertEqual(PS.snapshot_triton_commit(staged_list, [])["reason"], "mixed_non_triton_python_edit")
                staged_list[0].swaps.clear()
                com = agent.rpc(sched, "commit", {"txn": prep["txn"]})
                self.assertTrue(com["ok"], com)
                self.assertEqual(agent._STATE["graph_guard"].code_epoch, 1)

                # Graph replay before recapture fails closed with StaleGraphReplayError
                with self.assertRaises(GG.StaleGraphReplayError):
                    gr.replay(4)

                # Tier-A recapture updates graph node pointer & stamps guard
                rec_rep = agent.rpc(sched, "recapture", {"txn": prep["txn"]})
                self.assertTrue(rec_rep["ok"], rec_rep)
                self.assertEqual(rec_rep["tier"], "A")
                self.assertEqual(drv.exec_params[(204, 1)], 0xBBB2)
                self.assertEqual(gr.replay(4), "replayed:4")

                # Undo restores node pointer and code_epoch=0
                undo_rep = agent.rpc(sched, "undo", {"txn": prep["txn"]})
                self.assertTrue(undo_rep["ok"], undo_rep)
                self.assertEqual(drv.exec_params[(204, 1)], 0xAAA1)
                self.assertEqual(agent._STATE["graph_guard"].code_epoch, 0)
                self.assertEqual(gr.replay(4), "replayed:4")
            finally:
                sys.modules.pop("sglang.srt.layers.toy_mod", None)

    def test_driver_shim_null_func_eager_runner_breakable_segments_and_scheduler_entry(self):
        # 1. _DriverShim.cuFuncGetName(None / 0) and _scan_matching_nodes with NULL func=None node
        shim = PS._DriverShim(SimpleNamespace(cuFuncGetName=lambda *_a: 0), is_hip=False)
        shim._cdll = True
        self.assertEqual(shim.cuFuncGetName(None), (1, None))
        self.assertEqual(shim.cuFuncGetName(0), (1, None))

        drv = _FakeCudaDriver({
            104: [
                SimpleNamespace(node_id=1, ntype=0, params=_FakeKernelNodeParams(None, block=(128, 1, 1))),
                SimpleNamespace(node_id=2, ntype=0, params=_FakeKernelNodeParams(0xAAA1, block=(128, 1, 1))),
            ]
        })
        orig_get_name = drv.cuFuncGetName
        called_names = []
        drv.cuFuncGetName = lambda fh: (called_names.append(fh), orig_get_name(fh))[1]
        matched, err = PS._scan_matching_nodes(
            drv, [{"raw_graph_handle": 104, "raw_exec_handle": 204, "guard_keys": [("DECODE", 4)]}],
            {0xAAA1: {"old_kernel": _FakeCompiledKernel(0xAAA1)}}, {"toy_kernel"},
        )
        self.assertIsNone(err)
        self.assertEqual(len(matched), 1)
        self.assertEqual(called_names, [])  # NULL func=None skipped cleanly without calling cuFuncGetName

        # 2. EagerRunner (no .graphs / .backend._graphs) returns clean skip in Recapture.run
        eager_rep = R1.Recapture().run(SimpleNamespace(), "t_eager", J.Journal(), W.Witness())
        self.assertTrue(eager_rep["ok"])
        self.assertIn("no decode graphs", eager_rep.get("skipped", ""))

        # 3. BreakableCUDAGraph._segments recognized in has_cuda_graphs & extract_graphs
        seg = _FakeCUDAGraphObj(501, 601)
        breakable = SimpleNamespace(_segments=[seg])
        self.assertEqual(PS.extract_graphs(breakable), [seg])
        self.assertTrue(GG.has_cuda_graphs(SimpleNamespace(graphs={4: breakable})))

        # 4. run_scheduler_entry enables keep_graph after scheduler import and BEFORE real_entry runs
        prev_torch = sys.modules.get("torch")

        class _FakeSched:
            def __init__(self, *_a, **_k):
                pass

        class _FakeCUDAGraphCls:
            def __init__(self, keep_graph: bool = False):
                self.keep_graph = keep_graph

            def capture_end(self):
                return None

            def raw_cuda_graph(self):
                return 1

            def raw_cuda_graph_exec(self):
                return 0

            def instantiate(self):
                return None

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = SimpleNamespace(CUDAGraph=_FakeCUDAGraphCls)

        class _LoaderSchedMod(types.ModuleType):
            @property
            def Scheduler(self):
                sys.modules["torch"] = fake_torch
                return _FakeSched

        sys.modules["fake_sglang_sched_mod"] = _LoaderSchedMod("fake_sglang_sched_mod")
        seen_kg = []
        try:
            PS.disable_keep_graph()
            self.assertFalse(PS.is_keep_graph_enabled())
            res = agent.run_scheduler_entry(
                "/tmp/unused.sock", "fake_sglang_sched_mod",
                lambda: (seen_kg.append(PS.is_keep_graph_enabled()), "ok")[1],
            )
            self.assertEqual(res, "ok")
            self.assertEqual(seen_kg, [True])
            self.assertTrue(_FakeCUDAGraphCls().keep_graph)
        finally:
            PS.disable_keep_graph()
            sys.modules.pop("fake_sglang_sched_mod", None)
            if prev_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = prev_torch


if __name__ == "__main__":
    unittest.main()
