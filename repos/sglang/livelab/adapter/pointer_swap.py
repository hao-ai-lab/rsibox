"""Tier-A surgical in-place CUDA/HIP graph kernel-node pointer swapping for SGLang."""
import contextlib, ctypes, sys, threading, time
from typing import Any
from kernel import jit as kernel_jit, witness as kernel_witness
from .graph_guard import bs_of_key, graph_key, runner_dicts

_KEEP_LOCK, _PIN_LOCK = threading.Lock(), threading.Lock()
_KG_STATE: dict[str, Any] = {"enabled": False, "cls": None, "saved": ()}
_PINNED: dict[tuple[int, int], list[Any]] = {}
_HIP_SYMS = ("hipGraphGetNodes", "hipGraphNodeGetType", "hipGraphKernelNodeGetParams", "hipGraphKernelNodeSetParams", "hipGraphExecKernelNodeSetParams")
_CUDA_SYMS = ("cuGraphGetNodes", "cuGraphNodeGetType", "cuGraphKernelNodeGetParams", "cuGraphKernelNodeSetParams", "cuGraphExecKernelNodeSetParams")
_SAFE_NODES = ("CU_GRAPH_NODE_TYPE_MEMCPY", "CU_GRAPH_NODE_TYPE_MEMSET", "CU_GRAPH_NODE_TYPE_EMPTY", "CU_GRAPH_NODE_TYPE_EVENT_RECORD", "CU_GRAPH_NODE_TYPE_WAIT_EVENT", "CU_GRAPH_NODE_TYPE_MEM_ALLOC", "CU_GRAPH_NODE_TYPE_MEM_FREE", "CU_GRAPH_NODE_TYPE_HOST", "CU_GRAPH_NODE_TYPE_BATCH_MEM_OP", "CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL", "CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT")
class _DriverPatchError(RuntimeError): pass
class _FallbackSignal(Exception): pass
def _fail(reason: str, **extra) -> dict[str, Any]: return {"applied": False, "fallback_reason": reason, **extra}
def _rc(r: Any): return r[0] if isinstance(r, tuple) else r
def _safe_int(v: Any) -> int:
    try: return int(v) if v is not None else 0
    except (TypeError, ValueError): return 0
def _safe_handle(g: Any, attr: str) -> int:
    try: return _safe_int(fn()) if callable(fn := getattr(g, attr, None)) else 0
    except RuntimeError: return 0
def _freeze_val(v: Any) -> Any: return tuple(_freeze_val(i) for i in v) if isinstance(v, list) else {k: _freeze_val(x) for k, x in v.items()} if isinstance(v, dict) else v
def _cuda_dev_ctx(dev: Any):
    cm = getattr(sys.modules.get("torch"), "cuda", None); dc, ii = getattr(cm, "device", None), getattr(cm, "is_initialized", None)
    return dc(dev) if callable(dc) and not (callable(ii) and not ii()) and dev is not None and not isinstance(dev, bool) and not (isinstance(dev, int) and dev < 0) else contextlib.nullcontext()
def runner_sync(runner: Any) -> None:
    """Synchronize the SGLang graph runner's device without importing `torch`."""
    for fn in (getattr(runner, "sync", None), getattr(getattr(runner, "device_module", None), "synchronize", None)):
        if callable(fn): return fn()
    if callable(getattr((cuda := getattr(sys.modules.get("torch"), "cuda", None)), "is_initialized", None)) and cuda.is_initialized(): cuda.synchronize()
def _is_cg(c: Any) -> bool: return c is not None and callable(getattr(c, "raw_cuda_graph", None)) and callable(getattr(c, "raw_cuda_graph_exec", None))
def extract_graphs(entry_obj: Any) -> list[Any]:
    """Extract all `CUDAGraph` handle objects from an SGLang graph entry or wrapper."""
    if entry_obj is None: return []
    if _is_cg(entry_obj): return [entry_obj]
    roots = [entry_obj, getattr(entry_obj, "cudagraph", None), getattr(entry_obj, "graph", None)] + (list(entry_obj) if isinstance(entry_obj, (list, tuple)) else [])
    cands = list(roots) + [s for r in roots if isinstance(getattr(r, "_segments", None), list) for s in r._segments]
    if (cap := getattr(entry_obj, "capture", None)) is not None: cands.extend(i for seg in (getattr(cap, "segments", None) or ()) for i in (getattr(seg, "__self__", None), seg))
    return list({id(g): g for g in cands if _is_cg(g)}.values())
def pin_graph_kernels(handle_pairs, kernels: list[Any]) -> None:
    """Pin compiled kernel objects against GC while their `CUfunction`s live in graph execs."""
    with _PIN_LOCK:
        for pair in handle_pairs: b = _PINNED.setdefault(pair, []); seen = {id(i) for i in b}; b.extend(k for k in kernels if id(k) not in seen)
def release_graph_kernels(entry_obj: Any) -> int:
    """Release pinned `CUmodule` holders associated with a graph entry being reset."""
    gs = extract_graphs(entry_obj); rg, re_ = {_safe_handle(g, "raw_cuda_graph") for g in gs} - {0}, {_safe_handle(g, "raw_cuda_graph_exec") for g in gs} - {0}
    if not rg and not re_: return 0
    with _PIN_LOCK: return sum(1 for p in [k for k in _PINNED if k[0] in rg or k[1] in re_] if _PINNED.pop(p, None) is not None)
def _restore_kg_unlocked() -> None:
    if (cls := _KG_STATE["cls"]) is not None:
        for attr, own, orig in _KG_STATE["saved"]: (setattr(cls, attr, orig) if own else (delattr(cls, attr) if attr in cls.__dict__ else None))
    _KG_STATE.update(enabled=False, cls=None, saved=())
def enable_keep_graph(cuda_graph_cls: Any = None) -> bool:
    """Idempotently default `torch.cuda.CUDAGraph(keep_graph=True)` and auto-instantiate."""
    if cuda_graph_cls is None: cuda_graph_cls = getattr(getattr(sys.modules.get("torch"), "cuda", None), "CUDAGraph", None)
    if cuda_graph_cls is None or any(not hasattr(cuda_graph_cls, a) for a in ("raw_cuda_graph", "instantiate", "capture_end")): return False
    with _KEEP_LOCK:
        if _KG_STATE["enabled"] and _KG_STATE["cls"] is cuda_graph_cls: return True
        if _KG_STATE["enabled"]: _restore_kg_unlocked()
        rn, re_, ri = cuda_graph_cls.__new__, cuda_graph_cls.capture_end, (None if cuda_graph_cls.__init__ is object.__init__ else cuda_graph_cls.__init__)
        saved = tuple((a, a in cuda_graph_cls.__dict__, o) for a, o in (("__new__", rn), ("__init__", ri), ("capture_end", re_)) if o is not None)
        def pnew(cls, *a, **k):
            auto = not a and "keep_graph" not in k; inst = rn(cls) if rn is object.__new__ else rn(cls, *a, **({**k, "keep_graph": True} if auto else k))
            if auto:
                with contextlib.suppress(AttributeError): inst._rsibox_auto_keep_graph = True
            return inst
        def pinit(self, *a, **k): return ri(self, *a, **({**k, "keep_graph": True} if getattr(self, "_rsibox_auto_keep_graph", False) and not a and "keep_graph" not in k else k))
        def pend(self, *a, **k):
            res = re_(self, *a, **k)
            if getattr(self, "_rsibox_auto_keep_graph", False) and not (getattr(self, "_has_graph_exec", None) if getattr(self, "_has_graph_exec", None) is not None else _safe_handle(self, "raw_cuda_graph_exec") != 0) and _safe_handle(self, "raw_cuda_graph") != 0: self.instantiate()
            return res
        pnew.__wrapped__, pend.__wrapped__ = rn, re_; cuda_graph_cls.__new__, cuda_graph_cls.capture_end = pnew, pend
        if ri is not None: pinit.__wrapped__ = ri; cuda_graph_cls.__init__ = pinit
        _KG_STATE.update(enabled=True, cls=cuda_graph_cls, saved=saved); return True
def disable_keep_graph() -> bool:
    with _KEEP_LOCK: return False if (not _KG_STATE["enabled"] or _KG_STATE["cls"] is None) else (_restore_kg_unlocked() is None)
def is_keep_graph_enabled() -> bool:
    with _KEEP_LOCK: return bool(_KG_STATE["enabled"])
class _CudaParams(ctypes.Structure): _fields_ = [("func", ctypes.c_void_p), ("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint), ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint), ("sharedMemBytes", ctypes.c_uint), ("kernelParams", ctypes.c_void_p), ("extra", ctypes.c_void_p)]
class _HipParams(ctypes.Structure): _fields_ = [("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint), ("extra", ctypes.c_void_p), ("func", ctypes.c_void_p), ("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint), ("kernelParams", ctypes.c_void_p), ("sharedMemBytes", ctypes.c_uint)]
class _DrvResult: CUDA_SUCCESS, HIP_ERROR_NOT_SUPPORTED = 0, 801
class _DrvNodeType: CU_GRAPH_NODE_TYPE_KERNEL, CU_GRAPH_NODE_TYPE_MEMCPY, CU_GRAPH_NODE_TYPE_MEMSET, CU_GRAPH_NODE_TYPE_HOST, CU_GRAPH_NODE_TYPE_GRAPH, CU_GRAPH_NODE_TYPE_EMPTY, CU_GRAPH_NODE_TYPE_WAIT_EVENT, CU_GRAPH_NODE_TYPE_EVENT_RECORD, CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL, CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT, CU_GRAPH_NODE_TYPE_MEM_ALLOC, CU_GRAPH_NODE_TYPE_MEM_FREE, CU_GRAPH_NODE_TYPE_BATCH_MEM_OP = range(13)
class _DriverShim:
    """Uniform wrapper over `libcuda.so` / `libamdhip64.so` CDLL or Python HIP test doubles."""
    CUresult, CUgraphNodeType, CUgraph, CUgraphExec, CUfunction = _DrvResult, _DrvNodeType, staticmethod(int), staticmethod(int), staticmethod(int)
    def __init__(self, lib: Any, *, is_hip: bool = False): self._lib, self._is_hip, self._cdll, self._pcls, self._pfx = lib, is_hip, isinstance(lib, ctypes.CDLL), (_HipParams if is_hip else _CudaParams), ("hip" if is_hip else "cu")
    def _fn(self, s: str): return getattr(self._lib, f"{self._pfx}{s}")
    def cuGraphGetNodes(self, gh: int, n: int = 0):
        if not self._cdll: return self._fn("GraphGetNodes")(gh, n)
        cnt, arr = ctypes.c_size_t(n), (None if n == 0 else (ctypes.c_void_p * n)())
        return (self._fn("GraphGetNodes")(ctypes.c_void_p(int(gh)), arr, ctypes.byref(cnt)), None if arr is None else [int(arr[i]) for i in range(int(cnt.value))], int(cnt.value))
    def cuGraphNodeGetType(self, node: Any): return self._fn("GraphNodeGetType")(node) if not self._cdll else (self._fn("GraphNodeGetType")(ctypes.c_void_p(int(node)), ctypes.byref(nt := ctypes.c_int())), int(nt.value))
    def cuGraphKernelNodeGetParams(self, node: Any): return self._fn("GraphKernelNodeGetParams")(node) if not self._cdll else (self._fn("GraphKernelNodeGetParams")(ctypes.c_void_p(int(node)), ctypes.byref(p := self._pcls())), p)
    def cuGraphKernelNodeSetParams(self, node: Any, p: Any): return self._fn("GraphKernelNodeSetParams")(node, p) if not self._cdll else (self._fn("GraphKernelNodeSetParams")(ctypes.c_void_p(int(node)), ctypes.byref(p)),)
    def cuGraphExecKernelNodeSetParams(self, eh: int, node: Any, p: Any): return self._fn("GraphExecKernelNodeSetParams")(eh, node, p) if not self._cdll else (self._fn("GraphExecKernelNodeSetParams")(ctypes.c_void_p(int(eh)), ctypes.c_void_p(int(node)), ctypes.byref(p)),)
    def cuFuncGetName(self, fh: Any): return (1, None) if (self._is_hip or not self._cdll or not hasattr(self._lib, "cuFuncGetName") or _safe_int(fh) == 0) else (self._lib.cuFuncGetName(ctypes.byref(np_ := ctypes.c_char_p()), ctypes.c_void_p(_safe_int(fh))), np_.value)
def detect_backend(torch_mod: Any = None) -> str:
    """Return `'hip'` on ROCm/HIP builds and `'cuda'` otherwise (no `torch` import)."""
    return "hip" if getattr(getattr(sys.modules.get("torch") if torch_mod is None else torch_mod, "version", None), "hip", None) is not None else "cuda"
def _load_cdll(names: tuple[str, ...]) -> Any | None:
    for n in names:
        with contextlib.suppress(OSError): return ctypes.CDLL(n)
    return None
def _resolve_driver(driver: Any = None, torch_mod: Any = None) -> tuple[Any | None, str | None, str]:
    backend = detect_backend(torch_mod)
    if backend == "hip":
        if driver is None and (driver := _load_cdll(("libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5"))) is None: return None, "hip_pointer_swap_unsupported", backend
        if getattr(driver, "supports_pointer_swap", True) is False: return None, "hip_pointer_swap_unsupported", backend
        if all(hasattr(driver, a) for a in ("CUresult", "cuGraphExecKernelNodeSetParams")): return driver, None, backend
        return (_DriverShim(driver, is_hip=True), None, backend) if all(getattr(driver, s, None) is not None for s in _HIP_SYMS) else (None, "hip_pointer_swap_unsupported", backend)
    if driver is not None:
        if all(hasattr(driver, a) for a in ("CUresult", "cuGraphExecKernelNodeSetParams")): return driver, None, backend
        return (_DriverShim(driver), None, backend) if isinstance(driver, ctypes.CDLL) and hasattr(driver, "cuGraphExecKernelNodeSetParams") else (None, "cuda_driver_unavailable", backend)
    try: from cuda.bindings import driver as cd; return cd, None, backend
    except ImportError:
        lib = _load_cdll(("libcuda.so.1", "libcuda.so"))
        return (_DriverShim(lib), None, backend) if lib is not None and all(hasattr(lib, s) for s in _CUDA_SYMS) else (None, "cuda_driver_unavailable", backend)
def snapshot_triton_commit(staged_list: list[Any], cells: list[Any]) -> dict[str, Any]:
    """Snapshot loaded Triton specializations before `JIT.apply` clears `device_caches`."""
    all_jits = [(pd, wk) for item in staged_list for pd, wk in item.jits]; jf_ids = {id(pd["jf"].fn) for pd, _ in all_jits}
    if err := next((r for c, r in ((bool(cells), "has_repair_cells"), (not staged_list, "no_staged_modules"), (any(it.adds or it.pending_adds or it.removes or it.imports or getattr(it, "jit_adds", ()) for it in staged_list), "has_structural_python_edits"), (not all_jits, "not_triton_jit_edit"), (any(id(sw[0]) not in jf_ids for it in staged_list for sw in it.swaps), "mixed_non_triton_python_edit")) if c), None): return {"eligible": False, "reason": err}
    by_func, names, summaries = {}, set(), [(kernel_jit.label(pd["jf"]), wk) for pd, wk in all_jits]
    for pd, wk in all_jits:
        for ajit in pd["affected"]:
            kl, wp = kernel_jit.label(ajit), (wk, kernel_witness.launch_key(wk, kernel_jit.label(ajit)))
            if pn := getattr(getattr(ajit, "fn", None), "__name__", None): names.add(str(pn))
            for dev_id, ce in list((getattr(ajit, "device_caches", None) or {}).items()):
                for ck, ckern in list((ce[0] if ce and isinstance(ce[0], dict) else {}).items()):
                    if mn := getattr(getattr(ckern, "metadata", None), "name", None): names.add(str(mn))
                    if (of := _safe_int(getattr(ckern, "function", None))) == 0: continue
                    if (ex := by_func.get(of)) is None: by_func[of] = {"jit_fn": ajit, "kernel_label": kl, "device_id": dev_id, "cache_key": ck, "old_kernel": ckern, "old_func_int": of, "cache_tuple": tuple(ce[2:]), "witness_pairs": [wp]}
                    elif wp not in ex["witness_pairs"]: ex["witness_pairs"].append(wp)
    return {"eligible": True, "entries_by_func": by_func, "affected_kernel_names": sorted(names), "jits": summaries}
def check_abi_compatible(old_kernel: Any, new_kernel: Any) -> tuple[bool, str | None]:
    """Fail-closed ABI and launch-config compatibility check between old and new binaries."""
    osrc, nsrc, ometa, nmeta = getattr(old_kernel, "src", None), getattr(new_kernel, "src", None), getattr(old_kernel, "metadata", None), getattr(new_kernel, "metadata", None)
    if early := next((r for c, r in ((_safe_int(getattr(new_kernel, "function", None)) == 0, "new_kernel_function_null"), (osrc is None or nsrc is None, "missing_src"), (ometa is None or nmeta is None, "missing_metadata"), (ometa is not None and nmeta is not None and getattr(nmeta, "shared", None) is None, "missing_shared_metadata")) if c), None): return False, early
    for a, r in (("signature", "signature_mismatch"), ("constants", "constants_mismatch"), ("attrs", "attrs_mismatch")):
        if getattr(osrc, a, None) != getattr(nsrc, a, None): return False, r
    og, ng, os_, ns_ = _safe_int(getattr(ometa, "global_scratch_size", 0)), _safe_int(getattr(nmeta, "global_scratch_size", 0)), _safe_int(getattr(ometa, "shared", 0)), int(nmeta.shared)
    bx, mt = (_safe_int(getattr(nmeta, "warp_size", 32)) or 32) * (_safe_int(getattr(nmeta, "num_warps", 4)) or 4), getattr(new_kernel, "n_max_threads", None)
    if merr := next((r for c, r in ((ng != og, f"global_scratch_size_changed:{og}->{ng}"), (ng > 0 and _safe_int(getattr(nmeta, "global_scratch_align", 1)) > _safe_int(getattr(ometa, "global_scratch_align", 1)), "global_scratch_align_grew"), (_safe_int(getattr(ometa, "profile_scratch_size", 0)) != 0 or _safe_int(getattr(nmeta, "profile_scratch_size", 0)) != 0, "profile_scratch_nonzero"), ((_safe_int(getattr(ometa, "num_ctas", 1)) or 1) != 1 or (_safe_int(getattr(nmeta, "num_ctas", 1)) or 1) != 1, "multi_cta_unsupported"), ((os_ <= 228 * 1024) != (ns_ <= 228 * 1024), f"shared_mem_tier_changed:{os_}->{ns_}"), (bx <= 0, f"invalid_block_dim_x:{bx}"), (mt is not None and bx > int(mt), f"block_dim_exceeds_max_threads:{bx}>{mt}")) if c), None): return False, merr
    for a, cast, df, r in (("launch_cooperative_grid", bool, False, "launch_cooperative_grid_changed"), ("launch_pdl", bool, False, "launch_pdl_changed"), ("tensordesc_meta", lambda v: tuple(v or ()), (), "tensordesc_meta_changed"), ("tmem_size", _safe_int, 0, "tmem_size_changed"), ("instrumentation_mode", lambda v: str(v or ""), "", "instrumentation_mode_changed"), ("cluster_dims", lambda v: tuple(v or ()), (), "cluster_dims_changed"), ("maxnreg", lambda v: v, None, "maxnreg_changed")):
        if cast(getattr(ometa, a, df)) != cast(getattr(nmeta, a, df)): return False, r
    return True, None
def _insert_device_cache(rec: dict[str, Any], nk: Any):
    jf, dev, ck = rec["jit_fn"], rec["device_id"], rec["cache_key"]; dcs, created = jf.device_caches, dev not in jf.device_caches
    ce = dcs[dev] if (not created or getattr(dcs, "default_factory", None) is not None) else dcs.setdefault(dev, ({}, {}) + tuple(rec.get("cache_tuple") or ()))
    had_prev, prev = ck in ce[0], ce[0].get(ck); ce[0][ck] = nk; return (jf, dev, ck, had_prev, prev, created)
def _restore_cache_entries(saved: list[tuple[Any, Any, Any, bool, Any, bool]]) -> None:
    for jf, dev, ck, had_prev, prev, created in reversed(saved):
        if (ce := getattr(jf, "device_caches", {}).get(dev)) and isinstance(ce[0], dict):
            (ce[0].__setitem__(ck, prev) if had_prev else ce[0].pop(ck, None))
            if created and not ce[0]: jf.device_caches.pop(dev, None)
def recompile_specialization(record: dict[str, Any], *, insert_cache: bool = True) -> Any:
    """Compile one matched Triton specialization directly from its ASTSource and metadata."""
    jf, ok_ = record["jit_fn"], record["old_kernel"]; os_, om = ok_.src, ok_.metadata
    if (ast_cls := getattr(jf, "ASTSource", None)) is None: from triton.compiler import ASTSource as ast_cls
    if (compile_fn := getattr(jf, "compile", None)) is None: from triton.compiler import compile as compile_fn
    with _cuda_dev_ctx(record["device_id"]):
        nk = compile_fn(ast_cls(jf, os_.signature, constexprs=os_.constants, attrs=os_.attrs), target=getattr(om, "target", None), options=_freeze_val(om._asdict() if hasattr(om, "_asdict") else dict(vars(om))))
        if callable(getattr(nk, "_init_handles", None)): nk._init_handles()
    if insert_cache: _insert_device_cache(record, nk)
    return nk
def _partition_runner_entries(runner: Any, sizes: Any):
    if (dicts := runner_dicts(runner)) is None or not dicts[0]: return None, None, None, "no_captured_graphs"
    want, graph_infos, by_h, chosen_gks, left_keys = (None if sizes is None else {int(s) for s in sizes}), [], {}, set(), []
    for ek, eobj in dicts[0].items():
        if want is not None and (bs := bs_of_key(ek)) not in want: left_keys.append((ek, bs)); continue
        gk = graph_key("DECODE", ek); chosen_gks.add(gk)
        if not (extracted := extract_graphs(eobj)): return None, None, None, "keep_graph_unavailable"
        for g in extracted:
            if (rg := _safe_handle(g, "raw_cuda_graph")) == 0 or (re_ := _safe_handle(g, "raw_cuda_graph_exec")) == 0: return None, None, None, "keep_graph_unavailable"
            if (ex := by_h.get((rg, re_))) is None: by_h[(rg, re_)] = info = {"raw_graph_handle": rg, "raw_exec_handle": re_, "guard_keys": [gk]}; graph_infos.append(info)
            elif gk not in ex["guard_keys"]: ex["guard_keys"].append(gk)
    return (graph_infos, chosen_gks, left_keys, None) if graph_infos else (None, None, None, "no_captured_graphs")
def _restore_node_params(driver: Any, patched: dict[str, Any], *, strict: bool = False) -> bool:
    ok_code, node, eh = driver.CUresult.CUDA_SUCCESS, patched["node"], patched["exec_handle"]; st, p = driver.cuGraphKernelNodeGetParams(node)
    def _fail_or_false(msg: str) -> bool:
        if strict: raise _DriverPatchError(msg)
        return False
    if st != ok_code: return _fail_or_false(f"undo cuGraphKernelNodeGetParams failed: {st}")
    p.func, p.sharedMemBytes, (p.blockDimX, p.blockDimY, p.blockDimZ), (p.gridDimX, p.gridDimY, p.gridDimZ) = driver.CUfunction(patched["old_func_int"]), patched["old_shared_mem"], patched["old_block"], patched["old_grid"]
    for cname, cfn in (("cuGraphExecKernelNodeSetParams", lambda: driver.cuGraphExecKernelNodeSetParams(eh, node, p)), ("cuGraphKernelNodeSetParams", lambda: driver.cuGraphKernelNodeSetParams(node, p)))[0 if eh is not None else 1:]:
        if (s := _rc(cfn())) != ok_code: return _fail_or_false(f"undo {cname} failed: {s}")
    return True
def _scan_matching_nodes(driver: Any, graph_infos: list[dict[str, Any]], entries_by_func: dict[int, dict[str, Any]], affected_names: set[str]):
    ok_code, ktype, child_t = driver.CUresult.CUDA_SUCCESS, driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL, getattr(driver.CUgraphNodeType, "CU_GRAPH_NODE_TYPE_GRAPH", None)
    safe_t, get_name, matched = {v for n in _SAFE_NODES if (v := getattr(driver.CUgraphNodeType, n, None)) is not None}, getattr(driver, "cuFuncGetName", None), []
    def chk(res, lbl: str):
        if res[0] != ok_code: raise _FallbackSignal(f"{lbl}:{res[0]}")
        return res[1:]
    try:
        for gi in graph_infos:
            gh, eh = driver.CUgraph(gi["raw_graph_handle"]), driver.CUgraphExec(gi["raw_exec_handle"]); gi["exec_handle"] = eh
            if not (n_nodes := chk(driver.cuGraphGetNodes(gh, 0), "cuGraphGetNodes_count")[1]): continue
            for node in chk(driver.cuGraphGetNodes(gh, n_nodes), "cuGraphGetNodes_list")[0]:
                if (ntype := chk(driver.cuGraphNodeGetType(node), "cuGraphNodeGetType")[0]) == child_t: raise _FallbackSignal("unsupported_child_graph_node")
                if ntype != ktype:
                    if ntype not in safe_t: raise _FallbackSignal(f"unsupported_node_type:{ntype}")
                    continue
                (params,) = chk(driver.cuGraphKernelNodeGetParams(node), "cuGraphKernelNodeGetParams")
                if (old_f := _safe_int(params.func)) not in entries_by_func:
                    if old_f and affected_names and callable(get_name) and (nr := get_name(params.func))[0] == ok_code and nr[1] and (nr[1].decode("utf-8", errors="replace") if isinstance(nr[1], (bytes, bytearray)) else str(nr[1])) in affected_names: raise _FallbackSignal("unmatched_affected_node")
                    continue
                ob, om = (int(params.blockDimX), int(params.blockDimY), int(params.blockDimZ)), getattr(entries_by_func[old_f]["old_kernel"], "metadata", None)
                mw, mws = getattr(om, "warp_size", None), getattr(om, "num_warps", None)
                if nerr := next((r for c, r in ((_safe_int(getattr(params, "extra", 0)) != 0, "unsupported_kernel_params_extra"), (ob[1:] != (1, 1), f"unsupported_non_1d_block_dim:{ob}"), (mw is not None and mws is not None and ob[0] != int(mw) * int(mws), f"block_dim_metadata_mismatch:{ob[0]}")) if c), None): raise _FallbackSignal(nerr)
                matched.append({"graph_info": gi, "exec_handle": eh, "node": node, "params": params, "old_func_int": old_f, "old_shared_mem": int(params.sharedMemBytes), "old_block": ob, "old_grid": (int(params.gridDimX), int(params.gridDimY), int(params.gridDimZ))})
    except _FallbackSignal as sig: return None, str(sig)
    return (matched, None) if matched else (None, "no_matching_kernel_nodes")
def _apply_node_patches(driver: Any, matched_nodes: list[dict[str, Any]], compiled_by_old: dict[int, Any], backend: str):
    ok_code, patched, revert_ok, hip_unsup = driver.CUresult.CUDA_SUCCESS, [], True, getattr(driver.CUresult, "HIP_ERROR_NOT_SUPPORTED", 801)
    try:
        for m in matched_nodes:
            nk = compiled_by_old[m["old_func_int"]]; nm, p = nk.metadata, m["params"]
            p.func, p.sharedMemBytes, p.blockDimX = driver.CUfunction(int(nk.function)), int(nm.shared), (_safe_int(getattr(nm, "warp_size", 32)) or 32) * (_safe_int(getattr(nm, "num_warps", 4)) or 4)
            if (es := _rc(driver.cuGraphExecKernelNodeSetParams(m["exec_handle"], m["node"], p))) != ok_code:
                if backend == "hip" and int(es) == int(hip_unsup): raise _FallbackSignal("hip_pointer_swap_unsupported")
                raise _DriverPatchError(f"cuGraphExecKernelNodeSetParams:{es}")
            if (ts := _rc(driver.cuGraphKernelNodeSetParams(m["node"], p))) != ok_code:
                gs, op = driver.cuGraphKernelNodeGetParams(m["node"]); rr = driver.cuGraphExecKernelNodeSetParams(m["exec_handle"], m["node"], op) if gs == ok_code else None
                if gs != ok_code or _rc(rr) != ok_code: revert_ok = False
                raise _DriverPatchError(f"cuGraphKernelNodeSetParams:{ts}")
            patched.append(m)
    except (_FallbackSignal, Exception) as err:
        for pr in reversed(patched): revert_ok = _restore_node_params(driver, pr, strict=False) and revert_ok
        return None, (str(err) if isinstance(err, _FallbackSignal) else f"driver_patch_failed: {err}"), not revert_ok
    return patched, None, False
def _rollback_patch_state(driver: Any, runner: Any, guard: Any, rctx: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    try: runner_sync(runner)
    except Exception as exc: errors.append(f"pre_undo_sync: {exc}")
    finally:
        for p in rctx["undo_nodes"]:
            try: _restore_node_params(driver, p, strict=True)
            except Exception as err: errors.append(str(err))
        if (dicts := runner_dicts(runner)) is not None:
            for ek, gv, hb, bv in reversed(rctx["saved_left"]): dicts[0][ek] = gv; (dicts[1].__setitem__(ek, bv) if hb else None)
        if rctx["has_cap"]: runner.capture_bs = list(rctx["old_cap"])
        if rctx["has_max"]: runner.max_bs = rctx["old_max"]
        _restore_cache_entries(rctx["saved_cache"])
        if rctx["reg_wkeys"] and hasattr(guard, "clear_replay_witnesses"): guard.clear_replay_witnesses(rctx["reg_wkeys"], owner=rctx["txn"])
        if rctx.get("unpin_ids"):
            with _PIN_LOCK:
                for p in rctx.get("phandles", ()):
                    if p in _PINNED:
                        _PINNED[p] = [k for k in _PINNED[p] if id(k) not in rctx["unpin_ids"]]
                        if not _PINNED[p]: _PINNED.pop(p, None)
        try: runner_sync(runner)
        except Exception as exc: errors.append(f"post_undo_sync: {exc}")
        if not errors: guard.restore_modes(rctx["pre_pe"], rctx["pre_stamps"]); (guard.restore_replay_witnesses(rctx["pre_rw"], modes=("DECODE",)) if hasattr(guard, "restore_replay_witnesses") else None)
        else: guard.invalidate_modes(("DECODE",)); guard.bump_pool_epoch(f"poison:{rctx['txn']}", modes=("DECODE",))
    return errors
def try_pointer_swap(runner: Any, txn: str, journal: Any, witness: Any, guard: Any, *, sizes: Any = None, jit_snapshot: dict[str, Any] | None = None, driver: Any = None, compiler: Any = None) -> dict[str, Any]:
    """Attempt Tier-A surgical kernel-node pointer swapping; fail closed to R1 on any mismatch."""
    t0 = time.perf_counter()
    if pe := next((r for c, r in ((not jit_snapshot, "no_triton_snapshot"), (bool(jit_snapshot) and not jit_snapshot.get("eligible"), (jit_snapshot or {}).get("reason") or "ineligible_snapshot"), (bool(jit_snapshot) and not (jit_snapshot.get("entries_by_func") or {}), "no_loaded_triton_kernels")) if c), None): return _fail(pe)
    by_func = jit_snapshot["entries_by_func"]; driver, derr, backend = _resolve_driver(driver=driver)
    if derr is not None: return _fail(derr)
    ginfos, chosen_gks, left_keys, cerr = _partition_runner_entries(runner, sizes)
    if cerr is not None: return _fail(cerr)
    matched, serr = _scan_matching_nodes(driver, ginfos, by_func, set(jit_snapshot.get("affected_kernel_names") or ()))
    if serr is not None: return _fail(serr)
    uold, comp, saved_cache, ct0 = list(dict.fromkeys(m["old_func_int"] for m in matched)), {}, [], time.perf_counter()
    for old_f in uold:
        rec = by_func[old_f]
        try: nk = compiler(rec) if compiler is not None else recompile_specialization(rec, insert_cache=False); saved_cache.append(_insert_device_cache(rec, nk))
        except Exception as err: _restore_cache_entries(saved_cache); return _fail(f"compile_failed: {type(err).__name__}: {err}")
        if not (abi := check_abi_compatible(rec["old_kernel"], nk))[0]: _restore_cache_entries(saved_cache); return _fail(f"abi_mismatch: {abi[1]}")
        comp[old_f] = nk
    compile_ms, (pre_pe, pre_stamps), pre_rw = round((time.perf_counter() - ct0) * 1000.0, 3), guard.snapshot_modes(("DECODE",)), (guard.snapshot_replay_witnesses(("DECODE",)) if hasattr(guard, "snapshot_replay_witnesses") else {})
    pt0 = time.perf_counter(); runner_sync(runner); patched, perr, poisoned = _apply_node_patches(driver, matched, comp, backend)
    if perr is not None: _restore_cache_entries(saved_cache); runner_sync(runner); return _fail(perr, poisoned=poisoned)
    runner_sync(runner); patch_ms = round((time.perf_counter() - pt0) * 1000.0, 3); gmap, bmap = runner_dicts(runner)
    rctx: dict[str, Any] = {"txn": txn, "undo_nodes": list(reversed(patched)), "saved_left": [], "saved_cache": saved_cache, "has_cap": hasattr(runner, "capture_bs"), "old_cap": list(getattr(runner, "capture_bs", ()) or ()), "has_max": hasattr(runner, "max_bs"), "old_max": getattr(runner, "max_bs", 0), "reg_wkeys": [], "pre_pe": pre_pe, "pre_stamps": pre_stamps, "pre_rw": pre_rw}
    try:
        for ek, _bs in left_keys:
            if ek in gmap: hb = ek in bmap; rctx["saved_left"].append((ek, gmap.pop(ek), hb, bmap.pop(ek) if hb else None))
        if rctx["has_cap"] and left_keys:
            runner.capture_bs = [b for b in runner.capture_bs if b not in {bs for _, bs in left_keys if bs is not None}]
            if rctx["has_max"]: runner.max_bs = max(runner.capture_bs, default=0)
        wk_by_gk, phandles = {}, set()
        with witness.capture():
            for m in patched:
                gi = m["graph_info"]; phandles.add((gi["raw_graph_handle"], gi["raw_exec_handle"]))
                for wk, lwk in by_func[m["old_func_int"]]["witness_pairs"]: witness.hit(wk); witness.hit(lwk); [wk_by_gk.setdefault(gk, []).extend((wk, lwk)) for gk in gi["guard_keys"]]
        for gk in chosen_gks: guard.stamp(gk)
        for gk, kl in wk_by_gk.items(): guard.register_replay_witness(gk, witness, kl, owner=txn); rctx["reg_wkeys"].append(gk)
        retained = [by_func[f]["old_kernel"] for f in uold] + list(comp.values()); pin_graph_kernels(phandles, retained); rctx["phandles"], rctx["unpin_ids"] = phandles, {id(k) for k in comp.values()}; undo_lock, undo_done = threading.Lock(), [False]
        def undo_pointer_swap() -> None:
            with undo_lock:
                if undo_done[0]: return
                undo_done[0] = True
            if errs := _rollback_patch_state(driver, runner, guard, rctx): raise _DriverPatchError("; ".join(errs))
        undo_pointer_swap.retained_kernels = retained; journal.record_call(undo_pointer_swap, f"Tier-A pointer swap of {txn}")
    except Exception as err: return _fail(f"post_patch_failed: {type(err).__name__}: {err}", poisoned=bool(_rollback_patch_state(driver, runner, guard, rctx)))
    return {"applied": True, "restore": undo_pointer_swap, "report": {"tier": "A", "backend": backend, "patched_nodes": len(patched), "patched_graphs": len(phandles), "compiled_specializations": len(comp), "patch_ms": patch_ms, "compile_ms": compile_ms, "seconds": round(time.perf_counter() - t0, 6), "graphs": len(phandles), "captured": []}}
