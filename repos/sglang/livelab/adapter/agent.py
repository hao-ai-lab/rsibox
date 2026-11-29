"""Scheduler-side agent: one kernel `LocalParticipant` per TP rank, parked via `rsibox_gap`."""
import contextlib, functools, importlib, json, linecache, logging, os, queue, random, sys, threading
from multiprocessing.connection import Client
from adapter import graph_guard as GG, pointer_swap as PS, recapture as R1
from rsibox import harness
from kernel import coordinator as C, findings as F, state_guard as SG

ENV_SGLANG_GMS_NONPAUSEABLE_CG = "RSIBOX_SGLANG_GMS_NONPAUSEABLE_CG"
_GMS_CG_SHIM_LOCK = threading.RLock()
_GMS_CG_SHIM_STATE = {"installed": False, "cls": None, "orig_cuda_graph": None, "orig_pause": None}
_GMS_META_SHIM_STATE = {"installed": False, "cls": None, "orig_create_meta_model": None}
_EAGER_LAYERS = (".srt.layers.sampler", ".srt.layers.logits_processor")

GAP_METHODS = frozenset({"park", "validate", "commit", "undo", "recapture",
                         "recapture_extend", "recapture_extend_drop", "reset", "release_gap"})
_STATE = {"participant": None, "recapture": None, "graph_guard": None, "faults": {}, "hooks": [], "plans": {}, "txn_graph_affect": set(), "txn_pre_epoch": {}, "txn_jit_snapshots": {}, "gap_queue": queue.Queue()}

def _affects_graphs(specs, payload):
    rb = (payload or {}).get("rebuild") or ()
    return "recapture" in rb or "R1" in rb or any(not m.endswith(_EAGER_LAYERS) and (".srt.models." in m or ".srt.layers." in m) for m in (specs or {}))

def _origin(name):
    return getattr(sys.modules.get(name), "__file__", None) or harness.module_file(name)

def _sync_lines(local_p, names):
    for name in names:
        path, src = _origin(name), local_p._live_source(name)
        if path:
            if src is not None: linecache.cache[path] = (len(src), None, src.splitlines(True), path)
            else:
                linecache.cache.pop(path, None)

def _rank(scheduler):
    for obj in (
        scheduler,
        getattr(scheduler, "tp_worker", None),
        getattr(getattr(scheduler, "tp_worker", None), "model_runner", None),
    ):
        if obj is not None and hasattr(obj, "tp_rank"):
            return int(obj.tp_rank)
    for mod_name in ("sglang.srt.runtime_context", "sglang.srt.distributed"):
        mod = sys.modules.get(mod_name)
        for getter_name, attr in (("get_parallel", "tp_rank"), ("get_tensor_model_parallel_rank", None)):
            getter = getattr(mod, getter_name, None)
            if callable(getter):
                try:
                    val = getter()
                    return int(getattr(val, attr) if attr else val)
                except Exception:
                    pass
    return 0

def _is_capturing(scheduler):
    runner, torch_mod = scheduler.tp_worker.model_runner, sys.modules.get("torch")
    if torch_mod is not None and getattr(torch_mod.cuda, "is_initialized", lambda: False)() and torch_mod.cuda.is_current_stream_capturing(): return True
    graph_runner = getattr(runner, "graph_runner", None) or getattr(runner, "decode_cuda_graph_runner", None)
    getter = getattr(sys.modules.get(type(graph_runner).__module__), "get_is_capture_mode", None)
    return bool(callable(getter) and getter())

def _drain_overlap(scheduler):
    if getattr(scheduler, "enable_overlap", False) and getattr(scheduler, "last_batch", None):
        io_name = type(scheduler).__module__.rsplit(".", 1)[0] + ".io_struct"
        io_mod = sys.modules.get(io_name) or __import__(io_name, fromlist=["*"])
        scheduler.pause_generation(io_mod.PauseGenerationReqInput(mode="retract"))
        scheduler.continue_generation(io_mod.ContinueGenerationReqInput())

def _reset_state(scheduler):
    _drain_overlap(scheduler)
    if not scheduler.flush_cache(): raise RuntimeError("flush_cache refused: pending requests remain on scheduler")
    runner = scheduler.tp_worker.model_runner
    pool = (getattr(scheduler, "mamba_pool", None) or getattr(runner, "mamba_pool", None)
            or getattr(getattr(scheduler, "req_to_token_pool", None), "mamba_pool", None))
    if isinstance(getattr(pool, "states", None), list): pool.states[:] = [0] * len(pool.states)
    for attr in ("conv_state", "ssm_state", "temporal_state"):
        buf = getattr(pool, attr, None) if pool is not None else None
        for item in (buf if isinstance(buf, (list, tuple)) else (buf,)):
            if hasattr(item, "zero_"): item.zero_()
    seed = int(getattr(runner, "random_seed", 0) or 0)
    random.seed(seed)
    if hasattr(getattr(runner, "rng", None), "seed"): runner.rng.seed(seed)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        torch_mod.manual_seed(seed)
        if getattr(torch_mod.cuda, "is_initialized", lambda: False)():
            torch_mod.cuda.manual_seed_all(seed)
    return ["radix_cache", "kv_pool", "mamba_pool", "rng"]

def participant(scheduler):
    if _STATE["participant"] is None:
        runner = scheduler.tp_worker.model_runner
        graph_runner = getattr(runner, "graph_runner", None) or getattr(runner, "decode_cuda_graph_runner", None)
        scope = {"scheduler": scheduler, "worker": scheduler.tp_worker, "model_runner": runner}
        resets = {"state": lambda: _reset_state(scheduler), "R3": lambda: _reset_state(scheduler)}
        model = getattr(runner, "model", None)
        _STATE["participant"] = C.LocalParticipant(f"rank{_rank(scheduler)}", scope=scope, resets=resets, capturing=lambda: _is_capturing(scheduler), state_guard=SG.ProcessStateGuard(), weight_guard=SG.WeightIntegrityGuard(model if callable(getattr(model, "named_parameters", None)) else None))
        guard = _STATE["graph_guard"] = _STATE.get("graph_guard") or GG.GraphReplayGuard()
        _STATE["recapture"] = R1.Recapture(guard=guard)
        if "torch" in sys.modules:
            with contextlib.suppress(Exception): PS.enable_keep_graph()
        if graph_runner is not None:
            if GG.has_cuda_graphs(graph_runner): GG.install_replay_guard(graph_runner, guard, capturing_fn=lambda: _is_capturing(scheduler))
            else: GG.stamp_runner(graph_runner, guard)
    return _STATE["participant"]

def rpc(scheduler, method, payload=None):
    local_p, info, rank_id = participant(scheduler), payload or {}, _rank(scheduler)
    guard, runner = _STATE["graph_guard"], scheduler.tp_worker.model_runner
    graph_runner = getattr(runner, "graph_runner", None) or getattr(runner, "decode_cuda_graph_runner", None)
    if method == "ping": return {"ok": True, "rank": rank_id, "pid": os.getpid()}
    if method == "inject":
        from adapter.fixture import faults
        return faults.inject(scheduler, local_p, _STATE, **info)
    if method == "graphs":
        return {"ok": True, "rank": rank_id, "graphs": len(GG.runner_graphs(graph_runner) or {}), "capture_bs": sorted(getattr(graph_runner, "capture_bs", ()) or ()), "guard": guard.stats()}
    if method in ("recapture", "recapture_extend"):
        if _STATE["faults"].pop("fail_recapture", False): return F.not_ok(f"rank{rank_id}: injected failure", [F.finding(
                "rebuild_failed", "injected OOM during graph capture", "every size captured")], rank=rank_id)
        if method == "recapture":
            reply = R1.recapture(_STATE["recapture"], graph_runner, info["txn"], local_p.journal, local_p.witness, sizes=info.get("sizes"), jit_snapshot=_STATE["txn_jit_snapshots"].pop(info["txn"], None), pointer_swap=bool(info.get("pointer_swap", True)), pointer_swap_driver=info.get("pointer_swap_driver") or _STATE.get("pointer_swap_driver"), pointer_swap_compiler=info.get("pointer_swap_compiler") or _STATE.get("pointer_swap_compiler"))
        else:
            reply = _STATE["recapture"].extend(graph_runner, info["txn"], local_p.journal, local_p.witness, sizes=info.get("sizes"), extend_id=info.get("extend_id"))
        return {**reply, "rank": rank_id}
    if method == "recapture_extend_drop": return {**_STATE["recapture"].drop_extend(info["txn"], local_p.journal, info.get("extend_id")), "rank": rank_id}
    if method == "prepare":
        specs = info.get("modules", {})
        for name, spec in specs.items():
            path, src = _origin(name), spec.get("source")
            if path and src is not None: linecache.cache[path] = (len(src), None, src.splitlines(True), path)
        reply = local_p.prepare(payload); txn = reply.get("txn"); _STATE["plans"][txn] = set(specs)
        if not reply.get("ok"): _sync_lines(local_p, specs); (_STATE["txn_graph_affect"].discard(txn) if isinstance(txn, str) else None)
        elif isinstance(txn, str) and not reply.get("abstain") and _affects_graphs(specs, info): _STATE["txn_graph_affect"].add(txn)
        return reply
    txn, _ = C.txn_ref(payload)
    if isinstance(txn, str) and method == "commit" and (se := local_p._staged.get(txn)) is not None and (txn in _STATE["txn_graph_affect"] or any(getattr(st, "jits", ()) for st in se[0])):
        _STATE["txn_graph_affect"].add(txn)
        try: _STATE["txn_jit_snapshots"][txn] = PS.snapshot_triton_commit(se[0], se[1])
        except Exception as exc: _STATE["txn_jit_snapshots"][txn] = {"eligible": False, "reason": f"snapshot_failed:{type(exc).__name__}"}
    elif isinstance(txn, str) and method in ("abort", "undo"):
        _STATE["txn_jit_snapshots"].pop(txn, None); (_STATE["txn_graph_affect"].discard(txn) if method == "abort" else None)
    reply = getattr(local_p, method)(payload)
    if isinstance(txn, str):
        if method == "commit" and (not reply.get("ok") or reply.get("abstain")): _STATE["txn_jit_snapshots"].pop(txn, None); _STATE["txn_graph_affect"].discard(txn)
        elif reply.get("ok") and not reply.get("abstain"):
            if method == "commit" and txn in _STATE["txn_graph_affect"]: _STATE["txn_pre_epoch"][txn] = guard.code_epoch; guard.bump_code_epoch(f"commit:{txn}")
            elif method == "undo":
                undone = [txn, *(reply.get("also_undone") or ())]
                for ct in undone: _STATE["txn_jit_snapshots"].pop(ct, None); _STATE["txn_graph_affect"].discard(ct)
                if pre_vals := [v for k in undone if (v := _STATE["txn_pre_epoch"].pop(k, None)) is not None]: guard.restore_code_epoch(min(pre_vals), f"undo:{txn}")
    if method in ("commit", "abort", "undo"): _sync_lines(local_p, {m for names in _STATE["plans"].values() for m in names})
    return reply

def rsibox_gap(scheduler, gap_id=""):
    _drain_overlap(scheduler)
    while True:
        method, payload, box, done = _STATE["gap_queue"].get()
        try:
            box["reply"] = ({"ok": True, "gap_id": gap_id, "rank": _rank(scheduler)}
                            if method in ("park", "release_gap") else rpc(scheduler, method, payload))
        except Exception as exc:
            box["reply"] = F.not_ok(f"{method}: {type(exc).__name__}: {exc}")
        done.set()
        if method == "release_gap": return

def _control_loop(scheduler, conn):
    try:
        while True:
            req = conn.recv()
            method, payload = req["method"], req.get("payload")
            if _STATE["faults"].get("lost"):
                conn.close()
                return
            if method in GAP_METHODS:
                box, done = {}, threading.Event()
                _STATE["gap_queue"].put((method, payload, box, done))
                done.wait()
                reply = box["reply"]
            else:
                try:
                    reply = rpc(scheduler, method, payload)
                except Exception as exc:
                    reply = F.not_ok(f"{method}: {type(exc).__name__}: {exc}")
            conn.send({"id": req["id"], "reply": reply})
    except (EOFError, OSError):
        return

def install_sglang_gms_nonpauseable_cuda_graph_shim():
    """Delegate `GMSMemorySaverImpl.cuda_graph` to `torch.cuda.graph` when graphs are never paused.

    Upstream `gpu_memory_service` raises `RuntimeError` in `GMSMemorySaverImpl.cuda_graph()`
    because GMS does not support *pauseable* CUDA graphs. When a workflow (such as CRIU +
    `cuda-checkpoint`) only releases `weights` and `kv_cache` and never pauses the
    `cuda_graph` tag, standard non-pauseable `torch.cuda.graph()` capture works cleanly
    against VA-stable GMS VMM pointers. Fails closed if any caller attempts `pause('cuda_graph')`.
    """
    ms_mod = sys.modules.get("gpu_memory_service.integrations.sglang.memory_saver")
    if ms_mod is None:
        try:
            ms_mod = importlib.import_module("gpu_memory_service.integrations.sglang.memory_saver")
        except ImportError:
            return False
    impl_cls = getattr(ms_mod, "GMSMemorySaverImpl", None)
    if impl_cls is None:
        return False
    with _GMS_CG_SHIM_LOCK:
        if _GMS_CG_SHIM_STATE["installed"] and _GMS_CG_SHIM_STATE["cls"] is impl_cls:
            return True
        if _GMS_CG_SHIM_STATE["installed"]:
            uninstall_sglang_gms_nonpauseable_cuda_graph_shim()

        orig_cuda_graph = getattr(impl_cls, "cuda_graph", None)
        orig_pause = getattr(impl_cls, "pause", None)

        @contextlib.contextmanager
        def _nonpauseable_cuda_graph(
            self,
            cuda_graph,
            pool=None,
            stream=None,
            capture_error_mode="global",
            tag="cuda_graph",
            **backup_options,
        ):
            torch_mod = sys.modules.get("torch") or importlib.import_module("torch")
            with torch_mod.cuda.graph(
                cuda_graph,
                pool=pool,
                stream=stream,
                capture_error_mode=capture_error_mode,
            ):
                yield

        impl_cls.cuda_graph = _nonpauseable_cuda_graph
        if callable(orig_pause):
            @functools.wraps(orig_pause)
            def _guarded_pause(self, *args, **kwargs):
                tag = args[0] if args else kwargs.get("tag")
                if tag == "cuda_graph":
                    raise RuntimeError(
                        "cannot pause 'cuda_graph' tag when non-pauseable CUDA graphs are enabled "
                        "under Dynamo GMS; release only 'weights' and/or 'kv_cache'"
                    )
                return orig_pause(self, *args, **kwargs)

            impl_cls.pause = _guarded_pause
        _GMS_CG_SHIM_STATE.update(
            installed=True,
            cls=impl_cls,
            orig_cuda_graph=orig_cuda_graph,
            orig_pause=orig_pause,
        )
        return True


def uninstall_sglang_gms_nonpauseable_cuda_graph_shim():
    """Restore original `GMSMemorySaverImpl.cuda_graph` and `pause` methods if patched."""
    with _GMS_CG_SHIM_LOCK:
        if not _GMS_CG_SHIM_STATE["installed"]:
            return False
        impl_cls = _GMS_CG_SHIM_STATE["cls"]
        if impl_cls is not None:
            if _GMS_CG_SHIM_STATE["orig_cuda_graph"] is not None:
                impl_cls.cuda_graph = _GMS_CG_SHIM_STATE["orig_cuda_graph"]
            if _GMS_CG_SHIM_STATE["orig_pause"] is not None:
                impl_cls.pause = _GMS_CG_SHIM_STATE["orig_pause"]
        _GMS_CG_SHIM_STATE.update(installed=False, cls=None, orig_cuda_graph=None, orig_pause=None)
        return True


def install_sglang_gms_meta_loader_shim():
    """Fix upstream `GMSModelLoader._create_meta_model` leaking full CUDA weights on RO load.

    Upstream `gpu_memory_service.integrations.sglang.model_loader.GMSModelLoader._create_meta_model`
    calls `sglang.srt.model_loader.get_model(..., load_format="dummy", device_config=device_config)`
    inside `with torch.device("meta"):`. SGLang's `DummyModelLoader.load_model` enters
    `with torch.device(device_config.device):` (`cuda`), overriding the outer meta context,
    allocating a full duplicate copy of all weights on GPU HBM and filling them with random
    numbers before `materialize_module_from_gms` discards them into PyTorch's caching allocator.
    Building the skeleton directly via `_initialize_model` under `with torch.device("meta"):`
    allocates zero CUDA weight bytes while preserving `post_load_weights` and quant post-processing.
    """
    with _GMS_CG_SHIM_LOCK:
        ml_mod = sys.modules.get("gpu_memory_service.integrations.sglang.model_loader")
        if ml_mod is None:
            try:
                ml_mod = importlib.import_module("gpu_memory_service.integrations.sglang.model_loader")
            except ImportError:
                return False
        loader_cls = getattr(ml_mod, "GMSModelLoader", None)
        if loader_cls is None:
            return False
        if _GMS_META_SHIM_STATE["installed"] and _GMS_META_SHIM_STATE["cls"] is loader_cls:
            return True
        if _GMS_META_SHIM_STATE["installed"]:
            uninstall_sglang_gms_meta_loader_shim()

        orig_create_meta = getattr(loader_cls, "_create_meta_model", None)
        if not callable(orig_create_meta):
            return False
        if getattr(orig_create_meta, "_rsibox_gms_meta_shim", False):
            orig_create_meta = getattr(orig_create_meta, "__wrapped__", orig_create_meta)

        @functools.wraps(orig_create_meta)
        def _zero_copy_create_meta_model(self, model_config, device_config):
            try:
                sgl_loader = importlib.import_module("sglang.srt.model_loader.loader")
                sgl_utils = importlib.import_module("sglang.srt.model_loader.utils")
                init_fn = getattr(sgl_loader, "_initialize_model", None)
                quant_fn = getattr(sgl_loader, "_get_quantization_config", None)
                set_dtype = getattr(sgl_loader, "set_default_torch_dtype", None)
                if not callable(set_dtype):
                    set_dtype = getattr(sgl_utils, "set_default_torch_dtype", None)
                if not (callable(init_fn) and callable(quant_fn) and callable(set_dtype)):
                    return orig_create_meta(self, model_config, device_config)
                torch_mod = sys.modules.get("torch") or importlib.import_module("torch")
                common_utils = importlib.import_module("gpu_memory_service.integrations.common.utils")
                cur_ml_mod = sys.modules.get("gpu_memory_service.integrations.sglang.model_loader") or ml_mod
                setup_meta = getattr(common_utils, "setup_meta_tensor_workaround", None)
                if callable(setup_meta):
                    setup_meta()
                strip_cfg = getattr(cur_ml_mod, "strip_gms_model_loader_config", None)
                dummy_cfg = (
                    strip_cfg(self.load_config, load_format="dummy")
                    if callable(strip_cfg)
                    else self.load_config
                )
                torch_dev_fn = getattr(cur_ml_mod, "torch_device", None)
                original_device = torch_dev_fn().current_device() if callable(torch_dev_fn) else None
                meta_device = torch_mod.device("meta")
                try:
                    quant_config = quant_fn(model_config, dummy_cfg)
                    with set_dtype(model_config.dtype):
                        with meta_device:
                            model = init_fn(model_config, dummy_cfg, quant_config)
                            post_fn = getattr(sgl_loader, "post_load_weights", None)
                            if callable(post_fn):
                                post_fn(model)
                            for _, module in model.named_modules():
                                qm = getattr(module, "quant_method", None)
                                if qm is not None:
                                    iwq = getattr(module, "is_weights_quantized", None)
                                    if iwq() if callable(iwq) else bool(iwq):
                                        continue
                                    qm.process_weights_after_loading(module)
                finally:
                    if callable(torch_dev_fn) and original_device is not None:
                        with contextlib.suppress(Exception):
                            torch_dev_fn().set_device(original_device)
                try:
                    proc_after = getattr(sgl_utils, "process_model_weights_after_loading", None)
                    if callable(proc_after):
                        proc_after(model, model_config)
                except Exception:
                    pass
                return model.eval()
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "zero-copy GMS meta loader fell back to upstream _create_meta_model: %s", exc
                )
                return orig_create_meta(self, model_config, device_config)

        _zero_copy_create_meta_model._rsibox_gms_meta_shim = True
        loader_cls._create_meta_model = _zero_copy_create_meta_model
        _GMS_META_SHIM_STATE.update(
            installed=True,
            cls=loader_cls,
            wrapper=_zero_copy_create_meta_model,
            orig_create_meta_model=orig_create_meta,
        )
        return True


def uninstall_sglang_gms_meta_loader_shim():
    """Restore original `GMSModelLoader._create_meta_model` if patched."""
    with _GMS_CG_SHIM_LOCK:
        if not _GMS_META_SHIM_STATE["installed"]:
            return False
        loader_cls = _GMS_META_SHIM_STATE["cls"]
        wrapper = _GMS_META_SHIM_STATE.get("wrapper")
        if (
            loader_cls is not None
            and _GMS_META_SHIM_STATE["orig_create_meta_model"] is not None
            and getattr(loader_cls, "_create_meta_model", None) is wrapper
        ):
            loader_cls._create_meta_model = _GMS_META_SHIM_STATE["orig_create_meta_model"]
        _GMS_META_SHIM_STATE.update(installed=False, cls=None, wrapper=None, orig_create_meta_model=None)
        return True


def _resolve_server_arg(server_args, field):
    try:
        from sglang.srt.arg_groups.overrides import resolution_result
        val = resolution_result(server_args, field)
        if val is not None:
            return val
    except Exception:
        for _src, declared in reversed(getattr(server_args, "_resolved_overrides", None) or ()):
            if isinstance(declared, dict) and field in declared:
                return declared[field]
    return getattr(server_args, field, None)


def _server_args_uses_gms(server_args):
    lf = _resolve_server_arg(server_args, "load_format")
    if isinstance(lf, str):
        if lf.lower() == "gms":
            return True
    elif lf is not None:
        name = getattr(lf, "__name__", "")
        mod = getattr(lf, "__module__", "") or ""
        if "GMSModelLoader" in name or mod.startswith("gpu_memory_service"):
            return True
    for src, _declared in getattr(server_args, "_resolved_overrides", None) or ():
        if isinstance(src, str) and (src.startswith("dynamo.gms") or src.startswith("rsibox.gms")):
            return True
    return False


def sync_sglang_gms_globals(server_args):
    """Sync `gpu_memory_service.integrations.sglang` lock-mode globals from `server_args`.

    SGLang >=0.5.21 `declare_resolution()` records overrides in `_resolved_overrides`
    without mutating `server_args.model_loader_extra_config`, and spawned scheduler
    children unpickle `server_args` without re-running `setup_gms()`. Calling this in
    both the parent (after `setup_gms`) and `run_scheduler_entry` guarantees
    `gms_read_only` and `gms_ro_connect_timeout_ms` are honored in every process,
    and installs the bare-metal `CUDA_VISIBLE_DEVICES` UUID shim and optional
    non-pauseable CUDA-graph delegation shim when configured.
    """
    if os.environ.get("RSIBOX_GMS_DEVICE_UUID_MAP"):
        try:
            from rsibox.warm.dynamo_gms import install_visible_devices_uuid_shim
            install_visible_devices_uuid_shim()
        except Exception:
            pass
    else:
        try:
            from rsibox.warm.dynamo_gms import uninstall_visible_devices_uuid_shim
            uninstall_visible_devices_uuid_shim()
        except Exception:
            pass
    if os.environ.get(ENV_SGLANG_GMS_NONPAUSEABLE_CG) == "1":
        install_sglang_gms_nonpauseable_cuda_graph_shim()
    else:
        uninstall_sglang_gms_nonpauseable_cuda_graph_shim()
    if server_args is None:
        uninstall_sglang_gms_meta_loader_shim()
        return
    if not _server_args_uses_gms(server_args):
        uninstall_sglang_gms_meta_loader_shim()
        return
    install_sglang_gms_meta_loader_shim()
    gms_sglang = sys.modules.get("gpu_memory_service.integrations.sglang")
    if gms_sglang is None:
        return
    raw_extra = _resolve_server_arg(server_args, "model_loader_extra_config")
    if isinstance(raw_extra, str):
        raw_str = raw_extra.strip()
        extra = json.loads(raw_str) if raw_str else {}
    elif isinstance(raw_extra, dict):
        extra = dict(raw_extra)
    else:
        extra = {}
    if not isinstance(extra, dict):
        return
    from gpu_memory_service.integrations.common.utils import (
        get_gms_lock_mode,
        get_gms_ro_connect_timeout_ms,
    )
    gms_sglang._gms_lock_mode = get_gms_lock_mode(extra)
    gms_sglang._gms_ro_connect_timeout_ms = get_gms_ro_connect_timeout_ms(extra)
    gms_sglang._gms_initialized = True


def run_scheduler_entry(sock_path, scheduler_module_name, real_entry, *args, **kwargs):
    server_args = args[0] if args else kwargs.get("server_args")
    if server_args is not None:
        sync_sglang_gms_globals(server_args)
    scheduler_cls = __import__(scheduler_module_name, fromlist=["Scheduler"]).Scheduler
    with contextlib.suppress(Exception):
        PS.enable_keep_graph()
    if not getattr(scheduler_cls, "_rsibox_hooked", False):
        orig_init = scheduler_cls.__init__
        def hooked_init(self, *a, **k):
            orig_init(self, *a, **k)
            participant(self)
            conn = Client(sock_path, "AF_UNIX")
            conn.send({"rank": int(_rank(self)), "pid": os.getpid()})
            threading.Thread(target=_control_loop, args=(self, conn), daemon=True).start()

        scheduler_cls.__init__, scheduler_cls.rsibox_gap, scheduler_cls._rsibox_hooked = hooked_init, rsibox_gap, True
    try:
        return real_entry(*args, **kwargs)
    except SystemExit:
        raise
    except BaseException as exc:
        print(f"rsibox scheduler exited on {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        os._exit(1)


if "torch" in sys.modules:
    with contextlib.suppress(Exception):
        PS.enable_keep_graph()
