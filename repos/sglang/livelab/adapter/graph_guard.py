"""O(1) runtime CUDA-graph staleness guard for SGLang live-lab workers."""
import threading
from typing import Any

class StaleGraphReplayError(RuntimeError):
    """Fail-closed error raised on stale or signature-mismatched CUDA graph replay."""
    def __init__(self, msg: str, *, graph_key: Any = None, expected_epoch=None, actual_epoch=None, expected_sig=None, actual_sig=None, reason: str = "stale"):
        super().__init__(msg); self.graph_key, self.reason, self.expected_epoch, self.actual_epoch, self.expected_sig, self.actual_sig = graph_key, reason, expected_epoch, actual_epoch, expected_sig, actual_sig

def _mname(mode: Any) -> str: return "DECODE" if mode is None else (getattr(mode, "name", None) or str(mode))
def _kmode(key: Any) -> str: return key[0] if isinstance(key, tuple) and key and isinstance(key[0], str) else "*"
def bs_of_key(key: Any) -> int | None:
    """Extract batch size from an SGLang graph key (`int`, `ShapeKey`, or `bs_N` string)."""
    for a in ("size", "bs", "batch_size", "num_tokens"):
        if isinstance(v := getattr(key, a, None), int) and not isinstance(v, bool): return v
    return key if isinstance(key, int) and not isinstance(key, bool) else (int(t) if (t := str(key).rsplit("_", 1)[-1]).isdigit() else None)
def graph_key(mode: Any, desc: Any) -> tuple[str, Any]:
    """Canonical hashable `(mode_name, descriptor)` key (never falls back to unsafe `id()`)."""
    m = _mname(mode)
    try: hash(desc); return (m, desc)
    except TypeError: return (m, tuple((a, getattr(desc, a)) for a in ("size", "bs", "batch_size", "num_tokens", "num_seqs", "seq_len", "uniform", "has_lora") if hasattr(desc, a)) or repr(desc))
def input_signature(*items: Any) -> tuple[Any, ...]:
    """Immutable `(shape, dtype, data_ptr)` signature tuple for tensors or stand-ins."""
    return tuple((tuple(int(d) for d in x.shape), str(x.dtype), int(x.data_ptr()) if callable(getattr(x, "data_ptr", None)) else None) if hasattr(x, "shape") and hasattr(x, "dtype") else x for x in items)
def runner_dicts(runner: Any) -> tuple[dict, dict] | None:
    """Return `(graphs_dict, outputs_dict)` for `CudaGraphRunner` or `DecodeCudaGraphRunner`."""
    if runner is None: return None
    if hasattr(runner, "graphs") and isinstance(runner.graphs, dict): return runner.graphs, getattr(runner, "output_buffers", {})
    b = getattr(runner, "backend", None)
    return (b._graphs, getattr(b, "_outputs", {})) if b is not None and isinstance(getattr(b, "_graphs", None), dict) else None
def runner_graphs(runner: Any) -> dict | None: return d[0] if (d := runner_dicts(runner)) is not None else None
def has_cuda_graphs(runner: Any) -> bool:
    """True when `runner` holds at least one real/duck-typed `CUDAGraph` handle object."""
    for e in (runner_graphs(runner) or {}).values():
        roots = (e, getattr(e, "cudagraph", None), getattr(e, "graph", None))
        segs = [s for r in roots if isinstance(getattr(r, "_segments", None), list) for s in r._segments]
        for o in (*roots, *segs):
            if o is not None and callable(getattr(o, "raw_cuda_graph", None)): return True
    return False

class GraphReplayGuard:
    """Thread-safe per-rank O(1) staleness guard for SGLang CUDA-graph replay."""
    __slots__ = ("_code_epoch", "_next_code_epoch", "_pool_epochs", "_stamps", "_replay_witnesses", "_strict_unstamped", "_stale_rejections", "_last_reason", "_lock")
    def __init__(self, *, strict_unstamped: bool = False):
        self._code_epoch, self._next_code_epoch, self._stale_rejections, self._pool_epochs, self._stamps, self._replay_witnesses, self._strict_unstamped, self._last_reason, self._lock = 0, 1, 0, {}, {}, {}, bool(strict_unstamped), "", threading.RLock()
    @property
    def code_epoch(self) -> int:
        with self._lock: return self._code_epoch
    @property
    def pool_epoch(self) -> int:
        with self._lock: return sum(self._pool_epochs.values())
    @property
    def epoch(self) -> tuple[int, int]:
        with self._lock: return (self._code_epoch, sum(self._pool_epochs.values()))
    @property
    def pool_epochs(self) -> dict[str, int]:
        with self._lock: return dict(self._pool_epochs)
    @property
    def stamps(self) -> dict[Any, tuple[int, int, Any]]:
        with self._lock: return dict(self._stamps)
    def pool_epoch_for(self, mode: Any) -> int:
        with self._lock: return self._pool_epochs.get(_mname(mode), 0)
    def bump_code_epoch(self, reason: str = "") -> int:
        with self._lock: self._code_epoch, self._next_code_epoch, self._last_reason = self._next_code_epoch, self._next_code_epoch + 1, reason; return self._code_epoch
    def restore_code_epoch(self, epoch: int, reason: str = "") -> int:
        with self._lock: self._code_epoch, self._last_reason = int(epoch), reason; self._next_code_epoch = max(self._next_code_epoch, self._code_epoch + 1); return self._code_epoch
    def bump_pool_epoch(self, reason: str = "", *, modes=None) -> int:
        with self._lock:
            names = [_mname(m) for m in modes] if modes is not None else list(set(self._pool_epochs) | {_kmode(k) for k in self._stamps} or {"DECODE"})
            for m in names: self._pool_epochs[m] = self._pool_epochs.get(m, 0) + 1
            if names: self._last_reason = reason
            return self.pool_epoch
    def snapshot_modes(self, modes) -> tuple[dict[str, int], dict[Any, tuple[int, int, Any]]]:
        names = {_mname(m) for m in modes}
        with self._lock: return ({m: self._pool_epochs.get(m, 0) for m in names}, {k: v for k, v in self._stamps.items() if _kmode(k) in names})
    def restore_modes(self, pool_epochs: dict[str, int], stamps: dict[Any, tuple[int, int, Any]]) -> None:
        with self._lock:
            self.invalidate_modes(pool_epochs.keys())
            for m, ep in pool_epochs.items(): (self._pool_epochs.__setitem__(m, ep) if ep else self._pool_epochs.pop(m, None))
            self._stamps.update(stamps)
    def stamp(self, key: Any, input_sig: Any = None) -> tuple[int, int, Any]:
        with self._lock: val = (self._code_epoch, self._pool_epochs.get(_kmode(key), 0), input_sig); self._stamps[key] = val; return val
    def stamp_many(self, keys, input_sig: Any = None) -> int:
        with self._lock:
            ce, pe, st, n = self._code_epoch, self._pool_epochs, self._stamps, 0
            for k in keys: st[k] = (ce, pe.get(_kmode(k), 0), input_sig); n += 1
            return n
    def register_replay_witness(self, key: Any, witness: Any, witness_keys, *, owner: Any = None) -> None:
        uk = tuple(dict.fromkeys(witness_keys))
        with self._lock:
            es = [i for i in self._replay_witnesses.get(key, ()) if owner is None or i[2] != owner] + ([(self._code_epoch, self._pool_epochs.get(_kmode(key), 0), owner, witness, uk)] if uk else [])
            if es: self._replay_witnesses[key] = es
            else: self._replay_witnesses.pop(key, None)
    def clear_replay_witnesses(self, keys=None, *, owner: Any = None) -> int:
        with self._lock:
            removed = 0
            for ek in (list(self._replay_witnesses) if keys is None else list(keys)):
                if not (es := self._replay_witnesses.get(ek)): continue
                kept = [] if owner is None else [i for i in es if i[2] != owner]; removed += len(es) - len(kept) if owner is not None else 1
                if kept: self._replay_witnesses[ek] = kept
                else: self._replay_witnesses.pop(ek, None)
            return removed
    def snapshot_replay_witnesses(self, modes) -> dict[Any, list[tuple[int, int, Any, Any, tuple[str, ...]]]]:
        names = {_mname(m) for m in modes}
        with self._lock: return {ek: list(es) for ek, es in self._replay_witnesses.items() if _kmode(ek) in names}
    def restore_replay_witnesses(self, saved: dict[Any, list[tuple[int, int, Any, Any, tuple[str, ...]]]], *, modes=None) -> None:
        with self._lock:
            if modes is not None:
                for ek in [c for c in self._replay_witnesses if _kmode(c) in {_mname(m) for m in modes}]: self._replay_witnesses.pop(ek, None)
            self._replay_witnesses.update({ek: list(es) for ek, es in saved.items()})
    def invalidate(self, key: Any = None) -> int:
        with self._lock:
            if key is None: n = len(self._stamps); self._stamps.clear(); self._replay_witnesses.clear(); return n
            self._replay_witnesses.pop(key, None); return int(self._stamps.pop(key, None) is not None)
    def invalidate_modes(self, mode_names) -> int:
        targets = {_mname(m) for m in mode_names}
        with self._lock:
            drop = [k for k in self._stamps if _kmode(k) in targets]
            for k in drop: self._stamps.pop(k, None)
            for ek in [ek for ek in self._replay_witnesses if _kmode(ek) in targets]: self._replay_witnesses.pop(ek, None)
            return len(drop)
    def _mismatch_unlocked(self, key: Any, input_sig: Any):
        live, stamp = (self._code_epoch, self._pool_epochs.get(_kmode(key), 0)), self._stamps.get(key)
        if stamp is not None:
            sc, sp, s_sig = stamp
            if sc == live[0] and sp == live[1] and (input_sig is None or (s_sig is not None and s_sig == input_sig)): return None
            if (sc, sp) != live: return StaleGraphReplayError(f"stale CUDA graph replay for {key!r}: captured {(sc, sp)}, live {live}", graph_key=key, expected_epoch=live, actual_epoch=(sc, sp), reason="epoch_mismatch")
            return StaleGraphReplayError(f"CUDA graph input signature drift for {key!r}: captured {s_sig!r}, got {input_sig!r}", graph_key=key, expected_epoch=live, actual_epoch=(sc, sp), expected_sig=s_sig, actual_sig=input_sig, reason="input_sig_mismatch")
        return None if (not self._strict_unstamped and live == (0, 0) and input_sig is None) else StaleGraphReplayError(f"graph {key!r} has no capture stamp at {live}", graph_key=key, expected_epoch=live, actual_epoch=None, actual_sig=input_sig, reason="unstamped")
    def check_before_replay(self, key: Any, input_sig: Any = None) -> None:
        hits: list[tuple[Any, tuple[str, ...]]] = []
        with self._lock:
            if (err := self._mismatch_unlocked(key, input_sig)) is not None: self._stale_rejections += 1; raise err
            lp = self._pool_epochs.get(_kmode(key), 0)
            for ec, ep, _ow, ew, eks in self._replay_witnesses.get(key, ()):
                if ep == lp and ec <= self._code_epoch: hits.append((ew, eks))
        for ew, eks in hits:
            for wk in eks: ew.hit(wk)
    def is_fresh(self, key: Any, input_sig: Any = None) -> bool:
        with self._lock: return self._mismatch_unlocked(key, input_sig) is None
    def stats(self) -> dict[str, Any]:
        with self._lock: return {"code_epoch": self._code_epoch, "pool_epoch": sum(self._pool_epochs.values()), "pool_epochs": dict(self._pool_epochs), "stamped_graphs": len(self._stamps), "stale_rejections": self._stale_rejections}

def _resolve_replay_desc(runner: Any, args: tuple, kwargs: dict) -> Any:
    for kw in ("shape_key", "key", "batch_descriptor", "desc"):
        if kwargs.get(kw) is not None: return kwargs[kw]
    gmap, arg0 = runner_graphs(runner) or {}, (args[0] if args else None)
    if arg0 is not None:
        try:
            if arg0 in gmap: return arg0
        except TypeError: pass
    bs = kwargs.get("bs") if kwargs.get("bs") is not None else kwargs.get("batch_size")
    if bs is None and arg0 is not None: bs = int(arg0.batch_size) if hasattr(arg0, "batch_size") else (int(arg0.shape[0]) if hasattr(arg0, "shape") and arg0.shape else (len(arg0) if isinstance(arg0, (list, tuple)) else (arg0 if isinstance(arg0, int) and not isinstance(arg0, bool) else None)))
    if bs is not None and gmap and (cands := [(b, k) for k in gmap if (b := bs_of_key(k)) is not None and b >= bs]): return min(cands, key=lambda p: p[0])[1]
    return bs if bs is not None else arg0
def stamp_runner(runner: Any, guard: GraphReplayGuard, *, mode: Any = "DECODE") -> int:
    """Stamp all currently captured graphs on an SGLang runner/backend."""
    return guard.stamp_many(graph_key(mode, k) for k in (runner_graphs(runner) or ()))
def install_replay_guard(runner: Any, guard: GraphReplayGuard, *, mode: Any = "DECODE", key_fn=None, sig_fn=None, capturing_fn=None) -> int:
    """Stamp startup graphs and attach fail-closed `check_before_replay` hooks to SGLang replay."""
    if runner is None: return 0
    stamp_runner(runner, guard, mode=mode); attached = 0
    for target in [runner] + ([b] if (b := getattr(runner, "backend", None)) is not None else []):
        if getattr(target, "_rsibox_guard_replay", None) is guard or not callable(getattr(target, "replay", None)): continue
        orig = target.replay
        def guarded(*args, _orig=orig, **kwargs):
            if not (capturing_fn is not None and capturing_fn()):
                desc = key_fn(*args, **kwargs) if key_fn else _resolve_replay_desc(runner, args, kwargs)
                if desc is not None: guard.check_before_replay(graph_key(mode, desc), sig_fn(*args, **kwargs) if sig_fn else kwargs.get("input_sig"))
            return _orig(*args, **kwargs)
        guarded.__wrapped__, target.replay, target._rsibox_guard_replay = orig, guarded, guard; attached += 1
    return attached
