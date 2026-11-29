"""Selective decode-graph recapture (recipe R1) on one SGLang scheduler rank."""
import time
from kernel import findings as F
from . import pointer_swap as pointer_swap_mod
from .graph_guard import GraphReplayGuard, bs_of_key as _bs_of_key, graph_key, runner_dicts as _graph_dicts

_sync = pointer_swap_mod.runner_sync

def _capture_chosen(runner, chosen, merge_with, has_max, restore_fn, witness):
    started = time.perf_counter()
    try:
        if chosen:
            runner.capture_bs = list(chosen)
            with witness.capture():
                runner.capture()
        runner.capture_bs = sorted(set(merge_with) | set(chosen))
        if has_max: runner.max_bs = max(runner.capture_bs, default=0)
        _sync(runner)
    except Exception as exc:
        restore_fn()
        _sync(runner)
        finding = F.finding("rebuild_failed", f"{chosen}: {type(exc).__name__}: {exc}", "every size captured")
        return F.not_ok(f"recapture: {type(exc).__name__}: {exc}", [finding], captured=[])
    return F.ok(seconds=round(time.perf_counter() - started, 6))

class Recapture:
    def __init__(self, guard: GraphReplayGuard | None = None):
        self.live, self.guard = {}, (guard if guard is not None else GraphReplayGuard())

    def run(self, runner, txn, journal, witness, sizes=None, *, jit_snapshot=None, pointer_swap=True, pointer_swap_driver=None, pointer_swap_compiler=None):
        if runner is None: return F.ok(skipped="this worker runs no decode graphs", captured=[], seconds=0.0)
        if (gd := _graph_dicts(runner)) is None: return F.ok(skipped="this worker runs no decode graphs", captured=[], seconds=0.0)
        gmap, bmap = gd
        has_cap_bs = hasattr(runner, "capture_bs")
        cap_bs = list(getattr(runner, "capture_bs", ()) or ()) or (sorted({x for x in (_bs_of_key(k) for k in gmap) if x is not None}) if not has_cap_bs and gmap else [])
        if not cap_bs: return F.ok(skipped="this worker runs no decode graphs", captured=[], seconds=0.0)
        if txn in self.live or not journal.marks or journal.marks[-1][0] != txn: return F.not_ok(f"cannot recapture {txn}: already recaptured or not newest")
        has_max, old_max = hasattr(runner, "max_bs"), getattr(runner, "max_bs", 0)
        wanted = None if sizes is None else {int(s) for s in sizes}
        chosen, left = [b for b in cap_bs if wanted is None or b in wanted], [b for b in cap_bs if wanted and b not in wanted]
        fallback_reason = None
        if pointer_swap and jit_snapshot is not None:
            swap_res = pointer_swap_mod.try_pointer_swap(runner, txn, journal, witness, self.guard, sizes=sizes, jit_snapshot=jit_snapshot, driver=pointer_swap_driver, compiler=pointer_swap_compiler)
            if swap_res.get("applied"):
                self.live[txn] = {"old_bs": list(cap_bs), "has_max": has_max, "has_cap_bs": has_cap_bs, "left": left, "tier": "A"}
                journal.record_call(lambda: self.live.pop(txn, None), f"R1 state of {txn}")
                return F.ok(**swap_res["report"], eager=list(left))
            fallback_reason = swap_res.get("fallback_reason")
            if swap_res.get("poisoned"):
                journal.poisoned = True; self.guard.invalidate_modes(("DECODE",)); self.guard.bump_pool_epoch(f"poison:{txn}", modes=("DECODE",))
                return F.not_ok(f"Tier-A pointer swap rollback failed: {fallback_reason}", [F.finding("rebuild_failed", f"Tier-A partial patch rollback failed: {fallback_reason}", "atomic pointer swap or rollback")], captured=[], poisoned=True)
        pre_pe, pre_stamps = self.guard.snapshot_modes(("DECODE",))
        pre_rw = self.guard.snapshot_replay_witnesses(("DECODE",))
        old_bs, old_g, old_b = list(cap_bs), dict(gmap), dict(bmap)
        def restore():
            if has_cap_bs: runner.capture_bs = list(old_bs)
            elif hasattr(runner, "capture_bs"): delattr(runner, "capture_bs")
            for g in gmap.values(): pointer_swap_mod.release_graph_kernels(g)
            gmap.clear(); gmap.update(old_g); bmap.clear(); bmap.update(old_b)
            if has_max: runner.max_bs = old_max
            self.guard.restore_modes(pre_pe, pre_stamps); self.guard.restore_replay_witnesses(pre_rw, modes=("DECODE",))
        gmap.clear(); bmap.clear(); self.guard.invalidate_modes(("DECODE",)); self.guard.bump_pool_epoch(f"r1:{txn}", modes=("DECODE",))
        res = _capture_chosen(runner, chosen, (), has_max, restore, witness)
        if not res["ok"]: return res
        self.guard.stamp_many(graph_key("DECODE", k) for k in gmap)
        journal.record_call(restore, f"R1 decode graphs of {txn}")
        self.live[txn] = {"old_bs": old_bs, "has_max": has_max, "has_cap_bs": has_cap_bs, "left": left}
        journal.record_call(lambda: self.live.pop(txn, None), f"R1 state of {txn}")
        return F.ok(captured=list(chosen), eager=list(left), graphs=len(gmap), seconds=res["seconds"], tier="C", **({"fallback_reason": fallback_reason} if fallback_reason else {}))
    def extend(self, runner, txn, journal, witness, sizes=None, extend_id=None):
        entry = self.live.get(txn)
        if entry is None or runner is None or not journal.marks or journal.marks[-1][0] != txn: return F.not_ok(f"cannot extend recapture for {txn}")
        entry.pop("extend", None)
        if (gd := _graph_dicts(runner)) is None: return F.ok(skipped="this worker runs no decode graphs", captured=[], seconds=0.0)
        gmap, bmap = gd
        wanted = None if sizes is None else {int(s) for s in sizes}
        chosen = [bs for bs in entry["left"] if wanted is None or bs in wanted]
        prev = (list(getattr(runner, "capture_bs", ()) or ()), dict(gmap), dict(bmap), getattr(runner, "max_bs", 0))
        def restore_prev():
            runner.capture_bs = prev[0]; gmap.clear(); gmap.update(prev[1]); bmap.clear(); bmap.update(prev[2])
            if entry["has_max"]: runner.max_bs = prev[3]
        res = _capture_chosen(runner, chosen, prev[0], entry["has_max"], restore_prev, witness)
        if not res["ok"]: return res
        for key in gmap:
            if _bs_of_key(key) in set(chosen): self.guard.stamp(graph_key("DECODE", key))
        entry["left"] = [bs for bs in entry["left"] if bs not in chosen]
        def unextend():
            for key in [k for k in list(gmap) if _bs_of_key(k) in set(chosen)]:
                pointer_swap_mod.release_graph_kernels(gmap.pop(key, None)); bmap.pop(key, None); self.guard.invalidate(graph_key("DECODE", key))
            runner.capture_bs = [bs for bs in runner.capture_bs if bs not in chosen]
            if entry["has_max"]: runner.max_bs = max(runner.capture_bs, default=0)
            entry["left"] = [bs for bs in entry["old_bs"] if bs not in runner.capture_bs]
        journal.record_call(unextend, f"R1 extend of {txn}")
        if extend_id is not None: entry["extend"] = (extend_id, journal.entries[-1], unextend)
        return F.ok(captured=list(chosen), eager=list(entry["left"]), seconds=res["seconds"])
    def drop_extend(self, txn, journal, extend_id):
        last = (self.live.get(txn) or {}).get("extend")
        if last is None or last[0] != extend_id: return F.ok(dropped=False)
        _, jentry, unextend = self.live[txn].pop("extend")
        if not journal.entries or journal.entries[-1] is not jentry: return F.not_ok(f"extend {extend_id} of {txn} is no longer the newest entry")
        journal.entries.pop(); unextend()
        return F.ok(dropped=True)

def recapture(state_holder, runner, txn, journal, witness, sizes=None, **kwargs):
    return state_holder.run(runner, txn, journal, witness, sizes=sizes, **kwargs)
