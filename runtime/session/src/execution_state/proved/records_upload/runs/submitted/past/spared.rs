//! **Record `k`'s own entries spare a block table that its plan never writes**
//! (`lemma_own_spare`), wherever they stand in a GPU's log: the form that a landing at the record's
//! events asks for (`at_point::lemma_record_unit_region`).
#[cfg(verus_keep_ghost)]
use super::*;
use vstd::prelude::*;

verus! {

/// **Every entry of record `k` on GPU `g.gpu` leaves each byte of region `g`**, the bytes of buffer
/// `b`, which the record's plan never writes: an entry holds occurrences of one record, and none of
/// the plan's events stages or may store to the buffer (`lemma_own_leaves`).
pub(in crate::execution_state) proof fn lemma_own_spare<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
    b: BufferIx,
    g: StagedRegion,
)
    requires
        path_read(p, d, r) && copies_ask_none(p, d),
        r.logs.contains_key(g.gpu) && !is_host(d.devices, g.gpu),
        0 < k < p.lists.0.len() && !is_update(p, r, k),
        never_written(d, r.invocations[k].plan, BufferId(b.0 as nat)),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            BufferId(b.0 as nat),
        ) == byte_range(g.at, g.len),
    ensures
        forall|t: int, f: EventRef, j: int|
            0 <= t < r.logs[g.gpu].len() && #[trigger] entry_has(r.logs[g.gpu][t], f) && f.step == k
                && 0 <= j < g.len ==> leaves(d, r, r.logs[g.gpu][t], #[trigger] addr_plus(g.at, j)),
{
    let id = BufferId(b.0 as nat);
    lemma_never_is_only(d, r.invocations[k].plan, id);
    assert forall|t: int, f: EventRef, j: int|
        0 <= t < r.logs[g.gpu].len() && #[trigger] entry_has(r.logs[g.gpu][t], f) && f.step == k
            && 0 <= j < g.len implies leaves(
        d,
        r,
        r.logs[g.gpu][t],
        #[trigger] addr_plus(g.at, j),
    ) by {
        lemma_reader_item(p, d, r, (g.gpu, t), f);
        assert(entry_of_record(r, (g.gpu, t), k, (-1, -1)));
        assert(byte_range(g.at, g.len).contains(addr_plus(g.at, j)));
        lemma_own_leaves(p, d, r, (g.gpu, t), k, (id, (-1, -1)), addr_plus(g.at, j));
    }
}

} // verus!
