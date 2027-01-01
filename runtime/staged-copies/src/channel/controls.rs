//! **What a channel gives for two uploads into one region**: a whole patch, then a part of it
//! written again, then an entry that leaves the region. The second patch counts, so a log read as
//! if it were dropped is refused.
#[cfg(verus_keep_ghost)]
use {super::*, crate::log::log_left};
use vstd::prelude::*;

verus! {

/// **The region holds the first upload with the second written over it.** Entry 0 sends `a`, the
/// whole region, entry 1 sends `b` at byte `f`, and entry 2 leaves the region.
proof fn lemma_two_patches(d: Deployment, r: Run, g: StagedRegion, a: Seq<u8>, b: Seq<u8>, f: int)
    requires
        a.len() == g.len && b.len() < g.len,
        sent(r, g, Patch { entry: 0, first: 0, bytes: a }),
        sent(r, g, Patch { entry: 1, first: f, bytes: b }),
        forall|k: int|
            0 <= k < g.len ==> leaves(d, r, r.logs[g.gpu][2], #[trigger] addr_plus(g.at, k)),
    ensures
        read_bytes(log_left(d, r, g.gpu, 3), g.at, g.len) == Some(overwrite(a, f, b)),
{
    let (p0, p1) = (Patch { entry: 0, first: 0, bytes: a }, Patch { entry: 1, first: f, bytes: b });
    assert(sent(r, g, p0) ==> g.at.device == g.gpu);
    lemma_start(d, r, g, 0);
    lemma_send(d, r, g, 0, Seq::empty(), p0);
    lemma_send(d, r, g, 1, seq![p0], p1);
    lemma_rest(d, r, g, 2, seq![p0, p1]);
    assert(seq![p0].push(p1) == seq![p0, p1]);
    assert(seq![p0, p1].drop_last() == seq![p0]);
    reveal_with_fuel(content, 3);
    lemma_left(d, r, g, 3, seq![p0, p1]);
}

/// **A log read as if the second patch were dropped is refused**: where the second upload's first
/// byte differs from the first's, the region does not hold the first upload alone.
proof fn lemma_second_patch_counts(
    d: Deployment,
    r: Run,
    g: StagedRegion,
    a: Seq<u8>,
    b: Seq<u8>,
    f: int,
)
    requires
        a.len() == g.len && 0 < b.len() < g.len,
        sent(r, g, Patch { entry: 0, first: 0, bytes: a }),
        sent(r, g, Patch { entry: 1, first: f, bytes: b }),
        forall|k: int|
            0 <= k < g.len ==> leaves(d, r, r.logs[g.gpu][2], #[trigger] addr_plus(g.at, k)),
        0 <= f < g.len && b[0] != a[f],
    ensures
        read_bytes(log_left(d, r, g.gpu, 3), g.at, g.len) != Some(a),
{
    lemma_two_patches(d, r, g, a, b, f);
    assert(overwrite(a, f, b)[f] == b[0]);
}

} // verus!
