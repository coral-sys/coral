//! **A plan that only reads the pages** (`only_reads_pages`): no unit of it writes into an
//! allocation in which any plan finds a paged value. A round of a block is one: it reads the
//! prompt's rows, and its own answer lies in a state. What such a plan finds in the pages stays
//! what older records left there.
//!
//! At its exit it states the paged values that it was given, as every plan that reads pages does
//! (`kept_named::entry_placed`). It counts them by the positions that each request had before the
//! record, so no row is new there.
//!
//! It is judged by what the plan writes, and of all paged values at once: a plan that stores the
//! rows of one cache and only reads another is none.
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use crate::kept_covers::paged;
use crate::kept_covers::paged_x;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{is_write, leaves, writes_in, written_buffer};
use vstd::prelude::*;

verus! {

/// **Plan `p` writes into no allocation in which an entry fact of any plan finds a paged value.**
#[verifier::opaque]
pub open spec fn only_reads_pages(d: DeploymentData, p: int) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && paged(
            #[trigger] d.plans@[q].entry@[x],
        ) ==> leaves(d, p, d.plans@[q].entry@[x])
}

/// Cell `at.3` of write view `at.2` of event `at.1` of unit `at.0` of plan `p` is a write into
/// allocation `al`.
spec fn writes_at(d: DeploymentData, p: int, at: (int, int, int, int), al: u64) -> bool {
    is_write(d, p, at) && d.plans@[p].frame.buffers@[written_buffer(d, p, at) as int].alloc == al
}

/// Whether one of the views `vs`, those of event `at.1` of unit `at.0` of plan `p`, writes into
/// allocation `al`. `None`: a write names a buffer that the plan does not have.
fn find_write_in_views(
    d: &DeploymentData,
    p: usize,
    vs: &[ViewData],
    al: u64,
    at: Ghost<(int, int)>,
) -> (r: Option<bool>)
    requires
        p < d.plans@.len() && is_views(*d, p as int, at@, vs@),
    ensures
        r == Some(true) ==> exists|v: int, c: int|
            writes_at(*d, p as int, (at@.0, at@.1, v, c), al),
        r == Some(false) ==> forall|v: int, c: int|
            !writes_at(*d, p as int, (at@.0, at@.1, v, c), al),
{
    let bs = &d.plans[p].frame.buffers;
    let mut v: usize = 0;
    while v < vs.len()
        invariant
            p < d.plans@.len() && is_views(*d, p as int, at@, vs@),
            *bs == d.plans@[p as int].frame.buffers,
            v <= vs@.len(),
            forall|v2: int, c: int| v2 < v ==> !writes_at(*d, p as int, (at@.0, at@.1, v2, c), al),
        decreases vs@.len() - v,
    {
        let cs = &vs[v].write_units;
        let mut c: usize = 0;
        while c < cs.len()
            invariant
                p < d.plans@.len() && is_views(*d, p as int, at@, vs@),
                *bs == d.plans@[p as int].frame.buffers,
                v < vs@.len() && *cs == vs@[v as int].write_units,
                c <= cs@.len(),
                forall|c2: int|
                    c2 < c ==> !writes_at(*d, p as int, (at@.0, at@.1, v as int, c2), al),
            decreases cs@.len() - c,
        {
            let b = cs[c].buffer.0;
            if b >= bs.len() as u64 {
                return None;
            }
            assert(written_buffer(*d, p as int, (at@.0, at@.1, v as int, c as int)) == b);
            if bs[b as usize].alloc == al {
                assert(writes_at(*d, p as int, (at@.0, at@.1, v as int, c as int), al));
                return Some(true);
            }
            c += 1;
        }
        v += 1;
    }
    Some(false)
}

/// `vs` are the write views of event `at.1` of unit `at.0` of plan `p`.
spec fn is_views(d: DeploymentData, p: int, at: (int, int), vs: Seq<ViewData>) -> bool {
    let us = d.plans@[p].units@;
    &&& 0 <= at.0 < us.len() && us[at.0].contract.0 < d.contracts@.len()
    &&& 0 <= at.1 < d.contracts@[us[at.0].contract.0 as int].events@.len()
    &&& vs == d.contracts@[us[at.0].contract.0 as int].events@[at.1].writes@
}

/// A write into the allocation that is found is one (`writes_in`).
proof fn lemma_some_write(d: DeploymentData, p: int, at: (int, int), al: u64)
    requires
        exists|v: int, c: int| writes_at(d, p, (at.0, at.1, v, c), al),
    ensures
        writes_in(d, p, al),
{
    let (v, c) = choose|v: int, c: int| writes_at(d, p, (at.0, at.1, v, c), al);
    assert(writes_at(d, p, (at.0, at.1, v, c), al));
    reveal(writes_in);
}

/// Where no place is one of a write into the allocation, there is none.
proof fn lemma_no_write(d: DeploymentData, p: int, al: u64)
    requires
        forall|at: (int, int, int, int)| !#[trigger] writes_at(d, p, at, al),
    ensures
        !writes_in(d, p, al),
{
    reveal(writes_in);
    if writes_in(d, p, al) {
        let at = choose|at: (int, int, int, int)|
            is_write(d, p, at) && d.plans@[p].frame.buffers@[#[trigger] written_buffer(
                d,
                p,
                at,
            ) as int].alloc == al;
        assert(writes_at(d, p, at, al));
    }
}

/// `writes_in`, both ways. `None`: a write names a buffer that the plan does not have.
fn decide_writes_in(d: &DeploymentData, p: usize, al: u64) -> (r: Option<bool>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Some(w) ==> w == writes_in(*d, p as int, al),
{
    let us = &d.plans[p].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            p < d.plans@.len() && *us == d.plans@[p as int].units,
            u <= us@.len(),
            forall|at: (int, int, int, int)|
                at.0 < u ==> !#[trigger] writes_at(*d, p as int, at, al),
        decreases us@.len() - u,
    {
        let k = us[u].contract.0;
        if k < d.contracts.len() as u64 {
            let es = &d.contracts[k as usize].events;
            let mut e: usize = 0;
            while e < es.len()
                invariant
                    p < d.plans@.len() && *us == d.plans@[p as int].units,
                    u < us@.len() && k == us@[u as int].contract.0 && k < d.contracts@.len(),
                    *es == d.contracts@[k as int].events,
                    e <= es@.len(),
                    forall|at: (int, int, int, int)|
                        at.0 == u && at.1 < e ==> !#[trigger] writes_at(*d, p as int, at, al),
                decreases es@.len() - e,
            {
                match find_write_in_views(
                    d,
                    p,
                    es[e].writes.as_slice(),
                    al,
                    Ghost((u as int, e as int)),
                ) {
                    None => return None,
                    Some(true) => {
                        proof {
                            lemma_some_write(*d, p as int, (u as int, e as int), al);
                        }
                        return Some(true);
                    },
                    Some(false) => {},
                }
                assert forall|at: (int, int, int, int)|
                    at.0 == u && at.1 < e + 1 implies !#[trigger] writes_at(
                    *d,
                    p as int,
                    at,
                    al,
                ) by {
                    if at.1 == e {
                        assert(at == (u as int, e as int, at.2, at.3));
                    }
                }
                e += 1;
            }
        }
        u += 1;
    }
    proof {
        lemma_no_write(*d, p as int, al);
    }
    Some(false)
}

/// `leaves` of a stored fact, both ways. `None`: as `decide_writes_in`.
fn decide_leaves(d: &DeploymentData, p: usize, a: &AssertData) -> (r: Option<bool>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Some(l) ==> l == leaves(*d, p as int, *a),
{
    proof {
        reveal(leaves);
    }
    let view = match a {
        AssertData::Stores { view, .. } => view,
        _ => return Some(false),
    };
    let bs = &d.plans[p].frame.buffers;
    let mut c: usize = 0;
    while c < view.cells.len()
        invariant
            p < d.plans@.len() && *bs == d.plans@[p as int].frame.buffers,
            a matches AssertData::Stores { view: v, .. } && v == *view,
            c <= view.cells@.len(),
            forall|i: int|
                0 <= i < c ==> (#[trigger] view.cells@[i]).buffer.0 < bs@.len() && !writes_in(
                    *d,
                    p as int,
                    bs@[view.cells@[i].buffer.0 as int].alloc,
                ),
        decreases view.cells@.len() - c,
    {
        let b = view.cells[c].buffer.0;
        let there = b < bs.len() as u64;
        let written = there && decide_writes_in(d, p, bs[b as usize].alloc)?;
        if !there || written {
            proof {
                reveal(leaves);
                assert(!leaves(*d, p as int, *a)) by {
                    assert(view.cells@[c as int].buffer.0 == b);
                }
            }
            return Some(false);
        }
        c += 1;
    }
    proof {
        reveal(leaves);
    }
    Some(true)
}

/// **`only_reads_pages`, both ways**: the session asks which plans leave rows in the pages, and
/// needs the no as much as the yes. `None`: a write of the plan names a buffer that it does not
/// have, so the start refuses the plan.
pub fn decide_only_reads_pages(d: &DeploymentData, p: usize) -> (r: Option<bool>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Some(o) ==> o == only_reads_pages(*d, p as int),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            p < d.plans@.len() && q <= d.plans@.len(),
            forall|i: int, x: int|
                0 <= i < q && 0 <= x < d.plans@[i].entry@.len() && paged(
                    #[trigger] d.plans@[i].entry@[x],
                ) ==> leaves(*d, p as int, d.plans@[i].entry@[x]),
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < es.len()
            invariant
                p < d.plans@.len() && q < d.plans@.len() && *es == d.plans@[q as int].entry,
                x <= es@.len(),
                forall|i: int|
                    0 <= i < x && paged(#[trigger] es@[i]) ==> leaves(*d, p as int, es@[i]),
            decreases es@.len() - x,
        {
            if paged_x(&es[x]) && !decide_leaves(d, p, &es[x])? {
                proof {
                    reveal(only_reads_pages);
                    assert(paged(d.plans@[q as int].entry@[x as int]));
                }
                return Some(false);
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(only_reads_pages);
    }
    Some(true)
}

} // verus!
