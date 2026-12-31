//! **One home for each kept or weight allocation**, checked once when the session opens
//! ([`check_kept_allocation_ranges`]).
//!
//! A kept buffer holds a value from one record to the next: a cell of an entry fact that stores a
//! value, other than a request's words and a weight's file in host memory (the plan verifier's
//! `kept_stated` names the three sorts). The plan verifier checks that every plan has the same
//! buffer under the kept buffer's number, and states the value or leaves it alone; it cannot see
//! where an allocation lies, since the homes are placed here, for each plan apart. So this check
//! adds, for every kept buffer `b` of a plan `q`, with `a` its allocation and `H` its home: 1. the
//! buffer starts where no parameter moves it, and nothing after it moves: every tile before it has
//! a constant size, and so do its own, unless it runs to the allocation's last tile (a paged pool,
//! whose last tile is the pages); 2. every plan that has the buffer puts `a` in `H`; 3. in every
//! plan that has the buffer, a parameter that sizes one of its tiles has one value, the same in all
//! those plans: the pool has one number of pages for the whole session; 4. nothing else is in `H`:
//! an allocation that any plan puts there is `a`, of a plan that has the buffer. This goes by the
//! home's number, so scratch memory that carries the number `a` in a plan without the buffer is
//! refused too.
//!
//! One plan reads a weight's file, and another plan may use its buffer's number for something else,
//! even of the same size: the plan verifier asks nothing of the other plans there. So for a file's
//! buffer the check asks condition 1, and that nothing else is in its home, including a buffer of
//! that number in another plan (`file_allocation_range_ok`, `lemma_file_alone`).
//!
//! What the check gives for a kept buffer, over placed arguments: the buffer starts at one address
//! in every record (`lemma_kept_base`) and is the same bytes in every record (`lemma_kept_bytes`).
//! No buffer of another allocation, in any record of any plan, shares a byte with it
//! (`lemma_kept_alone`). In a plan that has it, the buffers on other tiles of its allocation share
//! no byte with it in any record (`lemma_kept_own`). Plans may still share scratch homes.
//!
//! The homes must be one list, with those of every GPU and every host, so that
//! `ranges_apart` (`check_ranges`) compares them all.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
use super::FrameFault;
use by_place::{check_file_buffer, check_kept_buffer, FoundRight, InPlaces};
/// The homes of each plan's allocations, one row for each plan.
pub use coral_collections::ragged::Ragged;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, FrameData, LinearData, VarData};
use coral_plan_dataflow::kept_stated::{
    host_cache_value_x, request_word_x, same_buffer_x, weight_file_x,
};
use vstd::prelude::*;

mod by_place;
#[cfg(verus_keep_ghost)]
use {
    super::{
        buffer_placed, params_fit, allocation_bytes, allocation_fits_range,
        allocation_ranges_disjoint, allocation_ranges_ok, lemma_in_home, placed, ranges_apart,
        AllocationRange,
    },
    coral_plan_ir::data::linears_den,
    coral_plan_dataflow::kept_stated::{
        affine_word_in, fact_word_in, host_cache_value, guarded_word_in, request_word, same_buffer,
        weight_file,
    },
    coral_spec::execution::plan_verifier::{buffer_bytes, buffer_span, tile_offset, AllocId},
    coral_spec::execution::memory::{
        byte_range, eval_linear, sum_strides, sum_terms, var_val, Addr, Args, BufferId, DeviceId,
        Linear, ParamId, Var,
    },
};

verus! {

// ---------------------------------------------------------------- Statements
/// Cell `c` of entry fact `x` of plan `q` holds a kept value: the fact stores a value, and neither
/// a request's client input nor a weight's file, nor a value that a copy finds in the host's
/// memory, whose buffer is a slot.
// verus-lint: allow(no-new-open-spec): which cells the check covers, as the row's proof names them
pub open spec fn kept_cell(d: DeploymentData, q: int, x: int, c: int) -> bool {
    &&& 0 <= x < d.plans@[q].entry@.len() && !request_word(d, q, d.plans@[q].entry@[x])
        && !weight_file(d, q, d.plans@[q].entry@[x]) && !host_cache_value(
        d,
        q,
        d.plans@[q].entry@[x],
    )
    &&& d.plans@[q].entry@[x] is Stores
    &&& 0 <= c < d.plans@[q].entry@[x]->Stores_view.cells@.len()
}

/// Cell `c` of entry fact `x` of plan `q` holds a weight's file.
// verus-lint: allow(no-new-open-spec): which cells the check covers, as the row's proof names them
pub open spec fn file_cell(d: DeploymentData, q: int, x: int, c: int) -> bool {
    &&& 0 <= x < d.plans@[q].entry@.len() && weight_file(d, q, d.plans@[q].entry@[x])
    &&& 0 <= c < d.plans@[q].entry@[x]->Stores_view.cells@.len()
}

/// The buffer of a kept cell or of a file's cell.
// verus-lint: allow(no-new-open-spec): a field of the fact
pub open spec fn kept_cell_buffer(d: DeploymentData, q: int, x: int, c: int) -> u64 {
    d.plans@[q].entry@[x]->Stores_view.cells@[c].buffer.0
}

/// A tile of constant size: no term names a parameter or a stride.
// verus-lint: allow(no-new-open-spec): two lengths
pub open spec fn constant_size(l: LinearData) -> bool {
    l.terms@.len() == 0 && l.stride_terms@.len() == 0
}

/// Buffer `b` of `f` starts where no parameter moves it (every tile of its allocation before its
/// first has a constant size), and nothing after it moves: its own tiles have constant sizes too,
/// or it runs to its allocation's last tile (a paged pool, whose last tile is the pages).
#[verifier::opaque]
pub open spec fn span_fixed(f: FrameData, b: int) -> bool {
    let x = f.buffers@[b];
    let ts = f.allocs@[x.alloc as int].tiles@;
    &&& x.alloc < f.allocs@.len() && x.first + x.count <= ts.len()
    &&& forall|k: int| 0 <= k < x.first ==> #[trigger] constant_size(ts[k])
    &&& x.first + x.count == ts.len() || forall|k: int|
        x.first <= k < x.first + x.count ==> #[trigger] constant_size(ts[k])
}

/// The size `l` is one number, the same under the parameters `f` admits and under those `g` admits:
/// it reads no coordinate, and only parameters with one value, the same in both.
#[verifier::opaque]
pub open spec fn one_size(f: FrameData, g: FrameData, l: Linear) -> bool {
    &&& l.stride_terms.len() == 0
    &&& forall|t: int| 0 <= t < l.terms.len() ==> one_term(f, g, (#[trigger] l.terms[t]).1)
}

/// `v` is a parameter with one value, the same in `f` and in `g`.
// verus-lint: allow(no-new-open-spec): one case of a variable
pub open spec fn one_term(f: FrameData, g: FrameData, v: Var) -> bool {
    v matches Var::Param(p) && p.0 < f.params@.len() && p.0 < g.params@.len()
        && f.params@[p.0 as int] == g.params@[p.0 as int] && f.params@[p.0 as int].0
        == f.params@[p.0 as int].1
}

/// Every tile of buffer `b` of `f`, and every tile before it, has one size in `f` and in `g`.
#[verifier::opaque]
pub open spec fn sizes_agree(f: FrameData, g: FrameData, b: int) -> bool {
    let x = f.buffers@[b];
    let ts = linears_den(f.allocs@[x.alloc as int].tiles@);
    forall|k: int| 0 <= k < x.first + x.count && k < ts.len() ==> one_size(f, g, #[trigger] ts[k])
}

/// **One home for buffer `b` of plan `q`**, with `a` its allocation and entry `a` of row `q` of
/// `ats` its home: it lies where no parameter moves or sizes it, every plan that has the buffer
/// puts `a` in that home and gives it the same size, and any allocation that any plan puts there is
/// `a`, of a plan that has the buffer.
#[verifier::opaque]
pub open spec fn kept_allocation_range_ok(
    d: DeploymentData,
    ats: Ragged<usize>,
    q: int,
    b: u64,
) -> bool {
    let f = d.plans@[q].frame;
    let a = f.buffers@[b as int].alloc as int;
    &&& b < f.buffers@.len() && span_fixed(f, b as int) && a < ats@[q].len()
    &&& forall|p: int|
        0 <= p < d.plans@.len() && #[trigger] same_buffer(d, q, p, b) ==> a < ats@[p].len()
            && ats@[p][a] == ats@[q][a] && sizes_agree(f, d.plans@[p].frame, b as int)
    &&& forall|p: int, a2: int|
        0 <= p < d.plans@.len() && 0 <= a2 < ats@[p].len() && #[trigger] ats@[p][a2] == ats@[q][a]
            ==> a2 == a && same_buffer(d, q, p, b)
}

/// Buffer `b` holds a word that integer entry fact `x` of plan `q` reads (a page table, an index
/// word).
// verus-lint: allow(no-new-open-spec): a bound and one fact
pub open spec fn entry_word_buffer(d: DeploymentData, q: int, x: int, b: u64) -> bool {
    0 <= x < d.plans@[q].entry@.len() && fact_word_in(d.plans@[q].entry@[x], b)
}

/// **A home of its own for buffer `b` of plan `q`**, a weight's file: it lies where no parameter
/// moves or sizes it, and no other allocation of any plan is in its home.
#[verifier::opaque]
pub open spec fn file_allocation_range_ok(
    d: DeploymentData,
    ats: Ragged<usize>,
    q: int,
    b: u64,
) -> bool {
    let f = d.plans@[q].frame;
    let a = f.buffers@[b as int].alloc as int;
    &&& b < f.buffers@.len() && span_fixed(f, b as int) && a < ats@[q].len()
    &&& forall|p: int, a2: int|
        0 <= p < d.plans@.len() && 0 <= a2 < ats@[p].len() && #[trigger] ats@[p][a2] == ats@[q][a]
            ==> p == q && a2 == a
}

/// **Every kept or weight allocation has one home**: `kept_allocation_range_ok` for the buffer of
/// every kept cell of every plan and for every buffer an integer entry fact reads (the words a
/// record carries to the next: `persistent_kept` asks one address for them), and
/// `file_allocation_range_ok` for the buffer of every cell of a weight's file.
#[verifier::opaque]
pub open spec fn kept_allocation_ranges_ok(d: DeploymentData, ats: Ragged<usize>) -> bool {
    &&& forall|q: int, x: int, c: int|
        0 <= q < d.plans@.len() && #[trigger] kept_cell(d, q, x, c) ==> kept_allocation_range_ok(
            d,
            ats,
            q,
            kept_cell_buffer(d, q, x, c),
        )
    &&& forall|q: int, x: int, c: int|
        0 <= q < d.plans@.len() && #[trigger] file_cell(d, q, x, c) ==> file_allocation_range_ok(
            d,
            ats,
            q,
            kept_cell_buffer(d, q, x, c),
        )
    &&& forall|q: int, x: int, b: u64|
        0 <= q < d.plans@.len() && #[trigger] entry_word_buffer(d, q, x, b)
            ==> kept_allocation_range_ok(d, ats, q, b)
}

/// What the check asks of buffer `b` of plan `q`: a weight's `file`, or a kept value.
spec fn asked_ok(d: DeploymentData, ats: Ragged<usize>, q: int, b: u64, file: bool) -> bool {
    if file {
        file_allocation_range_ok(d, ats, q, b)
    } else {
        kept_allocation_range_ok(d, ats, q, b)
    }
}

// ---------------------------------------------------------------- What it gives
/// A tile offset over tiles of constant size has one value under any arguments.
proof fn lemma_offset_fixed(a1: Args, a2: Args, ts: Seq<Linear>, k: nat)
    requires
        k <= ts.len(),
        forall|j: int|
            0 <= j < k ==> (#[trigger] ts[j]).terms.len() == 0 && ts[j].stride_terms.len() == 0,
    ensures
        tile_offset(a1, ts, k) == tile_offset(a2, ts, k),
    decreases k,
{
    if k > 0 {
        lemma_offset_fixed(a1, a2, ts, (k - 1) as nat);
        let l = ts[k - 1];
        reveal(sum_terms);
        reveal(sum_strides);
        assert(eval_linear(a1, Seq::empty(), l) == Some(l.constant));
        assert(eval_linear(a2, Seq::empty(), l) == Some(l.constant));
    }
}

/// A tile offset that has a value is not smaller than any offset before it.
proof fn lemma_offset_mono(args: Args, ts: Seq<Linear>, j: nat, k: nat)
    requires
        j <= k <= ts.len(),
        tile_offset(args, ts, k) is Some,
    ensures
        tile_offset(args, ts, j) matches Some(o) && o <= tile_offset(args, ts, k)->Some_0,
    decreases k,
{
    if j < k {
        lemma_offset_mono(args, ts, j, (k - 1) as nat);
    }
}

/// Buffer `b`, the same in plans `q` and `p`, has one start and one end in its allocation under any
/// arguments, when its span is fixed in `q`.
proof fn lemma_span_fixed(d: DeploymentData, q: int, p: int, b: u64, a1: Args, a2: Args)
    requires
        0 <= q < d.plans@.len(),
        0 <= p < d.plans@.len(),
        same_buffer(d, q, p, b),
        span_fixed(d.plans@[q].frame, b as int),
    ensures
        ({
            let g = d.plans@[p].frame;
            let x = g.buffers@[b as int];
            let ts = linears_den(g.allocs@[x.alloc as int].tiles@);
            &&& tile_offset(a1, ts, x.first as nat) == tile_offset(a2, ts, x.first as nat)
            &&& x.first + x.count == ts.len() || tile_offset(a1, ts, (x.first + x.count) as nat)
                == tile_offset(a2, ts, (x.first + x.count) as nat)
        }),
{
    reveal(span_fixed);
    let f = d.plans@[q].frame;
    let g = d.plans@[p].frame;
    let x = f.buffers@[b as int];
    let ts = linears_den(g.allocs@[x.alloc as int].tiles@);
    assert(ts == linears_den(f.allocs@[x.alloc as int].tiles@)) by {
        assert(g.allocs@[x.alloc as int].den() == f.allocs@[x.alloc as int].den());
    }
    assert(ts.len() == f.allocs@[x.alloc as int].tiles@.len());
    assert forall|j: int| 0 <= j < x.first implies (#[trigger] ts[j]).terms.len() == 0
        && ts[j].stride_terms.len() == 0 by {
        assert(constant_size(f.allocs@[x.alloc as int].tiles@[j]));
    }
    lemma_offset_fixed(a1, a2, ts, x.first as nat);
    if x.first + x.count != ts.len() {
        assert forall|j: int| 0 <= j < x.first + x.count implies (#[trigger] ts[j]).terms.len() == 0
            && ts[j].stride_terms.len() == 0 by {
            assert(constant_size(f.allocs@[x.alloc as int].tiles@[j]));
        }
        lemma_offset_fixed(a1, a2, ts, (x.first + x.count) as nat);
    }
}

/// **A kept buffer has one address in every record**: records of plans `after.0` and `r2.0`, both
/// with buffer `b` of plan `q`, their arguments placed over the homes.
pub proof fn lemma_kept_base(
    d: DeploymentData,
    hs: Seq<AllocationRange>,
    ats: Ragged<usize>,
    q: int,
    b: u64,
    r1: (int, Args),
    r2: (int, Args),
)
    requires
        0 <= q < d.plans@.len(),
        0 <= r1.0 < d.plans@.len() && 0 <= r2.0 < d.plans@.len(),
        kept_allocation_range_ok(d, ats, q, b),
        same_buffer(d, q, r1.0, b) && same_buffer(d, q, r2.0, b),
        placed(d.plans@[r1.0].frame, hs, ats@[r1.0], r1.1),
        placed(d.plans@[r2.0].frame, hs, ats@[r2.0], r2.1),
    ensures
        r1.1.base[BufferId(b as nat)] == r2.1.base[BufferId(b as nat)],
{
    reveal(kept_allocation_range_ok);
    reveal(placed);
    reveal(buffer_placed);
    reveal(FrameData::den);
    let ((p1, a1), (p2, a2)) = (r1, r2);
    let (g1, g2) = (d.plans@[p1].frame, d.plans@[p2].frame);
    assert(buffer_placed(g1, hs, ats@[p1], a1, b as int));
    assert(buffer_placed(g2, hs, ats@[p2], a2, b as int));
    lemma_span_fixed(d, q, p1, b, a1, a2);
    lemma_span_fixed(d, q, p2, b, a1, a2);
    let x = g1.buffers@[b as int];
    assert(g1.den().buffers[BufferId(b as nat)] == x.den());
    assert(g2.den().buffers[BufferId(b as nat)] == x.den());
    assert(g1.den().allocs[AllocId(x.alloc as nat)].tiles == linears_den(
        g1.allocs@[x.alloc as int].tiles@,
    ));
    assert(g2.den().allocs[AllocId(x.alloc as nat)].tiles == linears_den(
        g2.allocs@[x.alloc as int].tiles@,
    ));
    assert(linears_den(g1.allocs@[x.alloc as int].tiles@) == linears_den(
        g2.allocs@[x.alloc as int].tiles@,
    )) by {
        assert(g1.allocs@[x.alloc as int].den() == g2.allocs@[x.alloc as int].den());
    }
}

/// Terms of one size have one sum under the arguments that two plans admit. Both plans are compared
/// with `f`.
proof fn lemma_terms_agree(
    f: FrameData,
    g1: FrameData,
    g2: FrameData,
    a1: Args,
    a2: Args,
    l: Linear,
    n: nat,
)
    requires
        one_size(f, g1, l) && one_size(f, g2, l),
        params_fit(g1, a1) && params_fit(g2, a2),
        n <= l.terms.len(),
    ensures
        sum_terms(a1, Seq::empty(), l.terms, n) == sum_terms(a2, Seq::empty(), l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_agree(f, g1, g2, a1, a2, l, (n - 1) as nat);
        reveal(one_size);
        reveal(params_fit);
        reveal(var_val);
        assert(one_term(f, g1, l.terms[n - 1].1) && one_term(f, g2, l.terms[n - 1].1));
        let p = l.terms[n - 1].1->Param_0;
        let (r1, r2) = (g1.params@[p.0 as int], g2.params@[p.0 as int]);
        assert(p == ParamId(p.0 as int as nat));
        assert(a1.ints[p] == r1.0 && a2.ints[p] == r2.0);
    }
}

/// Tiles of one size end at one offset under the arguments that two plans admit. Both plans are
/// compared with `f`.
proof fn lemma_offsets_agree(
    f: FrameData,
    g1: FrameData,
    g2: FrameData,
    a1: Args,
    a2: Args,
    ts: Seq<Linear>,
    k: nat,
)
    requires
        k <= ts.len(),
        forall|j: int| 0 <= j < k ==> one_size(f, g1, #[trigger] ts[j]) && one_size(f, g2, ts[j]),
        params_fit(g1, a1) && params_fit(g2, a2),
    ensures
        tile_offset(a1, ts, k) == tile_offset(a2, ts, k),
    decreases k,
{
    if k > 0 {
        lemma_offsets_agree(f, g1, g2, a1, a2, ts, (k - 1) as nat);
        let l = ts[k - 1];
        assert(one_size(f, g1, l));
        lemma_terms_agree(f, g1, g2, a1, a2, l, l.terms.len());
        reveal(one_size);
        reveal_with_fuel(sum_strides, 1);
        assert(eval_linear(a1, Seq::empty(), l) == eval_linear(a2, Seq::empty(), l));
    }
}

/// **A kept buffer has one address and is the same bytes in every record**, also a page pool. The
/// records are of plans `after.0` and `r2.0`, both with buffer `b` of plan `q`, and the arguments
/// of each are placed over its homes `.2`. The two lists of homes may differ, as in the name of an
/// inbox, but not in the kept home.
pub proof fn lemma_kept_bytes(
    d: DeploymentData,
    ats: Ragged<usize>,
    q: int,
    b: u64,
    r1: (int, Args, Seq<AllocationRange>),
    r2: (int, Args, Seq<AllocationRange>),
)
    requires
        0 <= q < d.plans@.len(),
        0 <= r1.0 < d.plans@.len() && 0 <= r2.0 < d.plans@.len(),
        kept_allocation_range_ok(d, ats, q, b),
        same_buffer(d, q, r1.0, b) && same_buffer(d, q, r2.0, b),
        placed(d.plans@[r1.0].frame, r1.2, ats@[r1.0], r1.1),
        placed(d.plans@[r2.0].frame, r2.2, ats@[r2.0], r2.1),
        ({
            let h = ats@[q][d.plans@[q].frame.buffers@[b as int].alloc as int] as int;
            r1.2[h] == r2.2[h]
        }),
    ensures
        r1.1.base[BufferId(b as nat)] == r2.1.base[BufferId(b as nat)],
        buffer_bytes(r1.1, d.plans@[r1.0].frame.den(), BufferId(b as nat)) == buffer_bytes(
            r2.1,
            d.plans@[r2.0].frame.den(),
            BufferId(b as nat),
        ),
{
    let ((p1, a1, hs1), (p2, a2, hs2)) = (r1, r2);
    let (f, g1, g2) = (d.plans@[q].frame, d.plans@[p1].frame, d.plans@[p2].frame);
    let x = f.buffers@[b as int];
    let ts = linears_den(f.allocs@[x.alloc as int].tiles@);
    lemma_placed_bytes(g1, hs1, ats@[p1], a1, b as int);
    lemma_placed_bytes(g2, hs2, ats@[p2], a2, b as int);
    assert(ats@[p1][x.alloc as int] == ats@[q][x.alloc as int] && ats@[p2][x.alloc as int]
        == ats@[q][x.alloc as int]) by {
        reveal(kept_allocation_range_ok);
    }
    assert(linears_den(g1.allocs@[x.alloc as int].tiles@) == ts && linears_den(
        g2.allocs@[x.alloc as int].tiles@,
    ) == ts) by {
        assert(g1.allocs@[x.alloc as int].den() == f.allocs@[x.alloc as int].den());
        assert(g2.allocs@[x.alloc as int].den() == f.allocs@[x.alloc as int].den());
    }
    assert(params_fit(g1, a1) && params_fit(g2, a2)) by {
        reveal(placed);
    }
    let end = (x.first + x.count) as nat;
    assert(end <= ts.len() && forall|j: int|
        0 <= j < end ==> one_size(f, g1, #[trigger] ts[j]) && one_size(f, g2, ts[j])) by {
        reveal(kept_allocation_range_ok);
        reveal(span_fixed);
        reveal(sizes_agree);
    }
    lemma_offsets_agree(f, g1, g2, a1, a2, ts, x.first as nat);
    lemma_offsets_agree(f, g1, g2, a1, a2, ts, end);
}

/// **No other allocation shares a byte with a kept buffer**: buffer `b2` of a record of plan `r2.0`
/// shares no byte with buffer `b` (of plan `q`) in a record of plan `after.0`, both placed over the
/// homes, unless plan `r2.0` has the kept buffer and `b2` lies in its allocation there
/// (`lemma_kept_own`). Allocation numbers alone say nothing across plans.
pub proof fn lemma_kept_alone(
    d: DeploymentData,
    hs: Seq<AllocationRange>,
    ats: Ragged<usize>,
    kb: (int, u64),
    r1: (int, Args),
    r2: (int, Args),
    b2: u64,
)
    requires
        0 <= kb.0 < d.plans@.len(),
        0 <= r1.0 < d.plans@.len() && 0 <= r2.0 < d.plans@.len(),
        ranges_apart(hs),
        kept_allocation_range_ok(d, ats, kb.0, kb.1),
        same_buffer(d, kb.0, r1.0, kb.1),
        allocation_ranges_ok(d.plans@[r1.0].frame, hs, ats@[r1.0]),
        allocation_ranges_ok(d.plans@[r2.0].frame, hs, ats@[r2.0]),
        placed(d.plans@[r1.0].frame, hs, ats@[r1.0], r1.1),
        placed(d.plans@[r2.0].frame, hs, ats@[r2.0], r2.1),
        b2 < d.plans@[r2.0].frame.buffers@.len(),
        !(same_buffer(d, kb.0, r2.0, kb.1) && d.plans@[r2.0].frame.buffers@[b2 as int].alloc
            == d.plans@[kb.0].frame.buffers@[kb.1 as int].alloc),
    ensures
        buffer_bytes(r1.1, d.plans@[r1.0].frame.den(), BufferId(kb.1 as nat)).disjoint(
            buffer_bytes(r2.1, d.plans@[r2.0].frame.den(), BufferId(b2 as nat)),
        ),
{
    let (q, b) = kb;
    let ((p1, a1), (p2, a2)) = (r1, r2);
    let (g1, g2) = (d.plans@[p1].frame, d.plans@[p2].frame);
    let al = d.plans@[q].frame.buffers@[b as int].alloc as int;
    let al2 = g2.buffers@[b2 as int].alloc as int;
    assert(al2 < ats@[p2].len()) by {
        lemma_alloc_listed(g2, hs, ats@[p2], a2, b2);
    }
    assert(ats@[p1][al] == ats@[q][al] && ats@[p2][al2] != ats@[q][al]
        && g1.buffers@[b as int].alloc as int == al) by {
        reveal(kept_allocation_range_ok);
    }
    assert(b < g1.buffers@.len());
    lemma_homes_miss(hs, (g1, ats@[p1], a1, b), (g2, ats@[p2], a2, b2));
}

/// **Nothing else shares a byte with a weight's file**: buffer `kb.1` of a record of plan `kb.0`, a
/// file's, shares no byte with buffer `b2` of any record of plan `r2.0`, both placed over the
/// homes, unless `b2` lies in the file's allocation, in its plan.
pub proof fn lemma_file_alone(
    d: DeploymentData,
    hs: Seq<AllocationRange>,
    ats: Ragged<usize>,
    kb: (int, u64),
    a1: Args,
    r2: (int, Args),
    b2: u64,
)
    requires
        0 <= kb.0 < d.plans@.len() && 0 <= r2.0 < d.plans@.len(),
        ranges_apart(hs),
        file_allocation_range_ok(d, ats, kb.0, kb.1),
        allocation_ranges_ok(d.plans@[kb.0].frame, hs, ats@[kb.0]),
        allocation_ranges_ok(d.plans@[r2.0].frame, hs, ats@[r2.0]),
        placed(d.plans@[kb.0].frame, hs, ats@[kb.0], a1),
        placed(d.plans@[r2.0].frame, hs, ats@[r2.0], r2.1),
        b2 < d.plans@[r2.0].frame.buffers@.len(),
        !(r2.0 == kb.0 && d.plans@[r2.0].frame.buffers@[b2 as int].alloc
            == d.plans@[kb.0].frame.buffers@[kb.1 as int].alloc),
    ensures
        buffer_bytes(a1, d.plans@[kb.0].frame.den(), BufferId(kb.1 as nat)).disjoint(
            buffer_bytes(r2.1, d.plans@[r2.0].frame.den(), BufferId(b2 as nat)),
        ),
{
    let ((q, b), (p2, a2)) = (kb, r2);
    let (f, g2) = (d.plans@[q].frame, d.plans@[p2].frame);
    let al2 = g2.buffers@[b2 as int].alloc as int;
    assert(al2 < ats@[p2].len()) by {
        lemma_alloc_listed(g2, hs, ats@[p2], a2, b2);
    }
    assert(b < f.buffers@.len() && ats@[p2][al2] != ats@[q][f.buffers@[b as int].alloc as int]) by {
        reveal(file_allocation_range_ok);
    }
    lemma_homes_miss(hs, (f, ats@[q], a1, b), (g2, ats@[p2], a2, b2));
}

/// A placed buffer's allocation has an entry in its plan's list of homes.
proof fn lemma_alloc_listed(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    b: u64,
)
    requires
        allocation_ranges_ok(f, hs, at),
        placed(f, hs, at, args),
        b < f.buffers@.len(),
    ensures
        f.buffers@[b as int].alloc < at.len() && at[f.buffers@[b as int].alloc as int] < hs.len(),
{
    reveal(placed);
    reveal(buffer_placed);
    reveal(allocation_ranges_ok);
    assert(buffer_placed(f, hs, at, args, b as int));
    assert(allocation_fits_range(f, hs, at, f.buffers@[b as int].alloc as int));
}

/// Two buffers whose allocations have different homes share no byte. Each is a frame, its homes,
/// its record's arguments and the buffer's number.
proof fn lemma_homes_miss(
    hs: Seq<AllocationRange>,
    x: (FrameData, Seq<usize>, Args, u64),
    y: (FrameData, Seq<usize>, Args, u64),
)
    requires
        ranges_apart(hs),
        allocation_ranges_ok(x.0, hs, x.1) && placed(x.0, hs, x.1, x.2) && x.3 < x.0.buffers@.len(),
        allocation_ranges_ok(y.0, hs, y.1) && placed(y.0, hs, y.1, y.2) && y.3 < y.0.buffers@.len(),
        x.1[x.0.buffers@[x.3 as int].alloc as int] != y.1[y.0.buffers@[y.3 as int].alloc as int],
    ensures
        buffer_bytes(x.2, x.0.den(), BufferId(x.3 as nat)).disjoint(
            buffer_bytes(y.2, y.0.den(), BufferId(y.3 as nat)),
        ),
{
    let ((g1, at1, a1, b), (g2, at2, a2, b2)) = (x, y);
    lemma_alloc_listed(g1, hs, at1, a1, b);
    lemma_alloc_listed(g2, hs, at2, a2, b2);
    lemma_in_home(g1, hs, at1, a1, b as int);
    lemma_in_home(g2, hs, at2, a2, b2 as int);
    reveal(ranges_apart);
    let (h, h2) = (
        at1[g1.buffers@[b as int].alloc as int],
        at2[g2.buffers@[b2 as int].alloc as int],
    );
    let (e1, e2) = (allocation_bytes(hs[h as int]), allocation_bytes(hs[h2 as int]));
    if h < h2 {
        assert(allocation_ranges_disjoint(hs[h as int], hs[h2 as int]));
    } else {
        assert(allocation_ranges_disjoint(hs[h2 as int], hs[h as int]));
    }
    assert(e1.disjoint(e2));
    let (s1, s2) = (
        buffer_bytes(a1, g1.den(), BufferId(b as nat)),
        buffer_bytes(a2, g2.den(), BufferId(b2 as nat)),
    );
    assert forall|x| s1.contains(x) implies !s2.contains(x) by {
        assert(e1.contains(x));
    }
}

/// One placed buffer's bytes: its two tile offsets have values, it starts at its home's first byte
/// plus the first, and its bytes are the range between.
proof fn lemma_placed_bytes(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    b: int,
)
    requires
        placed(f, hs, at, args),
        0 <= b < f.buffers@.len(),
    ensures
        ({
            let x = f.buffers@[b];
            let ts = linears_den(f.allocs@[x.alloc as int].tiles@);
            let h = hs[at[x.alloc as int] as int];
            &&& tile_offset(args, ts, x.first as nat) matches Some(lo)
            &&& tile_offset(args, ts, (x.first + x.count) as nat) matches Some(hi)
            &&& lo <= hi
            &&& args.base[BufferId(b as nat)].device == DeviceId(h.device as nat)
            &&& args.base[BufferId(b as nat)].offset == h.first + lo
            &&& buffer_bytes(args, f.den(), BufferId(b as nat)) == byte_range(
                args.base[BufferId(b as nat)],
                (hi - lo) as nat,
            )
        }),
{
    reveal(placed);
    reveal(buffer_placed);
    reveal(FrameData::den);
    assert(buffer_placed(f, hs, at, args, b));
    let x = f.buffers@[b];
    assert(f.den().buffers[BufferId(b as nat)] == x.den());
    assert(f.den().allocs[AllocId(x.alloc as nat)].tiles == linears_den(
        f.allocs@[x.alloc as int].tiles@,
    ));
}

/// Two byte ranges on one device share no byte if one ends before the other starts, or if the
/// second is empty.
proof fn lemma_ranges_miss(b1: Addr, n1: nat, b2: Addr, n2: nat)
    requires
        b1.device == b2.device,
        b1.offset + n1 <= b2.offset || b2.offset + n2 <= b1.offset || n2 == 0,
    ensures
        byte_range(b1, n1).disjoint(byte_range(b2, n2)),
{
}

/// Two runs of tiles of one allocation that share no tile: under `args` the one on the earlier
/// tiles ends at or before the offset where the other starts, or the second run is empty.
proof fn lemma_runs_apart(args: Args, ts: Seq<Linear>, x: (nat, nat), y: (nat, nat))
    requires
        x.0 + x.1 <= ts.len() && y.0 + y.1 <= ts.len(),
        y.0 + y.1 <= x.0 || x.0 + x.1 <= y.0,
        tile_offset(args, ts, x.0 + x.1) is Some,
        tile_offset(args, ts, y.0 + y.1) is Some,
    ensures
        ({
            let (lo, hi) = (
                tile_offset(args, ts, x.0)->Some_0,
                tile_offset(args, ts, x.0 + x.1)->Some_0,
            );
            let (lo3, hi3) = (
                tile_offset(args, ts, y.0)->Some_0,
                tile_offset(args, ts, y.0 + y.1)->Some_0,
            );
            ||| y.0 + y.1 <= x.0 && hi3 <= lo
            ||| x.0 + x.1 <= y.0 && x.0 + x.1 != ts.len() && hi <= lo3
            ||| y.1 == 0
        }),
{
    lemma_offset_mono(args, ts, x.0, x.0 + x.1);
    lemma_offset_mono(args, ts, y.0, y.0 + y.1);
    if x.0 + x.1 <= y.0 {
        if x.0 + x.1 != ts.len() {
            lemma_offset_mono(args, ts, x.0 + x.1, y.0);
        }
    } else {
        lemma_offset_mono(args, ts, y.0 + y.1, x.0);
    }
}

/// Two runs of tiles of one allocation that share no tile share no byte, though each is of another
/// record: `x` under `a.0`, `y` under `a.1`. Run `x` starts at the same offset in both records, and
/// also ends at the same offset unless it runs to the allocation's end. `base`: where each run
/// starts.
proof fn lemma_runs_miss(
    ts: Seq<Linear>,
    a: (Args, Args),
    x: (nat, nat),
    y: (nat, nat),
    base: (Addr, Addr),
)
    requires
        x.0 + x.1 <= ts.len() && y.0 + y.1 <= ts.len(),
        y.0 + y.1 <= x.0 || x.0 + x.1 <= y.0,
        tile_offset(a.0, ts, x.0) == tile_offset(a.1, ts, x.0),
        x.0 + x.1 == ts.len() || tile_offset(a.0, ts, x.0 + x.1) == tile_offset(a.1, ts, x.0 + x.1),
        tile_offset(a.1, ts, x.0 + x.1) is Some && tile_offset(a.1, ts, y.0 + y.1) is Some,
        base.0.device == base.1.device,
        base.1.offset - tile_offset(a.1, ts, y.0)->Some_0 == base.0.offset - tile_offset(
            a.1,
            ts,
            x.0,
        )->Some_0,
        tile_offset(a.0, ts, x.0)->Some_0 <= tile_offset(a.0, ts, x.0 + x.1)->Some_0,
        tile_offset(a.1, ts, y.0)->Some_0 <= tile_offset(a.1, ts, y.0 + y.1)->Some_0,
    ensures
        byte_range(
            base.0,
            (tile_offset(a.0, ts, x.0 + x.1)->Some_0 - tile_offset(a.0, ts, x.0)->Some_0) as nat,
        ).disjoint(
            byte_range(
                base.1,
                (tile_offset(a.1, ts, y.0 + y.1)->Some_0 - tile_offset(
                    a.1,
                    ts,
                    y.0,
                )->Some_0) as nat,
            ),
        ),
{
    lemma_runs_apart(a.1, ts, x, y);
    let (lo, hi) = (tile_offset(a.0, ts, x.0)->Some_0, tile_offset(a.0, ts, x.0 + x.1)->Some_0);
    let (lo3, hi3) = (tile_offset(a.1, ts, y.0)->Some_0, tile_offset(a.1, ts, y.0 + y.1)->Some_0);
    lemma_ranges_miss(base.0, (hi - lo) as nat, base.1, (hi3 - lo3) as nat);
}

/// **The other buffers of a kept allocation share no byte with the kept buffer.** Buffer `b3` of a
/// record of plan `r2.0`, which has the kept buffer `b` (of plan `q`), lies in its allocation on
/// other tiles. It shares no byte with `b` as a record of plan `after.0` placed it. The kept buffer
/// starts at the same place in every record, so a buffer on tiles before it ends before it. It also
/// ends at the same place, unless it runs to the end of the allocation, and then no tile follows.
///
/// This lemma does not cover buffers that overlap its tiles, such as the other layers of a page
/// pool. Their writes stay at their own place in each page, apart from this buffer's place, by the
/// plan verifier's `cache_writes_at_slots`.
pub proof fn lemma_kept_own(
    d: DeploymentData,
    hs: Seq<AllocationRange>,
    ats: Ragged<usize>,
    kb: (int, u64),
    r1: (int, Args),
    r2: (int, Args),
    b3: u64,
)
    requires
        0 <= kb.0 < d.plans@.len(),
        0 <= r1.0 < d.plans@.len() && 0 <= r2.0 < d.plans@.len(),
        kept_allocation_range_ok(d, ats, kb.0, kb.1),
        same_buffer(d, kb.0, r1.0, kb.1) && same_buffer(d, kb.0, r2.0, kb.1),
        placed(d.plans@[r1.0].frame, hs, ats@[r1.0], r1.1),
        placed(d.plans@[r2.0].frame, hs, ats@[r2.0], r2.1),
        b3 < d.plans@[r2.0].frame.buffers@.len(),
        d.plans@[r2.0].frame.buffers@[b3 as int].alloc
            == d.plans@[kb.0].frame.buffers@[kb.1 as int].alloc,
        d.plans@[r2.0].frame.buffers@[b3 as int].first
            + d.plans@[r2.0].frame.buffers@[b3 as int].count
            <= d.plans@[kb.0].frame.buffers@[kb.1 as int].first
            || d.plans@[kb.0].frame.buffers@[kb.1 as int].first
            + d.plans@[kb.0].frame.buffers@[kb.1 as int].count
            <= d.plans@[r2.0].frame.buffers@[b3 as int].first,
    ensures
        buffer_bytes(r1.1, d.plans@[r1.0].frame.den(), BufferId(kb.1 as nat)).disjoint(
            buffer_bytes(r2.1, d.plans@[r2.0].frame.den(), BufferId(b3 as nat)),
        ),
{
    let ((q, b), (p1, a1), (p2, a2)) = (kb, r1, r2);
    let (g1, g2) = (d.plans@[p1].frame, d.plans@[p2].frame);
    let (x, y) = (g2.buffers@[b as int], g2.buffers@[b3 as int]);
    let ts = linears_den(g2.allocs@[x.alloc as int].tiles@);
    assert(g1.buffers@[b as int] == x && linears_den(g1.allocs@[x.alloc as int].tiles@) == ts) by {
        assert(g1.allocs@[x.alloc as int].den() == g2.allocs@[x.alloc as int].den());
    }
    assert(x.first + x.count <= ts.len() && y.first + y.count <= ts.len()) by {
        reveal(placed);
        assert(buffer_placed(g2, hs, ats@[p2], a2, b as int));
        assert(buffer_placed(g2, hs, ats@[p2], a2, b3 as int));
        reveal(buffer_placed);
    }
    let (rx, ry) = ((x.first as nat, x.count as nat), (y.first as nat, y.count as nat));
    assert(tile_offset(a1, ts, rx.0) == tile_offset(a2, ts, rx.0) && (rx.0 + rx.1 == ts.len()
        || tile_offset(a1, ts, rx.0 + rx.1) == tile_offset(a2, ts, rx.0 + rx.1))) by {
        assert(span_fixed(d.plans@[q].frame, b as int)) by {
            reveal(kept_allocation_range_ok);
        }
        lemma_span_fixed(d, q, p2, b, a1, a2);
    }
    let (base, base3) = (a2.base[BufferId(b as nat)], a2.base[BufferId(b3 as nat)]);
    assert(a1.base[BufferId(b as nat)] == base) by {
        lemma_kept_base(d, hs, ats, q, b, r1, r2);
    }
    lemma_placed_bytes(g1, hs, ats@[p1], a1, b as int);
    lemma_placed_bytes(g2, hs, ats@[p2], a2, b as int);
    lemma_placed_bytes(g2, hs, ats@[p2], a2, b3 as int);
    lemma_runs_miss(ts, (a1, a2), rx, ry, (base, base3));
}

// ---------------------------------------------------------------- The check
/// `span_fixed`, checked: every tile before buffer `b` of `f` has a constant size, and so do its
/// own tiles unless it runs to its allocation's last tile.
fn check_span_fixed(f: &FrameData, b: usize) -> (r: bool)
    requires
        b < f.buffers@.len(),
    ensures
        r ==> span_fixed(*f, b as int),
{
    reveal(span_fixed);
    let x = &f.buffers[b];
    if x.alloc >= f.allocs.len() as u64 || x.first > f.allocs[x.alloc as usize].tiles.len() as u64
        || x.count > f.allocs[x.alloc as usize].tiles.len() as u64 - x.first {
        return false;
    }
    let ts = &f.allocs[x.alloc as usize].tiles;
    let end = (x.first + x.count) as usize;
    // Up to the buffer's end if it stops short of the allocation's end, and otherwise only up to
    // its start.
    let upto = if end == ts.len() {
        x.first as usize
    } else {
        end
    };
    let mut k: usize = 0;
    while k < upto
        invariant
            end == x.first + x.count <= ts@.len(),
            upto == (if end == ts@.len() {
                x.first as int
            } else {
                end as int
            }),
            k <= upto,
            *ts == f.allocs@[x.alloc as int].tiles,
            forall|j: int| 0 <= j < k ==> #[trigger] constant_size(ts@[j]),
        decreases upto - k,
    {
        if ts[k].terms.len() != 0 || ts[k].stride_terms.len() != 0 {
            return false;
        }
        k += 1;
    }
    true
}

/// `one_size`, checked.
fn check_one_size(f: &FrameData, g: &FrameData, l: &LinearData) -> (r: bool)
    ensures
        r ==> one_size(*f, *g, l.den()),
{
    reveal(one_size);
    if l.stride_terms.len() != 0 {
        return false;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|i: int| 0 <= i < t ==> one_term(*f, *g, (#[trigger] l.den().terms[i]).1),
        decreases l.terms@.len() - t,
    {
        let VarData::Param(p) = l.terms[t].1 else {
            return false;
        };
        if p.0 >= f.params.len() as u64 || p.0 >= g.params.len() as u64 {
            return false;
        }
        let (x, y) = (f.params[p.0 as usize], g.params[p.0 as usize]);
        if x.0 != x.1 || x.0 != y.0 || x.1 != y.1 {
            return false;
        }
        assert(l.den().terms[t as int].1 == Var::Param(ParamId(p.0 as nat)));
        t += 1;
    }
    assert(l.den().stride_terms.len() == 0);
    true
}

/// `sizes_agree`, checked.
fn check_sizes_agree(f: &FrameData, g: &FrameData, b: usize) -> (r: bool)
    requires
        b < f.buffers@.len(),
        span_fixed(*f, b as int),
    ensures
        r ==> sizes_agree(*f, *g, b as int),
{
    reveal(span_fixed);
    let x = &f.buffers[b];
    // Each number is below a list's length, so its cast keeps it.
    assert(x.alloc < f.allocs.len());
    let ts = &f.allocs[x.alloc as usize].tiles;
    assert(x.first + x.count <= ts.len());
    let end = (x.first + x.count) as usize;
    let mut k: usize = 0;
    while k < end
        invariant
            k <= end == x.first + x.count <= ts@.len(),
            forall|j: int| 0 <= j < k ==> one_size(*f, *g, #[trigger] linears_den(ts@)[j]),
        decreases end - k,
    {
        if !check_one_size(f, g, &ts[k]) {
            return false;
        }
        assert(linears_den(ts@)[k as int] == ts@[k as int].den());
        k += 1;
    }
    proof {
        reveal(sizes_agree);
    }
    true
}

/// Every buffer that has a word of `a` has one home.
fn check_affine_words(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    places: &InPlaces,
    asked: &mut FoundRight,
    q: usize,
    a: &AffineData,
) -> (r: Result<(), FrameFault>)
    requires
        q < d.plans@.len(),
        ats@.len() == d.plans@.len(),
        places.of(*ats) && old(asked).of(*d, *ats),
    ensures
        final(asked).of(*d, *ats),
        r is Ok ==> forall|b: u64| #[trigger]
            affine_word_in(*a, b) ==> kept_allocation_range_ok(*d, *ats, q as int, b),
{
    let mut w: usize = 0;
    while w < a.words.len()
        invariant
            q < d.plans@.len(),
            ats@.len() == d.plans@.len(),
            places.of(*ats) && asked.of(*d, *ats),
            w <= a.words@.len(),
            forall|w2: int|
                0 <= w2 < w ==> kept_allocation_range_ok(
                    *d,
                    *ats,
                    q as int,
                    (#[trigger] a.words@[w2]).1.buffer.0,
                ),
        decreases a.words@.len() - w,
    {
        check_kept_buffer(d, ats, places, asked, q, a.words[w].1.buffer.0)?;
        w += 1;
    }
    proof {
        reveal(affine_word_in);
    }
    Ok(())
}

/// Every buffer that has a word of a guarded term has one home.
fn check_guarded_words(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    places: &InPlaces,
    asked: &mut FoundRight,
    q: usize,
    gs: &[AffineData],
    v: &AffineData,
) -> (r: Result<(), FrameFault>)
    requires
        q < d.plans@.len(),
        ats@.len() == d.plans@.len(),
        places.of(*ats) && old(asked).of(*d, *ats),
    ensures
        final(asked).of(*d, *ats),
        r is Ok ==> forall|b: u64| #[trigger]
            guarded_word_in(gs@, *v, b) ==> kept_allocation_range_ok(*d, *ats, q as int, b),
{
    check_affine_words(d, ats, places, asked, q, v)?;
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            q < d.plans@.len(),
            ats@.len() == d.plans@.len(),
            places.of(*ats) && asked.of(*d, *ats),
            k <= gs@.len(),
            forall|k2: int, b: u64|
                0 <= k2 < k && #[trigger] affine_word_in(gs@[k2], b) ==> kept_allocation_range_ok(
                    *d,
                    *ats,
                    q as int,
                    b,
                ),
        decreases gs@.len() - k,
    {
        check_affine_words(d, ats, places, asked, q, &gs[k])?;
        k += 1;
    }
    proof {
        reveal(guarded_word_in);
    }
    Ok(())
}

/// Every buffer from which an integer fact reads a word has one home.
fn check_fact_words(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    places: &InPlaces,
    asked: &mut FoundRight,
    q: usize,
    a: &AssertData,
) -> (r: Result<(), FrameFault>)
    requires
        q < d.plans@.len(),
        ats@.len() == d.plans@.len(),
        places.of(*ats) && old(asked).of(*d, *ats),
    ensures
        final(asked).of(*d, *ats),
        r is Ok ==> forall|b: u64| #[trigger]
            fact_word_in(*a, b) ==> kept_allocation_range_ok(*d, *ats, q as int, b),
{
    match a {
        AssertData::Stores { .. } => {},
        AssertData::AllHold { guards, conclusion, .. } => {
            check_guarded_words(d, ats, places, asked, q, guards, conclusion)?;
        },
        AssertData::Distinct { guards, value, .. } => {
            check_guarded_words(d, ats, places, asked, q, guards, value)?;
        },
        AssertData::Apart { left, right } => {
            check_guarded_words(d, ats, places, asked, q, &left.guards, &left.value)?;
            check_guarded_words(d, ats, places, asked, q, &right.guards, &right.value)?;
        },
    }
    Ok(())
}

/// **Every kept or weight allocation has one home** (`kept_allocation_ranges_ok`), checked once
/// when the session opens, after the homes of each plan (`check_allocation_ranges`). Row `p` of
/// `ats` gives the number of the home of each allocation of plan `p`. Refused by name: a kept
/// buffer after a tile whose size a parameter sets (`KeptMoves`), a plan that has the buffer in
/// another home (`KeptElsewhere`) or in another size (`KeptSize`), and another allocation in its
/// home (`KeptRangeShared`). For a weight's file only the first and the last apply. A buffer from
/// which an integer entry fact reads a word is checked as a kept one. Which allocations lie in a
/// home is listed once, and a buffer is asked once for all plans that have it (`by_place`).
/// `homes`: the number of homes that the session has. A kept buffer whose allocation has none of
/// them is refused (`KeptMoves`).
pub fn check_kept_allocation_ranges(d: &DeploymentData, ats: &Ragged<usize>, homes: usize) -> (r:
    Result<(), FrameFault>)
    requires
        ats@.len() == d.plans@.len(),
    ensures
        r is Ok ==> kept_allocation_ranges_ok(*d, *ats),
{
    let places = InPlaces::list(ats, homes);
    let mut asked = FoundRight::nothing(Ghost(*d), Ghost(*ats));
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            ats@.len() == d.plans@.len(),
            places.of(*ats) && asked.of(*d, *ats),
            q <= d.plans@.len(),
            forall|q2: int, x: int, c: int|
                0 <= q2 < q && #[trigger] kept_cell(*d, q2, x, c) ==> kept_allocation_range_ok(
                    *d,
                    *ats,
                    q2,
                    kept_cell_buffer(*d, q2, x, c),
                ),
            forall|q2: int, x: int, c: int|
                0 <= q2 < q && #[trigger] file_cell(*d, q2, x, c) ==> file_allocation_range_ok(
                    *d,
                    *ats,
                    q2,
                    kept_cell_buffer(*d, q2, x, c),
                ),
            forall|q2: int, x: int, b: u64|
                0 <= q2 < q && #[trigger] entry_word_buffer(*d, q2, x, b)
                    ==> kept_allocation_range_ok(*d, *ats, q2, b),
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < es.len()
            invariant
                ats@.len() == d.plans@.len(),
                places.of(*ats) && asked.of(*d, *ats),
                q < d.plans@.len(),
                *es == d.plans@[q as int].entry,
                x <= es@.len(),
                forall|q2: int, x2: int, c: int|
                    0 <= q2 < q && #[trigger] kept_cell(*d, q2, x2, c) ==> kept_allocation_range_ok(
                        *d,
                        *ats,
                        q2,
                        kept_cell_buffer(*d, q2, x2, c),
                    ),
                forall|x2: int, c: int|
                    0 <= x2 < x && #[trigger] kept_cell(*d, q as int, x2, c)
                        ==> kept_allocation_range_ok(
                        *d,
                        *ats,
                        q as int,
                        kept_cell_buffer(*d, q as int, x2, c),
                    ),
                forall|q2: int, x2: int, c: int|
                    0 <= q2 < q && #[trigger] file_cell(*d, q2, x2, c) ==> file_allocation_range_ok(
                        *d,
                        *ats,
                        q2,
                        kept_cell_buffer(*d, q2, x2, c),
                    ),
                forall|x2: int, c: int|
                    0 <= x2 < x && #[trigger] file_cell(*d, q as int, x2, c)
                        ==> file_allocation_range_ok(
                        *d,
                        *ats,
                        q as int,
                        kept_cell_buffer(*d, q as int, x2, c),
                    ),
                forall|q2: int, x2: int, b: u64|
                    0 <= q2 < q && #[trigger] entry_word_buffer(*d, q2, x2, b)
                        ==> kept_allocation_range_ok(*d, *ats, q2, b),
                forall|x2: int, b: u64|
                    0 <= x2 < x && #[trigger] entry_word_buffer(*d, q as int, x2, b)
                        ==> kept_allocation_range_ok(*d, *ats, q as int, b),
            decreases es@.len() - x,
        {
            let mut steps: u64 = 0;
            match &es[x] {
                AssertData::Stores { view, .. } => {
                    if request_word_x(d, q, &es[x], &mut steps) || (!weight_file_x(
                        d,
                        q,
                        &es[x],
                        &mut steps,
                    ) && host_cache_value_x(d, q, &es[x], &mut steps)) {
                        assert(forall|c: int| !#[trigger] kept_cell(*d, q as int, x as int, c));
                        assert(forall|c: int| !#[trigger] file_cell(*d, q as int, x as int, c));
                    } else {
                        let file = weight_file_x(d, q, &es[x], &mut steps);
                        let mut c: usize = 0;
                        while c < view.cells.len()
                            invariant
                                ats@.len() == d.plans@.len(),
                                places.of(*ats) && asked.of(*d, *ats),
                                q < d.plans@.len(),
                                c <= view.cells@.len(),
                                forall|c2: int|
                                    0 <= c2 < c ==> asked_ok(
                                        *d,
                                        *ats,
                                        q as int,
                                        #[trigger] view.cells@[c2].buffer.0,
                                        file,
                                    ),
                            decreases view.cells@.len() - c,
                        {
                            let b = view.cells[c].buffer.0;
                            if file {
                                check_file_buffer(d, ats, &places, q, b)?;
                            } else {
                                check_kept_buffer(d, ats, &places, &mut asked, q, b)?;
                            }
                            c += 1;
                        }
                        assert forall|c2: int| #[trigger]
                            kept_cell(*d, q as int, x as int, c2) implies kept_allocation_range_ok(
                            *d,
                            *ats,
                            q as int,
                            kept_cell_buffer(*d, q as int, x as int, c2),
                        ) by {
                            assert(kept_cell_buffer(*d, q as int, x as int, c2)
                                == view.cells@[c2].buffer.0);
                        }
                        assert forall|c2: int| #[trigger]
                            file_cell(*d, q as int, x as int, c2) implies file_allocation_range_ok(
                            *d,
                            *ats,
                            q as int,
                            kept_cell_buffer(*d, q as int, x as int, c2),
                        ) by {
                            assert(kept_cell_buffer(*d, q as int, x as int, c2)
                                == view.cells@[c2].buffer.0);
                        }
                    }
                },
                _ => {
                    assert(forall|c: int| !#[trigger] kept_cell(*d, q as int, x as int, c));
                    assert(forall|c: int| !#[trigger] file_cell(*d, q as int, x as int, c));
                },
            }
            check_fact_words(d, ats, &places, &mut asked, q, &es[x])?;
            assert forall|b: u64| #[trigger]
                entry_word_buffer(*d, q as int, x as int, b) implies kept_allocation_range_ok(
                *d,
                *ats,
                q as int,
                b,
            ) by {
                assert(fact_word_in(es@[x as int], b));
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(kept_allocation_ranges_ok);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests;
