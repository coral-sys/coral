//! **Where a record's buffers are, and that its arguments fit its plan** (`args_ok`).
//!
//! The session places memory once, when it opens: a list of homes, no two of which share a byte
//! ([`check_ranges`]), and for each plan the home of each of its allocations
//! ([`check_allocation_ranges`]). Two plans may share a home, as they must for the persistent
//! tables; two allocations of one plan may not.
//!
//! A record brings the parameters, and [`frame_of`] gives its arguments: a buffer starts at its
//! home's first byte plus the tiles before it, whose sizes may depend on the parameters. It
//! refuses, by name, a parameter outside the range that the plan was verified for, and an
//! allocation larger than its home. The arguments it returns fit the plan's frame
//! (`lemma_placed_args`, `lemma_record_args`), and each buffer's bytes are in its home, so a record
//! can touch only memory that the homes own.
pub use fault::FrameFault;

pub mod again;
pub mod fixed;
pub mod opened;

use coral_collections::ragged::Ragged;
use coral_plan_analysis::args::linear_ints;
use coral_plan_ir::data::{AllocData, FrameData};
use coral_plan_ir::place::buffer_ok;
use coral_runtime_plugin::plugin::backend::InvocationFrame;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::spans::clear_of;
use coral_runtime_plugin::plugin::spans::JoinedSpans;
use coral_spec::execution::memory::Args;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_analysis::args::{ints_den, pt_den},
    coral_plan_ir::data::linears_den,
    coral_plan_verifier::accesses_in_frame::contracts_safe,
    coral_plan_ir::place::buffer_wf,
    coral_plan_verifier::storage_core::lemma_unit_writes_apart,
    coral_runtime_plugin::plugin::backend::{base_of, frame_args, param_of},
    coral_spec::execution::plan_verifier::{
        args_ok, buffer_bytes, buffer_span, tile_offset, AllocId, Deployment, PlanInvocation,
        contract_of, invocation_args_ok,
    },
    coral_spec::execution::memory::{
        byte_range, eval_linear, sum_strides, sum_terms, var_val, Addr, BufferId, DeviceId, Linear,
        ParamId, Point,
    },
};

/// The refusals, in a module of their own: Verus generates undocumented accessors for a variant
/// that carries data, and only this module allows them.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why the homes do not fit a plan, or a record's arguments do not.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameFault {
    /// This allocation has no home, or one on another device, or one past the last address.
    Home(usize),
    /// These two homes share a byte.
    RangesOverlap(usize, usize),
    /// These two allocations have the same home.
    SharedRange(usize, usize),
    /// This parameter is missing or outside its range, or the plan has no such parameter.
    Param(usize),
    /// This home, an inbox or a weight, gets no name: the numbers are used up, it is on no host,
    /// a weight comes after the load record, or the bytes given for it are more than it
    /// holds or of another kind.
    NoName(usize),
    /// The size of a tile of this allocation has no value, or is negative.
    Tile(usize),
    /// The size of this allocation is not one number: a tile's size reads something other than
    /// parameters that have one value each.
    Varies(usize),
    /// This allocation is larger than its home.
    Outgrown(usize),
    /// This buffer names tiles its allocation lacks, or a record is given its bytes though it has
    /// no home of its own.
    Buffer(usize),
    /// A record is given bytes for this buffer, which its plan lacks.
    NoBuffer(u64),
    /// Kept buffer `.1` of plan `.0` starts after a tile whose size a parameter sets, or names no
    /// allocation with a home.
    KeptMoves(usize, u64),
    /// Plan `.0` has kept buffer `.1` and puts its allocation in another home.
    KeptElsewhere(usize, u64),
    /// In plan `.0` a parameter that sizes kept buffer `.1` has two values, or a value other
    /// than in the plan that keeps the buffer.
    KeptSize(usize, u64),
    /// Plan `.0` puts allocation `.1` in the home of a kept buffer, but the allocation is not
    /// that buffer's, or the plan lacks the buffer.
    KeptRangeShared(usize, usize),
    /// Plan `.0` uploads into buffer `.1`, and a plan that copies pages or states writes to
    /// that buffer's home.
    CopiedRange(usize, u64),
    /// A copy between host and GPU in plan `.0` may write past buffer `.1`, or that buffer has
    /// no home.
    CopyPast(usize, u64),
}

} // verus!
}

verus! {

/// What a piece of memory is for. The kind is set where the home is made, and a check may refuse by
/// it. What a home may hold follows from the lists it is in, not from its kind. The one statement
/// that reads the kind is that only a source, an inbox or a weight, gets another address
/// (`allocation_ranges_since_open`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AllocationRangeKind {
    /// An allocation of a plan, its own or a persistent one, on a device or a host.
    Memory,
    /// Bytes that a host unit builds for a record.
    Slot,
    /// Bytes that a read-back leaves for the session.
    Outbox,
    /// The bytes that a record brings.
    Inbox,
    /// A weight's bytes in the checkpoint file, which the load record brings.
    Weight,
}

/// Home `h` holds what a host unit reads: a record's inbox or a weight. The engine owns no memory
/// there, and each record that uses it gives it a name.
// verus-lint: allow(no-new-open-spec): two comparisons of a mark
pub open spec fn is_source(h: AllocationRange) -> bool {
    h.kind == AllocationRangeKind::Inbox || h.kind == AllocationRangeKind::Weight
}

/// Decides `is_source` from the home's kind.
pub fn kind_is_source(k: AllocationRangeKind) -> (r: bool)
    ensures
        r == (k == AllocationRangeKind::Inbox || k == AllocationRangeKind::Weight),
{
    matches!(k, AllocationRangeKind::Inbox | AllocationRangeKind::Weight)
}

/// One piece of memory, placed when the session opens.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AllocationRange {
    /// The device.
    pub device: u64,
    /// The address of its first byte.
    pub first: u64,
    /// Its size in bytes.
    pub size: u64,
    /// What it is for.
    pub kind: AllocationRangeKind,
}

// ---------------------------------------------------------------- Statements
/// The bytes of a home.
// verus-lint: allow(no-new-open-spec): one range of addresses
pub open spec fn allocation_bytes(h: AllocationRange) -> ISet<Addr> {
    byte_range(Addr { device: DeviceId(h.device as nat), offset: h.first as int }, h.size as nat)
}

/// Two homes share no byte.
// verus-lint: allow(no-new-open-spec): three comparisons
pub open spec fn allocation_ranges_disjoint(x: AllocationRange, y: AllocationRange) -> bool {
    x.device != y.device || x.first + x.size <= y.first || y.first + y.size <= x.first
}

/// **No two homes of the session share a byte**, whichever allocations of whichever plans use them.
#[verifier::opaque]
pub open spec fn ranges_apart(hs: Seq<AllocationRange>) -> bool {
    &&& forall|i: int| 0 <= i < hs.len() ==> (#[trigger] hs[i]).first + hs[i].size <= u64::MAX
    &&& forall|i: int, j: int|
        0 <= i < j < hs.len() ==> allocation_ranges_disjoint(#[trigger] hs[i], #[trigger] hs[j])
}

/// **No two ranges share an offset, whatever devices they are on**: these are ranges of one memory
/// that has several names.
#[verifier::opaque]
pub open spec fn one_memory_apart(hs: Seq<AllocationRange>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < hs.len() ==> (#[trigger] hs[i]).first + hs[i].size <= (#[trigger] hs[j]).first
            || hs[j].first + hs[j].size <= hs[i].first
}

/// Allocation `a` of `f` has a home on its device.
// verus-lint: allow(no-new-open-spec): bounds and one equation
pub open spec fn allocation_fits_range(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    a: int,
) -> bool {
    at[a] < hs.len() && hs[at[a] as int].device == f.allocs@[a].device && hs[at[a] as int].first
        + hs[at[a] as int].size <= u64::MAX
}

/// **The homes fit plan frame `f`**: allocation `a` has home `hs[at[a]]`, on its device, and no two
/// allocations have the same home.
#[verifier::opaque]
pub open spec fn allocation_ranges_ok(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
) -> bool {
    &&& at.len() == f.allocs@.len()
    &&& forall|a: int| 0 <= a < at.len() ==> #[trigger] allocation_fits_range(f, hs, at, a)
    &&& forall|a: int, b: int| 0 <= a < b < at.len() ==> #[trigger] at[a] != #[trigger] at[b]
}

/// The parameters of `f` have values in their ranges, and nothing else has a value.
#[verifier::opaque]
pub open spec fn params_fit(f: FrameData, args: Args) -> bool {
    &&& forall|p: int|
        0 <= p < f.params@.len() ==> args.ints.contains_key(ParamId(p as nat)) && (
        #[trigger] f.params@[p]).0 <= args.ints[ParamId(p as nat)] <= f.params@[p].1
    &&& forall|p: ParamId| #[trigger] args.ints.contains_key(p) ==> p.0 < f.params@.len()
}

/// Arguments with a value for one parameter more than the plan has are refused.
proof fn lemma_other_int_refused(f: FrameData, args: Args)
    requires
        args.ints.contains_key(ParamId(f.params@.len())),
    ensures
        !params_fit(f, args),
{
    reveal(params_fit);
}

/// `o` has the byte offset of each tile of an allocation, and then the allocation's size. They do
/// not decrease, and the last is at most `size`.
#[verifier::opaque]
pub open spec fn offsets_ok(args: Args, tiles: Seq<Linear>, o: Seq<u64>, size: int) -> bool {
    &&& o.len() == tiles.len() + 1
    &&& forall|k: int|
        0 <= k < o.len() ==> tile_offset(args, tiles, k as nat) == Some(#[trigger] o[k] as int)
    &&& forall|j: int, k: int| 0 <= j <= k < o.len() ==> #[trigger] o[j] <= #[trigger] o[k]
    &&& o[tiles.len() as int] <= size
}

/// Buffer `b` of `f` starts at its home's first byte plus the tiles before it, and ends inside its
/// home.
#[verifier::opaque]
pub open spec fn buffer_placed(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    b: int,
) -> bool {
    let (x, h) = (f.buffers@[b], hs[at[f.buffers@[b].alloc as int] as int]);
    &&& buffer_wf(f, b)
    &&& args.base.contains_key(BufferId(b as nat))
    &&& args.base[BufferId(b as nat)].device == DeviceId(h.device as nat)
    &&& buffer_span(args, f.den(), x.den()) matches Some((lo, hi)) && 0 <= lo <= hi <= h.size
        && args.base[BufferId(b as nat)].offset == h.first + lo
}

/// **Arguments placed over the homes**: every parameter in its range, every buffer in its home, and
/// no address for anything else.
#[verifier::opaque]
pub open spec fn placed(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
) -> bool {
    &&& params_fit(f, args)
    &&& forall|b: int| 0 <= b < f.buffers@.len() ==> #[trigger] buffer_placed(f, hs, at, args, b)
    &&& forall|b: BufferId| #[trigger] args.base.contains_key(b) ==> b.0 < f.buffers@.len()
}

// ---------------------------------------------------------------- What placed arguments give
/// Placed arguments give an address to buffers of the plan's frame and to nothing else.
pub proof fn lemma_placed_named(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    b: BufferId,
)
    requires
        placed(f, hs, at, args),
        args.base.contains_key(b),
    ensures
        b.0 < f.buffers@.len() && f.den().buffers.contains_key(b),
{
    reveal(placed);
    reveal(FrameData::den);
}

/// A placed buffer's bytes are in its home.
pub proof fn lemma_in_home(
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
        buffer_bytes(args, f.den(), BufferId(b as nat)).subset_of(
            allocation_bytes(hs[at[f.buffers@[b].alloc as int] as int]),
        ),
{
    reveal(placed);
    reveal(buffer_placed);
    reveal(FrameData::den);
    assert(buffer_placed(f, hs, at, args, b));
    assert(f.den().buffers[BufferId(b as nat)] == f.buffers@[b].den());
}

/// Two buffers of different allocations share no byte.
proof fn lemma_allocs_miss(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    b1: int,
    b2: int,
)
    requires
        ranges_apart(hs),
        allocation_ranges_ok(f, hs, at),
        placed(f, hs, at, args),
        0 <= b1 < f.buffers@.len() && 0 <= b2 < f.buffers@.len(),
        f.buffers@[b1].alloc != f.buffers@[b2].alloc,
    ensures
        buffer_bytes(args, f.den(), BufferId(b1 as nat)).disjoint(
            buffer_bytes(args, f.den(), BufferId(b2 as nat)),
        ),
{
    lemma_in_home(f, hs, at, args, b1);
    lemma_in_home(f, hs, at, args, b2);
    let (a1, a2) = (f.buffers@[b1].alloc as int, f.buffers@[b2].alloc as int);
    let (h1, h2) = (at[a1] as int, at[a2] as int);
    assert(allocation_ranges_disjoint(hs[h1], hs[h2])) by {
        reveal(ranges_apart);
        reveal(allocation_ranges_ok);
        reveal(placed);
        reveal(buffer_placed);
        assert(buffer_placed(f, hs, at, args, b1) && buffer_placed(f, hs, at, args, b2));
        assert(allocation_fits_range(f, hs, at, a1) && allocation_fits_range(f, hs, at, a2));
        assert(h1 != h2) by {
            if a1 < a2 {
                assert(at[a1] != at[a2]);
            } else {
                assert(at[a2] != at[a1]);
            }
        }
        if h1 < h2 {
            assert(allocation_ranges_disjoint(hs[h1], hs[h2]));
        } else {
            assert(allocation_ranges_disjoint(hs[h2], hs[h1]));
        }
    }
    assert(allocation_bytes(hs[at[a1] as int]).disjoint(allocation_bytes(hs[at[a2] as int])));
}

/// **Placed arguments fit the plan's frame.**
pub proof fn lemma_placed_args(
    d: Deployment,
    q: nat,
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
)
    requires
        q < d.plans.len(),
        d.plans[q as int].frame == f.den(),
        ranges_apart(hs),
        allocation_ranges_ok(f, hs, at),
        placed(f, hs, at, args),
    ensures
        args_ok(d, q, args),
{
    let g = f.den();
    assert forall|p: ParamId| #[trigger] g.params.contains_key(p) implies args.ints.contains_key(p)
        && g.params[p].lo <= args.ints[p] <= g.params[p].hi by {
        reveal(FrameData::den);
        reveal(placed);
        reveal(params_fit);
        let x = f.params@[p.0 as int];
        assert(p == ParamId(p.0 as int as nat));
    }
    assert forall|b: BufferId| #[trigger] g.buffers.contains_key(b) implies {
        &&& g.allocs.contains_key(g.buffers[b].alloc)
        &&& g.buffers[b].first + g.buffers[b].count <= g.allocs[g.buffers[b].alloc].tiles.len()
        &&& args.base.contains_key(b)
        &&& args.base[b].device == g.allocs[g.buffers[b].alloc].device
        &&& buffer_span(args, g, g.buffers[b]) is Some
    } by {
        lemma_buffer_fits(f, hs, at, args, b.0 as int);
    }
    assert forall|b1: BufferId, b2: BufferId| #[trigger]
        g.buffers.contains_key(b1) && #[trigger] g.buffers.contains_key(b2) && g.buffers[b1].alloc
            == g.buffers[b2].alloc implies args.base[b1].offset - buffer_span(
        args,
        g,
        g.buffers[b1],
    ).unwrap().0 == args.base[b2].offset - buffer_span(args, g, g.buffers[b2]).unwrap().0 by {
        lemma_buffer_fits(f, hs, at, args, b1.0 as int);
        lemma_buffer_fits(f, hs, at, args, b2.0 as int);
    }
    assert forall|b1: BufferId, b2: BufferId| #[trigger]
        g.buffers.contains_key(b1) && #[trigger] g.buffers.contains_key(b2) && g.buffers[b1].alloc
            != g.buffers[b2].alloc implies buffer_bytes(args, g, b1).disjoint(
        buffer_bytes(args, g, b2),
    ) by {
        lemma_buffer_fits(f, hs, at, args, b1.0 as int);
        lemma_buffer_fits(f, hs, at, args, b2.0 as int);
        lemma_allocs_miss(f, hs, at, args, b1.0 as int, b2.0 as int);
    }
}

/// **A record over placed arguments is physically valid** (`invocation_args_ok`): its arguments fit
/// the plan's frame, and no unit writes a buffer that shares bytes with another, which the plan
/// verifier checked. That the record's units have as many events as their contracts depends on how
/// the run is written down, and is a premise here.
pub proof fn lemma_record_args(
    d: Deployment,
    st: PlanInvocation,
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
)
    requires
        contracts_safe(d),
        st.plan < d.plans.len(),
        d.plans[st.plan as int].frame == f.den(),
        ranges_apart(hs),
        allocation_ranges_ok(f, hs, at),
        placed(f, hs, at, st.args),
        forall|u: int|
            0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len() == contract_of(
                d,
                st.plan,
                u,
            ).events.len(),
    ensures
        invocation_args_ok(d, st),
{
    lemma_placed_args(d, st.plan, f, hs, at, st.args);
    lemma_unit_writes_apart(d, st.plan, st.args);
}

/// One placed buffer satisfies the conditions of `args_ok`.
proof fn lemma_buffer_fits(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    b: int,
)
    requires
        allocation_ranges_ok(f, hs, at),
        placed(f, hs, at, args),
        f.den().buffers.contains_key(BufferId(b as nat)),
        0 <= b,
    ensures
        b < f.buffers@.len(),
        ({
            let (g, x) = (f.den(), f.buffers@[b]);
            &&& g.buffers[BufferId(b as nat)] == x.den()
            &&& x.alloc < f.allocs@.len() && g.allocs.contains_key(AllocId(x.alloc as nat))
            &&& x.first + x.count <= g.allocs[AllocId(x.alloc as nat)].tiles.len()
            &&& args.base.contains_key(BufferId(b as nat))
            &&& args.base[BufferId(b as nat)].device == g.allocs[AllocId(x.alloc as nat)].device
            &&& buffer_span(args, g, x.den()) matches Some((lo, hi)) && args.base[BufferId(
                b as nat,
            )].offset - lo == hs[at[x.alloc as int] as int].first
        }),
{
    reveal(FrameData::den);
    reveal(allocation_ranges_ok);
    reveal(placed);
    reveal(buffer_placed);
    assert(buffer_placed(f, hs, at, args, b));
    assert(allocation_fits_range(f, hs, at, f.buffers@[b].alloc as int));
}

// ---------------------------------------------------------------- The arguments a record frame
// denotes
/// A term's value depends only on the parameters, not on the addresses of the buffers.
proof fn lemma_same_ints(x: Args, y: Args, pt: Point, l: Linear)
    requires
        x.ints == y.ints,
    ensures
        eval_linear(x, pt, l) == eval_linear(y, pt, l),
{
    lemma_same_terms(x, y, pt, l, l.terms.len());
    lemma_same_strides(x, y, pt, l, l.stride_terms.len());
}

proof fn lemma_same_terms(x: Args, y: Args, pt: Point, l: Linear, n: nat)
    requires
        x.ints == y.ints,
    ensures
        sum_terms(x, pt, l.terms, n) == sum_terms(y, pt, l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_same_terms(x, y, pt, l, (n - 1) as nat);
        reveal(var_val);
    }
}

proof fn lemma_same_strides(x: Args, y: Args, pt: Point, l: Linear, n: nat)
    requires
        x.ints == y.ints,
    ensures
        sum_strides(x, pt, l.stride_terms, n) == sum_strides(y, pt, l.stride_terms, n),
    decreases n,
{
    if n > 0 {
        lemma_same_strides(x, y, pt, l, (n - 1) as nat);
    }
}

/// One parameter's value and range, from `params_fit`.
proof fn lemma_fit_point(f: FrameData, x: Args, p: int)
    requires
        params_fit(f, x),
        0 <= p < f.params@.len(),
    ensures
        x.ints.contains_key(ParamId(p as nat)) && f.params@[p].0 <= x.ints[ParamId(p as nat)]
            <= f.params@[p].1,
{
    reveal(params_fit);
    let r = f.params@[p];
}

/// Whether the parameters fit does not depend on the buffers' bases. The key fact is stated over
/// `ParamId`s and triggered on the key itself, so it fires where the goal asks only for the key (as
/// `frame_of` states it).
pub(crate) proof fn lemma_params_same(f: FrameData, x: Args, y: Args)
    requires
        params_fit(f, x),
        x.ints == y.ints,
    ensures
        params_fit(f, y),
{
    assert forall|k: ParamId| k.0 < f.params@.len() implies #[trigger] y.ints.contains_key(k) by {
        lemma_fit_point(f, x, k.0 as int);
        assert(k == ParamId(k.0 as int as nat));
    }
    assert forall|p: int| 0 <= p < f.params@.len() implies (#[trigger] f.params@[p]).0
        <= y.ints[ParamId(p as nat)] <= f.params@[p].1 by {
        lemma_fit_point(f, x, p);
    }
    assert(params_fit(f, y)) by {
        reveal(params_fit);
    }
}

/// The offsets of an allocation's tiles do not depend on the bases either.
proof fn lemma_same_offset(x: Args, y: Args, tiles: Seq<Linear>, k: nat)
    requires
        x.ints == y.ints,
        k <= tiles.len(),
    ensures
        tile_offset(x, tiles, k) == tile_offset(y, tiles, k),
    decreases k,
{
    if k > 0 {
        lemma_same_offset(x, y, tiles, (k - 1) as nat);
        lemma_same_ints(x, y, Seq::empty(), tiles[k - 1]);
    }
}

/// Entry `i` of the list is parameter `i`'s, so the list denotes them all.
proof fn lemma_params_listed(s: Seq<(u64, i64)>, v: Seq<i64>, p: nat)
    requires
        s.len() == v.len(),
        forall|i: int| 0 <= i < s.len() ==> #[trigger] s[i] == (i as u64, v[i]),
        s.len() <= u64::MAX,
    ensures
        param_of(s, p) == if p < v.len() {
            Some(v[p as int] as int)
        } else {
            None::<int>
        },
    decreases s.len(),
{
    if s.len() > 0 {
        assert(s.last() == s[s.len() - 1]);
        let (t, w) = (s.drop_last(), v.drop_last());
        assert forall|i: int| 0 <= i < t.len() implies #[trigger] t[i] == (i as u64, w[i]) by {
            assert(t[i] == s[i]);
        }
        lemma_params_listed(t, w, p);
    }
}

/// Entry `i` of the list is buffer `i`'s, so the list denotes them all.
pub(crate) proof fn lemma_bases_listed(s: Seq<(u64, u64, u64)>, b: nat)
    requires
        forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).0 == i,
    ensures
        base_of(s, b) == if b < s.len() {
            Some(Addr { device: DeviceId(s[b as int].1 as nat), offset: s[b as int].2 as int })
        } else {
            None::<Addr>
        },
    decreases s.len(),
{
    if s.len() > 0 {
        assert(s.last() == s[s.len() - 1]);
        let t = s.drop_last();
        assert forall|i: int| 0 <= i < t.len() implies (#[trigger] t[i]).0 == i by {
            assert(t[i] == s[i]);
        }
        lemma_bases_listed(t, b);
    }
}

// ---------------------------------------------------------------- At open
/// **No two homes share a byte**, checked once when the session opens. The backend gives a separate
/// range for each device home, and host homes are placed one after the other, but this check relies
/// on neither. `grain`: what the backend's slots begin at multiples of, for speed alone.
pub fn check_ranges(hs: &[AllocationRange], grain: u64) -> (r: Result<(), FrameFault>)
    ensures
        r is Ok ==> ranges_apart(hs@),
{
    let r = check_pairs(hs, false, grain);
    proof {
        reveal(ranges_apart);
        reveal(pairs_apart);
    }
    r
}

/// **No two ranges of host memory share a byte, whichever hosts name them**, checked once
/// when the session opens over the homes on hosts and every slot of every device. Hosts
/// are names for one memory, so two ranges on different hosts are compared as well,
/// which `check_ranges` does not do. `grain` as there.
pub fn check_host_memory(hs: &[AllocationRange], grain: u64) -> (r: Result<(), FrameFault>)
    ensures
        r is Ok ==> one_memory_apart(hs@) && ranges_apart(hs@),
{
    let r = check_pairs(hs, true, grain);
    proof {
        reveal(one_memory_apart);
        reveal(ranges_apart);
        reveal(pairs_apart);
    }
    r
}

/// Two ranges do not overlap: they are on different devices that are not names of `one` memory, or
/// one ends before the other.
spec fn pair_apart(x: AllocationRange, y: AllocationRange, one: bool) -> bool {
    (!one && x.device != y.device) || x.first + x.size <= y.first || y.first + y.size <= x.first
}

#[verifier::opaque]
spec fn pairs_apart(hs: Seq<AllocationRange>, one: bool) -> bool {
    &&& forall|i: int| 0 <= i < hs.len() ==> (#[trigger] hs[i]).first + hs[i].size <= u64::MAX
    &&& forall|i: int, j: int|
        0 <= i < j < hs.len() ==> pair_apart(#[trigger] hs[i], #[trigger] hs[j], one)
}

/// Home `h` as the joined spans represent it: on its own device, or on device 0 if the devices are
/// names of `one` memory.
spec fn spanned(s: (u64, u64, u64), h: AllocationRange, one: bool) -> bool {
    s.0 == (if one {
        0
    } else {
        h.device
    }) && s.1 == h.first && s.2 == h.first + h.size
}

/// Compares every one of `hs` with those before it. The earlier ones are kept as a few joined
/// spans, since a session with room for idle conversations has very many slots. A range is compared
/// with each earlier one only if it overlaps a span. A refusal names the two; for a range that ends
/// past the last address, both are that range. `grain` is that of the slots
/// ([`JoinedSpans::none`]).
fn check_pairs(hs: &[AllocationRange], one: bool, grain: u64) -> (r: Result<(), FrameFault>)
    ensures
        r is Ok ==> pairs_apart(hs@, one),
{
    let mut j: usize = 0;
    let mut seen = JoinedSpans::none(grain);
    while j < hs.len()
        invariant
            j <= hs@.len() && seen.wf() && seen.ranges().len() == j,
            forall|x: int| 0 <= x < j ==> spanned(#[trigger] seen.ranges()[x], hs@[x], one),
            forall|x: int| 0 <= x < j ==> (#[trigger] hs@[x]).first + hs@[x].size <= u64::MAX,
            forall|x: int, y: int|
                0 <= x < y < j ==> pair_apart(#[trigger] hs@[x], #[trigger] hs@[y], one),
        decreases hs@.len() - j,
    {
        let h = hs[j];
        let Some(end) = h.first.checked_add(h.size) else {
            return Err(FrameFault::RangesOverlap(j, j));
        };
        let device = if one {
            0
        } else {
            h.device
        };
        let mut i: usize = if seen.meets_none(device, h.first, end) {
            j
        } else {
            0
        };
        assert forall|x: int| 0 <= x < i implies pair_apart(#[trigger] hs@[x], h, one) by {
            assert(spanned(seen.ranges()[x], hs@[x], one));
            assert(clear_of(seen.ranges()[x], (device, h.first, end)));
        }
        while i < j
            invariant
                i <= j < hs@.len(),
                h == hs@[j as int],
                h.first + h.size <= u64::MAX,
                forall|x: int| 0 <= x < j ==> (#[trigger] hs@[x]).first + hs@[x].size <= u64::MAX,
                forall|x: int| 0 <= x < i ==> pair_apart(#[trigger] hs@[x], h, one),
            decreases j - i,
        {
            let g = hs[i];
            assert(g == hs@[i as int]);
            if (one || g.device == h.device) && g.first + g.size > h.first && h.first + h.size
                > g.first {
                return Err(FrameFault::RangesOverlap(i, j));
            }
            i += 1;
        }
        seen.join(device, h.first, end);
        j += 1;
    }
    proof {
        reveal(pairs_apart);
    }
    Ok(())
}

/// **The homes fit the plan**, checked once for each plan when the session opens.
pub fn check_allocation_ranges(f: &FrameData, hs: &[AllocationRange], at: &[usize]) -> (r: Result<
    (),
    FrameFault,
>)
    ensures
        r is Ok ==> allocation_ranges_ok(*f, hs@, at@),
{
    if at.len() != f.allocs.len() {
        return Err(FrameFault::Home(at.len()));
    }
    let mut a: usize = 0;
    while a < at.len()
        invariant
            a <= at@.len() == f.allocs@.len(),
            forall|x: int| 0 <= x < a ==> #[trigger] allocation_fits_range(*f, hs@, at@, x),
            forall|x: int, y: int| 0 <= x < y < a ==> #[trigger] at@[x] != #[trigger] at@[y],
        decreases at@.len() - a,
    {
        if at[a] >= hs.len() || hs[at[a]].device != f.allocs[a].device
            || hs[at[a]].first.checked_add(hs[at[a]].size).is_none() {
            return Err(FrameFault::Home(a));
        }
        assert(allocation_fits_range(*f, hs@, at@, a as int));
        let mut x: usize = 0;
        while x < a
            invariant
                x <= a < at@.len(),
                forall|y: int| 0 <= y < x ==> #[trigger] at@[y] != at@[a as int],
            decreases a - x,
        {
            if at[x] == at[a] {
                return Err(FrameFault::SharedRange(x, a));
            }
            x += 1;
        }
        a += 1;
    }
    proof {
        reveal(allocation_ranges_ok);
    }
    Ok(())
}

// ---------------------------------------------------------------- For each record
/// The offsets of an allocation's tiles, for the parameters `ints`. `a`: the allocation's index,
/// for a refusal.
fn offsets_of(al: &AllocData, ints: &[i64], size: u64, a: usize, Ghost(args): Ghost<Args>) -> (r:
    Result<Vec<u64>, FrameFault>)
    requires
        args.ints == ints_den(ints@),
    ensures
        r matches Ok(o) ==> offsets_ok(args, linears_den(al.tiles@), o@, size as int),
{
    let ghost ts = linears_den(al.tiles@);
    let mut o: Vec<u64> = Vec::with_capacity(al.tiles.len().saturating_add(1));
    let none: Vec<i64> = Vec::new();  // a tile's size reads no coordinate
    let mut sum: u64 = 0;
    o.push(0);
    let mut k: usize = 0;
    while k < al.tiles.len()
        invariant
            k <= al.tiles@.len(),
            args.ints == ints_den(ints@),
            ts == linears_den(al.tiles@),
            none@.len() == 0,
            o@.len() == k + 1,
            o@[k as int] == sum,
            forall|j: int|
                0 <= j <= k ==> tile_offset(args, ts, j as nat) == Some(#[trigger] o@[j] as int),
            forall|i: int, j: int| 0 <= i <= j <= k ==> #[trigger] o@[i] <= #[trigger] o@[j],
        decreases al.tiles@.len() - k,
    {
        let n = match linear_ints(Ghost(args), ints, none.as_slice(), &al.tiles[k]) {
            Some(n) => n,
            None => return Err(FrameFault::Tile(a)),
        };
        if n < 0 {
            return Err(FrameFault::Tile(a));
        }
        proof {
            assert(pt_den(none@) =~= Seq::<int>::empty());
            assert(ts[k as int] == al.tiles@[k as int].den());
        }
        let ghost before = sum;
        sum =
        match sum.checked_add(n as u64) {
            Some(s) => s,
            None => return Err(FrameFault::Outgrown(a)),
        };
        o.push(sum);
        proof {
            assert(tile_offset(args, ts, (k + 1) as nat) == Some(before + n as int));
        }
        k += 1;
    }
    if sum > size {
        return Err(FrameFault::Outgrown(a));
    }
    proof {
        reveal(offsets_ok);
    }
    Ok(o)
}

/// The parameters, each with its index. There are as many as the plan has, all in their ranges.
fn params_of(f: &FrameData, ints: &[i64]) -> (r: Result<Vec<(u64, i64)>, FrameFault>)
    ensures
        r matches Ok(s) ==> {
            &&& s@.len() == ints@.len() == f.params@.len()
            &&& forall|i: int| 0 <= i < s@.len() ==> #[trigger] s@[i] == (i as u64, ints@[i])
            &&& forall|p: int|
                0 <= p < f.params@.len() ==> (#[trigger] f.params@[p]).0 <= ints@[p]
                    <= f.params@[p].1
        },
{
    let other = ints.len() != f.params.len();
    if other {
        return Err(
            FrameFault::Param(
                if ints.len() < f.params.len() {
                    ints.len()
                } else {
                    f.params.len()
                },
            ),
        );
    }
    let mut s: Vec<(u64, i64)> = Vec::with_capacity(ints.len());
    let mut i: usize = 0;
    while i < ints.len()
        invariant
            i <= ints@.len(),
            f.params@.len() == ints@.len(),
            s@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] s@[j] == (j as u64, ints@[j]),
            forall|p: int|
                0 <= p < f.params@.len() && p < i ==> (#[trigger] f.params@[p]).0 <= ints@[p]
                    <= f.params@[p].1,
        decreases ints@.len() - i,
    {
        if ints[i] < f.params[i].0 || ints[i] > f.params[i].1 {
            return Err(FrameFault::Param(i));
        }
        s.push((i as u64, ints[i]));
        i += 1;
    }
    Ok(s)
}

/// Every allocation's offsets, in order.
fn all_offsets(
    f: &FrameData,
    hs: &[AllocationRange],
    at: &[usize],
    ints: &[i64],
    Ghost(args): Ghost<Args>,
) -> (r: Result<Ragged<u64>, FrameFault>)
    requires
        allocation_ranges_ok(*f, hs@, at@),
        args.ints == ints_den(ints@),
    ensures
        r matches Ok(os) ==> os@.len() == f.allocs@.len() && forall|a: int|
            0 <= a < os@.len() ==> offsets_ok(
                args,
                linears_den(f.allocs@[a].tiles@),
                #[trigger] os@[a],
                hs@[at@[a] as int].size as int,
            ),
{
    let mut os: Ragged<u64> = Ragged::with_capacity(f.allocs.len(), 0);
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            a <= f.allocs@.len(),
            allocation_ranges_ok(*f, hs@, at@),
            args.ints == ints_den(ints@),
            os@.len() == a,
            forall|x: int|
                0 <= x < a ==> offsets_ok(
                    args,
                    linears_den(f.allocs@[x].tiles@),
                    #[trigger] os@[x],
                    hs@[at@[x] as int].size as int,
                ),
        decreases f.allocs@.len() - a,
    {
        proof {
            reveal(allocation_ranges_ok);
            assert(allocation_fits_range(*f, hs@, at@, a as int));
        }
        let o = offsets_of(&f.allocs[a], ints, hs[at[a]].size, a, Ghost(args))?;
        os.push_row(o.as_slice());
        a += 1;
    }
    Ok(os)
}

/// Where buffer `b` starts, `s`: its home's first byte plus the tiles before it.
// verus-lint: allow(no-new-open-spec): one entry of the list of bases
pub open spec fn base_entry(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    os: Ragged<u64>,
    b: int,
    s: (u64, u64, u64),
) -> bool {
    let x = f.buffers@[b];
    let h = hs[at[x.alloc as int] as int];
    &&& buffer_wf(f, b)
    &&& s == (b as u64, h.device, (h.first + os@[x.alloc as int][x.first as int]) as u64)
    &&& h.first + os@[x.alloc as int][x.first as int] <= u64::MAX
}

/// Every buffer's base.
fn bases_of(
    f: &FrameData,
    hs: &[AllocationRange],
    at: &[usize],
    os: &Ragged<u64>,
    Ghost(args): Ghost<Args>,
) -> (r: Result<Vec<(u64, u64, u64)>, FrameFault>)
    requires
        allocation_ranges_ok(*f, hs@, at@),
        os@.len() == f.allocs@.len(),
        forall|a: int|
            0 <= a < os@.len() ==> offsets_ok(
                args,
                linears_den(f.allocs@[a].tiles@),
                #[trigger] os@[a],
                hs@[at@[a] as int].size as int,
            ),
    ensures
        r matches Ok(s) ==> s@.len() == f.buffers@.len() && forall|b: int|
            0 <= b < s@.len() ==> base_entry(*f, hs@, at@, *os, b, #[trigger] s@[b]),
{
    let mut s: Vec<(u64, u64, u64)> = Vec::with_capacity(f.buffers.len());
    let mut b: usize = 0;
    while b < f.buffers.len()
        invariant
            b <= f.buffers@.len(),
            allocation_ranges_ok(*f, hs@, at@),
            os@.len() == f.allocs@.len(),
            forall|a: int|
                0 <= a < os@.len() ==> offsets_ok(
                    args,
                    linears_den(f.allocs@[a].tiles@),
                    #[trigger] os@[a],
                    hs@[at@[a] as int].size as int,
                ),
            s@.len() == b,
            forall|x: int| 0 <= x < b ==> base_entry(*f, hs@, at@, *os, x, #[trigger] s@[x]),
        decreases f.buffers@.len() - b,
    {
        if !buffer_ok(f, b) {
            return Err(FrameFault::Buffer(b));
        }
        let x = &f.buffers[b];
        let na = f.allocs.len();
        let a = x.alloc as usize;
        assert(x.alloc < na && a == x.alloc);
        let nt = f.allocs[a].tiles.len();
        assert(x.first <= nt && x.first as usize == x.first);
        proof {
            reveal(allocation_ranges_ok);
            reveal(offsets_ok);
            assert(allocation_fits_range(*f, hs@, at@, a as int));
            assert(offsets_ok(
                args,
                linears_den(f.allocs@[a as int].tiles@),
                os@[a as int],
                hs@[at@[a as int] as int].size as int,
            ));
            let o = os@[a as int];
            assert(linears_den(f.allocs@[a as int].tiles@).len()
                == f.allocs@[a as int].tiles@.len());
            assert(o[x.first as int] <= o[f.allocs@[a as int].tiles@.len() as int]);
        }
        let h = hs[at[a]];
        s.push((b as u64, h.device, h.first + os.row(a)[x.first as usize]));
        b += 1;
    }
    Ok(s)
}

/// **The arguments of a record of the plan with frame `f`**: parameter `p` is `ints[p]`, and every
/// buffer is in its home.
pub fn frame_of(f: &FrameData, hs: &[AllocationRange], at: &[usize], ints: &[i64]) -> (r: Result<
    InvocationFrame,
    FrameFault,
>)
    requires
        allocation_ranges_ok(*f, hs@, at@),
    ensures
        r matches Ok(x) ==> placed(*f, hs@, at@, frame_args(x)) && frame_args(x).ints == ints_den(
            ints@,
        ),
{
    let params = params_of(f, ints)?;
    let ghost args = Args { ints: ints_den(ints@), base: IMap::empty() };
    let os = all_offsets(f, hs, at, ints, Ghost(args))?;
    let bases = bases_of(f, hs, at, &os, Ghost(args))?;
    let x = InvocationFrame { bases, params };
    proof {
        assert(x.params.len() <= u64::MAX && x.bases.len() <= u64::MAX);  // so an index into either list is a `u64`
        let full = frame_args(x);
        assert forall|p: ParamId| #[trigger]
            full.ints.dom().contains(p) == args.ints.dom().contains(p) by {
            lemma_params_listed(x.params@, ints@, p.0);
        }
        assert forall|p: ParamId| full.ints.dom().contains(p) implies #[trigger] full.ints[p]
            == args.ints[p] by {
            lemma_params_listed(x.params@, ints@, p.0);
        }
        assert(full.ints =~= args.ints);
        assert(params_fit(*f, full)) by {
            reveal(params_fit);
        }
        assert forall|b: int| 0 <= b < f.buffers@.len() implies #[trigger] buffer_placed(
            *f,
            hs@,
            at@,
            full,
            b,
        ) by {
            assert(base_entry(*f, hs@, at@, os, b, x.bases@[b]));
            assert forall|i: int| 0 <= i < x.bases@.len() implies (#[trigger] x.bases@[i]).0
                == i by {
                assert(base_entry(*f, hs@, at@, os, i, x.bases@[i]));
            }
            lemma_bases_listed(x.bases@, b as nat);
            lemma_one_placed(*f, hs@, at@, os, args, full, b);
        }
        assert forall|b: BufferId| #[trigger] full.base.contains_key(b) implies b.0
            < f.buffers@.len() by {
            assert forall|i: int| 0 <= i < x.bases@.len() implies (#[trigger] x.bases@[i]).0
                == i by {
                assert(base_entry(*f, hs@, at@, os, i, x.bases@[i]));
            }
            lemma_bases_listed(x.bases@, b.0);
        }
        reveal(placed);
    }
    Ok(x)
}

/// One buffer with the base that `bases_of` computed is placed.
proof fn lemma_one_placed(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    os: Ragged<u64>,
    args: Args,
    full: Args,
    b: int,
)
    requires
        0 <= b < f.buffers@.len(),
        allocation_ranges_ok(f, hs, at),
        os@.len() == f.allocs@.len(),
        forall|a: int|
            0 <= a < os@.len() ==> offsets_ok(
                args,
                linears_den(f.allocs@[a].tiles@),
                #[trigger] os@[a],
                hs[at[a] as int].size as int,
            ),
        buffer_wf(f, b),
        args.ints == full.ints,
        full.base.contains_key(BufferId(b as nat)),
        ({
            let x = f.buffers@[b];
            let h = hs[at[x.alloc as int] as int];
            full.base[BufferId(b as nat)] == Addr {
                device: DeviceId(h.device as nat),
                offset: h.first + os@[x.alloc as int][x.first as int],
            }
        }),
    ensures
        buffer_placed(f, hs, at, full, b),
{
    let x = f.buffers@[b];
    let a = x.alloc as int;
    let ts = linears_den(f.allocs@[a].tiles@);
    let o = os@[a];
    assert(offsets_ok(args, ts, o, hs[at[a] as int].size as int));
    reveal(offsets_ok);
    let (lo, hi) = (x.first as int, x.first + x.count);
    assert(tile_offset(args, ts, lo as nat) == Some(o[lo] as int) && tile_offset(
        args,
        ts,
        hi as nat,
    ) == Some(o[hi] as int));
    assert(o[lo] <= o[hi] <= o[ts.len() as int]);
    lemma_same_offset(args, full, ts, lo as nat);
    lemma_same_offset(args, full, ts, hi as nat);
    reveal(FrameData::den);
    assert(f.den().allocs[AllocId(x.alloc as nat)].tiles == ts);
    assert(buffer_span(full, f.den(), x.den()) == Some((o[lo] as int, o[hi] as int)));
    reveal(buffer_placed);
}

} // verus!
pub mod copied;
pub mod kept;
pub mod reserved_pages;
pub mod pools;
pub mod slots;

#[cfg(test)]
mod tests;
