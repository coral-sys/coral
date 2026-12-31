//! **A record's staging slots and outboxes stand in for the homes of their buffers.** The session
//! places a plan's allocations once, at startup (`placed` over the homes). A record then takes a
//! staging slot for each upload that a host unit fills, and an outbox for each readback, and writes
//! their addresses into its frame instead of the buffers' own (`take_slots`). This file states when
//! the arguments are still placed after that. The buffer must be alone in its allocation and start
//! at its first tile (`alone_first`), and no entry fact of its own plan may state it (`unstated`,
//! so it is no kept buffer of that plan); [`check_staged`] checks both once per plan at startup.
//! And the slot must lie on the allocation's device and be at least as long as the buffer. Then the
//! slot is the allocation's home for that record (`lemma_slot_home`, and `lemma_slots_home` for all
//! slots of a record): the homes are the same but for the slot, and the buffer is at the slot's
//! first byte.
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvent, UploadFrom};
use coral_plan_ir::data::{AffineData, AssertData, FrameData, PlanData};
use coral_plan_ir::place::buffer_ok;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::{
        buffer_placed, allocation_fits_range, allocation_ranges_ok, lemma_params_same,
        lemma_same_ints, params_fit, placed, AllocationRange,
    },
    super::kept::{entry_word_buffer, kept_cell, kept_cell_buffer},
    coral_plan_dataflow::kept_stated::{affine_word_in, fact_word_in, guarded_word_in},
    coral_plan_ir::data::DeploymentData,
    coral_plan_ir::place::buffer_wf,
    coral_spec::execution::plan_verifier::{buffer_span, tile_offset},
    coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId, Linear},
};

verus! {

// ---------------------------------------------------------------- Statements
/// Buffer `b` of `f` is alone in its allocation and starts at its first tile, so a slot can stand
/// in for the allocation's home.
#[verifier::opaque]
pub open spec fn alone_first(f: FrameData, b: int) -> bool {
    &&& buffer_wf(f, b)
    &&& f.buffers@[b].first == 0
    &&& forall|c: int|
        0 <= c < f.buffers@.len() && c != b ==> #[trigger] f.buffers@[c].alloc
            != f.buffers@[b].alloc
}

/// The host buffer that event `ev` puts in a slot of the record: an upload that a host unit fills
/// reads a staging slot, and a readback writes an outbox. Other events use no slot.
pub closed spec fn staged_buffer(ev: PlanEvent) -> Option<u64> {
    match ev.doing {
        Doing::Upload { buffer, from: UploadFrom::Unit { .. } } => Some(buffer),
        Doing::Read { buffer } => Some(buffer),
        _ => None,
    }
}

/// No entry fact in `es`, those of one plan, states a value in buffer `b` or reads a word of it. So
/// in that plan the buffer holds no kept value, weight, request's words, page table or index word,
/// and moving its home for one record loses no fact of the plan about it (`lemma_staged_not_kept`,
/// `lemma_staged_not_word`).
#[verifier::opaque]
pub open spec fn unstated(es: Seq<AssertData>, b: u64) -> bool {
    &&& forall|x: int, c: int|
        0 <= x < es.len() && es[x] is Stores && 0 <= c < es[x]->Stores_view.cells@.len()
            ==> #[trigger] es[x]->Stores_view.cells@[c].buffer.0 != b
    &&& forall|x: int| 0 <= x < es.len() ==> !#[trigger] fact_word_in(es[x], b)
}

/// **Every buffer that the events `evs` of plan `p` put in a slot is alone in its allocation,
/// starts at its first tile, and is stated by no entry fact.**
#[verifier::opaque]
pub open spec fn staged_alone(p: PlanData, evs: Seq<PlanEvent>) -> bool {
    forall|e: int|
        0 <= e < evs.len() && #[trigger] staged_buffer(evs[e]) is Some ==> alone_first(
            p.frame,
            staged_buffer(evs[e])->Some_0 as int,
        ) && unstated(p.entry@, staged_buffer(evs[e])->Some_0)
}

/// A staged buffer is not the buffer of a kept cell.
pub proof fn lemma_staged_not_kept(d: DeploymentData, q: int, x: int, c: int, b: u64)
    requires
        unstated(d.plans@[q].entry@, b),
        kept_cell(d, q, x, c),
    ensures
        kept_cell_buffer(d, q, x, c) != b,
{
    reveal(unstated);
}

/// A buffer that an integer entry fact of the plan reads is not a staged buffer.
pub proof fn lemma_staged_not_word(d: DeploymentData, q: int, x: int, b: u64, w: u64)
    requires
        unstated(d.plans@[q].entry@, b),
        entry_word_buffer(d, q, x, w),
    ensures
        w != b,
{
    reveal(unstated);
}

/// `args` with buffer `b` at the first byte of slot `h`: what `take_slots` writes into a record's
/// frame.
// verus-lint: allow(no-new-open-spec): one map update, which callers compare with the frame's entry
pub open spec fn at_slot(args: Args, b: int, h: AllocationRange) -> Args {
    Args {
        ints: args.ints,
        base: args.base.insert(
            BufferId(b as nat),
            Addr { device: DeviceId(h.device as nat), offset: h.first as int },
        ),
    }
}

/// Slot `h` can hold buffer `b` of `f` at `args`: it is on the device of the allocation's home,
/// inside the address space, and at least as long as the end of the buffer in its allocation.
// verus-lint: allow(no-new-open-spec): three conditions a caller proves from the slot it took
pub open spec fn slot_holds(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    b: int,
    h: AllocationRange,
) -> bool {
    &&& h.device == hs[at[f.buffers@[b].alloc as int] as int].device
    &&& h.first + h.size <= u64::MAX
    &&& buffer_span(args, f.den(), f.buffers@[b].den()) matches Some((lo, hi)) && hi <= h.size
}

// ---------------------------------------------------------------- What a slot gives
/// The offsets of an allocation's tiles depend on the parameters alone, for any tile count.
proof fn lemma_offset_ints(x: Args, y: Args, tiles: Seq<Linear>, k: nat)
    requires
        x.ints == y.ints,
    ensures
        tile_offset(x, tiles, k) == tile_offset(y, tiles, k),
    decreases k,
{
    if k > 0 {
        lemma_offset_ints(x, y, tiles, (k - 1) as nat);
        lemma_same_ints(x, y, Seq::empty(), tiles[k - 1]);
    }
}

/// **A slot stands in for the home of a buffer that is alone in its allocation.** Take placed
/// arguments, and replace the home of buffer `b` by slot `h` and the address of `b` by the slot's
/// first byte: the homes still fit the frame, and the arguments are still placed. A record applies
/// this once per slot. The slots are for different allocations, so each step keeps the earlier
/// ones.
pub proof fn lemma_slot_home(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    b: int,
    h: AllocationRange,
)
    requires
        allocation_ranges_ok(f, hs, at),
        placed(f, hs, at, args),
        alone_first(f, b),
        slot_holds(f, hs, at, args, b, h),
    ensures
        allocation_ranges_ok(f, hs.update(at[f.buffers@[b].alloc as int] as int, h), at),
        placed(f, hs.update(at[f.buffers@[b].alloc as int] as int, h), at, at_slot(args, b, h)),
{
    reveal(allocation_ranges_ok);
    reveal(placed);
    reveal(alone_first);
    let a = f.buffers@[b].alloc as int;
    let i = at[a] as int;
    let hs2 = hs.update(i, h);
    let args2 = at_slot(args, b, h);
    assert(allocation_fits_range(f, hs, at, a));
    assert forall|x: int| 0 <= x < at.len() implies #[trigger] allocation_fits_range(
        f,
        hs2,
        at,
        x,
    ) by {
        assert(allocation_fits_range(f, hs, at, x));
        if x != a {
            if x < a {
                assert(at[x] != at[a]);
            } else {
                assert(at[a] != at[x]);
            }
        }
    }
    assert(params_fit(f, args));
    lemma_params_same(f, args, args2);
    assert forall|c: int| 0 <= c < f.buffers@.len() implies #[trigger] buffer_placed(
        f,
        hs2,
        at,
        args2,
        c,
    ) by {
        reveal(buffer_placed);
        assert(buffer_placed(f, hs, at, args, c));
        let xc = f.buffers@[c];
        let tiles = f.den().allocs[xc.den().alloc].tiles;
        lemma_offset_ints(args, args2, tiles, xc.den().first);
        lemma_offset_ints(args, args2, tiles, xc.den().first + xc.den().count);
        assert(buffer_span(args2, f.den(), xc.den()) == buffer_span(args, f.den(), xc.den()));
        let ac = xc.alloc as int;
        assert(allocation_fits_range(f, hs, at, ac));
        if c == b {
            assert(hs2[i] == h);
            assert(tile_offset(args, tiles, 0) == Some(0int));
        } else {
            assert(ac != a);
            if ac < a {
                assert(at[ac] != at[a]);
            } else {
                assert(at[a] != at[ac]);
            }
            assert(hs2[at[ac] as int] == hs[at[ac] as int]);
            assert(args2.base[BufferId(c as nat)] == args.base[BufferId(c as nat)]);
        }
    }
}

/// A slot taken for one buffer does not affect what the slot of another buffer needs: that buffer's
/// home and span stay the same.
proof fn lemma_holds_kept(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    s: (int, AllocationRange),
    c: int,
    g: AllocationRange,
)
    requires
        allocation_ranges_ok(f, hs, at),
        alone_first(f, s.0),
        alone_first(f, c),
        s.0 != c,
        slot_holds(f, hs, at, args, c, g),
    ensures
        slot_holds(
            f,
            hs.update(at[f.buffers@[s.0].alloc as int] as int, s.1),
            at,
            at_slot(args, s.0, s.1),
            c,
            g,
        ),
{
    reveal(allocation_ranges_ok);
    reveal(alone_first);
    let (ab, ac) = (f.buffers@[s.0].alloc as int, f.buffers@[c].alloc as int);
    assert(ab != ac);
    if ab < ac {
        assert(at[ab] != at[ac]);
    } else {
        assert(at[ac] != at[ab]);
    }
    assert(allocation_fits_range(f, hs, at, ac));
    let xc = f.buffers@[c];
    let tiles = f.den().allocs[xc.den().alloc].tiles;
    lemma_offset_ints(args, at_slot(args, s.0, s.1), tiles, xc.den().first);
    lemma_offset_ints(args, at_slot(args, s.0, s.1), tiles, xc.den().first + xc.den().count);
}

/// The homes of a record with its slots: `hs`, where `slots[i].1` replaces the home of the
/// allocation of buffer `slots[i].0`.
// verus-lint: allow(no-new-open-spec): a fold of one update a slot, which callers compare with the record's homes
pub open spec fn with_slots(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    slots: Seq<(int, AllocationRange)>,
) -> Seq<AllocationRange>
    decreases slots.len(),
{
    if slots.len() == 0 {
        hs
    } else {
        let s = slots.last();
        with_slots(f, hs, at, slots.drop_last()).update(
            at[f.buffers@[s.0].alloc as int] as int,
            s.1,
        )
    }
}

/// A record has as many homes with its slots as without, since a slot only replaces a home.
pub proof fn lemma_with_slots_len(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    slots: Seq<(int, AllocationRange)>,
)
    ensures
        with_slots(f, hs, at, slots).len() == hs.len(),
    decreases slots.len(),
{
    if slots.len() > 0 {
        lemma_with_slots_len(f, hs, at, slots.drop_last());
    }
}

/// **What the record's homes are**: as many as the session's, and each is the session's home at
/// that index or one of the slots.
pub proof fn lemma_with_slots_shape(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    slots: Seq<(int, AllocationRange)>,
    i: int,
)
    requires
        0 <= i < hs.len(),
        allocation_ranges_ok(f, hs, at),
        forall|j: int| 0 <= j < slots.len() ==> alone_first(f, #[trigger] slots[j].0),
    ensures
        with_slots(f, hs, at, slots).len() == hs.len(),
        with_slots(f, hs, at, slots)[i] == hs[i] || exists|j: int|
            0 <= j < slots.len() && with_slots(f, hs, at, slots)[i] == #[trigger] slots[j].1,
    decreases slots.len(),
{
    if slots.len() > 0 {
        let rest = slots.drop_last();
        let n = slots.len() - 1;
        assert forall|j: int| 0 <= j < rest.len() implies alone_first(f, #[trigger] rest[j].0) by {
            assert(rest[j] == slots[j]);
        }
        lemma_with_slots_shape(f, hs, at, rest, i);
        assert(alone_first(f, slots[n].0));
        assert(at[f.buffers@[slots[n].0].alloc as int] < hs.len()) by {
            reveal(allocation_ranges_ok);
            reveal(alone_first);
            assert(allocation_fits_range(f, hs, at, f.buffers@[slots[n].0].alloc as int));
        }
        if with_slots(f, hs, at, slots)[i] != hs[i] && with_slots(f, hs, at, slots)[i]
            != slots[n].1 {
            let j = choose|j: int|
                0 <= j < rest.len() && with_slots(f, hs, at, rest)[i] == #[trigger] rest[j].1;
            assert(rest[j] == slots[j]);
        }
    }
}

/// The arguments that `take_slots` leaves: each buffer `slots[i].0` at the first byte of
/// `slots[i].1`.
// verus-lint: allow(no-new-open-spec): a fold of `at_slot`, which callers compare with the record's frame
pub open spec fn args_with_slots(args: Args, slots: Seq<(int, AllocationRange)>) -> Args
    decreases slots.len(),
{
    if slots.len() == 0 {
        args
    } else {
        let s = slots.last();
        at_slot(args_with_slots(args, slots.drop_last()), s.0, s.1)
    }
}

/// **A record's slots stand in for the homes of their buffers.** Take placed arguments, with every
/// slotted buffer alone in its allocation and at its first tile, no buffer slotted twice, and each
/// slot on its allocation's device and long enough for its buffer. Then the record's homes with its
/// slots fit the frame, and its arguments with the slots' addresses are placed over them. So
/// `records_placed` holds for a record with staging slots and outboxes. Users of this lemma need
/// two more facts, which the record writer must show: each `slots[i].1` is a whole entry of the
/// list made at startup, with its own size and kind and not cut to the buffer, and no slot is used
/// for two buffers of one record (`take_slots` hands each out once).
pub proof fn lemma_slots_home(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    slots: Seq<(int, AllocationRange)>,
)
    requires
        allocation_ranges_ok(f, hs, at),
        placed(f, hs, at, args),
        forall|i: int| 0 <= i < slots.len() ==> alone_first(f, #[trigger] slots[i].0),
        forall|i: int, j: int|
            0 <= i < j < slots.len() ==> #[trigger] slots[i].0 != #[trigger] slots[j].0,
        forall|i: int|
            0 <= i < slots.len() ==> #[trigger] slot_holds(f, hs, at, args, slots[i].0, slots[i].1),
    ensures
        allocation_ranges_ok(f, with_slots(f, hs, at, slots), at),
        placed(f, with_slots(f, hs, at, slots), at, args_with_slots(args, slots)),
    decreases slots.len(),
{
    if slots.len() > 0 {
        let (rest, s) = (slots.drop_last(), slots.last());
        assert forall|i: int| 0 <= i < rest.len() implies alone_first(f, #[trigger] rest[i].0) by {
            assert(rest[i] == slots[i]);
        }
        assert forall|i: int, j: int| 0 <= i < j < rest.len() implies #[trigger] rest[i].0
            != #[trigger] rest[j].0 by {
            assert(rest[i] == slots[i] && rest[j] == slots[j]);
        }
        assert forall|i: int| 0 <= i < rest.len() implies #[trigger] slot_holds(
            f,
            hs,
            at,
            args,
            rest[i].0,
            rest[i].1,
        ) by {
            assert(rest[i] == slots[i]);
        }
        lemma_slots_home(f, hs, at, args, rest);
        let (hs1, a1) = (with_slots(f, hs, at, rest), args_with_slots(args, rest));
        let n = slots.len() - 1;
        assert(s == slots[n]);
        assert(alone_first(f, s.0));
        assert(slot_holds(f, hs, at, args, s.0, s.1));
        assert forall|i: int| 0 <= i < rest.len() implies #[trigger] rest[i].0 != s.0 by {
            assert(rest[i] == slots[i]);
        }
        assert(slot_holds(f, hs1, at, a1, s.0, s.1)) by {
            lemma_holds_through(f, hs, at, args, rest, s.0, s.1);
        }
        lemma_slot_home(f, hs1, at, a1, s.0, s.1);
    }
}

/// What a slot needs over the session's homes still holds over the record's homes with the slots of
/// other buffers.
proof fn lemma_holds_through(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    args: Args,
    rest: Seq<(int, AllocationRange)>,
    c: int,
    g: AllocationRange,
)
    requires
        allocation_ranges_ok(f, hs, at),
        forall|i: int| 0 <= i < rest.len() ==> alone_first(f, #[trigger] rest[i].0),
        forall|i: int| 0 <= i < rest.len() ==> #[trigger] rest[i].0 != c,
        alone_first(f, c),
        slot_holds(f, hs, at, args, c, g),
        forall|i: int|
            0 <= i < rest.len() ==> #[trigger] slot_holds(f, hs, at, args, rest[i].0, rest[i].1),
        forall|i: int, j: int|
            0 <= i < j < rest.len() ==> #[trigger] rest[i].0 != #[trigger] rest[j].0,
        placed(f, hs, at, args),
    ensures
        slot_holds(f, with_slots(f, hs, at, rest), at, args_with_slots(args, rest), c, g),
    decreases rest.len(),
{
    if rest.len() > 0 {
        let (r0, s) = (rest.drop_last(), rest.last());
        let n = rest.len() - 1;
        assert(s == rest[n]);
        assert forall|i: int| 0 <= i < r0.len() implies alone_first(f, #[trigger] r0[i].0)
            && r0[i].0 != c by {
            assert(r0[i] == rest[i]);
        }
        assert forall|i: int| 0 <= i < r0.len() implies #[trigger] slot_holds(
            f,
            hs,
            at,
            args,
            r0[i].0,
            r0[i].1,
        ) by {
            assert(r0[i] == rest[i]);
        }
        assert forall|i: int, j: int| 0 <= i < j < r0.len() implies #[trigger] r0[i].0
            != #[trigger] r0[j].0 by {
            assert(r0[i] == rest[i] && r0[j] == rest[j]);
        }
        lemma_holds_through(f, hs, at, args, r0, c, g);
        assert(forall|i: int| 0 <= i < r0.len() ==> #[trigger] r0[i].0 != s.0) by {
            assert forall|i: int| 0 <= i < r0.len() implies #[trigger] r0[i].0 != s.0 by {
                assert(r0[i] == rest[i]);
            }
        }
        lemma_slots_home(f, hs, at, args, r0);
        lemma_holds_kept(f, with_slots(f, hs, at, r0), at, args_with_slots(args, r0), s, c, g);
    }
}

// ---------------------------------------------------------------- The check at open
/// Whether buffer `b` of `f` is alone in its allocation and starts at its first tile.
pub fn check_alone_first(f: &FrameData, b: u64) -> (r: bool)
    ensures
        r == alone_first(*f, b as int),
{
    proof {
        reveal(alone_first);
    }
    if b >= f.buffers.len() as u64 {
        return false;
    }
    let bi = b as usize;
    if !buffer_ok(f, bi) || f.buffers[bi].first != 0 {
        return false;
    }
    let a = f.buffers[bi].alloc;
    let mut c: usize = 0;
    while c < f.buffers.len()
        invariant
            bi < f.buffers@.len(),
            bi as int == b as int,
            buffer_wf(*f, b as int),
            f.buffers@[b as int].first == 0,
            a == f.buffers@[bi as int].alloc,
            c <= f.buffers@.len(),
            forall|y: int| 0 <= y < c && y != bi ==> #[trigger] f.buffers@[y].alloc != a,
        decreases f.buffers@.len() - c,
    {
        if c != bi && f.buffers[c].alloc == a {
            proof {
                reveal(alone_first);
                assert(f.buffers@[c as int].alloc == f.buffers@[b as int].alloc);
            }
            return false;
        }
        c += 1;
    }
    proof {
        reveal(alone_first);
    }
    true
}

/// The host buffer that event `ev` puts in a slot, if any.
fn find_staged_buffer(ev: &PlanEvent) -> (r: Option<u64>)
    ensures
        r == staged_buffer(*ev),
{
    match ev.doing {
        Doing::Upload { buffer, from: UploadFrom::Unit { .. } } => Some(buffer),
        Doing::Read { buffer } => Some(buffer),
        _ => None,
    }
}

/// Whether a word of term `a` is in buffer `b`.
fn affine_has(a: &AffineData, b: u64) -> (r: bool)
    ensures
        r == affine_word_in(*a, b),
{
    proof {
        reveal(affine_word_in);
    }
    let mut w: usize = 0;
    while w < a.words.len()
        invariant
            w <= a.words@.len(),
            forall|w2: int| 0 <= w2 < w ==> (#[trigger] a.words@[w2]).1.buffer.0 != b,
        decreases a.words@.len() - w,
    {
        if a.words[w].1.buffer.0 == b {
            proof {
                reveal(affine_word_in);
                assert(a.words@[w as int].1.buffer.0 == b);
            }
            return true;
        }
        w += 1;
    }
    proof {
        reveal(affine_word_in);
    }
    false
}

/// Whether a word of a guarded term, in its guards `gs` or its value `v`, is in buffer `b`.
fn guarded_has(gs: &[AffineData], v: &AffineData, b: u64) -> (r: bool)
    ensures
        r == guarded_word_in(gs@, *v, b),
{
    proof {
        reveal(guarded_word_in);
    }
    if affine_has(v, b) {
        return true;
    }
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            !affine_word_in(*v, b),
            forall|k2: int| 0 <= k2 < k ==> !affine_word_in(#[trigger] gs@[k2], b),
        decreases gs@.len() - k,
    {
        if affine_has(&gs[k], b) {
            proof {
                reveal(guarded_word_in);
                assert(affine_word_in(gs@[k as int], b));
            }
            return true;
        }
        k += 1;
    }
    proof {
        reveal(guarded_word_in);
    }
    false
}

/// Whether integer fact `a` reads a word of buffer `b`.
fn fact_has(a: &AssertData, b: u64) -> (r: bool)
    ensures
        r == fact_word_in(*a, b),
{
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => guarded_has(
            guards.as_slice(),
            conclusion,
            b,
        ),
        AssertData::Distinct { guards, value, .. } => guarded_has(guards.as_slice(), value, b),
        AssertData::Apart { left, right } => guarded_has(left.guards.as_slice(), &left.value, b)
            || guarded_has(right.guards.as_slice(), &right.value, b),
    }
}

/// Whether no entry fact of `es` states a value in buffer `b` or reads a word of it.
fn check_unstated(es: &[AssertData], b: u64) -> (r: bool)
    ensures
        r == unstated(es@, b),
{
    proof {
        reveal(unstated);
    }
    let mut y: usize = 0;
    while y < es.len()
        invariant
            y <= es@.len(),
            forall|y2: int| 0 <= y2 < y ==> !#[trigger] fact_word_in(es@[y2], b),
        decreases es@.len() - y,
    {
        if fact_has(&es[y], b) {
            proof {
                reveal(unstated);
                assert(fact_word_in(es@[y as int], b));
            }
            return false;
        }
        y += 1;
    }
    let mut x: usize = 0;
    while x < es.len()
        invariant
            x <= es@.len(),
            forall|y2: int| 0 <= y2 < es@.len() ==> !#[trigger] fact_word_in(es@[y2], b),
            forall|x2: int, c: int|
                0 <= x2 < x && es@[x2] is Stores && 0 <= c < es@[x2]->Stores_view.cells@.len()
                    ==> #[trigger] es@[x2]->Stores_view.cells@[c].buffer.0 != b,
        decreases es@.len() - x,
    {
        if let AssertData::Stores { view, .. } = &es[x] {
            let mut c: usize = 0;
            while c < view.cells.len()
                invariant
                    x < es@.len(),
                    forall|y2: int| 0 <= y2 < es@.len() ==> !#[trigger] fact_word_in(es@[y2], b),
                    es@[x as int] is Stores && es@[x as int]->Stores_view == *view,
                    c <= view.cells@.len(),
                    forall|x2: int, c2: int|
                        0 <= x2 < x && es@[x2] is Stores && 0 <= c2
                            < es@[x2]->Stores_view.cells@.len()
                            ==> #[trigger] es@[x2]->Stores_view.cells@[c2].buffer.0 != b,
                    forall|c2: int| 0 <= c2 < c ==> #[trigger] view.cells@[c2].buffer.0 != b,
                decreases view.cells@.len() - c,
            {
                if view.cells[c].buffer.0 == b {
                    proof {
                        reveal(unstated);
                        assert(es@[x as int]->Stores_view.cells@[c as int].buffer.0 == b);
                    }
                    return false;
                }
                c += 1;
            }
        }
        x += 1;
    }
    proof {
        reveal(unstated);
    }
    true
}

/// **The check at startup**: every buffer that the events `evs` of plan `p` put in a staging slot
/// or an outbox is alone in its allocation, starts at its first tile, and is stated by no entry
/// fact. Refused: the first buffer that is not, by its number.
pub fn check_staged(p: &PlanData, evs: &[PlanEvent]) -> (r: Result<(), u64>)
    ensures
        r is Ok ==> staged_alone(*p, evs@),
{
    let mut e: usize = 0;
    while e < evs.len()
        invariant
            e <= evs@.len(),
            forall|y: int|
                0 <= y < e && #[trigger] staged_buffer(evs@[y]) is Some ==> alone_first(
                    p.frame,
                    staged_buffer(evs@[y])->Some_0 as int,
                ) && unstated(p.entry@, staged_buffer(evs@[y])->Some_0),
        decreases evs@.len() - e,
    {
        if let Some(b) = find_staged_buffer(&evs[e]) {
            if !check_alone_first(&p.frame, b) || !check_unstated(p.entry.as_slice(), b) {
                return Err(b);
            }
        }
        e += 1;
    }
    proof {
        reveal(staged_alone);
    }
    Ok(())
}

} // verus!
