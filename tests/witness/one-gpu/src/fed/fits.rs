//! **The run is one of the deployment's** (`plans::runs_on` of `deploy::one_d`): each of its events
//! is its plan's, with the call that was made and the bytes that were read and written, and every
//! buffer lies in its slot, whole.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::no_codecs,
    coral_spec::execution::memory::*,
    coral_spec::execution::memory::View,
    coral_spec::execution::run::*,
    coral_theorems::execution::run::meet_proof::lemma_tile_meets,
    super::block_words::*,
    super::deploy::*,
    super::feed::*,
    super::plans::*,
    super::run::*,
    super::stated::*,
    super::world::*,
    vstd::arithmetic::mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
    vstd::view::View as _,
};
#[cfg(verus_keep_ghost)]
pub(crate) use crate::fits::{
    KernelShape, contract_at, is_copy_at, is_kernel_at, lemma_block_cell, lemma_block_offset,
    lemma_num, lemma_one_read, lemma_one_write, lemma_ones, lemma_row_count, lemma_scalar,
    lemma_two_reads,
};
#[cfg(verus_keep_ghost)]
pub use super::{copies::*, copy_forms::*, event_parts::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Events
/// The event of contract `c`.
pub open spec fn event_of_contract(c: nat) -> AtomicEvent {
    if c == 0 {
        fill(4)
    } else if c == 1 {
        upload(0, 4)
    } else if c == 2 {
        block_fill()
    } else if c == 3 {
        block_upload()
    } else if c == 4 {
        look_event()
    } else if c == 5 {
        pick_event()
    } else if c == 6 {
        back_contract().events[0]
    } else {
        read_contract().events[0]
    }
}

/// **An event of the run is its plan's**, once its five parts are shown of the contract's event.
proof fn lemma_event_right(j: nat)
    requires
        j < n_events(),
        call_right(event_of_contract(contract_at(j)), j) && ints_right(
            event_of_contract(contract_at(j)),
            j,
        ),
        posts_right(event_of_contract(contract_at(j)), j),
        bytes_right(event_of_contract(contract_at(j)), j) && buffers_right(
            event_of_contract(contract_at(j)),
            j,
        ),
    ensures
        event_right(one_d(), j),
{
    lemma_event_at(j);
    lemma_contract_at(j);
    lemma_contract_event(contract_at(j));
    lemma_event_of_parts(one_d(), event_of_contract(contract_at(j)), j);
}

/// What the copy of event `j` states when it ends: of a record's block that its two ends have the
/// same words, and after the upload what is known of the feed's two words.
pub open spec fn copy_posts(j: nat) -> Seq<MemAssert> {
    if j < 2 || unit_of(j) > 1 {
        Seq::empty()
    } else if unit_of(j) == 0 {
        copied_words(1, 2, 12)
    } else {
        feed_facts() + copied_words(3, 1, 12)
    }
}

/// The fill of event `j`: of the table's 4 words, or of a record's block, 12.
proof fn lemma_fill_event(j: nat)
    requires
        j == 0 || j == 2 || j == 8,
    ensures
        copies_as(
            if j == 0 {
                fill(4)
            } else {
                block_fill()
            },
            j,
        ),
{
    hide(code);
    let words = if j == 0 {
        4int
    } else {
        12int
    };
    assert(copy_shape(j) == (2nat, 1nat, words, 4nat, 0nat) && copy_bytes(j) == 4 * words);
    assert(row_of(j) == DeviceId(0) && peer_of(j) is None && sent_of(j).code == code(0xc1));
    lemma_copies_as(bare_launch(0, 0, code(0xc1), None, copy_slots(2, 1, 4 * words)), j);
}

/// The upload of event `j`: to the table, or to the record's block.
proof fn lemma_upload_event(j: nat)
    requires
        j == 1 || j == 3 || j == 9,
    ensures
        copies_as(
            if j == 1 {
                upload(0, 4)
            } else {
                block_upload()
            },
            j,
        ),
{
    // Hidden: 338,900 with it, 399,625 without (dearest of four seeds).
    hide(code);
    let (to, words) = if j == 1 {
        (0nat, 4int)
    } else {
        (3nat, 12int)
    };
    assert(copy_shape(j) == (1nat, to, words, 4nat, 0nat) && copy_bytes(j) == 4 * words);
    assert(row_of(j) == DeviceId(1) && peer_of(j) == Some(DeviceId(0)) && sent_of(j).code == code(
        0xc0,
    ));
    lemma_copies_as(
        bare_launch(1, 1, code(0xc0), Some(DeviceId(0)), copy_slots(1, to, 4 * words)),
        j,
    );
}

/// The contract's event of a copy `j` of the run copies one block, with the event's own launch.
proof fn lemma_copy_event(j: nat)
    requires
        is_copy_at(j),
    ensures
        copies_as(event_of_contract(contract_at(j)), j),
{
    hide(copies_as);
    if unit_of(j) == 0 {
        lemma_fill_event(j);
    } else if unit_of(j) == 1 {
        lemma_upload_event(j);
    } else {
        lemma_back_event(j);
    }
}

/// What a copy states when it ends holds: of a record's block, that both ends have it. The load's
/// two copies state nothing.
proof fn lemma_copy_posts(e: AtomicEvent, j: nat)
    requires
        is_copy_at(j) && copies_as(e, j),
    ensures
        posts_right(e, j),
{
    if j < 2 || unit_of(j) > 1 {
        lemma_no_posts(e, j);
    } else {
        let k = record_of(j);
        let a = run_args(k);
        lemma_event_at(j);
        lemma_run_args(k);
        assert forall|m: Mem| leaves_there(j, m) implies #[trigger] ints_hold(e.int_post, m, a) by {
            if unit_of(j) == 0 {
                lemma_copied(m, a, 1, 2, staging_of(k), name_slot(k), k);
            } else {
                lemma_copied(m, a, 3, 1, 17, staging_of(k), k);
                lemma_feed_facts(m, a, k);
                lemma_ints_both(feed_facts(), copied_words(3, 1, 12), m, a);
            }
        }
        reveal(posts_right);
    }
}

/// **A copy of the run is its plan's event.**
pub(crate) proof fn lemma_copy_right(j: nat)
    requires
        is_copy_at(j),
    ensures
        event_right(one_d(), j),
{
    let e = event_of_contract(contract_at(j));
    lemma_copy_event(j);
    lemma_copy_calls(e, j);
    lemma_copy_all_bytes(e, j);
    lemma_copy_buffers(e, j);
    lemma_copy_posts(e, j);
    lemma_no_ints(e, j);
    lemma_event_right(j);
}

/// The lookup reads the table and writes the logits; the sampler reads the logits and writes the
/// token.
pub open spec fn kernel_shape(j: nat) -> KernelShape {
    if unit_of(j) == 2 {
        KernelShape {
            from: 0,
            words: 4,
            from_slot: 16,
            to: 6,
            count: 2,
            width: 4,
            codec: 0,
            to_slot: 19,
        }
    } else {
        KernelShape {
            from: 6,
            words: 2,
            from_slot: 19,
            to: 4,
            count: 1,
            width: 8,
            codec: 1,
            to_slot: 18,
        }
    }
}

/// `e` calls as event `j`'s kernel does. The lookup also gets the kept token's place.
#[verifier::opaque]
pub open spec fn kernel_calls_as(e: AtomicEvent, j: nat) -> bool {
    let (x, one, l) = (kernel_shape(j), plain(num(1)), e.launches[0]);
    &&& e.launches.len() == 1 && l.slots == (if unit_of(j) == 2 {
        seq![start_of(x.from), start_of(3), start_of(x.to), start_of(4)]
    } else {
        seq![start_of(x.from), start_of(3), start_of(x.to)]
    })
    &&& l.device == DeviceId(1) && l.peer is None && l.comm is None && l.digest == sent_of(j).code
    &&& l.grid == seq![one, one, one] && l.block == seq![one, one, one]
}

/// It relies on the record's one row, and the lookup also on what is known of the feed's two words.
#[verifier::opaque]
pub open spec fn kernel_relies_as(e: AtomicEvent, j: nat) -> bool {
    let rows = seq![rows_bounded(1, -1), rows_bounded(-1, 1)];
    e.int_pre == (if unit_of(j) == 2 {
        rows + look_facts()
    } else {
        rows
    })
}

/// It reads its first buffer and the block, and the lookup the kept token where the two words say
/// so; and it writes its last.
#[verifier::opaque]
pub open spec fn kernel_views_as(e: AtomicEvent, j: nat) -> bool {
    let x = kernel_shape(j);
    let reads = seq![block_view(x.from, x.words, 4, 0, false), block_view(3, 12, 4, 0, false)];
    &&& e.reads == (if unit_of(j) == 2 {
        reads.push(kept_entry_view())
    } else {
        reads
    })
    &&& e.writes == seq![block_view(x.to, x.count, x.width, x.codec, true)]
}

/// The lookup states nothing when it ends, and the sampler what its token is.
#[verifier::opaque]
pub open spec fn kernel_says_as(e: AtomicEvent, j: nat) -> bool {
    e.int_post == (if unit_of(j) == 3 {
        token_facts()
    } else {
        Seq::empty()
    })
}

/// `e` has the parts of event `j`'s kernel.
pub open spec fn kernel_as(e: AtomicEvent, j: nat) -> bool {
    kernel_calls_as(e, j) && kernel_relies_as(e, j) && kernel_views_as(e, j) && kernel_says_as(e, j)
        && e.preds.len() == 0
}

/// The lookup's event has the parts of its kernel (`kernel_as`).
proof fn lemma_look_as(j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 2,
    ensures
        kernel_as(look_event(), j),
{
    reveal(kernel_calls_as);
    reveal(kernel_relies_as);
    reveal(kernel_views_as);
    reveal(kernel_says_as);
    let (e, v, v2) = (look_event(), block_view(0, 4, 4, 0, false), block_view(3, 12, 4, 0, false));
    assert(e.reads =~= seq![v, v2].push(kept_entry_view()));
    assert(e.launches[0].slots == look_slots() && sent_of(j).code == look_code());
}

/// The sampler's event has them too.
proof fn lemma_pick_as(j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 3,
    ensures
        kernel_as(pick_event(), j),
{
    reveal(kernel_calls_as);
    reveal(kernel_relies_as);
    reveal(kernel_views_as);
    reveal(kernel_says_as);
    assert(pick_event().launches[0].slots == pick_slots() && sent_of(j).code == pick_code());
}

/// So the contract's event of either kernel has them.
proof fn lemma_kernel_event(j: nat)
    requires
        is_kernel_at(j),
    ensures
        kernel_as(event_of_contract(contract_at(j)), j),
{
    if unit_of(j) == 2 {
        lemma_look_as(j);
    } else {
        lemma_pick_as(j);
    }
}

/// The slots that the kernel of event `j` reads: its first buffer's, the block's, and for the
/// lookup of record 2 the kept token's.
pub open spec fn kernel_reads(j: nat) -> ISet<Addr> {
    let two = slot_bytes(kernel_shape(j).from_slot).union(slot_bytes(17));
    if unit_of(j) == 2 && record_of(j) == 2 {
        two.union(slot_bytes(18))
    } else {
        two
    }
}

/// The buffers of the kernel lie at the slots that the run says.
proof fn lemma_kernel_places(j: nat)
    requires
        is_kernel_at(j),
    ensures
        ({
            let (a, x) = (run_args(record_of(j)), kernel_shape(j));
            &&& a.base.contains_key(BufferId(x.from)) && a.base[BufferId(x.from)] == slot_addr(
                x.from_slot,
            )
            &&& a.base.contains_key(BufferId(3)) && a.base[BufferId(3)] == slot_addr(17)
            &&& a.base.contains_key(BufferId(x.to)) && a.base[BufferId(x.to)] == slot_addr(
                x.to_slot,
            )
            &&& a.base.contains_key(BufferId(4)) && a.base[BufferId(4)] == slot_addr(18)
            &&& a.ints.contains_key(ParamId(0)) && a.ints[ParamId(0)] == 1
            &&& a.ints.contains_key(ParamId(1)) && a.ints[ParamId(1)] == record_of(j) - 1 && 0
                < record_of(j) < 3
        }),
        stated_reads(j) == kernel_reads(j) && stores_of(j) == slot_bytes(kernel_shape(j).to_slot),
{
    lemma_event_at(j);
    lemma_run_args(record_of(j));
    assert(loads_of(j) =~= kernel_reads(j)) by {
        let x = kernel_shape(j);
        assert(reads_slot(j, x.from_slot) && reads_slot(j, 17));
        assert(unit_of(j) == 2 && record_of(j) == 2 ==> reads_slot(j, 18));
    }
}

/// What the lookup decides by is there, for the record's own arguments.
proof fn lemma_look_there(m: Mem, j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 2 && decides_by(j, m),
    ensures
        there(m, run_args(record_of(j)), record_of(j)),
{
    lemma_kernel_places(j);
}

/// Two lists of facts, none of which says that two places lie apart, one after the other.
proof fn lemma_none_apart(x: Seq<MemAssert>, y: Seq<MemAssert>, all: Seq<MemAssert>)
    requires
        all == x + y,
        forall|i: int| 0 <= i < x.len() ==> !((#[trigger] x[i]) is Apart),
        forall|i: int| 0 <= i < y.len() ==> !((#[trigger] y[i]) is Apart),
    ensures
        forall|i: int| 0 <= i < all.len() ==> !((#[trigger] all[i]) is Apart),
{
    assert forall|i: int| 0 <= i < all.len() implies !((#[trigger] all[i]) is Apart) by {
        if i < x.len() {
            assert(all[i] == x[i]);
        } else {
            assert(all[i] == y[i - x.len()]);
        }
    }
}

/// What the lookup relies on beside its rows' bounds holds: the two words' facts, and the bounds of
/// `prev`.
proof fn lemma_look_facts(m: Mem, a: Args, k: nat)
    requires
        there(m, a, k),
    ensures
        ints_hold(look_facts(), m, a),
        forall|i: int| 0 <= i < look_facts().len() ==> !((#[trigger] look_facts()[i]) is Apart),
{
    let two = seq![prev_bounded(0, 1), prev_bounded(1, -1)];
    lemma_feed_facts(m, a, k);
    lemma_prev_bounds(m, a, k - 1);
    lemma_ints_both(feed_facts(), two, m, a);
    lemma_none_apart(feed_facts(), two, look_facts());
}

/// The lookup's facts before it hold: one row, the two words, and `prev`.
proof fn lemma_look_ints(m: Mem, a: Args, k: nat, all: Seq<MemAssert>)
    requires
        there(m, a, k),
        a.ints.contains_key(ParamId(0)) && a.ints[ParamId(0)] == 1,
        all == seq![rows_bounded(1, -1), rows_bounded(-1, 1)] + look_facts(),
    ensures
        ints_hold(all, m, a),
        forall|i: int| 0 <= i < all.len() ==> !((#[trigger] all[i]) is Apart),
{
    let rows = seq![rows_bounded(1, -1), rows_bounded(-1, 1)];
    lemma_bounds_hold(a, rows);
    lemma_look_facts(m, a, k);
    assert(ints_hold(rows, m, a));
    lemma_ints_both(rows, look_facts(), m, a);
    lemma_none_apart(rows, look_facts(), all);
}

/// **The kernel's facts before it hold**: the record has one row, and what the lookup relies on
/// beside that is in the block.
proof fn lemma_one_row(e: AtomicEvent, j: nat)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        ints_right(e, j),
{
    reveal(kernel_relies_as);
    let k = record_of(j);
    let a = run_args(k);
    lemma_kernel_places(j);
    if unit_of(j) == 2 {
        assert forall|m: Mem| decides_by(j, m) implies #[trigger] ints_hold(e.int_pre, m, a) by {
            lemma_look_there(m, j);
            lemma_look_ints(m, a, k, e.int_pre);
        }
        lemma_run_decides(j);
        lemma_look_there(run_mem(j), j);
        lemma_look_ints(run_mem(j), a, k, e.int_pre);
    } else {
        lemma_bounds_hold(a, seq![rows_bounded(1, -1), rows_bounded(-1, 1)]);
    }
    reveal(ints_right);
}

/// The words of the kernel's call.
proof fn lemma_kernel_words(e: AtomicEvent, j: nat, m: Mem)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        received(e.launches[0], run_args(record_of(j)), m) == sent_of(j).words,
{
    reveal(kernel_calls_as);
    let (l, a, x) = (e.launches[0], run_args(record_of(j)), kernel_shape(j));
    lemma_kernel_places(j);
    lemma_pointer(l, a, m, 0, x.from, x.from_slot);
    lemma_pointer(l, a, m, 1, 3, 17);
    lemma_pointer(l, a, m, 2, x.to, x.to_slot);
    if unit_of(j) == 2 {
        lemma_pointer(l, a, m, 3, 4, 18);
    }
    assert(received(l, a, m).len() == l.slots.len()) by {
        reveal(received);
    }
    assert(received(l, a, m) =~= sent_of(j).words);
}

/// The kernel's call.
proof fn lemma_kernel_calls(e: AtomicEvent, j: nat)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        call_right(e, j),
{
    reveal(kernel_calls_as);
    let a = run_args(record_of(j));
    let l = e.launches[0];
    assert forall|m: Mem| #[trigger]
        received(l, a, m) == sent_of(j).words && dims_eval(m, a, l.grid, sent_of(j).grid)
            && dims_eval(m, a, l.block, sent_of(j).block) by {
        lemma_kernel_words(e, j, m);
        lemma_ones(m, a);
    }
    reveal(call_right);
}

/// Three views read what each reads.
proof fn lemma_three_reads(m: Mem, a: Args, vs: Seq<View>)
    requires
        vs.len() == 3,
    ensures
        forall|x: Addr| #[trigger]
            views_footprint(m, a, vs).contains(x) <==> view_footprint(m, a, vs[0]).contains(x)
                || view_footprint(m, a, vs[1]).contains(x) || view_footprint(m, a, vs[2]).contains(
                x,
            ),
{
    assert forall|x: Addr| #[trigger] views_footprint(m, a, vs).contains(x) implies view_footprint(
        m,
        a,
        vs[0],
    ).contains(x) || view_footprint(m, a, vs[1]).contains(x) || view_footprint(
        m,
        a,
        vs[2],
    ).contains(x) by {
        let i = choose|i: int|
            0 <= i < vs.len() && #[trigger] view_footprint(m, a, vs[i]).contains(x);
        assert(i == 0 || i == 1 || i == 2);
    }
}

/// The lookup's three reads: the table, the block, and in record 2 the kept token.
proof fn lemma_look_reads(m: Mem, j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 2 && decides_by(j, m),
    ensures
        views_footprint(
            m,
            run_args(record_of(j)),
            seq![block_view(0, 4, 4, 0, false), block_view(3, 12, 4, 0, false)].push(
                kept_entry_view(),
            ),
        ) == kernel_reads(j),
{
    let (k, v, v2) = (record_of(j), block_view(0, 4, 4, 0, false), block_view(3, 12, 4, 0, false));
    let a = run_args(k);
    lemma_kernel_places(j);
    lemma_look_there(m, j);
    lemma_block(m, a, 0, 4, 4, 0, false, 16);
    lemma_block(m, a, 3, 12, 4, 0, false, 17);
    lemma_kept_read(m, a, k);
    let vs = seq![v, v2].push(kept_entry_view());
    assert(vs.len() == 3 && vs[0] == v && vs[1] == v2 && vs[2] == kept_entry_view());
    lemma_three_reads(m, a, vs);
    assert(views_footprint(m, a, vs) =~= kernel_reads(j));
}

/// The sampler's two reads: the logits and the block.
proof fn lemma_pick_reads(m: Mem, j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 3,
    ensures
        views_footprint(
            m,
            run_args(record_of(j)),
            seq![block_view(6, 2, 4, 0, false), block_view(3, 12, 4, 0, false)],
        ) == kernel_reads(j),
{
    let a = run_args(record_of(j));
    lemma_kernel_places(j);
    lemma_block(m, a, 6, 2, 4, 0, false, 19);
    lemma_block(m, a, 3, 12, 4, 0, false, 17);
    lemma_two_reads(
        m,
        a,
        block_view(6, 2, 4, 0, false),
        block_view(3, 12, 4, 0, false),
        slot_bytes(19),
        slot_bytes(17),
    );
}

/// The kernel's one write.
proof fn lemma_kernel_writes(m: Mem, j: nat)
    requires
        is_kernel_at(j),
    ensures
        ({
            let x = kernel_shape(j);
            views_write_bytes(
                m,
                run_args(record_of(j)),
                seq![block_view(x.to, x.count, x.width, x.codec, true)],
            ) == stores_of(j)
        }),
{
    let (a, x) = (run_args(record_of(j)), kernel_shape(j));
    lemma_kernel_places(j);
    lemma_block(m, a, x.to, x.count, x.width, x.codec, true, x.to_slot);
    lemma_one_write(m, a, block_view(x.to, x.count, x.width, x.codec, true), slot_bytes(x.to_slot));
}

/// The kernel reads the slots that the run says.
proof fn lemma_kernel_reads(e: AtomicEvent, j: nat, m: Mem)
    requires
        is_kernel_at(j) && kernel_views_as(e, j) && decides_by(j, m),
    ensures
        views_footprint(m, run_args(record_of(j)), e.reads) == kernel_reads(j),
{
    reveal(kernel_views_as);
    if unit_of(j) == 2 {
        lemma_look_reads(m, j);
    } else {
        lemma_pick_reads(m, j);
    }
}

/// The kernel's bytes: it reads its first buffer, the block and, where the block says so, the kept
/// token, and writes its last.
proof fn lemma_kernel_bytes(e: AtomicEvent, j: nat)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        bytes_right(e, j),
{
    let a = run_args(record_of(j));
    lemma_kernel_places(j);
    assert forall|m: Mem| decides_by(j, m) implies #[trigger] views_footprint(m, a, e.reads)
        == stated_reads(j) by {
        lemma_kernel_reads(e, j, m);
    }
    assert forall|m: Mem| #[trigger] views_write_bytes(m, a, e.writes) == stores_of(j) by {
        reveal(kernel_views_as);
        lemma_kernel_writes(m, j);
    }
    reveal(bytes_right);
}

/// The kernel's buffers.
proof fn lemma_kernel_buffers(e: AtomicEvent, j: nat)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        buffers_right(e, j),
{
    reveal(kernel_views_as);
    let x = kernel_shape(j);
    let (v, v2, v3) = (
        block_view(x.from, x.words, 4, 0, false),
        block_view(3, 12, 4, 0, false),
        block_view(x.to, x.count, x.width, x.codec, true),
    );
    assert(written_buffer(j) == x.to && forall|b: nat|
        names_buffer(j, b) <==> b == x.from || b == 3 || b == x.to || unit_of(j) == 2 && b == 4);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0) by {
        lemma_block_touches(x.from, x.words, 4, 0, false, b);
        lemma_block_touches(3, 12, 4, 0, false, b);
        lemma_block_touches(x.to, x.count, x.width, x.codec, true, b);
        assert(e.reads[0] == v && e.reads[1] == v2 && e.writes[0] == v3);
        if b.0 == x.from {
            assert(view_touches(e.reads[0], b));
        }
        if b.0 == 3 {
            assert(view_touches(e.reads[1], b));
        }
        if b.0 == x.to {
            assert(view_touches(e.writes[0], b));
        }
        if unit_of(j) == 2 {
            lemma_kept_touches(b);
            assert(e.reads.len() == 3 && e.reads[2] == kept_entry_view());
            assert(b.0 == 4 ==> view_touches(e.reads[2], b));
        }
    }
    assert forall|i: int, b: BufferId|
        0 <= i < e.writes.len() && #[trigger] cells_in(e.writes[i].write_units, b) implies b.0
        == written_buffer(j) by {
        lemma_block_touches(x.to, x.count, x.width, x.codec, true, b);
    }
    lemma_block_touches(x.to, x.count, x.width, x.codec, true, BufferId(x.to));
    reveal(buffers_right);
}

/// What a kernel states when it ends holds: the lookup states nothing, and the sampler that its
/// token is 0 or 1.
proof fn lemma_kernel_posts(e: AtomicEvent, j: nat)
    requires
        is_kernel_at(j) && kernel_as(e, j),
    ensures
        posts_right(e, j),
{
    reveal(kernel_says_as);
    if unit_of(j) == 2 {
        lemma_no_posts(e, j);
    } else {
        let k = record_of(j);
        let a = run_args(k);
        lemma_kernel_places(j);
        assert forall|m: Mem| leaves_there(j, m) implies #[trigger] ints_hold(e.int_post, m, a) by {
            lemma_token_facts(m, a, k);
        }
        reveal(posts_right);
    }
}

/// **The kernel's event is the plan's.**
pub(crate) proof fn lemma_kernel_right(j: nat)
    requires
        is_kernel_at(j),
    ensures
        event_right(one_d(), j),
{
    let e = event_of_contract(contract_at(j));
    lemma_kernel_event(j);
    lemma_kernel_calls(e, j);
    lemma_kernel_bytes(e, j);
    lemma_kernel_buffers(e, j);
    lemma_one_row(e, j);
    lemma_kernel_posts(e, j);
    lemma_event_right(j);
}

/// The upload before a lookup is of the same record, a later one than the first, and writes the
/// block.
proof fn lemma_decider_at(j: nat)
    requires
        j < n_events() && decides(j),
    ensures
        ({
            let i = (j - 1) as nat;
            &&& is_kernel_at(j) && 0 < record_of(j) < 3
            &&& row_of(i) == DeviceId(1) && row_of(j) == DeviceId(1)
            &&& i < n_events() && unit_of(i) == 1 && record_of(i) == record_of(j)
            &&& written_buffer(i) == 3 && !is_read_at(i)
        }),
{
    lemma_event_at(j);
    lemma_event_at((j - 1) as nat);
}

/// An event whose call is the card's is one launch on it.
proof fn lemma_event_on_card(j: nat)
    requires
        event_right(one_d(), j) && row_of(j) == DeviceId(1),
    ensures
        event_in(one_d(), j).launches.len() == 1 && event_in(one_d(), j).launches[0].device
            == DeviceId(1),
{
    reveal(event_right);
}

/// So two of them share the card.
proof fn lemma_share_card(i: nat, j: nat)
    requires
        event_right(one_d(), i) && event_right(one_d(), j),
        row_of(i) == DeviceId(1) && row_of(j) == DeviceId(1),
    ensures
        share_card(event_in(one_d(), i), event_in(one_d(), j)),
{
    lemma_event_on_card(i);
    lemma_event_on_card(j);
    let (e, e2) = (event_in(one_d(), i), event_in(one_d(), j));
    reveal(share_card);
    assert(launched_on(e, DeviceId(1)) && may_touch(e2, DeviceId(1)));
}

/// An event that is no read writes into its buffer.
proof fn lemma_writes_its_buffer(j: nat)
    requires
        event_right(one_d(), j) && !is_read_at(j),
    ensures
        event_writes_buffer(event_in(one_d(), j), BufferId(written_buffer(j))),
{
    reveal(event_right);
    reveal(event_writes_buffer);
}

/// A kernel's event in the plan is the event of its contract.
proof fn lemma_event_by_contract(j: nat)
    requires
        is_kernel_at(j),
    ensures
        event_in(one_d(), j) == event_of_contract(contract_at(j)),
{
    lemma_event_at(j);
    lemma_contract_at(j);
    lemma_contract_event(contract_at(j));
}

/// An event with the parts of the lookup's kernel reads the block second.
proof fn lemma_kernel_reads_block(e: AtomicEvent, j: nat)
    requires
        kernel_as(e, j) && decides(j),
    ensures
        e.reads.len() == 3 && e.reads[1] == block_view(3, 12, 4, 0, false),
{
    reveal(kernel_views_as);
}

/// The lookup's second read is the view of the block.
proof fn lemma_lookup_views(j: nat)
    requires
        is_kernel_at(j) && decides(j),
    ensures
        event_in(one_d(), j).reads.len() == 3 && event_in(one_d(), j).reads[1] == block_view(
            3,
            12,
            4,
            0,
            false,
        ),
{
    lemma_event_by_contract(j);
    lemma_kernel_event(j);
    lemma_kernel_reads_block(event_in(one_d(), j), j);
}

/// That view's cell is in the block.
proof fn lemma_block_view_cell()
    ensures
        cells_in(block_view(3, 12, 4, 0, false).cells, BufferId(3)),
{
    let cs = block_view(3, 12, 4, 0, false).cells;
    assert(cs.len() == 1 && cs[0].buffer == BufferId(3));
}

/// An event accesses the buffer of a cell that it reads.
proof fn lemma_read_accesses(e: AtomicEvent, k: int, b: BufferId)
    requires
        0 <= k < e.reads.len() && cells_in(e.reads[k].cells, b),
    ensures
        event_accesses(e, b),
{
    reveal(event_accesses);
}

/// The lookup reads the block.
proof fn lemma_lookup_reads_block(j: nat)
    requires
        is_kernel_at(j) && decides(j),
    ensures
        event_accesses(event_in(one_d(), j), BufferId(3)),
{
    lemma_lookup_views(j);
    lemma_block_view_cell();
    lemma_read_accesses(event_in(one_d(), j), 1, BufferId(3));
}

/// The block is one tile, in each record after the first.
proof fn lemma_block_is_a_tile(k: nat)
    requires
        0 < k < 3,
    ensures
        tiles_meet(one_d().plans[plan_of(k) as int].frame, BufferId(3), BufferId(3)),
{
    lemma_plan_frame(k);
    let (f, b) = (one_d().plans[plan_of(k) as int].frame, BufferId(3));
    reveal(tiles_meet);
    assert(f.buffers.contains_key(b) && f.buffers[b].count == 1);
}

/// **The lookup meets the upload before it**: the upload writes the block, buffer 3, which is one
/// tile, and the lookup reads it.
pub proof fn lemma_decider_meets(j: nat)
    requires
        j < n_events() && decides(j),
        event_right(one_d(), (j - 1) as nat) && event_right(one_d(), j),
    ensures
        events_meet(
            one_d().plans[plan_of(record_of(j)) as int].frame,
            event_in(one_d(), (j - 1) as nat),
            event_in(one_d(), j),
        ),
{
    let i = (j - 1) as nat;
    lemma_decider_at(j);
    lemma_share_card(i, j);
    lemma_writes_its_buffer(i);
    lemma_lookup_reads_block(j);
    lemma_block_is_a_tile(record_of(j));
    let f = one_d().plans[plan_of(record_of(j)) as int].frame;
    lemma_tile_meets(f, event_in(one_d(), i), event_in(one_d(), j), BufferId(3), BufferId(3));
}

/// **The host's read is the plan's**: it names no memory in its call, reads the outbox and writes
/// nothing.
pub(crate) proof fn lemma_read_right(j: nat)
    requires
        j < n_events(),
        unit_of(j) == 5,
    ensures
        event_right(one_d(), j),
{
    lemma_read_is_event(j);
    lemma_read_calls(j);
    lemma_read_bytes(j);
    lemma_no_ints(read_contract().events[0], j);
    lemma_no_posts(read_contract().events[0], j);
    lemma_event_right(j);
}

// ---------------------------------------------------------------- Frames
/// Each plan has buffers 0 to the last of its list, each one allocation of one size on one row.
pub proof fn lemma_plan_frame(k: nat)
    requires
        k < 3,
    ensures
        ({
            let f = one_d().plans[plan_of(k) as int].frame;
            &&& forall|b: BufferId| #[trigger] f.buffers.contains_key(b) <==> b.0 < n_buffers(k)
            &&& forall|b: BufferId|
                b.0 < n_buffers(k) ==> #[trigger] f.buffers[b] == (BufferFrame {
                    alloc: AllocId(b.0),
                    first: 0,
                    count: 1,
                })
            &&& forall|a: AllocId| #[trigger] f.allocs.contains_key(a) <==> a.0 < n_buffers(k)
            &&& forall|a: AllocId|
                a.0 < n_buffers(k) ==> #[trigger] f.allocs[a] == alloc_of(
                    slot_row(slot_at(k, a.0)).0,
                    slot_size(slot_at(k, a.0)) as int,
                )
            &&& k == 0 ==> forall|p: ParamId| !#[trigger] f.params.contains_key(p)
            &&& k > 0 ==> forall|p: ParamId|
                (#[trigger] f.params.contains_key(p) <==> p.0 < 2) && (p.0 == 0 ==> f.params[p] == (
                ParamRange { lo: 1, hi: 1 })) && (p.0 == 1 ==> f.params[p] == (ParamRange {
                    lo: 0,
                    hi: 1,
                }))
        }),
{
    hide(one_d);
    lemma_parts();
    let f = one_d().plans[plan_of(k) as int].frame;
    assert forall|a: AllocId| a.0 < n_buffers(k) implies #[trigger] f.allocs[a] == alloc_of(
        slot_row(slot_at(k, a.0)).0,
        slot_size(slot_at(k, a.0)) as int,
    ) by {
        assert(a.0 == 0 || a.0 == 1 || a.0 == 2 || a.0 == 3 || a.0 == 4 || a.0 == 5 || a.0 == 6);
    }
}

} // verus!
