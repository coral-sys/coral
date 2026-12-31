//! **The run is one of the builder's plans'** (`plans::runs_on` of `deploy::one_d`): each of its
//! events is its plan's, with the call that was made, the bytes that were read and written, and the
//! words that a copy says are the same. `kernels` has what the two kernels do at any arguments,
//! `copies` what a copy does; here both are the run's.
#[cfg(verus_keep_ghost)]
use {
    super::block_words::lemma_copied, super::cells::*, super::deploy::*, super::kernels::*,
    super::plan_numbers::*, super::plans::*, super::run::*, super::size::*, super::stated::*,
    super::world::*, coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*, coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
pub(crate) use crate::fits::{
    is_copy_at, is_kernel_at, lemma_block_cell, lemma_num, lemma_one_read, lemma_one_write,
    lemma_scalar,
};
#[cfg(verus_keep_ghost)]
pub use super::{copies::*, copy_forms::*, event_parts::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Events
/// The contract of event `j`: its number.
pub open spec fn contract_at(j: nat) -> nat {
    unit_contract(plan_of(record_of(j)), unit_of(j))
}

/// The event of contract `c`.
pub open spec fn event_of_contract(c: nat) -> AtomicEvent {
    if c == 0 {
        look_event()
    } else if c == 1 {
        pick_event()
    } else if c == 2 {
        back_contract().events[0]
    } else if c == 3 {
        read_contract().events[0]
    } else if c == 4 {
        block_fill()
    } else if c == 5 {
        block_upload()
    } else if c == 6 {
        table_fill()
    } else {
        table_upload()
    }
}

/// There are eight contracts, and it is one of them.
proof fn lemma_contract_there(j: nat)
    requires
        j < n_events(),
    ensures
        contract_at(j) < 8,
{
    lemma_event_at(j);
}

/// The plan's contract for event `j` has one event, and it is `event_of_contract`'s.
proof fn lemma_event_of(j: nat)
    requires
        j < n_events(),
    ensures
        contract_of(one_d(), plan_of(record_of(j)), unit_of(j) as int).events.len() == 1,
        event_in(one_d(), j) == event_of_contract(contract_at(j)),
        one_d().contracts.contains_key(
            plan_unit(one_d(), plan_of(record_of(j)), unit_of(j) as int).contract,
        ),
{
    lemma_contract_there(j);
    lemma_contract_at(j);
    lemma_contract_event(contract_at(j));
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
    lemma_event_of(j);
    lemma_event_of_parts(one_d(), event_of_contract(contract_at(j)), j);
}

// ---------------------------------------------------------------- Copies
/// What the copy of event `j` states when it ends: of a record's block that its two ends have the
/// same words.
pub open spec fn copy_posts(j: nat) -> Seq<MemAssert> {
    if j < 2 || unit_of(j) > 1 {
        Seq::empty()
    } else if unit_of(j) == 0 {
        copied_words(SLOT, SOURCE, BLOCK_WORDS as int)
    } else {
        copied_words(BLOCK, SLOT, BLOCK_WORDS as int)
    }
}

/// The load's fill and upload: 16 bytes, one by one.
proof fn lemma_table_event(j: nat)
    requires
        j < 2,
    ensures
        copies_as(
            if j == 0 {
                table_fill()
            } else {
                table_upload()
            },
            j,
        ),
{
    // Hidden: 132,887 with it, 192,063 without (dearest of four seeds).
    hide(code);
    let e = if j == 0 {
        table_fill()
    } else {
        table_upload()
    };
    let x = copy_shape(j);
    assert(copy_bytes(j) == 16);
    assert(row_of(j) == DeviceId(j) && peer_of(j) == if j == 0 {
        None
    } else {
        Some(DeviceId(0))
    });
    lemma_copies_as(e.launches[0], j);
    let c = copy_of_block(
        e.launches[0],
        block_view(x.0, x.2, x.3, x.4, false),
        block_view(x.1, x.2, x.3, x.4, true),
    );
    assert(e == c && stating(c, copy_posts(j)) == c);
}

/// A record's fill: 192 words, which are the same at both ends.
proof fn lemma_block_filled(j: nat)
    requires
        j == 2 || j == 8,
    ensures
        copies_as(block_fill(), j),
{
    let n = BLOCK_WORDS as int;
    assert(copy_shape(j) == (SOURCE as nat, SLOT as nat, n, 4nat, 0nat) && copy_bytes(j) == 4 * n);
    assert(row_of(j) == DeviceId(0) && peer_of(j) is None && sent_of(j).code == code(0xc1));
    assert(copy_posts(j) == copied_words(SLOT, SOURCE, n));
    lemma_copies_as(
        bare_launch(3, 0, code(0xc1), None, copy_slots(SOURCE as nat, SLOT as nat, 4 * n)),
        j,
    );
}

/// A record's upload: the same words again.
proof fn lemma_block_uploaded(j: nat)
    requires
        j == 3 || j == 9,
    ensures
        copies_as(block_upload(), j),
{
    let n = BLOCK_WORDS as int;
    assert(copy_shape(j) == (SLOT as nat, BLOCK as nat, n, 4nat, 0nat) && copy_bytes(j) == 4 * n);
    assert(row_of(j) == DeviceId(1) && peer_of(j) == Some(DeviceId(0)) && sent_of(j).code == code(
        0xc0,
    ));
    assert(copy_posts(j) == copied_words(BLOCK, SLOT, n));
    lemma_copies_as(
        bare_launch(
            2,
            1,
            code(0xc0),
            Some(DeviceId(0)),
            copy_slots(SLOT as nat, BLOCK as nat, 4 * n),
        ),
        j,
    );
}

/// It is a copy of one block, with its own launch.
proof fn lemma_copy_event(j: nat)
    requires
        is_copy_at(j),
    ensures
        copies_as(event_of_contract(contract_at(j)), j),
{
    hide(copies_as);
    if j < 2 {
        lemma_table_event(j);
    } else if unit_of(j) == 0 {
        lemma_block_filled(j);
    } else if unit_of(j) == 1 {
        lemma_block_uploaded(j);
    } else {
        lemma_back_event(j);
    }
}

/// What it states when it ends holds: its two ends have the same bytes.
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
                lemma_copied(m, a, SLOT, SOURCE, name_slot(k), 33);
            } else {
                lemma_copied(m, a, BLOCK, SLOT, 33, 17);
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
    assert(e.int_pre.len() == 0);
    lemma_no_ints(e, j);
    lemma_event_right(j);
}

// ---------------------------------------------------------------- Kernels
/// The kernels' buffers lie in the table's slot (16), the block's (17), the token's (18) and the
/// logits' (19).
proof fn lemma_kernel_places(j: nat)
    requires
        is_kernel_at(j),
    ensures
        ({
            let a = run_args(record_of(j));
            &&& kernels_placed(a)
            &&& a.base[BufferId(TABLE as nat)] == slot_addr(16) && a.base[BufferId(BLOCK as nat)]
                == slot_addr(17)
            &&& a.base[BufferId(PICKED as nat)] == slot_addr(18) && a.base[BufferId(LOGITS as nat)]
                == slot_addr(19)
        }),
{
    lemma_event_at(j);
    lemma_run_args(record_of(j));
}

/// The lookup reads the block's token and the table, and writes the logits, whole.
proof fn lemma_look_slots(j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 2,
    ensures
        stated_reads(j) == look_reads(run_args(record_of(j))),
        stores_of(j) == bytes_at(run_args(record_of(j)), logits_place(LOGITS)),
{
    let a = run_args(record_of(j));
    lemma_kernel_places(j);
    lemma_value_len(token_place(BLOCK), 1, 4);
    lemma_value_len(table_place(TABLE), 4, 4);
    lemma_value_len(logits_place(LOGITS), 2, 4);
    assert forall|x: Addr| #[trigger] loads_of(j).contains(x) <==> look_reads(a).contains(x) by {
        if look_reads(a).contains(x) {
            assert(in_slot(x, 16) || in_slot(x, 17));
        }
    }
    assert(loads_of(j) =~= look_reads(a));
    assert(slot_bytes(19) =~= bytes_at(a, logits_place(LOGITS)));
}

/// The sampler reads the logits and the block's settings and position, and writes the token, whole.
proof fn lemma_pick_slots(j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 3,
    ensures
        stated_reads(j) == pick_reads(run_args(record_of(j))),
        stores_of(j) == bytes_at(run_args(record_of(j)), picked_place(PICKED)),
{
    let a = run_args(record_of(j));
    lemma_kernel_places(j);
    lemma_value_len(logits_place(LOGITS), 2, 4);
    lemma_value_len(settings_place(BLOCK), 7, 4);
    lemma_value_len(position_place(BLOCK), 1, 8);
    lemma_value_len(picked_place(PICKED), 1, 8);
    assert forall|x: Addr| #[trigger] loads_of(j).contains(x) <==> pick_reads(a).contains(x) by {
        if pick_reads(a).contains(x) {
            assert(in_slot(x, 19) || in_slot(x, 17));
        }
    }
    assert(loads_of(j) =~= pick_reads(a));
    assert(slot_bytes(18) =~= bytes_at(a, picked_place(PICKED)));
}

/// What a kernel's event has to be is the lookup's.
proof fn lemma_look_right(j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 2,
    ensures
        call_right(look_event(), j) && bytes_right(look_event(), j) && buffers_right(
            look_event(),
            j,
        ),
        look_event().int_pre.len() == 0 && look_event().int_post.len() == 0,
{
    let (e, a) = (look_event(), run_args(record_of(j)));
    lemma_kernel_places(j);
    lemma_look_slots(j);
    lemma_look_call(run_mem(0), a);
    assert(addr_plus(slot_addr(16), 0) == slot_addr(16) && addr_plus(slot_addr(19), 0) == slot_addr(
        19,
    ));
    assert(look_words(a) =~= sent_of(j).words);
    assert forall|m: Mem| #[trigger]
        received(e.launches[0], a, m) == sent_of(j).words && dims_eval(
            m,
            a,
            e.launches[0].grid,
            sent_of(j).grid,
        ) && dims_eval(m, a, e.launches[0].block, sent_of(j).block) by {
        lemma_look_call(m, a);
    }
    reveal(call_right);
    assert forall|m: Mem|
        views_footprint(m, a, e.reads) == stated_reads(j) && views_write_bytes(m, a, e.writes)
            == stores_of(j) by {
        lemma_look_bytes(m, a);
    }
    reveal(bytes_right);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0) by {
        lemma_look_buffers(b);
    }
    assert forall|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) implies b.0
        == written_buffer(j) by {
        assert(w == 0);
        lemma_look_buffers(b);
    }
    lemma_look_buffers(BufferId(LOGITS as nat));
    reveal(buffers_right);
}

/// Or the sampler's.
proof fn lemma_pick_right(j: nat)
    requires
        is_kernel_at(j) && unit_of(j) == 3,
    ensures
        call_right(pick_event(), j) && bytes_right(pick_event(), j) && buffers_right(
            pick_event(),
            j,
        ),
        pick_event().int_pre.len() == 0 && pick_event().int_post.len() == 0,
{
    // Hidden: 201,754 with it, 204,744 without (dearest of four seeds).
    hide(pick_code);
    let (e, a) = (pick_event(), run_args(record_of(j)));
    lemma_kernel_places(j);
    lemma_pick_slots(j);
    lemma_pick_call(run_mem(0), a);
    assert(addr_plus(slot_addr(18), 0) == slot_addr(18) && addr_plus(slot_addr(19), 0) == slot_addr(
        19,
    ));
    assert(pick_words(a) =~= sent_of(j).words);
    assert forall|m: Mem| #[trigger]
        received(e.launches[0], a, m) == sent_of(j).words && dims_eval(
            m,
            a,
            e.launches[0].grid,
            sent_of(j).grid,
        ) && dims_eval(m, a, e.launches[0].block, sent_of(j).block) by {
        lemma_pick_call(m, a);
    }
    reveal(call_right);
    assert forall|m: Mem|
        views_footprint(m, a, e.reads) == stated_reads(j) && views_write_bytes(m, a, e.writes)
            == stores_of(j) by {
        lemma_pick_bytes(m, a);
    }
    reveal(bytes_right);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) <==> names_buffer(j, b.0) by {
        lemma_pick_buffers(b);
    }
    assert forall|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) implies b.0
        == written_buffer(j) by {
        assert(w == 0);
        lemma_pick_buffers(b);
    }
    lemma_pick_buffers(BufferId(PICKED as nat));
    reveal(buffers_right);
}

/// Which of the two it is.
proof fn lemma_kernel_event(j: nat)
    requires
        is_kernel_at(j),
    ensures
        event_of_contract(contract_at(j)) == if unit_of(j) == 2 {
            look_event()
        } else {
            pick_event()
        },
{
    lemma_event_at(j);
    assert(contract_at(j) == unit_of(j) - 2);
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
    if unit_of(j) == 2 {
        lemma_look_right(j);
    } else {
        lemma_pick_right(j);
    }
    lemma_no_ints(e, j);
    lemma_no_posts(e, j);
    lemma_event_right(j);
}

/// **The host's read is the plan's**: it names no memory in its call, reads the outbox and writes
/// nothing.
pub(crate) proof fn lemma_read_right(j: nat)
    requires
        j < n_events() && unit_of(j) == 5,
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

} // verus!
