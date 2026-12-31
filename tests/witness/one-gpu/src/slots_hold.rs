//! **What each record's slots hold when an event starts and when it has ended**, by the bytes that
//! `run` says: one text for each example.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::*, super::host::*, super::plan_numbers::*, super::run::*, super::size::ROWS,
    super::unit_runs::block_of, super::values::bytes_there, super::world::*,
    coral_runtime_table_checks::staged_facts::byte_in, coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
};
use vstd::prelude::*;

verus! {

/// Buffer `b` of record `k` holds its slot's bytes, before event `i`.
pub proof fn lemma_slot_there(i: nat, k: nat, b: nat)
    requires
        k < n_records() && b < n_buffers(k),
    ensures
        is_slot(slot_at(k, b)),
        bytes_there(run_mem(i), run_args(k), b, bytes_in(i, slot_at(k, b))),
{
    let s = slot_at(k, b);
    lemma_run_args(k);
    reveal(bytes_there);
    assert(run_args(k).base[BufferId(b)] == slot_addr(s));
    assert forall|o: int| 0 <= o < bytes_in(i, s).len() implies byte_in(
        run_mem(i),
        addr_plus(slot_addr(s), o),
        #[trigger] bytes_in(i, s)[o],
    ) by {
        lemma_slot_byte(i, s, o as nat);
    }
}

/// Buffer `b` of record `k` has what `what` says before event `i`: the table (0), the record's
/// block (1), its token (2) or its logits (3).
pub open spec fn holds_kind(i: nat, k: nat, b: nat, what: nat) -> bool {
    let bs = bytes_in(i, slot_at(k, b));
    if what == 0 {
        bs == Seq::new(16, |o: int| table_byte(o as nat))
    } else if what == 1 {
        bs == block_of(k)
    } else if what == 2 {
        bs == Seq::new((8 * ROWS) as nat, |o: int| token_byte(k, o as nat))
    } else {
        bs == Seq::new((8 * ROWS) as nat, |o: int| logits_byte(k, o as nat))
    }
}

/// Where the values are when event `j` starts and when it has ended.
pub proof fn lemma_kinds(j: nat)
    requires
        j < n_events(),
    ensures
        ({
            let (k, u) = (record_of(j), unit_of(j));
            &&& k == 0 && u == 0 ==> holds_kind(j, k, TABLE_SOURCE as nat, 0) && holds_kind(
                j + 1,
                k,
                SLOT as nat,
                0,
            )
            &&& k == 0 && u == 1 ==> holds_kind(j, k, SLOT as nat, 0) && holds_kind(
                j + 1,
                k,
                TABLE as nat,
                0,
            )
            &&& k > 0 && u == 0 ==> holds_kind(j, k, SOURCE as nat, 1) && holds_kind(
                j + 1,
                k,
                SLOT as nat,
                1,
            )
            &&& k > 0 && u == 1 ==> holds_kind(j, k, SLOT as nat, 1) && holds_kind(
                j + 1,
                k,
                BLOCK as nat,
                1,
            )
            &&& u == 2 ==> holds_kind(j, k, TABLE as nat, 0) && holds_kind(j, k, BLOCK as nat, 1)
                && holds_kind(j + 1, k, LOGITS as nat, 3)
            &&& u == 3 ==> holds_kind(j, k, LOGITS as nat, 3) && holds_kind(j, k, BLOCK as nat, 1)
                && holds_kind(j + 1, k, PICKED as nat, 2)
            &&& u == 4 ==> holds_kind(j, k, PICKED as nat, 2) && holds_kind(
                j + 1,
                k,
                OUTBOX as nat,
                2,
            )
        }),
{
    let (k, u) = (record_of(j), unit_of(j));
    let t = Seq::new(16, |o: int| table_byte(o as nat));
    let y = Seq::new((8 * ROWS) as nat, |o: int| token_byte(k, o as nat));
    let z = Seq::new((8 * ROWS) as nat, |o: int| logits_byte(k, o as nat));
    if k == 0 && u == 0 {
        assert(bytes_in(j, slot_at(k, TABLE_SOURCE as nat)) =~= t && bytes_in(
            j + 1,
            slot_at(k, SLOT as nat),
        ) =~= t);
    } else if k == 0 {
        assert(bytes_in(j, slot_at(k, SLOT as nat)) =~= t && bytes_in(
            j + 1,
            slot_at(k, TABLE as nat),
        ) =~= t);
    } else if u == 0 {
        assert(bytes_in(j, slot_at(k, SOURCE as nat)) =~= block_of(k) && bytes_in(
            j + 1,
            slot_at(k, SLOT as nat),
        ) =~= block_of(k));
    } else if u == 1 {
        assert(bytes_in(j, slot_at(k, SLOT as nat)) =~= block_of(k) && bytes_in(
            j + 1,
            slot_at(k, BLOCK as nat),
        ) =~= block_of(k));
    } else if u == 2 {
        assert(bytes_in(j, slot_at(k, TABLE as nat)) =~= t && bytes_in(j, slot_at(k, BLOCK as nat))
            =~= block_of(k) && bytes_in(j + 1, slot_at(k, LOGITS as nat)) =~= z);
    } else if u == 3 {
        assert(bytes_in(j, slot_at(k, LOGITS as nat)) =~= z && bytes_in(j, slot_at(k, BLOCK as nat))
            =~= block_of(k) && bytes_in(j + 1, slot_at(k, PICKED as nat)) =~= y);
    } else if u == 4 {
        assert(bytes_in(j, slot_at(k, PICKED as nat)) =~= y && bytes_in(
            j + 1,
            slot_at(k, OUTBOX as nat),
        ) =~= y);
    }
}

/// Unit `u` of record `k` in the run: one event, from its memory to the next.
pub proof fn lemma_unit_ends(k: nat, u: nat)
    requires
        k < n_records() && u < n_units(k),
    ensures
        event_at(k, u) < n_events() && record_of(event_at(k, u)) == k && unit_of(event_at(k, u))
            == u,
        run_unit(k, u).args == run_args(k) && run_unit(k, u).body_values == body_of(k, u),
        run_unit(k, u).events.len() == 1 && run_unit(k, u).events[0] == step_event(event_at(k, u)),
        entry(run_unit(k, u)) == run_mem(event_at(k, u)) && exit(run_unit(k, u)) == run_mem(
            event_at(k, u) + 1,
        ),
{
    lemma_unit_at(k, u);
    lemma_run_unit(k, u);
}

/// The contract of kernel unit `u`: the lookup or the sampler.
pub open spec fn kernel_of(u: nat) -> KernelContract {
    if u == 2 {
        look_contract()
    } else {
        pick_contract()
    }
}

} // verus!
