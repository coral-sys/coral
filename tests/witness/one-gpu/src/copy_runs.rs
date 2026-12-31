//! **The copies of the run did what their contracts say**, in the plans written by hand: the two of
//! the table, the two of a record's client values (whose ports stand in the order position, token,
//! settings) and the one of its tokens to the outbox. Each reads the numbers that it leaves.
//! `built` has its own, whose contracts list the values otherwise.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::*, super::fits::contract_at, super::formats::formats_are,
    super::plan_numbers::*, super::rows::*, super::run::*, super::size::BLOCK_WORDS,
    super::unit_runs::*, super::untainted::no_item_faulted, super::world::*,
    coral_spec::execution::kernel_contract::*, coral_spec::model::eval::*,
    coral_spec::model::graph::*, coral_spec::execution::memory::*,
};
use vstd::prelude::*;

verus! {

/// The two copies of the table.
proof fn lemma_table_copy(sem: Sem, j: nat, e: AtomicEvent, from: u64, to: u64)
    requires
        formats_are(sem.codecs),
        j == 0 && from == TABLE_SOURCE && to == SLOT || j == 1 && from == SLOT && to == TABLE,
        event_ok(table_contract(e, from, to).events[0], run_args(0), step_event(j)),
    ensures
        meets(table_contract(e, from, to), sem, run_unit(0, j)),
{
    let (ev, c, xs) = (run_unit(0, j), table_contract(e, from, to), seq![tables(1)]);
    lemma_unit_ends(0, j);
    lemma_kinds(j);
    lemma_items(0, run_mem(j), c, 1);
    lemma_table_rows(sem.codecs, j, 0, from, num(1), false, 1);
    lemma_table_rows(sem.codecs, j + 1, 0, to, num(1), false, 1);
    assert(ports_rows(sem.codecs, run_mem(j), run_args(0), c, 1, xs)) by {
        reveal(ports_rows);
    }
    assert(outputs_rows(sem.codecs, run_mem(j + 1), c, ev, 1, xs, xs)) by {
        reveal(outputs_rows);
    }
    lemma_no_body_rows(sem, c, ev, 1, xs);
    lemma_unit_rows(c, sem, ev, 1, xs, xs);
}

/// A record's client values, by port: positions, tokens, settings.
pub open spec fn client_rows(k: nat) -> Seq<Seq<Tensor>> {
    seq![leaves(k, 1), leaves(k, 0), leaves(k, 2)]
}

/// What a copy of the client values reads and what it leaves: the same rows.
proof fn lemma_client_ends(
    cx: CodecEnv,
    k: nat,
    u: nat,
    e: AtomicEvent,
    from: u64,
    to: u64,
    ev: UnitEvent,
)
    requires
        formats_are(cx),
        0 < k < n_records(),
        u == 0 && from == SOURCE && to == SLOT || u == 1 && from == SLOT && to == BLOCK,
        ev.args == run_args(k),
    ensures
        ports_rows(
            cx,
            run_mem(event_at(k, u)),
            run_args(k),
            client_contract(e, from, to),
            n_rows(k),
            client_rows(k),
        ),
        outputs_rows(
            cx,
            run_mem(event_at(k, u) + 1),
            client_contract(e, from, to),
            ev,
            n_rows(k),
            client_rows(k),
            client_rows(k),
        ),
{
    let (c, j, n, xs) = (client_contract(e, from, to), event_at(k, u), n_rows(k), client_rows(k));
    lemma_unit_at(k, u);
    lemma_kinds(j);
    lemma_block_rows(cx, j, k, from);
    lemma_block_rows(cx, j + 1, k, to);
    assert(xs[0] == leaves(k, 1) && xs[1] == leaves(k, 0) && xs[2] == leaves(k, 2));
    assert(ports_rows(cx, run_mem(j), run_args(k), c, n, xs)) by {
        reveal(ports_rows);
    }
    assert(outputs_rows(cx, run_mem(j + 1), c, ev, n, xs, xs)) by {
        reveal(outputs_rows);
    }
}

/// The two copies of a record's client values.
proof fn lemma_client_copy(sem: Sem, k: nat, u: nat, e: AtomicEvent, from: u64, to: u64)
    requires
        formats_are(sem.codecs),
        0 < k < n_records(),
        u == 0 && from == SOURCE && to == SLOT || u == 1 && from == SLOT && to == BLOCK,
        event_ok(client_contract(e, from, to).events[0], run_args(k), step_event(event_at(k, u))),
    ensures
        meets(client_contract(e, from, to), sem, run_unit(k, u)),
{
    let (ev, c, n, xs) = (run_unit(k, u), client_contract(e, from, to), n_rows(k), client_rows(k));
    lemma_unit_ends(k, u);
    lemma_items(k, run_mem(event_at(k, u)), c, n);
    lemma_client_ends(sem.codecs, k, u, e, from, to, ev);
    lemma_no_body_rows(sem, c, ev, n, xs);
    lemma_unit_rows(c, sem, ev, n, xs, xs);
}

/// The copy of the tokens to the outbox.
proof fn lemma_back(sem: Sem, k: nat)
    requires
        formats_are(sem.codecs),
        0 < k < n_records(),
        event_ok(back_contract().events[0], run_args(k), step_event(event_at(k, 4))),
    ensures
        meets(back_contract(), sem, run_unit(k, 4)),
{
    let (ev, c, j, n, xs) = (
        run_unit(k, 4),
        back_contract(),
        event_at(k, 4),
        n_rows(k),
        seq![token_rows(k)],
    );
    lemma_unit_ends(k, 4);
    lemma_kinds(j);
    lemma_items(k, run_mem(j), c, n);
    lemma_token_rows(sem.codecs, j, k, PICKED, false);
    lemma_token_rows(sem.codecs, j + 1, k, OUTBOX, false);
    assert(ports_rows(sem.codecs, run_mem(j), run_args(k), c, n, xs)) by {
        reveal(ports_rows);
    }
    assert(outputs_rows(sem.codecs, run_mem(j + 1), c, ev, n, xs, xs)) by {
        reveal(outputs_rows);
    }
    lemma_no_body_rows(sem, c, ev, n, xs);
    lemma_unit_rows(c, sem, ev, n, xs, xs);
}

/// Unit `u` of record `k` is a copy: the fill, the upload, or the copy of the tokens to the outbox.
pub open spec fn is_copy_unit(k: nat, u: nat) -> bool {
    k < n_records() && (u < 2 || k > 0 && u == 4)
}

/// **Each copy of the run meets its contract**, and computes nothing.
pub proof fn lemma_copy_unit(sem: Sem, k: nat, u: nat)
    requires
        formats_are(sem.codecs) && is_copy_unit(k, u),
        event_ok(
            one_contracts()[contract_at(event_at(k, u)) as int].events[0],
            run_args(k),
            step_event(event_at(k, u)),
        ),
    ensures
        ({
            let c = one_contracts()[contract_at(event_at(k, u)) as int];
            meets(c, sem, run_unit(k, u)) && no_item_faulted(sem.codecs, c, run_unit(k, u))
        }),
{
    lemma_unit_ends(k, u);
    lemma_contract_list();
    if k == 0 && u == 0 {
        lemma_table_copy(sem, u, fill(4), TABLE_SOURCE, SLOT);
    } else if k == 0 {
        lemma_table_copy(sem, u, upload(TABLE as nat, 4), SLOT, TABLE);
    } else if u == 0 {
        lemma_client_copy(sem, k, u, fill(BLOCK_WORDS as int), SOURCE, SLOT);
    } else if u == 1 {
        lemma_client_copy(sem, k, u, upload(BLOCK as nat, BLOCK_WORDS as int), SLOT, BLOCK);
    } else {
        lemma_back(sem, k);
    }
}

} // verus!
