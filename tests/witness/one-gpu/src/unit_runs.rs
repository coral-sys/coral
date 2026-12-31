//! **Each unit of the run did what its contract says**: the two kernels and the reads, each about
//! its own contract at the run's own memory; `copy_runs` has the copies, and `row_values` the
//! numbers in the buffers' bytes. `units` ties the contracts to the deployment. One text for the
//! examples whose words are the leaves', with any number of steps a record: `run` says how many
//! (`n_rows`) and which (`step_at`).
//!
//! A record's block has a row for each step it may run: its position (node 1, 8 bytes), its token
//! (node 0, 4 bytes) and seven settings of 4 bytes (node 2). A row after the record's steps is no
//! item of any contract, so nothing is said of its bytes.
//!
//! What the two kernels computed is `body_of`: for each step the token's row of the table, then the
//! token picked from it. That the ops relate them is the premise `kernel_computes`, which `ops`
//! shows of the deployment's op rows.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::model::graph::*,
    coral_spec::execution::memory::*,
    super::deploy::*,
    super::plan_numbers::*,
    super::host::*,
    super::cell_values::*,
    super::row_values::*,
    super::rows::*,
    super::run::*,
    super::size::*,
    super::untainted::*,
    super::values::{formats_are, lemma_num, lemma_plain, lemma_term, port_plain},
    super::world::*,
    vstd::arithmetic::mul::lemma_mul_basics,
};
#[cfg(verus_keep_ghost)]
pub use super::slots_hold::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The numbers of each step
/// The block of token record `k`.
// verus-lint: allow(bytes): the host's bytes, as the inbox holds them
pub open spec fn block_of(k: nat) -> Seq<u8> {
    Seq::new((4 * BLOCK_WORDS) as nat, |o: int| block_byte(k, o as nat))
}

/// The numbers of the table.
pub open spec fn table_numbers() -> Tensor {
    run_weights()[node(3)]
}

/// What the steps of record `k` take in at node `n`.
pub open spec fn leaves(k: nat, n: nat) -> Seq<Tensor> {
    Seq::new(n_rows(k), |i: int| run_ingress()[value_at(step_at(k, i as nat), n)])
}

/// The table, which each of `n` items reads.
pub open spec fn tables(n: nat) -> Seq<Tensor> {
    Seq::new(n, |i: int| table_numbers())
}

/// The logits of the steps of record `k`.
pub open spec fn logits_rows(k: nat) -> Seq<Tensor> {
    Seq::new(n_rows(k), |i: int| logits_of(step_at(k, i as nat)))
}

/// Their tokens.
pub open spec fn token_rows(k: nat) -> Seq<Tensor> {
    Seq::new(n_rows(k), |i: int| token_of(step_at(k, i as nat)))
}

// ---------------------------------------------------------------- What the buffers hold
/// The steps of a token record are its items.
proof fn lemma_counts(k: nat)
    requires
        0 < k < n_records(),
    ensures
        counts(run_args(k), row_count(), n_rows(k)),
{
    lemma_run_args(k);
}

/// A buffer with the table.
pub(crate) proof fn lemma_table_rows(
    cx: CodecEnv,
    i: nat,
    k: nat,
    b: u64,
    items: Linear,
    write: bool,
    n: nat,
)
    requires
        formats_are(cx) && k < n_records() && b < n_buffers(k) && holds_kind(i, k, b as nat, 0),
        counts(run_args(k), items, n),
    ensures
        rows_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(table_place(b), items, write),
            tables(n),
        ),
{
    let bs = bytes_in(i, slot_at(k, b as nat));
    lemma_slot_there(i, k, b as nat);
    assert forall|r: int| 0 <= r < tables(n).len() implies row_numbers(
        cx,
        table_place(b),
        r,
        bs,
        #[trigger] tables(n)[r],
    ) by {
        lemma_table_numbers(cx, b, r);
    }
    lemma_rows(cx, run_mem(i), run_args(k), table_place(b), items, write, bs, tables(n));
}

/// A buffer with a record's client values.
pub(crate) proof fn lemma_block_rows(cx: CodecEnv, i: nat, k: nat, b: u64)
    requires
        formats_are(cx) && 0 < k < n_records() && b < n_buffers(k) && holds_kind(i, k, b as nat, 1),
    ensures
        rows_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(position_place(b), row_count(), false),
            leaves(k, 1),
        ),
        rows_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(token_place(b), row_count(), false),
            leaves(k, 0),
        ),
        rows_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(settings_place(b), row_count(), false),
            leaves(k, 2),
        ),
{
    let (m, a, n, bs) = (run_mem(i), run_args(k), row_count(), bytes_in(i, slot_at(k, b as nat)));
    lemma_counts(k);
    lemma_slot_there(i, k, b as nat);
    assert forall|r: int| 0 <= r < n_rows(k) implies row_numbers(
        cx,
        position_place(b),
        r,
        bs,
        #[trigger] leaves(k, 1)[r],
    ) by {
        lemma_position_numbers(cx, k, b, r);
    }
    assert forall|r: int| 0 <= r < n_rows(k) implies row_numbers(
        cx,
        token_place(b),
        r,
        bs,
        #[trigger] leaves(k, 0)[r],
    ) by {
        lemma_word_numbers(cx, k, b, r);
    }
    assert forall|r: int| 0 <= r < n_rows(k) implies row_numbers(
        cx,
        settings_place(b),
        r,
        bs,
        #[trigger] leaves(k, 2)[r],
    ) by {
        lemma_settings_numbers(cx, k, b, r);
    }
    lemma_rows(cx, m, a, position_place(b), n, false, bs, leaves(k, 1));
    lemma_rows(cx, m, a, token_place(b), n, false, bs, leaves(k, 0));
    lemma_rows(cx, m, a, settings_place(b), n, false, bs, leaves(k, 2));
}

/// A buffer with a record's tokens.
pub(crate) proof fn lemma_token_rows(cx: CodecEnv, i: nat, k: nat, b: u64, write: bool)
    requires
        formats_are(cx) && 0 < k < n_records() && b < n_buffers(k) && holds_kind(i, k, b as nat, 2),
    ensures
        rows_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(picked_place(b), row_count(), write),
            token_rows(k),
        ),
{
    let bs = bytes_in(i, slot_at(k, b as nat));
    lemma_counts(k);
    lemma_slot_there(i, k, b as nat);
    assert forall|r: int| 0 <= r < n_rows(k) implies row_numbers(
        cx,
        picked_place(b),
        r,
        bs,
        #[trigger] token_rows(k)[r],
    ) by {
        lemma_token_numbers(cx, k, b, r);
    }
    lemma_rows(cx, run_mem(i), run_args(k), picked_place(b), row_count(), write, bs, token_rows(k));
}

/// A buffer with a record's logits.
proof fn lemma_logits_rows(cx: CodecEnv, i: nat, k: nat, b: u64, write: bool)
    requires
        formats_are(cx) && 0 < k < n_records() && b < n_buffers(k) && holds_kind(i, k, b as nat, 3),
    ensures
        rows_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(logits_place(b), row_count(), write),
            logits_rows(k),
        ),
{
    let bs = bytes_in(i, slot_at(k, b as nat));
    lemma_counts(k);
    lemma_slot_there(i, k, b as nat);
    assert forall|r: int| 0 <= r < n_rows(k) implies row_numbers(
        cx,
        logits_place(b),
        r,
        bs,
        #[trigger] logits_rows(k)[r],
    ) by {
        lemma_logits_numbers(cx, k, b, r);
    }
    lemma_rows(
        cx,
        run_mem(i),
        run_args(k),
        logits_place(b),
        row_count(),
        write,
        bs,
        logits_rows(k),
    );
}

/// How many items a unit has: the load's one, the read's one, or the record's steps.
pub(crate) proof fn lemma_items(k: nat, m: Mem, c: KernelContract, n: nat)
    requires
        k < n_records(),
        c.items == plain(num(1)) && n == 1 || c.items == plain(row_count()) && 0 < k && n == n_rows(
            k,
        ),
    ensures
        item_count(m, run_args(k), c) == n,
{
    let (a, q) = (run_args(k), Seq::<int>::empty());
    lemma_run_args(k);
    lemma_plain(m, a, q, c.items.linear);
    lemma_num(a, q, 1);
    if c.items == plain(row_count()) {
        lemma_term(a, q, 0, 1, Var::Param(rows_param()), n as int);
        lemma_mul_basics(n as int);
    }
}

// ---------------------------------------------------------------- The read
/// The read of the outbox: no port, no output.
pub proof fn lemma_reads(sem: Sem, k: nat)
    requires
        0 < k < n_records(),
        event_ok(read_contract().events[0], run_args(k), step_event(event_at(k, 5))),
    ensures
        meets(read_contract(), sem, run_unit(k, 5)),
{
    let (ev, c, xs) = (run_unit(k, 5), read_contract(), Seq::<Seq<Tensor>>::empty());
    lemma_unit_ends(k, 5);
    lemma_items(k, run_mem(event_at(k, 5)), c, 1);
    reveal(ports_rows);
    reveal(outputs_rows);
    lemma_no_body_rows(sem, c, ev, 1, xs);
    lemma_unit_rows(c, sem, ev, 1, xs, xs);
}

// ---------------------------------------------------------------- The two kernels
/// What the two ops say of step `s`'s values.
pub open spec fn ops_relate(sem: Sem, s: nat) -> bool {
    &&& (sem.policy.rel)(
        OpId(4),
        seq![seq![run_ingress()[value_at(s, 0)]], seq![table_numbers()]],
        logits_of(s),
    )
    &&& (sem.policy.rel)(
        OpId(5),
        seq![
            seq![logits_of(s)],
            seq![run_ingress()[value_at(s, 2)]],
            seq![run_ingress()[value_at(s, 1)]],
        ],
        token_of(s),
    )
}

/// **What the ops say of the kernels' values, at every step**: the token's row of the table, and
/// the token that the sampler picks from it.
pub open spec fn kernel_computes(sem: Sem) -> bool {
    forall|s: nat| 1 <= s < n_steps() ==> #[trigger] ops_relate(sem, s)
}

/// What the ports of kernel unit `u` read in record `k`: tokens and table, or logits, settings and
/// positions.
pub open spec fn kernel_reads(k: nat, u: nat) -> Seq<Seq<Tensor>> {
    if u == 2 {
        seq![leaves(k, 0), tables(n_rows(k))]
    } else {
        seq![logits_rows(k), leaves(k, 2), leaves(k, 1)]
    }
}

/// What it gives.
pub open spec fn kernel_gives(k: nat, u: nat) -> Seq<Tensor> {
    if u == 2 {
        logits_rows(k)
    } else {
        token_rows(k)
    }
}

/// The lookup's ports and its output.
proof fn lemma_look_ends(cx: CodecEnv, k: nat, ev: UnitEvent)
    requires
        formats_are(cx),
        0 < k < n_records(),
        ev.args == run_args(k) && ev.body_values == body_of(k, 2),
    ensures
        ports_rows(
            cx,
            run_mem(event_at(k, 2)),
            run_args(k),
            look_contract(),
            n_rows(k),
            kernel_reads(k, 2),
        ),
        outputs_rows(
            cx,
            run_mem(event_at(k, 2) + 1),
            look_contract(),
            ev,
            n_rows(k),
            kernel_reads(k, 2),
            seq![logits_rows(k)],
        ),
{
    let (j, c, xs) = (event_at(k, 2), look_contract(), kernel_reads(k, 2));
    lemma_unit_at(k, 2);
    lemma_kinds(j);
    lemma_counts(k);
    lemma_table_rows(cx, j, k, TABLE, row_count(), false, n_rows(k));
    lemma_block_rows(cx, j, k, BLOCK);
    lemma_logits_rows(cx, j + 1, k, LOGITS, true);
    assert(xs[0] == leaves(k, 0) && xs[1] == tables(n_rows(k)));
    assert(ports_rows(cx, run_mem(j), run_args(k), c, n_rows(k), xs)) by {
        reveal(ports_rows);
    }
    assert(outputs_rows(cx, run_mem(j + 1), c, ev, n_rows(k), xs, seq![logits_rows(k)])) by {
        reveal(outputs_rows);
        assert forall|i: int| 0 <= i < n_rows(k) implies #[trigger] logits_rows(k)[i]
            == ev.body_values[(i, 0)] by {}
    }
}

/// The sampler's.
proof fn lemma_pick_ends(cx: CodecEnv, k: nat, ev: UnitEvent)
    requires
        formats_are(cx),
        0 < k < n_records(),
        ev.args == run_args(k) && ev.body_values == body_of(k, 3),
    ensures
        ports_rows(
            cx,
            run_mem(event_at(k, 3)),
            run_args(k),
            pick_contract(),
            n_rows(k),
            kernel_reads(k, 3),
        ),
        outputs_rows(
            cx,
            run_mem(event_at(k, 3) + 1),
            pick_contract(),
            ev,
            n_rows(k),
            kernel_reads(k, 3),
            seq![token_rows(k)],
        ),
{
    let (j, c, xs) = (event_at(k, 3), pick_contract(), kernel_reads(k, 3));
    lemma_unit_at(k, 3);
    lemma_kinds(j);
    lemma_logits_rows(cx, j, k, LOGITS, false);
    lemma_block_rows(cx, j, k, BLOCK);
    lemma_token_rows(cx, j + 1, k, PICKED, true);
    assert(xs[0] == logits_rows(k) && xs[1] == leaves(k, 2) && xs[2] == leaves(k, 1));
    assert(ports_rows(cx, run_mem(j), run_args(k), c, n_rows(k), xs)) by {
        reveal(ports_rows);
    }
    assert(outputs_rows(cx, run_mem(j + 1), c, ev, n_rows(k), xs, seq![token_rows(k)])) by {
        reveal(outputs_rows);
        assert forall|i: int| 0 <= i < n_rows(k) implies #[trigger] token_rows(k)[i]
            == ev.body_values[(i, 0)] by {}
    }
}

/// What the lookup computed for each step, as its op relates it.
proof fn lemma_look_body(sem: Sem, k: nat, ev: UnitEvent)
    requires
        kernel_computes(sem),
        0 < k < n_records(),
        ev.args == run_args(k) && ev.body_values == body_of(k, 2),
    ensures
        body_rows(sem, look_contract(), ev, n_rows(k), kernel_reads(k, 2)),
{
    let (c, xs, a, m) = (look_contract(), kernel_reads(k, 2), run_args(k), entry(ev));
    assert forall|i: int, b: int|
        0 <= i < n_rows(k) && 0 <= b < c.body.len() implies #[trigger] row_did(
        sem,
        c,
        ev,
        xs,
        i,
        b,
    ) by {
        let s = step_at(k, i as nat);
        assert(b == 0 && 1 <= s < n_steps());
        assert(ops_relate(sem, s));
        assert(ev.body_values[(i, 0)] == logits_of(s));
        assert(body_ins(c, ev, item_of(xs, i), i, 0) =~= seq![seq![xs[0][i]], seq![xs[1][i]]]);
        lemma_plain(m, a, seq![i], num(2));
        lemma_num(a, seq![i], 2);
    }
    reveal(body_rows);
}

/// What the sampler computed.
proof fn lemma_pick_body(sem: Sem, k: nat, ev: UnitEvent)
    requires
        kernel_computes(sem),
        0 < k < n_records(),
        ev.args == run_args(k) && ev.body_values == body_of(k, 3),
    ensures
        body_rows(sem, pick_contract(), ev, n_rows(k), kernel_reads(k, 3)),
{
    let (c, xs, a, m) = (pick_contract(), kernel_reads(k, 3), run_args(k), entry(ev));
    assert forall|i: int, b: int|
        0 <= i < n_rows(k) && 0 <= b < c.body.len() implies #[trigger] row_did(
        sem,
        c,
        ev,
        xs,
        i,
        b,
    ) by {
        let s = step_at(k, i as nat);
        assert(b == 0 && 1 <= s < n_steps());
        assert(ops_relate(sem, s));
        assert(ev.body_values[(i, 0)] == token_of(s));
        assert(body_ins(c, ev, item_of(xs, i), i, 0) =~= seq![
            seq![xs[0][i]],
            seq![xs[1][i]],
            seq![xs[2][i]],
        ]);
        lemma_plain(m, a, seq![i], num(1));
        lemma_num(a, seq![i], 1);
    }
    reveal(body_rows);
}

/// **The runs of the two kernels**: each meets its contract at every step of the record, and no
/// item faulted.
pub proof fn lemma_kernel(sem: Sem, k: nat, u: nat)
    requires
        formats_are(sem.codecs) && kernel_computes(sem),
        0 < k < n_records(),
        u == 2 || u == 3,
        event_ok(kernel_of(u).events[0], run_args(k), step_event(event_at(k, u))),
    ensures
        meets(kernel_of(u), sem, run_unit(k, u)),
        no_item_faulted(sem.codecs, kernel_of(u), run_unit(k, u)),
{
    let (ev, c, n) = (run_unit(k, u), kernel_of(u), n_rows(k));
    lemma_unit_ends(k, u);
    lemma_items(k, run_mem(event_at(k, u)), c, n);
    if u == 2 {
        lemma_look_ends(sem.codecs, k, ev);
        lemma_look_body(sem, k, ev);
    } else {
        lemma_pick_ends(sem.codecs, k, ev);
        lemma_pick_body(sem, k, ev);
    }
    lemma_unit_rows(c, sem, ev, n, kernel_reads(k, u), seq![kernel_gives(k, u)]);
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, c) implies !#[trigger] item_faulted(
        sem.codecs,
        c,
        ev,
        i,
    ) by {
        assert(item_ok(sem, c, ev, i));
        lemma_right_item(sem, c, ev, i);
    }
}

} // verus!
