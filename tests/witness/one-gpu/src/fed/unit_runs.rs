//! **Each unit of the run did what its contract says**: the copies, the two kernels and the reads,
//! each about its own contract at the run's own memory. `units` ties the contracts to the
//! deployment.
//!
//! | Bytes of a record's block | Value | Record 1 | Record 2 |
//! |---|---|---|---|
//! | 0 to 7 | the position (node 1) | 0 | 1 |
//! | 8 to 11 | the token (node 0) | 0, the prompt's token | the filler |
//! | 12 to 39 | seven settings (node 2) | 0 | 0 |
//! | 40 to 43 | whether the row takes its word on the GPU | 0 | 1 |
//! | 44 to 47 | which kept output it takes | 0 | 0 |
//!
//! What the two kernels computed is `body_of`: the word that the step computes on, which is the
//! leaf's in record 1 and the output of step 1 in record 2; that word's row of the table; and the
//! token picked from it. That the ops relate them is the premise `kernel_computes`, which `ops`
//! shows of the deployment's op rows.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::staged_facts::byte_in,
    coral_plan_ir::plugin::library::decodes_word, coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*, coral_spec::model::graph::*, coral_spec::execution::memory::*,
    super::deploy::*, super::feed::*, super::host::*, super::run::*, super::untainted::*,
    super::values::*, super::world::*, vstd::arithmetic::mul::lemma_mul_basics,
};
#[cfg(verus_keep_ghost)]
pub(crate) use crate::unit_runs::{table_numbers};
#[cfg(verus_keep_ghost)]
pub use super::kernels::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The numbers
/// The block of token record `k`.
// verus-lint: allow(bytes): the host's bytes, as the inbox holds them
pub open spec fn block_of(k: nat) -> Seq<u8> {
    Seq::new(48, |o: int| block_byte(k, o as nat))
}

/// The number in record `k`'s leaf of the token: the prompt's word 0, then the filler.
pub open spec fn leaf_number(k: nat) -> int {
    if k == 1 {
        0
    } else {
        filler()
    }
}

/// The block's position and token, as words.
proof fn lemma_client_words(k: nat)
    requires
        k == 1 || k == 2,
    ensures
        decode_word(WordKind::I64, block_of(k).subrange(0, 8)) == k - 1,
        decode_word(WordKind::U32, block_of(k).subrange(8, 12)) == leaf_number(k),
{
    let b = block_of(k);
    let (w, t) = (b.subrange(0, 8), b.subrange(8, 12));
    let (lo, hi) = (w.subrange(0, 4), w.subrange(4, 8));
    assert(lo[0] == b[0] && lo[1] == b[1] && lo[2] == b[2] && lo[3] == b[3]);
    assert(hi[0] == b[4] && hi[1] == b[5] && hi[2] == b[6] && hi[3] == b[7]);
    assert(t[0] == b[8] && t[1] == b[9] && t[2] == b[10] && t[3] == b[11]);
}

/// The settings are seven words 0.
proof fn lemma_settings_numbers(cx: CodecEnv, k: nat)
    requires
        k == 1 || k == 2,
        formats_are(cx),
    ensures
        numbers_are(cx, settings_place(2), block_of(k), run_ingress()[value_at(k, 2)]),
{
    let (b, t) = (block_of(k), run_ingress()[value_at(k, 2)]);
    reveal(decodes_word);
    assert forall|e: int| #![trigger t[e]] 0 <= e < 7 implies (cx.decode)(
        CodecId(0),
        0,
        seq![b.subrange(12 + 4 * e, 12 + 4 * e + 4)],
    ) == Scalar::Finite(t[e]) by {
        let w = b.subrange(12 + 4 * e, 12 + 4 * e + 4);
        assert(w[0] == 0 && w[1] == 0 && w[2] == 0 && w[3] == 0);
        assert(decode_word(WordKind::U32, w) == 0);
    }
}

/// The position, the token and the settings are where the plan says.
pub proof fn lemma_numbers(cx: CodecEnv, k: nat)
    requires
        k == 1 || k == 2,
        formats_are(cx),
    ensures
        numbers_are(cx, position_place(2), block_of(k), run_ingress()[value_at(k, 1)]),
        numbers_are(cx, token_place(2), block_of(k), run_ingress()[value_at(k, 0)]),
        numbers_are(cx, settings_place(2), block_of(k), run_ingress()[value_at(k, 2)]),
{
    let b = block_of(k);
    lemma_client_words(k);
    lemma_one_word(cx, position_place(2), WordKind::I64, b, k - 1);
    lemma_one_word(cx, token_place(2), WordKind::U32, b, leaf_number(k));
    assert(run_ingress()[value_at(k, 1)] =~= seq![(k - 1) as real]);
    assert(run_ingress()[value_at(k, 0)] =~= seq![leaf_number(k) as real]);
    lemma_settings_numbers(cx, k);
}

/// The block's last two words: whether the row takes its token on the GPU, which it does in record
/// 2 alone, and which kept output it takes.
pub proof fn lemma_feed_words(k: nat)
    requires
        k == 1 || k == 2,
    ensures
        decode_word(WordKind::I32, block_of(k).subrange(40, 44)) == k - 1,
        decode_word(WordKind::I32, block_of(k).subrange(44, 48)) == 0,
{
    let b = block_of(k);
    let (h, s) = (b.subrange(40, 44), b.subrange(44, 48));
    assert(h[0] == b[40] && h[1] == b[41] && h[2] == b[42] && h[3] == b[43]);
    assert(s[0] == b[44] && s[1] == b[45] && s[2] == b[46] && s[3] == b[47]);
}

/// The bytes of a token hold its number.
pub(crate) proof fn lemma_token_numbers(cx: CodecEnv, k: nat, b: u64)
    requires
        formats_are(cx),
        k == 1 || k == 2,
    ensures
        numbers_are(
            cx,
            picked_place(b),
            Seq::new(8, |o: int| token_byte(k, o as nat)),
            token_of(k),
        ),
{
    let z = Seq::new(8, |o: int| token_byte(k, o as nat));
    let w = z.subrange(0, 8);
    let (lo, hi) = (w.subrange(0, 4), w.subrange(4, 8));
    assert(lo[0] == z[0] && lo[1] == z[1] && lo[2] == z[2] && lo[3] == z[3]);
    assert(hi[0] == z[4] && hi[1] == z[5] && hi[2] == z[6] && hi[3] == z[7]);
    lemma_one_word(cx, picked_place(b), WordKind::I64, z, 2 - k);
    assert(token_of(k) =~= seq![(2 - k) as real]);
}

/// A buffer with the table.
pub proof fn lemma_table_value(cx: CodecEnv, i: nat, k: nat, b: u64, items: Linear, write: bool)
    requires
        formats_are(cx) && k < 3 && b < n_buffers(k) && holds_kind(i, k, b as nat, 0),
        one_of(run_args(k), items),
    ensures
        value_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(table_place(b), items, write),
            table_numbers(),
        ),
{
    lemma_slot_there(i, k, b as nat);
    lemma_table_numbers(cx, b);
    lemma_value(
        cx,
        run_mem(i),
        run_args(k),
        table_place(b),
        items,
        write,
        bytes_in(i, slot_at(k, b as nat)),
        table_numbers(),
    );
}

/// A buffer with a record's client values.
pub proof fn lemma_block_values(cx: CodecEnv, i: nat, k: nat, b: u64, write: bool)
    requires
        formats_are(cx) && (k == 1 || k == 2) && b < n_buffers(k) && holds_kind(i, k, b as nat, 1),
    ensures
        value_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(position_place(b), row_count(), write),
            run_ingress()[value_at(k, 1)],
        ),
        value_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(token_place(b), row_count(), write),
            run_ingress()[value_at(k, 0)],
        ),
        value_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(settings_place(b), row_count(), write),
            run_ingress()[value_at(k, 2)],
        ),
{
    let (m, a, n, bs) = (run_mem(i), run_args(k), row_count(), bytes_in(i, slot_at(k, b as nat)));
    lemma_run_args(k);
    lemma_slot_there(i, k, b as nat);
    lemma_numbers(cx, k);
    lemma_value(cx, m, a, position_place(b), n, write, bs, run_ingress()[value_at(k, 1)]);
    lemma_value(cx, m, a, token_place(b), n, write, bs, run_ingress()[value_at(k, 0)]);
    lemma_value(cx, m, a, settings_place(b), n, write, bs, run_ingress()[value_at(k, 2)]);
}

/// A buffer with a record's token.
pub proof fn lemma_token_value(cx: CodecEnv, i: nat, k: nat, b: u64, write: bool)
    requires
        formats_are(cx) && (k == 1 || k == 2) && b < n_buffers(k) && holds_kind(i, k, b as nat, 2),
    ensures
        value_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(picked_place(b), row_count(), write),
            token_of(k),
        ),
{
    lemma_run_args(k);
    lemma_slot_there(i, k, b as nat);
    lemma_token_numbers(cx, k, b);
    lemma_value(
        cx,
        run_mem(i),
        run_args(k),
        picked_place(b),
        row_count(),
        write,
        bytes_in(i, slot_at(k, b as nat)),
        token_of(k),
    );
}

/// A buffer with a record's logits.
pub proof fn lemma_logits_value(cx: CodecEnv, i: nat, k: nat, b: u64, write: bool)
    requires
        formats_are(cx) && (k == 1 || k == 2) && b < n_buffers(k) && holds_kind(i, k, b as nat, 3),
    ensures
        value_right(
            cx,
            run_mem(i),
            run_args(k),
            value_view(logits_place(b), row_count(), write),
            logits_of(k),
        ),
{
    lemma_run_args(k);
    lemma_slot_there(i, k, b as nat);
    lemma_logits_numbers(cx, k, b);
    lemma_value(
        cx,
        run_mem(i),
        run_args(k),
        logits_place(b),
        row_count(),
        write,
        bytes_in(i, slot_at(k, b as nat)),
        logits_of(k),
    );
}

/// The outputs of the step before that record `k`'s row takes on the GPU: none, then the token of
/// record 1.
pub open spec fn fed_tokens(k: nat) -> Seq<Tensor> {
    if k == 2 {
        seq![token_of(1)]
    } else {
        Seq::empty()
    }
}

/// What the three ops say of record `k`'s values.
pub open spec fn ops_relate(sem: Sem, k: nat) -> bool {
    &&& (sem.policy.rel)(
        OpId(6),
        seq![seq![run_ingress()[value_at(k, 0)]], fed_tokens(k)],
        word_of(k),
    )
    &&& (sem.policy.rel)(OpId(4), seq![seq![word_of(k)], seq![table_numbers()]], logits_of(k))
    &&& (sem.policy.rel)(
        OpId(5),
        seq![
            seq![logits_of(k)],
            seq![run_ingress()[value_at(k, 2)]],
            seq![run_ingress()[value_at(k, 1)]],
        ],
        token_of(k),
    )
}

/// The two copies of the table.
pub proof fn lemma_table_copy(sem: Sem, j: nat, e: AtomicEvent, from: u64, to: u64)
    requires
        formats_are(sem.codecs),
        j == 0 && from == 2 && to == 1 || j == 1 && from == 1 && to == 0,
        event_ok(table_contract(e, from, to).events[0], run_args(0), step_event(j)),
    ensures
        meets(table_contract(e, from, to), sem, run_unit(0, j)),
{
    let (ev, c, xs) = (run_unit(0, j), table_contract(e, from, to), seq![table_numbers()]);
    lemma_unit_ends(0, j);
    lemma_kinds(j);
    lemma_one_item(0, run_mem(j), c);
    lemma_table_value(sem.codecs, j, 0, from, num(1), false);
    lemma_table_value(sem.codecs, j + 1, 0, to, num(1), false);
    lemma_plain_ports(sem.codecs, run_mem(j), run_args(0), c, xs);
    assert(outputs_right(sem.codecs, run_mem(j + 1), c, ev, one_each(xs), xs)) by {
        reveal(outputs_right);
    }
    lemma_no_body(sem, c, ev, one_each(xs));
    lemma_unit(c, sem, ev, one_each(xs), xs);
}

/// The four copies of a record's client values.
pub proof fn lemma_client_copy(sem: Sem, k: nat, u: nat, e: AtomicEvent, from: u64, to: u64)
    requires
        formats_are(sem.codecs),
        k == 1 || k == 2,
        u == 0 && from == 2 && to == 1 || u == 1 && from == 1 && to == 3,
        event_ok(client_contract(e, from, to).events[0], run_args(k), step_event(event_at(k, u))),
    ensures
        meets(client_contract(e, from, to), sem, run_unit(k, u)),
{
    let (ev, c, j, xs) = (
        run_unit(k, u),
        client_contract(e, from, to),
        event_at(k, u),
        client_values(k),
    );
    lemma_unit_ends(k, u);
    lemma_kinds(j);
    lemma_one_item(k, run_mem(j), c);
    lemma_block_values(sem.codecs, j, k, from, false);
    lemma_block_values(sem.codecs, j + 1, k, to, false);
    assert(xs[0] == run_ingress()[value_at(k, 1)] && xs[1] == run_ingress()[value_at(k, 0)] && xs[2]
        == run_ingress()[value_at(k, 2)]);
    lemma_plain_ports(sem.codecs, run_mem(j), run_args(k), c, xs);
    assert(outputs_right(sem.codecs, run_mem(j + 1), c, ev, one_each(xs), xs)) by {
        reveal(outputs_right);
    }
    lemma_no_body(sem, c, ev, one_each(xs));
    lemma_unit(c, sem, ev, one_each(xs), xs);
}

/// What the sampler's ports read in record `k`: logits, settings and position.
pub open spec fn pick_values(k: nat) -> Seq<Tensor> {
    seq![logits_of(k), run_ingress()[value_at(k, 2)], run_ingress()[value_at(k, 1)]]
}

/// What the ports of kernel unit `u` read in record `k`. The lookup (unit 2): the leaf's word, the
/// table, and the output of the step before if the row takes it here. The sampler: `pick_values`.
pub open spec fn kernel_values(k: nat, u: nat) -> Seq<Seq<Tensor>> {
    if u == 2 {
        seq![seq![run_ingress()[value_at(k, 0)]], seq![table_numbers()], fed_tokens(k)]
    } else {
        one_each(pick_values(k))
    }
}

/// The block's two words where the lookup reads them, when it starts.
proof fn lemma_feed_said(k: nat)
    requires
        k == 1 || k == 2,
    ensures
        feed_says(run_mem(event_at(k, 2)), run_args(k), k - 1, 0),
{
    let (j, bs) = (event_at(k, 2), block_of(k));
    lemma_unit_at(k, 2);
    lemma_kinds(j);
    lemma_slot_there(j, k, 3);
    lemma_feed_words(k);
    let (m, a) = (run_mem(j), run_args(k));
    assert forall|q: Point| q.len() > 0 && q[0] == 0 implies #[trigger] word_value(
        m,
        a,
        q,
        feed_word(10),
    ) == Some(k - 1) && word_value(m, a, q, feed_word(11)) == Some(0int) by {
        lemma_feed_word(m, a, q, 10, bs);
        lemma_feed_word(m, a, q, 11, bs);
    }
    reveal(feed_says);
}

/// **The lookup's port of the output of the step before**: record 1 has none; record 2 finds record
/// 1's token in buffer 4, which no event wrote since.
proof fn lemma_fed_port(cx: CodecEnv, k: nat)
    requires
        formats_are(cx),
        k == 1 || k == 2,
    ensures
        port_gives(cx, run_mem(event_at(k, 2)), run_args(k), kept_port(), fed_tokens(k)),
{
    let j = event_at(k, 2);
    lemma_feed_said(k);
    if k == 1 {
        lemma_kept_none(cx, run_mem(j), run_args(k), 0);
    } else {
        let bs = Seq::new(8, |o: int| token_byte(1, o as nat));
        assert(bytes_in(j, slot_at(k, 4)) =~= bs);
        lemma_slot_there(j, k, 4);
        lemma_run_args(k);
        lemma_token_numbers(cx, 1, 4);
        assert(feed_one(run_mem(j), run_args(k))) by {
            reveal(feed_one);
        }
        lemma_kept_one(cx, run_mem(j), run_args(k), bs, token_of(1));
    }
}

/// The lookup's ports and its output.
pub(crate) proof fn lemma_look_ends(cx: CodecEnv, k: nat, ev: UnitEvent)
    requires
        formats_are(cx),
        k == 1 || k == 2,
        ev.args == run_args(k) && ev.body_values == body_of(k, 2),
    ensures
        ports_right(cx, run_mem(event_at(k, 2)), run_args(k), look_contract(), kernel_values(k, 2)),
        outputs_right(
            cx,
            run_mem(event_at(k, 2) + 1),
            look_contract(),
            ev,
            kernel_values(k, 2),
            seq![logits_of(k)],
        ),
{
    let (j, c, ins) = (event_at(k, 2), look_contract(), kernel_values(k, 2));
    let (m, a) = (run_mem(j), run_args(k));
    lemma_unit_at(k, 2);
    lemma_kinds(j);
    lemma_run_args(k);
    lemma_table_value(cx, j, k, 0, row_count(), false);
    lemma_block_values(cx, j, k, 3, false);
    lemma_logits_value(cx, j + 1, k, 6, true);
    lemma_fed_port(cx, k);
    lemma_port_gives(cx, m, a, c.inputs[0], run_ingress()[value_at(k, 0)]);
    lemma_port_gives(cx, m, a, c.inputs[1], table_numbers());
    assert(ports_right(cx, m, a, c, ins)) by {
        reveal(ports_right);
        assert forall|p: int| 0 <= p < ins.len() implies port_gives(
            cx,
            m,
            a,
            #[trigger] c.inputs[p],
            ins[p],
        ) by {
            assert(p == 0 || p == 1 || p == 2);
        }
    }
    assert(outputs_right(cx, run_mem(j + 1), c, ev, ins, seq![logits_of(k)])) by {
        reveal(outputs_right);
        assert(ev.body_values[(0, 1)] == logits_of(k));
    }
}

/// The sampler's.
pub(crate) proof fn lemma_pick_ends(cx: CodecEnv, k: nat, ev: UnitEvent)
    requires
        formats_are(cx),
        k == 1 || k == 2,
        ev.args == run_args(k) && ev.body_values == body_of(k, 3),
    ensures
        ports_right(cx, run_mem(event_at(k, 3)), run_args(k), pick_contract(), kernel_values(k, 3)),
        outputs_right(
            cx,
            run_mem(event_at(k, 3) + 1),
            pick_contract(),
            ev,
            kernel_values(k, 3),
            seq![token_of(k)],
        ),
{
    let (j, c, xs) = (event_at(k, 3), pick_contract(), pick_values(k));
    lemma_unit_at(k, 3);
    lemma_kinds(j);
    lemma_run_args(k);
    lemma_logits_value(cx, j, k, 6, false);
    lemma_block_values(cx, j, k, 3, false);
    lemma_token_value(cx, j + 1, k, 4, true);
    assert(xs[0] == logits_of(k) && xs[1] == run_ingress()[value_at(k, 2)] && xs[2]
        == run_ingress()[value_at(k, 1)]);
    lemma_plain_ports(cx, run_mem(j), run_args(k), c, xs);
    assert(outputs_right(cx, run_mem(j + 1), c, ev, one_each(xs), seq![token_of(k)])) by {
        reveal(outputs_right);
        assert(ev.body_values[(0, 0)] == token_of(k));
    }
}

/// What the lookup computed, as its two ops relate it: the word that the step computes on, from the
/// leaf or from the output of the step before, and then that word's row.
pub(crate) proof fn lemma_look_body(sem: Sem, k: nat, ev: UnitEvent)
    requires
        ops_relate(sem, k),
        k == 1 || k == 2,
        ev.args == run_args(k) && ev.body_values == body_of(k, 2),
    ensures
        body_right(sem, look_contract(), ev, kernel_values(k, 2)),
{
    let (c, ins, a, m, q) = (
        look_contract(),
        kernel_values(k, 2),
        run_args(k),
        entry(ev),
        seq![0int],
    );
    assert(ev.body_values[(0, 0)] == word_of(k) && ev.body_values[(0, 1)] == logits_of(k));
    assert(body_ins(c, ev, ins, 0, 0) =~= seq![seq![run_ingress()[value_at(k, 0)]], fed_tokens(k)]);
    assert(body_ins(c, ev, ins, 0, 1) =~= seq![seq![word_of(k)], seq![table_numbers()]]);
    lemma_plain(m, a, q, num(1));
    lemma_num(a, q, 1);
    lemma_plain(m, a, q, num(2));
    lemma_num(a, q, 2);
    assert(body_did(sem, c, ev, ins, 0));
    assert(body_did(sem, c, ev, ins, 1));
    assert forall|b: int| 0 <= b < c.body.len() implies #[trigger] body_did(sem, c, ev, ins, b) by {
        assert(b == 0 || b == 1);
    }
    reveal(body_right);
}

/// What the sampler computed.
pub(crate) proof fn lemma_pick_body(sem: Sem, k: nat, ev: UnitEvent)
    requires
        ops_relate(sem, k),
        k == 1 || k == 2,
        ev.args == run_args(k) && ev.body_values == body_of(k, 3),
    ensures
        body_right(sem, pick_contract(), ev, kernel_values(k, 3)),
{
    let (c, xs, a, m, q) = (pick_contract(), pick_values(k), run_args(k), entry(ev), seq![0int]);
    assert(ev.body_values[(0, 0)] == token_of(k));
    assert(body_ins(c, ev, one_each(xs), 0, 0) =~= seq![seq![xs[0]], seq![xs[1]], seq![xs[2]]]);
    lemma_plain(m, a, q, num(1));
    lemma_num(a, q, 1);
    assert(body_did(sem, c, ev, one_each(xs), 0));
    reveal(body_right);
}

/// The two copies of the token to the outbox.
pub proof fn lemma_back(sem: Sem, k: nat)
    requires
        formats_are(sem.codecs),
        k == 1 || k == 2,
        event_ok(back_contract().events[0], run_args(k), step_event(event_at(k, 4))),
    ensures
        meets(back_contract(), sem, run_unit(k, 4)),
{
    let (ev, c, j, xs) = (run_unit(k, 4), back_contract(), event_at(k, 4), seq![token_of(k)]);
    lemma_unit_ends(k, 4);
    lemma_kinds(j);
    lemma_one_item(k, run_mem(j), c);
    lemma_token_value(sem.codecs, j, k, 4, false);
    lemma_token_value(sem.codecs, j + 1, k, 5, false);
    lemma_plain_ports(sem.codecs, run_mem(j), run_args(k), c, xs);
    assert(outputs_right(sem.codecs, run_mem(j + 1), c, ev, one_each(xs), xs)) by {
        reveal(outputs_right);
    }
    lemma_no_body(sem, c, ev, one_each(xs));
    lemma_unit(c, sem, ev, one_each(xs), xs);
}

/// The two reads of the outbox: no port, no output.
pub proof fn lemma_reads(sem: Sem, k: nat)
    requires
        k == 1 || k == 2,
        event_ok(read_contract().events[0], run_args(k), step_event(event_at(k, 5))),
    ensures
        meets(read_contract(), sem, run_unit(k, 5)),
{
    let (ev, c, xs, ins) = (
        run_unit(k, 5),
        read_contract(),
        Seq::<Tensor>::empty(),
        Seq::<Seq<Tensor>>::empty(),
    );
    lemma_unit_ends(k, 5);
    lemma_one_item(k, run_mem(event_at(k, 5)), c);
    reveal(ports_right);
    reveal(outputs_right);
    lemma_no_body(sem, c, ev, ins);
    lemma_unit(c, sem, ev, ins, xs);
}

} // verus!
