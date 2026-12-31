//! **What each record's slots hold as numbers, and that a kernel met its contract**, for records of
//! one step, from what `unit_runs` says of the kernel's ports.
#[cfg(verus_keep_ghost)]
use super::unit_runs::*;
#[cfg(verus_keep_ghost)]
pub use super::slots_hold::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::staged_facts::byte_in,
    coral_plan_ir::plugin::library::decodes_word, coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*, coral_spec::model::graph::*, coral_spec::execution::memory::*,
    super::deploy::*, super::host::*, super::run::*, super::untainted::*, super::values::*,
    super::world::*, vstd::arithmetic::mul::lemma_mul_basics,
};
use vstd::prelude::*;

verus! {

/// The bytes of the logits hold their two numbers.
pub(crate) proof fn lemma_logits_numbers(cx: CodecEnv, k: nat, b: u64)
    requires
        formats_are(cx),
        k == 1 || k == 2,
    ensures
        numbers_are(
            cx,
            logits_place(b),
            Seq::new(8, |o: int| logits_byte(k, o as nat)),
            logits_of(k),
        ),
{
    reveal(decodes_word);
    let (v, z) = (logits_of(k), Seq::new(8, |o: int| logits_byte(k, o as nat)));
    assert forall|e: int| #![trigger v[e]] 0 <= e < 2 implies (cx.decode)(
        CodecId(0),
        0,
        seq![z.subrange(0 + 4 * e, 0 + 4 * e + 4)],
    ) == Scalar::Finite(v[e]) by {
        let w = z.subrange(0 + 4 * e, 0 + 4 * e + 4);
        assert(e == 0 || e == 1);
        assert(w[0] == z[4 * e] && w[1] == z[4 * e + 1] && w[2] == z[4 * e + 2] && w[3] == z[4 * e
            + 3]);
        assert(decode_word(WordKind::U32, w) as real == v[e]);
    }
}

/// The bytes of the table hold its four numbers.
pub(crate) proof fn lemma_table_numbers(cx: CodecEnv, b: u64)
    requires
        formats_are(cx),
    ensures
        numbers_are(
            cx,
            table_place(b),
            Seq::new(16, |o: int| table_byte(o as nat)),
            table_numbers(),
        ),
{
    reveal(decodes_word);
    let (t, s) = (table_numbers(), Seq::new(16, |o: int| table_byte(o as nat)));
    assert forall|e: int| #![trigger t[e]] 0 <= e < 4 implies (cx.decode)(
        CodecId(0),
        0,
        seq![s.subrange(0 + 4 * e, 0 + 4 * e + 4)],
    ) == Scalar::Finite(t[e]) by {
        let w = s.subrange(0 + 4 * e, 0 + 4 * e + 4);
        assert(e == 0 || e == 1 || e == 2 || e == 3);
        assert(w[0] == s[4 * e] && w[1] == s[4 * e + 1] && w[2] == s[4 * e + 2] && w[3] == s[4 * e
            + 3]);
        assert(decode_word(WordKind::U32, w) as real == t[e]);
    }
}

/// The bytes of the table, of a block, of a token and of its logits hold their numbers.
pub proof fn lemma_slot_numbers(cx: CodecEnv, k: nat, b: u64)
    requires
        formats_are(cx),
        k == 1 || k == 2,
    ensures
        numbers_are(
            cx,
            table_place(b),
            Seq::new(16, |o: int| table_byte(o as nat)),
            table_numbers(),
        ),
        numbers_are(cx, position_place(b), block_of(k), run_ingress()[value_at(k, 1)]),
        numbers_are(cx, token_place(b), block_of(k), run_ingress()[value_at(k, 0)]),
        numbers_are(cx, settings_place(b), block_of(k), run_ingress()[value_at(k, 2)]),
        numbers_are(
            cx,
            picked_place(b),
            Seq::new(8, |o: int| token_byte(k, o as nat)),
            token_of(k),
        ),
        numbers_are(
            cx,
            logits_place(b),
            Seq::new(8, |o: int| logits_byte(k, o as nat)),
            logits_of(k),
        ),
{
    lemma_numbers(cx, k);
    lemma_table_numbers(cx, b);
    lemma_token_numbers(cx, k, b);
    lemma_logits_numbers(cx, k, b);
}

/// **What the ops say of the kernel's two values, in both records**: the token's row of the table,
/// and the token that the sampler picks from it.
pub open spec fn kernel_computes(sem: Sem) -> bool {
    forall|k: nat| k == 1 || k == 2 ==> #[trigger] ops_relate(sem, k)
}

/// One item: the load's, or the record's one row.
pub proof fn lemma_one_item(k: nat, m: Mem, c: KernelContract)
    requires
        k < 3,
        c.items == plain(num(1)) || c.items == plain(row_count()) && k > 0,
    ensures
        item_count(m, run_args(k), c) == 1,
{
    let (a, q) = (run_args(k), Seq::<int>::empty());
    lemma_run_args(k);
    lemma_plain(m, a, q, c.items.linear);
    lemma_num(a, q, 1);
    lemma_mul_basics(1);
    if k > 0 {
        lemma_term(a, q, 0, 1, Var::Param(ParamId(0)), 1);
    }
}

/// A record's client values: position, token, settings.
pub open spec fn client_values(k: nat) -> Seq<Tensor> {
    seq![
        run_ingress()[value_at(k, 1)],
        run_ingress()[value_at(k, 0)],
        run_ingress()[value_at(k, 2)],
    ]
}

/// What kernel unit `u` of record `k` gives: the logits (unit 2) or the token.
pub open spec fn kernel_gives(k: nat, u: nat) -> Tensor {
    if u == 2 {
        logits_of(k)
    } else {
        token_of(k)
    }
}

/// The runs of the two kernels.
pub proof fn lemma_kernel(sem: Sem, k: nat, u: nat)
    requires
        formats_are(sem.codecs) && kernel_computes(sem),
        k == 1 || k == 2,
        u == 2 || u == 3,
        event_ok(kernel_of(u).events[0], run_args(k), step_event(event_at(k, u))),
    ensures
        meets(kernel_of(u), sem, run_unit(k, u)),
        no_item_faulted(sem.codecs, kernel_of(u), run_unit(k, u)),
{
    let ev = run_unit(k, u);
    lemma_unit_ends(k, u);
    lemma_one_item(k, run_mem(event_at(k, u)), kernel_of(u));
    assert(ops_relate(sem, k));
    if u == 2 {
        lemma_look_ends(sem.codecs, k, ev);
        lemma_look_body(sem, k, ev);
    } else {
        lemma_pick_ends(sem.codecs, k, ev);
        lemma_pick_body(sem, k, ev);
    }
    lemma_unit(kernel_of(u), sem, ev, kernel_values(k, u), seq![kernel_gives(k, u)]);
    lemma_item(kernel_of(u), sem, ev, kernel_values(k, u), seq![kernel_gives(k, u)]);
    lemma_right_item(sem, kernel_of(u), ev, 0);
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, kernel_of(u)) implies !#[trigger] item_faulted(
        sem.codecs,
        kernel_of(u),
        ev,
        i,
    ) by {
        assert(i == 0);
    }
}

} // verus!
