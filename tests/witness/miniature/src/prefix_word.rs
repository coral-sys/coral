//! **The prefix's page word**: four bytes on GPU 0, at one address in every record, that hold the
//! number of the shared prefix page, 0.
//!
//! The host writes it before the first record. The load step's entry states that it is 0, and every
//! later record's entry states it again, carried from the load step's exit: nothing writes the
//! word. The page-table kernel reads it to fill entry 0 of the step's own row, so without the fact
//! its row would name no known page. A step's row itself cannot be carried: it has a new address in
//! every record.
//!
//! The word lies in GPU 0's buffer of the table's kind. Only GPU 1 has a table, so no other unit
//! reads or writes it.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use crate::contracts::*;
use crate::deployment::*;
use crate::layout::*;
use crate::run_vals::*;
use crate::run_with::*;
use crate::steps::*;
use crate::terms::*;
use crate::views_any::*;
use vstd::prelude::*;

verus! {

/// The fact's parts.
pub proof fn lemma_prefix_fact()
    ensures
        b1_prefix_zero() is AllHold,
        b1_prefix_zero()->AllHold_rank == 0,
        b1_prefix_zero()->AllHold_bounds == Seq::<Linear>::empty(),
        b1_prefix_zero()->AllHold_guards == Seq::<Affine>::empty(),
        b1_prefix_zero()->AllHold_conclusion == aff(b1_konst(0), seq![(-1int, b1_prefix_word())]),
{
    reveal(b1_prefix_zero);
}

/// The fact reads the word alone, in any memory.
pub proof fn lemma_prefix_fp(m: Mem, args: Args, x: Addr)
    requires
        args.base.contains_key(b1_b_prefix()),
        footprint(m, args, b1_prefix_zero()).contains(x),
    ensures
        byte_range(args.base[b1_b_prefix()], 4).contains(x),
{
    lemma_prefix_fact();
    let w = b1_prefix_word();
    let c = aff(b1_konst(0), seq![(-1int, w)]);
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, 0, Seq::<Linear>::empty()) && (guards_reads(
            args,
            pt,
            Seq::<Affine>::empty(),
        ).contains(x) || (guards_hold(m, args, pt, Seq::<Affine>::empty()) && affine_reads(
            args,
            pt,
            c,
        ).contains(x)));
    assert(!guards_reads(args, pt, Seq::<Affine>::empty()).contains(x));
    let k = choose|k: int|
        0 <= k < c.words.len() && #[trigger] word_bytes(args, pt, c.words[k].1).contains(x);
    assert(c.words[0] == (-1int, w));
    assert(k == 0);
    assert(eval_linear(args, pt, b1_konst(0)) == Some(0int));
    assert(word_width(w.kind) == 4);
    assert(word_addr(args, pt, w) == Some(addr_plus(args.base[b1_b_prefix()], 0)));
    assert(addr_plus(args.base[b1_b_prefix()], 0) == args.base[b1_b_prefix()]);
}

/// The fact mentions no parameter, and the one buffer.
pub proof fn lemma_prefix_uses()
    ensures
        forall|p: ParamId| !#[trigger] assert_uses_param(b1_prefix_zero(), p),
        forall|b: BufferId| #[trigger]
            assert_uses_buffer(b1_prefix_zero(), b) ==> b == b1_b_prefix(),
        forall|b: BufferId| #[trigger] fact_loads(b1_prefix_zero(), b) ==> b == b1_b_prefix(),
        !(b1_prefix_zero() is Stores),
{
    lemma_prefix_fact();
    let c = b1_prefix_zero()->AllHold_conclusion;
    assert(c.words.len() == 1 && c.words[0].1 == b1_prefix_word());
    assert(c.linear.terms.len() == 0 && b1_prefix_word().index.terms.len() == 0);
    assert forall|p: ParamId| !#[trigger] assert_uses_param(b1_prefix_zero(), p) by {
        assert(!linear_uses_param(c.linear, p));
        assert(!linear_uses_param(b1_prefix_word().index, p));
        assert(!affine_uses_param(c, p));
    }
    assert forall|b: BufferId| #[trigger] fact_loads(b1_prefix_zero(), b) implies b
        == b1_b_prefix() by {
        let k = choose|k: int| 0 <= k < c.words.len() && (#[trigger] c.words[k]).1.buffer == b;
        assert(k == 0);
    }
}

/// The word's address is the same in every record.
pub proof fn lemma_prefix_base(k: nat)
    ensures
        b1_args(k).base.contains_key(b1_b_prefix()),
        b1_args(k).base[b1_b_prefix()] == b1_base(b1_b_prefix(), 0),
{
    lemma_b1_args(k);
    let b = b1_b_prefix();
    assert(b1_kind(b) == kind_table() && b1_shared_kind(kind_table()));
    assert(b1_buffer(b).shared);
    assert(b1_slot(b, k) == 0 && b1_slot(b, 0) == 0);
    assert(b.0 < b1_nbuf());
    assert(b1_args(k).base.contains_key(b));
    assert(b1_args(k).base[b] == b1_base(b, k));
}

/// The word's address at any point of any record: the buffer's own.
proof fn lemma_prefix_addr(k: nat, q: Point)
    ensures
        word_addr(b1_args(k), q, b1_prefix_word()) == Some(addr_plus(b1_base(b1_b_prefix(), 0), 0)),
{
    lemma_prefix_base(k);
    let w = b1_prefix_word();
    assert(w.buffer == b1_b_prefix() && w.index == b1_konst(0) && word_width(w.kind) == 4);
    assert(eval_linear(b1_args(k), q, w.index) == Some(0int));
    assert(4int * 0int == 0int);
}

/// Every image of the run holds 0 there.
proof fn lemma_prefix_bytes(clean: bool, a2: bool, a3: bool, o: int)
    requires
        0 <= o < 4,
    ensures
        b1_img(clean, a2, a3).bytes.contains_key(addr_plus(b1_base(b1_b_prefix(), 0), o)),
        b1_img(clean, a2, a3).bytes[addr_plus(b1_base(b1_b_prefix(), 0), o)] == 0u8,
{
    reveal(b1_stripe_byte);
    reveal(b1_val);
    let b = b1_b_prefix();
    assert(b1_kind(b) == kind_table() && b1_rank(b) == 0 && b1_slot(b, 0) == 0);
    lemma_b1_byte_at(clean, a2, a3, b, SlotNo(0), o as nat);
    lemma_b1_img(clean, a2, a3, addr_plus(b1_base(b, 0), o));
}

/// Where the word reads 0, "0 less the word" is 0.
proof fn lemma_prefix_value(m: Mem, args: Args, q: Point)
    requires
        eval_linear(args, q, b1_konst(0)) == Some(0int),
        word_value(m, args, q, b1_prefix_word()) == Some(0int),
    ensures
        eval_affine(m, args, q, aff(b1_konst(0), seq![(-1int, b1_prefix_word())])) == Some(0int),
{
    reveal_with_fuel(sum_words, 2);
    let c = aff(b1_konst(0), seq![(-1int, b1_prefix_word())]);
    assert(c.words.len() == 1 && c.words[0] == (-1int, b1_prefix_word()));
    assert(sum_words(m, args, q, c.words, 0) == Some(0int));
    assert(-1int * 0int == 0);
    assert(sum_words(m, args, q, c.words, 1) == Some(0 + -1int * 0int));
}

/// **The fact holds in every image of the run, under any record's arguments.**
pub proof fn lemma_prefix_holds(
    cx: CodecEnv,
    clean: bool,
    a2: bool,
    a3: bool,
    k: nat,
    names: Names,
    env: Env,
)
    ensures
        holds(cx, b1_img(clean, a2, a3), b1_args(k), names, b1_prefix_zero(), env),
{
    let (m, args) = (b1_img(clean, a2, a3), b1_args(k));
    let w = b1_prefix_word();
    let c = aff(b1_konst(0), seq![(-1int, w)]);
    let a = b1_base(b1_b_prefix(), 0);
    lemma_prefix_fact();
    lemma_prefix_base(k);
    lemma_prefix_bytes(clean, a2, a3, 0);
    lemma_prefix_bytes(clean, a2, a3, 1);
    lemma_prefix_bytes(clean, a2, a3, 2);
    lemma_prefix_bytes(clean, a2, a3, 3);
    let bs = read_bytes(m, a, 4)->0;
    assert(read_bytes(m, a, 4) is Some && bs[0] == 0u8 && bs[1] == 0u8 && bs[2] == 0u8 && bs[3]
        == 0u8);
    assert(le_u32(bs) == 0);
    assert(addr_plus(a, 0) == a);
    assert forall|q: Point| #[trigger]
        in_box(args, q, 0, Seq::<Linear>::empty()) implies guards_defined(
        m,
        args,
        q,
        Seq::<Affine>::empty(),
    ) && (guards_hold(m, args, q, Seq::<Affine>::empty()) ==> match eval_affine(m, args, q, c) {
        Some(v) => v >= 0,
        None => false,
    }) by {
        assert(eval_linear(args, q, b1_konst(0)) == Some(0int));
        lemma_prefix_addr(k, q);
        assert(word_value(m, args, q, w) == Some(0int));
        lemma_prefix_value(m, args, q);
    }
}

/// No event of any plan writes the word.
pub proof fn lemma_writes_miss_prefix(q: nat, args: Args, u: int, j: int)
    requires
        q < 3,
        args_ok(b1_deployment(), q, args),
        plan_event(b1_deployment(), q, u, j),
    ensures
        writes_disjoint_from_fact(
            contract_of(b1_deployment(), q, u).events[j],
            args,
            b1_prefix_zero(),
        ),
{
    reveal(b1_wbuf);
    reveal(b1_args_any);
    lemma_b1_unit_cid(q, u);
    lemma_b1_args_ok_any(q, args);
    let c = b1_unit_cid(q, u);
    let e = b1_contract_of(c).events[j];
    let b = b1_b_prefix();
    assert(args.base.contains_key(b));
    assert forall|m1: Mem, m2: Mem| #[trigger]
        ints_hold(e.int_pre, m1, args) implies views_write_bytes(m1, args, e.writes).disjoint(
        #[trigger] footprint(m2, args, b1_prefix_zero()),
    ) by {
        assert forall|x: Addr| views_write_bytes(m1, args, e.writes).contains(x) implies !footprint(
            m2,
            args,
            b1_prefix_zero(),
        ).contains(x) by {
            let i = choose|i: int|
                0 <= i < e.writes.len() && #[trigger] view_write_bytes(
                    m1,
                    args,
                    e.writes[i],
                ).contains(x);
            lemma_b1_write_all(c, j, i, m1, args, x);
            if footprint(m2, args, b1_prefix_zero()).contains(x) {
                lemma_prefix_fp(m2, args, x);
                assert(b1_bytes_of(args, b).contains(x));
                assert(b1_wbuf_all(c, j, i) != b);
                assert(b1_bytes_of(args, b1_wbuf_all(c, j, i)).disjoint(b1_bytes_of(args, b)));
            }
        }
    }
}

} // verus!
