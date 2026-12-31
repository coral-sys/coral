//! **What a view holds, and when a unit of one item meets its contract**: general lemmas, about
//! places, ports and contracts of this deployment's forms. Nothing here names the deployment or the
//! run: a proof that can reach their constants pays for each of them.
//!
//! A value of a contract lies at a place of a buffer. `value_right` says that a view holds the
//! numbers `t`; `numbers::lemma_value` gives it from the buffer's bytes; and `lemma_unit` gives
//! `meets` from it, for a unit of one item. A port gives the item a list of members (`port_gives`):
//! one, for every port but the lookup's port of the output of the step before (`feed::kept_port`),
//! which gives none or one, as the block's words say.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::staged_facts::byte_in,
    coral_plan_ir::plugin::library::decodes_word,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::execution::memory::{*, View},
    super::data::ValuePlace,
    super::deploy::*,
    super::feed::*,
    vstd::arithmetic::mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way,
    },
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
pub(crate) use crate::values::{
    bytes_there, formats_are, lemma_num, lemma_plain, lemma_terms, port_plain,
};
#[cfg(verus_keep_ghost)]
pub use super::numbers::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Numbers and terms
/// A place of one number that is a word of a known kind.
pub proof fn lemma_one_word(cx: CodecEnv, p: ValuePlace, kind: WordKind, b: Seq<u8>, n: int)
    requires
        p.count == 1 && p.width == word_width(kind) && 0 <= p.first && p.first + p.width <= b.len(),
        decodes_word(cx, CodecId(p.codec as nat), kind),
        decode_word(kind, b.subrange(p.first as int, p.first + p.width)) == n,
    ensures
        numbers_are(cx, p, b, seq![n as real]),
{
    let (t, c) = (seq![n as real], b.subrange(p.first as int, p.first + p.width));
    assert((cx.decode)(CodecId(p.codec as nat), 0, seq![c]) == Scalar::Finite(n as real)) by {
        reveal(decodes_word);
    }
    lemma_mul_basics(p.width as int);
    assert forall|e: int| #![trigger t[e]] 0 <= e < p.count implies (cx.decode)(
        CodecId(p.codec as nat),
        0,
        seq![b.subrange(p.first + p.width * e, p.first + p.width * e + p.width)],
    ) == Scalar::Finite(t[e]) by {
        assert(e == 0 && p.width * e == 0);
    }
}

// ---------------------------------------------------------------- The plan's terms at a point
/// One term: a constant and a multiple of a variable whose value is known.
pub proof fn lemma_term(args: Args, pt: Point, c: int, a: int, v: Var, x: int)
    requires
        var_val(args, pt, v) == Some(x),
    ensures
        eval_linear(args, pt, term(c, a, v)) == Some(c + a * x),
{
    reveal_with_fuel(sum_terms, 3);
}

// ---------------------------------------------------------------- What a view holds
/// `items` is one item at `args`.
pub open spec fn one_of(args: Args, items: Linear) -> bool {
    items == num(1) || items == row_count() && args.ints.contains_key(ParamId(0))
        && args.ints[ParamId(0)] == 1
}

/// The item's inputs: one member a port.
pub open spec fn one_each(xs: Seq<Tensor>) -> Seq<Seq<Tensor>> {
    Seq::new(xs.len(), |p: int| seq![xs[p]])
}

// ---------------------------------------------------------------- A unit of one item
/// **Port `p` gives item 0 the members `ts`.**
#[verifier::opaque]
pub open spec fn port_gives(cx: CodecEnv, m: Mem, args: Args, p: Port, ts: Seq<Tensor>) -> bool {
    &&& member_count(m, args, p, 0) == ts.len() && port_tensors(cx, m, args, p, 0) == Some(ts)
    &&& forall|j: int|
        0 <= j < ts.len() ==> #[trigger] member_tensor(cx, m, args, p, 0, j) == Some(ts[j])
}

/// At memory `m`, port `p` of the contract gives the members `ins[p]`.
#[verifier::opaque]
pub open spec fn ports_right(
    cx: CodecEnv,
    m: Mem,
    a: Args,
    k: KernelContract,
    ins: Seq<Seq<Tensor>>,
) -> bool {
    k.inputs.len() == ins.len() && forall|p: int|
        0 <= p < ins.len() ==> port_gives(cx, m, a, #[trigger] k.inputs[p], ins[p])
}

/// A port of one member gives its view's numbers.
pub proof fn lemma_port_gives(cx: CodecEnv, m: Mem, args: Args, p: Port, t: Tensor)
    requires
        port_plain(p),
        value_right(cx, m, args, p.view, t),
    ensures
        port_gives(cx, m, args, p, seq![t]),
{
    lemma_port(cx, m, args, p, t);
    reveal(port_gives);
}

/// The ports of a contract whose ports have one member each.
pub proof fn lemma_plain_ports(cx: CodecEnv, m: Mem, a: Args, k: KernelContract, xs: Seq<Tensor>)
    requires
        k.inputs.len() == xs.len(),
        forall|p: int|
            0 <= p < xs.len() ==> port_plain(#[trigger] k.inputs[p]) && value_right(
                cx,
                m,
                a,
                k.inputs[p].view,
                xs[p],
            ),
    ensures
        ports_right(cx, m, a, k, one_each(xs)),
{
    reveal(ports_right);
    let ins = one_each(xs);
    assert forall|p: int| 0 <= p < ins.len() implies port_gives(
        cx,
        m,
        a,
        #[trigger] k.inputs[p],
        ins[p],
    ) by {
        lemma_port_gives(cx, m, a, k.inputs[p], xs[p]);
    }
}

// ---------------------------------------------------------------- The port of the output of the
// step before
/// The block's two words about the row's word on the GPU are `has` and `src`, at each point of
/// row 0.
#[verifier::opaque]
pub open spec fn feed_says(m: Mem, args: Args, has: int, src: int) -> bool {
    forall|q: Point|
        q.len() > 0 && q[0] == 0 ==> #[trigger] word_value(m, args, q, feed_word(10)) == Some(has)
            && word_value(m, args, q, feed_word(11)) == Some(src)
}

/// Word `at` of a block that is in buffer 3, at row 0.
pub proof fn lemma_feed_word(m: Mem, args: Args, q: Point, at: int, bs: Seq<u8>)
    requires
        q.len() > 0 && q[0] == 0,
        0 <= at && 4 * at + 4 <= bs.len(),
        bytes_there(m, args, 3, bs),
    ensures
        word_value(m, args, q, feed_word(at)) == Some(
            decode_word(WordKind::I32, bs.subrange(4 * at, 4 * at + 4)),
        ),
{
    lemma_term(args, q, at, 1, dim(0), 0);
    reveal(bytes_there);
    let a = addr_plus(args.base[BufferId(3)], 4 * at);
    assert(word_addr(args, q, feed_word(at)) == Some(a));
    assert forall|i: int| 0 <= i < 4 implies #[trigger] m.bytes.contains_key(addr_plus(a, i))
        && m.bytes[addr_plus(a, i)] == bs[4 * at + i] by {
        assert(byte_in(m, addr_plus(args.base[BufferId(3)], 4 * at + i), bs[4 * at + i]));
        assert(addr_plus(a, i) == addr_plus(args.base[BufferId(3)], 4 * at + i));
    }
    assert(read_bytes(m, a, 4)->Some_0 =~= bs.subrange(4 * at, 4 * at + 4));
}

/// A term of one word of the block, whose value is known.
proof fn lemma_of_word(m: Mem, args: Args, q: Point, l: Linear, k: int, at: int, x: int, v: int)
    requires
        eval_linear(args, q, l) == Some(x),
        word_value(m, args, q, feed_word(at)) == Some(v),
    ensures
        eval_affine(m, args, q, of_word(l, k, at)) == Some(x + k * v),
{
    reveal_with_fuel(sum_words, 2);
}

/// How many outputs of the step before the port reads: `has`.
proof fn lemma_kept_count(m: Mem, args: Args, has: int, src: int)
    requires
        feed_says(m, args, has, src),
    ensures
        member_count(m, args, kept_port(), 0) == has,
{
    let q = seq![0int];
    assert(word_value(m, args, q, feed_word(10)) == Some(has)) by {
        reveal(feed_says);
    }
    lemma_num(args, q, 0);
    lemma_of_word(m, args, q, num(0), 1, 10, 0, has);
    lemma_no_pin();
}

/// **A row that takes no word on the GPU has no member at the port.**
pub proof fn lemma_kept_none(cx: CodecEnv, m: Mem, args: Args, src: int)
    requires
        feed_says(m, args, 0, src),
    ensures
        port_gives(cx, m, args, kept_port(), Seq::empty()),
{
    lemma_kept_count(m, args, 0, src);
    assert(port_tensors(cx, m, args, kept_port(), 0)->Some_0 =~= Seq::empty());
    reveal(port_gives);
}

/// The row takes entry 0 of the one kept output, and it is the record's one row.
#[verifier::opaque]
pub open spec fn feed_one(m: Mem, args: Args) -> bool {
    &&& feed_says(m, args, 1, 0)
    &&& args.ints.contains_key(ParamId(0)) && args.ints[ParamId(0)] == 1
    &&& args.ints.contains_key(ParamId(1)) && args.ints[ParamId(1)] == 1
}

/// The port's guards at its one point are 0 each, and the cell is at the buffer's first byte.
proof fn lemma_kept_terms(m: Mem, args: Args, q: Point)
    requires
        feed_one(m, args),
        q == seq![0int, 0int, 0int],
    ensures
        forall|k: int|
            0 <= k < 3 ==> eval_affine(m, args, q, #[trigger] feed_guards()[k]) == Some(0int),
        eval_affine(m, args, q, of_word(term(0, 8, dim(2)), 8, 11)) == Some(0int),
        eval_linear(args, q, row_count()) == Some(1int),
{
    reveal(feed_one);
    assert(word_value(m, args, q, feed_word(10)) == Some(1int) && word_value(
        m,
        args,
        q,
        feed_word(11),
    ) == Some(0int)) by {
        reveal(feed_says);
    }
    lemma_num(args, q, 0);
    lemma_num(args, q, -1);
    lemma_term(args, q, 0, 1, Var::Param(ParamId(0)), 1);
    lemma_term(args, q, -1, 1, prev(), 1);
    lemma_term(args, q, 0, 8, dim(2), 0);
    lemma_of_word(m, args, q, num(-1), 1, 10, -1, 1);
    lemma_of_word(m, args, q, num(0), 1, 11, 0, 0);
    lemma_of_word(m, args, q, term(-1, 1, prev()), -1, 11, 0, 0);
    lemma_of_word(m, args, q, term(0, 8, dim(2)), 8, 11, 0, 0);
}

/// `q` is the one point of element 0 of member 0 of item 0.
#[verifier::opaque]
pub open spec fn only_point(m: Mem, args: Args, v: View, q: Point) -> bool {
    at_ije(m, args, v, 0, 0, 0, q) && forall|z: Point| #[trigger]
        at_ije(m, args, v, 0, 0, 0, z) ==> z == q
}

/// Port `p`, if it has a member, has the one number `n` in it, read at point `q`.
#[verifier::opaque]
pub open spec fn one_number(cx: CodecEnv, m: Mem, args: Args, p: Port, q: Point, n: real) -> bool {
    &&& p.zero.len() == 0 && p.view.rank == 3 && member_len(args, p.view, 0, 0) == 1
    &&& only_point(m, args, p.view, q) && view_scalar(cx, m, args, p.view, q) == Some(
        Scalar::Finite(n),
    )
}

/// A view of one row, one member and one number, whose guards are 0, has the one point `[0, 0, 0]`.
proof fn lemma_one_point(m: Mem, args: Args, v: View, q: Point)
    requires
        v.rank == 3 && v.bounds.len() == 3 && q == seq![0int, 0int, 0int],
        forall|k: int| 0 <= k < 3 ==> eval_linear(args, q, #[trigger] v.bounds[k]) == Some(1int),
        forall|k: int|
            0 <= k < v.guards.len() ==> eval_affine(m, args, q, #[trigger] v.guards[k]) == Some(
                0int,
            ),
    ensures
        only_point(m, args, v, q),
{
    reveal(only_point);
    assert(in_box(args, q, v.rank, v.bounds));
    assert(guards_hold(m, args, q, v.guards));
    assert forall|z: Point| #[trigger] at_ije(m, args, v, 0, 0, 0, z) implies z == q by {
        assert(z =~= q);
    }
}

/// A port of one member with one number, at one point.
proof fn lemma_one_member(cx: CodecEnv, m: Mem, args: Args, p: Port, q: Point, t: Tensor)
    requires
        member_count(m, args, p, 0) == 1 && t.len() == 1,
        one_number(cx, m, args, p, q, t[0]),
    ensures
        port_gives(cx, m, args, p, seq![t]),
{
    let v = p.view;
    reveal(one_number);
    assert(bounds_in_order(v));
    assert(elem_at(cx, m, args, p, 0, 0, 0) == Some(Scalar::Finite(t[0]))) by {
        reveal(only_point);
        assert(has_point(m, args, v, 0, 0, 0));
        lemma_elem_point(m, args, v, 0, 0, 0);
        assert(elem_point(m, args, v, 0, 0, 0) == Some(q));
        assert(!zero_at(m, args, p, q));
    }
    assert forall|e: int| 0 <= e < 1 implies #[trigger] elem_at(cx, m, args, p, 0, 0, e) == Some(
        Scalar::Finite(t[e]),
    ) by {
        assert(e == 0);
    }
    assert(member_tensor(cx, m, args, p, 0, 0)->Some_0 =~= t);
    assert forall|j: int| 0 <= j < 1 implies #[trigger] member_tensor(cx, m, args, p, 0, j) == Some(
        t,
    ) by {
        assert(j == 0);
    }
    assert(port_tensors(cx, m, args, p, 0)->Some_0 =~= seq![t]);
    reveal(port_gives);
}

/// The kept output's cell at the port's point has the buffer's first 8 bytes.
proof fn lemma_kept_cell(m: Mem, args: Args, q: Point, bs: Seq<u8>)
    requires
        q == seq![0int, 0int, 0int],
        eval_affine(m, args, q, of_word(term(0, 8, dim(2)), 8, 11)) == Some(0int),
        8 <= bs.len() && bytes_there(m, args, 4, bs),
    ensures
        cell_value(m, args, q, kept_cell(term(0, 8, dim(2)))) == Some(bs.subrange(0, 8)),
{
    reveal(bytes_there);
    let (c, a) = (kept_cell(term(0, 8, dim(2))), addr_plus(args.base[BufferId(4)], 0));
    assert(cell_addr(m, args, q, c) == Some(a));
    assert forall|i: int| 0 <= i < 8 implies #[trigger] m.bytes.contains_key(addr_plus(a, i))
        && m.bytes[addr_plus(a, i)] == bs[i] by {
        assert(byte_in(m, addr_plus(args.base[BufferId(4)], i), bs[i]));
        assert(addr_plus(a, i) == addr_plus(args.base[BufferId(4)], i));
    }
    assert(read_bytes(m, a, 8)->Some_0 =~= bs.subrange(0, 8));
}

/// A view of one cell, at a point where that cell's bytes and the lane are known, has the number
/// that they decode to.
proof fn lemma_one_cell(cx: CodecEnv, m: Mem, args: Args, v: View, q: Point, c: Seq<u8>, n: real)
    requires
        v.cells.len() == 1 && cell_value(m, args, q, v.cells[0]) == Some(c),
        eval_linear(args, q, v.lane) == Some(0int),
        (cx.decode)(v.codec, 0, seq![c]) == Scalar::Finite(n),
    ensures
        view_scalar(cx, m, args, v, q) == Some(Scalar::Finite(n)),
{
    assert(Seq::new(v.cells.len(), |j: int| cell_value(m, args, q, v.cells[j]).unwrap()) =~= seq![
        c,
    ]);
}

/// The first number of a place.
proof fn lemma_first_number(cx: CodecEnv, p: ValuePlace, bs: Seq<u8>, t: Tensor)
    requires
        numbers_are(cx, p, bs, t) && p.count > 0,
    ensures
        t.len() == p.count && p.first + p.width <= bs.len(),
        (cx.decode)(
            CodecId(p.codec as nat),
            0,
            seq![bs.subrange(p.first as int, p.first + p.width)],
        ) == Scalar::Finite(t[0]),
{
    let w = p.width as int;
    assert(w <= w * p.count) by {
        lemma_mul_inequality(1, p.count as int, w);
        lemma_mul_is_commutative(w, p.count as int);
        lemma_mul_basics(w);
    }
    lemma_mul_basics(w);
    assert(p.first + p.width * 0 == p.first);
}

/// The port's view has one point there.
proof fn lemma_kept_point(m: Mem, args: Args, q: Point)
    requires
        feed_one(m, args),
        q == seq![0int, 0int, 0int],
    ensures
        only_point(m, args, kept_port().view, q),
{
    let v = kept_port().view;
    lemma_kept_terms(m, args, q);
    lemma_num(args, q, 1);
    assert forall|k: int| 0 <= k < 3 implies eval_linear(args, q, #[trigger] v.bounds[k]) == Some(
        1int,
    ) by {
        assert(k == 0 || k == 1 || k == 2);
    }
    lemma_one_point(m, args, v, q);
}

/// The port reads the buffer's first number there.
proof fn lemma_kept_number(cx: CodecEnv, m: Mem, args: Args, q: Point, bs: Seq<u8>, t: Tensor)
    requires
        feed_one(m, args),
        q == seq![0int, 0int, 0int],
        numbers_are(cx, picked_place(4), bs, t),
        bytes_there(m, args, 4, bs),
    ensures
        one_number(cx, m, args, kept_port(), q, t[0]),
{
    lemma_kept_point(m, args, q);
    lemma_first_number(cx, picked_place(4), bs, t);
    lemma_kept_terms(m, args, q);
    lemma_kept_cell(m, args, q, bs);
    lemma_num(args, q, 0);
    lemma_num(args, seq![0int, 0int], 1);
    lemma_one_cell(cx, m, args, kept_port().view, q, bs.subrange(0, 8), t[0]);
    reveal(one_number);
}

/// **A row that takes entry 0 of the one kept output has that output as its one member**: the
/// number `t` in the buffer that the last record's sampler wrote.
pub proof fn lemma_kept_one(cx: CodecEnv, m: Mem, args: Args, bs: Seq<u8>, t: Tensor)
    requires
        feed_one(m, args),
        numbers_are(cx, picked_place(4), bs, t),
        bytes_there(m, args, 4, bs),
    ensures
        port_gives(cx, m, args, kept_port(), seq![t]),
{
    let q = seq![0int, 0int, 0int];
    assert(feed_says(m, args, 1, 0)) by {
        reveal(feed_one);
    }
    lemma_kept_count(m, args, 1, 0);
    lemma_kept_number(cx, m, args, q, bs, t);
    lemma_one_member(cx, m, args, kept_port(), q, t);
}

// ---------------------------------------------------------------- What a unit stored and computed
/// At memory `m`, output `o` of the contract holds `ys[o]`, which is the one member of the port
/// that it copies or the body value that it names.
#[verifier::opaque]
pub open spec fn outputs_right(
    cx: CodecEnv,
    m: Mem,
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    ys: Seq<Tensor>,
) -> bool {
    k.outputs.len() == ys.len() && forall|o: int|
        0 <= o < ys.len() ==> value_right(cx, m, ev.args, (#[trigger] k.outputs[o]).view, ys[o])
            && match k.outputs[o].source {
            Operand::Input(p) => p < ins.len() && ins[p as int] == seq![ys[o]],
            Operand::Body(b) => b < k.body.len() && ys[o] == ev.body_values[(0, b as int)],
            Operand::Carry { .. } => false,
        }
}

/// Body value `b` has its length, and its op relates it to its operands.
pub open spec fn body_did(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    b: int,
) -> bool {
    &&& ev.body_values.contains_key((0, b)) && body_len(entry(ev), ev.args, k, 0, b) == Some(
        ev.body_values[(0, b)].len() as int,
    )
    &&& (sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, 0, b), ev.body_values[(0, b)])
}

/// Every one does.
#[verifier::opaque]
pub open spec fn body_right(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
) -> bool {
    forall|b: int| 0 <= b < k.body.len() ==> #[trigger] body_did(sem, k, ev, ins, b)
}

/// The item's inputs are what the ports give.
pub proof fn lemma_inputs(cx: CodecEnv, m: Mem, a: Args, k: KernelContract, ins: Seq<Seq<Tensor>>)
    requires
        ports_right(cx, m, a, k, ins),
    ensures
        item_inputs(cx, m, a, k, 0) == Some(ins),
{
    reveal(ports_right);
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] port_tensors(
        cx,
        m,
        a,
        k.inputs[p],
        0,
    )) == Some(ins[p]) by {
        assert(port_gives(cx, m, a, k.inputs[p], ins[p]));
        reveal(port_gives);
    }
    assert(item_inputs(cx, m, a, k, 0)->Some_0 =~= ins);
}

/// A point of item 0 in an output holds that output's number.
pub proof fn lemma_output_point(
    cx: CodecEnv,
    m: Mem,
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    ys: Seq<Tensor>,
    o: int,
    q: Point,
)
    requires
        outputs_right(cx, m, k, ev, ins, ys),
        0 <= o < k.outputs.len() && point_ok(m, ev.args, k.outputs[o].view, q) && q.len() >= 3
            && q[0] == 0,
    ensures
        q[1] == 0 && 0 <= q[2] < ys[o].len() && view_scalar(cx, m, ev.args, k.outputs[o].view, q)
            == Some(Scalar::Finite(ys[o][q[2]])),
{
    reveal(outputs_right);
    assert(value_right(cx, m, ev.args, k.outputs[o].view, ys[o]));
    reveal(value_right);
    assert(in_box(ev.args, q, k.outputs[o].view.rank, k.outputs[o].view.bounds));
}

/// Item 0 is correct.
pub proof fn lemma_item(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    ys: Seq<Tensor>,
)
    requires
        ports_right(sem.codecs, entry(ev), ev.args, k, ins),
        outputs_right(sem.codecs, exit(ev), k, ev, ins, ys),
        body_right(sem, k, ev, ins),
    ensures
        item_ok(sem, k, ev, 0),
{
    let (cx, a) = (sem.codecs, ev.args);
    lemma_inputs(cx, entry(ev), a, k, ins);
    assert forall|b: int| 0 <= b < k.body.len() implies #[trigger] ev.body_values.contains_key(
        (0, b),
    ) && body_len(entry(ev), a, k, 0, b) == Some(ev.body_values[(0, b)].len() as int) && (
    sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, 0, b), ev.body_values[(0, b)]) by {
        reveal(body_right);
        assert(body_did(sem, k, ev, ins, b));
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        cx,
        exit(ev),
        a,
        #[trigger] k.outputs[o],
        0,
        operand_vals(k, ev, ins, 0, k.outputs[o].source),
    ) by {
        assert(operand_vals(k, ev, ins, 0, k.outputs[o].source) =~= seq![ys[o]]) by {
            reveal(outputs_right);
        }
        assert forall|q: Point| #[trigger]
            point_ok(exit(ev), a, k.outputs[o].view, q) && q.len() >= 3 && q[0] == 0 implies q[1]
            == 0 && 0 <= q[2] < ys[o].len() && view_scalar(cx, exit(ev), a, k.outputs[o].view, q)
            == Some(Scalar::Finite(ys[o][q[2]])) by {
            lemma_output_point(cx, exit(ev), k, ev, ins, ys, o, q);
        }
    }
}

/// And its copies are exact.
pub proof fn lemma_item_copies(
    k: KernelContract,
    cx: CodecEnv,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    ys: Seq<Tensor>,
)
    requires
        ports_right(cx, entry(ev), ev.args, k, ins),
        outputs_right(cx, exit(ev), k, ev, ins, ys),
    ensures
        copies_exact(cx, k, ev, 0),
{
    let a = ev.args;
    assert forall|o: int, q: Point|
        #![trigger point_ok(exit(ev), a, k.outputs[o].view, q)]
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
            exit(ev),
            a,
            k.outputs[o].view,
            q,
        ) && q.len() >= 3 && q[0] == 0 && 0 <= q[1] < member_count(
            entry(ev),
            a,
            k.inputs[copy_source(k, o)],
            0,
        ) && member_tensor(cx, entry(ev), a, k.inputs[copy_source(k, o)], 0, q[1]) is Some implies {
        let t = member_tensor(cx, entry(ev), a, k.inputs[copy_source(k, o)], 0, q[1]).unwrap();
        0 <= q[2] < t.len() && view_scalar(cx, exit(ev), a, k.outputs[o].view, q) == Some(
            Scalar::Finite(t[q[2]]),
        )
    } by {
        lemma_output_point(cx, exit(ev), k, ev, ins, ys, o, q);
        reveal(outputs_right);
        reveal(ports_right);
        let p = copy_source(k, o);
        assert(k.outputs[o].source is Input && ins[p] == seq![ys[o]]);
        assert(port_gives(cx, entry(ev), a, k.inputs[p], ins[p]));
        reveal(port_gives);
        assert(member_tensor(cx, entry(ev), a, k.inputs[p], 0, 0) == Some(ins[p][0]));
    }
}

/// **A unit of one item that read `ins` and stored `ys` meets its contract.**
pub proof fn lemma_unit(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    ys: Seq<Tensor>,
)
    requires
        k.events.len() == 1 && ev.events.len() == 1 && event_ok(k.events[0], ev.args, ev.events[0]),
        item_count(entry(ev), ev.args, k) == 1,
        ports_right(sem.codecs, entry(ev), ev.args, k, ins),
        outputs_right(sem.codecs, exit(ev), k, ev, ins, ys),
        body_right(sem, k, ev, ins),
    ensures
        meets(k, sem, ev),
{
    lemma_item(k, sem, ev, ins, ys);
    lemma_item_copies(k, sem.codecs, ev, ins, ys);
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(j == 0);
    }
}

/// A copy has no body.
pub proof fn lemma_no_body(sem: Sem, k: KernelContract, ev: UnitEvent, ins: Seq<Seq<Tensor>>)
    requires
        k.body.len() == 0,
    ensures
        body_right(sem, k, ev, ins),
{
    reveal(body_right);
}

} // verus!
