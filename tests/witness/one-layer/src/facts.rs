//! **Whether the integer facts that a contract promises follow from what is written down**
//! (`check_fact`), asked of the plan's data. The form that the crate knows is a bound of one word
//! of an output: `c + W[d] >= 0` or `c - W[d] >= 0` for each item `d`, where `W` is an operator's
//! word and lies in a range that the operator gives.
#![allow(
    clippy::ptr_arg,
    non_shorthand_field_patterns,
    reason = "the plan data holds a Vec, and its view is what the statements read; Verus writes a pattern's fields out"
)]
#[cfg(verus_keep_ghost)]
use super::bytes::Wants;
use super::formats::*;
#[cfg(verus_keep_ghost)]
use super::last::bound_reaches;
use super::last::check_bound;
use super::met::*;
use super::operators::*;
use super::rows::*;
use super::values::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_is_constant_linear;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::lemma_whole;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::prefixes::{lemma_linear_prefix, prefix_of};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The row.
pub open spec fn the_row() -> Linear {
    Linear { constant: 0, terms: seq![(1, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

/// `c + s * W[d] >= 0` for each `d` below `n`, where `W[d]` is the 8-byte word `d` of buffer `b`.
pub open spec fn word_bound(n: Linear, c: int, s: int, b: BufferId) -> MemAssert {
    let w = Word { buffer: b, index: the_row(), kind: WordKind::I64 };
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![n],
        guards: Seq::empty(),
        conclusion: Affine { linear: lin_c(c), words: seq![(s, w)] },
    }
}

/// The bound holds of 0 and of each word from -2 on below `top`.
pub open spec fn bound_met(c: int, s: int, top: int) -> bool {
    c >= 0 && (s == 1 && c >= 2 || s == -1 && c >= top - 1)
}

/// **The fact is a bound of an operator's word that an output stores**, and the operator's range
/// keeps it.
pub open spec fn fact_known(
    cx: CodecEnv,
    k: KernelContract,
    ps: Seq<Ivl>,
    xs: Seq<OpSeen>,
    a: MemAssert,
) -> bool {
    exists|o: int, n: Linear, c: int, s: int| #[trigger] fact_of(cx, k, ps, xs, a, (o, n, c, s))
}

/// It is the bound `c + s * W[d] >= 0` for the rows below `n` of the words that go where output `o`
/// goes.
pub open spec fn fact_of(
    cx: CodecEnv,
    k: KernelContract,
    ps: Seq<Ivl>,
    xs: Seq<OpSeen>,
    a: MemAssert,
    at: (int, Linear, int, int),
) -> bool {
    let (o, n, c, s) = at;
    let v = out_views(k)[o];
    &&& 0 <= o < k.outputs.len() && a == word_bound(n, c, s, v.cells[0].buffer)
    &&& word_rows(v) && bound_reaches(n, v.bounds[0], ps)
    &&& reads_as(cx, k.outputs[o].view.codec, CellFormat::Word(WordKind::I64))
    &&& k.outputs[o].source matches Operand::Body(b) && b < xs.len() && (
    xs[b as int].numbers matches NumbersFrom::Words(top) && bound_met(c, s, top as int))
}

/// The row at a point.
proof fn lemma_the_row(args: Args, pt: Point)
    requires
        pt.len() >= 1,
    ensures
        eval_linear(args, pt, the_row()) == Some(pt[0]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
}

/// The word that the output stores for item `d` is what the operator gave, 0 where it gave none.
proof fn lemma_word_stored(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
    want: Wants,
    m1: Mem,
    o: int,
    pt: Point,
)
    requires
        wants_right(cx, k, args, g, vals, want) && elements_hold(k, args, m1, want),
        formed(k) && 0 <= o < k.outputs.len() && point_ok(m1, args, out_views(k)[o], pt),
        reads_as(cx, k.outputs[o].view.codec, CellFormat::Word(WordKind::I64)),
        out_views(k)[o].cells[0].dtype.width == 8 && k.outputs[o].source is Body,
        ({
            let v = elem_of(vals, pt[0], k.outputs[o].source->Body_0 as int, pt[2]);
            v == 0real || whole_word(v)
        }),
    ensures
        cell_value(m1, args, pt, out_views(k)[o].cells[0]) matches Some(b) && b.len() == 8
            && decode_word(WordKind::I64, b) == elem_of(
            vals,
            pt[0],
            k.outputs[o].source->Body_0 as int,
            pt[2],
        ).floor(),
{
    lemma_out_view(k, o);
    let (c, b) = (k.outputs[o].view.codec, want(o, pt));
    let v = elem_of(vals, pt[0], k.outputs[o].source->Body_0 as int, pt[2]);
    if v == 0real {
        lemma_can_mean_zero(cx, c, CellFormat::Word(WordKind::I64));
    } else {
        lemma_can_mean_word(cx, c, v);
    }
    assert(b.len() == 8 && means(cx, c, b, v)) by {
        reveal(wants_right);
    }
    let n = decode_word(WordKind::I64, b);
    assert((cx.decode)(c, 0, seq![b]) == Scalar::Finite(n as real)) by {
        reveal(reads_as);
        reveal(decodes_word);
    }
    lemma_whole(v, n);
}

/// The row `d` is a point of a view of words whose rows reach as far as `n`.
proof fn lemma_row_there(v: View, n: Linear, ps: Seq<Ivl>, args: Args, m1: Mem, q: Point)
    requires
        word_rows(v) && bound_reaches(n, v.bounds[0], ps) && params_in(args, ps),
        in_box(args, q, 1, seq![n]),
    ensures
        q[0] >= 0 && point_ok(m1, args, v, seq![q[0], 0, 0]),
{
    let pt: Point = seq![q[0], 0, 0];
    assert(eval_linear(args, q, seq![n][0]) matches Some(x) && 0 <= q[0] < x);
    assert(prefix_of(q, pt));
    lemma_linear_prefix(args, q, pt, n);
    assert(eval_linear(args, pt, n) is Some);
    assert(eval_linear(args, pt, v.bounds[0]) matches Some(y) && q[0] < y);
    lemma_const_at(args, pt, 1);
    assert(in_box(args, pt, v.rank, v.bounds)) by {
        assert forall|d: int|
            #![trigger eval_linear(args, pt, v.bounds[d])]
            0 <= d < 3 implies match eval_linear(args, pt, v.bounds[d]) {
            Some(y) => 0 <= pt[d] < y,
            None => false,
        } by {
            assert(d == 0 || d == 1 || d == 2);
        }
    }
}

/// The word of a row is what the row's cell holds.
proof fn lemma_same_word(v: View, args: Args, m1: Mem, q: Point, b: Seq<u8>)
    requires
        word_rows(v) && q.len() == 1,
        cell_value(m1, args, seq![q[0], 0, 0], v.cells[0]) == Some(b),
    ensures
        word_value(
            m1,
            args,
            q,
            Word { buffer: v.cells[0].buffer, index: the_row(), kind: WordKind::I64 },
        ) == Some(decode_word(WordKind::I64, b)),
{
    let pt: Point = seq![q[0], 0, 0];
    let w = Word { buffer: v.cells[0].buffer, index: the_row(), kind: WordKind::I64 };
    lemma_row_offset(m1, args, pt, v.cells[0].offset);
    lemma_the_row(args, q);
    assert(cell_addr(m1, args, pt, v.cells[0]) == word_addr(args, q, w));
}

/// `c + s * W[q]`, where the word is `y`.
pub proof fn lemma_bound_value(args: Args, m1: Mem, q: Point, c: int, s: int, w: Word, y: int)
    requires
        word_value(m1, args, q, w) == Some(y),
    ensures
        eval_affine(m1, args, q, Affine { linear: lin_c(c), words: seq![(s, w)] }) == Some(
            c + s * y,
        ),
{
    lemma_const_at(args, q, c);
    reveal_with_fuel(sum_words, 2);
    let ws = seq![(s, w)];
    assert(ws[0].0 == s && ws[0].1 == w);
}

/// A bound that is met holds of each word in the range.
proof fn lemma_in_bound(c: int, s: int, top: int, e: real)
    requires
        bound_met(c, s, top),
        e == 0real || (whole_word(e) && e.floor() < top),
    ensures
        c + s * e.floor() >= 0,
{
    lemma_whole(0real, 0);
    let y = e.floor();
    if s == 1 {
        assert(s * y == 1 * y);
    } else {
        assert(s * y == -1 * y);
    }
}

/// **Such a fact holds.**
proof fn lemma_fact(
    cx: CodecEnv,
    k: KernelContract,
    ps: Seq<Ivl>,
    xs: Seq<OpSeen>,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
    want: Wants,
    m1: Mem,
    a: MemAssert,
)
    requires
        fact_known(cx, k, ps, xs, a) && params_in(args, ps) && formed(k),
        wants_right(cx, k, args, g, vals, want) && elements_hold(k, args, m1, want),
        forall|b: int| 0 <= b < xs.len() ==> words_below(vals, b, #[trigger] xs[b].numbers),
    ensures
        !(a is Stores) && holds(no_codecs(), m1, args, IMap::empty(), a, IMap::empty()),
{
    let (o, n, c, s) = choose|o: int, n: Linear, c: int, s: int| #[trigger]
        fact_of(cx, k, ps, xs, a, (o, n, c, s));
    let (v, b) = (out_views(k)[o], k.outputs[o].source->Body_0 as int);
    let w = Word { buffer: v.cells[0].buffer, index: the_row(), kind: WordKind::I64 };
    let top = xs[b].numbers->Words_0 as int;
    assert(words_below(vals, b, xs[b].numbers));
    assert forall|q: Point| #[trigger] in_box(args, q, 1, seq![n]) implies match eval_affine(
        m1,
        args,
        q,
        Affine { linear: lin_c(c), words: seq![(s, w)] },
    ) {
        Some(x) => x >= 0,
        None => false,
    } by {
        let pt: Point = seq![q[0], 0, 0];
        lemma_row_there(v, n, ps, args, m1, q);
        let e = elem_of(vals, pt[0], b, pt[2]);
        lemma_word_stored(cx, k, args, g, vals, want, m1, o, pt);
        lemma_same_word(v, args, m1, q, cell_value(m1, args, pt, v.cells[0])->0);
        lemma_bound_value(args, m1, q, c, s, w, e.floor());
        lemma_in_bound(c, s, top, e);
    }
}

/// **The facts at the contract's end follow from the values.**
pub proof fn lemma_facts(
    cx: CodecEnv,
    k: KernelContract,
    ps: Seq<Ivl>,
    xs: Seq<OpSeen>,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
)
    requires
        k.events.len() >= 1 && params_in(args, ps) && formed(k),
        forall|j: int|
            0 <= j < k.events.last().int_post.len() ==> fact_known(
                cx,
                k,
                ps,
                xs,
                #[trigger] k.events.last().int_post[j],
            ),
        forall|b: int| 0 <= b < xs.len() ==> words_below(vals, b, #[trigger] xs[b].numbers),
    ensures
        facts_follow(cx, k, args, g, vals),
{
    let facts = k.events.last().int_post;
    assert forall|want: Wants, m1: Mem|
        #![trigger wants_right(cx, k, args, g, vals, want), elements_hold(k, args, m1, want)]
        wants_right(cx, k, args, g, vals, want) && elements_hold(
            k,
            args,
            m1,
            want,
        ) implies ints_hold(facts, m1, args) by {
        assert forall|j: int| 0 <= j < facts.len() implies !(facts[j] is Stores) && holds(
            no_codecs(),
            m1,
            args,
            IMap::empty(),
            #[trigger] facts[j],
            IMap::empty(),
        ) by {
            lemma_fact(cx, k, ps, xs, args, g, vals, want, m1, facts[j]);
        }
    }
    reveal(facts_follow);
}

// ---------------------------------------------------------------- Asked of the data
/// `the_row`.
fn check_the_row(l: &LinearData) -> (r: bool)
    ensures
        r ==> l.den() == the_row(),
{
    let r = l.constant == 0 && l.stride_terms.is_empty() && l.terms.len() == 1 && l.terms[0].0 == 1
        && matches!(l.terms[0].1, VarData::Dim(0));
    proof {
        if r {
            assert(l.den().terms =~= the_row().terms);
            assert(l.den().stride_terms =~= Seq::empty());
        }
    }
    r
}

/// Where what is written down for output `o` goes.
fn place_of(k: &ContractData, o: usize) -> (v: &ViewData)
    requires
        o < k.outputs@.len() && k.events@.len() > 0,
    ensures
        v.den() == out_views(k.den())[o as int],
{
    let e = &k.events[k.events.len() - 1];
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        assert(k.den().events.last() == e.den());
        assert(k.den().outputs[o as int] == k.outputs@[o as int].den());
    }
    if k.outputs.len() == 1 && !e.int_post.is_empty() && e.writes.len() == 1 {
        assert(e.den().writes[0] == e.writes@[0].den());
        &e.writes[0]
    } else {
        &k.outputs[o].view
    }
}

/// **`fact_known`**, of the fact `a` and the output `o`, whose format reads 8-byte words.
fn check_fact_of(
    k: &ContractData,
    xs: &Vec<OpSeen>,
    params: &Vec<Ivl>,
    a: &AssertData,
    o: usize,
    Ghost(cx): Ghost<CodecEnv>,
) -> (r: bool)
    requires
        o < k.outputs@.len() && k.events@.len() > 0,
        k.den().outputs[o as int].source matches Operand::Body(b) ==> b < xs@.len() && (
        xs@[b as int].numbers is Words ==> reads_as(
            cx,
            k.den().outputs[o as int].view.codec,
            CellFormat::Word(WordKind::I64),
        )),
    ensures
        r ==> fact_known(cx, k.den(), params@, xs@, a.den()),
{
    proof {
        reveal(ContractData::den);
        reveal(AssertData::den);
    }
    let x = &k.outputs[o];
    let v = place_of(k, o);
    assert(k.den().outputs[o as int] == x.den());
    let OperandData::Body(b) = &x.source else {
        return false;
    };
    if *b >= xs.len() as u64 {
        return false;
    }
    let NumbersFrom::Words(top) = xs[*b as usize].numbers else {
        return false;
    };
    let AssertData::AllHold { rank, bounds, guards, conclusion } = a else {
        return false;
    };
    if *rank != 1 || bounds.len() != 1 || !guards.is_empty() || conclusion.words.len() != 1 {
        return false;
    }
    let (s, w) = (conclusion.words[0].0, &conclusion.words[0].1);
    let c = conclusion.linear.constant;
    let good = c >= 0 && (s == 1 && c >= 2 || s == -1 && c as i128 >= top as i128 - 1);
    let r = good && check_is_constant_linear(&conclusion.linear, c as i128)
        && matches!(
        w.kind,
        WordKindData::I64
    ) && check_the_row(&w.index)
        && check_word_rows(v) && v.cells[0].buffer.0 == w.buffer.0 && check_bound(
        &bounds[0],
        &v.bounds[0],
        params,
    );
    proof {
        if r {
            let (kd, n, u) = (k.den(), bounds@[0].den(), BufferId(w.buffer.0 as nat));
            assert(v.den().cells[0].buffer == u && v.den().bounds[0] == v.bounds@[0].den()) by {
                reveal(ViewData::den);
                assert(v.den().cells[0] == v.cells@[0].den());
            }
            assert(linears_den(bounds@) =~= seq![n] && affines_den(guards@) =~= Seq::empty());
            assert(conclusion.den().words =~= seq![(s as int, w.den())]);
            assert(a.den() == word_bound(n, c as int, s as int, u));
            assert(bound_met(c as int, s as int, top as int));
            assert(fact_of(cx, kd, params@, xs@, a.den(), (o as int, n, c as int, s as int)));
        }
    }
    r
}

/// Whether the fact `a` is known of some output.
pub fn check_fact(
    k: &ContractData,
    xs: &Vec<OpSeen>,
    params: &Vec<Ivl>,
    a: &AssertData,
    Ghost(cx): Ghost<CodecEnv>,
) -> (r: bool)
    requires
        k.events@.len() > 0,
        forall|o: int|
            0 <= o < k.outputs@.len() ==> ((
            #[trigger] k.den().outputs[o]).source matches Operand::Body(b) ==> b < xs@.len() && (
            xs@[b as int].numbers is Words ==> reads_as(
                cx,
                k.den().outputs[o].view.codec,
                CellFormat::Word(WordKind::I64),
            ))),
    ensures
        r ==> fact_known(cx, k.den(), params@, xs@, a.den()),
{
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len() && k.events@.len() > 0,
            forall|o: int|
                0 <= o < k.outputs@.len() ==> ((
                #[trigger] k.den().outputs[o]).source matches Operand::Body(b) ==> b < xs@.len()
                    && (xs@[b as int].numbers is Words ==> reads_as(
                    cx,
                    k.den().outputs[o].view.codec,
                    CellFormat::Word(WordKind::I64),
                ))),
        decreases k.outputs@.len() - o,
    {
        if check_fact_of(k, xs, params, a, o, Ghost(cx)) {
            return true;
        }
        o += 1;
    }
    false
}

} // verus!
