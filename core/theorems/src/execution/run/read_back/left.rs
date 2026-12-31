//! **A sampler leaves a number, whatever it was given** (`lemma_sources_left`): the premise
//! `sources_left` of `theorem_joins_took`, from what a plan's contracts say.
//!
//! A sampler promises a range for each word that it stores
//! (`ensures![forall |j < PICKS| -REFUSALS <= out[j] ..]`). An event keeps such a promise for all
//! bit patterns of its inputs (`event_ok`): wrong logits make a wrong pick, but no missing one. So
//! the word is there, and as an integer word it is a number (`word_view`). The unit stores each
//! element in one place, so it left one word for the value. That is all that `sources_left` asks.
//!
//! `word_promised` compares the promise with the output, term by term. It is a fact of the contract
//! alone, for verified startup to check. A served sampler has as many items as its step has picks,
//! and promises a word for each pick that there can be (`PICKS`); its launch asks that the count is
//! no larger (`count_kept`).
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::evals::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::unit_step::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::run::{read_of, *};
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::took::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::lemma_world_fields;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::pre::serve_premises;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::{ParamId, WordKind};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **View `v` reads whole words of kind `k`, and each of them is a number.** `coral-plan-ir`'s
/// `lemma_format_of` gives the last clause for an integer format.
#[verifier::opaque]
pub open spec fn word_view(cx: CodecEnv, args: Args, v: View, k: WordKind) -> bool {
    &&& forall|b: Seq<u8>|
        b.len() == word_width(k) ==> #[trigger] (cx.decode)(v.codec, 0, seq![b]) is Finite
    &&& v.cells.len() == 1 && v.cells[0].dtype.width == word_width(k)
    &&& forall|pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) matches Some(l) ==> l == 0
}

/// A word that is there is a number.
pub proof fn lemma_word_is_number(cx: CodecEnv, m: Mem, args: Args, v: View, k: WordKind, pt: Point)
    requires
        word_view(cx, args, v, k),
        view_scalar(cx, m, args, v, pt) is Some,
    ensures
        view_scalar(cx, m, args, v, pt)->0 is Finite,
{
    reveal(word_view);
    let b = cell_value(m, args, pt, v.cells[0])->0;
    assert(cell_value(m, args, pt, v.cells[0]) is Some);
    assert(b.len() == word_width(k));
    assert(Seq::new(v.cells.len(), |x: int| cell_value(m, args, pt, v.cells[x]).unwrap()) =~= seq![
        b,
    ]);
}

/// `by` for each item: the only term is the point's first coordinate.
#[verifier::opaque]
pub open spec fn by_item(by: int) -> Linear {
    Linear { constant: 0, terms: seq![(by, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

/// The number `n`.
#[verifier::opaque]
pub open spec fn just(n: int) -> Linear {
    Linear { constant: n, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// The value of parameter `p`.
#[verifier::opaque]
pub open spec fn count_of(p: ParamId) -> Linear {
    Linear { constant: 0, terms: seq![(1, Var::Param(p))], stride_terms: Seq::empty() }
}

/// The fact that parameter `p` is `n` or less, as a launch asks it of a count that changes with the
/// step.
#[verifier::opaque]
pub open spec fn count_kept(p: ParamId, n: int) -> MemAssert {
    let room = Linear { constant: n, terms: seq![(-1, Var::Param(p))], stride_terms: Seq::empty() };
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: Affine { linear: room, words: Seq::empty() },
    }
}

/// Where the promise stands: the kind of the word, the number of the fact, and the place of the
/// word in its sum.
pub ghost struct PromiseAt {
    /// The kind of the word.
    pub kind: WordKind,
    /// The fact, among those that the last event gives.
    pub fact: int,
    /// The word, among those of the fact's conclusion.
    pub word: int,
    /// How many items the promise is for.
    pub items: int,
    /// Where the output has as many items as a parameter says: the parameter, and the fact among
    /// those that the last event asks which keeps it to `items`.
    pub live: Option<(ParamId, int)>,
}

/// The output's items, `bound` of them, are among the `at.items` that the promise is for.
#[verifier::opaque]
pub open spec fn items_kept(asked: Seq<MemAssert>, bound: Linear, at: PromiseAt) -> bool {
    match at.live {
        None => bound == just(at.items),
        Some((p, f)) => bound == count_of(p) && 0 <= f < asked.len() && asked[f] == count_kept(
            p,
            at.items,
        ),
    }
}

/// **The kernel promises something of every word of output `o`**: the output is one word an item,
/// and a fact that the last event leaves, over the same items or more, reads that word.
#[verifier::opaque]
pub open spec fn word_promised(k: KernelContract, o: int, at: PromiseAt) -> bool {
    let (v, post, by) = (k.outputs[o].view, k.events.last().int_post, word_width(at.kind) as int);
    &&& k.events.len() > 0 && v.rank == 3 && v.bounds.len() == 3 && items_kept(
        k.events.last().int_pre,
        v.bounds[0],
        at,
    )
    &&& v.cells.len() == 1 && v.cells[0].dtype.width == word_width(at.kind) && v.cells[0].offset
        == (Affine { linear: by_item(by), words: Seq::empty() })
    &&& 0 <= at.fact < post.len() && match post[at.fact] {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            &&& rank == 1 && bounds == seq![just(at.items)] && guards.len() == 0
            &&& 0 <= at.word < conclusion.words.len() && conclusion.words[at.word].1 == (Word {
                buffer: v.cells[0].buffer,
                index: by_item(1),
                kind: at.kind,
            })
        },
        _ => false,
    }
}

/// Output `o` of the contract is such a word, and its bytes are a number whatever they are.
#[verifier::opaque]
pub open spec fn output_promised(cx: CodecEnv, k: KernelContract, o: int) -> bool {
    exists|at: PromiseAt| #[trigger]
        word_promised(k, o, at) && forall|args: Args| #[trigger]
            word_view(cx, args, k.outputs[o].view, at.kind)
}

/// **Each unit that computes a fed output has promised a number for it, and stores it once.**
#[verifier::opaque]
pub open spec fn sources_promised(cx: CodecEnv, d: Deployment, a: TokenSources) -> bool {
    forall|q: nat, u: int, o: int|
        #![trigger contract_of(d, q, u).outputs[o]]
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= o < contract_of(
            d,
            q,
            u,
        ).outputs.len() && contract_of(d, q, u).body.len() > 0 && is_source(
            a,
            plan_unit(d, q, u).binding.outputs[o].node,
        ) ==> output_promised(cx, contract_of(d, q, u), o) && node_once(
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            o,
        )
}

/// No other output of the unit is of the same node.
#[verifier::opaque]
pub open spec fn node_once(k: KernelContract, b: Binding, o: int) -> bool {
    forall|x: int|
        0 <= x < k.outputs.len() && x != o ==> (#[trigger] b.outputs[x]).node != b.outputs[o].node
}

// ---------------------------------------------------------------- The promised word is there
proof fn lemma_by_item(args: Args, pt: Point, by: int)
    requires
        pt.len() > 0,
    ensures
        eval_linear(args, pt, by_item(by)) == Some(by * pt[0]),
{
    reveal(by_item);
    let l = by_item(by);
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(var_val(args, pt, l.terms[0].1) == Some(pt[0]));
    assert(sum_terms(args, pt, l.terms, 1) == Some(by * pt[0]));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// `just`, evaluated.
pub proof fn lemma_just(args: Args, pt: Point, n: int)
    ensures
        eval_linear(args, pt, just(n)) == Some(n),
{
    reveal(just);
    assert(sum_terms(args, pt, just(n).terms, 0) == Some(0int));
    assert(sum_strides(args, pt, just(n).stride_terms, 0) == Some(0int));
}

/// What is below `just(n)` is below `n`.
proof fn lemma_items_just(args: Args, pt: Point, n: int)
    requires
        eval_linear(args, pt, just(n)) matches Some(x) && pt[0] < x,
    ensures
        pt[0] < n,
{
    lemma_just(args, pt, n);
}

/// An item of the output is one that the promise is for.
proof fn lemma_items_kept(
    asked: Seq<MemAssert>,
    bound: Linear,
    at: PromiseAt,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        items_kept(asked, bound, at) && ints_hold(asked, m, args),
        eval_linear(args, pt, bound) matches Some(n) && pt[0] < n,
    ensures
        pt[0] < at.items,
{
    reveal(items_kept);
    match at.live {
        None => lemma_items_just(args, pt, at.items),
        Some((p, f)) => {
            reveal(count_of);
            reveal(count_kept);
            let (l, none) = (count_of(p), Seq::<int>::empty());
            assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
            assert(sum_terms(args, pt, l.terms, 1) == eval_linear(args, pt, l));
            assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
            let sum = asked[f]->AllHold_conclusion;
            assert(holds(no_codecs(), m, args, IMap::empty(), asked[f], IMap::empty()));
            assert(in_box(args, none, 0, Seq::empty()));
            assert(guards_hold(m, args, none, Seq::empty()));
            assert(guards_hold(m, args, none, asked[f]->AllHold_guards));
            assert(in_box(args, none, asked[f]->AllHold_rank, asked[f]->AllHold_bounds));
            assert(eval_affine(m, args, none, sum) is Some && eval_affine(m, args, none, sum)->0
                >= 0);
            assert(sum_words(m, args, none, sum.words, 0) == Some(0int));
            assert(sum_terms(args, none, sum.linear.terms, 0) == Some(0int));
            assert(sum_terms(args, none, sum.linear.terms, 1) == eval_linear(
                args,
                none,
                Linear { constant: 0, ..sum.linear },
            ));
            assert(sum_strides(args, none, sum.linear.stride_terms, 0) == Some(0int));
            assert(var_val(args, pt, Var::Param(p)) == var_val(args, none, Var::Param(p)));
        },
    }
}

/// A sum that has a value has one for each of its words.
proof fn lemma_sum_has(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat, z: int)
    requires
        sum_words(m, args, pt, ws, n) is Some,
        0 <= z < n <= ws.len(),
    ensures
        word_value(m, args, pt, ws[z].1) is Some,
    decreases n,
{
    if z < n - 1 {
        lemma_sum_has(m, args, pt, ws, (n - 1) as nat, z);
    }
}

/// The unit's last event had what it asks, and kept its promises.
proof fn lemma_posts_hold(k: KernelContract, cx: CodecEnv, ev: UnitEvent)
    requires
        event_chain_ok(ev) && meets_frame(k, cx, ev) && all_int_pre(k, ev) && k.events.len() > 0,
    ensures
        ints_hold(k.events.last().int_post, exit(ev), ev.args) && ints_hold(
            k.events.last().int_pre,
            ev.events[k.events.len() - 1].m0,
            ev.args,
        ),
{
    reveal(meets_frame);
    let j = k.events.len() - 1;
    assert(event_ok(k.events[j], ev.args, ev.events[j]));
    assert(ints_hold(k.events[j].int_pre, ev.events[j].m0, ev.args));
}

/// A cell that starts at item `pt[0]`'s word is that word: where the word has a value, the cell has
/// its bytes.
proof fn lemma_word_cell(m: Mem, args: Args, pt: Point, q: Point, c: Cell, w: Word)
    requires
        pt.len() > 0 && q.len() > 0 && q[0] == pt[0],
        c.offset == (Affine { linear: by_item(word_width(w.kind) as int), words: Seq::empty() })
            && c.dtype.width == word_width(w.kind),
        w.buffer == c.buffer && w.index == by_item(1),
        word_value(m, args, q, w) is Some,
    ensures
        cell_value(m, args, pt, c) is Some,
{
    let by = word_width(w.kind) as int;
    lemma_by_item(args, q, 1);
    lemma_by_item(args, pt, by);
    assert(1 * q[0] == pt[0]);
    assert(word_addr(args, q, w) == Some(addr_plus(args.base[c.buffer], by * pt[0])));
    assert(sum_words(m, args, pt, c.offset.words, 0) == Some(0int));
    assert(eval_affine(m, args, pt, c.offset) == Some(by * pt[0]));
    assert(cell_addr(m, args, pt, c) == word_addr(args, q, w));
}

/// **The cell of a promised word has its bytes.**
proof fn lemma_cell_there(
    k: KernelContract,
    o: int,
    at: PromiseAt,
    m0: Mem,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        word_promised(k, o, at),
        ints_hold(k.events.last().int_pre, m0, args) && ints_hold(
            k.events.last().int_post,
            m,
            args,
        ),
        in_box(args, pt, k.outputs[o].view.rank, k.outputs[o].view.bounds),
    ensures
        cell_value(m, args, pt, k.outputs[o].view.cells[0]) is Some,
{
    reveal(word_promised);
    let (v, post) = (k.outputs[o].view, k.events.last().int_post);
    let (c, q) = (v.cells[0], seq![pt[0]]);
    let f = post[at.fact];
    let (bounds, sum) = (f->AllHold_bounds, f->AllHold_conclusion);
    assert(eval_linear(args, pt, v.bounds[0]) is Some);
    lemma_items_kept(k.events.last().int_pre, v.bounds[0], at, m0, args, pt);
    lemma_just(args, q, at.items);
    assert(in_box(args, q, 1, bounds));
    assert(holds(no_codecs(), m, args, IMap::empty(), f, IMap::empty()));
    assert(guards_hold(m, args, q, f->AllHold_guards));
    assert(eval_affine(m, args, q, sum) is Some);
    lemma_sum_has(m, args, q, sum.words, sum.words.len(), at.word);
    let w = sum.words[at.word].1;
    lemma_word_cell(m, args, pt, q, c, w);
}

/// So a point of the output reads as a number.
proof fn lemma_promised_output_is_number(
    cx: CodecEnv,
    k: KernelContract,
    o: int,
    m0: Mem,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        output_promised(cx, k, o),
        ints_hold(k.events.last().int_pre, m0, args) && ints_hold(
            k.events.last().int_post,
            m,
            args,
        ),
        in_box(args, pt, k.outputs[o].view.rank, k.outputs[o].view.bounds),
        eval_linear(args, pt, k.outputs[o].view.lane) is Some,
    ensures
        view_scalar(cx, m, args, k.outputs[o].view, pt) matches Some(Scalar::Finite(_)),
{
    reveal(output_promised);
    let at = choose|at: PromiseAt| #[trigger]
        word_promised(k, o, at) && forall|x: Args| #[trigger]
            word_view(cx, x, k.outputs[o].view, at.kind);
    lemma_cell_there(k, o, at, m0, m, args, pt);
    assert(k.outputs[o].view.cells.len() == 1) by {
        reveal(word_promised);
    }
    assert(word_view(cx, args, k.outputs[o].view, at.kind));
    lemma_word_is_number(cx, m, args, k.outputs[o].view, at.kind, pt);
}

/// A point of an output has a lane.
proof fn lemma_out_lane(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    o: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)) && chain_safe(k, ev) && words_stable(
            k,
            b,
            ev,
        ),
        0 <= o < k.outputs.len() && point_ok(exit(ev), ev.args, k.outputs[o].view, pt),
    ensures
        eval_linear(ev.args, pt, k.outputs[o].view.lane) is Some,
{
    lemma_out_stable(k, b, ev, o, pt);
    lemma_bok_out_defined(w, k, b, ev.args, names, entry(ev), o);
}

/// A computed output has room for as many elements of item `i` as the item's value has.
proof fn lemma_out_length(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    at: (int, int),
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= at.0 < k.outputs.len() && k.outputs[at.0].source is Body && 0 <= at.1 < item_count(
            m,
            args,
            k,
        ),
    ensures
        member_len_defined(args, k.outputs[at.0].view, at.1, 0),
        body_value_id(m, args, names, b, at.1, k.outputs[at.0].source->Body_0 as int) matches Some(
            id,
        ) && member_len(args, k.outputs[at.0].view, at.1, 0) == (w.operator_graph.lens)(id),
{
    let (o, i) = at;
    let ids = output_member_ids(m, args, names, k, b, o, i);
    assert(cover_outputs(w, k, b, args, names, m)) by {
        reveal(binding_ok_opaque);
        assert(coverage_ok(w, k, b, args, names, m));
    }
    assert(ids.len() == 1 && ids[0] == body_value_id(
        m,
        args,
        names,
        b,
        i,
        k.outputs[o].source->Body_0 as int,
    ));
    assert(member_len_defined(args, k.outputs[o].view, i, 0) && ids[0] is Some);
}

// ---------------------------------------------------------------- One word a value
/// An element of an output's box is below the bound of its item.
proof fn lemma_box_length(m: Mem, args: Args, v: View, pt: Point)
    requires
        point_ok(m, args, v, pt) && pt.len() >= 3 && pt[1] == 0,
        member_len_defined(args, v, pt[0], 0),
    ensures
        0 <= pt[2] < member_len(args, v, pt[0], 0),
{
    lemma_item_member_prefix(pt);
    lemma_linear_prefix(args, seq![pt[0], 0int], pt, v.bounds[2]);
    assert(eval_linear(args, pt, v.bounds[2]) is Some);
}

/// So it is one of the elements of the value that the item computes there.
proof fn lemma_point_length(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    o: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)) && 0 <= o < k.outputs.len()
            && k.outputs[o].source is Body,
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt) && pt.len() >= 3 && pt[1] == 0 && 0
            <= pt[0] < item_count(entry(ev), ev.args, k),
    ensures
        body_value_id(
            entry(ev),
            ev.args,
            names,
            b,
            pt[0],
            k.outputs[o].source->Body_0 as int,
        ) matches Some(id) && 0 <= pt[2] < (w.operator_graph.lens)(id),
{
    lemma_out_length(w, k, b, ev.args, names, entry(ev), (o, pt[0]));
    lemma_box_length(exit(ev), ev.args, k.outputs[o].view, pt);
}

/// The value of body node `bi` that output `o` names at `pt`, by the step of its item. Of the names
/// alone: no world and no contract.
proof fn lemma_value_by_step(ev: UnitEvent, names: Names, b: Binding, o: int, bi: int, pt: Point)
    requires
        b.outputs[o].node == b.body_nodes[bi],
        body_value_id(entry(ev), ev.args, names, b, pt[0], bi) matches Some(id) && target_id(
            exit(ev),
            ev.args,
            names,
            b.outputs[o],
            pt,
        ) == Some((id, pt[2])),
    ensures
        item_step(entry(ev), ev.args, names, b, pt[0]) matches Some(s) && {
            let id = ValueId { step: s, node: b.outputs[o].node };
            body_value_id(entry(ev), ev.args, names, b, pt[0], bi) == Some(id) && target_id(
                exit(ev),
                ev.args,
                names,
                b.outputs[o],
                pt,
            ) == Some((id, pt[2]))
        },
{
}

/// A place of a computed output: item `pt[0]`'s value at element `pt[2]`, which is one of the
/// value's.
proof fn lemma_body_point(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    o: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)) && chain_safe(k, ev) && words_stable(
            k,
            b,
            ev,
        ),
        0 <= o < k.outputs.len() && k.outputs[o].source is Body && point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ),
    ensures
        pt.len() >= 3 && 0 <= pt[0] < item_count(entry(ev), ev.args, k) && pt[1] == 0,
        eval_linear(ev.args, pt, k.outputs[o].view.lane) is Some,
        item_step(entry(ev), ev.args, names, b, pt[0]) matches Some(s) && target_id(
            exit(ev),
            ev.args,
            names,
            b.outputs[o],
            pt,
        ) == Some((ValueId { step: s, node: b.outputs[o].node }, pt[2])) && 0 <= pt[2] < (
        w.operator_graph.lens)(ValueId { step: s, node: b.outputs[o].node }),
{
    lemma_out_value(w, k, b, ev, names, o, pt);
    lemma_out_lane(w, k, b, ev, names, o, pt);
    lemma_point_length(w, k, b, ev, names, o, pt);
    lemma_value_by_step(ev, names, b, o, k.outputs[o].source->Body_0 as int, pt);
}

/// The number that stands at element `e` of item `i`.
spec fn number_at(cx: CodecEnv, ev: UnitEvent, v: View, i: int, e: int) -> real {
    view_scalar(cx, exit(ev), ev.args, v, seq![i, 0, e])->0->Finite_0
}

/// What a unit leaves of value `id` in the output `v`, which is named by `n`: at each place there
/// that is the value's, one element of `t`.
spec fn left_in(
    cx: CodecEnv,
    ev: UnitEvent,
    names: Names,
    v: View,
    n: TargetName,
    id: ValueId,
    t: Tensor,
) -> bool {
    forall|pt: Point|
        #![trigger point_ok(exit(ev), ev.args, v, pt)]
        point_ok(exit(ev), ev.args, v, pt) ==> (target_id(
            exit(ev),
            ev.args,
            names,
            n,
            pt,
        ) matches Some((x, e)) ==> x == id ==> 0 <= e < t.len() && view_scalar(
            cx,
            exit(ev),
            ev.args,
            v,
            pt,
        ) == Some(Scalar::Finite(t[e])))
}

/// Two items with one step are one item.
proof fn lemma_same_item(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    i: int,
    j: int,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        0 <= i < item_count(entry(ev), ev.args, k) && 0 <= j < item_count(entry(ev), ev.args, k),
        item_step(entry(ev), ev.args, names, b, i) == item_step(entry(ev), ev.args, names, b, j),
    ensures
        i == j,
{
    if i != j {
        lemma_bok_distinct(w, k, b, ev.args, names, entry(ev), i, j);
    }
}

/// A point of a promised output has three coordinates, and reads as a number.
proof fn lemma_point_number(cx: CodecEnv, k: KernelContract, ev: UnitEvent, o: int, pt: Point)
    requires
        output_promised(cx, k, o) && point_ok(exit(ev), ev.args, k.outputs[o].view, pt)
            && eval_linear(ev.args, pt, k.outputs[o].view.lane) is Some,
        ints_hold(k.events.last().int_pre, ev.events[k.events.len() - 1].m0, ev.args) && ints_hold(
            k.events.last().int_post,
            exit(ev),
            ev.args,
        ),
    ensures
        pt.len() == 3,
        view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) matches Some(Scalar::Finite(_)),
{
    assert(k.outputs[o].view.rank == 3) by {
        reveal(output_promised);
        reveal(word_promised);
    }
    lemma_promised_output_is_number(
        cx,
        k,
        o,
        ev.events[k.events.len() - 1].m0,
        exit(ev),
        ev.args,
        pt,
    );
}

/// That number is `number_at` of the point's item and element.
proof fn lemma_number_at(cx: CodecEnv, ev: UnitEvent, v: View, i: int, pt: Point)
    requires
        pt.len() == 3 && pt[0] == i && pt[1] == 0,
        view_scalar(cx, exit(ev), ev.args, v, pt) matches Some(Scalar::Finite(_)),
    ensures
        view_scalar(cx, exit(ev), ev.args, v, pt) == Some(
            Scalar::Finite(number_at(cx, ev, v, i, pt[2])),
        ),
{
    assert(pt =~= seq![i, 0, pt[2]]);
}

/// **One place of a promised output**, where a value of item `at.1` stands: its element is one of
/// the value's, and a number is there. Of the unit's events it asks only what the last one asked
/// and left.
proof fn lemma_left_at(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    at: (int, int),
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)) && chain_safe(k, ev) && words_stable(
            k,
            b,
            ev,
        ),
        0 <= at.0 < k.outputs.len() && k.outputs[at.0].source is Body && output_promised(
            w.codecs,
            k,
            at.0,
        ),
        k.events.len() > 0 && ints_hold(
            k.events.last().int_pre,
            ev.events[k.events.len() - 1].m0,
            ev.args,
        ) && ints_hold(k.events.last().int_post, exit(ev), ev.args),
        0 <= at.1 < item_count(entry(ev), ev.args, k) && item_step(
            entry(ev),
            ev.args,
            names,
            b,
            at.1,
        ) is Some,
        point_ok(exit(ev), ev.args, k.outputs[at.0].view, pt),
        target_id(exit(ev), ev.args, names, b.outputs[at.0], pt) matches Some((x, e)) && x == (
        ValueId {
            step: item_step(entry(ev), ev.args, names, b, at.1)->0,
            node: b.outputs[at.0].node,
        }),
    ensures
        ({
            let (v, id) = (
                k.outputs[at.0].view,
                ValueId {
                    step: item_step(entry(ev), ev.args, names, b, at.1)->0,
                    node: b.outputs[at.0].node,
                },
            );
            let e = (target_id(exit(ev), ev.args, names, b.outputs[at.0], pt)->0).1;
            0 <= e < (w.operator_graph.lens)(id) && view_scalar(w.codecs, exit(ev), ev.args, v, pt)
                == Some(Scalar::Finite(number_at(w.codecs, ev, v, at.1, e)))
        }),
{
    let (o, i) = at;
    lemma_body_point(w, k, b, ev, names, o, pt);
    lemma_same_item(w, k, b, ev, names, pt[0], i);
    lemma_point_number(w.codecs, k, ev, o, pt);
    lemma_number_at(w.codecs, ev, k.outputs[o].view, i, pt);
}

/// **A unit that promised output `o` leaves one word for each value that it computes there.**
proof fn lemma_output_left(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    o: int,
    i: int,
) -> (t: Tensor)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)) && event_chain_ok(ev) && words_stable(
            k,
            b,
            ev,
        ) && meets_frame(k, w.codecs, ev) && all_int_pre(k, ev),
        0 <= o < k.outputs.len() && k.outputs[o].source is Body && output_promised(w.codecs, k, o),
        0 <= i < item_count(entry(ev), ev.args, k) && item_step(
            entry(ev),
            ev.args,
            names,
            b,
            i,
        ) is Some,
    ensures
        ({
            let id = ValueId {
                step: item_step(entry(ev), ev.args, names, b, i)->0,
                node: b.outputs[o].node,
            };
            t.len() == (w.operator_graph.lens)(id) && left_in(
                w.codecs,
                ev,
                names,
                k.outputs[o].view,
                b.outputs[o],
                id,
                t,
            )
        }),
{
    let (cx, v) = (w.codecs, k.outputs[o].view);
    let id = ValueId {
        step: item_step(entry(ev), ev.args, names, b, i)->0,
        node: b.outputs[o].node,
    };
    let t = Seq::new((w.operator_graph.lens)(id), |e: int| number_at(cx, ev, v, i, e));
    assert(k.events.len() > 0 && v.rank == 3) by {
        reveal(output_promised);
        reveal(word_promised);
    }
    lemma_posts_hold(k, cx, ev);
    assert(chain_safe(k, ev)) by {
        reveal(meets_frame);
    }
    assert forall|pt: Point|
        #![trigger point_ok(exit(ev), ev.args, v, pt)]
        point_ok(exit(ev), ev.args, v, pt) implies (target_id(
        exit(ev),
        ev.args,
        names,
        b.outputs[o],
        pt,
    ) matches Some((x, e)) ==> x == id ==> 0 <= e < t.len() && view_scalar(
        cx,
        exit(ev),
        ev.args,
        v,
        pt,
    ) == Some(Scalar::Finite(t[e]))) by {
        if target_id(exit(ev), ev.args, names, b.outputs[o], pt) matches Some((x, e)) && x == id {
            lemma_left_at(w, k, b, ev, names, (o, i), pt);
        }
    }
    t
}

/// The item of a value that a unit computed.
proof fn lemma_made_item(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    id: ValueId,
) -> (i: int)
    requires
        defines(k, b, ev, names, id),
    ensures
        k.body.len() > 0 && 0 <= i < item_count(entry(ev), ev.args, k) && item_step(
            entry(ev),
            ev.args,
            names,
            b,
            i,
        ) == Some(id.step),
{
    let ib = choose|ib: (int, int)|
        0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
            && #[trigger] body_value_id(entry(ev), ev.args, names, b, ib.0, ib.1) == Some(id);
    ib.0
}

/// What is known of the unit that computed a value, and the value's item.
proof fn lemma_maker_known(pe: SemanticsEnv, sn: ReadRun, k: int, u: int, id: ValueId) -> (i: int)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r) && computed_by(sn.d, sn.r, id, k, u),
    ensures
        ({
            let (w, st) = (evaluation_context_of(sn.sem, sn.d, sn.r), sn.r.invocations[k]);
            let (c, b, ev) = (
                contract_of(sn.d, st.plan, u),
                plan_unit(sn.d, st.plan, u).binding,
                st.units[u],
            );
            &&& st.plan < sn.d.plans.len() && 0 <= u < sn.d.plans[st.plan as int].units.len()
            &&& w.codecs == sn.sem.codecs && w.operator_graph == optimized_graph(sn.d)
            &&& binding_ok_opaque(w, c, b, ev.args, st.names, entry(ev)) && event_chain_ok(ev)
                && words_stable(c, b, ev) && meets_frame(c, w.codecs, ev) && all_int_pre(c, ev)
            &&& c.body.len() > 0 && 0 <= i < item_count(entry(ev), ev.args, c) && item_step(
                entry(ev),
                ev.args,
                st.names,
                b,
                i,
            ) == Some(id.step)
        }),
{
    let (w, st) = (evaluation_context_of(sn.sem, sn.d, sn.r), sn.r.invocations[k]);
    let (c, b, ev) = (
        contract_of(sn.d, st.plan, u),
        plan_unit(sn.d, st.plan, u).binding,
        st.units[u],
    );
    assert(0 <= k < sn.r.invocations.len() && 0 <= u < st.units.len() && defines(
        c,
        b,
        ev,
        st.names,
        id,
    )) by {
        reveal(computed_by);
    }
    lemma_invocation_known(pe, sn.sem, sn.d, sn.r, k as nat);
    lemma_unit_known(pe, sn, k, u);
    lemma_world_fields(sn.sem, sn.d, sn.r);
    assert(binding_ok_opaque(w, c, b, ev.args, st.names, entry(ev))) by {
        reveal(binding_ok_opaque);
    }
    lemma_made_item(c, b, ev, st.names, id)
}

/// **`sources_left`, from the plans**: each unit that computes a fed output has promised a number
/// for it, and none that computes copies one.
pub proof fn lemma_sources_left(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, a: TokenSources)
    requires
        serve_premises(pe, sem, d, r),
        sources_promised(sem.codecs, d, a) && sources_apart(d, a),
    ensures
        sources_left(sem.codecs, d, r, a),
{
    let sn = ReadRun { sem, d, r, a, rd: Seq::empty() };
    let cx = sem.codecs;
    assert forall|id: ValueId, k: int, u: int| #[trigger]
        computed_by(d, r, id, k, u) && is_source(a, id.node) implies exists|t: Tensor| #[trigger]
        left_word(cx, d, r.invocations[k], u, id, t) by {
        let (w, st) = (evaluation_context_of(sem, d, r), r.invocations[k]);
        let (c, b, ev) = (
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
        );
        let i = lemma_maker_known(pe, sn, k, u, id);
        if exists|o: int| 0 <= o < c.outputs.len() && (#[trigger] b.outputs[o]).node == id.node {
            let o = choose|o: int|
                0 <= o < c.outputs.len() && (#[trigger] b.outputs[o]).node == id.node;
            assert(c.outputs[o] == contract_of(d, st.plan, u).outputs[o]);
            assert(output_promised(cx, c, o) && node_once(c, b, o)) by {
                reveal(sources_promised);
            }
            assert(c.outputs[o].source is Body) by {
                reveal(sources_apart);
            }
            let t = lemma_output_left(w, c, b, ev, st.names, o, i);
            assert(left_word(cx, d, st, u, id, t)) by {
                reveal(left_word);
                reveal(node_once);
            }
        } else {
            let t = Seq::new((optimized_graph(d).lens)(id), |e: int| 0real);
            assert(left_word(cx, d, st, u, id, t)) by {
                reveal(left_word);
            }
        }
    }
    reveal(sources_left);
}

} // verus!
