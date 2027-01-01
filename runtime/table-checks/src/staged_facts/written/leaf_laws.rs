//! **The laws of a client leaf** ([`leaf_laws`], [`leaf_laws_if`]): in every row in use an element
//! lies in the range that was checked when the value was admitted, such as a token below the
//! vocabulary size or a setting between the numbers that sampling takes. For a batch token that the
//! GPU feeds the row holds only a filler, so there the laws speak of the other rows alone.
use super::super::record_params::ParamNames;
use super::super::record_writer::{FeedWritePlan, LeafWriteSpec};
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::tokens_before,
    record_feed::{feed_say, feeding_step_of},
    record_picks::{output_count_before, gives, lemma_nth_output, output_step},
};
#[cfg(verus_keep_ghost)]
use super::{
    guarded::guarded_holds,
    cell_laws::counted,
    feed::feed_words,
    feed_laws::{feed_has_word, lemma_feed_tokens},
    laws::{law_holds, place_fits, place_word, sum_value},
    leaf::{leaf_output, item_holds, items_used, leaf_word, leaf_written},
    word_laws::{keeps, lemma_each, lemma_word_law, lemma_under, word_keeps, word_keeps_if},
};
use super::guarded::GuardedLaw;
use super::laws::{IndexedLaw, WordPlace, IndexSum};
use super::word_laws::{each, least, line_of, live_of_class, most, guarded_word_law, WordBound};
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use crate::frame_names::{batch_steps, lemma_batch_len};
use coral_plan_ir::data::kind_width;
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    lemma_mul_strict_inequality_converse,
};
use vstd::prelude::*;

verus! {

/// What verified startup knows of a leaf.
#[derive(Clone, Copy)]
pub struct LeafPlan<'a> {
    /// How it is written.
    pub s: &'a LeafWriteSpec,
    /// Which parameter is which count.
    pub names: ParamNames,
    /// How many parameters the plan has.
    pub params: usize,
    /// The plan's feed table, for the leaf whose value the GPU may feed; none for every other leaf.
    pub feed: Option<FeedWritePlan>,
}

/// Element `elem` of the leaf's value is one of `lo ..= hi`. The checks at admission keep a
/// request's values so.
#[derive(Clone, Copy)]
pub struct ElemBound {
    /// The element.
    pub elem: usize,
    /// The least value.
    pub lo: i64,
    /// The greatest value.
    pub hi: i64,
}

/// What a record gives the leaf: the batch, the values of its steps, for each batch token the step
/// whose output it takes on the GPU, and the steps whose outputs the GPU has.
pub ghost struct LeafGiven {
    /// The batch.
    pub batch: Batch,
    /// The values.
    pub env: Env,
    /// For each batch token, the step whose output it takes on the GPU.
    pub ups: Seq<Option<usize>>,
    /// The steps whose outputs the GPU has.
    pub prev: Seq<usize>,
}

/// Step `st`'s value has the element in its range.
// verus-lint: allow(no-new-open-spec): the term that `values_in` is matched on
pub open spec fn elem_in(env: Env, st: StepId, node: GraphNodeId, x: ElemBound) -> bool {
    x.lo as real <= env[ValueId { step: st, node }]->Ok_0[x.elem as int] <= x.hi as real
}

/// The value of output `at.1` of batched request `at.0` has the element in its range.
// verus-lint: allow(no-new-open-spec): `elem_in` at an output's step, the term that `values_in` is matched on
pub open spec fn output_in(s: LeafWriteSpec, g: LeafGiven, x: ElemBound, at: (int, int)) -> bool {
    elem_in(g.env, output_step(g.batch, at.0, at.1), s.node.den(), x)
}

/// The GPU feeds batch token `r` this leaf's value.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn fed(k: LeafPlan, g: LeafGiven, r: int) -> bool {
    k.feed is Some && !k.s.picked_only && feeding_step_of(g.ups, r) is Some
}

/// **The element lies in its range at each step whose value the leaf has**, except for those that
/// the GPU feeds.
#[verifier::opaque]
pub open spec fn values_in(k: LeafPlan, g: LeafGiven, x: ElemBound) -> bool {
    let steps = batch_steps(g.batch.den(), g.batch.requests@.len() as int);
    if k.s.picked_only {
        forall|i: int, j: int| gives(g.batch, i, j) ==> #[trigger] output_in(*k.s, g, x, (i, j))
    } else {
        forall|r: int|
            0 <= r < steps.len() && !fed(k, g, r) ==> #[trigger] elem_in(
                g.env,
                steps[r],
                k.s.node.den(),
                x,
            )
    }
}

/// **What a record wrote for the leaf**, with the ranges that its values lie in, under parameters
/// that count the batch.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn values_known(
    k: LeafPlan,
    x: ElemBound,
    b: Seq<u8>,
    params: Seq<i64>,
    g: LeafGiven,
) -> bool {
    &&& leaf_written(b, *k.s, g.batch, g.env) && values_in(k, g, x)
    &&& counted(params, k.names, g.batch) && params.len() == k.params
    &&& k.feed matches Some(w) ==> feed_say(feed_words(b, w), g.ups, g.prev) && tokens_before(
        g.batch,
        g.batch.requests@.len() as int,
    ) <= w.tokens
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn leaf_law(k: LeafPlan, x: ElemBound, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, g: LeafGiven| #[trigger]
        values_known(k, x, b, params, g) ==> law_holds(b, params, l)
}

/// The guarded law `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn leaf_law_if(k: LeafPlan, x: ElemBound, l: GuardedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, g: LeafGiven| #[trigger]
        values_known(k, x, b, params, g) ==> guarded_holds(b, params, l)
}

// ---------------------------------------------------------------- Where an element lies
/// `p` at row `r` is element `e` of the leaf's row `r`.
#[verifier::opaque]
pub open spec fn place_is(p: WordPlace, s: LeafWriteSpec, e: usize) -> bool {
    &&& p.from == s.span_start && p.kind == s.kind && p.at.c == e && p.at.by is None && e
        < s.elem_count
    &&& s.elem_stride == word_width(s.kind.den()) && 0 < s.elem_stride && 0 <= p.at.d && p.at.d
        * s.elem_stride == s.row_stride
    &&& s.span_end - s.span_start < (p.room + 1) * s.elem_stride
}

/// The place of element `e`; `None` for a leaf whose rows do not begin a whole number of words
/// apart, or that has no such element.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub(super) fn leaf_place(s: &LeafWriteSpec, e: usize) -> (r: Option<WordPlace>)
    ensures
        r matches Some(p) ==> place_is(p, *s, e),
{
    let w = s.elem_stride;
    if w == 0 || w as u64 != kind_width(&s.kind) || e >= s.elem_count || e > i64::MAX as usize
        || s.span_end < s.span_start {
        return None;
    }
    let (d, room) = (s.row_stride / w, (s.span_end - s.span_start) / w);
    if s.row_stride % w != 0 || d > i64::MAX as usize || room > u32::MAX as usize {
        return None;
    }
    proof {
        reveal(place_is);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(s.row_stride as int, w as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(s.span_end - s.span_start, w as int);
        vstd::arithmetic::div_mod::lemma_mod_bound(s.span_end - s.span_start, w as int);
        lemma_mul_is_commutative(d as int, w as int);
        lemma_mul_is_commutative(room + 1, w as int);
        lemma_mul_is_distributive_add(w as int, room as int, 1);
        lemma_mul_basics(w as int);
    }
    Some(
        WordPlace {
            from: s.span_start,
            kind: s.kind,
            room: room as u32,
            at: IndexSum { c: e as i64, d: d as i64, by: None },
        },
    )
}

/// The place `p` holds element `e` of row `r`, for each row that ends inside the leaf.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_leaf_place(
    b: Seq<u8>,
    params: Seq<i64>,
    p: WordPlace,
    s: LeafWriteSpec,
    e: usize,
    r: int,
)
    requires
        place_is(p, s, e) && 0 <= r,
        s.span_start + r * s.row_stride + s.elem_count * s.elem_stride <= s.span_end,
    ensures
        place_fits(params, p, r) && place_word(b, params, p, r) == leaf_word(b, s, r, e as int),
{
    reveal(place_is);
    reveal(leaf_word);
    reveal(coral_plan_input_tables::column::word_of);
    reveal(coral_plan_input_tables::column::step_of);
    let (w, k, n) = (s.elem_stride as int, p.at.d as int, s.elem_count as int);
    let i = e + k * r;
    lemma_mul_nonnegative(k, r);
    lemma_mul_basics(w);
    // i * w is e * w + r * (k * w), and one word more ends inside the row.
    lemma_mul_is_distributive_add_other_way(w, e as int, k * r);
    lemma_mul_is_commutative(k, r);
    lemma_mul_is_associative(r, k, w);
    lemma_mul_is_distributive_add_other_way(w, i, 1);
    lemma_mul_is_distributive_add_other_way(w, e as int, 1);
    lemma_mul_inequality(e + 1, n, w);
    lemma_mul_strict_inequality_converse(i + 1, p.room + 1, w);
}

// ---------------------------------------------------------------- What a row has
/// Row `r` holds a step's whole value, and unless the GPU feeds it the element lies in its range.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_leaf_value(
    k: LeafPlan,
    x: ElemBound,
    b: Seq<u8>,
    params: Seq<i64>,
    g: LeafGiven,
    r: int,
)
    requires
        values_known(k, x, b, params, g) && x.elem < k.s.elem_count,
        0 <= r < items_used(*k.s, g.batch),
    ensures
        k.s.span_start + r * k.s.row_stride + k.s.elem_count * k.s.elem_stride <= k.s.span_end,
        !fed(k, g, r) ==> x.lo <= leaf_word(b, *k.s, r, x.elem as int) <= x.hi,
{
    reveal(values_known);
    reveal(leaf_written);
    reveal(values_in);
    let steps = batch_steps(g.batch.den(), g.batch.requests@.len() as int);
    let st = if k.s.picked_only {
        let at = lemma_nth_output(g.batch, r, g.batch.requests@.len() as int);
        assert(leaf_output(b, *k.s, g.batch, at, g.env));
        assert(output_in(*k.s, g, x, at));
        output_step(g.batch, at.0, at.1)
    } else {
        assert(item_holds(b, *k.s, r, steps[r], g.env));
        assert(!fed(k, g, r) ==> elem_in(g.env, steps[r], k.s.node.den(), x));
        steps[r]
    };
    assert(item_holds(b, *k.s, r, st, g.env));
    reveal(item_holds);
    assert(leaf_word(b, *k.s, r, x.elem as int) as real == g.env[ValueId {
        step: st,
        node: k.s.node.den(),
    }]->Ok_0[x.elem as int]);
}

/// The parameter that counts the leaf's rows.
pub(super) fn items_param(k: &LeafPlan) -> (p: u64)
    ensures
        p == items_param_said(*k),
{
    if k.s.picked_only {
        k.names.picks
    } else {
        k.names.steps
    }
}

/// The parameter that counts the leaf's rows, for statements.
// verus-lint: allow(no-new-open-spec): a choice between two names
pub open spec fn items_param_said(k: LeafPlan) -> u64 {
    if k.s.picked_only {
        k.names.picks
    } else {
        k.names.steps
    }
}

/// The parameter `items_param_said` has the number of the leaf's rows in use.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_items_param(
    k: LeafPlan,
    x: ElemBound,
    b: Seq<u8>,
    params: Seq<i64>,
    g: LeafGiven,
)
    requires
        values_known(k, x, b, params, g) && items_param_said(k) < k.params,
    ensures
        params.len() == k.params && params[items_param_said(k) as int] == items_used(*k.s, g.batch),
        k.feed matches Some(w) ==> feed_say(feed_words(b, w), g.ups, g.prev) && (!k.s.picked_only
            ==> items_used(*k.s, g.batch) <= w.tokens),
{
    reveal(values_known);
    reveal(counted);
    g.batch.lemma_batch();
    lemma_batch_len(g.batch.den(), g.batch.requests@.len() as int);
}

// ---------------------------------------------------------------- The laws
/// The law that the leaf's rows in use keep the bound `side`, which every number of the range
/// keeps.
fn plain_law(k: &LeafPlan, x: ElemBound, p: WordPlace, side: WordBound) -> (l: IndexedLaw)
    requires
        place_is(p, *k.s, x.elem) && items_param_said(*k) < k.params && (k.feed is None
            || k.s.picked_only),
        side.sum.d == 0 && side.sum.by is None,
        forall|params: Seq<i64>, v: int| x.lo <= v <= x.hi ==> #[trigger] keeps(params, side, v),
    ensures
        leaf_law(*k, x, l),
{
    let l = IndexedLaw { count: live_of_class(items_param(k)), line: line_of(p, side) };
    proof {
        reveal(leaf_law);
        assert(x.elem < k.s.elem_count) by {
            reveal(place_is);
        }
        assert forall|b: Seq<u8>, params: Seq<i64>, g: LeafGiven| #[trigger]
            values_known(*k, x, b, params, g) implies law_holds(b, params, l) by {
            lemma_items_param(*k, x, b, params, g);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] word_keeps(
                b,
                params,
                (p, side),
                d,
            ) by {
                lemma_leaf_value(*k, x, b, params, g, d);
                lemma_leaf_place(b, params, p, *k.s, x.elem, d);
            }
            lemma_word_law(b, params, l, (p, side));
        }
    }
    l
}

/// The law that the rows that the GPU does not feed, those where `has` is not above 0, keep the
/// bound `side`.
fn unfed_law(k: &LeafPlan, x: ElemBound, p: WordPlace, side: WordBound, w: &FeedWritePlan) -> (l:
    GuardedLaw)
    requires
        place_is(p, *k.s, x.elem) && items_param_said(*k) < k.params && k.feed == Some(*w)
            && !k.s.picked_only,
        side.sum.d == 0 && side.sum.by is None,
        forall|params: Seq<i64>, v: int| x.lo <= v <= x.hi ==> #[trigger] keeps(params, side, v),
    ensures
        leaf_law_if(*k, x, l),
{
    let (q, off) = (each(w.has_at, WordKindData::I32, w.tokens), most(0));
    let counts = live_of_class(items_param(k));
    let l = guarded_word_law(counts, (q, off), (p, side));
    proof {
        reveal(leaf_law_if);
        assert(x.elem < k.s.elem_count) by {
            reveal(place_is);
        }
        assert forall|b: Seq<u8>, params: Seq<i64>, g: LeafGiven| #[trigger]
            values_known(*k, x, b, params, g) implies guarded_holds(b, params, l) by {
            lemma_items_param(*k, x, b, params, g);
            assert forall|d: int|
                0 <= d < sum_value(counts, params, 0) implies #[trigger] word_keeps_if(
                b,
                params,
                (q, off),
                (p, side),
                d,
            ) by {
                lemma_each(b, params, q, d);
                lemma_feed_tokens(b, *w, g.ups, g.prev, d);
                lemma_leaf_value(*k, x, b, params, g, d);
                lemma_leaf_place(b, params, p, *k.s, x.elem, d);
            }
            lemma_under(b, params, l, counts, (q, off), (p, side));
        }
    }
    l
}

/// **The laws of element `x.elem`** in a leaf that the GPU never feeds: not below the range, and
/// not above it. None for a leaf whose rows no parameter counts.
pub fn leaf_laws(k: &LeafPlan, x: ElemBound) -> (r: Vec<IndexedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] leaf_law(*k, x, r@[i]),
{
    let mut laws: Vec<IndexedLaw> = Vec::new();
    if items_param(k) >= k.params as u64 || (k.feed.is_some() && !k.s.picked_only) {
        return laws;
    }
    let Some(p) = leaf_place(k.s, x.elem) else { return laws };
    laws.push(plain_law(k, x, p, most(x.hi)));
    if let Some(low) = least(x.lo) {
        laws.push(plain_law(k, x, p, low));
    }
    laws
}

/// **The laws of element `x.elem`** in a leaf that the GPU may feed, each guarded by the feed
/// table's word that says that the row is not fed.
pub fn leaf_laws_if(k: &LeafPlan, x: ElemBound) -> (r: Vec<GuardedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] leaf_law_if(*k, x, r@[i]),
{
    let mut laws: Vec<GuardedLaw> = Vec::new();
    let Some(w) = &k.feed else { return laws };
    if items_param(k) >= k.params as u64 || k.s.picked_only {
        return laws;
    }
    let Some(p) = leaf_place(k.s, x.elem) else { return laws };
    laws.push(unfed_law(k, x, p, most(x.hi), w));
    if let Some(low) = least(x.lo) {
        laws.push(unfed_law(k, x, p, low, w));
    }
    laws
}

} // verus!
