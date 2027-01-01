//! **All laws of one plan, and all that a step gives for them** ([`plan_laws`], `asks_met`).
//!
//! The facts of a plan's uploads limit the batch: how many steps a batched request may run, how
//! long a request may be, between which numbers a token or a setting lies. These numbers are only
//! in the plan, so verified startup reads them there ([`read_plan_asks`]): it builds a law with a
//! number that every fact satisfies, and takes the least number that the facts of that form have.
//! No proof depends on a good choice: a number that is too high leaves the fact without a law,
//! which refuses the plan, and one that is too low asks more of the batch.
use super::super::elems::FEW;
use super::super::record_check::InvocationPlaces;
use super::super::record_params::ParamNames;
use super::super::record_uploads::BlockUploads;
use super::super::record_write_states::StateWritePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_write_states::one_table;
#[cfg(verus_keep_ghost)]
use super::super::record_states::{starts_say, units_say, SpecUnitWords};
use super::super::record_writer::{CellsWritePlan, PlanBlockWriter};
use super::apart_laws::ApartLaw;
use super::beside_laws::{alone_laws, beside_laws, BesidePlan};
use super::cell_laws::{
    cell_laws, cell_most_law, cell_once, one_law, request_law, starts_law, CellPlan, RequestLaw,
};
use super::const_laws::const_laws;
use super::feed_laws::{feed_laws, feed_laws_if, FeedPlan};
use super::guarded::{is_guarded, GuardedLaw};
use super::laws::{is_fact, IndexedWordSum, DistinctLaw, IndexedLaw, IndexSum};
use super::list_laws::{list_laws, StartsAt};
use super::many::ManyPlan;
use super::many_laws::{law_of_pieces, many_aparts, many_guarded, many_pairs};
use super::count_laws::count_laws;
#[cfg(verus_keep_ghost)]
use super::count_laws::{count_holds, count_law, lemma_count_law, CountLaw};
use super::pairs_laws::GuardedDistinctLaw;
use super::start_laws::{start_law, start_laws, StartLaw, StartsPlan};
use super::leaf_laws::{leaf_laws, leaf_laws_if, ElemBound, LeafPlan};
use super::leaf_rest::class_laws;
#[cfg(verus_keep_ghost)]
use super::{
    leaf_rest::{class_law, leaf_rest},
    plan::rest_written,
};
use super::pick_laws::{pick_laws, pick_once, PickPlan};
use super::state_laws::{had_law, state_aparts, state_laws, state_once, still_law, StatePlan};
use super::place_laws::{place_laws, PlacePlan};
#[cfg(verus_keep_ghost)]
use super::place_laws::{place_known, place_law, places_in};
use super::super::record_window::WindowWritePlan;
use super::uploads::Laws;
use super::recurrent_store_laws::{way_aparts, way_fits, way_guarded, way_lines, way_pairs};
use super::ways::IntermediateStatePlan;
use super::window_laws::{
    listed_law, low_law, request_window_law, window_laws, WindowPlan, WindowRequestLaw,
};
#[cfg(verus_keep_ghost)]
use super::window_laws::{plan_ok, window_given, window_known, window_law};
#[cfg(verus_keep_ghost)]
use super::plan::{beside_there, window_there};
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{tokens_before, words_say},
    record_uploads::uploads_ordered,
};
#[cfg(verus_keep_ghost)]
use super::{
    cell_laws::{cell_law, cell_once_law, cells_given, cells_known, counted},
    apart_laws::apart_holds,
    beside::beside_written,
    beside_laws::{beside_known, beside_law, beside_line},
    const_laws::{consts_law_of, consts_written},
    feed_laws::{feed_known, feed_law, feed_law_if},
    guarded::guarded_holds,
    laws::{law_holds, line_fits, line_true, once_holds},
    list_laws::{gives, gives_guarded, laws_of, left, starts_words},
    start_laws::{requests_run, requests_short, start_law_of, starts_known},
    leaf_laws::{leaf_law, leaf_law_if, values_in, values_known, LeafGiven},
    pick_laws::{pick_law, pick_once_law, picks_known},
    plan::{block_written, batch_fits, store_written, values_written, StepGives},
    many::{lemma_many_words, many_given, many_known},
    many_laws::{many_apart, many_law_if, many_pair},
    pairs_laws::pairs_hold,
    state_laws::{
        lemma_units_words, state_apart_of, state_law_of, state_once_of, units_given, units_known,
        state_words_known,
    },
    states::{lemma_rows_said, own_state_written, states_written, store_words_of},
    uploads::laws_hold,
    recurrent_store_laws::{way_apart, way_law_if, way_line, way_pair},
    ways::{way_given, way_known, way_ok},
};
use coral_plan_ir::data::AssertData;
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
#[cfg(verus_keep_ghost)]
use super::super::record_feed::FeedGiven;
use vstd::prelude::*;

mod asks;
use asks::asked;
pub use asks::read_plan_asks;

verus! {

/// The range that an element of a leaf's value has to lie in.
#[derive(Clone, Copy)]
pub struct ValueAsk {
    /// The leaf, by its place in the writer's list.
    pub leaf: usize,
    /// Batch tokens that the GPU feeds are not asked: the host has only a filler for them.
    pub fed: bool,
    /// The element and its range.
    pub at: ElemBound,
}

/// **What a plan's facts ask of a batch.**
pub struct PlanAsks {
    /// Which parameter is which count.
    pub names: ParamNames,
    /// How many parameters the plan has.
    pub params: usize,
    /// For each store of pages.
    pub cells: Vec<CellPlan>,
    /// The pick table.
    pub picks: Option<PickPlan>,
    /// The feed table.
    pub feed: Option<FeedPlan>,
    /// The ranges of the values.
    pub values: Vec<ValueAsk>,
    /// The stores of units in which a batched request keeps one unit for each record.
    pub units: Vec<UnitAsk>,
    /// The stores of units in which a batched request keeps one unit after each step.
    pub many: Vec<ManyAsk>,
    /// The stores of units in which a batched request may leave a mid-prompt state besides its last
    /// one.
    pub ways: Vec<IntermediateStateAsk>,
    /// Each batched request has to run a step. A store of states with a table of starts of its own
    /// may ask this.
    pub all_run: bool,
    /// The most steps that a batched request may run, if a store that keeps a unit after each step
    /// limits it.
    pub short: Option<u32>,
    /// The stores of pages that are read through a window.
    pub windows: Vec<WindowAsk>,
    /// The leaves whose values are the steps' positions, by the rule's promise
    /// (`StepRule::is_place`).
    pub tied: Vec<NodeIx>,
    /// For which of these leaves the facts compare the position with a store's lengths and starts.
    pub places: Vec<PlaceAsk>,
}

/// The facts ask that each row of a leaf is the position that the starts and lengths of a store of
/// pages give its step.
#[derive(Clone, Copy)]
pub struct PlaceAsk {
    /// The leaf, by its place in the writer's list.
    pub leaf: usize,
    /// The store.
    pub store: usize,
}

/// What the plan's facts ask of one store that is read through a window.
#[derive(Clone, Copy)]
pub struct WindowAsk {
    /// The store's two additional tables, by their place in the writer's list.
    pub at: usize,
    /// What verified startup knows of it.
    pub of: WindowPlan,
}

/// What the plan's facts ask of one store of units.
#[derive(Clone, Copy)]
pub struct UnitAsk {
    /// The store, by its place in the writer's list.
    pub at: usize,
    /// What verified startup knows of it.
    pub of: StatePlan,
}

/// What the plan's facts ask of one store of units in which a batched request keeps one after each
/// step.
#[derive(Clone, Copy)]
pub struct ManyAsk {
    /// The store, by its place in the writer's list.
    pub at: usize,
    /// What verified startup knows of it.
    pub of: ManyPlan,
}

/// What the plan's facts ask of one store of units in which a batched request may leave a
/// mid-prompt state.
#[derive(Clone, Copy)]
pub struct IntermediateStateAsk {
    /// The store, by its place in the writer's list.
    pub at: usize,
    /// What verified startup knows of it.
    pub of: IntermediateStatePlan,
}

/// The asks are about the tables that this writer writes.
#[verifier::opaque]
pub open spec fn asks_fit(k: PlanAsks, w: PlanBlockWriter) -> bool {
    &&& k.cells@.len() == w.cells_plans@.len()
    &&& forall|e: int| 0 <= e < k.cells@.len() ==> (#[trigger] k.cells@[e]).w == w.cells_plans@[e]
    &&& k.picks matches Some(p) ==> w.picks_plan == Some(p.w) && p.names == k.names && p.params
        == k.params
    &&& k.feed matches Some(f) ==> w.feed_plan == Some(f.w) && f.names == k.names && f.params
        == k.params
    &&& forall|i: int|
        0 <= i < k.values@.len() ==> (#[trigger] k.values@[i]).leaf < w.leaves_plan@.len()
    &&& forall|i: int|
        0 <= i < k.units@.len() ==> (#[trigger] k.units@[i]).at < w.states_plan@.len()
            && k.units@[i].of.w == w.states_plan@[k.units@[i].at as int]
    &&& forall|i: int| 0 <= i < k.windows@.len() ==> #[trigger] window_fits(k, w, i)
    &&& forall|i: int| 0 <= i < k.many@.len() ==> #[trigger] many_fits(k, w, i)
    &&& forall|i: int| 0 <= i < k.ways@.len() ==> #[trigger] way_asked(w, k.ways@[i])
    &&& forall|i: int| 0 <= i < k.places@.len() ==> #[trigger] place_asked(k, w, i)
}

/// Ask `i` is about a store of pages and a leaf of the writer that has a row for each batch token
/// and holds positions by the rule's promise.
// verus-lint: allow(no-new-open-spec): the term that `asks_fit` is matched on
pub open spec fn place_asked(k: PlanAsks, w: PlanBlockWriter, i: int) -> bool {
    let x = k.places@[i];
    &&& x.leaf < w.leaves_plan@.len() && x.store < k.cells@.len()
        && !w.leaves_plan@[x.leaf as int].picked_only
    &&& w.leaves_plan@[x.leaf as int].node.sub == 0 && k.tied@.contains(
        w.leaves_plan@[x.leaf as int].node.base,
    )
}

/// The leaf and the store of an ask, in the form that their laws use.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn place_plan<'a>(k: PlanAsks, w: &'a PlanBlockWriter, x: PlaceAsk) -> PlacePlan<'a> {
    PlacePlan { s: &w.leaves_plan@[x.leaf as int], k: k.cells@[x.store as int] }
}

/// The store is one of the writer's, and its starts are the store's own. The engine does not write
/// the list by which a kernel finds the units, so nothing is said of it here.
// verus-lint: allow(no-new-open-spec): the term that `asks_fit` is matched on
pub open spec fn way_asked(w: PlanBlockWriter, x: IntermediateStateAsk) -> bool {
    &&& x.at < w.states_plan@.len() && x.of.of.w == w.states_plan@[x.at as int] && states_start(
        w.states_plan@[x.at as int],
        x.of.starts,
    )
    &&& way_ok(x.of)
}

/// Store `i` of those that keep a unit after each step is one of the writer's, and its starts are
/// the store's own.
// verus-lint: allow(no-new-open-spec): the term that `asks_fit` is matched on
pub open spec fn many_fits(k: PlanAsks, w: PlanBlockWriter, i: int) -> bool {
    let x = k.many@[i];
    x.at < w.states_plan@.len() && x.of.of.w == w.states_plan@[x.at as int] && states_start(
        w.states_plan@[x.at as int],
        x.of.starts,
    )
}

/// Window `i` is one of the writer's, for a store of pages that is also in `cells`.
// verus-lint: allow(no-new-open-spec): the term that `asks_fit` is matched on
pub open spec fn window_fits(k: PlanAsks, w: PlanBlockWriter, i: int) -> bool {
    let (x, p) = (k.windows@[i], k.windows@[i].of);
    &&& x.at < w.windows_plan@.len() && p.w == w.windows_plan@[x.at as int] && plan_ok(p)
    &&& p.w.store < k.cells@.len() && p.k == k.cells@[p.w.store as int]
}

/// If store of units `i` has one table for the unit that a batched request reads and the one that
/// it writes, the asks say that the two are one.
spec fn unchanged_units_asked(k: PlanAsks, w: PlanBlockWriter, i: int) -> bool {
    one_table(w.states_plan@[i]) ==> exists|j: int|
        0 <= j < k.units@.len() && #[trigger] k.units@[j].at == i && k.units@[j].of.still
}

/// `unchanged_units_asked` holds for every store of units.
#[verifier::opaque]
pub closed spec fn stills_asked(k: PlanAsks, w: PlanBlockWriter) -> bool {
    forall|i: int| 0 <= i < w.states_plan@.len() ==> #[trigger] unchanged_units_asked(k, w, i)
}

/// `stills_asked`, decided. `Err`: a store for which the asks do not say it.
pub fn check_stills(k: &PlanAsks, w: &PlanBlockWriter) -> (r: Result<(), usize>)
    ensures
        r is Ok ==> stills_asked(*k, *w),
{
    let mut i: usize = 0;
    while i < w.states_plan.len()
        invariant
            i <= w.states_plan@.len() && forall|x: int|
                0 <= x < i ==> #[trigger] unchanged_units_asked(*k, *w, x),
        decreases w.states_plan@.len() - i,
    {
        let mut j: usize = 0;
        while j < k.units.len() && !(k.units[j].at == i && k.units[j].of.still)
            invariant
                j <= k.units@.len(),
            decreases k.units@.len() - j,
        {
            j += 1;
        }
        if w.states_plan[i].in_one_table() && j == k.units.len() {
            return Err(i);
        }
        assert(unchanged_units_asked(*k, *w, i as int)) by {
            if j < k.units@.len() {
                assert(k.units@[j as int].at == i);
            }
        }
        i += 1;
    }
    proof {
        reveal(stills_asked);
    }
    Ok(())
}

/// **In a batch that meets the asks each batched request writes the unit that it reads**, where the
/// store has one table for the two.
pub proof fn lemma_stays(k: PlanAsks, w: PlanBlockWriter, params: Seq<i64>, r: StepGives, i: int)
    requires
        asks_fit(k, w) && stills_asked(k, w) && asks_ready(k, w, params, r) && 0 <= i
            < w.states_plan@.len() && one_table(w.states_plan@[i]),
    ensures
        r.words[w.states_plan@[i].store as int].stays(),
{
    reveal(stills_asked);
    reveal(asks_fit);
    reveal(asks_ready);
    assert(unchanged_units_asked(k, w, i));
    let j = choose|j: int|
        0 <= j < k.units@.len() && #[trigger] k.units@[j].at == i && k.units@[j].of.still;
    assert(unit_met(k, params, r, j));
    reveal(units_given);
    reveal(SpecUnitWords::stays);
}

/// The leaf of an ask, in the form that its laws use.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn leaf_plan<'a>(k: PlanAsks, w: &'a PlanBlockWriter, x: ValueAsk) -> LeafPlan<'a> {
    LeafPlan {
        s: &w.leaves_plan@[x.leaf as int],
        names: k.names,
        params: k.params,
        feed: if x.fed {
            w.feed_plan
        } else {
            None
        },
    }
}

/// What the step gives, in the form that the laws of a leaf use.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn leaf_given_of(r: StepGives) -> LeafGiven {
    let x = fed_or_none(r.fed);
    LeafGiven { batch: r.batch, env: r.values, ups: x.ups, prev: x.prev }
}

/// The feed that a step gives; where it gives none, one without any fed batch token.
// verus-lint: allow(no-new-open-spec): a choice between two structs
pub open spec fn fed_or_none(f: Option<FeedGiven>) -> FeedGiven {
    match f {
        Some(x) => x,
        None => FeedGiven { ups: Seq::empty(), prev: Seq::empty() },
    }
}

/// The batch meets the ask of store `e` of pages.
// verus-lint: allow(no-new-open-spec): the term that `asks_met` is matched on
pub open spec fn store_met(k: PlanAsks, params: Seq<i64>, r: StepGives, e: int) -> bool {
    cells_given(k.cells@[e], params, r.pages[e], r.batch)
}

/// The batch meets the ask of value `i`.
// verus-lint: allow(no-new-open-spec): the term that `asks_met` is matched on
pub open spec fn value_met(k: PlanAsks, w: PlanBlockWriter, r: StepGives, i: int) -> bool {
    values_in(leaf_plan(k, &w, k.values@[i]), leaf_given_of(r), k.values@[i].at)
}

/// The batch meets the ask of store of units `i`.
// verus-lint: allow(no-new-open-spec): the term that `asks_met` is matched on
pub open spec fn unit_met(k: PlanAsks, params: Seq<i64>, r: StepGives, i: int) -> bool {
    let s = k.units@[i].of;
    s.w.store < r.words.len() && units_given(
        s,
        params,
        r.words[s.w.store as int],
        r.batch.requests@.len() as int,
    )
}

/// The batch meets the ask of store `i` of those that keep a unit after each step.
// verus-lint: allow(no-new-open-spec): the term that `asks_met` is matched on
pub open spec fn many_met(k: PlanAsks, params: Seq<i64>, r: StepGives, i: int) -> bool {
    let s = k.many@[i].of;
    s.of.w.store < r.words.len() && many_given(s, params, r.words[s.of.w.store as int], r.batch)
}

/// The batch meets the ask of store `i` of those with mid-prompt states.
// verus-lint: allow(no-new-open-spec): the term that `asks_met` is matched on
pub open spec fn way_met(k: PlanAsks, params: Seq<i64>, r: StepGives, i: int) -> bool {
    let s = k.ways@[i].of;
    s.of.w.store < r.words.len() && way_given(s, params, r.words[s.of.w.store as int], r.batch)
}

/// The batch meets the ask of window `i`.
// verus-lint: allow(no-new-open-spec): the term that `asks_met` is matched on
pub open spec fn window_met(k: PlanAsks, r: StepGives, i: int) -> bool {
    let p = k.windows@[i].of;
    p.w.store < r.pages.len() && window_given(p, r.pages[p.w.store as int], r.batch)
}

/// The batch meets the ask of place `i`: the leaf's values are the positions of the batch's steps.
// verus-lint: allow(no-new-open-spec): the term that `asks_met` is matched on
pub open spec fn place_met(k: PlanAsks, w: PlanBlockWriter, r: StepGives, i: int) -> bool {
    place_in_map(k, w, r.batch, r.values, i)
}

/// The values that `env` has for the leaf of ask `i` are the positions of the steps of `b`.
// verus-lint: allow(no-new-open-spec): the term that the caller's premise is matched on
pub open spec fn place_in_map(k: PlanAsks, w: PlanBlockWriter, b: Batch, env: Env, i: int) -> bool {
    places_in(w.leaves_plan@[k.places@[i].leaf as int].node.den(), b, env)
}

/// **The batch meets what the plan asks, except for its values**, of which this says nothing.
#[verifier::opaque]
pub open spec fn asks_ready(
    k: PlanAsks,
    w: PlanBlockWriter,
    params: Seq<i64>,
    r: StepGives,
) -> bool {
    &&& counted(params, k.names, r.batch) && params.len() == k.params && tokens_before(
        r.batch,
        r.batch.requests@.len() as int,
    ) > 0
    &&& forall|e: int| 0 <= e < k.cells@.len() ==> #[trigger] store_met(k, params, r, e)
    &&& k.feed matches Some(f) ==> (r.fed matches Some(x) && x.prev.len() <= f.kept && (k.names.prev
        < params.len() ==> params[k.names.prev as int] == x.prev.len()))
    &&& forall|i: int| 0 <= i < k.units@.len() ==> #[trigger] unit_met(k, params, r, i)
    &&& forall|i: int| 0 <= i < k.windows@.len() ==> #[trigger] window_met(k, r, i)
    &&& w.feed_plan matches Some(f) ==> tokens_before(r.batch, r.batch.requests@.len() as int)
        <= f.tokens
    &&& k.all_run ==> requests_run(r.batch)
    &&& k.short matches Some(m) ==> requests_short(r.batch, m)
    &&& forall|i: int| 0 <= i < k.many@.len() ==> #[trigger] many_met(k, params, r, i)
    &&& forall|i: int| 0 <= i < k.ways@.len() ==> #[trigger] way_met(k, params, r, i)
}

/// `asks_ready` also holds with other values.
pub proof fn lemma_asks_other(
    k: PlanAsks,
    w: PlanBlockWriter,
    params: Seq<i64>,
    a: StepGives,
    b: StepGives,
)
    requires
        asks_ready(k, w, params, a) && b == (StepGives { values: b.values, ..a }),
    ensures
        asks_ready(k, w, params, b),
{
    reveal(asks_ready);
    assert forall|e: int| 0 <= e < k.cells@.len() implies #[trigger] store_met(k, params, b, e) by {
        assert(store_met(k, params, a, e));
    }
    assert forall|i: int| 0 <= i < k.units@.len() implies #[trigger] unit_met(k, params, b, i) by {
        assert(unit_met(k, params, a, i));
    }
    assert forall|i: int| 0 <= i < k.windows@.len() implies #[trigger] window_met(k, b, i) by {
        assert(window_met(k, a, i));
    }
    assert forall|i: int| 0 <= i < k.many@.len() implies #[trigger] many_met(k, params, b, i) by {
        assert(many_met(k, params, a, i));
    }
    assert forall|i: int| 0 <= i < k.ways@.len() implies #[trigger] way_met(k, params, b, i) by {
        assert(way_met(k, params, a, i));
    }
}

/// **The batch meets what the plan asks.** This speaks of the batch alone and of no word of the
/// block: whoever makes the batch proves it, or a check looks at the batch's own numbers.
#[verifier::opaque]
pub open spec fn asks_met(k: PlanAsks, w: PlanBlockWriter, params: Seq<i64>, r: StepGives) -> bool {
    &&& asks_ready(k, w, params, r) && forall|i: int|
        0 <= i < k.values@.len() ==> #[trigger] value_met(k, w, r, i)
    &&& forall|i: int| 0 <= i < k.places@.len() ==> #[trigger] place_met(k, w, r, i)
}

/// What the laws need of a block: it is written, and its batch fits the plan and meets its asks.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn block_meets(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    b: Seq<u8>,
    params: Seq<i64>,
    r: StepGives,
) -> bool {
    block_written(b, w, r) && batch_fits(t, r) && asks_met(k, w, params, r)
}

/// `l` is true of every block that meets the asks (`block_meets`).
#[verifier::opaque]
pub open spec fn line_given(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    l: IndexedLaw,
) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) ==> law_holds(b, params, l)
}

/// `o` is true of every block that meets the asks.
#[verifier::opaque]
pub open spec fn once_given(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    o: DistinctLaw,
) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) ==> once_holds(b, params, o)
}

/// `g` is true of every block that meets the asks.
#[verifier::opaque]
pub open spec fn guarded_given(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    g: GuardedLaw,
) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) ==> guarded_holds(b, params, g)
}

/// `a` is true of every block that meets the asks.
#[verifier::opaque]
pub open spec fn apart_given(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    a: ApartLaw,
) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) ==> apart_holds(b, params, a)
}

/// `p` is true of every block that meets the asks.
#[verifier::opaque]
pub open spec fn pairs_given(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    p: GuardedDistinctLaw,
) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) ==> pairs_hold(b, params, p)
}

/// So is `c`, which reads no word of the block.
#[verifier::opaque]
pub open spec fn count_given(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    c: CountLaw,
) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) ==> count_holds(params, c)
}

/// All of `l` are true of every block that meets the asks.
#[verifier::opaque]
pub open spec fn laws_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, l: Laws) -> bool {
    &&& forall|j: int| 0 <= j < l.lines@.len() ==> line_given(k, w, t, #[trigger] l.lines@[j])
    &&& forall|j: int| 0 <= j < l.onces@.len() ==> once_given(k, w, t, #[trigger] l.onces@[j])
    &&& forall|j: int|
        0 <= j < l.guarded@.len() ==> guarded_given(k, w, t, #[trigger] l.guarded@[j])
    &&& forall|j: int| 0 <= j < l.aparts@.len() ==> apart_given(k, w, t, #[trigger] l.aparts@[j])
    &&& forall|j: int| 0 <= j < l.pairs@.len() ==> pairs_given(k, w, t, #[trigger] l.pairs@[j])
    &&& forall|j: int| 0 <= j < l.counts@.len() ==> count_given(k, w, t, #[trigger] l.counts@[j])
}

/// **The laws of the plan are true of a block that meets its asks.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_laws_given(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    l: Laws,
    bp: (Seq<u8>, Seq<i64>),
    r: StepGives,
)
    requires
        laws_given(k, w, t, l) && block_meets(k, w, t, bp.0, bp.1, r),
    ensures
        laws_hold(bp.0, bp.1, l),
{
    reveal(laws_given);
    reveal(laws_hold);
    reveal(line_given);
    reveal(once_given);
    reveal(guarded_given);
    reveal(apart_given);
    reveal(pairs_given);
    reveal(count_given);
}

// ---------------------------------------------------------------- The laws, table by table
/// The laws of store `e` of pages.
proof fn lemma_cell_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, e: int)
    requires
        asks_fit(k, w) && 0 <= e < k.cells@.len(),
    ensures
        forall|l: IndexedLaw| #[trigger] cell_law(k.cells@[e], l) ==> line_given(k, w, t, l),
        forall|o: DistinctLaw| #[trigger] cell_once_law(k.cells@[e], o) ==> once_given(k, w, t, o),
{
    let c = k.cells@[e];
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies cells_known(
        c,
        b,
        params,
        r.pages[e],
        r.batch,
    ) by {
        reveal(block_meets);
        reveal(asks_fit);
        reveal(asks_met);
        reveal(asks_ready);
        reveal(block_written);
        reveal(cells_known);
        assert(store_written(b, w, r, e) && store_met(k, params, r, e));
    }
    assert forall|l: IndexedLaw| #[trigger] cell_law(c, l) implies line_given(k, w, t, l) by {
        reveal(cell_law);
        reveal(line_given);
    }
    assert forall|o: DistinctLaw| #[trigger] cell_once_law(c, o) implies once_given(k, w, t, o) by {
        reveal(cell_once_law);
        reveal(once_given);
    }
}

/// The laws of the pick table.
proof fn lemma_pick_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, p: PickPlan)
    requires
        asks_fit(k, w) && k.picks == Some(p) && (t.picks matches Some(x) && x.entries
            == p.w.entries),
    ensures
        forall|l: IndexedLaw| #[trigger] pick_law(p, l) ==> line_given(k, w, t, l),
        forall|o: DistinctLaw| #[trigger] pick_once_law(p, o) ==> once_given(k, w, t, o),
{
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies picks_known(p, b, params, r.batch) by {
        reveal(block_meets);
        reveal(asks_fit);
        reveal(asks_met);
        reveal(asks_ready);
        reveal(block_written);
        reveal(batch_fits);
        reveal(picks_known);
    }
    assert forall|l: IndexedLaw| #[trigger] pick_law(p, l) implies line_given(k, w, t, l) by {
        reveal(pick_law);
        reveal(line_given);
    }
    assert forall|o: DistinctLaw| #[trigger] pick_once_law(p, o) implies once_given(k, w, t, o) by {
        reveal(pick_once_law);
        reveal(once_given);
    }
}

/// The laws of the feed table.
proof fn lemma_feed_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, f: FeedPlan)
    requires
        asks_fit(k, w) && k.feed == Some(f),
    ensures
        forall|l: IndexedLaw| #[trigger] feed_law(f, l) ==> line_given(k, w, t, l),
        forall|g: GuardedLaw| #[trigger] feed_law_if(f, g) ==> guarded_given(k, w, t, g),
{
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies r.fed is Some && feed_known(
        f,
        b,
        params,
        r.fed->Some_0.ups,
        r.fed->Some_0.prev,
    ) by {
        reveal(block_meets);
        reveal(asks_fit);
        reveal(asks_met);
        reveal(asks_ready);
        reveal(block_written);
        reveal(feed_known);
    }
    assert forall|l: IndexedLaw| #[trigger] feed_law(f, l) implies line_given(k, w, t, l) by {
        reveal(feed_law);
        reveal(line_given);
    }
    assert forall|g: GuardedLaw| #[trigger] feed_law_if(f, g) implies guarded_given(k, w, t, g) by {
        reveal(feed_law_if);
        reveal(guarded_given);
    }
}

/// The laws of value `i`.
proof fn lemma_value_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, i: int)
    requires
        asks_fit(k, w) && 0 <= i < k.values@.len(),
    ensures
        forall|l: IndexedLaw| #[trigger]
            leaf_law(leaf_plan(k, &w, k.values@[i]), k.values@[i].at, l) ==> line_given(k, w, t, l),
        forall|l: IndexedLaw| #[trigger]
            class_law(leaf_plan(k, &w, k.values@[i]), k.values@[i].at, l) ==> line_given(
                k,
                w,
                t,
                l,
            ),
        forall|g: GuardedLaw| #[trigger]
            leaf_law_if(leaf_plan(k, &w, k.values@[i]), k.values@[i].at, g) ==> guarded_given(
                k,
                w,
                t,
                g,
            ),
{
    let (x, p) = (k.values@[i], leaf_plan(k, &w, k.values@[i]));
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies values_known(
        p,
        x.at,
        b,
        params,
        leaf_given_of(r),
    ) && leaf_rest(b, *p.s, leaf_given_of(r).batch) by {
        reveal(block_meets);
        reveal(asks_fit);
        reveal(asks_met);
        reveal(asks_ready);
        reveal(block_written);
        reveal(values_known);
        assert(values_written(b, w, r, x.leaf as int) && rest_written(b, w, r, x.leaf as int)
            && value_met(k, w, r, i));
    }
    assert forall|l: IndexedLaw| #[trigger] leaf_law(p, x.at, l) implies line_given(k, w, t, l) by {
        reveal(leaf_law);
        reveal(line_given);
    }
    assert forall|l: IndexedLaw| #[trigger] class_law(p, x.at, l) implies line_given(
        k,
        w,
        t,
        l,
    ) by {
        reveal(class_law);
        reveal(line_given);
    }
    assert forall|g: GuardedLaw| #[trigger] leaf_law_if(p, x.at, g) implies guarded_given(
        k,
        w,
        t,
        g,
    ) by {
        reveal(leaf_law_if);
        reveal(guarded_given);
    }
}

/// The laws of store of units `i`.
proof fn lemma_unit_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, i: int)
    requires
        asks_fit(k, w) && 0 <= i < k.units@.len(),
    ensures
        forall|l: IndexedLaw| #[trigger] state_law_of(k.units@[i].of, l) ==> line_given(k, w, t, l),
        forall|o: DistinctLaw| #[trigger]
            state_once_of(k.units@[i].of, o) ==> once_given(k, w, t, o),
        forall|a: ApartLaw| #[trigger]
            state_apart_of(k.units@[i].of, a) ==> apart_given(k, w, t, a),
{
    let (at, s) = (k.units@[i].at as int, k.units@[i].of);
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies units_known(
        s,
        b,
        params,
        r.words[s.w.store as int],
        r.batch.requests@.len() as int,
    ) && state_words_known(
        s,
        b,
        params,
        r.words[s.w.store as int],
        r.batch.requests@.len() as int,
    ) by {
        reveal(block_meets);
        reveal(asks_fit);
        reveal(asks_met);
        reveal(asks_ready);
        reveal(block_written);
        reveal(states_written);
        assert(unit_met(k, params, r, i));
        assert(own_state_written(b, w.states_plan@[at], r.words, r.batch.den()));
        lemma_rows_said(b, w.states_plan@[at], r.words[s.w.store as int], r.batch.den());
        assert(units_known(s, b, params, r.words[s.w.store as int], r.batch.requests@.len() as int))
            by {
            reveal(units_known);
        }
        lemma_units_words(s, b, params, r.words[s.w.store as int], r.batch.requests@.len() as int);
    }
    assert forall|l: IndexedLaw| #[trigger] state_law_of(s, l) implies line_given(k, w, t, l) by {
        reveal(state_law_of);
        reveal(line_given);
    }
    assert forall|o: DistinctLaw| #[trigger] state_once_of(s, o) implies once_given(k, w, t, o) by {
        reveal(state_once_of);
        reveal(once_given);
    }
    assert forall|a: ApartLaw| #[trigger] state_apart_of(s, a) implies apart_given(k, w, t, a) by {
        reveal(state_apart_of);
        reveal(apart_given);
    }
}

/// Every block that meets the asks gives `many_known` for store `i` of those that keep a unit after
/// each step.
proof fn lemma_many_known(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    i: int,
    x: (Seq<u8>, Seq<i64>, StepGives),
)
    requires
        asks_fit(k, w) && 0 <= i < k.many@.len() && block_meets(k, w, t, x.0, x.1, x.2),
    ensures
        many_known(k.many@[i].of, x.0, x.1, x.2.words[k.many@[i].of.of.w.store as int], x.2.batch),
{
    let ((b, params, r), at, s) = (x, k.many@[i].at as int, k.many@[i].of);
    assert(block_written(b, w, r) && many_met(k, params, r, i)) by {
        reveal(block_meets);
        reveal(asks_met);
        reveal(asks_ready);
    }
    assert(many_fits(k, w, i)) by {
        reveal(asks_fit);
    }
    assert(starts_of(w, s.starts)) by {
        reveal(starts_of);
        assert(states_start(w.states_plan@[at], s.starts));
    }
    lemma_starts_written(w, b, r, s.starts);
    reveal(block_written);
    reveal(states_written);
    reveal(many_known);
    assert(own_state_written(b, w.states_plan@[at], r.words, r.batch.den()));
    lemma_rows_said(b, w.states_plan@[at], r.words[s.of.w.store as int], r.batch.den());
}

/// The laws that relate the words of such a store: a word names a unit where its batched request
/// has the step, no two words name the same unit, and none names a unit that a batched request
/// reads.
proof fn lemma_many_more(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, i: int)
    requires
        asks_fit(k, w) && 0 <= i < k.many@.len(),
    ensures
        forall|g: GuardedLaw| #[trigger]
            many_law_if(k.many@[i].of, g) ==> guarded_given(k, w, t, g),
        forall|p: GuardedDistinctLaw| #[trigger]
            many_pair(k.many@[i].of, p) ==> pairs_given(k, w, t, p),
        forall|a: ApartLaw| #[trigger] many_apart(k.many@[i].of, a) ==> apart_given(k, w, t, a),
{
    let s = k.many@[i].of;
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies many_known(
        s,
        b,
        params,
        r.words[s.of.w.store as int],
        r.batch,
    ) by {
        lemma_many_known(k, w, t, i, (b, params, r));
    }
    assert forall|g: GuardedLaw| #[trigger] many_law_if(s, g) implies guarded_given(k, w, t, g) by {
        reveal(many_law_if);
        reveal(guarded_given);
    }
    assert forall|p: GuardedDistinctLaw| #[trigger] many_pair(s, p) implies pairs_given(
        k,
        w,
        t,
        p,
    ) by {
        reveal(many_pair);
        reveal(pairs_given);
    }
    assert forall|a: ApartLaw| #[trigger] many_apart(s, a) implies apart_given(k, w, t, a) by {
        reveal(many_apart);
        reveal(apart_given);
    }
}

/// List `j` of those that split the requests between two kernels, in the form that its laws use,
/// for store `i` of those that keep a unit after each step.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn beside_plan(k: PlanAsks, w: PlanBlockWriter, i: int, j: int) -> BesidePlan {
    BesidePlan { k: k.many@[i].of, t: w.beside_plan@[j], steps: k.names.steps }
}

/// The laws of list `j`, which splits the requests of store `i`.
proof fn lemma_beside_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, i: int, j: int)
    requires
        asks_fit(k, w) && 0 <= i < k.many@.len() && 0 <= j < w.beside_plan@.len()
            && w.beside_plan@[j].store == k.many@[i].of.of.w.store,
    ensures
        forall|g: GuardedLaw| #[trigger]
            beside_law(beside_plan(k, w, i, j), g) ==> guarded_given(k, w, t, g),
        forall|l: IndexedLaw| #[trigger]
            beside_line(beside_plan(k, w, i, j), l) ==> line_given(k, w, t, l),
{
    let p = beside_plan(k, w, i, j);
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies beside_known(
        p,
        b,
        params,
        r.words[p.k.of.w.store as int],
        r.batch,
    ) by {
        let said = r.words[p.k.of.w.store as int];
        lemma_many_known(k, w, t, i, (b, params, r));
        assert(block_written(b, w, r) && counted(params, k.names, r.batch)) by {
            reveal(block_meets);
            reveal(asks_met);
            reveal(asks_ready);
        }
        assert(beside_there(b, w, r, j)) by {
            reveal(block_written);
        }
        assert(many_known(p.k, b, params, said, r.batch));
        assert(p.t == w.beside_plan@[j] && p.t.store == p.k.of.w.store && beside_written(
            b,
            p.t,
            said,
            r.batch,
        ));
        assert(p.steps == k.names.steps && (p.steps < params.len() ==> params[p.steps as int]
            == tokens_before(r.batch, r.batch.requests@.len() as int))) by {
            reveal(counted);
        }
        reveal(beside_known);
    }
    assert forall|g: GuardedLaw| #[trigger] beside_law(p, g) implies guarded_given(k, w, t, g) by {
        reveal(beside_law);
        reveal(guarded_given);
    }
    assert forall|l: IndexedLaw| #[trigger] beside_line(p, l) implies line_given(k, w, t, l) by {
        reveal(beside_line);
        reveal(line_given);
    }
}

/// The laws of single words of store `i` of those that keep a unit after each step.
proof fn lemma_many_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, i: int)
    requires
        asks_fit(k, w) && 0 <= i < k.many@.len(),
    ensures
        forall|l: IndexedLaw| #[trigger]
            state_law_of(k.many@[i].of.of, l) ==> line_given(k, w, t, l),
{
    let s = k.many@[i].of;
    assert forall|l: IndexedLaw| #[trigger] state_law_of(s.of, l) implies line_given(
        k,
        w,
        t,
        l,
    ) by {
        reveal(line_given);
        assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
            block_meets(k, w, t, b, params, r) implies law_holds(b, params, l) by {
            let said = r.words[s.of.w.store as int];
            lemma_many_known(k, w, t, i, (b, params, r));
            lemma_many_words(s, b, params, said, r.batch);
            reveal(state_law_of);
        }
    }
}

/// Every block that meets the asks gives `way_known` for store `i` of those with mid-prompt states.
pub(super) proof fn lemma_way_known(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    i: int,
    x: (Seq<u8>, Seq<i64>, StepGives),
)
    requires
        asks_fit(k, w) && 0 <= i < k.ways@.len() && block_meets(k, w, t, x.0, x.1, x.2),
    ensures
        way_known(k.ways@[i].of, x.0, x.1, x.2.words[k.ways@[i].of.of.w.store as int], x.2.batch),
{
    let ((b, params, r), y) = (x, k.ways@[i]);
    let (at, s) = (y.at as int, y.of);
    assert(block_written(b, w, r) && way_met(k, params, r, i)) by {
        reveal(block_meets);
        reveal(asks_met);
        reveal(asks_ready);
    }
    assert(way_asked(w, y)) by {
        reveal(asks_fit);
    }
    assert(starts_of(w, s.starts)) by {
        reveal(starts_of);
        assert(states_start(w.states_plan@[at], s.starts));
    }
    lemma_starts_written(w, b, r, s.starts);
    reveal(block_written);
    reveal(states_written);
    reveal(way_known);
    assert(own_state_written(b, w.states_plan@[at], r.words, r.batch.den()));
    lemma_rows_said(b, w.states_plan@[at], r.words[s.of.w.store as int], r.batch.den());
}

/// The laws of store `i` of those with mid-prompt states: of its words, of its cuts and its list,
/// that no unit is written twice, and that none is written that a batched request starts from.
proof fn lemma_way_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, i: int)
    requires
        asks_fit(k, w) && 0 <= i < k.ways@.len(),
    ensures
        forall|l: IndexedLaw| #[trigger] way_line(k.ways@[i].of, l) ==> line_given(k, w, t, l),
        forall|g: GuardedLaw| #[trigger] way_law_if(k.ways@[i].of, g) ==> guarded_given(k, w, t, g),
        forall|p: GuardedDistinctLaw| #[trigger]
            way_pair(k.ways@[i].of, p) ==> pairs_given(k, w, t, p),
        forall|a: ApartLaw| #[trigger] way_apart(k.ways@[i].of, a) ==> apart_given(k, w, t, a),
{
    let s = k.ways@[i].of;
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies way_known(
        s,
        b,
        params,
        r.words[s.of.w.store as int],
        r.batch,
    ) by {
        lemma_way_known(k, w, t, i, (b, params, r));
    }
    assert forall|l: IndexedLaw| #[trigger] way_line(s, l) implies line_given(k, w, t, l) by {
        reveal(way_line);
        reveal(line_given);
    }
    assert forall|g: GuardedLaw| #[trigger] way_law_if(s, g) implies guarded_given(k, w, t, g) by {
        reveal(way_law_if);
        reveal(guarded_given);
    }
    assert forall|p: GuardedDistinctLaw| #[trigger] way_pair(s, p) implies pairs_given(
        k,
        w,
        t,
        p,
    ) by {
        reveal(way_pair);
        reveal(pairs_given);
    }
    assert forall|a: ApartLaw| #[trigger] way_apart(s, a) implies apart_given(k, w, t, a) by {
        reveal(way_apart);
        reveal(apart_given);
    }
}

/// The laws of window `i`.
proof fn lemma_window_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, i: int)
    requires
        asks_fit(k, w) && 0 <= i < k.windows@.len(),
    ensures
        forall|g: GuardedLaw| #[trigger]
            window_law(k.windows@[i].of, g) ==> guarded_given(k, w, t, g),
{
    let (at, p) = (k.windows@[i].at as int, k.windows@[i].of);
    let e = p.w.store as int;
    assert(window_fits(k, w, i)) by {
        reveal(asks_fit);
    }
    assert(k.cells@[e].w == w.cells_plans@[e]) by {
        reveal(asks_fit);
    }
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies window_known(
        p,
        b,
        params,
        r.pages[e],
        r.batch,
    ) by {
        reveal(block_meets);
        reveal(asks_met);
        reveal(asks_ready);
        reveal(block_written);
        reveal(cells_known);
        reveal(window_known);
        assert(window_met(k, r, i) && store_met(k, params, r, e));
        assert(window_there(b, w, r, at) && store_written(b, w, r, e)) by {
            reveal(asks_fit);
        }
    }
    assert forall|g: GuardedLaw| #[trigger] window_law(p, g) implies guarded_given(k, w, t, g) by {
        reveal(window_law);
        reveal(guarded_given);
    }
}

/// The laws of the leaf and the store of place `i`.
proof fn lemma_place_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, i: int)
    requires
        asks_fit(k, w) && 0 <= i < k.places@.len(),
    ensures
        forall|g: GuardedLaw| #[trigger]
            place_law(place_plan(k, &w, k.places@[i]), g) ==> guarded_given(k, w, t, g),
{
    let (x, p) = (k.places@[i], place_plan(k, &w, k.places@[i]));
    let e = x.store as int;
    assert(place_asked(k, w, i) && k.cells@[e].w == w.cells_plans@[e]) by {
        reveal(asks_fit);
    }
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies place_known(
        p,
        b,
        params,
        r.pages[e],
        r.batch,
        r.values,
    ) by {
        reveal(block_meets);
        reveal(asks_met);
        reveal(asks_ready);
        reveal(block_written);
        reveal(cells_known);
        reveal(place_known);
        assert(store_met(k, params, r, e) && place_met(k, w, r, i));
        assert(store_written(b, w, r, e) && values_written(b, w, r, x.leaf as int)) by {
            reveal(asks_fit);
        }
    }
    assert forall|g: GuardedLaw| #[trigger] place_law(p, g) implies guarded_given(k, w, t, g) by {
        reveal(place_law);
        reveal(guarded_given);
    }
}

/// Adds the laws of the leaves that hold positions.
fn add_places(
    all: &mut Laws,
    k: &PlanAsks,
    w: &PlanBlockWriter,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        asks_fit(*k, *w) && x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *old(all)),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let mut i: usize = 0;
    while i < k.places.len()
        invariant
            asks_fit(*k, *w) && x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *all),
        decreases k.places@.len() - i,
    {
        proof {
            assert(place_asked(*k, *w, i as int)) by {
                reveal(asks_fit);
            }
            lemma_place_given(*k, *w, x.2, i as int);
        }
        let v = &k.places[i];
        let p = PlacePlan { s: &w.leaves_plan[v.leaf], k: k.cells[v.store] };
        assert(p == place_plan(*k, w, k.places@[i as int]));
        let ls = place_laws(&p);
        assert forall|j: int| 0 <= j < ls@.len() implies guarded_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(place_law(place_plan(*k, w, k.places@[i as int]), ls@[j]));
        }
        add_guarded(all, ls, Ghost(x));
        i += 1;
    }
}

/// Whether a fact has the form of one of `ls`.
fn some_asked(u: &BlockUploads<'_>, ls: &[GuardedLaw]) -> (r: bool)
    requires
        u.wf(),
{
    let mut j: usize = 0;
    while j < ls.len()
        invariant
            u.wf(),
        decreases ls@.len() - j,
    {
        if asked(u, None, Some(&ls[j])).is_some() {
            return true;
        }
        j += 1;
    }
    false
}

/// Whether `n` is one of `tied`.
fn is_tied(n: NodeIx, tied: &[NodeIx]) -> (r: bool)
    ensures
        r ==> tied@.contains(n),
{
    let mut i: usize = 0;
    while i < tied.len()
        decreases tied@.len() - i,
    {
        if tied[i].0 == n.0 {
            assert(tied@[i as int] == n);
            return true;
        }
        i += 1;
    }
    false
}

/// The leaves among `tied` whose positions the facts compare with a store's lengths and starts, and
/// with which stores.
fn places_asked(
    w: &PlanBlockWriter,
    cells: &[CellPlan],
    u: &BlockUploads<'_>,
    tied: &[NodeIx],
) -> (r: Vec<PlaceAsk>)
    requires
        u.wf(),
    ensures
        forall|j: int| 0 <= j < r@.len() ==> #[trigger] place_right(r@[j], *w, cells@, tied@),
{
    let mut r: Vec<PlaceAsk> = Vec::new();
    let mut leaf: usize = 0;
    while leaf < w.leaves_plan.len()
        invariant
            u.wf(),
            forall|j: int| 0 <= j < r@.len() ==> #[trigger] place_right(r@[j], *w, cells@, tied@),
        decreases w.leaves_plan@.len() - leaf,
    {
        let s = &w.leaves_plan[leaf];
        let named = !s.picked_only && s.node.sub == 0 && is_tied(s.node.base, tied);
        let mut store: usize = 0;
        while named && store < cells.len()
            invariant
                u.wf() && leaf < w.leaves_plan@.len() && *s == w.leaves_plan@[leaf as int],
                named ==> !s.picked_only && s.node.sub == 0 && tied@.contains(s.node.base),
                forall|j: int|
                    0 <= j < r@.len() ==> #[trigger] place_right(r@[j], *w, cells@, tied@),
            decreases cells@.len() - store,
        {
            let p = PlacePlan { s, k: cells[store] };
            let ls = place_laws(&p);
            if some_asked(u, ls.as_slice()) {
                r.push(PlaceAsk { leaf, store });
                assert(place_right(r@.last(), *w, cells@, tied@));
            }
            store += 1;
        }
        leaf += 1;
    }
    r
}

/// `place_asked`, by the lists that the asks are made from.
// verus-lint: allow(no-new-open-spec): the term that `places_asked` is matched on
pub open spec fn place_right(
    x: PlaceAsk,
    w: PlanBlockWriter,
    cells: Seq<CellPlan>,
    tied: Seq<NodeIx>,
) -> bool {
    &&& x.leaf < w.leaves_plan@.len() && x.store < cells.len()
        && !w.leaves_plan@[x.leaf as int].picked_only
    &&& w.leaves_plan@[x.leaf as int].node.sub == 0 && tied.contains(
        w.leaves_plan@[x.leaf as int].node.base,
    )
}

/// The laws of the words that are the same in every record.
proof fn lemma_const_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, l: IndexedLaw)
    requires
        consts_law_of(w.consts_plan@, l),
    ensures
        line_given(k, w, t, l),
{
    reveal(line_given);
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies law_holds(b, params, l) by {
        reveal(block_meets);
        reveal(block_written);
        reveal(consts_law_of);
        assert(consts_written(b, w.consts_plan@));
    }
}

/// Adds the laws `more`, which compare two lines, to those of `all`.
fn add_aparts(
    all: &mut Laws,
    more: Vec<ApartLaw>,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        laws_given(x.0, x.1, x.2, *old(all)),
        forall|j: int| 0 <= j < more@.len() ==> apart_given(x.0, x.1, x.2, #[trigger] more@[j]),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let ghost was = all.aparts@;
    let mut more = more;
    all.aparts.append(&mut more);
    proof {
        reveal(laws_given);
        assert forall|j: int| 0 <= j < all.aparts@.len() implies apart_given(
            x.0,
            x.1,
            x.2,
            #[trigger] all.aparts@[j],
        ) by {
            if j < was.len() {
                assert(all.aparts@[j] == was[j]);
            }
        }
    }
}

/// Adds the laws `more` about pairs to those of `all`.
fn add_pairs(
    all: &mut Laws,
    more: Vec<GuardedDistinctLaw>,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        laws_given(x.0, x.1, x.2, *old(all)),
        forall|j: int| 0 <= j < more@.len() ==> pairs_given(x.0, x.1, x.2, #[trigger] more@[j]),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let ghost was = all.pairs@;
    let mut more = more;
    all.pairs.append(&mut more);
    proof {
        reveal(laws_given);
        assert forall|j: int| 0 <= j < all.pairs@.len() implies pairs_given(
            x.0,
            x.1,
            x.2,
            #[trigger] all.pairs@[j],
        ) by {
            if j < was.len() {
                assert(all.pairs@[j] == was[j]);
            }
        }
    }
}

/// Adds the laws that relate the words of store `i` of those that keep a unit after each step.
fn add_many(
    all: &mut Laws,
    k: &PlanAsks,
    i: usize,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        asks_fit(*k, x.1) && x.0 == *k && i < k.many@.len() && laws_given(x.0, x.1, x.2, *old(all)),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let s = &k.many[i].of;
    let (guarded, pairs, aparts) = (many_guarded(s), many_pairs(s), many_aparts(s));
    proof {
        lemma_many_more(*k, x.1, x.2, i as int);
    }
    assert forall|j: int| 0 <= j < guarded@.len() implies guarded_given(
        x.0,
        x.1,
        x.2,
        #[trigger] guarded@[j],
    ) by {
        assert(many_law_if(k.many@[i as int].of, guarded@[j]));
    }
    assert forall|j: int| 0 <= j < pairs@.len() implies pairs_given(
        x.0,
        x.1,
        x.2,
        #[trigger] pairs@[j],
    ) by {
        assert(many_pair(k.many@[i as int].of, pairs@[j]));
    }
    assert forall|j: int| 0 <= j < aparts@.len() implies apart_given(
        x.0,
        x.1,
        x.2,
        #[trigger] aparts@[j],
    ) by {
        assert(many_apart(k.many@[i as int].of, aparts@[j]));
    }
    add_guarded(all, guarded, Ghost(x));
    add_pairs(all, pairs, Ghost(x));
    add_aparts(all, aparts, Ghost(x));
}

/// Adds the laws of each store with mid-prompt states.
fn add_ways(
    all: &mut Laws,
    k: &PlanAsks,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        asks_fit(*k, x.1) && x.0 == *k && laws_given(x.0, x.1, x.2, *old(all)),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let mut i: usize = 0;
    while i < k.ways.len()
        invariant
            asks_fit(*k, x.1) && x.0 == *k && laws_given(x.0, x.1, x.2, *all),
        decreases k.ways@.len() - i,
    {
        let s = &k.ways[i].of;
        let (lines, guarded, pairs, aparts) = (
            way_lines(s),
            way_guarded(s),
            way_pairs(s),
            way_aparts(s),
        );
        proof {
            lemma_way_given(*k, x.1, x.2, i as int);
        }
        assert forall|j: int| 0 <= j < lines@.len() implies line_given(
            x.0,
            x.1,
            x.2,
            #[trigger] lines@[j],
        ) by {
            assert(way_line(k.ways@[i as int].of, lines@[j]));
        }
        assert forall|j: int| 0 <= j < guarded@.len() implies guarded_given(
            x.0,
            x.1,
            x.2,
            #[trigger] guarded@[j],
        ) by {
            assert(way_law_if(k.ways@[i as int].of, guarded@[j]));
        }
        assert forall|j: int| 0 <= j < pairs@.len() implies pairs_given(
            x.0,
            x.1,
            x.2,
            #[trigger] pairs@[j],
        ) by {
            assert(way_pair(k.ways@[i as int].of, pairs@[j]));
        }
        assert forall|j: int| 0 <= j < aparts@.len() implies apart_given(
            x.0,
            x.1,
            x.2,
            #[trigger] aparts@[j],
        ) by {
            assert(way_apart(k.ways@[i as int].of, aparts@[j]));
        }
        add_lines(all, lines, Ghost(x));
        add_guarded(all, guarded, Ghost(x));
        add_pairs(all, pairs, Ghost(x));
        add_aparts(all, aparts, Ghost(x));
        i += 1;
    }
}

/// Adds the laws of the lists that split the requests of store `i` between two kernels.
fn add_beside(
    all: &mut Laws,
    k: &PlanAsks,
    w: &PlanBlockWriter,
    i: usize,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        asks_fit(*k, *w) && x.0 == *k && x.1 == *w && i < k.many@.len() && laws_given(
            x.0,
            x.1,
            x.2,
            *old(all),
        ),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let mut j: usize = 0;
    while j < w.beside_plan.len()
        invariant
            asks_fit(*k, *w) && x.0 == *k && x.1 == *w && i < k.many@.len() && laws_given(
                x.0,
                x.1,
                x.2,
                *all,
            ),
        decreases w.beside_plan@.len() - j,
    {
        let p = BesidePlan { k: k.many[i].of, t: w.beside_plan[j], steps: k.names.steps };
        if p.t.store == p.k.of.w.store {
            let (ls, words) = (beside_laws(&p), alone_laws(&p));
            proof {
                assert(p == beside_plan(*k, *w, i as int, j as int));
                lemma_beside_given(*k, *w, x.2, i as int, j as int);
            }
            assert forall|l: int| 0 <= l < ls@.len() implies guarded_given(
                x.0,
                x.1,
                x.2,
                #[trigger] ls@[l],
            ) by {
                assert(beside_law(p, ls@[l]));
            }
            assert forall|l: int| 0 <= l < words@.len() implies line_given(
                x.0,
                x.1,
                x.2,
                #[trigger] words@[l],
            ) by {
                assert(beside_line(p, words@[l]));
            }
            add_guarded(all, ls, Ghost(x));
            add_lines(all, words, Ghost(x));
        }
        j += 1;
    }
}

/// Adds the laws of the stores of units and of the words that are the same in every record.
fn add_units(
    all: &mut Laws,
    k: &PlanAsks,
    w: &PlanBlockWriter,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        asks_fit(*k, *w) && x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *old(all)),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let mut i: usize = 0;
    while i < k.units.len()
        invariant
            asks_fit(*k, *w) && x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *all),
        decreases k.units@.len() - i,
    {
        let s = &k.units[i].of;
        proof {
            lemma_unit_given(*k, *w, x.2, i as int);
        }
        let ls = state_laws(s);
        assert forall|j: int| 0 <= j < ls@.len() implies line_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(state_law_of(k.units@[i as int].of, ls@[j]));
        }
        add_lines(all, ls, Ghost(x));
        if s.live < s.params as u64 && s.w.keeps == 1 {
            add_once(all, state_once(s), Ghost(x));
            let ls = state_aparts(s);
            assert forall|j: int| 0 <= j < ls@.len() implies apart_given(
                x.0,
                x.1,
                x.2,
                #[trigger] ls@[j],
            ) by {
                assert(state_apart_of(k.units@[i as int].of, ls@[j]));
            }
            add_aparts(all, ls, Ghost(x));
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < k.many.len()
        invariant
            asks_fit(*k, *w) && x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *all),
        decreases k.many@.len() - i,
    {
        let s = &k.many[i].of;
        proof {
            lemma_many_given(*k, *w, x.2, i as int);
        }
        let ls = state_laws(&s.of);
        assert forall|j: int| 0 <= j < ls@.len() implies line_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(state_law_of(k.many@[i as int].of.of, ls@[j]));
        }
        add_lines(all, ls, Ghost(x));
        add_many(all, k, i, Ghost(x));
        add_beside(all, k, w, i, Ghost(x));
        i += 1;
    }
    add_ways(all, k, Ghost(x));
    let mut i: usize = 0;
    while i < w.consts_plan.len()
        invariant
            asks_fit(*k, *w) && x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *all),
        decreases w.consts_plan@.len() - i,
    {
        let ls = const_laws(&w.consts_plan, i);
        assert forall|j: int| 0 <= j < ls@.len() implies line_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            lemma_const_given(x.0, x.1, x.2, ls@[j]);
        }
        add_lines(all, ls, Ghost(x));
        i += 1;
    }
}

/// `a` is a table of starts that the plan's writer writes, either next to a store of pages or for a
/// store of states.
#[verifier::opaque]
pub open spec fn starts_of(w: PlanBlockWriter, a: StartsAt) -> bool {
    ||| exists|e: int|
        0 <= e < w.cells_plans@.len() && a == cells_start(#[trigger] w.cells_plans@[e])
    ||| exists|i: int|
        0 <= i < w.states_plan@.len() && states_start(#[trigger] w.states_plan@[i], a)
}

/// The table of starts of a store of pages.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn cells_start(c: CellsWritePlan) -> StartsAt {
    StartsAt { at: c.starts_at, kind: c.kind, requests: c.requests }
}

/// `a` is the table of starts that a store of states has for itself.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn states_start(c: StateWritePlan, a: StartsAt) -> bool {
    c.starts_at is Some && a.at == c.starts_at->Some_0.0 && a.kind == c.starts_at->Some_0.1
        && a.requests == c.requests
}

/// Every table of starts is written for the step's batch.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_starts_written(w: PlanBlockWriter, b: Seq<u8>, r: StepGives, a: StartsAt)
    requires
        block_written(b, w, r) && starts_of(w, a),
    ensures
        starts_say(starts_words(b, a), r.batch.den(), a.requests as int),
{
    reveal(block_written);
    reveal(starts_of);
    if exists|e: int|
        0 <= e < w.cells_plans@.len() && a == cells_start(#[trigger] w.cells_plans@[e]) {
        let e = choose|e: int|
            0 <= e < w.cells_plans@.len() && a == cells_start(#[trigger] w.cells_plans@[e]);
        assert(store_written(b, w, r, e));
        reveal(words_say);
    } else {
        let i = choose|i: int|
            0 <= i < w.states_plan@.len() && states_start(#[trigger] w.states_plan@[i], a);
        reveal(states_written);
        assert(own_state_written(b, w.states_plan@[i], r.words, r.batch.den()));
        reveal(units_say);
        reveal(store_words_of);
    }
}

/// The tables of a store of states have room for each batched request.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_states_room(w: PlanBlockWriter, b: Seq<u8>, r: StepGives, i: int)
    requires
        block_written(b, w, r) && 0 <= i < w.states_plan@.len(),
    ensures
        r.batch.requests@.len() <= w.states_plan@[i].requests,
{
    reveal(block_written);
    reveal(states_written);
    reveal(units_say);
    r.batch.lemma_batch();
    assert(own_state_written(b, w.states_plan@[i], r.words, r.batch.den()));
}

/// The laws of the lists of blocks that cut the batched requests with the starts `a`. They ask
/// nothing of the batch, since each list is right for whatever batch it was made for.
proof fn lemma_lists_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces, a: StartsAt)
    requires
        starts_of(w, a) && w.runs_plan.tables@.len() > 0,
    ensures
        forall|l: IndexedLaw| #[trigger] gives((w.runs_plan, a), l) ==> line_given(k, w, t, l),
        forall|g: GuardedLaw| #[trigger]
            gives_guarded((w.runs_plan, a), g) ==> guarded_given(k, w, t, g),
{
    let x = (w.runs_plan, a);
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies left(b, x, r.batch) by {
        reveal(block_meets);
        lemma_starts_written(w, b, r, a);
        reveal(block_written);
    }
    assert forall|l: IndexedLaw| #[trigger] gives(x, l) implies line_given(k, w, t, l) by {
        reveal(gives);
        reveal(line_given);
    }
    assert forall|g: GuardedLaw| #[trigger] gives_guarded(x, g) implies guarded_given(
        k,
        w,
        t,
        g,
    ) by {
        reveal(gives_guarded);
        reveal(guarded_given);
    }
}

/// What verified startup knows of the starts `a` of a store of states.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn starts_plan(k: PlanAsks, a: StartsAt) -> StartsPlan {
    StartsPlan { at: a, names: k.names, params: k.params, all_run: k.all_run, short: k.short }
}

/// The laws of the starts of store of states `i`.
proof fn lemma_starts_given(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    i: int,
    a: StartsAt,
)
    requires
        0 <= i < w.states_plan@.len() && states_start(w.states_plan@[i], a) && starts_of(w, a),
    ensures
        forall|l: IndexedLaw| #[trigger]
            start_law_of(starts_plan(k, a), l) ==> line_given(k, w, t, l),
{
    let s = starts_plan(k, a);
    assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) implies starts_known(s, b, params, r.batch) by {
        reveal(block_meets);
        reveal(asks_met);
        reveal(asks_ready);
        lemma_starts_written(w, b, r, a);
        lemma_states_room(w, b, r, i);
        reveal(starts_known);
    }
    assert forall|l: IndexedLaw| #[trigger] start_law_of(s, l) implies line_given(k, w, t, l) by {
        reveal(start_law_of);
        reveal(line_given);
    }
}

/// Adds the laws of the plan's lists of blocks, if they cut the batched requests with the starts
/// `a`.
fn add_lists(
    all: &mut Laws,
    w: &PlanBlockWriter,
    a: &StartsAt,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        x.1 == *w && laws_given(x.0, x.1, x.2, *old(all)) && starts_of(*w, *a),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    if w.runs_plan.tables.is_empty() {
        return;
    }
    let ls = list_laws(&w.runs_plan, a);
    let ghost of = (w.runs_plan, *a);
    proof {
        lemma_lists_given(x.0, x.1, x.2, *a);
        reveal(laws_of);
    }
    assert forall|j: int| 0 <= j < ls.plain@.len() implies line_given(
        x.0,
        x.1,
        x.2,
        #[trigger] ls.plain@[j],
    ) by {
        assert(gives(of, ls.plain@[j]));
    }
    assert forall|j: int| 0 <= j < ls.guarded@.len() implies guarded_given(
        x.0,
        x.1,
        x.2,
        #[trigger] ls.guarded@[j],
    ) by {
        assert(gives_guarded(of, ls.guarded@[j]));
    }
    add_lines(all, ls.plain, Ghost(x));
    add_guarded(all, ls.guarded, Ghost(x));
}

/// Adds the laws of every table of starts that a store of states has for itself, and those of the
/// lists of blocks over each table of starts.
fn add_starts(
    all: &mut Laws,
    k: &PlanAsks,
    w: &PlanBlockWriter,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *old(all)),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let mut e: usize = 0;
    while e < w.cells_plans.len()
        invariant
            x.1 == *w && laws_given(x.0, x.1, x.2, *all),
        decreases w.cells_plans@.len() - e,
    {
        let c = &w.cells_plans[e];
        let a = StartsAt { at: c.starts_at, kind: c.kind, requests: c.requests };
        assert(starts_of(*w, a)) by {
            reveal(starts_of);
            assert(a == cells_start(w.cells_plans@[e as int]));
        }
        add_lists(all, w, &a, Ghost(x));
        e += 1;
    }
    let mut i: usize = 0;
    while i < w.states_plan.len()
        invariant
            x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *all),
        decreases w.states_plan@.len() - i,
    {
        let c = &w.states_plan[i];
        if let Some((at, kind)) = c.starts_at {
            let a = StartsAt { at, kind, requests: c.requests };
            assert(starts_of(*w, a)) by {
                reveal(starts_of);
                assert(states_start(w.states_plan@[i as int], a));
            }
            let ls = start_laws(
                &StartsPlan {
                    at: a,
                    names: k.names,
                    params: k.params,
                    all_run: k.all_run,
                    short: k.short,
                },
            );
            proof {
                lemma_starts_given(*k, *w, x.2, i as int, a);
            }
            assert forall|j: int| 0 <= j < ls@.len() implies line_given(
                x.0,
                x.1,
                x.2,
                #[trigger] ls@[j],
            ) by {
                assert(start_law_of(starts_plan(*k, a), ls@[j]));
            }
            add_lines(all, ls, Ghost(x));
            add_lists(all, w, &a, Ghost(x));
        }
        i += 1;
    }
}

/// Adds the laws `more` to those of `all`.
fn add_lines(
    all: &mut Laws,
    more: Vec<IndexedLaw>,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        laws_given(x.0, x.1, x.2, *old(all)),
        forall|j: int| 0 <= j < more@.len() ==> line_given(x.0, x.1, x.2, #[trigger] more@[j]),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let ghost was = all.lines@;
    let mut more = more;
    all.lines.append(&mut more);
    proof {
        reveal(laws_given);
        assert forall|j: int| 0 <= j < all.lines@.len() implies line_given(
            x.0,
            x.1,
            x.2,
            #[trigger] all.lines@[j],
        ) by {
            if j < was.len() {
                assert(all.lines@[j] == was[j]);
            }
        }
    }
}

/// Adds the guarded laws `more` to those of `all`.
fn add_guarded(
    all: &mut Laws,
    more: Vec<GuardedLaw>,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        laws_given(x.0, x.1, x.2, *old(all)),
        forall|j: int| 0 <= j < more@.len() ==> guarded_given(x.0, x.1, x.2, #[trigger] more@[j]),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let ghost was = all.guarded@;
    let mut more = more;
    all.guarded.append(&mut more);
    proof {
        reveal(laws_given);
        assert forall|j: int| 0 <= j < all.guarded@.len() implies guarded_given(
            x.0,
            x.1,
            x.2,
            #[trigger] all.guarded@[j],
        ) by {
            if j < was.len() {
                assert(all.guarded@[j] == was[j]);
            }
        }
    }
}

/// Adds the law `o` to those of `all`.
fn add_once(
    all: &mut Laws,
    o: DistinctLaw,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        laws_given(x.0, x.1, x.2, *old(all)) && once_given(x.0, x.1, x.2, o),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    proof {
        reveal(laws_given);
    }
    all.onces.push(o);
}

/// **The law of a fact without a word**: such a fact only asks that a number is not below 0.
fn no_word(Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>) -> (l: IndexedLaw)
    ensures
        line_given(x.0, x.1, x.2, l),
{
    let zero = IndexSum { c: 0, d: 0, by: None };
    let l = IndexedLaw {
        count: IndexSum { c: 1, ..zero },
        line: IndexedWordSum { sum: zero, words: Vec::new() },
    };
    proof {
        reveal(line_given);
        reveal(law_holds);
        reveal(line_fits);
        assert forall|b: Seq<u8>, params: Seq<i64>, d: int| #[trigger]
            line_true(b, params, l.line, d) by {
            lemma_mul_basics(d);
        }
    }
    l
}

/// The laws of the GPUs' own counts are given: the engine sets the counts.
proof fn lemma_counts_given(k: PlanAsks, w: PlanBlockWriter, t: InvocationPlaces)
    ensures
        forall|c: CountLaw| #[trigger]
            count_law(k.names, k.params as int, c) ==> count_given(k, w, t, c),
{
    assert forall|c: CountLaw| #[trigger]
        count_law(k.names, k.params as int, c) implies count_given(k, w, t, c) by {
        assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
            block_meets(k, w, t, b, params, r) implies count_holds(params, c) by {
            lemma_count_met(k, w, params, r, c, (t, b));
        }
        reveal(count_given);
    }
}

/// One of them, of one block.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_count_met(
    k: PlanAsks,
    w: PlanBlockWriter,
    params: Seq<i64>,
    r: StepGives,
    c: CountLaw,
    at: (InvocationPlaces, Seq<u8>),
)
    requires
        count_law(k.names, k.params as int, c) && block_meets(k, w, at.0, at.1, params, r),
    ensures
        count_holds(params, c),
{
    let tokens = tokens_before(r.batch, r.batch.requests@.len() as int);
    assert(asks_ready(k, w, params, r)) by {
        reveal(block_meets);
        reveal(asks_met);
    }
    assert(counted(params, k.names, r.batch) && params.len() == k.params && tokens > 0) by {
        reveal(asks_ready);
    }
    assert(k.names.steps < params.len()) by {
        reveal(count_law);
    }
    reveal(counted);
    lemma_count_law(k.names, params, c, tokens);
}

/// **Every law of the plan's tables**, each true of every block that meets the asks.
pub fn plan_laws(k: &PlanAsks, w: &PlanBlockWriter, t: &InvocationPlaces) -> (all: Laws)
    requires
        asks_fit(*k, *w),
    ensures
        laws_given(*k, *w, *t, all),
{
    let ghost x = (*k, *w, *t);
    let nothing = no_word(Ghost(x));
    let mut all = Laws {
        lines: vec![nothing],
        onces: Vec::new(),
        guarded: Vec::new(),
        aparts: Vec::new(),
        pairs: Vec::new(),
        counts: count_laws(&k.names, k.params),
    };
    proof {
        reveal(laws_given);
        lemma_counts_given(*k, *w, *t);
    }
    add_units(&mut all, k, w, Ghost(x));
    add_starts(&mut all, k, w, Ghost(x));
    add_windows(&mut all, k, w, Ghost(x));
    add_places(&mut all, k, w, Ghost(x));
    let mut e: usize = 0;
    while e < k.cells.len()
        invariant
            asks_fit(*k, *w) && x == (*k, *w, *t),
            laws_given(*k, *w, *t, all),
        decreases k.cells@.len() - e,
    {
        let c = &k.cells[e];
        proof {
            lemma_cell_given(*k, *w, *t, e as int);
        }
        let ls = cell_laws(c);
        assert forall|j: int| 0 <= j < ls@.len() implies line_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(cell_law(k.cells@[e as int], ls@[j]));
        }
        add_lines(&mut all, ls, Ghost(x));
        if c.names.steps < c.params as u64 && c.pool < c.params as u64 {
            add_once(&mut all, cell_once(c), Ghost(x));
        }
        e += 1;
    }
    if let (Some(p), Some(at)) = (&k.picks, &t.picks) {
        if at.entries == p.w.entries {
            proof {
                lemma_pick_given(*k, *w, *t, *p);
            }
            let ls = pick_laws(p);
            assert forall|j: int| 0 <= j < ls@.len() implies line_given(
                x.0,
                x.1,
                x.2,
                #[trigger] ls@[j],
            ) by {
                assert(pick_law(*p, ls@[j]));
            }
            add_lines(&mut all, ls, Ghost(x));
            if p.names.picks < p.params as u64 {
                add_once(&mut all, pick_once(p), Ghost(x));
            }
        }
    }
    if let Some(f) = &k.feed {
        proof {
            lemma_feed_given(*k, *w, *t, *f);
        }
        let ls = feed_laws(f);
        assert forall|j: int| 0 <= j < ls@.len() implies line_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(feed_law(*f, ls@[j]));
        }
        add_lines(&mut all, ls, Ghost(x));
        let ls = feed_laws_if(f);
        assert forall|j: int| 0 <= j < ls@.len() implies guarded_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(feed_law_if(*f, ls@[j]));
        }
        add_guarded(&mut all, ls, Ghost(x));
    }
    let mut i: usize = 0;
    while i < k.values.len()
        invariant
            asks_fit(*k, *w) && x == (*k, *w, *t),
            laws_given(*k, *w, *t, all),
        decreases k.values@.len() - i,
    {
        proof {
            reveal(asks_fit);
            assert(k.values@[i as int].leaf < w.leaves_plan@.len());
            lemma_value_given(*k, *w, *t, i as int);
        }
        let v = &k.values[i];
        let p = LeafPlan {
            s: &w.leaves_plan[v.leaf],
            names: k.names,
            params: k.params,
            feed: if v.fed {
                w.feed_plan
            } else {
                None
            },
        };
        assert(p == leaf_plan(*k, w, *v));
        let ls = leaf_laws(&p, v.at);
        assert forall|j: int| 0 <= j < ls@.len() implies line_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(leaf_law(leaf_plan(*k, w, k.values@[i as int]), k.values@[i as int].at, ls@[j]));
        }
        add_lines(&mut all, ls, Ghost(x));
        let ls = class_laws(&p, v.at);
        assert forall|j: int| 0 <= j < ls@.len() implies line_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(class_law(
                leaf_plan(*k, w, k.values@[i as int]),
                k.values@[i as int].at,
                ls@[j],
            ));
        }
        add_lines(&mut all, ls, Ghost(x));
        let ls = leaf_laws_if(&p, v.at);
        assert forall|j: int| 0 <= j < ls@.len() implies guarded_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(leaf_law_if(
                leaf_plan(*k, w, k.values@[i as int]),
                k.values@[i as int].at,
                ls@[j],
            ));
        }
        add_guarded(&mut all, ls, Ghost(x));
        i += 1;
    }
    all
}

/// Adds the laws of the stores that are read through a window.
fn add_windows(
    all: &mut Laws,
    k: &PlanAsks,
    w: &PlanBlockWriter,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
)
    requires
        asks_fit(*k, *w) && x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *old(all)),
    ensures
        laws_given(x.0, x.1, x.2, *final(all)),
{
    let mut i: usize = 0;
    while i < k.windows.len()
        invariant
            asks_fit(*k, *w) && x.0 == *k && x.1 == *w && laws_given(x.0, x.1, x.2, *all),
        decreases k.windows@.len() - i,
    {
        proof {
            assert(window_fits(*k, *w, i as int)) by {
                reveal(asks_fit);
            }
            lemma_window_given(*k, *w, x.2, i as int);
        }
        let ls = window_laws(&k.windows[i].of);
        assert forall|j: int| 0 <= j < ls@.len() implies guarded_given(
            x.0,
            x.1,
            x.2,
            #[trigger] ls@[j],
        ) by {
            assert(window_law(k.windows@[i as int].of, ls@[j]));
        }
        add_guarded(all, ls, Ghost(x));
        i += 1;
    }
}

} // verus!
