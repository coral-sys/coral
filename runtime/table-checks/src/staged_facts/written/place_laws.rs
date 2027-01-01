//! **The laws of a leaf whose values are the steps' positions** ([`place_laws`]). A kernel that
//! finds a request's tokens by their positions, and the kept ones by the lengths and starts of a
//! store of pages, needs the two to agree.
//!
//! With `S` the starts and `L` the lengths of the store, step `t` of batched request `s` has
//! position `t - S[s + 1] + L[s]`, and that is the word of the leaf's row `t`: two inequalities,
//! for each `t` and `s` with `S[s] <= t < S[s + 1]`. They hold for every leaf whose value is the
//! number of steps before the step (`places_in`), and for each store of the plan. Whether a leaf
//! has such values is the step rule's promise (`StepRule::is_place`). A word of the leaf holds 32
//! bits of the position. No request is longer than a store's `most_len`, so that is all of it.
//!
//! **The words stand in the order in which a contract writes them**, `L[s] - S[s + 1] + t <= pos[t]
//! && pos[t] <= L[s] - S[s + 1] + t`: `a <= b` is `b - a`, and nothing joins or sorts them. A fact
//! in another order is no law, and is evaluated on each block.
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{lemma_next_tokens, tokens_before};
use super::super::record_cells::BatchPages;
use super::super::record_writer::LeafWriteSpec;
use super::cell_laws::CellPlan;
#[cfg(verus_keep_ghost)]
use super::cell_laws::{cells_given, cells_known, counted, runs};
use super::guarded::{Flat, GuardedLaw, Spot, WordSum};
use super::leaf_laws::leaf_place;
use super::list_laws::{flat, one, three, two};
#[cfg(verus_keep_ghost)]
use super::{
    cells::lemma_store_counts,
    guarded::{
        flat_value, guarded_holds, guards_true, in_law, reach_fits, reach_value, spot_fits,
        spot_word,
    },
    laws::{IndexSum, WordPlace},
    leaf::{item_holds, leaf_word, leaf_written},
    leaf_laws::{lemma_leaf_place, place_is},
    list_laws::{lemma_points, place_point},
    window_laws::{counted_by, lemma_step_of, lemma_sum_1, lemma_sum_3},
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, word_of};
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use crate::frame_names::{batch_steps, lemma_batch_len, lemma_batch_steps};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_signed;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Outcome;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StepId, ValueId};
use coral_spec::model::eval::Env;
use vstd::prelude::*;

verus! {

/// What verified startup knows of the leaf, and of one store.
#[derive(Clone, Copy)]
pub struct PlacePlan<'a> {
    /// How the leaf is written.
    pub s: &'a LeafWriteSpec,
    /// The store.
    pub k: CellPlan,
}

/// If `x` fits a `u32` and there is a value `id`, that value is the one number `x`.
// verus-lint: allow(no-new-open-spec): the term that `places_in` is matched on
pub open spec fn place_at(env: Env, id: ValueId, x: int) -> bool {
    env.contains_key(id) && x <= u32::MAX ==> env[id] == Outcome::Ok(seq![x as real])
}

/// **The values of leaf `n` are the positions of the batch's steps**: new step `i` of batched
/// request `s` has the position `old + i`, where `old` is how many steps the request already has.
#[verifier::opaque]
pub open spec fn places_in(n: GraphNodeId, batch: Batch, env: Env) -> bool {
    forall|s: int, i: int| #[trigger]
        runs(batch, s, i) ==> place_at(
            env,
            ValueId { step: StepId((batch.requests@[s].first + i) as nat), node: n },
            batch.requests@[s].old + i,
        )
}

/// **What a record wrote into the leaf and into the store's tables, and what its owners gave.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn place_known(
    p: PlacePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    u: BatchPages,
    batch: Batch,
    env: Env,
) -> bool {
    cells_known(p.k, b, params, u, batch) && leaf_written(b, *p.s, batch, env) && places_in(
        p.s.node.den(),
        batch,
        env,
    )
}

/// `g` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn place_law(p: PlacePlan, g: GuardedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch, env: Env| #[trigger]
        place_known(p, b, params, u, batch, env) ==> guarded_holds(b, params, g)
}

// ---------------------------------------------------------------- The words
/// A block with what is known of it.
pub ghost struct PlaceLeft {
    /// Its bytes.
    pub b: Seq<u8>,
    /// The record's parameters.
    pub params: Seq<i64>,
    /// The pages of the batched requests.
    pub u: BatchPages<'static>,
    /// The batch.
    pub batch: Batch,
    /// The values.
    pub env: Env,
}

/// The block `l` is one that a record may leave.
// verus-lint: allow(no-new-open-spec): `place_known`, by one name
pub open spec fn place_left(p: PlacePlan, l: PlaceLeft) -> bool {
    place_known(p, l.b, l.params, l.u, l.batch, l.env)
}

/// The record has batch token `t` and batched request `s`.
// verus-lint: allow(no-new-open-spec): two ranges
pub open spec fn both_there(l: PlaceLeft, t: int, s: int) -> bool {
    0 <= t < tokens_before(l.batch, l.batch.requests@.len() as int) && 0 <= s
        < l.batch.requests@.len()
}

/// At `(t, s)` the word `w` lies in its table and is `v`. The second line gives the products of `v`
/// with the two factors that the laws have, 1 and -1.
// verus-lint: allow(no-new-open-spec): the block's bytes, which a writer fills
pub open spec fn spot_has_value(l: PlaceLeft, w: Spot, t: int, s: int, v: int) -> bool {
    &&& spot_fits(l.params, w, t, s) && spot_word(l.b, l.params, w, t, s) == v
    &&& 1 * v == v && (-1) * v == -v
}

/// Three words for the batched request that is coordinate 1: its start, the next start, and its
/// length.
#[verifier::opaque]
pub open spec fn store_spots(k: CellPlan) -> (Spot, Spot, Spot) {
    let at = |c: i64| Flat { c, x: 0, y: 1, by: None };
    (
        Spot { from: k.w.starts_at, kind: k.w.kind, room: (k.w.requests + 1) as u32, at: at(0) },
        Spot { from: k.w.starts_at, kind: k.w.kind, room: (k.w.requests + 1) as u32, at: at(1) },
        Spot { from: k.w.lens_at, kind: k.w.kind, room: k.w.requests, at: at(0) },
    )
}

/// The tables have room for the batch; the start of batched request `s`, the next start and its
/// length are words of the block.
proof fn lemma_store_counted(p: PlacePlan, l: PlaceLeft, s: int)
    requires
        place_left(p, l) && p.k.w.requests < u32::MAX && 0 <= s < l.batch.requests@.len(),
    ensures
        l.batch.requests@.len() <= p.k.w.requests,
        word_of(l.b, column_at(p.k.w.starts_at, p.k.w.kind, p.k.w.requests + 1), s)
            == tokens_before(l.batch, s),
        word_of(l.b, column_at(p.k.w.starts_at, p.k.w.kind, p.k.w.requests + 1), s + 1)
            == tokens_before(l.batch, s + 1),
        word_of(l.b, column_at(p.k.w.lens_at, p.k.w.kind, p.k.w.requests as int), s)
            == l.batch.requests@[s].old + l.batch.requests@[s].count,
{
    reveal(place_known);
    reveal(cells_known);
    assert(l.batch.requests@.len() <= p.k.w.requests) by {
        reveal(cells_given);
    }
    lemma_store_counts(l.b, p.k.w, l.u, l.batch, s);
}

/// **The store's words of batched request `s`.**
proof fn lemma_store_words(p: PlacePlan, l: PlaceLeft, t: int, s: int)
    requires
        place_left(p, l) && p.k.w.requests < u32::MAX && 0 <= s < l.batch.requests@.len(),
    ensures
        ({
            let (w, r, before) = (
                store_spots(p.k),
                l.batch.requests@[s],
                tokens_before(l.batch, s),
            );
            spot_has_value(l, w.0, t, s, before) && spot_has_value(l, w.1, t, s, before + r.count)
                && spot_has_value(l, w.2, t, s, r.old + r.count)
        }),
{
    lemma_store_counted(p, l, s);
    reveal(store_spots);
    let (w, r, before) = (p.k.w, l.batch.requests@[s], tokens_before(l.batch, s));
    lemma_next_tokens(l.batch, s);
    lemma_signed(t);
    lemma_signed(s);
    lemma_signed(before);
    lemma_signed(before + r.count);
    lemma_signed(r.old + r.count);
    let cs = column_at(w.starts_at, w.kind, w.requests + 1);
    assert(column_at(w.starts_at, w.kind, ((w.requests + 1) as u32) as int) == cs);
    assert(word_of(l.b, cs, s) == before);
    assert(word_of(l.b, cs, s + 1) == tokens_before(l.batch, s + 1));
    assert(word_of(l.b, column_at(w.lens_at, w.kind, w.requests as int), s) == r.old + r.count);
}

/// `at` is the leaf's word for the batch token that is coordinate 0.
#[verifier::opaque]
pub open spec fn leaf_spot(s: LeafWriteSpec, at: Spot) -> bool {
    &&& at.at.c == 0 && at.at.y == 0 && at.at.by is None && !s.picked_only
    &&& place_is(
        WordPlace {
            from: at.from,
            kind: at.kind,
            room: at.room,
            at: IndexSum { c: 0, d: at.at.x, by: None },
        },
        s,
        0,
    )
}

/// **The leaf's word for new step `i` of batched request `a` is the step's position**: the whole
/// value that the rule gave, since a `u32` holds the length of every request.
proof fn lemma_place_word(p: PlacePlan, l: PlaceLeft, at: Spot, w: (int, int), y: int)
    requires
        place_left(p, l) && leaf_spot(*p.s, at) && runs(l.batch, w.0, w.1),
    ensures
        spot_has_value(
            l,
            at,
            tokens_before(l.batch, w.0) + w.1,
            y,
            l.batch.requests@[w.0].old + w.1,
        ),
{
    let ((a, i), n) = (w, l.batch.requests@.len() as int);
    let (t, r) = (tokens_before(l.batch, a) + i, l.batch.requests@[a]);
    let steps = batch_steps(l.batch.den(), n);
    let id = ValueId { step: StepId((r.first + i) as nat), node: p.s.node.den() };
    l.batch.lemma_batch();
    lemma_batch_len(l.batch.den(), n);
    lemma_batch_steps(l.batch.den(), n, a, i);
    assert(item_holds(l.b, *p.s, t, steps[t], l.env)) by {
        reveal(place_known);
        reveal(leaf_written);
        reveal(leaf_spot);
    }
    assert(r.old + r.count <= p.k.most_len) by {
        reveal(place_known);
        reveal(cells_known);
        reveal(cells_given);
    }
    assert(place_at(l.env, id, r.old + i)) by {
        reveal(place_known);
        reveal(places_in);
    }
    reveal(item_holds);
    reveal(leaf_spot);
    let q = WordPlace {
        from: at.from,
        kind: at.kind,
        room: at.room,
        at: IndexSum { c: 0, d: at.at.x, by: None },
    };
    assert(p.s.elem_count > 0) by {
        reveal(place_is);
    }
    assert(leaf_word(l.b, *p.s, t, 0) as real == l.env[id]->Ok_0[0]);
    lemma_leaf_place(l.b, l.params, q, *p.s, 0, t);
    lemma_signed(y);
    lemma_signed(r.old + i);
}

/// `g` is this law: for each step of the record and each batched request that runs it, the leaf's
/// word `at` is not above the step's position (`above`), or not below it.
#[verifier::opaque]
pub open spec fn tie_is(k: CellPlan, at: Spot, above: bool, g: GuardedLaw) -> bool {
    let (start, end, len) = store_spots(k);
    let step: int = if above {
        1
    } else {
        -1
    };
    &&& g.n == counted_by(k.names.steps) && g.m == Some(counted_by(k.names.batched_requests))
        && g.guards@.len() == 2
    &&& g.guards@[0].sum == (Flat { c: 0, x: 1, y: 0, by: None }) && g.guards@[0].words@ == seq![
        (-1i64, start),
    ]
    &&& g.guards@[1].sum == (Flat { c: -1i64, x: -1i64, y: 0, by: None }) && g.guards@[1].words@
        == seq![(1i64, end)]
    &&& g.line.sum == (Flat { c: 0, x: step as i64, y: 0, by: None })
    &&& g.line.words@ == if above {
        seq![(1i64, len), (-1i64, end), (-1i64, at)]
    } else {
        seq![(1i64, at), (-1i64, len), (1i64, end)]
    }
}

/// The guards can be read, and where they hold, batch token `t` is a step of batched request `s`.
proof fn lemma_tie_guards(
    p: PlacePlan,
    l: PlaceLeft,
    at: Spot,
    x: (bool, GuardedLaw),
    t: int,
    s: int,
)
    requires
        place_left(p, l) && p.k.w.requests < u32::MAX && both_there(l, t, s) && tie_is(
            p.k,
            at,
            x.0,
            x.1,
        ),
    ensures
        forall|i: int|
            0 <= i < x.1.guards@.len() ==> reach_fits(l.params, #[trigger] x.1.guards@[i], t, s),
        guards_true(l.b, l.params, x.1, t, s) ==> runs(l.batch, s, t - tokens_before(l.batch, s)),
{
    reveal(tie_is);
    let g = x.1;
    lemma_store_words(p, l, t, s);
    lemma_signed(t);
    lemma_signed(s);
    lemma_sum_1(l.b, l.params, g.guards@[0], t, s);
    lemma_sum_1(l.b, l.params, g.guards@[1], t, s);
    if guards_true(l.b, l.params, g, t, s) {
        reveal(guards_true);
        assert(reach_value(l.b, l.params, g.guards@[0], t, s) >= 0 && reach_value(
            l.b,
            l.params,
            g.guards@[1],
            t,
            s,
        ) >= 0);
    }
}

/// **The law is true at batch token `t` and batched request `s`.**
proof fn lemma_tie_point(
    p: PlacePlan,
    l: PlaceLeft,
    at: Spot,
    x: (bool, GuardedLaw),
    t: int,
    s: int,
)
    requires
        place_left(p, l) && p.k.w.requests < u32::MAX && leaf_spot(*p.s, at) && both_there(l, t, s)
            && tie_is(p.k, at, x.0, x.1),
    ensures
        place_point(l.b, l.params, x.1, t, s),
{
    let i = t - tokens_before(l.batch, s);
    lemma_tie_guards(p, l, at, x, t, s);
    // Whichever batched request runs the step, its word lies in the leaf.
    let w = lemma_step_of(l.batch, l.batch.requests@.len() as int, t);
    lemma_place_word(p, l, at, w, s);
    if runs(l.batch, s, i) {
        lemma_place_word(p, l, at, (s, i), s);
    }
    lemma_store_words(p, l, t, s);
    lemma_signed(t);
    lemma_signed(s);
    lemma_signed(spot_word(l.b, l.params, at, t, s));
    reveal(tie_is);
    lemma_sum_3(l.b, l.params, x.1.line, t, s);
    reveal(place_point);
}

/// The two parameters have the number of the record's steps and of its batched requests.
proof fn lemma_tie_counts(p: PlacePlan, l: PlaceLeft)
    requires
        place_left(p, l) && p.k.names.steps < p.k.params && p.k.names.batched_requests < p.k.params,
    ensures
        p.k.names.steps < l.params.len() && flat_value(counted_by(p.k.names.steps), l.params, 0, 0)
            == tokens_before(l.batch, l.batch.requests@.len() as int),
        p.k.names.batched_requests < l.params.len() && flat_value(
            counted_by(p.k.names.batched_requests),
            l.params,
            0,
            0,
        ) == l.batch.requests@.len(),
{
    reveal(place_known);
    reveal(cells_known);
    reveal(cells_given);
    reveal(counted);
    lemma_signed(0);
    lemma_signed(l.params[p.k.names.steps as int] as int);
    lemma_signed(l.params[p.k.names.batched_requests as int] as int);
}

// ---------------------------------------------------------------- The laws
/// The law that the leaf's word `at` is not above the step's position (`above`), or not below it.
fn tie_law(p: &PlacePlan<'_>, at: Spot, above: bool) -> (g: GuardedLaw)
    requires
        p.k.w.requests < u32::MAX && p.k.names.steps < p.k.params && p.k.names.batched_requests
            < p.k.params && leaf_spot(*p.s, at),
    ensures
        place_law(*p, g),
{
    let (w, names) = (&p.k.w, &p.k.names);
    let start = Spot { from: w.starts_at, kind: w.kind, room: w.requests + 1, at: flat(0, 0, 1) };
    let end = Spot { from: w.starts_at, kind: w.kind, room: w.requests + 1, at: flat(1, 0, 1) };
    let len = Spot { from: w.lens_at, kind: w.kind, room: w.requests, at: flat(0, 0, 1) };
    let guards = two(
        WordSum { sum: flat(0, 1, 0), words: one((-1, start)) },
        WordSum { sum: flat(-1, -1, 0), words: one((1, end)) },
    );
    let line = if above {
        WordSum { sum: flat(0, 1, 0), words: three((1, len), (-1, end), (-1, at)) }
    } else {
        WordSum { sum: flat(0, -1, 0), words: three((1, at), (-1, len), (1, end)) }
    };
    let n = Flat { c: 0, x: 0, y: 0, by: Some((1, names.steps)) };
    let m = Some(Flat { c: 0, x: 0, y: 0, by: Some((1, names.batched_requests)) });
    let g = GuardedLaw { n, m, guards, line };
    proof {
        assert(tie_is(p.k, at, above, g)) by {
            reveal(tie_is);
            reveal(store_spots);
        }
        reveal(place_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch, env: Env|
         #[trigger]
            place_known(*p, b, params, u, batch, env) implies guarded_holds(b, params, g) by {
            let l = PlaceLeft { b, params, u, batch, env };
            lemma_tie_counts(*p, l);
            assert(g.n == counted_by(p.k.names.steps) && g.m == Some(
                counted_by(p.k.names.batched_requests),
            ));
            assert forall|t: int, s: int| #[trigger] in_law(params, g, t, s) implies place_point(
                b,
                params,
                g,
                t,
                s,
            ) by {
                lemma_tie_point(*p, l, at, (above, g), t, s);
            }
            lemma_points(b, params, g);
        }
    }
    g
}

/// **The laws that tie the leaf to the store**, once for a plan: the leaf's word is not above the
/// step's position, and not below it. None for a leaf of outputs, for one with more than one
/// element, or where no parameter counts the record.
pub fn place_laws(p: &PlacePlan<'_>) -> (r: Vec<GuardedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] place_law(*p, r@[i]),
{
    let (s, k) = (p.s, &p.k);
    let fits = !s.picked_only && s.elem_count == 1 && k.w.requests < u32::MAX && k.names.steps
        < k.params as u64 && k.names.batched_requests < k.params as u64;
    if !fits {
        return Vec::new();
    }
    let Some(w) = leaf_place(s, 0) else { return Vec::new() };
    let at = Spot { from: w.from, kind: w.kind, room: w.room, at: flat(0, w.at.d, 0) };
    assert(leaf_spot(*s, at)) by {
        reveal(leaf_spot);
        reveal(place_is);
    }
    two(tie_law(p, at, true), tie_law(p, at, false))
}

} // verus!
#[cfg(test)]
mod tests;
