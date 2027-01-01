//! **Attention over a request's last rows and over the entries of its closed blocks**
//! (`coral/attend-blocks`), by plain operations: each row that is read is its own key and value,
//! and the sum of the exponentials has one term more, the head's sink.
//!
//! What is read comes in [`BlockPiece`]s, and the softmax is made piece after piece. After any
//! number of them a [`SoFar`] has, with `T` for its `top` and `S` for the places that a row has
//! read: `whole = exp(sink - T) + sum over S of exp(score - T)`, and in `out` the same exponentials
//! times the rows that were read. What `T` is does not matter, for it falls out of the quotient: it
//! is the largest score so far, so that no exponential is above 1.
//!
//! The rows of a step stand in groups that read the same places, `[groups, rows of a group]`. **A
//! group is of one request**: a row adds 0 times what it does not read, so the numbers of another
//! request would have to be numbers for its sake.
use crate::builder::{same_element, same_shape, ModuleBuilder};
use crate::ir::{BinaryOperation, Element, Fold, Number, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::HloValue;
use crate::meaning::{HloMeaning, RunStart};
use crate::proofs::block_rounds::{PieceAt, RoundSizes, SoFarAt};
#[cfg(verus_keep_ghost)]
use crate::proofs::{block_attention::*, block_ends::*, block_places::*, block_rounds::*};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

pub mod codes;
pub mod groups;
pub mod kept;
pub(crate) mod window;
#[cfg(test)]
mod tests;

verus! {

/// Places that the rows of each group read, `K` of them, with `M` groups of `B` rows.
#[derive(Clone, Copy, Debug)]
pub struct BlockPiece {
    /// `[M, K, width]`: the kept rows as numbers. **Where no row of the group reads the place, or
    /// it is marked, anything may stand**: rows from before the window that lie in the same page
    /// too.
    pub keys: Val,
    /// `[M, B, K]`, truth values: the row reads the place.
    pub sees: Val,
    /// `[M, K]`, truth values: the place is there, and what was kept was no number. A row that
    /// reads one gets no number, and no other row does.
    pub marked: Option<Val>,
}

/// The softmax over what was read so far, in f32.
#[derive(Clone, Copy, Debug)]
pub struct SoFar {
    /// `[M, B, heads]`.
    pub top: Val,
    /// `[M, B, heads]`.
    pub whole: Val,
    /// `[M, B, heads, width]`.
    pub out: Val,
    /// `[M, B]`, truth values: the row has read a marked place.
    pub sick: Option<Val>,
}

/// A value in one run, if there is one.
pub(crate) open spec fn option_at(b: ModuleBuilder, v: Option<Val>, w: RunStart) -> Option<
    HloValue,
> {
    match v {
        None => None,
        Some(v) => Some(b.m(v)(w)),
    }
}

impl BlockPiece {
    /// Its values in one run.
    pub(crate) open spec fn at(self, b: ModuleBuilder, w: RunStart) -> PieceAt {
        PieceAt {
            keys: b.m(self.keys)(w),
            sees: b.m(self.sees)(w),
            marked: option_at(b, self.marked, w),
        }
    }

    /// The module has them.
    pub(crate) open spec fn there(self, b: ModuleBuilder) -> bool {
        &&& b.has(self.keys) && b.has(self.sees)
        &&& self.marked matches Some(v) ==> b.has(v)
    }
}

impl SoFar {
    /// Its values in one run.
    pub(crate) open spec fn at(self, b: ModuleBuilder, w: RunStart) -> SoFarAt {
        SoFarAt {
            top: b.m(self.top)(w),
            whole: b.m(self.whole)(w),
            out: b.m(self.out)(w),
            sick: option_at(b, self.sick, w),
        }
    }

    /// The module has them, of these sizes.
    pub(crate) open spec fn there(self, b: ModuleBuilder, z: RoundSizes) -> bool {
        &&& b.has(self.top) && b.type_of(self.top) == z.each()
        &&& b.has(self.whole) && b.type_of(self.whole) == z.each()
        &&& b.has(self.out) && b.type_of(self.out) == z.wide()
        &&& self.sick matches Some(v) ==> b.has(v) && b.type_of(v) == z.row()
    }
}

/// The sizes of the rows that ask, by the type of the query.
pub(crate) open spec fn asked_sizes(b: ModuleBuilder, query: Val) -> RoundSizes {
    let q = b.type_of(query).shape;
    RoundSizes {
        groups: q[0],
        rows: q[1],
        heads: q[2],
        width: q[3],
        places: 0,
        element: b.type_of(query).element,
    }
}

/// The same with the places of a piece.
pub(crate) open spec fn sizes_of(b: ModuleBuilder, query: Val, piece: BlockPiece) -> RoundSizes {
    RoundSizes { places: b.type_of(piece.keys).shape[1], ..asked_sizes(b, query) }
}

/// The sizes of what is divided at the end, for a result in `element`.
pub(crate) open spec fn left_sizes(
    b: ModuleBuilder,
    so_far: SoFar,
    element: Element,
) -> RoundSizes {
    let q = b.type_of(so_far.out).shape;
    RoundSizes { groups: q[0], rows: q[1], heads: q[2], width: q[3], places: 0, element }
}

/// The types of the query and of the piece are of these sizes.
pub(crate) open spec fn types_fit(
    b: ModuleBuilder,
    query: Val,
    piece: BlockPiece,
    z: RoundSizes,
) -> bool {
    &&& b.has(query) && piece.there(b) && 1 <= z.width <= i64::MAX
    &&& b.type_of(query).shape == z.wide().shape && b.type_of(query).element == z.element
    &&& b.type_of(piece.keys) == z.kept(z.element) && b.type_of(piece.sees) == z.seen()
    &&& piece.marked matches Some(v) ==> b.type_of(v) == z.there()
}

/// The module has all of these pieces.
pub(crate) open spec fn all_there(b: ModuleBuilder, pieces: Seq<BlockPiece>) -> bool {
    forall|k: int| 0 <= k < pieces.len() ==> (#[trigger] pieces[k]).there(b)
}

/// Their values in one run.
pub(crate) open spec fn pieces_at(b: ModuleBuilder, pieces: Seq<BlockPiece>, w: RunStart) -> Seq<
    PieceAt,
> {
    pieces.map_values(|p: BlockPiece| p.at(b, w))
}

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "attend-blocks", why })
}

/// Before anything is read: the sink alone, whose row is 0. `sink` is `[heads]` in f32, `query` is
/// `[M, B, heads, width]`.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn begin(b: &mut ModuleBuilder, query: Val, sink: Val) -> (r: Result<SoFar, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(query) ==> (r matches Ok(n) ==> {
            let z = asked_sizes(*old(b), query);
            &&& old(b).type_of(query).shape == z.wide().shape && n.there(*final(b), z)
            &&& forall|w: RunStart| #[trigger] n.at(*final(b), w) == begun(w, z, old(b).m(sink)(w))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let wide = slice_to_vec(b.shape(query));
    if wide.len() != 4 || !same_shape(b.shape(sink), &[wide[2]]) {
        return refuse("the queries are not [groups, rows, heads, width], or a head has no sink");
    }
    if !matches!(b.element(sink), Element::F32) {
        return refuse("the sinks are no f32");
    }
    let heads = [wide[0], wide[1], wide[2]];
    let top = b.broadcast(sink, &heads, &[2])?;
    let whole = b.constant(Number::Int(1), Element::F32, &heads)?;
    let out = b.constant(Number::Int(0), Element::F32, &wide)?;
    let n = SoFar { top, whole, out, sick: None };
    proof {
        if old(b).wf() && old(b).has(query) {
            let z = asked_sizes(*old(b), query);
            lemma_one_dimension();
            assert(old(b).type_of(query).shape =~= z.wide().shape);
            assert(wide@ =~= z.wide().shape);
            assert(heads@ =~= z.each().shape && n.there(*b, z));
            assert forall|w: RunStart| #[trigger]
                n.at(*b, w) == begun(w, z, old(b).m(sink)(w)) by {}
        }
    }
    Ok(n)
}

// ---------------------------------------------------------------- One round, step by step
/// What a round is of, for the promises of its steps: the sizes, and in each run the query, what
/// was before and the piece.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct RoundOf {
    /// The sizes.
    z: RoundSizes,
    /// The query.
    query: HloMeaning,
    /// What was before.
    s: spec_fn(RunStart) -> SoFarAt,
    /// The piece.
    p: spec_fn(RunStart) -> PieceAt,
}

impl RoundOf {
    /// The round of these values.
    spec fn of(b: ModuleBuilder, so_far: SoFar, query: Val, piece: BlockPiece) -> RoundOf {
        RoundOf {
            z: sizes_of(b, query, piece),
            query: b.m(query),
            s: |w: RunStart| so_far.at(b, w),
            p: |w: RunStart| piece.at(b, w),
        }
    }

    /// The kept rows made clean.
    spec fn clean(self) -> HloMeaning {
        |w: RunStart| clean_of(w, self.z, (self.p)(w))
    }

    /// The scores.
    spec fn score(self) -> HloMeaning {
        |w: RunStart| score_of(w, self.z, (self.query)(w), (self.p)(w))
    }

    /// What they are taken less of.
    spec fn now(self) -> HloMeaning {
        |w: RunStart| now_of(w, self.z, (self.query)(w), (self.s)(w), (self.p)(w))
    }

    /// The factor for what was before.
    spec fn less(self) -> HloMeaning {
        |w: RunStart| less_of(w, self.z, (self.query)(w), (self.s)(w), (self.p)(w))
    }

    /// The weights.
    spec fn power(self) -> HloMeaning {
        |w: RunStart| power_of(w, self.z, (self.query)(w), (self.s)(w), (self.p)(w))
    }

    /// All of it.
    spec fn next(self, w: RunStart) -> SoFarAt {
        round(w, self.z, (self.query)(w), (self.s)(w), (self.p)(w))
    }
}

/// Whether the query and the piece are of one size, and of the types that they are to be of.
fn fits(b: &ModuleBuilder, query: Val, piece: BlockPiece) -> (r: bool)
    ensures
        r ==> types_fit(*b, query, piece, sizes_of(*b, query, piece)),
{
    if !b.knows(query) || !b.knows(piece.keys) || !b.knows(piece.sees) {
        return false;
    }
    let (wide, keys) = (b.shape(query), b.shape(piece.keys));
    if wide.len() != 4 || keys.len() != 3 || keys[0] != wide[0] || keys[2] != wide[3] || wide[3]
        == 0 || wide[3] > i64::MAX as u64 {
        return false;
    }
    let marks = match piece.marked {
        None => true,
        Some(v) => b.knows(v) && same_element(b.element(v), Element::Bool) && same_shape(
            b.shape(v),
            &[wide[0], keys[1]],
        ),
    };
    let r = marks && same_element(b.element(query), b.element(piece.keys)) && same_element(
        b.element(piece.sees),
        Element::Bool,
    ) && same_shape(b.shape(piece.sees), &[wide[0], wide[1], keys[1]]);
    proof {
        let z = sizes_of(*b, query, piece);
        assert(wide@ =~= z.wide().shape && keys@ =~= z.kept(z.element).shape);
        assert([wide[0], wide[1], keys[1]]@ =~= z.seen().shape);
        assert([wide[0], keys[1]]@ =~= z.there().shape);
    }
    r
}

/// The kept rows with 0 at each place that nobody of the group reads, and at each that is marked:
/// 0 times no number would be none, in every row of the group.
fn cleaned(b: &mut ModuleBuilder, piece: BlockPiece, Ghost(o): Ghost<RoundOf>) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        old(b).has(piece.keys) && old(b).has(piece.sees),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let z = o.z;
            &&& old(b).wf() && piece.there(*old(b)) && old(b).type_of(piece.keys) == z.kept(
                z.element,
            )
            &&& old(b).type_of(piece.sees) == z.seen() && o.p == (|w: RunStart|
                piece.at(*old(b), w))
            &&& piece.marked matches Some(v) ==> old(b).type_of(v) == z.there()
        }) ==> (r matches Ok(v) ==> final(b).has_as(v, o.z.kept(o.z.element), o.clean())),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let keys = slice_to_vec(b.shape(piece.keys));
    if keys.len() != 3 {
        return refuse("the kept rows are not [groups, places, width]");
    }
    let element = b.element(piece.keys);
    proof {
        lemma_one_dimension();
        lemma_lengths_folded(o.z.groups, o.z.rows, o.z.places, o.z.width);
    }
    let read = b.reduce(Fold::Maximum, piece.sees, &[1])?;
    // By a choice and not by an "or": the mark of a place that nobody reads may be of another
    // request, and nothing is known of it.
    let none = match piece.marked {
        None => b.unary(UnaryOperation::Not, read)?,
        Some(marked) => {
            let yes = b.constant(Number::Int(1), Element::Bool, &[keys[0], keys[1]])?;
            b.select(read, marked, yes)?
        },
    };
    let none = b.broadcast(none, &keys, &[0, 1])?;
    let zero = b.constant(Number::Int(0), element, &keys)?;
    let clean = b.select(none, zero, piece.keys)?;
    proof {
        let z = o.z;
        if old(b).wf() && piece.there(*old(b)) && old(b).type_of(piece.keys) == z.kept(z.element)
            && old(b).type_of(piece.sees) == z.seen() && o.p == (|w: RunStart| piece.at(*old(b), w))
            && (piece.marked matches Some(v) ==> old(b).type_of(v) == z.there()) {
            assert([keys[0], keys[1]]@ =~= z.there().shape);
            assert forall|w: RunStart| #[trigger] b.m(clean)(w) == (o.clean())(w) by {
                assert((o.p)(w) == piece.at(*old(b), w));
                reveal(clean_of);
            }
            assert(b.m(clean) =~= o.clean());
        }
    }
    Ok(clean)
}

/// The scores of the clean rows for the queries.
fn scored(
    b: &mut ModuleBuilder,
    (query, clean): (Val, Val),
    scores: &[u64],
    width: u64,
    Ghost(o): Ghost<RoundOf>,
) -> (r: Result<Val, EmitError>)
    requires
        width <= i64::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let z = o.z;
            &&& old(b).wf() && scores@ == z.scored(z.element).shape && width == z.width
            &&& old(b).has_as(query, Ty { element: z.element, shape: z.wide().shape }, o.query)
            &&& old(b).has_as(clean, z.kept(z.element), o.clean())
        }) ==> (r matches Ok(v) ==> final(b).has_as(v, o.z.scored(Element::F32), o.score())),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        lemma_one_dimension();
        lemma_lengths_multiplied(o.z.groups, o.z.rows, o.z.heads, o.z.places, o.z.width);
    }
    let score = b.dot(query, clean, (&[0], &[0]), (&[3], &[2]), Element::F32)?;
    let width_of_all = b.constant(Number::Int(width as i64), Element::F32, scores)?;
    let by = b.unary(UnaryOperation::Rsqrt, width_of_all)?;
    let score = b.binary(BinaryOperation::Multiply, score, by)?;
    proof {
        let z = o.z;
        if old(b).wf() && scores@ == z.scored(z.element).shape && width == z.width && old(b).has_as(
            query,
            Ty { element: z.element, shape: z.wide().shape },
            o.query,
        ) && old(b).has_as(clean, z.kept(z.element), o.clean()) {
            assert forall|w: RunStart| #[trigger] b.m(score)(w) == (o.score())(w) by {
                assert(old(b).m(clean)(w) == clean_of(w, z, (o.p)(w)));
                reveal(score_of);
            }
            assert(b.m(score) =~= o.score());
        }
    }
    Ok(score)
}

/// What the scores are taken less of from here on, the factor by which the sums before grow
/// smaller, and the weight of each place.
fn weighed(
    b: &mut ModuleBuilder,
    (top, score, sees): (Val, Val, Val),
    scores: &[u64],
    Ghost(o): Ghost<RoundOf>,
) -> (r: Result<(Val, Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let z = o.z;
            &&& old(b).wf() && scores@ == z.scored(z.element).shape
            &&& old(b).has_as(top, z.each(), |w: RunStart| (o.s)(w).top)
            &&& old(b).has_as(score, z.scored(Element::F32), o.score())
            &&& old(b).has_as(sees, z.seen(), |w: RunStart| (o.p)(w).sees)
        }) ==> (r matches Ok((now, less, power)) ==> {
            &&& final(b).has_as(now, o.z.each(), o.now()) && final(b).has_as(
                less,
                o.z.each(),
                o.less(),
            )
            &&& final(b).has_as(power, o.z.scored(Element::F32), o.power())
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        lemma_one_dimension();
        lemma_lengths_folded(o.z.groups, o.z.rows, o.z.heads, o.z.places);
    }
    let ghost sees_given = sees;
    let sees = b.broadcast(sees, scores, &[0, 1, 3])?;
    // A place that the row does not read counts as `top`, which is among the numbers anyhow.
    let above = b.broadcast(top, scores, &[0, 1, 2])?;
    let masked = b.select(sees, score, above)?;
    let largest = b.reduce(Fold::Maximum, masked, &[3])?;
    let now = b.binary(BinaryOperation::Maximum, top, largest)?;
    let less = b.binary(BinaryOperation::Subtract, top, now)?;
    let less = b.unary(UnaryOperation::Exponential, less)?;
    let under = b.broadcast(now, scores, &[0, 1, 2])?;
    let power = b.binary(BinaryOperation::Subtract, score, under)?;
    let power = b.unary(UnaryOperation::Exponential, power)?;
    let nothing = b.constant(Number::Int(0), Element::F32, scores)?;
    let power = b.select(sees, power, nothing)?;
    proof {
        let z = o.z;
        if old(b).wf() && scores@ == z.scored(z.element).shape && old(b).has_as(
            top,
            z.each(),
            |w: RunStart| (o.s)(w).top,
        ) && old(b).has_as(score, z.scored(Element::F32), o.score()) && old(b).has_as(
            sees_given,
            z.seen(),
            |w: RunStart| (o.p)(w).sees,
        ) {
            assert forall|w: RunStart|
                #![trigger b.m(now)(w)]
                #![trigger b.m(less)(w)]
                #![trigger b.m(power)(w)]
                b.m(now)(w) == (o.now())(w) && b.m(less)(w) == (o.less())(w) && b.m(power)(w) == (
                o.power())(w) by {
                assert(old(b).m(score)(w) == score_of(w, z, (o.query)(w), (o.p)(w)));
                assert(old(b).m(top)(w) == (o.s)(w).top && old(b).m(sees_given)(w) == (o.p)(
                    w,
                ).sees);
                reveal(heads_see);
                reveal(now_of);
                reveal(less_of);
                reveal(power_of);
            }
            assert(b.m(now) =~= o.now() && b.m(less) =~= o.less() && b.m(power) =~= o.power());
        }
    }
    Ok((now, less, power))
}

/// The two sums with the piece's weights, and the weights times its rows.
fn summed(
    b: &mut ModuleBuilder,
    (whole, out): (Val, Val),
    (less, power, clean): (Val, Val, Val),
    (wide, element): (&[u64], Element),
    Ghost(o): Ghost<RoundOf>,
) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let z = o.z;
            &&& old(b).wf() && wide@ == z.wide().shape && element == z.element
            &&& old(b).has_as(whole, z.each(), |w: RunStart| (o.s)(w).whole)
            &&& old(b).has_as(out, z.wide(), |w: RunStart| (o.s)(w).out)
            &&& old(b).has_as(less, z.each(), o.less())
            &&& old(b).has_as(power, z.scored(Element::F32), o.power())
            &&& old(b).has_as(clean, z.kept(z.element), o.clean())
        }) ==> (r matches Ok((more, rows)) ==> {
            &&& final(b).has_as(more, o.z.each(), |w: RunStart| o.next(w).whole)
            &&& final(b).has_as(rows, o.z.wide(), |w: RunStart| o.next(w).out)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        lemma_one_dimension();
        lemma_lengths_folded(o.z.groups, o.z.rows, o.z.heads, o.z.places);
        lemma_lengths_multiplied(o.z.groups, o.z.rows, o.z.heads, o.z.places, o.z.width);
    }
    let more = b.binary(BinaryOperation::Multiply, whole, less)?;
    let added = b.reduce(Fold::Add, power, &[3])?;
    let more = b.binary(BinaryOperation::Add, more, added)?;
    let less_wide = b.broadcast(less, wide, &[0, 1, 2])?;
    let rows = b.binary(BinaryOperation::Multiply, out, less_wide)?;
    let weight = b.convert(power, element)?;
    let added = b.dot(weight, clean, (&[0], &[0]), (&[3], &[1]), Element::F32)?;
    let rows = b.binary(BinaryOperation::Add, rows, added)?;
    proof {
        let z = o.z;
        if old(b).wf() && wide@ == z.wide().shape && element == z.element && old(b).has_as(
            whole,
            z.each(),
            |w: RunStart| (o.s)(w).whole,
        ) && old(b).has_as(out, z.wide(), |w: RunStart| (o.s)(w).out) && old(b).has_as(
            less,
            z.each(),
            o.less(),
        ) && old(b).has_as(power, z.scored(Element::F32), o.power()) && old(b).has_as(
            clean,
            z.kept(z.element),
            o.clean(),
        ) {
            let (one, other) = (|w: RunStart| o.next(w).whole, |w: RunStart| o.next(w).out);
            assert forall|w: RunStart|
                #![trigger b.m(more)(w)]
                #![trigger b.m(rows)(w)]
                b.m(more)(w) == one(w) && b.m(rows)(w) == other(w) by {
                assert(old(b).m(whole)(w) == (o.s)(w).whole && old(b).m(out)(w) == (o.s)(w).out);
                assert(old(b).m(less)(w) == (o.less())(w) && old(b).m(power)(w) == (o.power())(w));
                assert(old(b).m(clean)(w) == (o.clean())(w));
            }
            assert(b.m(more) =~= one && b.m(rows) =~= other);
        }
    }
    Ok((more, rows))
}

/// Whether a row has read a marked place, this piece's among them.
fn sickened(
    b: &mut ModuleBuilder,
    before: Option<Val>,
    (sees, marked): (Val, Option<Val>),
    seen: &[u64],
    Ghost(o): Ghost<RoundOf>,
) -> (r: Result<Option<Val>, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let z = o.z;
            &&& old(b).wf() && seen@ == z.seen().shape
            &&& old(b).has_as(sees, z.seen(), |w: RunStart| (o.p)(w).sees)
            &&& marked matches Some(v) ==> old(b).has(v) && old(b).type_of(v) == z.there()
            &&& before matches Some(v) ==> old(b).has(v) && old(b).type_of(v) == z.row()
            &&& forall|w: RunStart| #[trigger] (o.p)(w).marked == option_at(*old(b), marked, w)
            &&& forall|w: RunStart| #[trigger] (o.s)(w).sick == option_at(*old(b), before, w)
        }) ==> (r matches Ok(v) ==> {
            &&& v matches Some(x) ==> final(b).has(x) && final(b).type_of(x) == o.z.row()
            &&& forall|w: RunStart| #[trigger] option_at(*final(b), v, w) == o.next(w).sick
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        lemma_one_dimension();
        lemma_lengths_folded(o.z.groups, o.z.rows, o.z.places, o.z.width);
    }
    let sick = match marked {
        None => before,
        Some(marked) => {
            let marked = b.broadcast(marked, seen, &[0, 2])?;
            let no = b.constant(Number::Int(0), Element::Bool, seen)?;
            let read = b.select(sees, marked, no)?;
            let any = b.reduce(Fold::Maximum, read, &[2])?;
            Some(
                match before {
                    None => any,
                    Some(before) => b.binary(BinaryOperation::Or, before, any)?,
                },
            )
        },
    };
    proof {
        let z = o.z;
        if old(b).wf() && seen@ == z.seen().shape && old(b).has_as(
            sees,
            z.seen(),
            |w: RunStart| (o.p)(w).sees,
        ) && (marked matches Some(v) ==> old(b).has(v) && old(b).type_of(v) == z.there()) && (
        before matches Some(v) ==> old(b).has(v) && old(b).type_of(v) == z.row()) && (forall|
            w: RunStart,
        | #[trigger]
            (o.p)(w).marked == option_at(*old(b), marked, w)) && (forall|w: RunStart| #[trigger]
            (o.s)(w).sick == option_at(*old(b), before, w)) {
            assert forall|w: RunStart| #[trigger] option_at(*b, sick, w) == o.next(w).sick by {
                assert((o.p)(w).marked == option_at(*old(b), marked, w));
                assert((o.s)(w).sick == option_at(*old(b), before, w));
                assert(old(b).m(sees)(w) == (o.p)(w).sees);
                reveal(sick_of);
            }
        }
    }
    Ok(sick)
}

/// `so_far` with the places of `piece` too.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn one_more(b: &mut ModuleBuilder, so_far: SoFar, query: Val, piece: BlockPiece) -> (r:
    Result<SoFar, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && so_far.there(*old(b), sizes_of(*old(b), query, piece)) ==> (r matches Ok(n)
            ==> {
            let z = sizes_of(*old(b), query, piece);
            &&& types_fit(*old(b), query, piece, z) && n.there(*final(b), z)
            &&& forall|w: RunStart| #[trigger]
                n.at(*final(b), w) == round(
                    w,
                    z,
                    old(b).m(query)(w),
                    so_far.at(*old(b), w),
                    piece.at(*old(b), w),
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !fits(b, query, piece) {
        return refuse("the queries, the kept rows and the truths are not of one size");
    }
    let (wide, keys) = (slice_to_vec(b.shape(query)), slice_to_vec(b.shape(piece.keys)));
    let element = b.element(piece.keys);
    let (scores, seen) = ([wide[0], wide[1], wide[2], keys[1]], [wide[0], wide[1], keys[1]]);
    let ghost was = *b;
    let ghost o = RoundOf::of(was, so_far, query, piece);
    let ghost given = was.wf() && so_far.there(was, o.z);
    proof {
        assert(scores@ =~= o.z.scored(o.z.element).shape && seen@ =~= o.z.seen().shape);
        if given {
            assert(was.m(so_far.top) =~= (|w: RunStart| (o.s)(w).top));
            assert(was.m(so_far.whole) =~= (|w: RunStart| (o.s)(w).whole));
            assert(was.m(so_far.out) =~= (|w: RunStart| (o.s)(w).out));
            assert(was.m(piece.sees) =~= (|w: RunStart| (o.p)(w).sees));
        }
    }
    let clean = cleaned(b, piece, Ghost(o))?;
    let score = scored(b, (query, clean), &scores, wide[3], Ghost(o))?;
    let (now, less, power) = weighed(b, (so_far.top, score, piece.sees), &scores, Ghost(o))?;
    let (whole, out) = summed(
        b,
        (so_far.whole, so_far.out),
        (less, power, clean),
        (&wide, element),
        Ghost(o),
    )?;
    let ghost mid = *b;
    proof {
        if given {
            assert forall|w: RunStart| #[trigger]
                (o.p)(w).marked == option_at(mid, piece.marked, w) by {}
            assert forall|w: RunStart| #[trigger]
                (o.s)(w).sick == option_at(mid, so_far.sick, w) by {}
        }
    }
    let sick = sickened(b, so_far.sick, (piece.sees, piece.marked), &seen, Ghost(o))?;
    let n = SoFar { top: now, whole, out, sick };
    proof {
        if given {
            assert forall|w: RunStart| #[trigger]
                n.at(*b, w) == round(
                    w,
                    o.z,
                    was.m(query)(w),
                    so_far.at(was, w),
                    piece.at(was, w),
                ) by {
                assert(option_at(*b, sick, w) == o.next(w).sick);
                assert(b.m(now)(w) == (o.now())(w));
                assert(b.m(whole)(w) == (|w: RunStart| o.next(w).whole)(w));
                assert(b.m(out)(w) == (|w: RunStart| o.next(w).out)(w));
            }
        }
    }
    Ok(n)
}

/// What the rows get, `[M * B, heads * width]` in `element`. A row that has read a marked place
/// gets no number: 0 / 0.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn end(b: &mut ModuleBuilder, so_far: SoFar, element: Element) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && so_far.there(*old(b), left_sizes(*old(b), so_far, element)) ==> (
        r matches Ok(v) ==> {
            let z = left_sizes(*old(b), so_far, element);
            &&& z.groups * z.rows <= u64::MAX && z.heads * z.width <= u64::MAX
            &&& final(b).has(v) && final(b).type_of(v) == laid_flat(z)
            &&& forall|w: RunStart| #[trigger]
                final(b).m(v)(w) == ended(w, z, so_far.at(*old(b), w))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let wide = slice_to_vec(b.shape(so_far.out));
    if wide.len() != 4 {
        return refuse("not [groups, rows, heads, width]");
    }
    let whole = b.broadcast(so_far.whole, &wide, &[0, 1, 2])?;
    let (over, under) = match so_far.sick {
        None => (so_far.out, whole),
        Some(sick) => {
            let sick = b.broadcast(sick, &wide, &[0, 1])?;
            let zero = b.constant(Number::Int(0), Element::F32, &wide)?;
            (b.select(sick, zero, so_far.out)?, b.select(sick, zero, whole)?)
        },
    };
    let made = b.binary(BinaryOperation::Divide, over, under)?;
    let made = b.convert(made, element)?;
    match (wide[0].checked_mul(wide[1]), wide[2].checked_mul(wide[3])) {
        (Some(rows), Some(length)) => {
            let v = b.reshape(made, &[rows, length])?;
            proof {
                let z = left_sizes(was, so_far, element);
                if was.wf() && so_far.there(was, z) {
                    assert([rows, length]@ =~= laid_flat(z).shape);
                    assert forall|w: RunStart| #[trigger]
                        b.m(v)(w) == ended(w, z, so_far.at(was, w)) by {
                        assert(b.m(over)(w) == halves_of(w, z, so_far.at(was, w)).0);
                        assert(b.m(under)(w) == halves_of(w, z, so_far.at(was, w)).1);
                    }
                }
            }
            Ok(v)
        },
        _ => refuse("more rows than there are numbers"),
    }
}

/// **What the loop over the pieces keeps**: behind the first `k` of them `so_far` is what the
/// rounds make of them, in every run.
#[verifier::opaque]
spec fn goes_on(
    (was, now): (ModuleBuilder, ModuleBuilder),
    (query, sink): (Val, Val),
    pieces: Seq<BlockPiece>,
    k: int,
    so_far: SoFar,
) -> bool {
    let z = asked_sizes(was, query);
    &&& so_far.there(now, z)
    &&& forall|i: int|
        0 <= i < k ==> types_fit(was, query, #[trigger] pieces[i], sizes_of(was, query, pieces[i]))
    &&& forall|w: RunStart| #[trigger]
        so_far.at(now, w) == rounds(
            w,
            z,
            (was.m(query)(w), was.m(sink)(w)),
            pieces_at(was, pieces.take(k), w),
        )
}

/// Before the first piece.
proof fn lemma_goes_on_from_the_begin(
    (was, now): (ModuleBuilder, ModuleBuilder),
    (query, sink): (Val, Val),
    pieces: Seq<BlockPiece>,
    so_far: SoFar,
)
    requires
        so_far.there(now, asked_sizes(was, query)),
        forall|w: RunStart| #[trigger]
            so_far.at(now, w) == begun(w, asked_sizes(was, query), was.m(sink)(w)),
    ensures
        goes_on((was, now), (query, sink), pieces, 0, so_far),
{
    reveal(goes_on);
    assert forall|w: RunStart| #[trigger]
        so_far.at(now, w) == rounds(
            w,
            asked_sizes(was, query),
            (was.m(query)(w), was.m(sink)(w)),
            pieces_at(was, pieces.take(0), w),
        ) by {}
}

/// And from one piece to the next.
proof fn lemma_goes_on_by_one(
    (was, mid, now): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (query, sink): (Val, Val),
    pieces: Seq<BlockPiece>,
    k: int,
    (so_far, next): (SoFar, SoFar),
)
    requires
        was.wf() && mid.grows(was) && was.has(query) && all_there(was, pieces),
        0 <= k < pieces.len() && goes_on((was, mid), (query, sink), pieces, k, so_far),
        ({
            let (p, z) = (pieces[k], sizes_of(mid, query, pieces[k]));
            &&& types_fit(mid, query, p, z) && next.there(now, z)
            &&& forall|w: RunStart| #[trigger]
                next.at(now, w) == round(w, z, mid.m(query)(w), so_far.at(mid, w), p.at(mid, w))
        }),
    ensures
        goes_on((was, now), (query, sink), pieces, k + 1, next),
{
    broadcast use ModuleBuilder::lemma_keeps;

    reveal(goes_on);
    let (p, z) = (pieces[k], asked_sizes(was, query));
    assert(p.there(was));
    assert(sizes_of(mid, query, p) == sizes_of(was, query, p));
    assert forall|i: int| 0 <= i < k + 1 implies types_fit(
        was,
        query,
        #[trigger] pieces[i],
        sizes_of(was, query, pieces[i]),
    ) by {}
    assert forall|w: RunStart| #[trigger]
        next.at(now, w) == rounds(
            w,
            z,
            (was.m(query)(w), was.m(sink)(w)),
            pieces_at(was, pieces.take(k + 1), w),
        ) by {
        let (ps, before) = (
            pieces_at(was, pieces.take(k + 1), w),
            pieces_at(was, pieces.take(k), w),
        );
        assert(p.at(mid, w) == p.at(was, w));
        assert(ps.last() == p.at(was, w) && ps.drop_last() =~= before);
        was.lemma_typed(p.keys, w);
        assert(so_far.at(mid, w) == rounds(w, z, (was.m(query)(w), was.m(sink)(w)), before));
    }
}

/// What it says behind the last piece.
proof fn lemma_gone_on(
    (was, now): (ModuleBuilder, ModuleBuilder),
    (query, sink): (Val, Val),
    pieces: Seq<BlockPiece>,
    so_far: SoFar,
)
    requires
        goes_on((was, now), (query, sink), pieces, pieces.len() as int, so_far),
    ensures
        so_far.there(now, asked_sizes(was, query)),
        forall|i: int|
            0 <= i < pieces.len() ==> types_fit(
                was,
                query,
                #[trigger] pieces[i],
                sizes_of(was, query, pieces[i]),
            ),
        forall|w: RunStart| #[trigger]
            so_far.at(now, w) == rounds(
                w,
                asked_sizes(was, query),
                (was.m(query)(w), was.m(sink)(w)),
                pieces_at(was, pieces, w),
            ),
{
    reveal(goes_on);
    assert(pieces.take(pieces.len() as int) =~= pieces);
}

/// `coral/attend-blocks` for the rows `query`, `[M, B, heads, width]`, over all `pieces`: the
/// window alone, or the window and entries. Together they have each place that a row reads once.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn attend(b: &mut ModuleBuilder, query: Val, sink: Val, pieces: &[BlockPiece]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(query) && old(b).has(sink) && all_there(*old(b), pieces@) ==> (
        r matches Ok(v) ==> {
            let z = asked_sizes(*old(b), query);
            &&& z.groups * z.rows <= u64::MAX && z.heads * z.width <= u64::MAX
            &&& final(b).has(v) && final(b).type_of(v) == laid_flat(z)
            &&& forall|k: int|
                0 <= k < pieces@.len() ==> types_fit(
                    *old(b),
                    query,
                    #[trigger] pieces@[k],
                    sizes_of(*old(b), query, pieces@[k]),
                )
            &&& forall|w: RunStart| #[trigger]
                final(b).m(v)(w) == attended_blocks(
                    w,
                    z,
                    (old(b).m(query)(w), old(b).m(sink)(w)),
                    pieces_at(*old(b), pieces@, w),
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let element = b.element(query);
    let mut so_far = begin(b, query, sink)?;
    let mut k: usize = 0;
    let ghost z = asked_sizes(was, query);
    let ghost given = was.wf() && was.has(query) && was.has(sink) && all_there(was, pieces@);
    proof {
        if given {
            lemma_goes_on_from_the_begin((was, *b), (query, sink), pieces@, so_far);
        }
    }
    while k < pieces.len()
        invariant
            k <= pieces@.len(),
            was == *old(b) && z == asked_sizes(was, query),
            was.wf() ==> b.grows(was),
            given == (was.wf() && was.has(query) && was.has(sink) && all_there(was, pieces@)),
            given ==> element == z.element && goes_on(
                (was, *b),
                (query, sink),
                pieces@,
                k as int,
                so_far,
            ),
        decreases pieces@.len() - k,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let ghost mid = *b;
        proof {
            if given {
                assert(pieces@[k as int].there(was));
                assert(so_far.there(mid, sizes_of(mid, query, pieces@[k as int]))) by {
                    reveal(goes_on);
                }
            }
        }
        let next = one_more(b, so_far, query, pieces[k])?;
        proof {
            if given {
                lemma_goes_on_by_one(
                    (was, mid, *b),
                    (query, sink),
                    pieces@,
                    k as int,
                    (so_far, next),
                );
            }
        }
        so_far = next;
        k += 1;
    }
    let ghost mid = *b;
    proof {
        if given {
            lemma_gone_on((was, mid), (query, sink), pieces@, so_far);
            assert(left_sizes(mid, so_far, element) == z);
        }
    }
    let v = end(b, so_far, element)?;
    proof {
        if given {
            assert forall|w: RunStart| #[trigger]
                b.m(v)(w) == attended_blocks(
                    w,
                    z,
                    (was.m(query)(w), was.m(sink)(w)),
                    pieces_at(was, pieces@, w),
                ) by {
                assert(so_far.at(mid, w) == rounds(
                    w,
                    z,
                    (was.m(query)(w), was.m(sink)(w)),
                    pieces_at(was, pieces@, w),
                ));
            }
        }
    }
    Ok(v)
}

} // verus!
