//! **One piece more in the softmax over blocks** (`one_more` in `emit/blocks.rs`): what each value
//! of its chain has at one row, one head and one number, and that the three numbers which a row
//! goes on with are those of the places read so far, the piece's among them
//! (`lemma_round`). The arithmetic is in [`super::block_softmax`], and which numbers a fold reads
//! in [`super::block_places`].
//!
//! **What is taken for granted of a piece** (`piece_right`) is said of a kept row's numbers as they
//! stand in the array: how they were made is not asked. Of a place that no row of the group reads,
//! or that is marked, nothing is taken for granted, since the chain makes its numbers 0 before any
//! product sees them; and of one that no row reads its mark neither, which may be another
//! request's. Of the row itself: its query is numbers, and it reads no marked place.
//!
//! The rows of a group read the same places, so a key that another row of the group reads has to be
//! a number for this row's sake. A group is of one request, and what is said of a row is said only
//! where all rows of its request have numbers.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Fold, Number, Ty, UnaryOperation};
use crate::ir::Element;
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{block_places::*, block_softmax::*, indices::lemma_folded_sum, rows::real_of};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::lemma_real_mul_assoc,
    linalg::{lemma_xdot, xdot},
    real::*,
    sum::*,
    vector::*,
};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The chain
/// The sizes of a piece and of the rows that read it.
pub ghost struct RoundSizes {
    /// Groups.
    pub groups: u64,
    /// Rows of a group.
    pub rows: u64,
    /// Heads on this chip.
    pub heads: u64,
    /// Numbers of a kept row, and of a head's query.
    pub width: u64,
    /// Places of the piece.
    pub places: u64,
    /// The format of the queries and of the kept rows.
    pub element: Element,
}

impl RoundSizes {
    /// A number for each head of each row.
    pub(crate) open spec fn each(self) -> Ty {
        Ty { element: Element::F32, shape: seq![self.groups, self.rows, self.heads] }
    }

    /// One for each number of a head's result.
    pub(crate) open spec fn wide(self) -> Ty {
        Ty { element: Element::F32, shape: seq![self.groups, self.rows, self.heads, self.width] }
    }

    /// One for each place that a head reads, in this format.
    pub(crate) open spec fn scored(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.groups, self.rows, self.heads, self.places] }
    }

    /// The kept rows, in this format.
    pub(crate) open spec fn kept(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.groups, self.places, self.width] }
    }

    /// A truth value for each place of a group.
    pub(crate) open spec fn there(self) -> Ty {
        Ty { element: Element::Bool, shape: seq![self.groups, self.places] }
    }

    /// One for each place of each row.
    pub(crate) open spec fn seen(self) -> Ty {
        Ty { element: Element::Bool, shape: seq![self.groups, self.rows, self.places] }
    }

    /// One for each row.
    pub(crate) open spec fn row(self) -> Ty {
        Ty { element: Element::Bool, shape: seq![self.groups, self.rows] }
    }
}

/// A piece in one run.
pub ghost struct PieceAt {
    /// The kept rows.
    pub keys: HloValue,
    /// Whether a row reads a place.
    pub sees: HloValue,
    /// Whether a place is marked.
    pub marked: Option<HloValue>,
}

/// What stands behind some pieces, in one run.
pub ghost struct SoFarAt {
    /// What each score is taken less of.
    pub top: HloValue,
    /// The sums of the exponentials.
    pub whole: HloValue,
    /// The same times the kept rows.
    pub out: HloValue,
    /// Whether a row has read a marked place.
    pub sick: Option<HloValue>,
}

/// The places whose numbers no product may see: nobody of the group reads them, or they are marked.
pub(crate) open spec fn none_of(w: RunStart, z: RoundSizes, p: PieceAt) -> HloValue {
    let to = z.there();
    let read = reduce(w, Fold::Maximum, seq![1usize], p.sees, to);
    match p.marked {
        None => unary(w, UnaryOperation::Not, read, to),
        Some(marked) => select(w, read, marked, constant(w, Number::Int(1), to), to),
    }
}

/// The kept rows with 0 there.
#[verifier::opaque]
pub(crate) open spec fn clean_of(w: RunStart, z: RoundSizes, p: PieceAt) -> HloValue {
    let to = z.kept(z.element);
    select(
        w,
        broadcast(w, seq![0usize, 1], none_of(w, z, p), z.kept(Element::Bool)),
        constant(w, Number::Int(0), to),
        p.keys,
        to,
    )
}

/// The scores.
#[verifier::opaque]
pub(crate) open spec fn score_of(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    p: PieceAt,
) -> HloValue {
    let to = z.scored(Element::F32);
    let sums = dot(
        w,
        (seq![0usize], seq![0usize]),
        (seq![3usize], seq![2usize]),
        query,
        clean_of(w, z, p),
        to,
    );
    let by = unary(w, UnaryOperation::Rsqrt, constant(w, Number::Int(z.width as i64), to), to);
    binary(w, BinaryOperation::Multiply, sums, by, to)
}

/// Whether a head reads a place: whether its row does.
#[verifier::opaque]
pub(crate) open spec fn heads_see(w: RunStart, z: RoundSizes, p: PieceAt) -> HloValue {
    broadcast(w, seq![0usize, 1, 3], p.sees, z.scored(Element::Bool))
}

/// What each score is taken less of behind the piece.
#[verifier::opaque]
pub(crate) open spec fn now_of(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
) -> HloValue {
    let to = z.scored(Element::F32);
    let masked = select(
        w,
        heads_see(w, z, p),
        score_of(w, z, query, p),
        broadcast(w, seq![0usize, 1, 2], s.top, to),
        to,
    );
    binary(
        w,
        BinaryOperation::Maximum,
        s.top,
        reduce(w, Fold::Maximum, seq![3usize], masked, z.each()),
        z.each(),
    )
}

/// The factor by which what was summed before grows smaller.
#[verifier::opaque]
pub(crate) open spec fn less_of(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
) -> HloValue {
    unary(
        w,
        UnaryOperation::Exponential,
        binary(w, BinaryOperation::Subtract, s.top, now_of(w, z, query, s, p), z.each()),
        z.each(),
    )
}

/// The exponentials of the scores of what is read, and 0 at every other place.
#[verifier::opaque]
pub(crate) open spec fn power_of(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
) -> HloValue {
    let to = z.scored(Element::F32);
    let under = broadcast(w, seq![0usize, 1, 2], now_of(w, z, query, s, p), to);
    let less = binary(w, BinaryOperation::Subtract, score_of(w, z, query, p), under, to);
    select(
        w,
        heads_see(w, z, p),
        unary(w, UnaryOperation::Exponential, less, to),
        constant(w, Number::Int(0), to),
        to,
    )
}

/// The same in the format of the kept rows.
pub(crate) open spec fn weight_of(w: RunStart, z: RoundSizes, power: HloValue) -> HloValue {
    if z.element == Element::F32 {
        power
    } else {
        convert(w, power, z.scored(z.element))
    }
}

/// Whether a row has read a marked place, this piece's among them.
#[verifier::opaque]
pub(crate) open spec fn sick_of(
    w: RunStart,
    z: RoundSizes,
    before: Option<HloValue>,
    p: PieceAt,
) -> Option<HloValue> {
    match p.marked {
        None => before,
        Some(marked) => {
            let read = select(
                w,
                p.sees,
                broadcast(w, seq![0usize, 2], marked, z.seen()),
                constant(w, Number::Int(0), z.seen()),
                z.seen(),
            );
            let any = reduce(w, Fold::Maximum, seq![2usize], read, z.row());
            Some(
                match before {
                    None => any,
                    Some(own) => binary(w, BinaryOperation::Or, own, any, z.row()),
                },
            )
        },
    }
}

/// **What `one_more` gives.**
pub(crate) open spec fn round(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
) -> SoFarAt {
    let (less, power) = (less_of(w, z, query, s, p), power_of(w, z, query, s, p));
    let whole = binary(w, BinaryOperation::Multiply, s.whole, less, z.each());
    let out = binary(
        w,
        BinaryOperation::Multiply,
        s.out,
        broadcast(w, seq![0usize, 1, 2], less, z.wide()),
        z.wide(),
    );
    let added = dot(
        w,
        (seq![0usize], seq![0usize]),
        (seq![3usize], seq![1usize]),
        weight_of(w, z, power),
        clean_of(w, z, p),
        z.wide(),
    );
    SoFarAt {
        top: now_of(w, z, query, s, p),
        whole: binary(
            w,
            BinaryOperation::Add,
            whole,
            reduce(w, Fold::Add, seq![3usize], power, z.each()),
            z.each(),
        ),
        out: binary(w, BinaryOperation::Add, out, added, z.wide()),
        sick: sick_of(w, z, s.sick, p),
    }
}

// ---------------------------------------------------------------- What is taken for granted
/// One head of one row, on one chip.
pub ghost struct HeadAt {
    /// The chip.
    pub c: int,
    /// The group.
    pub m: int,
    /// The row of the group.
    pub b: int,
    /// The head.
    pub h: int,
}

/// A truth value.
// verus-lint: allow(no-new-open-spec): a word of the statement
pub open spec fn is_truth(n: HloNum) -> bool {
    n == HloNum::Int(0) || n == HloNum::Int(1)
}

/// The number at an index of two, of three and of four, by name: a list written out cannot stand
/// where Verus is told what to look for.
// verus-lint: allow(no-new-open-spec): an index by its numbers
pub open spec fn at2(v: HloValue, c: int, i: int, j: int) -> HloNum {
    (v.at)(c, seq![i, j])
}

/// Of three.
// verus-lint: allow(no-new-open-spec): an index by its numbers
pub open spec fn at3(v: HloValue, c: int, i: int, j: int, k: int) -> HloNum {
    (v.at)(c, seq![i, j, k])
}

/// Of four.
// verus-lint: allow(no-new-open-spec): an index by its numbers
pub open spec fn at4(v: HloValue, c: int, i: int, j: int, k: int, e: int) -> HloNum {
    (v.at)(c, seq![i, j, k, e])
}

/// Place `k` is marked.
pub(crate) open spec fn is_marked(p: PieceAt, c: int, m: int, k: int) -> bool {
    p.marked matches Some(v) && at2(v, c, m, k) == HloNum::Int(1)
}

/// Some row of the group reads place `k`.
pub(crate) open spec fn is_read(z: RoundSizes, p: PieceAt, c: int, m: int, k: int) -> bool {
    exists|b: int| 0 <= b < z.rows && #[trigger] at3(p.sees, c, m, b, k) == HloNum::Int(1)
}

/// The types and the sizes fit, and the head is one of them.
pub(crate) open spec fn sized(z: RoundSizes, query: HloValue, p: PieceAt, at: HeadAt) -> bool {
    &&& float_format(z.element) && 1 <= z.width <= i64::MAX
    &&& 0 <= at.m < z.groups && 0 <= at.b < z.rows && 0 <= at.h < z.heads
    &&& query.ty == (Ty { element: z.element, shape: z.wide().shape })
    &&& p.keys.ty == z.kept(z.element) && p.sees.ty == z.seen()
    &&& p.marked matches Some(v) ==> v.ty == z.there()
}

/// **What a piece has to be for the rows of group `at.m`, and for the head's own row**: the truth
/// values are known, the marks at each place that some row of the group reads; such a place has
/// numbers if it is not marked; the row reads no marked place; and its query is numbers.
#[verifier::opaque]
pub(crate) open spec fn piece_right(
    z: RoundSizes,
    query: HloValue,
    p: PieceAt,
    at: HeadAt,
) -> bool {
    let (c, m) = (at.c, at.m);
    &&& forall|b: int, k: int|
        0 <= b < z.rows && 0 <= k < z.places ==> is_truth(#[trigger] at3(p.sees, c, m, b, k))
    &&& p.marked matches Some(v) ==> forall|k: int|
        0 <= k < z.places && is_read(z, p, c, m, k) ==> is_truth(#[trigger] at2(v, c, m, k))
    &&& forall|k: int, e: int|
        0 <= k < z.places && 0 <= e < z.width && is_read(z, p, c, m, k) && !is_marked(p, c, m, k)
            ==> (#[trigger] at3(p.keys, c, m, k, e)) is Real
    &&& forall|k: int|
        0 <= k < z.places && (#[trigger] at3(p.sees, c, m, at.b, k)) == HloNum::Int(1)
            ==> !is_marked(p, c, m, k)
    &&& forall|e: int| 0 <= e < z.width ==> (#[trigger] at4(query, c, m, at.b, at.h, e)) is Real
}

/// The head's query.
pub(crate) open spec fn query_at(z: RoundSizes, query: HloValue, at: HeadAt) -> Tensor {
    Seq::new(z.width as nat, |e: int| real_of((query.at)(at.c, seq![at.m, at.b, at.h, e])))
}

/// The kept row at place `k`.
pub(crate) open spec fn key_at(z: RoundSizes, p: PieceAt, at: HeadAt, k: int) -> Tensor {
    Seq::new(z.width as nat, |e: int| real_of((p.keys.at)(at.c, seq![at.m, k, e])))
}

/// **What the piece shows the row.**
pub(crate) open spec fn shown(z: RoundSizes, p: PieceAt, at: HeadAt) -> ShownPlaces {
    ShownPlaces {
        many: z.places as int,
        sees: |k: int| (p.sees.at)(at.c, seq![at.m, at.b, k]) == HloNum::Int(1),
        key: |k: int| key_at(z, p, at, k),
    }
}

/// The score of a kept row for a query: the operator's, before the exponential.
// verus-lint: allow(no-new-open-spec): a word of the statement
pub open spec fn scores(q: Tensor, width: u64) -> spec_fn(Tensor) -> real {
    |x: Tensor| xdot(q, x) / root(2, width as real)->Some_0
}

/// Number `e` of a kept row.
// verus-lint: allow(no-new-open-spec): a word of the statement
pub open spec fn number_of(e: int) -> spec_fn(Tensor) -> real {
    |x: Tensor| x[e]
}

/// **What a head's row goes on with is that of the places `ps`**: its three numbers are known and
/// are theirs, for number `e` of the result, and it has read no marked place.
#[verifier::opaque]
pub(crate) open spec fn so_far_is(
    s: SoFarAt,
    at: HeadAt,
    e: int,
    ps: Seq<ShownPlaces>,
    (score, sink): (spec_fn(Tensor) -> real, real),
) -> bool {
    let i = seq![at.m, at.b, at.h];
    let (top, whole, out) = (
        (s.top.at)(at.c, i),
        (s.whole.at)(at.c, i),
        (s.out.at)(at.c, i.push(e)),
    );
    &&& top is Real && whole is Real && out is Real
    &&& tallied(
        ps,
        (score, number_of(e)),
        sink,
        SoftmaxTally { top: real_of(top), whole: real_of(whole), out: real_of(out) },
    )
    &&& s.sick matches Some(v) ==> (v.at)(at.c, seq![at.m, at.b]) == HloNum::Int(0)
}

// ---------------------------------------------------------------- Folds of truth values and maxima
/// The largest of some truth values: 1 if one is.
proof fn lemma_any(g: spec_fn(int) -> HloNum, n: int)
    requires
        0 <= n && forall|k: int| 0 <= k < n ==> is_truth(#[trigger] g(k)),
    ensures
        is_truth(folded(Fold::Maximum, Element::Bool, g, n)),
        folded(Fold::Maximum, Element::Bool, g, n) == HloNum::Int(1) <==> exists|k: int|
            0 <= k < n && #[trigger] g(k) == HloNum::Int(1),
    decreases n,
{
    reveal(neutral);
    reveal(two);
    reveal(two_integers);
    if n == 1 {
        assert(is_truth(g(0)));
    } else if n > 1 {
        lemma_any(g, n - 1);
        assert(is_truth(g(n - 1)));
        let before = folded(Fold::Maximum, Element::Bool, g, n - 1);
        if before == HloNum::Int(1) {
            let k = choose|k: int| 0 <= k < n - 1 && #[trigger] g(k) == HloNum::Int(1);
            assert(0 <= k < n && g(k) == HloNum::Int(1));
        }
    }
}

/// The largest of some numbers is a number; of none it is less than any.
proof fn lemma_largest(e: Element, g: spec_fn(int) -> HloNum, n: int)
    requires
        float_format(e) && 0 <= n,
        forall|k: int| 0 <= k < n ==> (#[trigger] g(k)) is Real,
    ensures
        folded(Fold::Maximum, e, g, n) is Real || (n == 0 && folded(Fold::Maximum, e, g, n)
            == HloNum::Low),
    decreases n,
{
    reveal(neutral);
    reveal(two);
    reveal(two_reals);
    if n == 1 {
        assert(g(0) is Real);
    } else if n > 1 {
        lemma_largest(e, g, n - 1);
        assert(g(n - 1) is Real);
    }
}

/// "Not" of a truth value.
proof fn lemma_not_truth(a: HloNum)
    requires
        is_truth(a),
    ensures
        one(UnaryOperation::Not, Element::Bool, a) == HloNum::Int(
            if a == HloNum::Int(1) {
                0
            } else {
                1
            },
        ),
{
    reveal(one);
}

/// Neither of two.
proof fn lemma_none_or_none()
    ensures
        two(BinaryOperation::Or, Element::Bool, HloNum::Int(0), HloNum::Int(0)) == HloNum::Int(0),
{
    reveal(two);
    reveal(two_integers);
    assert(0u64 | 0u64 == 0u64) by (bit_vector);
}

// ---------------------------------------------------------------- The kept rows, made clean
/// Whether nobody may see place `k`'s numbers.
proof fn lemma_none_at(w: RunStart, z: RoundSizes, query: HloValue, p: PieceAt, at: HeadAt, k: int)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at) && 0 <= k < z.places,
    ensures
        (none_of(w, z, p).at)(at.c, seq![at.m, k]) == HloNum::Int(
            if is_read(z, p, at.c, at.m, k) && !is_marked(p, at.c, at.m, k) {
                0
            } else {
                1
            },
        ),
{
    reveal(piece_right);
    let (c, m, i) = (at.c, at.m, seq![at.m, k]);
    let g = |b: int| (p.sees.at)(c, seq![m, b, k]);
    let read = reduce(w, Fold::Maximum, seq![1usize], p.sees, z.there());
    lemma_fold_middle(Fold::Maximum, (w, c), p.sees, z.there(), (m, k));
    assert forall|b: int| 0 <= b < z.rows implies is_truth(#[trigger] g(b)) by {
        assert(is_truth(at3(p.sees, c, m, b, k)));
    }
    lemma_any(g, z.rows as int);
    assert((read.at)(c, i) == folded(Fold::Maximum, Element::Bool, g, z.rows as int));
    assert(is_read(z, p, c, m, k) <==> exists|b: int|
        0 <= b < z.rows && #[trigger] g(b) == HloNum::Int(1)) by {
        if is_read(z, p, c, m, k) {
            let b = choose|b: int|
                0 <= b < z.rows && #[trigger] at3(p.sees, c, m, b, k) == HloNum::Int(1);
            assert(g(b) == HloNum::Int(1));
        }
        if exists|b: int| 0 <= b < z.rows && #[trigger] g(b) == HloNum::Int(1) {
            let b = choose|b: int| 0 <= b < z.rows && #[trigger] g(b) == HloNum::Int(1);
            assert(at3(p.sees, c, m, b, k) == HloNum::Int(1));
        }
    }
    lemma_not_truth((read.at)(c, i));
    reveal(select);
    reveal(number);
    if let Some(v) = p.marked {
        if is_read(z, p, c, m, k) {
            assert(is_truth(at2(v, c, m, k)));
        }
    }
}

/// **Every number that a product sees is a number**: the kept row's where a row of the group reads
/// the place and it is not marked, and 0 elsewhere.
proof fn lemma_clean_at(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    p: PieceAt,
    at: HeadAt,
    (k, e): (int, int),
)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at),
        0 <= k < z.places && 0 <= e < z.width,
    ensures
        (clean_of(w, z, p).at)(at.c, seq![at.m, k, e]) is Real,
        (shown(z, p, at).sees)(k) ==> (clean_of(w, z, p).at)(at.c, seq![at.m, k, e])
            == HloNum::Real(key_at(z, p, at, k)[e]),
{
    let (c, m, i) = (at.c, at.m, seq![at.m, k, e]);
    lemma_none_at(w, z, query, p, at, k);
    let dims = seq![0usize, 1];
    assert(Seq::new(dims.len(), |d: int| i[dims[d] as int]) =~= seq![m, k]);
    reveal(clean_of);
    reveal(select);
    reveal(number);
    assert(0i64 as real == 0real);
    reveal(piece_right);
    if at3(p.sees, c, m, at.b, k) == HloNum::Int(1) {
        assert(is_read(z, p, c, m, k));
    }
    if is_read(z, p, c, m, k) && !is_marked(p, c, m, k) {
        assert(at3(p.keys, c, m, k, e) is Real);
    }
}

// ---------------------------------------------------------------- The scores
/// The root of the width is above 0.
proof fn lemma_root_of_width(width: u64)
    requires
        1 <= width,
    ensures
        root(2, width as real) matches Some(r) && r > 0real,
{
    lemma_root_exists(width as real);
    let r = root(2, width as real)->Some_0;
    lemma_root(2, width as real, r);
    lemma_square(r);
    assert(0real * 0real == 0real);
}

/// **A place that the row reads has the operator's score**, and every other place has a number.
proof fn lemma_score_at(w: RunStart, z: RoundSizes, query: HloValue, p: PieceAt, at: HeadAt, k: int)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at) && 0 <= k < z.places,
    ensures
        (score_of(w, z, query, p).at)(at.c, seq![at.m, at.b, at.h, k]) is Real,
        (shown(z, p, at).sees)(k) ==> (score_of(w, z, query, p).at)(at.c, seq![at.m, at.b, at.h, k])
            == HloNum::Real(scores(query_at(z, query, at), z.width)(key_at(z, p, at, k))),
{
    let (c, m, b, h) = (at.c, at.m, at.b, at.h);
    let (to, clean) = (z.scored(Element::F32), clean_of(w, z, p));
    let (q, x) = (query_at(z, query, at), key_at(z, p, at, k));
    assert(clean.ty == z.kept(z.element)) by {
        reveal(clean_of);
        reveal(select);
    }
    lemma_scores_at((w, c), (query, clean), to, (m, b, h, k));
    let g = |e: int|
        two(
            BinaryOperation::Multiply,
            Element::F32,
            (query.at)(c, seq![m, b, h, e]),
            (clean.at)(c, seq![m, k, e]),
        );
    let f = |e: int| q[e] * real_of((clean.at)(c, seq![m, k, e]));
    assert forall|e: int| 0 <= e < z.width implies #[trigger] g(e) == HloNum::Real(f(e)) by {
        lemma_clean_at(w, z, query, p, at, (k, e));
        reveal(piece_right);
        assert(at4(query, c, m, b, h, e) is Real);
        reveal(two);
        reveal(two_reals);
    }
    lemma_folded_sum(Element::F32, g, f, z.width as int);
    lemma_root_of_width(z.width);
    let r = root(2, z.width as real)->Some_0;
    let sum = sum_range(f, 0, z.width as int);
    assert((score_of(w, z, query, p).at)(c, seq![m, b, h, k]) == HloNum::Real(sum * (1real / r)))
        by {
        reveal(score_of);
        reveal(number);
        reveal(one);
        reveal(two);
        reveal(two_reals);
        assert((z.width as i64) as real == z.width as real);
    }
    if (shown(z, p, at).sees)(k) {
        let own = |e: int| q[e] * x[e];
        assert forall|e: int| 0 <= e < z.width implies #[trigger] f(e) == own(e) by {
            lemma_clean_at(w, z, query, p, at, (k, e));
        }
        lemma_sum_range_ext(f, own, 0, z.width as int);
        lemma_xdot(q, x);
        assert(q.len() == z.width && xdot(q, x) == sum);
        let part = 1real / r;
        lemma_quotient_times(1real, r);
        lemma_real_mul_assoc(sum, part, r);
        lemma_quotient_multiple(sum * part, r);
    }
}

// ---------------------------------------------------------------- What is taken away
/// Whether the head reads the place, as the chain has it.
proof fn lemma_sees_at(w: RunStart, z: RoundSizes, p: PieceAt, at: HeadAt, k: int)
    ensures
        (heads_see(w, z, p).at)(at.c, seq![at.m, at.b, at.h, k]) == (p.sees.at)(
            at.c,
            seq![at.m, at.b, k],
        ),
{
    let (i, dims) = (seq![at.m, at.b, at.h, k], seq![0usize, 1, 3]);
    assert(Seq::new(dims.len(), |d: int| i[dims[d] as int]) =~= seq![at.m, at.b, k]);
    reveal(heads_see);
}

/// A head's number, laid along the places or along the width.
proof fn lemma_along_all(w: RunStart, v: HloValue, to: Ty, at: HeadAt, k: int)
    requires
        w.exact,
    ensures
        (broadcast(w, seq![0usize, 1, 2], v, to).at)(at.c, seq![at.m, at.b, at.h, k]) == (v.at)(
            at.c,
            seq![at.m, at.b, at.h],
        ),
{
    let (i, dims) = (seq![at.m, at.b, at.h, k], seq![0usize, 1, 2]);
    assert(Seq::new(dims.len(), |d: int| i[dims[d] as int]) =~= seq![at.m, at.b, at.h]);
}

/// **What is taken away behind the piece is a number.** Which one is not said.
proof fn lemma_now_at(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
    at: HeadAt,
)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at),
        (s.top.at)(at.c, seq![at.m, at.b, at.h]) is Real,
    ensures
        (now_of(w, z, query, s, p).at)(at.c, seq![at.m, at.b, at.h]) is Real,
{
    let (c, m, b, h) = (at.c, at.m, at.b, at.h);
    let to = z.scored(Element::F32);
    let masked = select(
        w,
        heads_see(w, z, p),
        score_of(w, z, query, p),
        broadcast(w, seq![0usize, 1, 2], s.top, to),
        to,
    );
    assert(masked.ty == to) by {
        reveal(select);
    }
    let g = |k: int| (masked.at)(c, seq![m, b, h, k]);
    assert forall|k: int| 0 <= k < z.places implies (#[trigger] g(k)) is Real by {
        lemma_sees_at(w, z, p, at, k);
        lemma_along_all(w, s.top, to, at, k);
        lemma_score_at(w, z, query, p, at, k);
        reveal(piece_right);
        reveal(select);
        assert(is_truth(at3(p.sees, c, m, b, k)));
    }
    lemma_largest(Element::F32, g, z.places as int);
    lemma_fold_last_of_four(Fold::Maximum, (w, c), masked, z.each(), (m, b, h));
    reveal(now_of);
    reveal(two);
    reveal(two_reals);
}

/// The factor for what was summed before.
proof fn lemma_less_at(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
    at: HeadAt,
)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at),
        (s.top.at)(at.c, seq![at.m, at.b, at.h]) is Real,
    ensures
        ({
            let i = seq![at.m, at.b, at.h];
            let (top, now) = ((s.top.at)(at.c, i), (now_of(w, z, query, s, p).at)(at.c, i));
            (less_of(w, z, query, s, p).at)(at.c, i) == HloNum::Real(
                exp(real_of(top) - real_of(now)),
            )
        }),
{
    lemma_now_at(w, z, query, s, p, at);
    reveal(less_of);
    reveal(one);
    reveal(two);
    reveal(two_reals);
}

/// **The weight of a place**: the exponential of its score less `now` where the row reads it, 0
/// elsewhere.
proof fn lemma_power_at(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
    at: HeadAt,
    k: int,
)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at) && 0 <= k < z.places,
        (s.top.at)(at.c, seq![at.m, at.b, at.h]) is Real,
    ensures
        ({
            let now = (now_of(w, z, query, s, p).at)(at.c, seq![at.m, at.b, at.h]);
            let score = scores(query_at(z, query, at), z.width);
            (power_of(w, z, query, s, p).at)(at.c, seq![at.m, at.b, at.h, k]) == HloNum::Real(
                if (shown(z, p, at).sees)(k) {
                    pulls(score, real_of(now))(key_at(z, p, at, k))
                } else {
                    0real
                },
            )
        }),
{
    let to = z.scored(Element::F32);
    lemma_now_at(w, z, query, s, p, at);
    lemma_sees_at(w, z, p, at, k);
    lemma_along_all(w, now_of(w, z, query, s, p), to, at, k);
    lemma_score_at(w, z, query, p, at, k);
    assert(is_truth(at3(p.sees, at.c, at.m, at.b, k))) by {
        reveal(piece_right);
    }
    reveal(power_of);
    reveal(select);
    reveal(number);
    reveal(one);
    reveal(two);
    reveal(two_reals);
    assert(0i64 as real == 0real);
}

// ---------------------------------------------------------------- The two sums
/// **The weights of the piece, summed**, are the sum over what it shows.
proof fn lemma_whole_added(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
    at: HeadAt,
)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at),
        (s.top.at)(at.c, seq![at.m, at.b, at.h]) is Real,
    ensures
        ({
            let i = seq![at.m, at.b, at.h];
            let now = (now_of(w, z, query, s, p).at)(at.c, i);
            let score = scores(query_at(z, query, at), z.width);
            (reduce(w, Fold::Add, seq![3usize], power_of(w, z, query, s, p), z.each()).at)(at.c, i)
                == HloNum::Real(shown(z, p, at).over(pulls(score, real_of(now))))
        }),
{
    let (c, m, b, h) = (at.c, at.m, at.b, at.h);
    let power = power_of(w, z, query, s, p);
    let now = real_of((now_of(w, z, query, s, p).at)(c, seq![m, b, h]));
    let pull = pulls(scores(query_at(z, query, at), z.width), now);
    let own = shown(z, p, at);
    assert(power.ty == z.scored(Element::F32)) by {
        reveal(power_of);
        reveal(select);
    }
    let g = |k: int| (power.at)(c, seq![m, b, h, k]);
    let f = |k: int|
        if (own.sees)(k) {
            pull((own.key)(k))
        } else {
            0real
        };
    assert forall|k: int| 0 <= k < z.places implies #[trigger] g(k) == HloNum::Real(f(k)) by {
        lemma_power_at(w, z, query, s, p, at, k);
    }
    lemma_folded_sum(Element::F32, g, f, z.places as int);
    lemma_fold_last_of_four(Fold::Add, (w, c), power, z.each(), (m, b, h));
}

/// **The weights times the places' numbers `e`, summed**, the same.
proof fn lemma_out_added(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
    at: HeadAt,
    e: int,
)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at) && 0 <= e < z.width,
        (s.top.at)(at.c, seq![at.m, at.b, at.h]) is Real,
    ensures
        ({
            let now = (now_of(w, z, query, s, p).at)(at.c, seq![at.m, at.b, at.h]);
            let score = scores(query_at(z, query, at), z.width);
            (dot(
                w,
                (seq![0usize], seq![0usize]),
                (seq![3usize], seq![1usize]),
                weight_of(w, z, power_of(w, z, query, s, p)),
                clean_of(w, z, p),
                z.wide(),
            ).at)(at.c, seq![at.m, at.b, at.h, e]) == HloNum::Real(
                shown(z, p, at).over(pulled(score, number_of(e), real_of(now))),
            )
        }),
{
    let (c, m, b, h) = (at.c, at.m, at.b, at.h);
    let power = power_of(w, z, query, s, p);
    let (weight, clean) = (weight_of(w, z, power), clean_of(w, z, p));
    let now = real_of((now_of(w, z, query, s, p).at)(c, seq![m, b, h]));
    let score = scores(query_at(z, query, at), z.width);
    let (take, own) = (pulled(score, number_of(e), now), shown(z, p, at));
    assert(power.ty == z.scored(Element::F32) && clean.ty == z.kept(z.element)) by {
        reveal(power_of);
        reveal(clean_of);
        reveal(select);
    }
    let g = |k: int|
        two(
            BinaryOperation::Multiply,
            Element::F32,
            (weight.at)(c, seq![m, b, h, k]),
            (clean.at)(c, seq![m, k, e]),
        );
    let f = |k: int|
        if (own.sees)(k) {
            take((own.key)(k))
        } else {
            0real
        };
    assert forall|k: int| 0 <= k < z.places implies #[trigger] g(k) == HloNum::Real(f(k)) by {
        lemma_power_at(w, z, query, s, p, at, k);
        lemma_clean_at(w, z, query, p, at, (k, e));
        assert((weight.at)(c, seq![m, b, h, k]) == (power.at)(c, seq![m, b, h, k])) by {
            reveal(converted);
        }
        reveal(two);
        reveal(two_reals);
        let n = real_of((clean.at)(c, seq![m, k, e]));
        assert(0real * n == 0real);
    }
    lemma_folded_sum(Element::F32, g, f, z.places as int);
    lemma_added_at((w, c), (weight, clean), z.wide(), (m, b, h, e));
}

/// A row that has read no marked place, and reads none here, has read none.
proof fn lemma_sick_at(
    w: RunStart,
    z: RoundSizes,
    query: HloValue,
    before: Option<HloValue>,
    p: PieceAt,
    at: HeadAt,
)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at),
        before matches Some(v) ==> (v.at)(at.c, seq![at.m, at.b]) == HloNum::Int(0),
    ensures
        sick_of(w, z, before, p) matches Some(v) ==> (v.at)(at.c, seq![at.m, at.b]) == HloNum::Int(
            0,
        ),
{
    reveal(sick_of);
    if let Some(marked) = p.marked {
        let (c, m, b) = (at.c, at.m, at.b);
        let laid = broadcast(w, seq![0usize, 2], marked, z.seen());
        let no = constant(w, Number::Int(0), z.seen());
        let read = select(w, p.sees, laid, no, z.seen());
        assert(read.ty == z.seen()) by {
            reveal(select);
        }
        let g = |k: int| (read.at)(c, seq![m, b, k]);
        assert forall|k: int| 0 <= k < z.places implies #[trigger] g(k) == HloNum::Int(0) by {
            let (i, dims) = (seq![m, b, k], seq![0usize, 2]);
            assert(Seq::new(dims.len(), |d: int| i[dims[d] as int]) =~= seq![m, k]);
            reveal(piece_right);
            assert(is_truth(at3(p.sees, c, m, b, k)));
            if at3(p.sees, c, m, b, k) == HloNum::Int(1) {
                assert(is_read(z, p, c, m, k) && !is_marked(p, c, m, k));
                assert(is_truth(at2(marked, c, m, k)));
            }
            reveal(select);
            reveal(number);
        }
        lemma_any(g, z.places as int);
        lemma_fold_last_of_three(Fold::Maximum, (w, c), read, z.row(), (m, b));
        lemma_none_or_none();
    }
}

// ---------------------------------------------------------------- One piece more
/// **One piece more keeps what a head's row goes on with**: if that is of the places `ps`, it is
/// behind the piece of `ps` and of what the piece shows.
pub(crate) proof fn lemma_round(
    (w, z): (RunStart, RoundSizes),
    query: HloValue,
    s: SoFarAt,
    p: PieceAt,
    (at, e): (HeadAt, int),
    ps: Seq<ShownPlaces>,
    sink: real,
)
    requires
        w.exact && sized(z, query, p, at) && piece_right(z, query, p, at) && 0 <= e < z.width,
        so_far_is(s, at, e, ps, (scores(query_at(z, query, at), z.width), sink)),
    ensures
        so_far_is(
            round(w, z, query, s, p),
            at,
            e,
            ps.push(shown(z, p, at)),
            (scores(query_at(z, query, at), z.width), sink),
        ),
{
    let (c, i) = (at.c, seq![at.m, at.b, at.h]);
    let j = seq![at.m, at.b, at.h, e];
    assert(i.push(e) =~= j);
    let (score, value) = (scores(query_at(z, query, at), z.width), number_of(e));
    let own = shown(z, p, at);
    reveal(so_far_is);
    let y = SoftmaxTally {
        top: real_of((s.top.at)(c, i)),
        whole: real_of((s.whole.at)(c, i)),
        out: real_of((s.out.at)(c, j)),
    };
    let after = round(w, z, query, s, p);
    let now = real_of((after.top.at)(c, i));
    lemma_now_at(w, z, query, s, p, at);
    lemma_less_at(w, z, query, s, p, at);
    lemma_along_all(w, less_of(w, z, query, s, p), z.wide(), at, e);
    lemma_whole_added(w, z, query, s, p, at);
    lemma_out_added(w, z, query, s, p, at, e);
    lemma_sick_at(w, z, query, s.sick, p, at);
    let to = one_more(y, own, (score, value), now);
    assert((after.whole.at)(c, i) == HloNum::Real(to.whole) && (after.out.at)(c, j) == HloNum::Real(
        to.out,
    )) by {
        reveal(two);
        reveal(two_reals);
    }
    lemma_one_more(ps, own, (score, value), sink, y, now);
}

} // verus!
