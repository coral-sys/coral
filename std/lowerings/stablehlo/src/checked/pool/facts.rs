//! **The three facts that a store asks of its slots** (`kv_rows` of the kernels' contract parts),
//! found among the facts that the contract asks of its launch: a live row's slot is a row of the
//! live pages or negative, no two live rows have one, and past the live rows each is negative.
use super::super::bytes::named::Lies;
use super::flat::{flat, is_param, word_sum, WordSum};
#[cfg(verus_keep_ghost)]
use super::flat::{coordinate, lemma_factors, lemma_param, lemma_simple, param_sum, Flat};
use crate::compose::formats::{bytes, has_words};
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    stored::{integer_in, kv_rows_hold, StoredRows},
    words::{lemma_word_is_element, word_in},
};
use coral_plan_schema::data::{AffineWire, AssertWire, LinearWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ints_hold;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_add};
use vstd::prelude::*;

verus! {

/// The slots of a store, as a contract speaks of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SlotWords {
    /// The table, one word a row.
    pub table: Lies,
    /// Which number of the launch says how many rows are live.
    pub rows: u64,
    /// Which one says how many pages are.
    pub pages: u64,
    /// The positions of a page.
    pub positions: u64,
}

impl SlotWords {
    /// The slot of row `r`, where memory has it.
    pub(crate) open spec fn slot(self, m: Mem, args: Args, r: int) -> HloNum {
        integer_in(m, self.table.array().begins(args), self.table.element, r)
    }

    /// Word `constant + r` of the table's buffer begins where row `r` of the table does.
    proof fn lemma_row_begins(self, w: WordSum, args: Args, r: int)
        requires
            word_in(self.table.element) == Some(read_word_kind(w.kind)),
            w.index.constant * width(self.table.element) == self.table.first,
        ensures
            word_width(read_word_kind(w.kind)) == width(self.table.element),
            addr_plus(
                args.base[self.table.array().buffer],
                word_width(read_word_kind(w.kind)) * (w.index.constant + r),
            ) == addr_plus(self.table.array().begins(args), r * width(self.table.element)),
    {
        let wide = width(self.table.element) as int;
        let c = w.index.constant as int;
        lemma_mul_is_distributive_add(wide, c, r);
        lemma_mul_is_commutative(wide, c);
        lemma_mul_is_commutative(wide, r);
    }

    /// **A word that the sum has is its row's slot**: the sum counts one word a row from the
    /// table's first, and where `past` from the first behind the live rows.
    proof fn lemma_word_is_slot(self, w: WordSum, past: bool, m: Mem, args: Args, pt: Point)
        requires
            self.table.element is I32 || self.table.element is I64,
            w.table.0 == self.table.buffer.0,
            word_in(self.table.element) == Some(read_word_kind(w.kind)),
            w.index.constant * width(self.table.element) == self.table.first,
            if past {
                w.index.param == Some(self.rows) && w.index.times == 1
            } else {
                w.index.param is None
            },
            w.index.d0 == 1 && w.index.d1 == 0 && w.index.d2 == 0 && w.index.d3 == 0 && w.index.d4
                == 0,
            pt.len() > 0 && w.word(m, args, pt) is Some,
        ensures
            past ==> args.ints.contains_key(ParamId(self.rows as nat)),
            args.base.contains_key(self.table.array().buffer),
            self.slot(
                m,
                args,
                if past {
                    pt[0] + args.ints[ParamId(self.rows as nat)]
                } else {
                    pt[0]
                },
            ) == HloNum::Int(w.word(m, args, pt)->0),
    {
        let (e, a, k) = (self.table.element, self.table.array(), read_word_kind(w.kind));
        let r = if past {
            pt[0] + args.ints[ParamId(self.rows as nat)]
        } else {
            pt[0]
        };
        lemma_factors(w.index, pt);
        lemma_simple(w.index.times as int, args.ints[ParamId(self.rows as nat)]);
        assert(coordinate(pt, 0) == pt[0]);
        assert(w.index.at(args, pt) == Some(w.index.constant + r));
        self.lemma_row_begins(w, args, r);
        let bs = read_bytes(m, addr_plus(a.begins(args), r * width(e)), width(e))->0;
        lemma_word_is_element(
            crate::meaning::border::ByteReading {
                codecs: arbitrary(),
                codec: arbitrary(),
                kernels: arbitrary(),
            },
            e,
            k,
            bs,
        );
    }

    /// Whether the word of `w` at row `r` is that row's slot; `past`: at the `r`-th row behind the
    /// live ones.
    pub(crate) fn is_slot(&self, w: &WordSum, past: bool) -> (r: bool)
        ensures
            r ==> (self.table.element is I32 || self.table.element is I64) && forall|
                m: Mem,
                args: Args,
                pt: Point,
            |
                pt.len() > 0 && (#[trigger] w.word(m, args, pt)) is Some ==> {
                    let live = args.ints[ParamId(self.rows as nat)];
                    &&& past ==> args.ints.contains_key(ParamId(self.rows as nat))
                    &&& args.base.contains_key(self.table.array().buffer)
                    &&& self.slot(
                        m,
                        args,
                        if past {
                            pt[0] + live
                        } else {
                            pt[0]
                        },
                    ) == HloNum::Int(w.word(m, args, pt)->0)
                },
            r && !past ==> self.words_are(*w),
    {
        let i = &w.index;
        let wide = bytes(self.table.element) as i64;
        let signed = matches!(self.table.element, Element::I32 | Element::I64);
        if w.table.0 != self.table.buffer.0 || !signed || !has_words(self.table.element, w.kind) {
            return false;
        }
        let Some(first) = i.constant.checked_mul(wide) else {
            return false;
        };
        let live = if past {
            i.has_param(self.rows, 1)
        } else {
            i.param.is_none()
        };
        if first != self.table.first || !live || i.d0 != 1 || i.d1 != 0 || i.d2 != 0 || i.d3 != 0
            || i.d4 != 0 {
            return false;
        }
        proof {
            assert(self.table.element is I32 || self.table.element is I64);
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() > 0 && (#[trigger] w.word(m, args, pt)) is Some implies {
                let live = args.ints[ParamId(self.rows as nat)];
                &&& past ==> args.ints.contains_key(ParamId(self.rows as nat))
                &&& args.base.contains_key(self.table.array().buffer)
                &&& self.slot(
                    m,
                    args,
                    if past {
                        pt[0] + live
                    } else {
                        pt[0]
                    },
                ) == HloNum::Int(w.word(m, args, pt)->0)
            } by {
                self.lemma_word_is_slot(*w, past, m, args, pt);
            }
        }
        true
    }

    /// The words of `w` are the table's, one a row: what `is_slot` finds, as terms.
    pub(crate) open spec fn words_are(self, w: WordSum) -> bool {
        &&& w.table.0 == self.table.buffer.0 && word_in(self.table.element) == Some(
            read_word_kind(w.kind),
        )
        &&& w.index.constant * width(self.table.element) == self.table.first
            && w.index.param is None
        &&& w.index.d0 == 1 && w.index.d1 == 0 && w.index.d2 == 0 && w.index.d3 == 0 && w.index.d4
            == 0
    }

    /// Where memory has the slot, the sum has its word.
    pub(crate) proof fn lemma_word_there(self, w: WordSum, m: Mem, args: Args, pt: Point)
        requires
            self.words_are(w) && pt.len() > 0,
            args.base.contains_key(self.table.array().buffer),
            self.slot(m, args, pt[0]) is Int,
        ensures
            w.word(m, args, pt) is Some,
    {
        lemma_factors(w.index, pt);
        assert(coordinate(pt, 0) == pt[0]);
        assert(w.index.at(args, pt) == Some(w.index.constant + pt[0]));
        self.lemma_row_begins(w, args, pt[0]);
    }

    /// The condition that row `pt[0]` has a slot.
    pub(crate) fn has_slot(&self, a: &AffineWire, rank: u64) -> (r: bool)
        requires
            0 < rank <= 5,
        ensures
            r ==> self.table.element is I32 || self.table.element is I64,
            r ==> forall|m: Mem, args: Args, pt: Point|
                pt.len() == rank ==> ((#[trigger] eval_affine(
                    m,
                    args,
                    pt,
                    read_affine(*a),
                )) matches Some(n) ==> self.slot(m, args, pt[0]) == HloNum::Int(n)
                    && args.base.contains_key(self.table.array().buffer)),
    {
        match word_sum(a, rank) {
            Some(w) => {
                let is = w.sum.is(0, (0, 0, 0), (0, 0)) && w.times == 1 && self.is_slot(&w, false);
                proof {
                    if is {
                        assert forall|m: Mem, args: Args, pt: Point| pt.len() == rank implies ((
                        #[trigger] eval_affine(m, args, pt, read_affine(*a))) matches Some(n)
                            ==> self.slot(m, args, pt[0]) == HloNum::Int(n)
                            && args.base.contains_key(self.table.array().buffer)) by {
                            lemma_factors(w.sum, pt);
                            assert(eval_affine(m, args, pt, read_affine(*a)) == w.at(m, args, pt));
                            if w.at(m, args, pt) is Some {
                                assert(w.word(m, args, pt) is Some);
                                lemma_simple(w.times as int, w.word(m, args, pt)->0);
                            }
                        }
                    }
                }
                is
            },
            None => false,
        }
    }
}

// ---------------------------------------------------------------- The facts one by one
/// The live rows: what the launch's number says, and none where it is below 0.
pub(crate) open spec fn live(s: SlotWords, args: Args) -> int {
    let n = args.ints[ParamId(s.rows as nat)];
    if n < 0 {
        0
    } else {
        n
    }
}

/// The launch has the two numbers.
pub(crate) open spec fn has_both(s: SlotWords, args: Args) -> bool {
    args.ints.contains_key(ParamId(s.rows as nat)) && args.ints.contains_key(
        ParamId(s.pages as nat),
    )
}

/// The first fact: a live row's word is there, in a buffer that the launch has, and one that is a
/// slot is a row of the live pages.
#[verifier::opaque]
pub(crate) open spec fn in_live_pages(s: SlotWords, facts: Seq<MemAssert>) -> bool {
    forall|m: Mem, args: Args, r: int|
        #![trigger ints_hold(facts, m, args), s.slot(m, args, r)]
        ints_hold(facts, m, args) && has_both(s, args) && 0 <= r < live(s, args) ==> (s.slot(
            m,
            args,
            r,
        ) matches HloNum::Int(n) && (0 <= n ==> n < s.positions * args.ints[ParamId(
            s.pages as nat,
        )])) && args.base.contains_key(s.table.array().buffer)
}

/// The second: two live rows have not one slot.
#[verifier::opaque]
pub(crate) open spec fn all_apart(s: SlotWords, facts: Seq<MemAssert>) -> bool {
    forall|m: Mem, args: Args, r: int, q: int|
        #![trigger ints_hold(facts, m, args), s.slot(m, args, r), s.slot(m, args, q)]
        ints_hold(facts, m, args) && has_both(s, args) && 0 <= r < q < live(s, args) ==> (s.slot(
            m,
            args,
            r,
        ) matches HloNum::Int(n) ==> 0 <= n ==> s.slot(m, args, q) != HloNum::Int(n))
}

/// The third: from the last live row on to row `all` each word is there, and negative.
#[verifier::opaque]
pub(crate) open spec fn past_negative(s: SlotWords, facts: Seq<MemAssert>, all: int) -> bool {
    forall|m: Mem, args: Args, r: int|
        #![trigger ints_hold(facts, m, args), s.slot(m, args, r)]
        ints_hold(facts, m, args) && has_both(s, args) && live(s, args) <= r < all ==> (s.slot(
            m,
            args,
            r,
        ) matches HloNum::Int(n) && n < 0)
}

/// One of the facts holds where all do.
proof fn lemma_one_fact(facts: Seq<AssertWire>, k: int, m: Mem, args: Args)
    requires
        0 <= k < facts.len(),
        ints_hold(read_asserts(facts), m, args),
    ensures
        holds(no_codecs(), m, args, IMap::empty(), read_assert(facts[k]), IMap::empty()),
{
    assert(read_asserts(facts)[k] == read_assert(facts[k]));
}

/// What a fact over a box says at one point of it.
proof fn lemma_at_point(
    facts: Seq<AssertWire>,
    k: int,
    of: (Seq<Linear>, Seq<Affine>, Affine),
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        0 <= k < facts.len(),
        ints_hold(read_asserts(facts), m, args),
        read_assert(facts[k]) == (MemAssert::AllHold {
            rank: 1,
            bounds: of.0,
            guards: of.1,
            conclusion: of.2,
        }),
        in_box(args, pt, 1, of.0),
    ensures
        guards_defined(m, args, pt, of.1),
        guards_hold(m, args, pt, of.1) ==> (eval_affine(m, args, pt, of.2) matches Some(x) && x
            >= 0),
{
    lemma_one_fact(facts, k, m, args);
    if let MemAssert::AllHold { rank, bounds, guards, conclusion } = read_assert(facts[k]) {
        assert(rank == 1 && bounds == of.0 && guards == of.1 && conclusion == of.2);
        assert(in_box(args, pt, rank, bounds));
        assert(guards_defined(m, args, pt, guards));
        assert(guards_hold(m, args, pt, guards) ==> (eval_affine(
            m,
            args,
            pt,
            conclusion,
        ) matches Some(x) && x >= 0));
    }
}

/// What a fact says of two points of a box where a sum is never one number twice.
proof fn lemma_at_two(
    facts: Seq<AssertWire>,
    k: int,
    of: (Seq<Linear>, Seq<Affine>, Affine),
    m: Mem,
    args: Args,
    (a, b): (Point, Point),
)
    requires
        0 <= k < facts.len(),
        ints_hold(read_asserts(facts), m, args),
        read_assert(facts[k]) == (MemAssert::Distinct {
            rank: 1,
            bounds: of.0,
            guards: of.1,
            value: of.2,
        }),
        in_box(args, a, 1, of.0) && in_box(args, b, 1, of.0) && a != b,
    ensures
        guards_defined(m, args, a, of.1) && guards_defined(m, args, b, of.1),
        guards_hold(m, args, a, of.1) ==> eval_affine(m, args, a, of.2) is Some,
        guards_hold(m, args, b, of.1) ==> eval_affine(m, args, b, of.2) is Some,
        guards_hold(m, args, a, of.1) && guards_hold(m, args, b, of.1) ==> eval_affine(
            m,
            args,
            a,
            of.2,
        ) != eval_affine(m, args, b, of.2),
{
    lemma_one_fact(facts, k, m, args);
    if let MemAssert::Distinct { rank, bounds, guards, value } = read_assert(facts[k]) {
        assert(rank == 1 && bounds == of.0 && guards == of.1 && value == of.2);
        assert(in_box(args, a, rank, bounds) && in_box(args, b, rank, bounds));
        assert(guards_defined(m, args, a, guards) && guards_defined(m, args, b, guards));
    }
}

/// A point of one coordinate below the bound is in the box.
proof fn lemma_in_line(args: Args, bounds: Seq<Linear>, r: int, top: int)
    requires
        bounds.len() == 1,
        eval_linear(args, seq![r], bounds[0]) == Some(top),
        0 <= r < top,
    ensures
        in_box(args, seq![r], 1, bounds),
{
    assert(seq![r].len() == 1 && seq![r][0] == r);
}

/// Whether the box of a fact is the live rows.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn over_live(s: &SlotWords, rank: u64, bounds: &Vec<LinearWire>) -> (r: bool)
    ensures
        r ==> rank == 1 && bounds@.len() == 1 && read_linears(bounds@)[0] == param_sum(s.rows),
{
    rank == 1 && bounds.len() == 1 && match is_param(&bounds[0]) {
        Some(p) => p == s.rows,
        None => false,
    }
}

/// At a live row the guard of a fact has a value, and it is the row's slot.
proof fn lemma_guarded(s: SlotWords, guard: AffineWire, m: Mem, args: Args, r: int, gs: Seq<Affine>)
    requires
        forall|m: Mem, args: Args, pt: Point|
            pt.len() == 1 ==> ((#[trigger] eval_affine(
                m,
                args,
                pt,
                read_affine(guard),
            )) matches Some(n) ==> s.slot(m, args, pt[0]) == HloNum::Int(n)
                && args.base.contains_key(s.table.array().buffer)),
        gs.len() == 1 && gs[0] == read_affine(guard),
        guards_defined(m, args, seq![r], gs),
    ensures
        s.slot(m, args, r) is Int && args.base.contains_key(s.table.array().buffer),
        guards_hold(m, args, seq![r], gs) == (s.slot(m, args, r)->Int_0 >= 0),
{
    assert(eval_affine(m, args, seq![r], gs[0]) is Some);
    assert(seq![r][0] == r);
}

/// Whether fact `k` is the first.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn is_first(s: &SlotWords, facts: &Vec<AssertWire>, k: usize) -> (r: bool)
    requires
        k < facts.len(),
    ensures
        r ==> in_live_pages(*s, read_asserts(facts@)),
{
    let AssertWire::AllHold { rank, bounds, guards, conclusion } = &facts[k] else {
        return false;
    };
    if !over_live(s, *rank, bounds) || guards.len() != 1 || !s.has_slot(&guards[0], 1) {
        return false;
    }
    let Some(w) = word_sum(conclusion, 1) else {
        return false;
    };
    let f = &w.sum;
    if s.positions > i64::MAX as u64 || !f.has_param(s.pages, s.positions as i64) || f.constant
        != -1 || f.d0 != 0 || w.times != -1 || !s.is_slot(&w, false) {
        return false;
    }
    proof {
        let all = read_asserts(facts@);
        let (bs, gs, c) = (read_linears(bounds@), read_affines(guards@), read_affine(*conclusion));
        assert(read_assert(facts@[k as int]) == (MemAssert::AllHold {
            rank: 1,
            bounds: bs,
            guards: gs,
            conclusion: c,
        })) by {
            reveal(read_assert);
        }
        assert forall|m: Mem, args: Args, r: int|
            #![trigger ints_hold(all, m, args), s.slot(m, args, r)]
            ints_hold(all, m, args) && has_both(*s, args) && 0 <= r < live(*s, args) implies (
        s.slot(m, args, r) matches HloNum::Int(n) && (0 <= n ==> n < s.positions
            * args.ints[ParamId(s.pages as nat)])) && args.base.contains_key(
            s.table.array().buffer,
        ) by {
            let pt = seq![r];
            lemma_param(s.rows, args, pt);
            lemma_in_line(args, bs, r, live(*s, args));
            lemma_at_point(facts@, k as int, (bs, gs, c), m, args, pt);
            lemma_guarded(*s, guards@[0], m, args, r, gs);
            if guards_hold(m, args, pt, gs) {
                assert(eval_affine(m, args, pt, c) == w.at(m, args, pt));
                assert(w.word(m, args, pt) is Some && pt[0] == r);
                lemma_factors(w.sum, pt);
                assert(coordinate(pt, 1) == 0 && coordinate(pt, 2) == 0 && coordinate(pt, 3) == 0
                    && coordinate(pt, 4) == 0);
                assert(w.sum.of_point(pt) == 0);
                lemma_simple(w.times as int, w.word(m, args, pt)->0);
            }
        }
        reveal(in_live_pages);
    }
    true
}

/// Whether fact `k` is the second.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn is_second(s: &SlotWords, facts: &Vec<AssertWire>, k: usize) -> (r: bool)
    requires
        k < facts.len(),
    ensures
        r ==> all_apart(*s, read_asserts(facts@)),
{
    let AssertWire::Distinct { rank, bounds, guards, value } = &facts[k] else {
        return false;
    };
    if !over_live(s, *rank, bounds) || guards.len() != 1 || !s.has_slot(&guards[0], 1)
        || !s.has_slot(value, 1) {
        return false;
    }
    proof {
        let all = read_asserts(facts@);
        let (bs, gs, c) = (read_linears(bounds@), read_affines(guards@), read_affine(*value));
        assert(read_assert(facts@[k as int]) == (MemAssert::Distinct {
            rank: 1,
            bounds: bs,
            guards: gs,
            value: c,
        })) by {
            reveal(read_assert);
        }
        assert forall|m: Mem, args: Args, r: int, q: int|
            #![trigger ints_hold(all, m, args), s.slot(m, args, r), s.slot(m, args, q)]
            ints_hold(all, m, args) && has_both(*s, args) && 0 <= r < q < live(*s, args) implies (
        s.slot(m, args, r) matches HloNum::Int(n) ==> 0 <= n ==> s.slot(m, args, q) != HloNum::Int(
            n,
        )) by {
            let (a, b) = (seq![r], seq![q]);
            lemma_param(s.rows, args, a);
            lemma_param(s.rows, args, b);
            lemma_in_line(args, bs, r, live(*s, args));
            lemma_in_line(args, bs, q, live(*s, args));
            assert(a[0] == r && b[0] == q);
            lemma_at_two(facts@, k as int, (bs, gs, c), m, args, (a, b));
            lemma_guarded(*s, guards@[0], m, args, r, gs);
            lemma_guarded(*s, guards@[0], m, args, q, gs);
        }
        reveal(all_apart);
    }
    true
}

/// A bound that is a number less one of the launch's, at a point of one coordinate.
proof fn lemma_less_param(b: Flat, p: u64, args: Args, pt: Point)
    requires
        pt.len() == 1 && b.d0 == 0 && b.param == Some(p) && b.times == -1,
        args.ints.contains_key(ParamId(p as nat)),
    ensures
        b.at(args, pt) == Some(b.constant - args.ints[ParamId(p as nat)]),
{
    lemma_factors(b, pt);
    assert(b.of_point(pt) == 0);
    lemma_simple(b.times as int, args.ints[ParamId(p as nat)]);
}

/// A number less one word, at a point of one coordinate.
proof fn lemma_less_word(w: WordSum, m: Mem, args: Args, pt: Point)
    requires
        pt.len() == 1 && w.sum.d0 == 0 && w.sum.param is None && w.times == -1,
    ensures
        w.at(m, args, pt) == match w.word(m, args, pt) {
            Some(x) => Some(w.sum.constant - x),
            None => None,
        },
{
    lemma_factors(w.sum, pt);
    assert(w.sum.of_point(pt) == 0);
    if w.word(m, args, pt) is Some {
        lemma_simple(w.times as int, w.word(m, args, pt)->0);
    }
}

/// The third fact at row `r`: its box is the rows from the last live one on, and what it says of
/// each is that -1 less the word is not negative.
proof fn lemma_past_live(
    s: SlotWords,
    facts: Seq<AssertWire>,
    k: int,
    of: (Seq<Linear>, Seq<Affine>, Affine),
    (b, w): (Flat, WordSum),
    (m, args): (Mem, Args),
    r: int,
)
    requires
        0 <= k < facts.len() && ints_hold(read_asserts(facts), m, args),
        read_assert(facts[k]) == (MemAssert::AllHold {
            rank: 1,
            bounds: of.0,
            guards: of.1,
            conclusion: of.2,
        }),
        of.0.len() == 1 && of.1.len() == 0,
        b.d0 == 0 && b.param == Some(s.rows) && b.times == -1,
        w.sum.d0 == 0 && w.sum.param is None && w.sum.constant == -1 && w.times == -1,
        has_both(s, args) && live(s, args) <= r < b.constant,
        ({
            let pt = seq![r - args.ints[ParamId(s.rows as nat)]];
            &&& eval_linear(args, pt, of.0[0]) == b.at(args, pt)
            &&& eval_affine(m, args, pt, of.2) == w.at(m, args, pt)
            &&& w.word(m, args, pt) is Some ==> s.slot(m, args, r) == HloNum::Int(
                w.word(m, args, pt)->0,
            )
        }),
    ensures
        s.slot(m, args, r) matches HloNum::Int(n) && n < 0,
{
    let n = args.ints[ParamId(s.rows as nat)];
    let pt = seq![r - n];
    lemma_less_param(b, s.rows, args, pt);
    lemma_less_word(w, m, args, pt);
    lemma_in_line(args, of.0, r - n, b.constant - n);
    lemma_at_point(facts, k, of, m, args, pt);
    assert(guards_hold(m, args, pt, of.1));
}

/// Whether fact `k` is the third, for a table of which the program takes `rows` rows.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn is_third(s: &SlotWords, facts: &Vec<AssertWire>, k: usize, rows: u64) -> (r: bool)
    requires
        k < facts.len(),
    ensures
        r ==> past_negative(*s, read_asserts(facts@), rows as int),
{
    let AssertWire::AllHold { rank, bounds, guards, conclusion } = &facts[k] else {
        return false;
    };
    if *rank != 1 || bounds.len() != 1 || !guards.is_empty() {
        return false;
    }
    let (Some(b), Some(w)) = (flat(&bounds[0], 1), word_sum(conclusion, 1)) else {
        return false;
    };
    let long = b.constant >= 0 && b.constant as u64 >= rows && b.has_param(s.rows, -1) && b.d0 == 0;
    if !long || !w.sum.is(-1, (0, 0, 0), (0, 0)) || w.times != -1 || !s.is_slot(&w, true) {
        return false;
    }
    proof {
        let all = read_asserts(facts@);
        let (bs, gs, c) = (read_linears(bounds@), read_affines(guards@), read_affine(*conclusion));
        assert(read_assert(facts@[k as int]) == (MemAssert::AllHold {
            rank: 1,
            bounds: bs,
            guards: gs,
            conclusion: c,
        })) by {
            reveal(read_assert);
        }
        assert forall|m: Mem, args: Args, r: int|
            #![trigger ints_hold(all, m, args), s.slot(m, args, r)]
            ints_hold(all, m, args) && has_both(*s, args) && live(*s, args) <= r < rows implies (
        s.slot(m, args, r) matches HloNum::Int(n) && n < 0) by {
            let n = args.ints[ParamId(s.rows as nat)];
            let pt = seq![r - n];
            assert(pt[0] + n == r);
            assert(eval_linear(args, pt, bs[0]) == b.at(args, pt));
            assert(eval_affine(m, args, pt, c) == w.at(m, args, pt));
            assert(w.word(m, args, pt) is Some ==> s.slot(m, args, r) == HloNum::Int(
                w.word(m, args, pt)->0,
            ));
            lemma_past_live(*s, facts@, k as int, (bs, gs, c), (b, w), (m, args), r);
        }
        reveal(past_negative);
    }
    true
}

/// **The contract asks the three facts of its launch**, the last for the first `rows` rows of the
/// table.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn asks_all(s: &SlotWords, facts: &Vec<AssertWire>, rows: u64) -> (r: bool)
    ensures
        r ==> in_live_pages(*s, read_asserts(facts@)) && all_apart(*s, read_asserts(facts@))
            && past_negative(*s, read_asserts(facts@), rows as int),
{
    let mut one = false;
    let mut two = false;
    let mut three = false;
    let mut k = 0;
    while k < facts.len()
        invariant
            k <= facts.len(),
            one ==> in_live_pages(*s, read_asserts(facts@)),
            two ==> all_apart(*s, read_asserts(facts@)),
            three ==> past_negative(*s, read_asserts(facts@), rows as int),
        decreases facts.len() - k,
    {
        one = one || is_first(s, facts, k);
        two = two || is_second(s, facts, k);
        three = three || is_third(s, facts, k, rows);
        k += 1;
    }
    one && two && three
}

/// **So the three facts of `kv_rows` hold of the store's table** in each launch that has the two
/// numbers.
pub(crate) proof fn lemma_kv_rows(
    s: SlotWords,
    facts: Seq<MemAssert>,
    at: StoredRows,
    m: Mem,
    args: Args,
)
    requires
        in_live_pages(s, facts) && all_apart(s, facts) && past_negative(s, facts, at.rows as int),
        ints_hold(facts, m, args) && has_both(s, args),
        at.table == s.table.array() && at.pages == param_sum(s.pages) && at.t.shape[1]
            == s.positions,
    ensures
        kv_rows_hold(at, m, args, live(s, args)),
        forall|r: int| 0 <= r < live(s, args) ==> #[trigger] at.said(m, args, r) is Int,
{
    lemma_param(s.pages, args, Seq::empty());
    assert forall|r: int| #[trigger] at.said(m, args, r) == s.slot(m, args, r) by {}
    let n = live(s, args);
    assert forall|r: int| 0 <= r < n implies #[trigger] at.said(m, args, r) is Int && (0 <= at.slot(
        m,
        args,
        r,
    ) ==> at.slot(m, args, r) < s.positions * args.ints[ParamId(s.pages as nat)]) by {
        reveal(in_live_pages);
        assert(s.slot(m, args, r) is Int);
    }
    assert forall|r: int, q: int|
        0 <= r < q < n && 0 <= #[trigger] at.slot(m, args, r) implies at.slot(m, args, r)
        != #[trigger] at.slot(m, args, q) by {
        reveal(all_apart);
        assert(at.said(m, args, r) is Int && at.said(m, args, q) is Int);
        assert(s.slot(m, args, r) != s.slot(m, args, q));
    }
    assert forall|r: int| n <= r < at.rows implies #[trigger] at.slot(m, args, r) < 0 by {
        reveal(past_negative);
        assert(s.slot(m, args, r) is Int);
    }
    reveal(kv_rows_hold);
}

} // verus!
