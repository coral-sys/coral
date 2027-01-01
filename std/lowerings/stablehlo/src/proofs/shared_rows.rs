//! **A choice whose rows the chips share** (`emit::dense::by_shared_rows`): each chip has a part of
//! every row's logits, an exchange gives it the whole logits of its own rows, it chooses for these,
//! and the first chip's tokens go to all.
//!
//! So a row's token is chosen by ONE chip, the one that has the row (`chosen_of_parts`), by the
//! settings and the position as THAT chip has them. That all chips have the same ones is asked of
//! the unit, and not said here.
#[cfg(verus_keep_ghost)]
use crate::builder::chips::part_of;
#[cfg(verus_keep_ghost)]
use crate::builder::pressed::all_between;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    chosen::draws_by,
    drawn::{draws, draws_here, is_a_draw, is_drawn, reads_f32, words_of},
    experts::places::lemma_three,
    feed::{given_to_all, of_first_chip},
    indices::*,
    joins::parts_known,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::Sample;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What it is
/// The logits of row `i`: the parts that the chips have, `n` numbers each, one behind the other.
pub(crate) open spec fn row_of_parts(part: HloMeaning, w: RunStart, n: int, i: int) -> Tensor {
    Seq::new((w.chips * n) as nat, |e: int| real_of(cell(part(w), e / n, i, e % n)))
}

/// **On every chip row `i`'s token is the operator's one value, where it has one**: of the logits
/// that the chips have in parts, and of the settings and the position that chip `i / own` has.
/// `size`: the chips, the rows and the numbers of a part.
#[verifier::opaque]
pub(crate) open spec fn chosen_of_parts(
    out: HloMeaning,
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    size: (u64, u64, u64),
) -> bool {
    let own = size.1 as int / size.0 as int;
    forall|w: RunStart, c: int, i: int|
        #![trigger is_row(out(w), c, i)]
        w.exact && w.chips == size.0 && 0 <= c < size.0 && 0 <= i < size.1 && parts_known(
            part,
            w,
            i,
        ) && is_row(more.0(w), i / own, i) && is_row(more.1(w), i / own, i) ==> {
            let ins = seq![
                seq![row_of_parts(part, w, size.2 as int, i)],
                seq![row_of(more.0(w), i / own, i)],
                seq![row_of(more.1(w), i / own, i)],
            ];
            Sample::exact(seq![(size.0 * size.2) as nat], ins) matches Some(t) ==> is_row(
                out(w),
                c,
                i,
            ) && row_of(out(w), c, i) == t
        }
}

/// **And where a row is drawn, on every chip its token is one that the operator accepts**: by the
/// settings that chip `i / own` has, if they ask for a draw at a temperature of 2^-126 or more
/// (`draws_by`), in each run that reads the bits of an f32 as the format says.
#[verifier::opaque]
pub(crate) open spec fn drawn_of_parts(
    out: HloMeaning,
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    size: (u64, u64, u64),
) -> bool {
    let own = size.1 as int / size.0 as int;
    forall|w: RunStart, c: int, i: int|
        #![trigger is_row(out(w), c, i)]
        w.exact && reads_f32(w.decode) && w.chips == size.0 && 0 <= c < size.0 && 0 <= i < size.1
            && parts_known(part, w, i) && is_row(more.0(w), i / own, i) && is_row(
            more.1(w),
            i / own,
            i,
        ) && draws_by(row_of(more.0(w), i / own, i)) ==> {
            let ins = seq![
                seq![row_of_parts(part, w, size.2 as int, i)],
                seq![row_of(more.0(w), i / own, i)],
                seq![row_of(more.1(w), i / own, i)],
            ];
            is_row(out(w), c, i) && Sample::decides(
                seq![(size.0 * size.2) as nat],
                ins,
                row_of(out(w), c, i),
            )
        }
}

/// On each of `chips` chips every place of `v` is an integer from `least` to `most`, in both
/// readings and whatever the program was given.
#[verifier::opaque]
pub(crate) open spec fn between_on(v: HloMeaning, chips: int, least: int, most: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips ==> ((#[trigger] (v(w).at)(c, i)) matches HloNum::Int(n)
            && least <= n <= most)
}

/// **Every chip has the same value**, in both readings and whatever the program was given: a drawn
/// token too is one on all chips, for each of them stores it.
#[verifier::opaque]
pub(crate) open spec fn one_for_all(v: HloMeaning, chips: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips ==> #[trigger] (v(w).at)(c, i) == (v(w).at)(0, i)
}

// ---------------------------------------------------------------- Single values
/// With as many parts as chips, chip `p` has part `p`.
pub(crate) proof fn lemma_holds_own(chips: int, c: int, p: int)
    requires
        chips > 0,
    ensures
        holder(chips, chips, c, p) == p,
        chips / chips == 1,
        c / (chips / chips) == c,
{
    vstd::arithmetic::div_mod::lemma_div_by_self(chips);
    assert(c % 1 == 0 && c / 1 == c);
}

/// The number of its part, on each chip, where there are as many parts as chips.
pub(crate) proof fn lemma_part_number(w: RunStart, c: int, i: HloIndex)
    requires
        0 <= c <= i32::MAX,
    ensures
        (part_of(1)(w).at)(c, i) == HloNum::Int(c),
{
    reveal(converted);
    reveal(number);
    reveal(two);
    reveal(two_integers);
}

/// **A value whose integers all chips have as the first one has them.**
#[verifier::opaque]
pub open spec fn first_given(out: HloMeaning, x: HloMeaning, e: Element, chips: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips && ((x(w).at)(0, i) matches HloNum::Int(n) && range(e).0
            <= n <= range(e).1) ==> (#[trigger] (out(w).at)(c, i)) == (x(w).at)(0, i)
}

/// What lies between two bounds on the first chip lies there on every chip, and is one on all.
pub(crate) proof fn lemma_given_between(
    out: HloMeaning,
    x: HloMeaning,
    chips: int,
    least: int,
    most: int,
)
    requires
        chips > 0,
        first_given(out, x, Element::I64, chips),
        all_between(x, least, most),
        i64::MIN <= least && most <= i64::MAX,
    ensures
        between_on(out, chips, least, most) && one_for_all(out, chips),
{
    reveal(one_for_all);
    reveal(first_given);
    reveal(between_on);
    assert forall|w: RunStart, c: int, i: HloIndex| w.chips == chips && 0 <= c < chips implies ((
    #[trigger] (out(w).at)(c, i)) matches HloNum::Int(n) && least <= n <= most) by {
        reveal(all_between);
        assert((x(w).at)(0, i) is Int);
    }
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips implies #[trigger] (out(w).at)(c, i) == (out(w).at)(
        0,
        i,
    ) by {
        reveal(all_between);
        assert((x(w).at)(0, i) is Int);
        assert((out(w).at)(0, i) == (x(w).at)(0, i));
    }
}

/// The first chip's integers, given to all, are such a value.
pub(crate) proof fn lemma_first_given(out: HloMeaning, x: HloMeaning, of: Ty, chips: int)
    requires
        given_to_all(out, x, chips),
        typed_as(x, of),
        chips > 0,
    ensures
        first_given(out, x, of.element, chips),
{
    reveal(of_first_chip);
    reveal(first_given);
    reveal(typed_as);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips && ((x(w).at)(0, i) matches HloNum::Int(n) && range(
            of.element,
        ).0 <= n <= range(of.element).1) implies (#[trigger] (out(w).at)(c, i)) == (x(w).at)(
        0,
        i,
    ) by {
        reveal(given_to_all);
        assert(x(w).ty == of);
        assert((of_first_chip(chips, x)(w).at)(c, i) == (x(w).at)(0, i));
    }
}

// ---------------------------------------------------------------- The rows of a chip
/// The rows of chip `d` that the exchange gives it, whole.
pub(crate) open spec fn exchanged(part: HloMeaning, to: Ty, chips: u64) -> HloMeaning {
    if chips == 1 {
        part
    } else {
        means::all_to_all(Cut { axis: 1, parts: chips }, 0, part, to)
    }
}

/// Element `e` of its row `r` is what chip `e / n` has of row `d * own + r`.
pub(crate) proof fn lemma_exchanged(
    part: HloMeaning,
    of: Ty,
    to: Ty,
    chips: u64,
    w: RunStart,
    at: (int, int, int),
)
    requires
        w.chips == chips && chips > 0 && (w.exact || !float_format(to.element)),
        part(w).ty == of,
        of.shape.len() == 2 && to.shape.len() == 2,
        of.shape[0] == to.shape[0] * chips,
        of.shape[1] > 0,
        0 <= at.0 < chips && 0 <= at.1 < to.shape[0] && 0 <= at.2 < of.shape[1] * chips,
    ensures
        cell(exchanged(part, to, chips)(w), at.0, at.1, at.2) == cell(
            part(w),
            at.2 / of.shape[1] as int,
            at.0 * to.shape[0] + at.1,
            at.2 % of.shape[1] as int,
        ),
{
    let (d, r, e) = at;
    let (own, n) = (to.shape[0] as int, of.shape[1] as int);
    if chips == 1 {
        vstd::arithmetic::mul::lemma_mul_basics(n);
        vstd::arithmetic::mul::lemma_mul_basics(own);
        vstd::arithmetic::div_mod::lemma_small_mod(e as nat, n as nat);
        vstd::arithmetic::div_mod::lemma_basic_div(e, n);
    } else {
        lemma_holds_own(chips as int, d, e / n);
        reveal(all_to_all);
        let i = seq![r, e];
        let part = d / (w.chips as int / chips as int);
        assert(part == d);
        assert(i.update(1, i[1] % n).update(0, i[0] + part * own) =~= seq![d * own + r, e % n]);
    }
}

/// The rows of chip `d` out of an array that it has whole.
pub(crate) open spec fn run_of(x: HloMeaning, runs: Ty, to: Ty) -> HloMeaning {
    means::take_rows(means::reshape(x, runs), part_of(1), to)
}

/// Element `e` of its row `r` is that of row `d * own + r` there.
pub(crate) proof fn lemma_run_of(
    x: HloMeaning,
    of: Ty,
    size: (u64, u64),
    w: RunStart,
    at: (int, int, int),
)
    requires
        ({
            let (chips, own) = size;
            &&& w.exact || !float_format(of.element)
            &&& x(w).ty == of && of.shape.len() == 2 && of.shape[0] == chips * own
            &&& 0 < chips <= i32::MAX
            &&& 0 <= at.0 < chips && 0 <= at.1 < own && 0 <= at.2 < of.shape[1]
        }),
    ensures
        ({
            let (chips, own) = size;
            let runs = Ty { element: of.element, shape: seq![chips, own, of.shape[1]] };
            let to = Ty { element: of.element, shape: seq![own, of.shape[1]] };
            cell(run_of(x, runs, to)(w), at.0, at.1, at.2) == cell(
                x(w),
                at.0,
                at.0 * own + at.1,
                at.2,
            )
        }),
{
    let ((chips, own), (d, r, e)) = (size, at);
    let length = of.shape[1];
    assert(of.shape =~= seq![of.shape[0], length]);
    lemma_digits(d as nat, chips as nat, r as nat, own as nat);
    lemma_three((chips, own, length), (d, r, e));
    lemma_two(of.shape[0], length, d * own + r, e);
    let i = seq![r, e];
    lemma_part_number(w, d, i.take(0));
    assert(seq![d] + i.skip(0) =~= seq![d, r, e]);
}

/// The chips' rows one behind the other.
pub(crate) open spec fn gathered_rows(x: HloMeaning, to: Ty, chips: u64) -> HloMeaning {
    if chips == 1 {
        x
    } else {
        means::all_gather(Cut { axis: 0, parts: chips }, x, to)
    }
}

/// Row `i` is chip `i / own`'s row `i % own`.
proof fn lemma_gathered_row(
    x: HloMeaning,
    own: u64,
    to: Ty,
    chips: u64,
    w: RunStart,
    at: (int, int),
)
    requires
        w.chips == chips && chips > 0 && !float_format(to.element),
        x(w).ty.shape == seq![own, 1],
        0 <= at.0 < chips,
        0 <= at.1 < own * chips,
    ensures
        own > 0,
        0 <= at.1 / own as int && at.1 / (own as int) < chips,
        cell(gathered_rows(x, to, chips)(w), at.0, at.1, 0) == cell(
            x(w),
            if chips == 1 {
                at.0
            } else {
                at.1 / own as int
            },
            at.1 % own as int,
            0,
        ),
{
    let (c, i) = at;
    vstd::arithmetic::mul::lemma_mul_is_commutative(own as int, chips as int);
    assert(own > 0) by {
        vstd::arithmetic::mul::lemma_mul_basics(chips as int);
    }
    lemma_index_digits(i as nat, chips as nat, own as nat);
    if chips == 1 {
        vstd::arithmetic::div_mod::lemma_small_mod(i as nat, own as nat);
    } else {
        lemma_holds_own(chips as int, c, i / own as int);
        reveal(all_gather);
        assert(seq![i, 0int].update(0, i % own as int) =~= seq![i % own as int, 0]);
    }
}

// ---------------------------------------------------------------- The whole
/// The values on the way.
pub ghost struct SharedValues {
    /// The chips.
    pub chips: u64,
    /// All rows.
    pub rows: u64,
    /// The rows of one chip.
    pub own: u64,
    /// The numbers of a part.
    pub n: u64,
    /// The format of the logits.
    pub of: Element,
    /// The type of the position.
    pub at: Element,
    /// What each chip has of the logits.
    pub part: HloMeaning,
    /// The settings of all rows.
    pub settings: HloMeaning,
    /// The positions of all rows.
    pub position: HloMeaning,
    /// The tokens that a chip chose for its rows.
    pub tokens: HloMeaning,
}

/// **Settings that ask for such a draw are those of a row that draws** (`is_a_draw`), where the
/// chip has them as 32-bit words.
proof fn lemma_is_a_draw(given: (HloValue, HloValue, HloValue), c: int, r: int)
    requires
        is_row(given.0, c, r) && is_row(given.1, c, r) && is_row(given.2, c, r),
        given.1.ty.element is U32 && given.1.ty.shape[1] == 7,
        draws_by(row_of(given.1, c, r)),
    ensures
        is_a_draw(given, c, r),
{
    let (s, b) = (row_of(given.1, c, r), words_of(given.1, c, r));
    assert forall|j: int| 0 <= j < 7 implies #[trigger] b[j] as real == s[j] by {
        reveal(row_of);
        reveal(is_row);
        assert(is_known(Element::U32, cell(given.1, c, r, j)));
    }
    assert(b[0] as real == s[0] && b[1] as real == s[1] && b[2] as real == s[2] && b[3] as real
        == s[3]);
    assert forall|j: int| 0 <= j < 7 implies 0 <= #[trigger] b[j] < 0x1_0000_0000 by {
        assert(b[j] as real == s[j]);
    }
    reveal(is_a_draw);
}

impl SharedValues {
    /// The type of a chip's own logits, whole.
    pub(crate) open spec fn whole(self) -> Ty {
        Ty { element: self.of, shape: seq![self.own, (self.n * self.chips) as u64] }
    }

    /// The logits that a chip chooses from.
    pub(crate) open spec fn logits(self) -> HloMeaning {
        exchanged(self.part, self.whole(), self.chips)
    }

    /// A chip's own rows of an array `x` of `e` with `length` numbers a row.
    pub(crate) open spec fn run(self, x: HloMeaning, e: Element, length: u64) -> HloMeaning {
        run_of(
            x,
            Ty { element: e, shape: seq![self.chips, self.own, length] },
            Ty { element: e, shape: seq![self.own, length] },
        )
    }

    /// What a chip chooses from: the logits, the settings and the positions of its own rows.
    pub(crate) open spec fn given(self) -> (HloMeaning, HloMeaning, HloMeaning) {
        (
            self.logits(),
            self.run(self.settings, Element::U32, 7),
            self.run(self.position, self.at, 1),
        )
    }

    /// The tokens of all rows, as the first chip has them, on every chip.
    pub(crate) open spec fn is_given(self, out: HloMeaning) -> bool {
        let all = gathered_rows(
            self.tokens,
            Ty { element: Element::I64, shape: seq![self.rows, 1] },
            self.chips,
        );
        first_given(out, all, Element::I64, self.chips as int)
    }

    /// The sizes fit, the values have their types, and the chip chose as the operator does.
    pub(crate) open spec fn chose(self) -> bool {
        &&& 0 < self.chips <= i32::MAX && self.rows == self.chips * self.own
        &&& 0 < self.n && self.n * self.chips <= i64::MAX && float_format(self.of)
        &&& !float_format(self.at)
        &&& typed_as(self.part, Ty { element: self.of, shape: seq![self.rows, self.n] })
        &&& typed_as(self.settings, Ty { element: Element::U32, shape: seq![self.rows, 7] })
        &&& typed_as(self.position, Ty { element: self.at, shape: seq![self.rows, 1] })
        &&& typed_as(self.tokens, Ty { element: Element::I64, shape: seq![self.own, 1] })
        &&& lowers::<Sample>(
            seq![(self.n * self.chips) as nat],
            self.own as int,
            seq![
                OperandMeaning::Rows(self.logits()),
                OperandMeaning::Rows(self.run(self.settings, Element::U32, 7)),
                OperandMeaning::Rows(self.run(self.position, self.at, 1)),
            ],
            self.tokens,
        )
        &&& draws((self.own, (self.n * self.chips) as u64), self.given(), self.tokens)
        &&& all_between(self.tokens, -2, self.n * self.chips - 1)
    }

    /// And `out` is what all chips have of it.
    pub(crate) open spec fn right(self, out: HloMeaning) -> bool {
        &&& self.chose()
        &&& typed_as(out, Ty { element: Element::I64, shape: seq![self.rows, 1] })
        &&& self.is_given(out)
    }

    /// The range of every token, on each chip, and that all have the same one.
    pub(crate) proof fn lemma_between(self, out: HloMeaning)
        requires
            self.right(out),
        ensures
            between_on(out, self.chips as int, -2, self.n * self.chips - 1),
            one_for_all(out, self.chips as int),
    {
        let to = Ty { element: Element::I64, shape: seq![self.rows, 1] };
        let all = gathered_rows(self.tokens, to, self.chips);
        reveal(between_on);
        reveal(first_given);
        assert forall|w: RunStart, c: int, i: HloIndex|
            w.chips == self.chips && 0 <= c < self.chips implies ((#[trigger] (out(w).at)(
            c,
            i,
        )) matches HloNum::Int(n) && -2 <= n <= self.n * self.chips - 1) by {
            reveal(all_between);
            reveal(all_gather);
            let own = (self.tokens)(w).ty.shape[0] as int;
            let there = i.update(0, i[0] % own);
            let who = holder(w.chips as int, self.chips as int, 0, i[0] / own);
            assert(((self.tokens)(w).at)(who, there) is Int && ((self.tokens)(w).at)(0, i) is Int);
            assert((all(w).at)(0, i) == if self.chips == 1 {
                ((self.tokens)(w).at)(0, i)
            } else {
                ((self.tokens)(w).at)(who, there)
            });
        }
        reveal(one_for_all);
        assert forall|w: RunStart, c: int, i: HloIndex|
            w.chips == self.chips && 0 <= c < self.chips implies #[trigger] (out(w).at)(c, i) == (
        out(w).at)(0, i) by {
            let m = (out(w).at)(0, i);
            reveal(all_between);
            reveal(all_gather);
            let own = (self.tokens)(w).ty.shape[0] as int;
            let there = i.update(0, i[0] % own);
            let who = holder(w.chips as int, self.chips as int, 0, i[0] / own);
            assert(((self.tokens)(w).at)(who, there) is Int && ((self.tokens)(w).at)(0, i) is Int);
            assert((all(w).at)(0, i) == if self.chips == 1 {
                ((self.tokens)(w).at)(0, i)
            } else {
                ((self.tokens)(w).at)(who, there)
            });
        }
    }

    /// **Each row's token is chosen of all parts.**
    pub(crate) proof fn lemma_chosen(self, out: HloMeaning)
        requires
            self.right(out),
        ensures
            chosen_of_parts(
                out,
                self.part,
                (self.settings, self.position),
                (self.chips, self.rows, self.n),
            ),
    {
        let own = self.rows as int / self.chips as int;
        assert(own == self.own) by {
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(
                self.own as int,
                self.chips as int,
            );
            vstd::arithmetic::mul::lemma_mul_is_commutative(self.own as int, self.chips as int);
        }
        reveal(chosen_of_parts);
        assert forall|w: RunStart, c: int, i: int|
            #![trigger is_row(out(w), c, i)]
            w.exact && w.chips == self.chips && 0 <= c < self.chips && 0 <= i < self.rows
                && parts_known(self.part, w, i) && is_row((self.settings)(w), i / own, i) && is_row(
                (self.position)(w),
                i / own,
                i,
            ) implies {
            let ins = seq![
                seq![row_of_parts(self.part, w, self.n as int, i)],
                seq![row_of((self.settings)(w), i / own, i)],
                seq![row_of((self.position)(w), i / own, i)],
            ];
            Sample::exact(seq![(self.chips * self.n) as nat], ins) matches Some(t) ==> is_row(
                out(w),
                c,
                i,
            ) && row_of(out(w), c, i) == t
        } by {
            vstd::arithmetic::mul::lemma_mul_is_commutative(self.n as int, self.chips as int);
            self.lemma_chosen_at(out, w, c, i);
        }
    }

    /// **And each drawn row's is one that the operator accepts.**
    pub(crate) proof fn lemma_drawn(self, out: HloMeaning)
        requires
            self.right(out),
        ensures
            drawn_of_parts(
                out,
                self.part,
                (self.settings, self.position),
                (self.chips, self.rows, self.n),
            ),
    {
        let own = self.rows as int / self.chips as int;
        assert(own == self.own) by {
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(
                self.own as int,
                self.chips as int,
            );
            vstd::arithmetic::mul::lemma_mul_is_commutative(self.own as int, self.chips as int);
        }
        reveal(drawn_of_parts);
        assert forall|w: RunStart, c: int, i: int|
            #![trigger is_row(out(w), c, i)]
            w.exact && reads_f32(w.decode) && w.chips == self.chips && 0 <= c < self.chips && 0 <= i
                < self.rows && parts_known(self.part, w, i) && is_row(
                (self.settings)(w),
                i / own,
                i,
            ) && is_row((self.position)(w), i / own, i) && draws_by(
                row_of((self.settings)(w), i / own, i),
            ) implies {
            let ins = seq![
                seq![row_of_parts(self.part, w, self.n as int, i)],
                seq![row_of((self.settings)(w), i / own, i)],
                seq![row_of((self.position)(w), i / own, i)],
            ];
            is_row(out(w), c, i) && Sample::decides(
                seq![(self.chips * self.n) as nat],
                ins,
                row_of(out(w), c, i),
            )
        } by {
            vstd::arithmetic::mul::lemma_mul_is_commutative(self.n as int, self.chips as int);
            self.lemma_drawn_at(out, w, c, i);
        }
    }

    /// One drawn row on one chip.
    proof fn lemma_drawn_at(self, out: HloMeaning, w: RunStart, c: int, i: int)
        requires
            self.right(out),
            w.exact && reads_f32(w.decode) && w.chips == self.chips,
            0 <= c < self.chips,
            0 <= i < self.rows,
            parts_known(self.part, w, i),
            is_row((self.settings)(w), i / self.own as int, i),
            is_row((self.position)(w), i / self.own as int, i),
            draws_by(row_of((self.settings)(w), i / self.own as int, i)),
        ensures
            ({
                let d = i / self.own as int;
                let ins = seq![
                    seq![row_of_parts(self.part, w, self.n as int, i)],
                    seq![row_of((self.settings)(w), d, i)],
                    seq![row_of((self.position)(w), d, i)],
                ];
                is_row(out(w), c, i) && Sample::decides(
                    seq![(self.n * self.chips) as nat],
                    ins,
                    row_of(out(w), c, i),
                )
            }),
    {
        assert((self.part)(w).ty == (Ty { element: self.of, shape: seq![self.rows, self.n] }) && (
        self.settings)(w).ty == (Ty { element: Element::U32, shape: seq![self.rows, 7] }) && (
        self.position)(w).ty == (Ty { element: self.at, shape: seq![self.rows, 1] }) && (
        self.tokens)(w).ty == (Ty { element: Element::I64, shape: seq![self.own, 1] }) && out(w).ty
            == (Ty { element: Element::I64, shape: seq![self.rows, 1] })) by {
            reveal(typed_as);
        }
        self.lemma_operands(w, i);
        let (d, r) = (i / self.own as int, i % self.own as int);
        let size = (self.own, (self.n * self.chips) as u64);
        let given = (self.given().0(w), self.given().1(w), self.given().2(w));
        lemma_is_a_draw(given, d, r);
        assert(is_drawn(size, given, (self.tokens)(w), d, r)) by {
            reveal(draws);
            assert(draws_here(given, w, d, r)) by {
                reveal(draws_here);
            }
        }
        let t = row_of((self.tokens)(w), d, r);
        assert(is_row((self.tokens)(w), d, r) && Sample::decides(
            seq![size.1 as nat],
            seq![
                seq![row_of(given.0, d, r)],
                seq![row_of(given.1, d, r)],
                seq![row_of(given.2, d, r)],
            ],
            t,
        )) by {
            reveal(is_drawn);
            reveal(is_row);
            reveal(row_of);
            assert(t =~= seq![cell((self.tokens)(w), d, r, 0)->Int_0 as real]);
        }
        self.lemma_token_everywhere(out, w, c, i, t);
    }

    /// The operands of row `i` on the chip that chooses for it.
    proof fn lemma_operands(self, w: RunStart, i: int)
        requires
            w.exact && w.chips == self.chips,
            0 < self.chips <= i32::MAX && self.rows == self.chips * self.own,
            0 < self.n && self.n * self.chips <= u64::MAX && float_format(self.of),
            !float_format(self.at),
            (self.part)(w).ty == (Ty { element: self.of, shape: seq![self.rows, self.n] }),
            (self.settings)(w).ty == (Ty { element: Element::U32, shape: seq![self.rows, 7] }),
            (self.position)(w).ty == (Ty { element: self.at, shape: seq![self.rows, 1] }),
            0 <= i < self.rows,
            parts_known(self.part, w, i),
            is_row((self.settings)(w), i / self.own as int, i),
            is_row((self.position)(w), i / self.own as int, i),
        ensures
            ({
                let (d, r) = (i / self.own as int, i % self.own as int);
                let (s, p) = (
                    self.run(self.settings, Element::U32, 7),
                    self.run(self.position, self.at, 1),
                );
                &&& 0 <= d < self.chips && 0 <= r < self.own
                &&& is_row(self.logits()(w), d, r) && row_of(self.logits()(w), d, r)
                    == row_of_parts(self.part, w, self.n as int, i)
                &&& is_row(s(w), d, r) && row_of(s(w), d, r) == row_of((self.settings)(w), d, i)
                &&& is_row(p(w), d, r) && row_of(p(w), d, r) == row_of((self.position)(w), d, i)
            }),
    {
        lemma_index_digits(i as nat, self.chips as nat, self.own as nat);
        let (d, r) = (i / self.own as int, i % self.own as int);
        assert(d * self.own + r == i);
        let of = Ty { element: self.of, shape: seq![self.rows, self.n] };
        vstd::arithmetic::mul::lemma_mul_is_commutative(self.own as int, self.chips as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(self.n as int, self.chips as int);
        let whole = self.logits()(w);
        assert(whole.ty.element == self.of && whole.ty.shape.len() == 2 && whole.ty.shape[1]
            == self.n * self.chips) by {
            reveal(all_to_all);
        }
        assert forall|e: int| 0 <= e < self.n * self.chips implies #[trigger] cell(whole, d, r, e)
            == cell((self.part)(w), e / self.n as int, i, e % self.n as int) && cell(
            whole,
            d,
            r,
            e,
        ) is Real by {
            lemma_exchanged(self.part, of, self.whole(), self.chips, w, (d, r, e));
            lemma_index_digits(e as nat, self.chips as nat, self.n as nat);
            reveal(parts_known);
            assert(is_row((self.part)(w), e / self.n as int, i));
            reveal(is_row);
            assert(is_known(
                self.of,
                cell((self.part)(w), e / self.n as int, i, e % self.n as int),
            ));
        }
        reveal(is_row);
        reveal(row_of);
        assert(row_of(whole, d, r) =~= row_of_parts(self.part, w, self.n as int, i));
        self.lemma_run(self.settings, Element::U32, 7, w, i);
        self.lemma_run(self.position, self.at, 1, w, i);
    }

    /// Row `i` of an array that the chip has whole, among its own rows.
    proof fn lemma_run(self, x: HloMeaning, e: Element, length: u64, w: RunStart, i: int)
        requires
            0 < self.chips <= i32::MAX && self.rows == self.chips * self.own,
            !float_format(e),
            x(w).ty == (Ty { element: e, shape: seq![self.rows, length] }),
            0 <= i < self.rows,
            is_row(x(w), i / self.own as int, i),
        ensures
            ({
                let (d, r, mine) = (
                    i / self.own as int,
                    i % self.own as int,
                    self.run(x, e, length)(w),
                );
                is_row(mine, d, r) && row_of(mine, d, r) == row_of(x(w), d, i)
            }),
    {
        lemma_index_digits(i as nat, self.chips as nat, self.own as nat);
        let (d, r, mine) = (i / self.own as int, i % self.own as int, self.run(x, e, length)(w));
        let of = Ty { element: e, shape: seq![self.rows, length] };
        assert(d * self.own + r == i);
        assert forall|k: int| 0 <= k < length implies #[trigger] cell(mine, d, r, k) == cell(
            x(w),
            d,
            i,
            k,
        ) by {
            lemma_run_of(x, of, (self.chips, self.own), w, (d, r, k));
        }
        reveal(is_row);
        reveal(row_of);
        assert(row_of(mine, d, r) =~= row_of(x(w), d, i));
    }

    /// One row on one chip.
    proof fn lemma_chosen_at(self, out: HloMeaning, w: RunStart, c: int, i: int)
        requires
            self.right(out),
            w.exact && w.chips == self.chips,
            0 <= c < self.chips,
            0 <= i < self.rows,
            parts_known(self.part, w, i),
            is_row((self.settings)(w), i / self.own as int, i),
            is_row((self.position)(w), i / self.own as int, i),
        ensures
            ({
                let d = i / self.own as int;
                let ins = seq![
                    seq![row_of_parts(self.part, w, self.n as int, i)],
                    seq![row_of((self.settings)(w), d, i)],
                    seq![row_of((self.position)(w), d, i)],
                ];
                Sample::exact(seq![(self.n * self.chips) as nat], ins) matches Some(t) ==> is_row(
                    out(w),
                    c,
                    i,
                ) && row_of(out(w), c, i) == t
            }),
    {
        reveal(tensors_at);
        assert((self.part)(w).ty == (Ty { element: self.of, shape: seq![self.rows, self.n] }) && (
        self.settings)(w).ty == (Ty { element: Element::U32, shape: seq![self.rows, 7] }) && (
        self.position)(w).ty == (Ty { element: self.at, shape: seq![self.rows, 1] }) && (
        self.tokens)(w).ty == (Ty { element: Element::I64, shape: seq![self.own, 1] }) && out(w).ty
            == (Ty { element: Element::I64, shape: seq![self.rows, 1] })) by {
            reveal(typed_as);
        }
        self.lemma_operands(w, i);
        let (d, r) = (i / self.own as int, i % self.own as int);
        let words = seq![(self.n * self.chips) as nat];
        let xs = seq![
            OperandMeaning::Rows(self.logits()),
            OperandMeaning::Rows(self.run(self.settings, Element::U32, 7)),
            OperandMeaning::Rows(self.run(self.position, self.at, 1)),
        ];
        let ins = seq![
            seq![row_of_parts(self.part, w, self.n as int, i)],
            seq![row_of((self.settings)(w), d, i)],
            seq![row_of((self.position)(w), d, i)],
        ];
        assert(all_known(xs, w, d, r) && tensors_of(xs, w, d, r) =~= ins) by {
            reveal(all_known);
            reveal(tensor_of);
        }
        if Sample::exact(words, ins) is Some {
            let t = Sample::exact(words, ins)->0;
            assert(is_row((self.tokens)(w), d, r) && row_of((self.tokens)(w), d, r) == t) by {
                reveal(lowers);
                assert(lowers_at::<Sample>(words, xs, self.tokens, w, d, r));
                reveal(lowers_at);
            }
            self.lemma_token_everywhere(out, w, c, i, t);
        }
    }

    /// The token that the row's chip chose is the token of the row on every chip.
    proof fn lemma_token_everywhere(self, out: HloMeaning, w: RunStart, c: int, i: int, t: Tensor)
        requires
            w.chips == self.chips && 0 < self.chips && self.rows == self.chips * self.own,
            (self.tokens)(w).ty == (Ty { element: Element::I64, shape: seq![self.own, 1] }),
            out(w).ty == (Ty { element: Element::I64, shape: seq![self.rows, 1] }),
            all_between(self.tokens, -2, self.n * self.chips - 1),
            self.n * self.chips <= i64::MAX,
            self.is_given(out),
            0 <= c < self.chips,
            0 <= i < self.rows,
            is_row((self.tokens)(w), i / self.own as int, i % self.own as int),
            row_of((self.tokens)(w), i / self.own as int, i % self.own as int) == t,
        ensures
            is_row(out(w), c, i),
            row_of(out(w), c, i) == t,
    {
        let to = Ty { element: Element::I64, shape: seq![self.rows, 1] };
        let all = gathered_rows(self.tokens, to, self.chips);
        vstd::arithmetic::mul::lemma_mul_is_commutative(self.own as int, self.chips as int);
        lemma_gathered_row(self.tokens, self.own, to, self.chips, w, (0, i));
        let (d, r) = (i / self.own as int, i % self.own as int);
        let one = cell((self.tokens)(w), d, r, 0);
        reveal(is_row);
        reveal(row_of);
        assert(is_known(Element::I64, one));
        assert(cell(all(w), 0, i, 0) == one);
        assert(range(Element::I64).0 <= one->Int_0 <= range(Element::I64).1) by {
            reveal(all_between);
        }
        assert(cell(out(w), c, i, 0) == one) by {
            reveal(first_given);
        }
        assert(row_of(out(w), c, i) =~= t);
    }
}

} // verus!
