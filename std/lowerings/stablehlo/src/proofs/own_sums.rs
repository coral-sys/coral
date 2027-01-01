//! **A sum over the chips that is made by one chip for each row** ([`crate::emit::shared_out`]):
//! the exchange gives each chip its own rows of every chip's part, side by side in the chips'
//! order; there they are added, and a gather gives the sums to all. That is `coral/add` of the
//! parts (`joins`), as the sum by the chips together is.
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Fold, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    hyper::*,
    joins::*,
    moves::copies_shape,
    norm::rows_of,
    rows::*,
    shared_out::*,
    shared_rows::{exchanged, lemma_exchanged},
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{index::lemma_digits, sum::sum_range};
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::{add_exact, Add};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The values of such a sum, in their order.
pub ghost struct OwnSums {
    /// Each chip's part, with all rows, as it is given.
    pub x: HloMeaning,
    /// The same in the format of the sum, in which it crosses the chips.
    pub same: HloMeaning,
    /// The chip's own rows of all parts, side by side.
    pub beside: HloMeaning,
    /// The same with a line for each part.
    pub apart: HloMeaning,
    /// The same in the format that they are added in.
    pub wide: HloMeaning,
    /// Their sum.
    pub added: HloMeaning,
    /// The sum in the format that it is stored in.
    pub own: HloMeaning,
    /// The sums of all rows.
    pub all: HloMeaning,
}

/// How many chips there are, the rows that each has for itself, and the numbers of a row.
pub ghost struct OwnSizes {
    /// The chips.
    pub chips: u64,
    /// The rows of each.
    pub each: u64,
    /// The numbers of a row.
    pub n: u64,
}

impl OwnSizes {
    /// The rows of all chips.
    pub(crate) open spec fn rows(self) -> int {
        self.chips * self.each
    }

    /// A chip's own rows, `n` numbers each.
    pub(crate) open spec fn sums(self, e: Element) -> Ty {
        Ty { element: e, shape: seq![self.each, self.n] }
    }

    /// A chip's own rows of all parts, side by side.
    pub(crate) open spec fn beside(self, e: Element) -> Ty {
        Ty { element: e, shape: rows_of(self.each, self.chips, self.n) }
    }

    /// A chip's own rows, with a line for each part.
    pub(crate) open spec fn lines(self, e: Element) -> Ty {
        Ty { element: e, shape: copies_shape(self.each, self.chips, self.n) }
    }
}

impl OwnSums {
    /// Each value is made of the one before it: `given` is the parts' format, `stored` the sum's.
    pub(crate) open spec fn made(self, s: OwnSizes, given: Element, stored: Element) -> bool {
        &&& 0 < s.chips && s.rows() <= u64::MAX && s.chips * s.n <= u64::MAX
        &&& float_format(stored)
        &&& typed_as(self.x, Ty { element: given, shape: seq![s.rows() as u64, s.n] })
        &&& same_numbers(self.same, self.x)
        &&& typed_as(self.same, Ty { element: stored, shape: seq![s.rows() as u64, s.n] })
        &&& self.beside == exchanged(self.same, s.beside(stored), s.chips)
        &&& typed_as(self.beside, s.beside(stored))
        &&& self.apart == means::reshape(self.beside, s.lines(stored))
        &&& same_numbers(self.wide, self.apart) && typed_as(self.wide, s.lines(Element::F32))
        &&& self.added == means::reduce(Fold::Add, seq![1usize], self.wide, s.sums(Element::F32))
        &&& typed_as(self.added, s.sums(Element::F32))
        &&& same_numbers(self.own, self.added) && typed_as(self.own, s.sums(stored))
        &&& gathers(self.all, self.own, (s.chips as int, s.rows()))
    }
}

/// Number `e` of chip `p`'s part, in its line of row `r` of chip `o`.
proof fn lemma_part_in_line(
    v: OwnSums,
    s: OwnSizes,
    (given, stored): (Element, Element),
    at: CubePlace,
    f: real,
)
    requires
        v.made(s, given, stored) && at.w.exact && at.w.chips == s.chips,
        0 <= at.c < s.chips && at.is_in((s.each, s.chips, s.n)),
        cell((v.same)(at.w), at.p, at.c * s.each + at.i, at.q) == HloNum::Real(f),
    ensures
        at.of(v.wide) == HloNum::Real(f),
{
    let (n, chips) = (s.n as int, s.chips as int);
    let of = Ty { element: stored, shape: seq![s.rows() as u64, s.n] };
    assert((v.same)(at.w).ty == of && (v.beside)(at.w).ty == s.beside(stored)) by {
        reveal(typed_as);
    }
    lemma_as_lines(v.beside, s.lines(stored), (s.each, s.chips, s.n), at);
    lemma_digits(at.p as nat, s.chips as nat, at.q as nat, s.n as nat);
    vstd::arithmetic::mul::lemma_mul_is_commutative(chips, n);
    vstd::arithmetic::mul::lemma_mul_is_commutative(chips, s.each as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(at.p * n + at.q, n, at.p, at.q);
    lemma_exchanged(v.same, of, s.beside(stored), s.chips, at.w, (at.c, at.i, at.p * n + at.q));
    assert(at.of(v.apart) == HloNum::Real(f));
    reveal(same_numbers);
}

/// Number `e` of row `i` of the sums, on the chip that owns the row: `f` has the chips' numbers.
proof fn lemma_own_sum(
    v: OwnSums,
    s: OwnSizes,
    (given, stored): (Element, Element),
    w: RunStart,
    (i, e): (int, int),
    f: spec_fn(int) -> real,
)
    requires
        v.made(s, given, stored) && w.exact && w.chips == s.chips,
        0 <= i < s.rows() && 0 <= e < s.n,
        forall|p: int|
            0 <= p < s.chips ==> #[trigger] cell((v.same)(w), p, i, e) == HloNum::Real(f(p)),
    ensures
        cell((v.own)(w), owner(s.rows(), s.chips as int, i), i % (s.rows() / s.chips as int), e)
            == HloNum::Real(sum_range(f, 0, s.chips as int)),
{
    let (rows, chips) = (s.rows(), s.chips as int);
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(s.each as int, chips);
    vstd::arithmetic::mul::lemma_mul_is_commutative(chips, s.each as int);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(s.each as int, chips);
    assert(rows % chips == 0 && rows / chips == s.each);
    lemma_owner(rows, chips, i);
    let (o, r) = (owner(rows, chips, i), i % (rows / chips));
    let at = CubePlace { w, c: o, i: r, p: 0, q: e };
    assert((v.wide)(w).ty == s.lines(Element::F32)) by {
        reveal(typed_as);
    }
    assert forall|k: int| 0 <= k < s.chips implies #[trigger] entry((v.wide)(w), o, r, k, e)
        == HloNum::Real(f(k)) by {
        assert(cell((v.same)(w), k, i, e) == HloNum::Real(f(k)));
        let one = CubePlace { w, c: o, i: r, p: k, q: e };
        lemma_part_in_line(v, s, (given, stored), one, f(k));
        assert(one.of(v.wide) == HloNum::Real(f(k)));
    }
    lemma_sum_of_lines(v.wide, s.sums(Element::F32), (s.each, s.chips, s.n), at, f);
    let whole = HloNum::Real(sum_range(f, 0, s.chips as int));
    assert(cell((v.added)(w), o, r, e) == whole);
    assert((v.added)(w).ty == s.sums(Element::F32)) by {
        reveal(typed_as);
    }
    assert(is_known(Element::F32, whole));
    assert(cell((v.own)(w), o, r, e) == whole) by {
        reveal(same_numbers);
    }
}

/// **The sums that each chip makes of its own rows, gathered, are `coral/add` of the parts.**
pub(crate) proof fn lemma_own_sums(
    words: Seq<nat>,
    v: OwnSums,
    s: OwnSizes,
    (given, stored): (Element, Element),
)
    requires
        v.made(s, given, stored),
        words.len() == 3 && words[0] == s.n && words[1] == s.chips,
    ensures
        joins::<Add>(words, s.chips as int, s.rows(), v.x, v.all),
{
    let (rows, chips) = (s.rows(), s.chips as int);
    reveal(joins);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= i
            < rows implies #[trigger] joins_at::<Add>(words, v.x, v.all, w, c, i) by {
        reveal(joins_at);
        reveal(add_exact);
        let ins = parts_of(v.x, w, i);
        if parts_known(v.x, w, i) && add_exact(words, ins) is Some {
            let want = add_exact(words, ins)->0;
            let (o, r) = (owner(rows, chips, i), i % (rows / chips));
            assert((v.own)(w).ty == s.sums(stored) && (v.x)(w).ty.shape == seq![rows as u64, s.n]
                && (v.x)(w).ty.element == given) by {
                reveal(typed_as);
            }
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((v.own)(w), o, r, e)
                == HloNum::Real(want[e]) by {
                let f = |k: int| ins[k][0][e];
                assert forall|p: int| 0 <= p < s.chips implies #[trigger] cell((v.same)(w), p, i, e)
                    == HloNum::Real(f(p)) by {
                    reveal(parts_known);
                    assert(is_row((v.x)(w), p, i));
                    reveal(is_row);
                    reveal(row_of);
                    assert(is_known(given, cell((v.x)(w), p, i, e)));
                    reveal(same_numbers);
                }
                lemma_own_sum(v, s, (given, stored), w, (i, e), f);
            }
            lemma_row_is((v.own)(w), o, r, want);
            assert(row_there((v.all)(w), c, i) == row_there((v.own)(w), o, r)) by {
                reveal(gathers);
            }
        }
    }
}

} // verus!
