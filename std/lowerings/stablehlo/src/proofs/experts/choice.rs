//! `coral/expert-choice`: which experts the lowering in [`crate::emit::experts::choice`] takes.
//!
//! Two things are said apart. **Whatever the logits are**, no numbers among them too, each row has
//! numbers of experts and none twice (`takes_experts`). And where the logits are numbers no expert
//! left out has a larger one than one taken (`takes_largest`); so the row is one that the operator
//! accepts (`theorem_choice_accepted`): it ranks by a softmax, and the exponential does not fall.
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{drawn::*, means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::same_numbers, given_bits::counts_given, rows::*, sorting::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_real_distrib, lemma_real_mul_comm, lemma_real_mul_pos},
    vector::{lemma_quotient_times, lemma_softmax_den_pos, softmax, softmax_den},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::{
    choice::{
        choice_fits, choice_slack, distinct_below, held, lemma_one_group_choice_within_slack,
        ranking, within_slack, ExpertChoice,
    },
    expert_scores,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::lemma_each_is_one;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_does_not_fall, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A row of floats, one for each expert.
pub(crate) open spec fn is_logits(t: Ty, rows: u64, experts: u64) -> bool {
    float_format(t.element) && t.shape == seq![rows, experts]
}

/// Row `r` of `v` on chip `c` is the integers `ids`.
pub(crate) open spec fn holds_ids(v: HloValue, c: int, r: int, ids: Seq<int>) -> bool {
    forall|j: int| 0 <= j < ids.len() ==> #[trigger] cell(v, c, r, j) == HloNum::Int(ids[j])
}

/// Row `r` of `v` on chip `c` has `chosen` different numbers, each below `experts`.
pub(crate) open spec fn some_experts(
    v: HloValue,
    c: int,
    r: int,
    experts: nat,
    chosen: nat,
) -> bool {
    exists|ids: Seq<int>| distinct_below(ids, chosen, experts) && #[trigger] holds_ids(v, c, r, ids)
}

/// **Each row of `out` has numbers of experts, and none twice**, on every chip, in both readings
/// and whatever the program was given. Nothing is asked of the logits, nor of the row.
#[verifier::opaque]
pub(crate) open spec fn takes_experts(out: HloMeaning, experts: nat, chosen: nat) -> bool {
    forall|w: RunStart, c: int, r: int|
        is_own(w.own) ==> #[trigger] some_experts(out(w), c, r, experts, chosen)
}

/// No expert that `ids` leaves out has a larger logit than one of them.
pub(crate) open spec fn none_larger_left(l: Tensor, ids: Seq<int>) -> bool {
    forall|j: int, e: int|
        0 <= j < ids.len() && 0 <= e < l.len() && !#[trigger] ids.contains(e)
            ==> #[trigger] l[ids[j]] >= l[e]
}

/// The largest first, and of equal ones the one with the lower number: a fact of this program, and
/// not asked by the operator. Both zeros are equal.
pub(crate) open spec fn largest_first(l: Tensor, ids: Seq<int>) -> bool {
    forall|a: int, b: int|
        0 <= a < b < ids.len() ==> l[#[trigger] ids[a]] > l[#[trigger] ids[b]] || (l[ids[a]]
            == l[ids[b]] && ids[a] < ids[b])
}

/// **Where a row's logits are numbers, `out` has the experts with the largest ones.**
#[verifier::opaque]
pub(crate) open spec fn takes_largest(out: HloMeaning, logits: HloMeaning, chosen: nat) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && is_own(w.own) && #[trigger] is_row(logits(w), c, r) ==> exists|ids: Seq<int>|
            {
                let l = row_of(logits(w), c, r);
                &&& distinct_below(ids, chosen, l.len()) && #[trigger] holds_ids(out(w), c, r, ids)
                &&& none_larger_left(l, ids) && largest_first(l, ids)
            }
}

// ---------------------------------------------------------------- The first chip's, on all
/// Row `r` of `v` has the numbers `ids` on each of `chips` chips.
pub(crate) open spec fn all_hold_ids(v: HloValue, chips: int, r: int, ids: Seq<int>) -> bool {
    forall|c: int| 0 <= c < chips ==> #[trigger] holds_ids(v, c, r, ids)
}

/// Every chip has the same `chosen` different numbers below `experts` in row `r`.
pub(crate) open spec fn one_choice(
    v: HloValue,
    chips: int,
    r: int,
    experts: nat,
    chosen: nat,
) -> bool {
    exists|ids: Seq<int>|
        distinct_below(ids, chosen, experts) && #[trigger] all_hold_ids(v, chips, r, ids)
}

/// **Each row of `out` has numbers of experts, none twice, and the same on every chip**, in both
/// readings and whatever the program was given.
#[verifier::opaque]
pub(crate) open spec fn chooses_for_all(
    out: HloMeaning,
    chips: int,
    rows: int,
    experts: nat,
    chosen: nat,
) -> bool {
    forall|w: RunStart, r: int|
        is_own(w.own) && w.chips == chips && 0 <= r < rows ==> #[trigger] one_choice(
            out(w),
            chips,
            r,
            experts,
            chosen,
        )
}

/// **They are the experts with the largest logits**, as the first chip has the logits.
#[verifier::opaque]
pub(crate) open spec fn chooses_largest(
    out: HloMeaning,
    logits: HloMeaning,
    (chips, rows): (int, int),
    chosen: nat,
) -> bool {
    forall|w: RunStart, r: int|
        w.exact && is_own(w.own) && w.chips == chips && 0 <= r < rows && #[trigger] is_row(
            logits(w),
            0,
            r,
        ) ==> exists|ids: Seq<int>|
            {
                let l = row_of(logits(w), 0, r);
                &&& distinct_below(ids, chosen, l.len()) && none_larger_left(l, ids)
                &&& #[trigger] all_hold_ids(out(w), chips, r, ids)
            }
}

/// What the first chip has every chip has, where it was given to all.
proof fn lemma_ids_given(
    (out, own): (HloMeaning, HloMeaning),
    (chips, rows, chosen): (int, u64, u64),
    w: RunStart,
    r: int,
    ids: Seq<int>,
    experts: nat,
)
    requires
        counts_given(out, own, chips) && w.chips == chips && 0 <= r < rows,
        own(w).ty.shape == seq![rows, chosen],
        distinct_below(ids, chosen as nat, experts) && experts <= i32::MAX,
        holds_ids(own(w), 0, r, ids),
    ensures
        all_hold_ids(out(w), chips, r, ids),
{
    reveal(distinct_below);
    assert forall|c: int| 0 <= c < chips implies #[trigger] holds_ids(out(w), c, r, ids) by {
        assert forall|j: int| 0 <= j < ids.len() implies #[trigger] cell(out(w), c, r, j)
            == HloNum::Int(ids[j]) by {
            assert(cell(own(w), 0, r, j) == HloNum::Int(ids[j]) && 0 <= ids[j] < experts);
            assert(inside(own(w).ty.shape, seq![r, j])) by {
                reveal(inside);
            }
            reveal(counts_given);
        }
    }
}

/// **The first chip's choice, given to all, is one for all**, and that of the first one's logits.
pub(crate) proof fn lemma_chooses_for_all(
    (out, own, logits): (HloMeaning, HloMeaning, HloMeaning),
    (chips, rows): (int, u64),
    (experts, chosen): (u64, u64),
    given: Ty,
)
    requires
        counts_given(out, own, chips) && chips > 0 && experts <= i32::MAX,
        typed_as(own, Ty { element: Element::I32, shape: seq![rows, chosen] }),
        typed_as(logits, given) && is_logits(given, rows, experts),
        takes_experts(own, experts as nat, chosen as nat),
        takes_largest(own, logits, chosen as nat),
    ensures
        chooses_for_all(out, chips, rows as int, experts as nat, chosen as nat),
        chooses_largest(out, logits, (chips, rows as int), chosen as nat),
{
    let of = (experts as nat, chosen as nat);
    reveal(typed_as);
    assert(chooses_for_all(out, chips, rows as int, of.0, of.1)) by {
        reveal(chooses_for_all);
        assert forall|w: RunStart, r: int|
            is_own(w.own) && w.chips == chips && 0 <= r < rows implies #[trigger] one_choice(
            out(w),
            chips,
            r,
            of.0,
            of.1,
        ) by {
            assert(some_experts(own(w), 0, r, of.0, of.1)) by {
                reveal(takes_experts);
            }
            let ids = choose|ids: Seq<int>|
                distinct_below(ids, of.1, of.0) && #[trigger] holds_ids(own(w), 0, r, ids);
            assert(own(w).ty.shape == seq![rows, chosen]);
            lemma_ids_given((out, own), (chips, rows, chosen), w, r, ids, of.0);
        }
    }
    reveal(chooses_largest);
    assert forall|w: RunStart, r: int|
        w.exact && is_own(w.own) && w.chips == chips && 0 <= r < rows && #[trigger] is_row(
            logits(w),
            0,
            r,
        ) implies exists|ids: Seq<int>|
        {
            let l = row_of(logits(w), 0, r);
            &&& distinct_below(ids, of.1, l.len()) && none_larger_left(l, ids)
            &&& #[trigger] all_hold_ids(out(w), chips, r, ids)
        } by {
        let l = row_of(logits(w), 0, r);
        reveal(takes_largest);
        let ids = choose|ids: Seq<int>|
            distinct_below(ids, of.1, l.len()) && #[trigger] holds_ids(own(w), 0, r, ids)
                && none_larger_left(l, ids) && largest_first(l, ids);
        assert(logits(w).ty == given && own(w).ty.shape == seq![rows, chosen]);
        assert(l.len() == experts) by {
            reveal(row_of);
        }
        lemma_ids_given((out, own), (chips, rows, chosen), w, r, ids, of.0);
        assert(all_hold_ids(out(w), chips, r, ids));
    }
}

/// **On the first chip the choice that went to all is that chip's own**, so what it made of its own
/// choice it made of the one that all have.
pub(crate) proof fn lemma_own_is_given(
    (out, own): (HloMeaning, HloMeaning),
    (chips, rows): (int, u64),
    (experts, chosen): (u64, u64),
    w: RunStart,
    r: int,
)
    requires
        counts_given(out, own, chips) && chips > 0 && experts <= i32::MAX,
        typed_as(own, Ty { element: Element::I32, shape: seq![rows, chosen] }),
        typed_as(out, Ty { element: Element::I32, shape: seq![rows, chosen] }),
        takes_experts(own, experts as nat, chosen as nat),
        is_own(w.own) && w.chips == chips && 0 <= r < rows,
    ensures
        is_row(own(w), 0, r) && is_row(out(w), 0, r),
        row_of(own(w), 0, r) == row_of(out(w), 0, r),
{
    reveal(typed_as);
    assert(some_experts(own(w), 0, r, experts as nat, chosen as nat)) by {
        reveal(takes_experts);
    }
    let ids = choose|ids: Seq<int>|
        distinct_below(ids, chosen as nat, experts as nat) && #[trigger] holds_ids(
            own(w),
            0,
            r,
            ids,
        );
    assert(own(w).ty.shape == seq![rows, chosen] && out(w).ty.shape == seq![rows, chosen]);
    assert(ids.len() == chosen) by {
        reveal(distinct_below);
    }
    lemma_ids_given((out, own), (chips, rows, chosen), w, r, ids, experts as nat);
    assert(holds_ids(out(w), 0, r, ids));
    lemma_holds_row(own(w), 0, r, ids);
    lemma_holds_row(out(w), 0, r, ids);
}

/// Such a row is known, and is these numbers.
pub(crate) proof fn lemma_holds_row(v: HloValue, c: int, r: int, ids: Seq<int>)
    requires
        v.ty.element is I32 && v.ty.shape.len() == 2 && v.ty.shape[1] == ids.len(),
        holds_ids(v, c, r, ids),
    ensures
        is_row(v, c, r) && row_of(v, c, r) == held(ids),
{
    reveal(is_row);
    reveal(row_of);
    assert(row_of(v, c, r) =~= held(ids));
}

/// How many of what the lowering works on.
pub ghost struct ChoiceSizes {
    /// The rows.
    pub rows: u64,
    /// The experts.
    pub experts: u64,
    /// How many a row takes.
    pub chosen: u64,
}

impl ChoiceSizes {
    /// A number an expert, of format `e`.
    pub(crate) open spec fn each(self, e: Element) -> Ty {
        Ty { element: e, shape: seq![self.rows, self.experts] }
    }

    /// The numbers that are taken.
    pub(crate) open spec fn taken(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.rows, self.chosen] }
    }

    /// The integers that stand in the order of the logits, made of the bits of `same`, which are
    /// the same numbers in f32.
    pub(crate) open spec fn key(self, logits: HloMeaning, same: HloMeaning) -> HloMeaning {
        let to = self.each(Element::U32);
        means::rank_key(logits, means::bits_as(same, to), to)
    }

    /// What the calls make of the keys; `at` is the number of the sort.
    pub(crate) open spec fn chosen_by(self, at: int, key: HloMeaning) -> HloMeaning {
        let ranked = means::sorted(
            at,
            key,
            means::iota(1, self.each(Element::I32)),
            self.each(Element::I32),
        );
        means::slice(sliced_from(2, 1, 0), ranked, self.taken())
    }

    /// The order in which a row's experts come.
    pub(crate) open spec fn order(
        self,
        at: int,
        key: HloMeaning,
        w: RunStart,
        c: int,
        r: int,
    ) -> Seq<int> {
        order_of(w, at, key(w), c, seq![r])
    }

    /// The row is the first ones of that order, whatever the logits are.
    proof fn lemma_first_ones(self, at: int, by: HloMeaning, w: RunStart, c: int, r: int)
        requires
            by(w).ty == self.each(Element::U32),
            self.chosen <= self.experts <= i32::MAX,
            is_own(w.own),
        ensures
            ({
                let ids = self.order(at, by, w, c, r).take(self.chosen as int);
                &&& is_order(self.order(at, by, w, c, r), self.experts as nat)
                &&& distinct_below(ids, self.chosen as nat, self.experts as nat)
                &&& holds_ids(self.chosen_by(at, by)(w), c, r, ids)
            }),
    {
        reveal(is_order);
        let key = by(w);
        let numbers = means::iota(1, self.each(Element::I32))(w);
        let o = self.order(at, by, w, c, r);
        let ids = o.take(self.chosen as int);
        lemma_puts_in_order(w, at, key, c, seq![r]);
        assert(key.ty.shape.last() == self.experts);
        assert(distinct_below(ids, self.chosen as nat, self.experts as nat)) by {
            reveal(distinct_below);
        }
        assert forall|j: int| 0 <= j < ids.len() implies #[trigger] cell(
            self.chosen_by(at, by)(w),
            c,
            r,
            j,
        ) == HloNum::Int(ids[j]) by {
            let i = seq![r, j];
            let from = sliced_from(2, 1, 0);
            assert(Seq::new(i.len(), |d: int| i[d] + from[d]) =~= i);
            assert(seq![r].push(j) =~= i && i.drop_last() =~= seq![r]);
            assert(comes_from(w, at, key, c, seq![r].push(j)) == Some(o[j]));
            assert(0 <= o[j] < self.experts);
            assert(i.drop_last().push(o[j]) =~= seq![r, o[j]]);
            assert((numbers.at)(c, seq![r, o[j]]) == HloNum::Int(o[j])) by {
                reveal(converted);
            }
            reveal(sorted);
        }
    }

    /// **Whatever the logits are, the calls take experts, and none twice.**
    pub(crate) proof fn lemma_takes_experts(self, at: int, by: HloMeaning)
        requires
            self.chosen <= self.experts <= i32::MAX,
            typed_as(by, self.each(Element::U32)),
        ensures
            takes_experts(self.chosen_by(at, by), self.experts as nat, self.chosen as nat),
    {
        reveal(takes_experts);
        let out = self.chosen_by(at, by);
        assert forall|w: RunStart, c: int, r: int| is_own(w.own) implies #[trigger] some_experts(
            out(w),
            c,
            r,
            self.experts as nat,
            self.chosen as nat,
        ) by {
            assert(by(w).ty == self.each(Element::U32)) by {
                reveal(typed_as);
            }
            self.lemma_first_ones(at, by, w, c, r);
            let ids = self.order(at, by, w, c, r).take(self.chosen as int);
            assert(holds_ids(out(w), c, r, ids));
        }
    }

    /// **Of numbers they take the largest.**
    pub(crate) proof fn lemma_takes_largest(
        self,
        at: int,
        logits: HloMeaning,
        same: HloMeaning,
        given: Ty,
    )
        requires
            self.chosen <= self.experts <= i32::MAX,
            typed_as(logits, given),
            float_format(given.element) && given.shape == seq![self.rows, self.experts],
            typed_as(same, self.each(Element::F32)) && same_numbers(same, logits),
        ensures
            takes_largest(self.chosen_by(at, self.key(logits, same)), logits, self.chosen as nat),
    {
        reveal(takes_largest);
        let out = self.chosen_by(at, self.key(logits, same));
        assert forall|w: RunStart, c: int, r: int|
            w.exact && is_own(w.own) && #[trigger] is_row(logits(w), c, r) implies exists|
            ids: Seq<int>,
        |
            {
                let l = row_of(logits(w), c, r);
                &&& distinct_below(ids, self.chosen as nat, l.len()) && #[trigger] holds_ids(
                    out(w),
                    c,
                    r,
                    ids,
                )
                &&& none_larger_left(l, ids) && largest_first(l, ids)
            } by {
            assert(logits(w).ty == given) by {
                reveal(typed_as);
            }
            self.lemma_first_ones(at, self.key(logits, same), w, c, r);
            assert(same(w).ty == self.each(Element::F32)) by {
                reveal(typed_as);
            }
            self.lemma_sorted_by_logits(at, (logits, same), w, c, r);
            let o = self.order(at, self.key(logits, same), w, c, r);
            let (l, ids) = (row_of(logits(w), c, r), o.take(self.chosen as int));
            assert(l.len() == self.experts) by {
                reveal(row_of);
            }
            lemma_first_are_largest(l, o, self.chosen as int);
            assert(holds_ids(out(w), c, r, ids));
        }
    }

    /// The order of a row of numbers: by the logits, and of equal ones by the number.
    proof fn lemma_sorted_by_logits(
        self,
        at: int,
        (logits, same): (HloMeaning, HloMeaning),
        w: RunStart,
        c: int,
        r: int,
    )
        requires
            w.exact,
            float_format(logits(w).ty.element),
            logits(w).ty.shape == seq![self.rows, self.experts],
            is_row(logits(w), c, r),
            same(w).ty == self.each(Element::F32) && same_numbers(same, logits),
        ensures
            ({
                let (l, o) = (
                    row_of(logits(w), c, r),
                    self.order(at, self.key(logits, same), w, c, r),
                );
                l.len() == self.experts && by_logits(l, o)
            }),
    {
        let key = self.key(logits, same)(w);
        let (l, o) = (row_of(logits(w), c, r), self.order(at, self.key(logits, same), w, c, r));
        let ks = line(key, c, seq![r].push(0));
        let f = logits(w).ty.element;
        assert(ks.len() == self.experts);
        assert forall|k: int| 0 <= k < ks.len() implies #[trigger] ks[k] == HloNum::Ranked(
            f,
            l[k],
        ) by {
            assert(seq![r].push(0).drop_last().push(k) =~= seq![r, k]);
            reveal(is_row);
            reveal(row_of);
            assert(is_known(f, cell(logits(w), c, r, k)));
            let i = seq![r, k];
            assert((logits(w).at)(c, i) == HloNum::Real(l[k]));
            assert((same(w).at)(c, i) == HloNum::Real(l[k])) by {
                reveal(same_numbers);
            }
            reveal(rebitten);
            reveal(ranked_by_bits);
        }
        reveal(compared_keys);
        reveal(compared);
        assert(comparable(ks)) by {
            reveal(comparable);
        }
        lemma_comparable(ks);
        lemma_sorting(ks);
        assert(l.len() == self.experts) by {
            reveal(row_of);
        }
        reveal(by_logits);
        reveal(is_order);
        assert forall|a: int, b: int| 0 <= a < b < l.len() implies l[#[trigger] o[a]]
            > l[#[trigger] o[b]] || (l[o[a]] == l[o[b]] && o[a] < o[b]) by {
            assert(ahead(ks, sorting(ks)[a], sorting(ks)[b]));
            assert(ks[o[a]] == HloNum::Ranked(f, l[o[a]]) && ks[o[b]] == HloNum::Ranked(
                f,
                l[o[b]],
            ));
        }
    }
}

/// `o` has the places of `l` with the larger number first, and of equal ones the earlier.
#[verifier::opaque]
pub(crate) open spec fn by_logits(l: Tensor, o: Seq<int>) -> bool {
    forall|a: int, b: int|
        0 <= a < b < l.len() ==> l[#[trigger] o[a]] > l[#[trigger] o[b]] || (l[o[a]] == l[o[b]]
            && o[a] < o[b])
}

/// The first `chosen` of a row's places in the order of its numbers are those of the largest.
proof fn lemma_first_are_largest(l: Tensor, o: Seq<int>, chosen: int)
    requires
        is_order(o, l.len()),
        0 <= chosen <= l.len(),
        by_logits(l, o),
    ensures
        none_larger_left(l, o.take(chosen)),
        largest_first(l, o.take(chosen)),
{
    reveal(is_order);
    let ids = o.take(chosen);
    reveal(by_logits);
    assert forall|j: int, e: int|
        0 <= j < ids.len() && 0 <= e < l.len() && !#[trigger] ids.contains(
            e,
        ) implies #[trigger] l[ids[j]] >= l[e] by {
        let k = lemma_place_in(o, l.len(), e);
        if k < chosen {
            assert(ids[k] == e);
        }
        assert(j < k && o[j] == ids[j] && o[k] == e);
    }
    assert forall|a: int, b: int| 0 <= a < b < ids.len() implies l[#[trigger] ids[a]]
        > l[#[trigger] ids[b]] || (l[ids[a]] == l[ids[b]] && ids[a] < ids[b]) by {
        assert(ids[a] == o[a] && ids[b] == o[b]);
    }
}

/// Each place stands somewhere in an order.
pub(crate) proof fn lemma_place_in(o: Seq<int>, n: nat, e: int) -> (k: int)
    requires
        is_order(o, n),
        0 <= e < n,
    ensures
        0 <= k < n,
        o[k] == e,
{
    reveal(is_order);
    let places = vstd::set_lib::set_int_range(0, n as int);
    vstd::set_lib::lemma_int_range(0, n as int);
    o.unique_seq_to_set();
    o.to_set_ensures();
    assert(o.to_set().subset_of(places)) by {
        assert forall|x: int| o.to_set().contains(x) implies places.contains(x) by {
            assert(o.contains(x));
            let a = choose|a: int| 0 <= a < o.len() && o[a] == x;
            assert(0 <= o[a] < n);
        }
    }
    vstd::set_lib::lemma_subset_equality(o.to_set(), places);
    assert(places.contains(e));
    assert(o.contains(e));
    choose|k: int| 0 <= k < o.len() && o[k] == e
}

// ---------------------------------------------------------------- The operator
/// Dividing by the same positive number keeps an order.
proof fn lemma_quotient_order(a: real, b: real, d: real)
    requires
        a <= b,
        d > 0real,
    ensures
        a / d <= b / d,
{
    let (p, q) = (a / d, b / d);
    lemma_quotient_times(a, d);
    lemma_quotient_times(b, d);
    if p > q {
        lemma_real_mul_pos(d, p - q);
        lemma_real_distrib(d, p - q, q);
        assert((p - q) + q == p);
        lemma_real_mul_comm(d, p);
        lemma_real_mul_comm(d, q);
    }
}

/// **Experts of which none left out has a larger logit are a choice that the operator accepts**,
/// where it accepts any, and nothing of its slack is used.
pub(crate) proof fn theorem_choice_accepted(words: Seq<nat>, l: Tensor, ids: Seq<int>)
    requires
        ExpertChoice::wf(words),
        words[2] == 0 && words[3] == 1 && l.len() == words[0],
        distinct_below(ids, words[1], l.len()),
        none_larger_left(l, ids),
    ensures
        acceptable::<ExpertChoice>(words, seq![seq![l]], held(ids)),
{
    let ins = seq![seq![l]];
    let s = ranking(words, ins);
    assert(ins[0][0] == l && s == softmax(l));
    lemma_softmax_den_pos(l);
    let d = softmax_den(l);
    assert(within_slack(s, ids, words[1])) by {
        reveal(within_slack);
        assert forall|j: int, e: int|
            0 <= j < ids.len() && 0 <= e < s.len() && !#[trigger] ids.contains(
                e,
            ) implies #[trigger] s[ids[j]] + 2real * choice_slack() >= s[e] by {
            assert(0 <= ids[j] < l.len()) by {
                reveal(distinct_below);
            }
            assert(l[ids[j]] >= l[e]);
            axiom_exp_does_not_fall(l[e], l[ids[j]]);
            lemma_quotient_order(exp(l[e]), exp(l[ids[j]]), d);
        }
    }
    assert(choice_fits(words, ins)) by {
        reveal(choice_fits);
        lemma_each_is_one(ins, 1);
    }
    lemma_one_group_choice_within_slack(words, ins, ids);
}

} // verus!
