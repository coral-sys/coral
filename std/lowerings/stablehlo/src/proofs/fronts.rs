//! **The front of a row that is ranked by its logits** (`meaning::drawn::front`), in the words of
//! the operator's crate (`coral_op_dense::sample::drawn::in_front`): from here on a cut is a
//! sentence about numbers, and no key and no line of the text occurs.
#[cfg(verus_keep_ghost)]
use crate::ir::{Order, Ty};
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{drawn::*, means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::cell;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::{in_front, is_before, sum_before};
use vstd::prelude::*;

pub mod count;
pub mod cut;
pub mod lines;
pub mod search;
pub mod sums;
pub mod whole;

verus! {

/// What a cut is made of in one row: the logits `l`, which tokens are `among`, and the `measure` of
/// each. The keys are of `bits` bits, those of numbers of format `of`.
pub ghost struct RankedRow {
    /// The logits.
    pub l: Seq<real>,
    /// Which tokens take part.
    pub among: spec_fn(int) -> bool,
    /// What each counts.
    pub measure: spec_fn(int) -> int,
    /// The format of the logits as they came.
    pub of: Element,
    /// The bits of a key.
    pub bits: int,
}

/// The keys, the tokens among them and the measures are, as lists, those of the row.
#[verifier::opaque]
pub(crate) open spec fn lists_are(
    row: RankedRow,
    keys: Seq<HloNum>,
    among: Seq<HloNum>,
    measure: Seq<HloNum>,
) -> bool {
    &&& keys.len() == row.l.len() && among.len() == row.l.len() && measure.len() == row.l.len()
    &&& forall|k: int|
        0 <= k < row.l.len() ==> #[trigger] keys[k] == HloNum::Ranked(row.of, row.l[k])
    &&& forall|k: int| 0 <= k < row.l.len() ==> #[trigger] among[k] == truth((row.among)(k))
    &&& forall|k: int|
        0 <= k < row.l.len() && (row.among)(k) ==> #[trigger] measure[k] == HloNum::Int(
            (row.measure)(k),
        )
}

/// What the row's own numbers have to be for a front of it: the format has so many bits, at most
/// 2^20 tokens, no measure below 0, tokens of one logit have one measure, and as many of each
/// measure as there are tokens are at most `most`.
#[verifier::opaque]
pub(crate) open spec fn can_be_cut(row: RankedRow, most: int) -> bool {
    &&& (row.of is Bf16 && row.bits == 16) || (row.of is F32 && row.bits == 32)
    &&& row.l.len() <= 0x10_0000
    &&& forall|k: int| 0 <= k < row.l.len() ==> 0 <= #[trigger] (row.measure)(k)
    &&& forall|j: int, k: int|
        0 <= j < row.l.len() && 0 <= k < row.l.len() && row.l[j] == row.l[k] ==> #[trigger] (
        row.measure)(j) == #[trigger] (row.measure)(k)
    &&& forall|k: int| 0 <= k < row.l.len() ==> #[trigger] (row.measure)(k) * row.l.len() <= most
}

/// One key comes before another where its logit is ranked before the other's.
proof fn lemma_ahead_is_before(row: RankedRow, keys: Seq<HloNum>, u: int, t: int)
    requires
        keys[u] == HloNum::Ranked(row.of, row.l[u]) && keys[t] == HloNum::Ranked(row.of, row.l[t]),
    ensures
        ahead(keys, u, t) == is_before(row.l, u, t),
{
    reveal(compared_keys);
    reveal(compared);
}

/// The sum before a token.
pub(crate) proof fn lemma_sum_ahead(
    row: RankedRow,
    keys: Seq<HloNum>,
    among: Seq<HloNum>,
    measure: Seq<HloNum>,
    t: int,
    n: int,
)
    requires
        lists_are(row, keys, among, measure),
        0 <= t < row.l.len() && n <= row.l.len(),
    ensures
        sum_ahead(keys, among, measure, t, n) == sum_before(row.l, row.among, row.measure, t, n),
    decreases n,
{
    reveal_with_fuel(sum_ahead, 2);
    if n > 0 {
        lemma_sum_ahead(row, keys, among, measure, t, n - 1);
        reveal(lists_are);
        lemma_ahead_is_before(row, keys, n - 1, t);
        assert(among[n - 1] == truth((row.among)(n - 1)));
        assert((row.among)(n - 1) ==> measure[n - 1] == HloNum::Int((row.measure)(n - 1)));
    }
}

/// The row is one that a front is known of.
pub(crate) proof fn lemma_has_front(
    row: RankedRow,
    e: Element,
    keys: Seq<HloNum>,
    among: Seq<HloNum>,
    measure: Seq<HloNum>,
)
    requires
        lists_are(row, keys, among, measure),
        can_be_cut(row, range(e).1),
        row.l.len() > 0,
    ensures
        has_front(row.bits, e, keys, among, measure),
{
    reveal(has_front);
    reveal(lists_are);
    reveal(can_be_cut);
    assert(comparable(keys)) by {
        reveal(comparable);
        reveal(compared_keys);
        reveal(compared);
    }
    assert(one_measure_a_key(keys, among, measure)) by {
        reveal(one_measure_a_key);
        assert forall|j: int, k: int|
            0 <= j < keys.len() && 0 <= k < keys.len() && among[j] == HloNum::Int(1) && among[k]
                == HloNum::Int(1) && #[trigger] compared_keys(Order::Eq, keys[j], keys[k])
                == HloNum::Int(1) implies measure[j] == measure[k] by {
            reveal(compared_keys);
            reveal(compared);
            assert(row.l[j] == row.l[k]);
            assert((row.measure)(j) == (row.measure)(k));
            assert(among[j] == truth((row.among)(j)) && among[k] == truth((row.among)(k)));
        }
    }
    assert forall|k: int| 0 <= k < keys.len() && among[k] == HloNum::Int(1) implies (
    #[trigger] measure[k])->Int_0 * keys.len() <= range(e).1 by {
        assert(among[k] == truth((row.among)(k)));
        assert(measure[k] == HloNum::Int((row.measure)(k)));
    }
    assert forall|k: int| 0 <= k < keys.len() implies match #[trigger] among[k] {
        HloNum::Int(b) => b == 0 || b == 1 && measure[k] is Int && measure[k]->Int_0 >= 0,
        _ => false,
    } by {
        assert(among[k] == truth((row.among)(k)));
        assert((row.measure)(k) >= 0);
        if (row.among)(k) {
            assert(measure[k] == HloNum::Int((row.measure)(k)));
        }
    }
}

/// A line of a value of rows is the row.
pub(crate) proof fn lemma_line(v: HloValue, c: int, r: int, t: int, n: int)
    requires
        v.ty.shape.len() == 2 && v.ty.shape[1] == n && n >= 0,
    ensures
        line(v, c, seq![r, t]) == Seq::new(n as nat, |k: int| cell(v, c, r, k)),
{
    let (i, want) = (seq![r, t], Seq::new(n as nat, |k: int| cell(v, c, r, k)));
    let got = line(v, c, i);
    assert(i.drop_last() =~= seq![r]);
    assert forall|k: int| 0 <= k < n implies #[trigger] got[k] == want[k] by {
        assert(seq![r].push(k) =~= seq![r, k]);
    }
    assert(got =~= want);
}

/// What the operands of a front are in row `r` of chip `c`.
pub(crate) open spec fn holds_row(
    row: RankedRow,
    of: (HloValue, HloValue, HloValue, HloValue),
    c: int,
    r: int,
    limit: int,
) -> bool {
    let (key, among, measure, most) = of;
    let n = row.l.len();
    &&& key.ty.shape.len() == 2 && key.ty.shape[1] == n
    &&& among.ty.shape.len() == 2 && among.ty.shape[1] == n
    &&& measure.ty.shape.len() == 2 && measure.ty.shape[1] == n
    &&& forall|k: int|
        0 <= k < n ==> #[trigger] cell(key, c, r, k) == HloNum::Ranked(row.of, row.l[k])
    &&& forall|k: int| 0 <= k < n ==> #[trigger] cell(among, c, r, k) == truth((row.among)(k))
    &&& forall|k: int|
        0 <= k < n && (row.among)(k) ==> #[trigger] cell(measure, c, r, k) == HloNum::Int(
            (row.measure)(k),
        )
    &&& (most.at)(c, seq![r]) == HloNum::Int(limit)
}

/// **The front of the row is what the operator's crate calls so**, at each token.
pub(crate) proof fn lemma_front_is(
    row: RankedRow,
    of: (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    to: Ty,
    w: RunStart,
    at: (int, int, int),
    limit: int,
)
    requires
        w.exact && to.element is Bool,
        holds_row(row, (of.0(w), of.1(w), of.2(w), of.3(w)), at.0, at.1, limit),
        can_be_cut(row, range(of.2(w).ty.element).1),
        0 <= at.2 < row.l.len(),
    ensures
        cell(means::front(row.bits, of, to)(w), at.0, at.1, at.2) == truth(
            in_front(row.l, row.among, row.measure, limit, at.2),
        ),
{
    let (c, r, t) = at;
    let n = row.l.len() as int;
    let (key, among, measure, most) = (of.0(w), of.1(w), of.2(w), of.3(w));
    lemma_line(key, c, r, t, n);
    lemma_line(among, c, r, t, n);
    lemma_line(measure, c, r, t, n);
    let (ks, xs, ms) = (
        line(key, c, seq![r, t]),
        line(among, c, seq![r, t]),
        line(measure, c, seq![r, t]),
    );
    assert(lists_are(row, ks, xs, ms)) by {
        reveal(lists_are);
        assert forall|k: int| 0 <= k < n implies #[trigger] ks[k] == HloNum::Ranked(
            row.of,
            row.l[k],
        ) by {
            assert(ks[k] == cell(key, c, r, k));
        }
        assert forall|k: int| 0 <= k < n implies #[trigger] xs[k] == truth((row.among)(k)) by {
            assert(xs[k] == cell(among, c, r, k));
        }
        assert forall|k: int| 0 <= k < n && (row.among)(k) implies #[trigger] ms[k] == HloNum::Int(
            (row.measure)(k),
        ) by {
            assert(ms[k] == cell(measure, c, r, k));
        }
    }
    let e = measure.ty.element;
    lemma_has_front(row, e, ks, xs, ms);
    lemma_sum_ahead(row, ks, xs, ms, t, n);
    assert(xs[t] == truth((row.among)(t))) by {
        reveal(lists_are);
    }
    assert(ks.len() == n);
    assert(seq![r, t].drop_last() =~= seq![r] && seq![r, t].last() == t);
    reveal(front_of);
    reveal(in_front_at);
    assert(in_front_at(row.bits, e, (ks, xs, ms), HloNum::Int(limit), t) == truth(
        in_front(row.l, row.among, row.measure, limit, t),
    ));
}

} // verus!
