//! **Rows that read alone are answered some at a time** (`lemma_rounds_joined`): `every` of them in
//! each round and the rest in the last one, the rounds' results one behind the other. So what is
//! proved of one round, that its rows have their answers, holds of all rows.
//!
//! It is [`super::block_turns`]'s joining of the groups, for parts of more than one group and a
//! last part that may have fewer.
#[cfg(verus_keep_ghost)]
use super::{
    block_answers::*, block_asks::*, block_rounds::*, block_step::*, last_rows::told_at,
    rows::typed_as,
};
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::*, mul::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One round
/// The groups `o` are those from `from` up to `to` of the groups `l`.
#[verifier::opaque]
pub(crate) open spec fn is_cut(l: RowsLaid, (from, to): (int, int), o: RowsLaid) -> bool {
    &&& 0 <= from <= to <= l.groups && o.groups == to - from && o.many == l.many
    &&& forall|w: RunStart, c: int, m: int, p: int|
        0 <= m < to - from && 0 <= p < l.many ==> #[trigger] told_at((o.row)(w), c, (m, p))
            == told_at((l.row)(w), c, (from + m, p)) && told_at((o.counts)(w), c, (m, p))
            == told_at((l.counts)(w), c, (from + m, p))
}

/// **The rows and their words cut out of all are such groups.**
pub(crate) proof fn lemma_is_cut(l: RowsLaid, (from, to): (u64, u64), (rows, counts): (Ty, Ty))
    requires
        from <= to <= l.groups && !float_format(rows.element) && !float_format(counts.element),
    ensures
        is_cut(
            l,
            (from as int, to as int),
            RowsLaid {
                row: means::slice(sliced_from(2, 0, from), l.row, rows),
                counts: means::slice(sliced_from(2, 0, from), l.counts, counts),
                groups: to - from,
                many: l.many,
            },
        ),
{
    let row = means::slice(sliced_from(2, 0, from), l.row, rows);
    let count = means::slice(sliced_from(2, 0, from), l.counts, counts);
    assert forall|w: RunStart, c: int, m: int, p: int|
        0 <= m < to - from && 0 <= p < l.many implies #[trigger] told_at(row(w), c, (m, p))
        == told_at((l.row)(w), c, (from + m, p)) && told_at(count(w), c, (m, p)) == told_at(
        (l.counts)(w),
        c,
        (from + m, p),
    ) by {
        let i = seq![m, p];
        assert(Seq::new(i.len(), |d: int| i[d] + sliced_from(2, 0, from)[d]) =~= seq![from + m, p]);
    }
    reveal(is_cut);
}

/// What holds of the rows of all groups holds of those of a round.
proof fn lemma_cut_of_one_request(
    (l, cut, o): (RowsLaid, (int, int), RowsLaid),
    x: crate::proofs::attention::PagedCall,
    at: (RunStart, int),
    live: int,
)
    requires
        is_cut(l, cut, o) && of_one_request(l, x, at, live),
    ensures
        of_one_request(o, x, at, live),
{
    reveal(is_cut);
    reveal(of_one_request);
    assert forall|m: int, p: int| 0 <= m < o.groups && 0 <= p < o.many implies is_truth(
        #[trigger] told_at((o.counts)(at.0), at.1, (m, p)),
    ) && (o.counts_at(at, (m, p)) ==> stands_with_the_first(o, x, at, live, (m, p))) by {
        let k = cut.0 + m;
        assert(told_at((o.row)(at.0), at.1, (m, p)) == told_at((l.row)(at.0), at.1, (k, p)));
        assert(told_at((o.row)(at.0), at.1, (m, 0)) == told_at((l.row)(at.0), at.1, (k, 0)));
        assert(is_truth(told_at((l.counts)(at.0), at.1, (k, p))));
        if o.counts_at(at, (m, p)) {
            assert(l.counts_at(at, (k, p)));
            assert(stands_with_the_first(l, x, at, live, (k, p)));
            assert(o.row_at(at, (m, p)) == l.row_at(at, (k, p)));
            assert(o.row_at(at, (m, 0)) == l.row_at(at, (k, 0)));
        }
    }
}

/// **Row `p` of each group from `from` up to `to` has its answer in `out`**, where these groups'
/// rows lie one behind the other.
#[verifier::opaque]
pub(crate) open spec fn cut_answers(
    a: StepAsks,
    l: RowsLaid,
    (from, to): (int, int),
    out: HloMeaning,
) -> bool {
    forall|at: (RunStart, int), live: int, m: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, a.call(at), at, live), a.call(at).is_row_of(l.row_at(at, (m, p)), r), at2(out(at.0), at.1, (m - from) * l.many + p, i)]
        at.0.exact && a.lists_right(at, live) && of_one_request(l, a.call(at), at, live) && from
            <= m < to && 0 <= p < l.many && l.counts_at(at, (m, p)) && a.call(at).is_row_of(
            l.row_at(at, (m, p)),
            r,
        ) && a.known(at, (l.row_at(at, (m, p)), r)) && 0 <= i < a.count() ==> at2(
            out(at.0),
            at.1,
            (m - from) * l.many + p,
            i,
        ) == HloNum::Real(a.owed(at, (l.row_at(at, (m, p)), r), i))
}

/// **A round by itself has the answers of its groups.**
pub(crate) proof fn lemma_cut_answers(
    a: StepAsks,
    (l, cut, o): (RowsLaid, (int, int), RowsLaid),
    out: HloMeaning,
)
    requires
        is_cut(l, cut, o) && places_answer(a, o, out),
    ensures
        cut_answers(a, l, cut, out),
{
    let from = cut.0;
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, a.call(at), at, live), a.call(at).is_row_of(l.row_at(at, (m, p)), r), at2(out(at.0), at.1, (m - from) * l.many + p, i)]
        at.0.exact && a.lists_right(at, live) && of_one_request(l, a.call(at), at, live) && from
            <= m < cut.1 && 0 <= p < l.many && l.counts_at(at, (m, p)) && a.call(at).is_row_of(
            l.row_at(at, (m, p)),
            r,
        ) && a.known(at, (l.row_at(at, (m, p)), r)) && 0 <= i < a.count() implies at2(
        out(at.0),
        at.1,
        (m - from) * l.many + p,
        i,
    ) == HloNum::Real(a.owed(at, (l.row_at(at, (m, p)), r), i)) by {
        lemma_cut_of_one_request((l, cut, o), a.call(at), at, live);
        reveal(is_cut);
        let k = m - from;
        assert(told_at((o.row)(at.0), at.1, (k, p)) == told_at((l.row)(at.0), at.1, (from + k, p)));
        assert(from + k == m);
        assert(o.row_at(at, (k, p)) == l.row_at(at, (m, p)) && o.counts_at(at, (k, p)));
        reveal(places_answer);
        assert(place_number(o, out, at, (k, p), i) == at2(out(at.0), at.1, k * l.many + p, i));
    }
    reveal(cut_answers);
}

/// One round of all groups is all.
pub(crate) proof fn lemma_one_round(a: StepAsks, l: RowsLaid, out: HloMeaning)
    requires
        cut_answers(a, l, (0, l.groups), out),
    ensures
        places_answer(a, l, out),
{
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, a.call(at), at, live), a.call(at).is_row_of(l.row_at(at, (m, p)), r), place_number(l, out, at, (m, p), i)]
        at.0.exact && a.lists_right(at, live) && of_one_request(l, a.call(at), at, live) && 0 <= m
            < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && a.call(at).is_row_of(
            l.row_at(at, (m, p)),
            r,
        ) && a.known(at, (l.row_at(at, (m, p)), r)) && 0 <= i < a.count() implies place_number(
        l,
        out,
        at,
        (m, p),
        i,
    ) == HloNum::Real(a.owed(at, (l.row_at(at, (m, p)), r), i)) by {
        reveal(cut_answers);
        assert(m - 0 == m);
        assert(at2(out(at.0), at.1, (m - 0) * l.many + p, i) == place_number(
            l,
            out,
            at,
            (m, p),
            i,
        ));
    }
    reveal(places_answer);
}

// ---------------------------------------------------------------- All rounds
/// Where round `k` ends: `every` groups behind its first, or with the last group.
pub(crate) open spec fn round_end(groups: int, every: int, k: int) -> int {
    if (k + 1) * every <= groups {
        (k + 1) * every
    } else {
        groups
    }
}

/// Line `q` of part `k`, where each part before it has `n` lines.
proof fn lemma_behind_full(parts: Seq<HloValue>, n: u64, (c, k, q, i): (int, int, int, int))
    requires
        0 <= k < parts.len() && 0 <= q < parts[k].ty.shape[0],
        forall|j: int| 0 <= j < k ==> (#[trigger] parts[j]).ty.shape[0] == n,
    ensures
        behind(parts, 0, c, seq![k * n + q, i]) == at2(parts[k], c, q, i),
    decreases k,
{
    let at = seq![k * n + q, i];
    if k == 0 {
        lemma_mul_basics(n as int);
        assert(at =~= seq![q, i]);
    } else {
        let rest = parts.drop_first();
        lemma_mul_nonnegative(k - 1, n as int);
        lemma_mul_is_distributive_add_other_way(n as int, k - 1, 1);
        lemma_mul_basics(n as int);
        assert(k * n == (k - 1) * n + n);
        assert(parts[0].ty.shape[0] == n && at[0] >= n);
        assert(at.update(0, at[0] - n) =~= seq![(k - 1) * n + q, i]);
        assert forall|j: int| 0 <= j < k - 1 implies (#[trigger] rest[j]).ty.shape[0] == n by {
            assert(rest[j] == parts[j + 1]);
        }
        assert(rest[k - 1] == parts[k]);
        lemma_behind_full(rest, n, (c, k - 1, q, i));
    }
}

/// Group `m` is in round `m / every`, and its rows behind those of the whole rounds before it.
proof fn lemma_round_of((groups, many, every): (int, int, int), (m, p): (int, int)) -> (at: (
    int,
    int,
))
    requires
        0 < every && 0 <= m < groups && 0 <= p < many,
    ensures
        ({
            let (k, q) = (at.0, (m - at.0 * every) * many + p);
            &&& k == m / every && at.1 == q && 0 <= k && k * every <= m < round_end(
                groups,
                every,
                k,
            )
            &&& 0 <= q < (round_end(groups, every, k) - k * every) * many
            &&& m * many + p == k * (every * many) + q
            &&& forall|j: int|
                0 <= j < k ==> #[trigger] round_end(groups, every, j) - j * every == every
        }),
{
    let k = m / every;
    lemma_fundamental_div_mod(m, every);
    lemma_mod_bound(m, every);
    lemma_div_pos_is_pos(m, every);
    lemma_mul_is_commutative(every, k);
    lemma_mul_is_distributive_add_other_way(every, k, 1);
    lemma_mul_basics(every);
    let inner = m - k * every;
    let long = round_end(groups, every, k) - k * every;
    lemma_mul_nonnegative(inner, many);
    lemma_mul_inequality(inner + 1, long, many);
    lemma_mul_is_distributive_add_other_way(many, inner, 1);
    lemma_mul_basics(many);
    lemma_mul_is_distributive_add_other_way(many, k * every, inner);
    lemma_mul_is_associative(k, every, many);
    assert forall|j: int| 0 <= j < k implies #[trigger] round_end(groups, every, j) - j * every
        == every by {
        lemma_mul_inequality(j + 1, k, every);
        lemma_mul_is_distributive_add_other_way(every, j, 1);
    }
    (k, inner * many + p)
}

/// **Where each round has the answers of its groups, all places have theirs in the results laid
/// one behind the other**: every round but the last has `every` groups.
pub(crate) proof fn lemma_rounds_joined(
    a: StepAsks,
    (l, every): (RowsLaid, int),
    (parts, tys): (Seq<HloMeaning>, Seq<Ty>),
    to: Ty,
)
    requires
        0 < every && parts.len() == tys.len() && l.groups <= parts.len() * every,
        every * l.many <= u64::MAX,
        forall|k: int|
            0 <= k < parts.len() ==> {
                let cut = (k * every, round_end(l.groups, every, k));
                &&& typed_as(#[trigger] parts[k], tys[k]) && cut_answers(a, l, cut, parts[k])
                &&& tys[k].shape[0] == (cut.1 - cut.0) * l.many
            },
    ensures
        places_answer(a, l, means::concatenate(0, parts, to)),
{
    let (out, n) = (means::concatenate(0, parts, to), (every * l.many) as u64);
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, a.call(at), at, live), a.call(at).is_row_of(l.row_at(at, (m, p)), r), place_number(l, out, at, (m, p), i)]
        at.0.exact && a.lists_right(at, live) && of_one_request(l, a.call(at), at, live) && 0 <= m
            < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && a.call(at).is_row_of(
            l.row_at(at, (m, p)),
            r,
        ) && a.known(at, (l.row_at(at, (m, p)), r)) && 0 <= i < a.count() implies place_number(
        l,
        out,
        at,
        (m, p),
        i,
    ) == HloNum::Real(a.owed(at, (l.row_at(at, (m, p)), r), i)) by {
        let (k, q) = lemma_round_of((l.groups, l.many, every), (m, p));
        if k >= parts.len() {
            lemma_mul_inequality(parts.len() as int, k, every);
        }
        let of = means::all_in(parts, at.0);
        reveal(typed_as);
        assert(typed_as(parts[k], tys[k]) && of[k] == parts[k](at.0));
        assert forall|j: int| 0 <= j < k implies (#[trigger] of[j]).ty.shape[0] == n by {
            assert(typed_as(parts[j], tys[j]));
            assert(round_end(l.groups, every, j) - j * every == every);
        }
        lemma_behind_full(of, n, (at.1, k, q, i));
        assert(place_number(l, out, at, (m, p), i) == at2(out(at.0), at.1, k * n + q, i));
        reveal(cut_answers);
        assert(cut_answers(a, l, (k * every, round_end(l.groups, every, k)), parts[k]));
        assert(at2(parts[k](at.0), at.1, (m - k * every) * l.many + p, i) == HloNum::Real(
            a.owed(at, (l.row_at(at, (m, p)), r), i),
        ));
    }
    reveal(places_answer);
}

} // verus!
