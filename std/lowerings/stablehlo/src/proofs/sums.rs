//! **A sum in another form has the same value**: what it takes to add like terms, to put a term
//! into its place in an ordered list, and to leave one out that is 0. It is said once, of any kind
//! of term with a value: the core adds up variables (`sum_terms`) and the words of tables
//! (`sum_words`) in the same way.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way;
use vstd::prelude::*;

verus! {

/// Each term has a value.
#[verifier::opaque]
pub open spec fn all_valued<T>(ts: Seq<(int, T)>, val: spec_fn(T) -> Option<int>) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> val((#[trigger] ts[i]).1) is Some
}

/// The sum of the terms, each its factor times its value.
// verus-lint: allow(no-new-open-spec): the words of a lemma's statement, which the lists' proofs unfold
pub open spec fn total<T>(ts: Seq<(int, T)>, val: spec_fn(T) -> Option<int>) -> int
    decreases ts.len(),
{
    if ts.len() == 0 {
        0
    } else {
        total(ts.drop_last(), val) + ts.last().0 * val(ts.last().1)->0
    }
}

/// The value of a list of terms, if each of them has one.
// verus-lint: allow(no-new-open-spec): the words of a lemma's statement, which the lists' proofs unfold
pub open spec fn added_up<T>(ts: Seq<(int, T)>, val: spec_fn(T) -> Option<int>) -> Option<int> {
    if all_valued(ts, val) {
        Some(total(ts, val))
    } else {
        None
    }
}

/// One term more at the end.
pub proof fn lemma_one_more<T>(ts: Seq<(int, T)>, x: (int, T), val: spec_fn(T) -> Option<int>)
    ensures
        all_valued(ts.push(x), val) <==> all_valued(ts, val) && val(x.1) is Some,
        total(ts.push(x), val) == total(ts, val) + x.0 * val(x.1)->0,
{
    let more = ts.push(x);
    assert(more.drop_last() =~= ts && more.last() == x);
    reveal(all_valued);
    if all_valued(more, val) {
        assert(more[ts.len() as int] == x);
        assert forall|i: int| 0 <= i < ts.len() implies val((#[trigger] ts[i]).1) is Some by {
            assert(more[i] == ts[i]);
        }
    }
}

/// One term more at any place.
pub proof fn lemma_put_in<T>(
    ts: Seq<(int, T)>,
    at: int,
    x: (int, T),
    val: spec_fn(T) -> Option<int>,
)
    requires
        0 <= at <= ts.len(),
    ensures
        all_valued(ts.insert(at, x), val) <==> all_valued(ts, val) && val(x.1) is Some,
        total(ts.insert(at, x), val) == total(ts, val) + x.0 * val(x.1)->0,
    decreases ts.len(),
{
    if at == ts.len() {
        assert(ts.insert(at, x) =~= ts.push(x));
        lemma_one_more(ts, x, val);
    } else {
        let (front, last) = (ts.drop_last(), ts.last());
        lemma_put_in(front, at, x, val);
        assert(ts.insert(at, x) =~= front.insert(at, x).push(last));
        assert(ts =~= front.push(last));
        lemma_one_more(front.insert(at, x), last, val);
        lemma_one_more(front, last, val);
    }
}

/// `more` times a term beside the same term, as one.
pub proof fn lemma_like_terms<T>(
    ts: Seq<(int, T)>,
    at: int,
    more: int,
    val: spec_fn(T) -> Option<int>,
)
    requires
        0 <= at < ts.len(),
    ensures
        all_valued(ts.update(at, (ts[at].0 + more, ts[at].1)), val) <==> all_valued(ts, val),
        total(ts.update(at, (ts[at].0 + more, ts[at].1)), val) == total(ts, val) + more * val(
            ts[at].1,
        )->0,
    decreases ts.len(),
{
    let (front, last) = (ts.drop_last(), ts.last());
    let one = (ts[at].0 + more, ts[at].1);
    assert(ts =~= front.push(last));
    lemma_one_more(front, last, val);
    if at == ts.len() - 1 {
        assert(ts.update(at, one) =~= front.push(one));
        lemma_one_more(front, one, val);
        let v = val(last.1)->0;
        lemma_mul_is_distributive_add_other_way(v, last.0, more);
    } else {
        lemma_like_terms(front, at, more, val);
        assert(ts.update(at, one) =~= front.update(at, one).push(last));
        lemma_one_more(front.update(at, one), last, val);
    }
}

/// Terms that have the same factors, and the same values wherever the first ones have one, add up
/// to the same.
pub proof fn lemma_term_by_term<T>(
    ts: Seq<(int, T)>,
    us: Seq<(int, T)>,
    val: spec_fn(T) -> Option<int>,
)
    requires
        ts.len() == us.len(),
        forall|i: int|
            0 <= i < ts.len() ==> (#[trigger] us[i]).0 == ts[i].0 && (val(ts[i].1) is Some ==> val(
                us[i].1,
            ) == val(ts[i].1)),
        all_valued(ts, val),
    ensures
        all_valued(us, val),
        total(us, val) == total(ts, val),
    decreases ts.len(),
{
    reveal(all_valued);
    if ts.len() > 0 {
        let (front, short) = (ts.drop_last(), us.drop_last());
        assert forall|i: int| 0 <= i < front.len() implies (#[trigger] short[i]).0 == front[i].0
            && (val(front[i].1) is Some ==> val(short[i].1) == val(front[i].1)) by {
            assert(short[i] == us[i] && front[i] == ts[i]);
        }
        assert(all_valued(front, val));
        lemma_term_by_term(front, short, val);
        let n = ts.len() - 1;
        assert(us[n] == us.last() && ts[n] == ts.last());
        assert forall|i: int| 0 <= i < us.len() implies val((#[trigger] us[i]).1) is Some by {
            assert(val(ts[i].1) is Some);
        }
    }
}

/// How the core adds up variables is this.
pub proof fn lemma_sum_terms(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
    ensures
        sum_terms(args, pt, ts, n) == added_up(ts.take(n as int), |v: Var| var_val(args, pt, v)),
    decreases n,
{
    let val = |v: Var| var_val(args, pt, v);
    if n > 0 {
        lemma_sum_terms(args, pt, ts, (n - 1) as nat);
        assert(ts.take(n as int) =~= ts.take(n - 1).push(ts[n - 1]));
        lemma_one_more(ts.take(n - 1), ts[n - 1], val);
    } else {
        assert(ts.take(0) =~= Seq::empty());
        reveal(all_valued);
    }
}

/// And so are the words of tables.
pub proof fn lemma_sum_words(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        n <= ws.len(),
    ensures
        sum_words(m, args, pt, ws, n) == added_up(
            ws.take(n as int),
            |w: Word| word_value(m, args, pt, w),
        ),
    decreases n,
{
    let val = |w: Word| word_value(m, args, pt, w);
    if n > 0 {
        lemma_sum_words(m, args, pt, ws, (n - 1) as nat);
        assert(ws.take(n as int) =~= ws.take(n - 1).push(ws[n - 1]));
        lemma_one_more(ws.take(n - 1), ws[n - 1], val);
    } else {
        assert(ws.take(0) =~= Seq::empty());
        reveal(all_valued);
    }
}

} // verus!
