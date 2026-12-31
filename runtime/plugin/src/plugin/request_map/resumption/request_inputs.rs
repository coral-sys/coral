//! **What each request number of a session asked for, later runs included.** No client submitted a
//! later run: it asks what the request asked that it is a run of. So a statement about a table's
//! requests that rests on what was submitted (`table_admitted`) is made for a session with later
//! runs through `request_inputs_by_run`.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqInput;

verus! {

/// The numbers of all later runs.
pub closed spec fn later_numbers(a: ResumedRuns) -> Set<ReqId> {
    a.dom().map(|q: ReqId| numbers_of(a, q).to_set()).flatten()
}

/// The request that `n` is a later run of. `None`: it is no later run.
pub closed spec fn asker_of(a: ResumedRuns, n: ReqId) -> Option<ReqId> {
    if exists|q: ReqId| #[trigger] numbers_of(a, q).contains(n) {
        Some(choose|q: ReqId| #[trigger] numbers_of(a, q).contains(n))
    } else {
        None
    }
}

/// **What each number asked for**: what was submitted under it, and a later run what its request
/// asked.
pub closed spec fn request_inputs_by_run(asked: Map<ReqId, ReqInput>, a: ResumedRuns) -> Map<
    ReqId,
    ReqInput,
> {
    Map::new(
        asked.dom().union(later_numbers(a)),
        |n: ReqId|
            if is_later(a, n) {
                asked[asker_of(a, n)->0]
            } else {
                asked[n]
            },
    )
}

/// A number of a later run is among its request's.
proof fn lemma_numbered(a: ResumedRuns, n: ReqId)
    ensures
        is_later(a, n) <==> exists|q: ReqId| #[trigger] numbers_of(a, q).contains(n),
        later_numbers(a).contains(n) <==> is_later(a, n),
{
    broadcast use
        vstd::set::group_set_lemmas,
        Set::lemma_flatten_contains,
        Set::lemma_map_contains,
        Seq::to_set_ensures,
    ;

    reveal(is_later);
    if is_later(a, n) {
        let (q, k) = choose|q: ReqId, k: int|
            0 <= k < later_of(a, q).len() && (#[trigger] later_of(a, q)[k]).run == n;
        assert(numbers_of(a, q)[k] == n);
        assert(numbers_of(a, q).contains(n));
    }
    let f = |q: ReqId| numbers_of(a, q).to_set();
    assert forall|q: ReqId| #[trigger] numbers_of(a, q).contains(n) implies is_later(a, n)
        && later_numbers(a).contains(n) by {
        let k = choose|k: int| 0 <= k < numbers_of(a, q).len() && numbers_of(a, q)[k] == n;
        assert(later_of(a, q)[k].run == n);
        assert(a.dom().contains(q));
        assert(a.dom().map(f).contains(f(q)));
        assert(f(q).contains(n));
    }
    if later_numbers(a).contains(n) {
        let x = choose|x: Set<ReqId>| a.dom().map(f).contains(x) && #[trigger] x.contains(n);
        let q = choose|q: ReqId| a.dom().contains(q) && x == f(q);
        assert(numbers_of(a, q).contains(n));
    }
}

/// **What was submitted stands as it was**, and a later run, which is of one request, asks what
/// that one asked.
pub proof fn lemma_request_inputs_by_run(asked: Map<ReqId, ReqInput>, a: ResumedRuns)
    requires
        forall|q: ReqId, k: int, p: ReqId, j: int|
            0 <= k < later_of(a, q).len() && 0 <= j < later_of(a, p).len() && (#[trigger] later_of(
                a,
                q,
            )[k]).run == (#[trigger] later_of(a, p)[j]).run ==> q == p,
    ensures
        forall|n: ReqId| #[trigger]
            request_inputs_by_run(asked, a).contains_key(n) <==> asked.contains_key(n) || is_later(
                a,
                n,
            ),
        forall|n: ReqId| #[trigger]
            request_inputs_by_run(asked, a).contains_key(n) && !is_later(a, n)
                ==> request_inputs_by_run(asked, a)[n] == asked[n],
        forall|q: ReqId, k: int|
            0 <= k < later_of(a, q).len() ==> request_inputs_by_run(asked, a)[(#[trigger] later_of(
                a,
                q,
            )[k]).run] == asked[q],
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    assert forall|n: ReqId| #[trigger]
        request_inputs_by_run(asked, a).contains_key(n) <==> asked.contains_key(n) || is_later(
            a,
            n,
        ) by {
        lemma_numbered(a, n);
    }
    assert forall|q: ReqId, k: int| 0 <= k < later_of(a, q).len() implies request_inputs_by_run(
        asked,
        a,
    )[(#[trigger] later_of(a, q)[k]).run] == asked[q] by {
        let n = later_of(a, q)[k].run;
        assert(numbers_of(a, q)[k] == n);
        assert(numbers_of(a, q).contains(n));
        lemma_numbered(a, n);
        let p = asker_of(a, n)->0;
        let j = choose|j: int| 0 <= j < numbers_of(a, p).len() && numbers_of(a, p)[j] == n;
        assert(later_of(a, p)[j].run == n);
    }
}

/// With no later run it is what was submitted.
pub proof fn lemma_request_inputs_none(asked: Map<ReqId, ReqInput>, a: ResumedRuns)
    requires
        forall|q: ReqId| #[trigger] later_of(a, q).len() == 0,
    ensures
        request_inputs_by_run(asked, a) == asked,
{
    lemma_request_inputs_by_run(asked, a);
    reveal(is_later);
    assert(request_inputs_by_run(asked, a) =~= asked);
}

/// **The table of the run holds what its numbers asked for**, if that of the stitched run, which
/// has no later run in it, holds what was submitted: a later run is of its request's text and seed.
pub proof fn lemma_table_by_runs<O: OpList, R: StepRule<O>>(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    asked: Map<ReqId, ReqInput>,
    rule: R,
)
    requires
        later_right(w, l, a) && table_admitted::<O, R>(stitched(w, l, a).m, asked, rule),
    ensures
        table_admitted::<O, R>(w.m, request_inputs_by_run(asked, a), rule),
{
    let z = stitched(w, l, a);
    let all = request_inputs_by_run(asked, a);
    assert(forall|q: ReqId, k: int, p: ReqId, j: int|
        0 <= k < later_of(a, q).len() && 0 <= j < later_of(a, p).len() && (#[trigger] later_of(
            a,
            q,
        )[k]).run == (#[trigger] later_of(a, p)[j]).run ==> q == p && k == j) by {
        reveal(later_right);
    }
    lemma_request_inputs_by_run(asked, a);
    reveal(table_admitted);
    assert forall|q: ReqId|
        w.m.contains_key(q) && !is_later(a, q) implies #[trigger] z.m.contains_key(q)
        && z.m[q].input == w.m[q].input && z.m[q].resolved_seed == w.m[q].resolved_seed by {
        assert(w.m.dom().filter(|q: ReqId| !is_later(a, q)).contains(q));
    }
    assert forall|n: ReqId| #[trigger] w.m.contains_key(n) implies all.contains_key(n)
        && w.m[n].input == all[n] && rule.admits_ok(w.m[n].input) && (rule.client_seed(
        w.m[n].input,
    ) matches Some(s) ==> w.m[n].resolved_seed == s) by {
        if is_later(a, n) {
            reveal(is_later);
            let (q, k) = choose|q: ReqId, k: int|
                0 <= k < later_of(a, q).len() && (#[trigger] later_of(a, q)[k]).run == n;
            assert(later_at(w, l, a, q, k) && !is_later(a, q)) by {
                reveal(later_right);
                assert(later_of(a, q).len() > 0);
            }
            reveal(later_at);
            assert(same_text(w.m, n, q));
            assert(z.m.contains_key(q));
        } else {
            assert(z.m.contains_key(n));
        }
    }
}

// ---------------------------------------------------------------- What is kept by request, said of
// every number
/// **What `m` has for each number**: for a later run what it has for the request of which that is a
/// run.
pub closed spec fn by_original_request<V>(m: Map<ReqId, V>, a: ResumedRuns) -> Map<ReqId, V> {
    Map::new(
        m.dom().union(later_numbers(a)),
        |n: ReqId|
            if is_later(a, n) {
                m[asker_of(a, n)->0]
            } else {
                m[n]
            },
    )
}

/// No number is a later run of two requests. That one request has no number twice says
/// `later_right`.
#[verifier::opaque]
pub open spec fn runs_apart(a: ResumedRuns) -> bool {
    forall|q: ReqId, k: int, p: ReqId, j: int|
        0 <= k < later_of(a, q).len() && 0 <= j < later_of(a, p).len() && (#[trigger] later_of(
            a,
            q,
        )[k]).run == (#[trigger] later_of(a, p)[j]).run ==> q == p
}

/// **A number is a later run of one request at the most**, so `asker_of` names the only one there
/// is.
pub proof fn lemma_one_request_of_run(a: ResumedRuns, q: ReqId, p: ReqId, n: ReqId)
    requires
        runs_apart(a) && numbers_of(a, q).contains(n) && numbers_of(a, p).contains(n),
    ensures
        q == p && asker_of(a, n) == Some(q),
{
    reveal(runs_apart);
    let k = choose|k: int| 0 <= k < numbers_of(a, q).len() && numbers_of(a, q)[k] == n;
    let j = choose|j: int| 0 <= j < numbers_of(a, p).len() && numbers_of(a, p)[j] == n;
    assert(later_of(a, q)[k].run == later_of(a, p)[j].run);
    lemma_request_of_run(a, q, k);
}

/// Run `k` of `q` is asked by `q`.
proof fn lemma_request_of_run(a: ResumedRuns, q: ReqId, k: int)
    requires
        runs_apart(a) && 0 <= k < later_of(a, q).len(),
    ensures
        is_later(a, later_of(a, q)[k].run) && asker_of(a, later_of(a, q)[k].run) == Some(q),
{
    reveal(runs_apart);
    let n = later_of(a, q)[k].run;
    assert(numbers_of(a, q)[k] == n);
    assert(numbers_of(a, q).contains(n));
    lemma_numbered(a, n);
    let p = asker_of(a, n)->0;
    let j = choose|j: int| 0 <= j < numbers_of(a, p).len() && numbers_of(a, p)[j] == n;
    assert(later_of(a, p)[j].run == n);
}

/// **What `m` has stands**, and a later run has what its request has.
pub proof fn lemma_by_runs<V>(m: Map<ReqId, V>, a: ResumedRuns)
    requires
        runs_apart(a),
    ensures
        forall|n: ReqId| #[trigger]
            by_original_request(m, a).contains_key(n) <==> m.contains_key(n) || is_later(a, n),
        forall|n: ReqId| #[trigger]
            by_original_request(m, a).contains_key(n) && !is_later(a, n) ==> by_original_request(
                m,
                a,
            )[n] == m[n],
        forall|q: ReqId, k: int|
            0 <= k < later_of(a, q).len() ==> by_original_request(m, a)[(#[trigger] later_of(
                a,
                q,
            )[k]).run] == m[q],
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    assert forall|n: ReqId| #[trigger]
        by_original_request(m, a).contains_key(n) <==> m.contains_key(n) || is_later(a, n) by {
        lemma_numbered(a, n);
    }
    assert forall|q: ReqId, k: int| 0 <= k < later_of(a, q).len() implies by_original_request(
        m,
        a,
    )[(#[trigger] later_of(a, q)[k]).run] == m[q] by {
        lemma_request_of_run(a, q, k);
        lemma_numbered(a, later_of(a, q)[k].run);
    }
}

/// With no later run it is `m`.
pub proof fn lemma_by_runs_none<V>(m: Map<ReqId, V>, a: ResumedRuns)
    requires
        forall|q: ReqId| #[trigger] later_of(a, q).len() == 0,
    ensures
        by_original_request(m, a) == m,
{
    reveal(runs_apart);
    lemma_by_runs(m, a);
    reveal(is_later);
    assert(by_original_request(m, a) =~= m);
}

/// **It grows with `m`**: what is there for a number stays, if each request that has a later run is
/// in `m`, and none that comes has a later run's number.
pub proof fn lemma_by_runs_grows<V>(m: Map<ReqId, V>, m2: Map<ReqId, V>, a: ResumedRuns)
    requires
        runs_apart(a),
        forall|q: ReqId| #[trigger] m.contains_key(q) ==> m2.contains_key(q) && m2[q] == m[q],
        forall|q: ReqId| #[trigger] later_of(a, q).len() > 0 ==> m.contains_key(q),
    ensures
        forall|n: ReqId| #[trigger]
            by_original_request(m, a).contains_key(n) ==> by_original_request(m2, a).contains_key(n)
                && by_original_request(m2, a)[n] == by_original_request(m, a)[n],
{
    lemma_by_runs(m, a);
    lemma_by_runs(m2, a);
    assert forall|n: ReqId| #[trigger]
        by_original_request(m, a).contains_key(n) implies by_original_request(m2, a).contains_key(n)
        && by_original_request(m2, a)[n] == by_original_request(m, a)[n] by {
        if is_later(a, n) {
            reveal(is_later);
            let (q, k) = choose|q: ReqId, k: int|
                0 <= k < later_of(a, q).len() && (#[trigger] later_of(a, q)[k]).run == n;
            assert(later_of(a, q).len() > 0);
        }
    }
}

/// **One later run more of `q`**, under a number that nobody has: it has what `q` has, and all else
/// stays.
pub proof fn lemma_by_runs_more<V>(m: Map<ReqId, V>, a: ResumedRuns, q: ReqId, x: ResumedRun)
    requires
        runs_apart(a) && !is_later(a, x.run) && !m.contains_key(x.run) && m.contains_key(q),
    ensures
        ({
            let b = a.insert(q, later_of(a, q).push(x));
            &&& runs_apart(b) && by_original_request(m, b) == by_original_request(m, a).insert(
                x.run,
                m[q],
            )
        }),
{
    let b = a.insert(q, later_of(a, q).push(x));
    let n = later_of(a, q).len() as int;
    reveal(is_later);
    reveal(runs_apart);
    assert(later_of(b, q) == later_of(a, q).push(x));
    assert forall|p: ReqId| p != q implies #[trigger] later_of(b, p) == later_of(a, p) by {}
    assert forall|p: ReqId, k: int, r: ReqId, j: int|
        0 <= k < later_of(b, p).len() && 0 <= j < later_of(b, r).len() && (#[trigger] later_of(
            b,
            p,
        )[k]).run == (#[trigger] later_of(b, r)[j]).run implies p == r by {
        if !(p == q && k == n) && !(r == q && j == n) {
            assert(later_of(a, p)[k].run == later_of(a, r)[j].run);
        } else if !(p == q && k == n) {
            assert(later_of(a, p)[k].run == x.run);
        } else if !(r == q && j == n) {
            assert(later_of(a, r)[j].run == x.run);
        }
    }
    assert forall|r: ReqId| #[trigger] is_later(b, r) == (is_later(a, r) || r == x.run) by {
        if is_later(a, r) {
            let (p, k) = choose|p: ReqId, k: int|
                0 <= k < later_of(a, p).len() && (#[trigger] later_of(a, p)[k]).run == r;
            assert(later_of(b, p)[k].run == r);
        }
        if r == x.run {
            assert(later_of(b, q)[n].run == r);
        }
        if is_later(b, r) && r != x.run {
            let (p, k) = choose|p: ReqId, k: int|
                0 <= k < later_of(b, p).len() && (#[trigger] later_of(b, p)[k]).run == r;
            assert(later_of(a, p)[k].run == r);
        }
    }
    lemma_by_runs(m, a);
    lemma_by_runs(m, b);
    let (s, z) = (by_original_request(m, b), by_original_request(m, a).insert(x.run, m[q]));
    assert forall|r: ReqId| #[trigger]
        s.contains_key(r) == z.contains_key(r) && (s.contains_key(r) ==> s[r] == z[r]) by {
        if r == x.run {
            assert(later_of(b, q)[n].run == r);
        } else if is_later(a, r) {
            let (p, k) = choose|p: ReqId, k: int|
                0 <= k < later_of(a, p).len() && (#[trigger] later_of(a, p)[k]).run == r;
            assert(later_of(b, p)[k].run == r);
        }
    }
    assert(s =~= z);
}

/// Request `q` of the stitched run's table is one of the run's own table, and no later run.
pub proof fn lemma_stitched_row(w: Served, l: LinksV, a: ResumedRuns, q: ReqId)
    requires
        stitched(w, l, a).m.contains_key(q),
    ensures
        w.m.contains_key(q) && !is_later(a, q),
        stitched(w, l, a).m[q].input == w.m[q].input && stitched(w, l, a).m[q].resolved_seed
            == w.m[q].resolved_seed,
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    assert(w.m.dom().filter(|q: ReqId| !is_later(a, q)).contains(q));
}

} // verus!
