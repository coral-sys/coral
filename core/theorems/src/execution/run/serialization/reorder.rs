//! Adjacent-swap reordering of relational atomic events.
//!
//! A *schedule* is a sequence of indices into a fixed list of device ops; `run` replays the first
//! `n` ops of a schedule, each op writing its observed stored bytes (`apply`: relational, no
//! re-execution). The main lemma, `lemma_reorder`, says: two schedules of the same ops in which
//! every conflicting pair appears in trace-index order (`conflicts_ranked`) end in the same memory,
//! and every op sees the same bytes at its loads in both. It is general in the number of ops
//! (induction on the schedule length); each step moves one op to the end by adjacent swaps of
//! non-conflicting neighbors (`lemma_bubble`, `lemma_swap`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Schedules
/// Memory after replaying the first `n` entries of schedule `s` (indices into `ops`) from `m`.
pub open spec fn run(m: Mem, ops: Seq<DeviceOp>, s: Seq<nat>, n: nat) -> Mem
    decreases n,
{
    if n == 0 {
        m
    } else {
        apply(run(m, ops, s, (n - 1) as nat), ops[s[n - 1] as int].event)
    }
}

/// Every conflicting pair of the schedule appears in increasing index order (the index is the trace
/// position).
pub open spec fn conflicts_ranked(ops: Seq<DeviceOp>, s: Seq<nat>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < s.len() && conflict(ops[s[i] as int].event, ops[s[j] as int].event)
            ==> #[trigger] s[i] < #[trigger] s[j]
}

/// The first position of `x` in `s`, or -1 when `x` is not in `s` (unique when `s` has no
/// duplicates).
pub open spec fn pos(s: Seq<nat>, x: nat) -> int {
    match s.index_of_first(x) {
        Some(i) => i,
        None => -1,
    }
}

/// What `pos` gives when `x` is in `s`: a position holding it.
pub broadcast proof fn lemma_pos_in(s: Seq<nat>, x: nat)
    requires
        s.contains(x),
    ensures
        0 <= #[trigger] pos(s, x) < s.len(),
        s[pos(s, x)] == x,
{
    s.index_of_first_ensures(x);
}

/// `s` with position `p` removed.
pub open spec fn drop_at(s: Seq<nat>, p: int) -> Seq<nat> {
    Seq::new(
        (s.len() - 1) as nat,
        |k: int|
            if k < p {
                s[k]
            } else {
                s[k + 1]
            },
    )
}

/// `s` with positions `p` and `p + 1` exchanged.
pub open spec fn swap_at(s: Seq<nat>, p: int) -> Seq<nat> {
    Seq::new(
        s.len(),
        |k: int|
            if k == p {
                s[p + 1]
            } else if k == p + 1 {
                s[p]
            } else {
                s[k]
            },
    )
}

pub open spec fn swap_pos(p: int, i: int) -> int {
    if i == p {
        p + 1
    } else if i == p + 1 {
        p
    } else {
        i
    }
}

/// `s` with the entry at `p` moved to the end.
pub open spec fn move_last(s: Seq<nat>, p: int) -> Seq<nat> {
    Seq::new(
        s.len(),
        |k: int|
            if k < p {
                s[k]
            } else if k < s.len() - 1 {
                s[k + 1]
            } else {
                s[p]
            },
    )
}

pub open spec fn move_pos(len: int, p: int, i: int) -> int {
    if i < p {
        i
    } else if i == p {
        len - 1
    } else {
        i - 1
    }
}

// ---------------------------------------------------------------- Small facts
pub proof fn lemma_pos(s: Seq<nat>, x: nat)
    requires
        s.contains(x),
    ensures
        0 <= pos(s, x) < s.len(),
        s[pos(s, x)] == x,
{
    lemma_pos_in(s, x);
}

pub proof fn lemma_pos_unique(s: Seq<nat>, i: int)
    requires
        s.no_duplicates(),
        0 <= i < s.len(),
    ensures
        pos(s, s[i]) == i,
{
    assert(s.contains(s[i]));
    lemma_pos(s, s[i]);
}

pub proof fn lemma_drop_at_no_dup(s: Seq<nat>, q: int)
    requires
        s.no_duplicates(),
        0 <= q < s.len(),
    ensures
        drop_at(s, q).no_duplicates(),
{
    let d = drop_at(s, q);
    assert forall|i: int, j: int| 0 <= i < d.len() && 0 <= j < d.len() && i != j implies d[i]
        != d[j] by {
        let i0 = if i < q {
            i
        } else {
            i + 1
        };
        let j0 = if j < q {
            j
        } else {
            j + 1
        };
        assert(d[i] == s[i0] && d[j] == s[j0]);
    }
}

pub proof fn lemma_conflict_sym(a: EventExecution, b: EventExecution)
    ensures
        conflict(a, b) == conflict(b, a),
{
    assert forall|a: EventExecution, b: EventExecution| conflict(a, b) implies conflict(b, a) by {
        if !a.stores.disjoint(b.loads.union(b.stores)) {
            let x = choose|x: Addr| a.stores.contains(x) && b.loads.union(b.stores).contains(x);
            assert(a.loads.union(a.stores).contains(x));
            if b.loads.contains(x) {
                assert(!a.stores.disjoint(b.loads));
            } else {
                assert(!b.stores.disjoint(a.loads.union(a.stores)));
            }
        } else {
            let x = choose|x: Addr| b.stores.contains(x) && a.loads.contains(x);
            assert(a.loads.union(a.stores).contains(x));
            assert(!b.stores.disjoint(a.loads.union(a.stores)));
        }
    }
}

pub proof fn lemma_agree_trans(m0: Mem, m1: Mem, m2: Mem, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        agree_on(m1, m2, s),
    ensures
        agree_on(m0, m2, s),
{
}

/// Two non-conflicting ops commute, and neither changes the bytes the other loads.
pub proof fn lemma_apply_commute(m: Mem, a: EventExecution, b: EventExecution)
    requires
        !conflict(a, b),
    ensures
        apply(apply(m, a), b) == apply(apply(m, b), a),
        agree_on(apply(m, b), m, a.loads),
        agree_on(m, apply(m, a), b.loads),
{
    assert forall|x: Addr| a.stores.contains(x) implies !b.stores.contains(x) && !b.loads.contains(
        x,
    ) by {
        assert(!b.loads.union(b.stores).contains(x));
    }
    assert(apply(apply(m, a), b).bytes =~= apply(apply(m, b), a).bytes);
}

/// Replays of two schedules agree while their prefixes agree.
pub proof fn lemma_run_prefix(m: Mem, ops: Seq<DeviceOp>, s: Seq<nat>, t: Seq<nat>, n: nat)
    requires
        forall|i: int| 0 <= i < n ==> s[i] == t[i],
    ensures
        run(m, ops, s, n) == run(m, ops, t, n),
    decreases n,
{
    if n > 0 {
        lemma_run_prefix(m, ops, s, t, (n - 1) as nat);
    }
}

// ---------------------------------------------------------------- One adjacent swap
proof fn lemma_swap_tail(m: Mem, ops: Seq<DeviceOp>, s: Seq<nat>, p: int, n: nat)
    requires
        0 <= p,
        p + 2 <= n <= s.len(),
        !conflict(ops[s[p] as int].event, ops[s[p + 1] as int].event),
    ensures
        run(m, ops, swap_at(s, p), n) == run(m, ops, s, n),
    decreases n,
{
    let t = swap_at(s, p);
    if n == p + 2 {
        lemma_run_prefix(m, ops, s, t, p as nat);
        let m0 = run(m, ops, s, p as nat);
        lemma_apply_commute(m0, ops[s[p] as int].event, ops[s[p + 1] as int].event);
        assert(run(m, ops, t, (p + 1) as nat) == apply(m0, ops[s[p + 1] as int].event));
        assert(run(m, ops, s, (p + 1) as nat) == apply(m0, ops[s[p] as int].event));
    } else {
        lemma_swap_tail(m, ops, s, p, (n - 1) as nat);
        assert(t[n - 1] == s[n - 1]);
    }
}

/// Swapping two adjacent non-conflicting ops keeps the final memory, and each op's entry memory on
/// its loads.
#[verifier::spinoff_prover]
pub proof fn lemma_swap(m: Mem, ops: Seq<DeviceOp>, s: Seq<nat>, p: int)
    requires
        0 <= p,
        p + 1 < s.len(),
        !conflict(ops[s[p] as int].event, ops[s[p + 1] as int].event),
    ensures
        run(m, ops, swap_at(s, p), s.len()) == run(m, ops, s, s.len()),
        forall|i: int|
            0 <= i < s.len() ==> agree_on(
                #[trigger] run(m, ops, swap_at(s, p), swap_pos(p, i) as nat),
                run(m, ops, s, i as nat),
                ops[s[i] as int].event.loads,
            ),
{
    let t = swap_at(s, p);
    let m0 = run(m, ops, s, p as nat);
    lemma_swap_tail(m, ops, s, p, s.len());
    lemma_run_prefix(m, ops, s, t, p as nat);
    lemma_apply_commute(m0, ops[s[p] as int].event, ops[s[p + 1] as int].event);
    assert(run(m, ops, t, (p + 1) as nat) == apply(m0, ops[s[p + 1] as int].event));
    assert(run(m, ops, s, (p + 1) as nat) == apply(m0, ops[s[p] as int].event));
    assert forall|i: int| 0 <= i < s.len() implies agree_on(
        #[trigger] run(m, ops, t, swap_pos(p, i) as nat),
        run(m, ops, s, i as nat),
        ops[s[i] as int].event.loads,
    ) by {
        if i < p {
            lemma_run_prefix(m, ops, s, t, i as nat);
        } else if i > p + 1 {
            lemma_swap_tail(m, ops, s, p, i as nat);
        }
    }
}

// ---------------------------------------------------------------- Move one op to the end
/// An op that conflicts with nothing after it can be moved to the end by adjacent swaps.
#[verifier::spinoff_prover]
pub proof fn lemma_bubble(m: Mem, ops: Seq<DeviceOp>, s: Seq<nat>, p: int)
    requires
        0 <= p < s.len(),
        forall|k: int|
            p < k < s.len() ==> !conflict(
                ops[s[p] as int].event,
                ops[#[trigger] s[k] as int].event,
            ),
    ensures
        run(m, ops, move_last(s, p), s.len()) == run(m, ops, s, s.len()),
        forall|i: int|
            0 <= i < s.len() ==> agree_on(
                #[trigger] run(m, ops, move_last(s, p), move_pos(s.len() as int, p, i) as nat),
                run(m, ops, s, i as nat),
                ops[s[i] as int].event.loads,
            ),
    decreases s.len() - p,
{
    let len = s.len() as int;
    if p == len - 1 {
        assert(move_last(s, p) =~= s);
    } else {
        let t = swap_at(s, p);
        lemma_swap(m, ops, s, p);
        assert forall|k: int| p + 1 < k < t.len() implies !conflict(
            ops[t[p + 1] as int].event,
            ops[#[trigger] t[k] as int].event,
        ) by {
            assert(t[k] == s[k]);
        }
        lemma_bubble(m, ops, t, p + 1);
        assert(move_last(t, p + 1) =~= move_last(s, p));
        assert forall|i: int| 0 <= i < len implies agree_on(
            #[trigger] run(m, ops, move_last(s, p), move_pos(len, p, i) as nat),
            run(m, ops, s, i as nat),
            ops[s[i] as int].event.loads,
        ) by {
            lemma_bubble_compose(m, ops, s, p, i);
        }
    }
}

/// One position of `lemma_bubble`'s step: a swap at `p`, then the move from `p + 1`.
#[verifier::spinoff_prover]
proof fn lemma_bubble_compose(m: Mem, ops: Seq<DeviceOp>, s: Seq<nat>, p: int, i: int)
    requires
        0 <= p,
        p + 1 < s.len(),
        0 <= i < s.len(),
        forall|i: int|
            0 <= i < s.len() ==> agree_on(
                #[trigger] run(m, ops, swap_at(s, p), swap_pos(p, i) as nat),
                run(m, ops, s, i as nat),
                ops[s[i] as int].event.loads,
            ),
        forall|i: int|
            0 <= i < swap_at(s, p).len() ==> agree_on(
                #[trigger] run(
                    m,
                    ops,
                    move_last(swap_at(s, p), p + 1),
                    move_pos(swap_at(s, p).len() as int, p + 1, i) as nat,
                ),
                run(m, ops, swap_at(s, p), i as nat),
                ops[swap_at(s, p)[i] as int].event.loads,
            ),
        move_last(swap_at(s, p), p + 1) == move_last(s, p),
    ensures
        agree_on(
            run(m, ops, move_last(s, p), move_pos(s.len() as int, p, i) as nat),
            run(m, ops, s, i as nat),
            ops[s[i] as int].event.loads,
        ),
{
    let t = swap_at(s, p);
    let len = s.len() as int;
    let i1 = swap_pos(p, i);
    assert(t[i1] == s[i]);
    assert(agree_on(
        run(m, ops, t, swap_pos(p, i) as nat),
        run(m, ops, s, i as nat),
        ops[s[i] as int].event.loads,
    ));
    assert(agree_on(
        run(m, ops, move_last(t, p + 1), move_pos(t.len() as int, p + 1, i1) as nat),
        run(m, ops, t, i1 as nat),
        ops[t[i1] as int].event.loads,
    ));
    assert(move_pos(len, p + 1, i1) == move_pos(len, p, i));
    lemma_agree_trans(
        run(m, ops, move_last(s, p), move_pos(len, p, i) as nat),
        run(m, ops, t, i1 as nat),
        run(m, ops, s, i as nat),
        ops[s[i] as int].event.loads,
    );
}

// ---------------------------------------------------------------- The reordering theorem
pub open spec fn prefix(s: Seq<nat>, k: int) -> Seq<nat> {
    Seq::new(k as nat, |i: int| s[i])
}

/// The premises of `lemma_reorder`, bundled and opaque so the induction step's context stays small.
#[verifier::opaque]
pub open spec fn same_ops_ranked(ops: Seq<DeviceOp>, s1: Seq<nat>, s2: Seq<nat>) -> bool {
    &&& s1.len() == s2.len()
    &&& s1.no_duplicates()
    &&& s2.no_duplicates()
    &&& forall|i: int| 0 <= i < s1.len() ==> s2.contains(#[trigger] s1[i])
    &&& forall|j: int| 0 <= j < s2.len() ==> s1.contains(#[trigger] s2[j])
    &&& conflicts_ranked(ops, s1)
    &&& conflicts_ranked(ops, s2)
}

/// The last op of `s2`: where it sits in `s1`, and nothing after it in `s1` conflicts with it (it
/// comes before the last op in `s2`, so the trace ranks would cross).
#[verifier::spinoff_prover]
proof fn lemma_last_free(ops: Seq<DeviceOp>, s1: Seq<nat>, s2: Seq<nat>)
    requires
        same_ops_ranked(ops, s1, s2),
        s2.len() > 0,
    ensures
        s1.len() == s2.len(),
        s1.no_duplicates(),
        s2.no_duplicates(),
        forall|j: int| 0 <= j < s2.len() ==> s1.contains(#[trigger] s2[j]),
        0 <= pos(s1, s2[s2.len() - 1]) < s1.len(),
        s1[pos(s1, s2[s2.len() - 1])] == s2[s2.len() - 1],
        forall|k: int|
            pos(s1, s2[s2.len() - 1]) < k < s1.len() ==> !conflict(
                ops[s1[pos(s1, s2[s2.len() - 1])] as int].event,
                ops[#[trigger] s1[k] as int].event,
            ),
{
    reveal(same_ops_ranked);
    let n = s2.len() as int;
    let x = s2[n - 1];
    assert(s1.contains(s2[n - 1]));
    lemma_pos(s1, x);
    let p = pos(s1, x);
    assert forall|k: int| p < k < n implies !conflict(
        ops[s1[p] as int].event,
        ops[#[trigger] s1[k] as int].event,
    ) by {
        let z = s1[k];
        assert(s2.contains(s1[k]));
        lemma_pos(s2, z);
        let j = pos(s2, z);
        if conflict(ops[x as int].event, ops[z as int].event) {
            lemma_conflict_sym(ops[x as int].event, ops[z as int].event);
            assert(s1[p] < s1[k]);
            assert(j != n - 1);
            assert(s2[j] < s2[n - 1]);
        }
    }
}

/// The induction hypothesis's premises: drop the last op from both schedules.
#[verifier::spinoff_prover]
proof fn lemma_drop_ranked(ops: Seq<DeviceOp>, s1: Seq<nat>, s2: Seq<nat>, p: int)
    requires
        same_ops_ranked(ops, s1, s2),
        s2.len() > 0,
        0 <= p < s1.len(),
        s1[p] == s2[s2.len() - 1],
    ensures
        same_ops_ranked(ops, drop_at(s1, p), prefix(s2, s2.len() - 1)),
{
    reveal(same_ops_ranked);
    let n = s2.len() as int;
    let d1 = drop_at(s1, p);
    let d2 = prefix(s2, n - 1);
    assert forall|i: int| 0 <= i < d1.len() implies d2.contains(#[trigger] d1[i]) by {
        let i0 = if i < p {
            i
        } else {
            i + 1
        };
        assert(d1[i] == s1[i0]);
        assert(s2.contains(s1[i0]));
        lemma_pos(s2, s1[i0]);
        let j = pos(s2, s1[i0]);
        assert(j != n - 1);
        assert(d2[j] == d1[i]);
    }
    assert forall|j: int| 0 <= j < d2.len() implies d1.contains(#[trigger] d2[j]) by {
        assert(d2[j] == s2[j]);
        assert(s1.contains(s2[j]));
        lemma_pos(s1, s2[j]);
        let q = pos(s1, s2[j]);
        assert(q != p);
        let q1 = if q < p {
            q
        } else {
            q - 1
        };
        assert(d1[q1] == d2[j]);
    }
    assert forall|i: int, j: int|
        0 <= i < j < d1.len() && conflict(
            ops[d1[i] as int].event,
            ops[d1[j] as int].event,
        ) implies #[trigger] d1[i] < #[trigger] d1[j] by {
        let i0 = if i < p {
            i
        } else {
            i + 1
        };
        let j0 = if j < p {
            j
        } else {
            j + 1
        };
        assert(d1[i] == s1[i0] && d1[j] == s1[j0]);
    }
    assert forall|i: int, j: int|
        0 <= i < j < d2.len() && conflict(
            ops[d2[i] as int].event,
            ops[d2[j] as int].event,
        ) implies #[trigger] d2[i] < #[trigger] d2[j] by {
        assert(d2[i] == s2[i] && d2[j] == s2[j]);
    }
    lemma_drop_at_no_dup(s1, p);
    assert forall|i: int, j: int| 0 <= i < d2.len() && 0 <= j < d2.len() && i != j implies d2[i]
        != d2[j] by {
        assert(d2[i] == s2[i] && d2[j] == s2[j]);
    }
}

/// One position of the induction step: the induction hypothesis on the shortened schedules, then
/// the move.
#[verifier::spinoff_prover]
proof fn lemma_glue_at(m: Mem, ops: Seq<DeviceOp>, s1: Seq<nat>, s2: Seq<nat>, p: int, j: int)
    requires
        s2.len() > 0,
        s1.len() == s2.len(),
        s1.no_duplicates(),
        s2.no_duplicates(),
        forall|j: int| 0 <= j < s2.len() ==> s1.contains(#[trigger] s2[j]),
        0 <= p < s1.len(),
        s1[p] == s2[s2.len() - 1],
        p == pos(s1, s2[s2.len() - 1]),
        run(m, ops, prefix(s2, s2.len() - 1), (s2.len() - 1) as nat) == run(
            m,
            ops,
            drop_at(s1, p),
            (s2.len() - 1) as nat,
        ),
        forall|j: int|
            0 <= j < s2.len() - 1 ==> agree_on(
                #[trigger] run(m, ops, prefix(s2, s2.len() - 1), j as nat),
                run(
                    m,
                    ops,
                    drop_at(s1, p),
                    pos(drop_at(s1, p), prefix(s2, s2.len() - 1)[j]) as nat,
                ),
                ops[prefix(s2, s2.len() - 1)[j] as int].event.loads,
            ),
        forall|i: int|
            0 <= i < s1.len() ==> agree_on(
                #[trigger] run(m, ops, move_last(s1, p), move_pos(s1.len() as int, p, i) as nat),
                run(m, ops, s1, i as nat),
                ops[s1[i] as int].event.loads,
            ),
        0 <= j < s2.len(),
    ensures
        agree_on(
            run(m, ops, s2, j as nat),
            run(m, ops, s1, pos(s1, s2[j]) as nat),
            ops[s2[j] as int].event.loads,
        ),
{
    let n = s2.len() as int;
    let ml = move_last(s1, p);
    let d1 = drop_at(s1, p);
    let d2 = prefix(s2, n - 1);
    lemma_run_prefix(m, ops, d1, ml, (n - 1) as nat);
    lemma_run_prefix(m, ops, d2, s2, (n - 1) as nat);
    if j == n - 1 {
        assert(move_pos(s1.len() as int, p, p) == n - 1);
        assert(agree_on(
            run(m, ops, move_last(s1, p), move_pos(s1.len() as int, p, p) as nat),
            run(m, ops, s1, p as nat),
            ops[s1[p] as int].event.loads,
        ));
    } else {
        let y = s2[j];
        assert(s1.contains(y));
        lemma_pos(s1, y);
        let q = pos(s1, y);
        assert(y != s2[n - 1]);
        assert(q != p);
        let q1 = if q < p {
            q
        } else {
            q - 1
        };
        assert(d1[q1] == y);
        lemma_drop_at_no_dup(s1, p);
        lemma_pos_unique(d1, q1);
        assert(d2[j] == y);
        assert(agree_on(
            run(m, ops, d2, j as nat),
            run(m, ops, d1, pos(d1, d2[j]) as nat),
            ops[d2[j] as int].event.loads,
        ));
        lemma_run_prefix(m, ops, d2, s2, j as nat);
        lemma_run_prefix(m, ops, d1, ml, q1 as nat);
        assert(agree_on(
            run(m, ops, move_last(s1, p), move_pos(s1.len() as int, p, q) as nat),
            run(m, ops, s1, q as nat),
            ops[s1[q] as int].event.loads,
        ));
        assert(move_pos(s1.len() as int, p, q) == q1);
        lemma_agree_trans(
            run(m, ops, s2, j as nat),
            run(m, ops, ml, q1 as nat),
            run(m, ops, s1, q as nat),
            ops[y as int].event.loads,
        );
    }
}

/// The induction step's conclusion from the induction hypothesis and the move.
#[verifier::spinoff_prover]
proof fn lemma_glue(m: Mem, ops: Seq<DeviceOp>, s1: Seq<nat>, s2: Seq<nat>, p: int)
    requires
        s2.len() > 0,
        s1.len() == s2.len(),
        s1.no_duplicates(),
        s2.no_duplicates(),
        forall|j: int| 0 <= j < s2.len() ==> s1.contains(#[trigger] s2[j]),
        0 <= p < s1.len(),
        s1[p] == s2[s2.len() - 1],
        p == pos(s1, s2[s2.len() - 1]),
        run(m, ops, prefix(s2, s2.len() - 1), (s2.len() - 1) as nat) == run(
            m,
            ops,
            drop_at(s1, p),
            (s2.len() - 1) as nat,
        ),
        forall|j: int|
            0 <= j < s2.len() - 1 ==> agree_on(
                #[trigger] run(m, ops, prefix(s2, s2.len() - 1), j as nat),
                run(
                    m,
                    ops,
                    drop_at(s1, p),
                    pos(drop_at(s1, p), prefix(s2, s2.len() - 1)[j]) as nat,
                ),
                ops[prefix(s2, s2.len() - 1)[j] as int].event.loads,
            ),
        run(m, ops, move_last(s1, p), s1.len()) == run(m, ops, s1, s1.len()),
        forall|i: int|
            0 <= i < s1.len() ==> agree_on(
                #[trigger] run(m, ops, move_last(s1, p), move_pos(s1.len() as int, p, i) as nat),
                run(m, ops, s1, i as nat),
                ops[s1[i] as int].event.loads,
            ),
    ensures
        run(m, ops, s2, s2.len()) == run(m, ops, s1, s1.len()),
        forall|j: int|
            0 <= j < s2.len() ==> agree_on(
                #[trigger] run(m, ops, s2, j as nat),
                run(m, ops, s1, pos(s1, s2[j]) as nat),
                ops[s2[j] as int].event.loads,
            ),
{
    let n = s2.len() as int;
    let ml = move_last(s1, p);
    lemma_run_prefix(m, ops, prefix(s2, n - 1), s2, (n - 1) as nat);
    lemma_run_prefix(m, ops, drop_at(s1, p), ml, (n - 1) as nat);
    assert(ml[n - 1] == s2[n - 1]);
    assert(run(m, ops, s2, n as nat) == run(m, ops, ml, n as nat));
    assert forall|j: int| 0 <= j < n implies agree_on(
        #[trigger] run(m, ops, s2, j as nat),
        run(m, ops, s1, pos(s1, s2[j]) as nat),
        ops[s2[j] as int].event.loads,
    ) by {
        lemma_glue_at(m, ops, s1, s2, p, j);
    }
}

#[verifier::spinoff_prover]
proof fn lemma_reorder_induction(m: Mem, ops: Seq<DeviceOp>, s1: Seq<nat>, s2: Seq<nat>)
    requires
        same_ops_ranked(ops, s1, s2),
    ensures
        run(m, ops, s2, s2.len()) == run(m, ops, s1, s1.len()),
        forall|j: int|
            0 <= j < s2.len() ==> agree_on(
                #[trigger] run(m, ops, s2, j as nat),
                run(m, ops, s1, pos(s1, s2[j]) as nat),
                ops[s2[j] as int].event.loads,
            ),
    decreases s2.len(),
{
    if s2.len() == 0 {
        reveal(same_ops_ranked);
    } else {
        let n = s2.len() as int;
        lemma_last_free(ops, s1, s2);
        let p = pos(s1, s2[n - 1]);
        lemma_bubble(m, ops, s1, p);
        lemma_drop_ranked(ops, s1, s2, p);
        lemma_reorder_induction(m, ops, drop_at(s1, p), prefix(s2, n - 1));
        lemma_glue(m, ops, s1, s2, p);
    }
}

/// Two schedules of the same ops, each listing every conflicting pair in trace-index order, end in
/// the same memory, and every op loads the same bytes in both.
pub proof fn lemma_reorder(m: Mem, ops: Seq<DeviceOp>, s1: Seq<nat>, s2: Seq<nat>)
    requires
        s1.len() == s2.len(),
        s1.no_duplicates(),
        s2.no_duplicates(),
        forall|i: int| 0 <= i < s1.len() ==> s2.contains(#[trigger] s1[i]),
        forall|j: int| 0 <= j < s2.len() ==> s1.contains(#[trigger] s2[j]),
        conflicts_ranked(ops, s1),
        conflicts_ranked(ops, s2),
    ensures
        run(m, ops, s2, s2.len()) == run(m, ops, s1, s1.len()),
        forall|j: int|
            0 <= j < s2.len() ==> agree_on(
                #[trigger] run(m, ops, s2, j as nat),
                run(m, ops, s1, pos(s1, s2[j]) as nat),
                ops[s2[j] as int].event.loads,
            ),
{
    reveal(same_ops_ranked);
    lemma_reorder_induction(m, ops, s1, s2);
}

} // verus!
