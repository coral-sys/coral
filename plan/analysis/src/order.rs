//! Conflicting accesses are ordered: an exact, one-pass check (the core of `plan_accesses_safe`).
//!
//! The input is a plan's units and, per unit, the storage tiles it reads and writes (numbered
//! `0..nt`). The question: are every two units that touch one tile, one of them writing it, ordered
//! by the plan's `sync`?
//!
//! - A **clock** per unit: for each stream, how many units (by index) of that stream are the unit
//!   itself or before it. It is the maximum of the clocks of the unit's direct predecessors, so no
//!   pass walks the closed relation.
//! - Per tile and stream, the latest unit that wrote it and the latest that touched it. Unit `v`
//!   may read a tile if its clock covers every stream's latest writer, and write it if it covers
//!   every stream's latest toucher.
//!
//! The answer is exact both ways. The latest one on a stream covers all earlier ones there, and is
//! itself a conflict. Cost: one step per (unit, stream), (wait, stream) and (access, stream); no
//! pair of units is ever compared.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_graph_ir::steps::add_steps;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_collections::ragged::*;
use coral_collections::nested_lists::*;
use vstd::prelude::*;

verus! {

/// The tiles one unit reads and writes.
pub struct Access {
    /// The tiles the unit reads.
    pub reads: Vec<usize>,
    /// The tiles the unit writes.
    pub writes: Vec<usize>,
}

/// Where the clock check found two units the plan leaves unordered: the later unit, an earlier unit
/// that touched the same tile without being ordered before it, and the tile. A diagnostic for the
/// refusal; nothing is proved about it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Clash {
    /// The later unit, at which the check stopped.
    pub later: usize,
    /// The earlier unit that last touched (or wrote) the tile on a stream the later unit's clock
    /// does not cover.
    pub earlier: usize,
    /// The shared tile.
    pub tile: usize,
}

#[verifier::opaque]
pub open spec fn has(s: Seq<usize>, t: int) -> bool {
    exists|i: int| 0 <= i < s.len() && #[trigger] s[i] == t
}

// verus-lint: allow(no-new-open-spec): one index read of the access lists, unfolded by every clash
pub open spec fn writes(a: Seq<Access>, u: int, t: int) -> bool {
    has(a[u].writes@, t)
}

// verus-lint: allow(no-new-open-spec): one index read of the access lists, unfolded by every clash
pub open spec fn touches(a: Seq<Access>, u: int, t: int) -> bool {
    has(a[u].reads@, t) || has(a[u].writes@, t)
}

/// Units `u` and `v` touch tile `t`, and one of them writes it.
// verus-lint: allow(no-new-open-spec): two access lists meet on a tile, one of them writing; unfolded by every order lemma
pub open spec fn clash(a: Seq<Access>, u: int, v: int, t: int) -> bool {
    (writes(a, u, t) && touches(a, v, t)) || (touches(a, u, t) && writes(a, v, t))
}

/// Unit `v` is ordered after every earlier unit it clashes with.
#[verifier::opaque]
pub open spec fn unit_ok(us: Seq<UnitData>, a: Seq<Access>, v: int) -> bool {
    forall|u: int, t: int|
        0 <= u < v && #[trigger] clash(a, u, v, t) ==> ordered(us, u as nat, v as nat)
}

/// Every two units that clash are ordered (submission order gives the direction).
#[verifier::opaque]
pub open spec fn clashes_ordered(us: Seq<UnitData>, a: Seq<Access>) -> bool {
    forall|v: int| 0 <= v < us.len() ==> #[trigger] unit_ok(us, a, v)
}

// ---------------------------------------------------------------- Clocks
/// `u` is `v` or ordered before it.
// verus-lint: allow(no-new-open-spec): unit order or identity, unfolded by every clock lemma
pub open spec fn upto(us: Seq<UnitData>, u: nat, v: nat) -> bool {
    u == v || ordered(us, u, v)
}

/// `u` is upto one of `xs`.
#[verifier::opaque]
pub open spec fn below(us: Seq<UnitData>, u: nat, xs: Seq<nat>) -> bool {
    exists|i: int| 0 <= i < xs.len() && #[trigger] upto(us, u, xs[i])
}

// verus-lint: allow(no-new-open-spec): a unit's stream number, read by every clock lemma
pub open spec fn stream(us: Seq<UnitData>, u: nat) -> int {
    us[u as int].stream.0 as int
}

/// `c` is the clock of the units `xs` together.
#[verifier::opaque]
pub open spec fn clock_of(us: Seq<UnitData>, xs: Seq<nat>, c: Seq<usize>) -> bool {
    forall|u: nat| u < us.len() ==> (#[trigger] below(us, u, xs) <==> u < c[stream(us, u)])
}

/// `c` is the clock of unit `v`.
#[verifier::opaque]
pub open spec fn clock_ok(us: Seq<UnitData>, v: nat, c: Seq<usize>) -> bool {
    forall|u: nat| u < us.len() ==> (#[trigger] upto(us, u, v) <==> u < c[stream(us, u)])
}

proof fn lemma_upto_direct(us: Seq<UnitData>, u: nat, x: nat, v: nat)
    requires
        upto(us, u, x),
        direct(us, x, v),
    ensures
        ordered(us, u, v),
{
    reveal(path);
    reveal(ordered);
    assert(path(us, x, v, 0));
    if u != x {
        lemma_ordered_trans(us, u, x, v);
    }
}

/// The last step of a chain: whatever is before `v` is upto a direct predecessor of `v`.
proof fn lemma_last_step(us: Seq<UnitData>, u: nat, v: nat, n: nat) -> (x: nat)
    requires
        path(us, u, v, n),
    ensures
        direct(us, x, v),
        upto(us, u, x),
    decreases n,
{
    reveal(ordered);
    reveal(path);
    if n == 0 {
        u
    } else {
        let y = choose|y: nat| #[trigger] direct(us, u, y) && path(us, y, v, (n - 1) as nat);
        let x = lemma_last_step(us, y, v, (n - 1) as nat);
        assert(path(us, u, y, 0));
        if y != x {
            lemma_ordered_trans(us, u, y, x);
        }
        x
    }
}

/// `xs` are the direct predecessors of `v` that matter: its waits, and the last earlier unit of its
/// stream.
#[verifier::opaque]
pub open spec fn preds_ok(us: Seq<UnitData>, v: nat, xs: Seq<nat>) -> bool {
    &&& forall|i: int| 0 <= i < xs.len() ==> #[trigger] direct(us, xs[i], v)
    &&& forall|x: nat| #[trigger] waits_for(us, v, x) ==> below(us, x, xs)
    &&& forall|x: nat| x < v && #[trigger] stream(us, x) == stream(us, v) ==> below(us, x, xs)
}

proof fn lemma_below_trans(us: Seq<UnitData>, u: nat, x: nat, xs: Seq<nat>)
    requires
        upto(us, u, x),
        below(us, x, xs),
    ensures
        below(us, u, xs),
{
    reveal(below);
    reveal(ordered);
    reveal(path);
    let i = choose|i: int| 0 <= i < xs.len() && #[trigger] upto(us, x, xs[i]);
    if u != x && x != xs[i] {
        lemma_ordered_trans(us, u, x, xs[i]);
    }
    assert(upto(us, u, xs[i]));
}

/// The clock of `v` from its predecessors' clock: they are covered, and on `v`'s own stream
/// everything upto `v`.
proof fn lemma_clock_step(us: Seq<UnitData>, v: nat, xs: Seq<nat>, c: Seq<usize>, d: Seq<usize>)
    requires
        waits_back(us),
        v < us.len(),
        preds_ok(us, v, xs),
        clock_of(us, xs, c),
        stream(us, v) < c.len(),
        d == c.update(stream(us, v), (v + 1) as usize),
        v + 1 <= usize::MAX,
        forall|u: nat| u < us.len() ==> #[trigger] stream(us, u) < c.len(),
    ensures
        clock_ok(us, v, d),
{
    reveal(below);
    reveal(clock_of);
    reveal(clock_ok);
    reveal(preds_ok);
    reveal(ordered);
    reveal(path);
    reveal(waits_for);
    reveal(waits_back);
    assert forall|u: nat| u < us.len() implies (#[trigger] upto(us, u, v) <==> u < d[stream(
        us,
        u,
    )]) by {
        if upto(us, u, v) && u != v {
            let n = choose|n: nat| #[trigger] path(us, u, v, n);
            lemma_path_forward(us, u, v, n);
            let x = lemma_last_step(us, u, v, n);
            assert(waits_for(us, v, x) || (x < v && stream(us, x) == stream(us, v)));
            assert(below(us, x, xs));
            lemma_below_trans(us, u, x, xs);
        }
        if stream(us, u) == stream(us, v) {
            if u < v {
                assert(direct(us, u, v));
                assert(path(us, u, v, 0));
            }
        } else if u < d[stream(us, u)] {
            assert(below(us, u, xs));
            let i = choose|i: int| 0 <= i < xs.len() && #[trigger] upto(us, u, xs[i]);
            lemma_upto_direct(us, u, xs[i], v);
        }
    }
}

/// A clock of `ns` streams, all zero.
pub fn zeros(ns: usize) -> (c: Vec<usize>)
    ensures
        c@.len() == ns,
        forall|k: int| 0 <= k < ns ==> #[trigger] c@[k] == 0,
{
    let mut c: Vec<usize> = Vec::new();
    let mut s: usize = 0;
    while s < ns
        invariant
            s <= ns,
            c@.len() == s,
            forall|k: int| 0 <= k < s ==> #[trigger] c@[k] == 0,
        decreases ns - s,
    {
        c.push(0);
        s += 1;
    }
    c
}

/// `c := max(c, d)`, entry by entry.
fn join(c: &mut Vec<usize>, d: &[usize])
    requires
        old(c)@.len() == d@.len(),
    ensures
        final(c)@.len() == d@.len(),
        forall|s: int|
            0 <= s < d@.len() ==> #[trigger] final(c)@[s] == if old(c)@[s] < d@[s] {
                d@[s]
            } else {
                old(c)@[s]
            },
{
    let mut s: usize = 0;
    while s < d.len()
        invariant
            s <= d@.len(),
            c@.len() == d@.len(),
            forall|k: int|
                0 <= k < s ==> #[trigger] c@[k] == if old(c)@[k] < d@[k] {
                    d@[k]
                } else {
                    old(c)@[k]
                },
            forall|k: int| s <= k < d@.len() ==> #[trigger] c@[k] == old(c)@[k],
        decreases d@.len() - s,
    {
        if c[s] < d[s] {
            c.set(s, d[s]);
        }
        s += 1;
    }
}

proof fn lemma_join(
    us: Seq<UnitData>,
    xs: Seq<nat>,
    x: nat,
    c: Seq<usize>,
    d: Seq<usize>,
    e: Seq<usize>,
)
    requires
        clock_of(us, xs, c),
        clock_ok(us, x, d),
        c.len() == d.len(),
        e.len() == d.len(),
        forall|s: int|
            0 <= s < d.len() ==> #[trigger] e[s] == if c[s] < d[s] {
                d[s]
            } else {
                c[s]
            },
        forall|u: nat| u < us.len() ==> #[trigger] stream(us, u) < d.len(),
    ensures
        clock_of(us, xs.push(x), e),
{
    reveal(below);
    reveal(clock_of);
    reveal(clock_ok);
    reveal(ordered);
    reveal(path);
    let ys = xs.push(x);
    assert forall|u: nat| u < us.len() implies (#[trigger] below(us, u, ys) <==> u < e[stream(
        us,
        u,
    )]) by {
        assert(0 <= stream(us, u) < d.len());
        assert(below(us, u, ys) <==> below(us, u, xs) || upto(us, u, x)) by {
            if below(us, u, xs) {
                let i = choose|i: int| 0 <= i < xs.len() && #[trigger] upto(us, u, xs[i]);
                assert(ys[i] == xs[i]);
                assert(upto(us, u, ys[i]));
            }
            if upto(us, u, x) {
                assert(ys[xs.len() as int] == x);
                assert(upto(us, u, ys[xs.len() as int]));
            }
            if below(us, u, ys) {
                let i = choose|i: int| 0 <= i < ys.len() && #[trigger] upto(us, u, ys[i]);
                if i < xs.len() {
                    assert(upto(us, u, xs[i]));
                }
            }
        }
        assert(upto(us, u, x) <==> u < d[stream(us, u)]);
    }
}

/// A pushed list names what it named and the new item.
pub proof fn lemma_has_push(s: Seq<usize>, x: usize, t: int)
    ensures
        has(s, t) ==> has(s.push(x), t),
        t == x as int ==> has(s.push(x), t),
{
    reveal(has);
    if has(s, t) {
        let i = choose|i: int| 0 <= i < s.len() && #[trigger] s[i] == t;
        assert(s.push(x)[i] == s[i]);
    }
    assert(s.push(x)[s.len() as int] == x);
}

/// A list that grows keeps every unit below it.
proof fn lemma_below_push(us: Seq<UnitData>, x: nat, ys: Seq<nat>, w: nat)
    ensures
        below(us, x, ys) ==> below(us, x, ys.push(w)),
{
    reveal(below);
    if below(us, x, ys) {
        let k = choose|k: int| 0 <= k < ys.len() && #[trigger] upto(us, x, ys[k]);
        assert(ys.push(w)[k] == ys[k]);
    }
}

/// Every unit `v` waits for is below `xs` once each of its listed waits is.
proof fn lemma_waits_below(us: Seq<UnitData>, v: nat, xs: Seq<nat>)
    requires
        v < us.len(),
        forall|k: int|
            0 <= k < us[v as int].waits@.len() ==> below(
                us,
                #[trigger] us[v as int].waits@[k].0 as nat,
                xs,
            ),
    ensures
        forall|x: nat| #[trigger] waits_for(us, v, x) ==> below(us, x, xs),
{
    reveal(waits_for);
    assert forall|x: nat| #[trigger] waits_for(us, v, x) implies below(us, x, xs) by {
        let k = choose|k: int|
            0 <= k < us[v as int].waits@.len() && #[trigger] us[v as int].waits@[k].0 == x;
        assert(below(us, us[v as int].waits@[k].0 as nat, xs));
    }
}

/// One more item of `ts` names one more tile.
pub proof fn lemma_has_take_step(ts: Seq<usize>, i: int, k: int)
    requires
        0 <= i < ts.len(),
    ensures
        has(ts.take(i + 1), k) <==> (has(ts.take(i), k) || ts[i] == k),
{
    reveal(has);
    let (a, b) = (ts.take(i), ts.take(i + 1));
    if has(a, k) {
        let j = choose|j: int| 0 <= j < a.len() && #[trigger] a[j] == k;
        assert(b[j] == k);
    }
    if has(b, k) && ts[i] != k {
        let j = choose|j: int| 0 <= j < b.len() && #[trigger] b[j] == k;
        assert(j < i);
        assert(a[j] == k);
    }
    if ts[i] == k {
        assert(b[i] == k);
    }
}

#[verifier::opaque]
pub open spec fn clocks_ok(us: Seq<UnitData>, ns: nat, cs: Ragged<usize>) -> bool {
    forall|v: int|
        0 <= v < cs@.len() ==> (#[trigger] cs@[v]).len() == ns && clock_ok(us, v as nat, cs@[v])
}

/// `latest[s]` is one more than the last unit below `v` on stream `s`, or 0.
#[verifier::opaque]
pub open spec fn latest_ok(us: Seq<UnitData>, v: nat, latest: Seq<usize>) -> bool {
    &&& forall|u: nat| u < v ==> u < latest[#[trigger] stream(us, u)]
    &&& forall|s: int|
        0 <= s < latest.len() && #[trigger] latest[s] > 0 ==> latest[s] <= v && stream(
            us,
            (latest[s] - 1) as nat,
        ) == s
}

/// The clock of unit `v`, from the clocks of the units before it.
fn clock(
    us: &Vec<UnitData>,
    ns: usize,
    v: usize,
    cs: &Ragged<usize>,
    latest: &Vec<usize>,
    steps: &mut u64,
) -> (c: Vec<usize>)
    requires
        waits_back(us@),
        v < us@.len(),
        cs@.len() == v,
        clocks_ok(us@, ns as nat, *cs),
        latest@.len() == ns,
        latest_ok(us@, v as nat, latest@),
        forall|u: nat| u < us@.len() ==> #[trigger] stream(us@, u) < ns,
    ensures
        c@.len() == ns,
        clock_ok(us@, v as nat, c@),
{
    proof {
        reveal(below);
        reveal(clock_of);
        reveal(clock_ok);
        reveal(clocks_ok);
        reveal(coral_spec::execution::memory::in_box);
        reveal(latest_ok);
        reveal(coral_spec::execution::memory::sum_strides);
        reveal(coral_spec::execution::memory::sum_terms);
    }
    proof {
        reveal(ordered);
    }
    proof {
        reveal(path);
        reveal(waits_for);
        reveal(waits_back);
    }
    let mut c = zeros(ns);
    let ghost mut xs: Seq<nat> = Seq::empty();
    assert(clock_of(us@, xs, c@)) by {
        assert forall|u: nat| u < us@.len() implies (#[trigger] below(us@, u, xs) <==> u
            < c@[stream(us@, u)]) by {
            assert(0 <= stream(us@, u) < ns);
        }
    }
    assert(stream(us@, v as nat) < ns);
    let st = us[v].stream.0 as usize;
    *steps = add_steps(*steps, add_steps(1, ns as u64));
    if latest[st] > 0 {
        *steps = add_steps(*steps, ns as u64);
        let p = latest[st] - 1;
        let ghost c0 = c@;
        join(&mut c, cs.row(p));
        proof {
            lemma_join(us@, xs, p as nat, c0, cs@[p as int], c@);
            xs = xs.push(p as nat);
            assert(direct(us@, p as nat, v as nat));
            assert(xs[0] == p as nat);
        }
    }
    assert forall|x: nat| x < v && #[trigger] stream(us@, x) == stream(us@, v as nat) implies below(
        us@,
        x,
        xs,
    ) by {
        let p = (latest@[st as int] - 1) as nat;
        assert(xs[0] == p);
        if x != p {
            assert(direct(us@, x, p));
            assert(path(us@, x, p, 0));
        }
        assert(upto(us@, x, xs[0]));
    }
    let n = us[v].waits.len();
    let mut i: usize = 0;
    while i < n
        invariant
            waits_back(us@),
            v < us@.len(),
            cs@.len() == v,
            clocks_ok(us@, ns as nat, *cs),
            forall|u: nat| u < us@.len() ==> #[trigger] stream(us@, u) < ns,
            n == us@[v as int].waits@.len(),
            i <= n,
            c@.len() == ns,
            clock_of(us@, xs, c@),
            forall|k: int| 0 <= k < xs.len() ==> #[trigger] direct(us@, xs[k], v as nat),
            forall|x: nat|
                x < v && #[trigger] stream(us@, x) == stream(us@, v as nat) ==> below(us@, x, xs),
            forall|k: int|
                0 <= k < i ==> below(us@, #[trigger] us@[v as int].waits@[k].0 as nat, xs),
        decreases n - i,
    {
        proof {
            reveal(below);
            reveal(clock_of);
            reveal(clock_ok);
            reveal(clocks_ok);
            reveal(coral_spec::execution::memory::in_box);
            reveal(latest_ok);
            reveal(coral_spec::execution::memory::sum_strides);
            reveal(coral_spec::execution::memory::sum_terms);
        }
        *steps = add_steps(*steps, ns as u64);
        let w = us[v].waits[i].0 as usize;
        proof {
            reveal(waits_back);
        }
        assert(us@[v as int].waits@[i as int].0 < v);
        let ghost c0 = c@;
        let ghost ys = xs;
        join(&mut c, cs.row(w));
        proof {
            lemma_join(us@, xs, w as nat, c0, cs@[w as int], c@);
            xs = xs.push(w as nat);
            reveal(waits_for);
            assert(waits_for(us@, v as nat, w as nat));
            assert forall|k: int| 0 <= k < xs.len() implies #[trigger] direct(
                us@,
                xs[k],
                v as nat,
            ) by {
                if k < ys.len() {
                    assert(xs[k] == ys[k]);
                }
            }
            assert forall|x: nat| #[trigger] below(us@, x, ys) implies below(us@, x, xs) by {
                lemma_below_push(us@, x, ys, w as nat);
            }
            assert(xs[ys.len() as int] == w as nat);
            assert(upto(us@, w as nat, xs[ys.len() as int]));
        }
        i += 1;
    }
    let ghost c1 = c@;
    let total = us.len();
    assert(v < total);
    c.set(st, v + 1);
    proof {
        reveal(preds_ok);
        lemma_waits_below(us@, v as nat, xs);
        lemma_clock_step(us@, v as nat, xs, c1, c@);
    }
    c
}

/// The latest unit per stream after unit `v`.
proof fn lemma_latest(us: Seq<UnitData>, v: nat, a: Seq<usize>, b: Seq<usize>)
    requires
        v < us.len(),
        v + 1 <= usize::MAX,
        latest_ok(us, v, a),
        stream(us, v) < a.len(),
        b == a.update(stream(us, v), (v + 1) as usize),
        forall|u: nat| u < us.len() ==> #[trigger] stream(us, u) < a.len(),
    ensures
        latest_ok(us, v + 1, b),
{
    reveal(latest_ok);
    reveal(ordered);
    reveal(path);
}

/// **Every unit's clock**, in one pass (the pass `check_order_steps` makes): unit `u` is unit `v`
/// or ordered before it exactly when `u < clocks[v][stream of u]`.
pub fn unit_clocks(us: &Vec<UnitData>, ns: usize, steps: &mut u64) -> (cs: Ragged<usize>)
    requires
        waits_back(us@),
        forall|u: nat| u < us@.len() ==> #[trigger] stream(us@, u) < ns,
    ensures
        cs@.len() == us@.len(),
        clocks_ok(us@, ns as nat, cs),
{
    proof {
        reveal(clocks_ok);
        reveal(latest_ok);
        reveal(waits_back);
    }
    let mut latest = zeros(ns);
    let mut cs: Ragged<usize> = Ragged::new();
    let n = us.len();
    let mut v: usize = 0;
    while v < n
        invariant
            waits_back(us@),
            n == us@.len(),
            forall|u: nat| u < us@.len() ==> #[trigger] stream(us@, u) < ns,
            v <= n,
            cs@.len() == v,
            clocks_ok(us@, ns as nat, cs),
            latest@.len() == ns,
            latest_ok(us@, v as nat, latest@),
        decreases n - v,
    {
        proof {
            reveal(clocks_ok);
            reveal(latest_ok);
            reveal(waits_back);
        }
        let c = clock(us, ns, v, &cs, &latest, steps);
        assert(stream(us@, v as nat) < ns);
        let st = us[v].stream.0 as usize;
        let ghost l0 = latest@;
        latest.set(st, v + 1);
        proof {
            lemma_latest(us@, v as nat, l0, latest@);
        }
        cs.push_row(c.as_slice());
        v += 1;
    }
    cs
}

// ---------------------------------------------------------------- The check
/// `m[t][s]` is one more than the last unit below `v` on stream `s` that uses tile `t` as `f` says,
/// or 0.
#[verifier::opaque]
pub open spec fn marks_ok(
    us: Seq<UnitData>,
    f: spec_fn(int, int) -> bool,
    v: int,
    ns: nat,
    m: NestedLists<usize>,
) -> bool {
    &&& forall|t: int| 0 <= t < m@.len() ==> (#[trigger] m@[t]).len() == ns
    &&& forall|u: int, t: int|
        0 <= u < v && 0 <= t < m@.len() && #[trigger] f(u, t) ==> u < m@[t][stream(us, u as nat)]
    &&& forall|t: int, s: int|
        0 <= t < m@.len() && 0 <= s < ns && #[trigger] m@[t][s] > 0 ==> m@[t][s] <= v && stream(
            us,
            (m@[t][s] - 1) as nat,
        ) == s && f(m@[t][s] - 1, t)
}

/// Every mark is covered by the clock.
fn covered(m: &[usize], c: &Vec<usize>) -> (ok: bool)
    requires
        m@.len() == c@.len(),
    ensures
        ok == forall|s: int| 0 <= s < m@.len() ==> #[trigger] m@[s] <= c@[s],
{
    let mut s: usize = 0;
    while s < m.len()
        invariant
            s <= m@.len(),
            m@.len() == c@.len(),
            forall|k: int| 0 <= k < s ==> #[trigger] m@[k] <= c@[k],
        decreases m@.len() - s,
    {
        if m[s] > c[s] {
            assert(!(m@[s as int] <= c@[s as int]));
            return false;
        }
        s += 1;
    }
    true
}

/// The clock of `v` covers tile `t`'s marks exactly when every earlier unit marked there is ordered
/// before `v`.
proof fn lemma_covered(
    us: Seq<UnitData>,
    f: spec_fn(int, int) -> bool,
    v: int,
    ns: nat,
    m: NestedLists<usize>,
    c: Seq<usize>,
    t: int,
)
    requires
        marks_ok(us, f, v, ns, m),
        0 <= t < m@.len(),
        0 <= v < us.len(),
        c.len() == ns,
        clock_ok(us, v as nat, c),
        forall|u: nat| u < us.len() ==> #[trigger] stream(us, u) < ns,
    ensures
        (forall|s: int| 0 <= s < ns ==> #[trigger] m@[t][s] <= c[s]) <==> (forall|u: int|
            0 <= u < v && #[trigger] f(u, t) ==> ordered(us, u as nat, v as nat)),
{
    reveal(clock_ok);
    reveal(marks_ok);
    reveal(path);
    reveal(ordered);
    if forall|s: int| 0 <= s < ns ==> #[trigger] m@[t][s] <= c[s] {
        assert forall|u: int| 0 <= u < v && #[trigger] f(u, t) implies ordered(
            us,
            u as nat,
            v as nat,
        ) by {
            let s = stream(us, u as nat);
            assert(m@[t][s] <= c[s]);
            assert(upto(us, u as nat, v as nat));
        }
    }
    if forall|u: int| 0 <= u < v && #[trigger] f(u, t) ==> ordered(us, u as nat, v as nat) {
        assert forall|s: int| 0 <= s < ns implies #[trigger] m@[t][s] <= c[s] by {
            if m@[t][s] > 0 {
                let u = m@[t][s] - 1;
                assert(f(u, t));
                assert(upto(us, u as nat, v as nat));
            }
        }
    }
}

/// Every tile listed in `ts` has its marks covered by the clock.
pub fn all_covered(ts: &Vec<usize>, m: &NestedLists<usize>, c: &Vec<usize>, steps: &mut u64) -> (ok:
    bool)
    requires
        forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < m@.len(),
        forall|t: int| 0 <= t < m@.len() ==> (#[trigger] m@[t]).len() == c@.len(),
    ensures
        ok == forall|i: int, s: int|
            0 <= i < ts@.len() && 0 <= s < c@.len() ==> #[trigger] m@[ts@[i] as int][s] <= c@[s],
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            forall|k: int| 0 <= k < ts@.len() ==> #[trigger] ts@[k] < m@.len(),
            forall|t: int| 0 <= t < m@.len() ==> (#[trigger] m@[t]).len() == c@.len(),
            forall|k: int, s: int|
                0 <= k < i && 0 <= s < c@.len() ==> #[trigger] m@[ts@[k] as int][s] <= c@[s],
        decreases ts@.len() - i,
    {
        *steps = add_steps(*steps, c.len() as u64);
        assert(ts@[i as int] < m@.len());
        let marks = match m.list(ts[i]) {
            Some(r) => r,
            None => {
                return false;
            },
        };
        if !covered(marks, c) {
            return false;
        }
        i += 1;
    }
    true
}

/// Mark unit `v` (stream `st`) at every tile of `ts`.
pub fn mark(
    ts: &Vec<usize>,
    m: &mut NestedLists<usize>,
    st: usize,
    v: usize,
    steps: &mut u64,
    Ghost(ns): Ghost<nat>,
)
    requires
        v < usize::MAX,
        st < ns,
        forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < old(m)@.len(),
        forall|t: int| 0 <= t < old(m)@.len() ==> (#[trigger] old(m)@[t]).len() == ns,
    ensures
        final(m)@.len() == old(m)@.len(),
        forall|t: int|
            0 <= t < old(m)@.len() ==> (#[trigger] final(m)@[t]) == if has(ts@, t) {
                old(m)@[t].update(st as int, (v + 1) as usize)
            } else {
                old(m)@[t]
            },
{
    proof {
        reveal(has);
    }
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            v < usize::MAX,
            st < ns,
            i <= ts@.len(),
            m@.len() == old(m)@.len(),
            forall|k: int| 0 <= k < ts@.len() ==> #[trigger] ts@[k] < m@.len(),
            forall|t: int| 0 <= t < old(m)@.len() ==> (#[trigger] old(m)@[t]).len() == ns,
            forall|t: int|
                0 <= t < m@.len() ==> (#[trigger] m@[t]) == if has(ts@.take(i as int), t) {
                    old(m)@[t].update(st as int, (v + 1) as usize)
                } else {
                    old(m)@[t]
                },
        decreases ts@.len() - i,
    {
        proof {
            reveal(has);
        }
        *steps = add_steps(*steps, 1);
        let t = ts[i];
        assert(ts@[i as int] < m@.len());
        let ghost m0 = m@;
        assert(m0[t as int].len() == ns);
        let _was = m.replace(t, st, v + 1);
        proof {
            let (a, b) = (ts@.take(i as int), ts@.take(i + 1));
            assert forall|k: int| 0 <= k < m@.len() implies (#[trigger] m@[k]) == if has(b, k) {
                old(m)@[k].update(st as int, (v + 1) as usize)
            } else {
                old(m)@[k]
            } by {
                assert(old(m)@[k].len() == ns);
                lemma_has_take_step(ts@, i as int, k);
                if k == t {
                    assert(b[i as int] == k);
                    assert(m@[k] =~= old(m)@[k].update(st as int, (v + 1) as usize));
                }
            }
        }
        i += 1;
    }
    assert(ts@.take(i as int) =~= ts@);
}

/// Empty marks: per tile, a zero clock of `ns` streams.
pub fn zero_marks(nt: usize, ns: usize, steps: &mut u64) -> (m: NestedLists<usize>)
    ensures
        m@.len() == nt,
        forall|t: int| 0 <= t < nt ==> (#[trigger] m@[t]).len() == ns,
        forall|t: int, s: int| 0 <= t < nt && 0 <= s < ns ==> #[trigger] m@[t][s] == 0,
{
    let mut m: NestedLists<usize> = NestedLists::with_lists(nt);
    let mut t: usize = 0;
    while t < nt
        invariant
            t <= nt,
            m@.len() == nt,
            forall|k: int| 0 <= k < t ==> (#[trigger] m@[k]).len() == ns,
            forall|k: int, s: int| 0 <= k < t && 0 <= s < ns ==> #[trigger] m@[k][s] == 0,
        decreases nt - t,
    {
        *steps = add_steps(*steps, ns as u64);
        let _empty = m.swap_list(t, zeros(ns));
        t += 1;
    }
    m
}

/// Marks after unit `v` is added.
pub proof fn lemma_mark(
    us: Seq<UnitData>,
    f: spec_fn(int, int) -> bool,
    v: int,
    ns: nat,
    m: NestedLists<usize>,
    n: NestedLists<usize>,
)
    requires
        marks_ok(us, f, v, ns, m),
        0 <= v < us.len(),
        v + 1 <= usize::MAX,
        0 <= stream(us, v as nat) < ns,
        n@.len() == m@.len(),
        forall|u: nat| u < us.len() ==> #[trigger] stream(us, u) < ns,
        forall|t: int|
            0 <= t < m@.len() ==> (#[trigger] n@[t]) == if f(v, t) {
                m@[t].update(stream(us, v as nat), (v + 1) as usize)
            } else {
                m@[t]
            },
    ensures
        marks_ok(us, f, v + 1, ns, n),
{
    reveal(marks_ok);
    reveal(ordered);
    reveal(path);
    let st = stream(us, v as nat);
    assert forall|t: int| 0 <= t < n@.len() implies (#[trigger] n@[t]).len() == ns by {
        assert(m@[t].len() == ns);
    }
    assert forall|u: int, t: int|
        0 <= u < v + 1 && 0 <= t < n@.len() && #[trigger] f(u, t) implies u < n@[t][stream(
        us,
        u as nat,
    )] by {
        assert(m@[t].len() == ns);
        assert(0 <= stream(us, u as nat) < ns);
        assert(n@[t].len() == ns);
    }
    assert forall|t: int, s: int|
        0 <= t < n@.len() && 0 <= s < ns && #[trigger] n@[t][s] > 0 implies n@[t][s] <= v + 1
        && stream(us, (n@[t][s] - 1) as nat) == s && f(n@[t][s] - 1, t) by {
        assert(m@[t].len() == ns);
        assert(n@[t].len() == ns);
        if !(f(v, t) && s == st) {
            assert(n@[t][s] == m@[t][s]);
        }
    }
}

/// Unit `v`'s two table checks say exactly that `v` is ordered after every earlier unit it clashes
/// with.
proof fn lemma_unit(
    us: Seq<UnitData>,
    a: Seq<Access>,
    v: int,
    ns: nat,
    w: NestedLists<usize>,
    x: NestedLists<usize>,
    c: Seq<usize>,
)
    requires
        0 <= v < us.len(),
        marks_ok(us, |u: int, t: int| writes(a, u, t), v, ns, w),
        marks_ok(us, |u: int, t: int| touches(a, u, t), v, ns, x),
        w@.len() == x@.len(),
        c.len() == ns,
        clock_ok(us, v as nat, c),
        forall|u: nat| u < us.len() ==> #[trigger] stream(us, u) < ns,
        forall|i: int| 0 <= i < a[v].reads@.len() ==> #[trigger] a[v].reads@[i] < w@.len(),
        forall|i: int| 0 <= i < a[v].writes@.len() ==> #[trigger] a[v].writes@[i] < w@.len(),
    ensures
        unit_ok(us, a, v) <==> {
            &&& forall|i: int, s: int|
                0 <= i < a[v].reads@.len() && 0 <= s < ns
                    ==> #[trigger] w@[a[v].reads@[i] as int][s] <= c[s]
            &&& forall|i: int, s: int|
                0 <= i < a[v].writes@.len() && 0 <= s < ns
                    ==> #[trigger] x@[a[v].writes@[i] as int][s] <= c[s]
        },
{
    reveal(clock_ok);
    reveal(has);
    reveal(marks_ok);
    reveal(unit_ok);
    reveal(path);
    reveal(ordered);
    let fw = |u: int, t: int| writes(a, u, t);
    let fx = |u: int, t: int| touches(a, u, t);
    let (rs, ws) = (a[v].reads@, a[v].writes@);
    let left = forall|i: int, s: int|
        0 <= i < rs.len() && 0 <= s < ns ==> #[trigger] w@[rs[i] as int][s] <= c[s];
    let right = forall|i: int, s: int|
        0 <= i < ws.len() && 0 <= s < ns ==> #[trigger] x@[ws[i] as int][s] <= c[s];
    if left && right {
        assert forall|u: int, t: int| 0 <= u < v && #[trigger] clash(a, u, v, t) implies ordered(
            us,
            u as nat,
            v as nat,
        ) by {
            if has(ws, t) {
                let i = choose|i: int| 0 <= i < ws.len() && #[trigger] ws[i] == t;
                lemma_covered(us, fx, v, ns, x, c, t);
                assert forall|s: int| 0 <= s < ns implies #[trigger] x@[t][s] <= c[s] by {
                    assert(x@[ws[i] as int][s] <= c[s]);
                }
                assert(fx(u, t));
            } else {
                let i = choose|i: int| 0 <= i < rs.len() && #[trigger] rs[i] == t;
                lemma_covered(us, fw, v, ns, w, c, t);
                assert forall|s: int| 0 <= s < ns implies #[trigger] w@[t][s] <= c[s] by {
                    assert(w@[rs[i] as int][s] <= c[s]);
                }
                assert(fw(u, t));
            }
        }
    }
    if unit_ok(us, a, v) {
        assert forall|i: int, s: int|
            0 <= i < rs.len() && 0 <= s < ns implies #[trigger] w@[rs[i] as int][s] <= c[s] by {
            let t = rs[i] as int;
            lemma_covered(us, fw, v, ns, w, c, t);
            assert(has(rs, t));
            assert forall|u: int| 0 <= u < v && #[trigger] fw(u, t) implies ordered(
                us,
                u as nat,
                v as nat,
            ) by {
                assert(clash(a, u, v, t));
            }
        }
        assert forall|i: int, s: int|
            0 <= i < ws.len() && 0 <= s < ns implies #[trigger] x@[ws[i] as int][s] <= c[s] by {
            let t = ws[i] as int;
            lemma_covered(us, fx, v, ns, x, c, t);
            assert(has(ws, t));
            assert forall|u: int| 0 <= u < v && #[trigger] fx(u, t) implies ordered(
                us,
                u as nat,
                v as nat,
            ) by {
                assert(clash(a, u, v, t));
            }
        }
    }
}

/// Mark unit `v` in both tables: `w` at the tiles it writes, `x` at the tiles it touches.
fn add_unit(
    us: &Vec<UnitData>,
    a: &Vec<Access>,
    v: usize,
    ns: usize,
    w: &mut NestedLists<usize>,
    x: &mut NestedLists<usize>,
    steps: &mut u64,
)
    requires
        v < us@.len(),
        a@.len() == us@.len(),
        forall|u: nat| u < us@.len() ==> #[trigger] stream(us@, u) < ns,
        old(w)@.len() == old(x)@.len(),
        marks_ok(us@, |u: int, t: int| writes(a@, u, t), v as int, ns as nat, *old(w)),
        marks_ok(us@, |u: int, t: int| touches(a@, u, t), v as int, ns as nat, *old(x)),
        forall|i: int|
            0 <= i < a@[v as int].reads@.len() ==> #[trigger] a@[v as int].reads@[i] < old(
                w,
            )@.len(),
        forall|i: int|
            0 <= i < a@[v as int].writes@.len() ==> #[trigger] a@[v as int].writes@[i] < old(
                w,
            )@.len(),
    ensures
        final(w)@.len() == old(w)@.len(),
        final(x)@.len() == old(x)@.len(),
        marks_ok(us@, |u: int, t: int| writes(a@, u, t), v + 1, ns as nat, *final(w)),
        marks_ok(us@, |u: int, t: int| touches(a@, u, t), v + 1, ns as nat, *final(x)),
{
    proof {
        reveal(marks_ok);
    }
    let ghost fw = |u: int, t: int| writes(a@, u, t);
    let ghost fx = |u: int, t: int| touches(a@, u, t);
    let ghost (w0, x0) = (*w, *x);
    let total = us.len();
    assert(v < total);
    assert(stream(us@, v as nat) < ns);
    let st = us[v].stream.0 as usize;
    mark(&a[v].writes, w, st, v, steps, Ghost(ns as nat));
    mark(&a[v].reads, x, st, v, steps, Ghost(ns as nat));
    let ghost x1 = x@;
    mark(&a[v].writes, x, st, v, steps, Ghost(ns as nat));
    proof {
        assert forall|t: int| 0 <= t < x0@.len() implies (#[trigger] x@[t]) == if fx(v as int, t) {
            x0@[t].update(st as int, (v + 1) as usize)
        } else {
            x0@[t]
        } by {
            assert(x1[t].len() == ns);
            assert(x@[t] =~= if fx(v as int, t) {
                x0@[t].update(st as int, (v + 1) as usize)
            } else {
                x0@[t]
            });
        }
        lemma_mark(us@, fw, v as int, ns as nat, w0, *w);
        lemma_mark(us@, fx, v as int, ns as nat, x0, *x);
    }
}

/// The first tile of `ts` whose marks the clock `c` does not cover, and the earlier unit marked
/// there (a mark is the unit number plus one). Only for the refusal's values: it is called after
/// `all_covered` returned false.
fn find_clash(ts: &Vec<usize>, m: &NestedLists<usize>, c: &Vec<usize>) -> (r: Option<
    (usize, usize),
>) {
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
        decreases ts@.len() - i,
    {
        let t = ts[i];
        if let Some(marks) = m.list(t) {
            let mut s: usize = 0;
            while s < marks.len() && s < c.len()
                invariant
                    s <= marks@.len(),
                decreases marks@.len() - s,
            {
                if marks[s] > c[s] {
                    return Some((t, marks[s] - 1));
                }
                s += 1;
            }
        }
        i += 1;
    }
    None
}

/// **Every two clashing units are ordered**, decided exactly in one pass (module doc). `ns`
/// streams, `nt` tiles. With it the number of table entries visited, saturating, and the first
/// clash.
pub fn check_order_steps(us: &Vec<UnitData>, a: &Vec<Access>, ns: usize, nt: usize) -> (r: (
    bool,
    u64,
    Option<Clash>,
))
    requires
        waits_back(us@),
        a@.len() == us@.len(),
        forall|u: nat| u < us@.len() ==> #[trigger] stream(us@, u) < ns,
        forall|v: int, i: int|
            0 <= v < a@.len() && 0 <= i < a@[v].reads@.len() ==> #[trigger] a@[v].reads@[i] < nt,
        forall|v: int, i: int|
            0 <= v < a@.len() && 0 <= i < a@[v].writes@.len() ==> #[trigger] a@[v].writes@[i] < nt,
    ensures
        r.0 == clashes_ordered(us@, a@),
{
    proof {
        reveal(clashes_ordered);
        reveal(clocks_ok);
        reveal(latest_ok);
        reveal(marks_ok);
        reveal(unit_ok);
        reveal(waits_back);
    }
    let ghost fw = |u: int, t: int| writes(a@, u, t);
    let ghost fx = |u: int, t: int| touches(a@, u, t);
    let mut steps: u64 = 0;
    let mut w = zero_marks(nt, ns, &mut steps);
    let mut x = zero_marks(nt, ns, &mut steps);
    let mut latest = zeros(ns);
    let mut cs: Ragged<usize> = Ragged::new();
    let n = us.len();
    let mut v: usize = 0;
    while v < n
        invariant
            fw == |u: int, t: int| writes(a@, u, t),
            fx == |u: int, t: int| touches(a@, u, t),
            waits_back(us@),
            n == us@.len(),
            a@.len() == us@.len(),
            forall|u: nat| u < us@.len() ==> #[trigger] stream(us@, u) < ns,
            forall|v: int, i: int|
                0 <= v < a@.len() && 0 <= i < a@[v].reads@.len() ==> #[trigger] a@[v].reads@[i]
                    < nt,
            forall|v: int, i: int|
                0 <= v < a@.len() && 0 <= i < a@[v].writes@.len() ==> #[trigger] a@[v].writes@[i]
                    < nt,
            v <= n,
            cs@.len() == v,
            clocks_ok(us@, ns as nat, cs),
            latest@.len() == ns,
            latest_ok(us@, v as nat, latest@),
            w@.len() == nt,
            x@.len() == nt,
            marks_ok(us@, fw, v as int, ns as nat, w),
            marks_ok(us@, fx, v as int, ns as nat, x),
            forall|k: int| 0 <= k < v ==> #[trigger] unit_ok(us@, a@, k),
        decreases n - v,
    {
        proof {
            reveal(clashes_ordered);
            reveal(clocks_ok);
            reveal(latest_ok);
            reveal(marks_ok);
            reveal(unit_ok);
            reveal(waits_back);
        }
        let c = clock(us, ns, v, &cs, &latest, &mut steps);
        proof {
            lemma_unit(us@, a@, v as int, ns as nat, w, x, c@);
        }
        let marks = &x;
        if !all_covered(&a[v].reads, &w, &c, &mut steps) || !all_covered(
            &a[v].writes,
            marks,
            &c,
            &mut steps,
        ) {
            assert(!unit_ok(us@, a@, v as int));
            let at = match find_clash(&a[v].reads, &w, &c) {
                Some(x) => Some(x),
                None => find_clash(&a[v].writes, marks, &c),
            };
            #[allow(clippy::manual_map, reason = "Verus reads the explicit match")]
            let clash = match at {
                Some((tile, earlier)) => Some(Clash { later: v, earlier, tile }),
                None => None,
            };
            return (false, steps, clash);
        }
        assert(stream(us@, v as nat) < ns);
        let st = us[v].stream.0 as usize;
        add_unit(us, a, v, ns, &mut w, &mut x, &mut steps);
        latest.set(st, v + 1);
        cs.push_row(c.as_slice());
        v += 1;
    }
    (true, steps, None)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn lin() -> LinearData {
        LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        }
    }

    fn aff() -> AffineData {
        AffineData {
            linear: lin(),
            words: vec![],
        }
    }

    /// A unit as (stream, waits, reads, writes).
    type UnitCase<'a> = (u64, &'a [u64], &'a [usize], &'a [usize]);

    fn run(plan: &[UnitCase]) -> bool {
        let us: Vec<UnitData> = plan
            .iter()
            .map(|p| UnitData {
                contract: ContractIx(0),
                binding: BindingData {
                    body_nodes: vec![],
                    item_group: aff(),
                    item_index: aff(),
                    inputs: vec![],
                    outputs: vec![],
                },
                stream: StreamIx(p.0),
                waits: p.1.iter().map(|w| UnitIx(*w)).collect(),
                int_srcs: vec![],
            })
            .collect();
        let a: Vec<Access> = plan
            .iter()
            .map(|p| Access {
                reads: p.2.to_vec(),
                writes: p.3.to_vec(),
            })
            .collect();
        check_order_steps(&us, &a, 3, 4).0
    }

    #[test]
    fn ordered_plans_pass() {
        // One stream; two streams joined by a wait; two hops through a third stream; two readers
        // unordered.
        assert!(run(&[(0, &[], &[], &[0]), (0, &[], &[0], &[1])]));
        assert!(run(&[(0, &[], &[], &[0]), (1, &[0], &[0], &[])]));
        assert!(run(&[
            (0, &[], &[], &[0]),
            (2, &[0], &[], &[]),
            (1, &[1], &[0], &[0])
        ]));
        assert!(run(&[(0, &[], &[0], &[]), (1, &[], &[0], &[])]));
        // A wait on a later unit of the writer's stream covers the writer.
        assert!(run(&[
            (0, &[], &[], &[0]),
            (0, &[], &[], &[1]),
            (1, &[1], &[0], &[])
        ]));
    }

    #[test]
    fn unordered_clashes_are_refused() {
        // Write-write, write-read, read-write, and a wait on an earlier unit than the writer.
        assert!(!run(&[(0, &[], &[], &[0]), (1, &[], &[], &[0])]));
        assert!(!run(&[(0, &[], &[], &[0]), (1, &[], &[0], &[])]));
        assert!(!run(&[(0, &[], &[0], &[]), (1, &[], &[], &[0])]));
        assert!(!run(&[
            (0, &[], &[], &[1]),
            (0, &[], &[], &[0]),
            (1, &[0], &[0], &[])
        ]));
    }
    /// `n` units round-robin on four streams, each waiting for the unit before it on the next
    /// stream, each writing its own tile and reading the one before: ordered, and the steps the
    /// check counts.
    fn chain_steps(n: usize) -> (bool, u64) {
        let us: Vec<UnitData> = (0..n)
            .map(|v| UnitData {
                contract: ContractIx(0),
                binding: BindingData {
                    body_nodes: vec![],
                    item_group: aff(),
                    item_index: aff(),
                    inputs: vec![],
                    outputs: vec![],
                },
                stream: StreamIx((v % 4) as u64),
                waits: if v == 0 {
                    vec![]
                } else {
                    vec![UnitIx((v - 1) as u64)]
                },
                int_srcs: vec![],
            })
            .collect();
        let a: Vec<Access> = (0..n)
            .map(|v| Access {
                reads: if v == 0 { vec![] } else { vec![v - 1] },
                writes: vec![v],
            })
            .collect();
        let (ok, s, _clash) = check_order_steps(&us, &a, 4, n);
        (ok, s)
    }

    #[test]
    fn steps_grow_with_the_plan() {
        let (ok1, s1) = chain_steps(1000);
        let (ok2, s2) = chain_steps(2000);
        let (ok4, s4) = chain_steps(4000);
        assert!(ok1 && ok2 && ok4);
        // Linear: doubling the plan at most doubles the steps (plus a constant), never squares
        // them.
        assert!(
            s2 <= 2 * s1 + 64 && s4 <= 2 * s2 + 64,
            "steps {s1} {s2} {s4}"
        );
        assert!(s1 >= 1000, "every unit is visited: {s1}");
    }
}
