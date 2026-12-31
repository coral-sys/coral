//! Events inside one kernel: every two events of a contract that touch one tile, one of them
//! writing it, are ordered by a declared predecessor (`AtomicEvent::preds`, read directly as the
//! core's `plan_hb` does). The predecessors must point back and be closed (`preds_closed`, the
//! contract half of `plans_closed`), so the transitive order the check computes is the direct one.
//!
//! The same exact check as between units (`order`): each event is handed over as a unit on a stream
//! of its own that waits for its predecessors, so nothing but `preds` orders it.
//!
//! The lists use the plan's tile numbers, and the check keeps a table per tile, so the tiles are
//! first renumbered within the kernel (`renum`). The cost is then (tiles the kernel names) x (its
//! events), whatever the plan's size.
#![allow(
    clippy::question_mark,
    reason = "Verus reads the explicit match; `?` has no specification for Option here"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_graph_ir::steps::add_steps;
use crate::order::*;
use crate::renum::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;

verus! {

/// Event `j` lists event `i` as a predecessor.
#[verifier::opaque]
pub open spec fn lists_predecessor(es: Seq<EventData>, i: nat, j: nat) -> bool {
    j < es.len() && exists|k: int|
        0 <= k < es[j as int].preds@.len() && #[trigger] es[j as int].preds@[k] == i
}

/// A chain of `n + 1` predecessor steps leads from `i` to `j`.
#[verifier::opaque]
pub open spec fn ev_path(es: Seq<EventData>, i: nat, j: nat, n: nat) -> bool
    decreases n,
{
    if n == 0 {
        lists_predecessor(es, i, j)
    } else {
        exists|x: nat| #[trigger] lists_predecessor(es, i, x) && ev_path(es, x, j, (n - 1) as nat)
    }
}

/// Event `i` happens before event `j`.
#[verifier::opaque]
pub open spec fn ev_before(es: Seq<EventData>, i: nat, j: nat) -> bool {
    exists|n: nat| #[trigger] ev_path(es, i, j, n)
}

/// Predecessors are earlier events.
#[verifier::opaque]
pub open spec fn preds_back(es: Seq<EventData>) -> bool {
    forall|j: int, k: int|
        0 <= j < es.len() && 0 <= k < es[j].preds@.len() ==> #[trigger] es[j].preds@[k] < j
}

/// Every two events that clash are ordered by a direct predecessor. `a[j]` lists the tiles event
/// `j` reads and writes.
#[verifier::opaque]
pub open spec fn events_ordered(es: Seq<EventData>, a: Seq<Access>) -> bool {
    forall|i: int, j: int, t: int|
        0 <= i < j < es.len() && #[trigger] clash(a, i, j, t) ==> lists_predecessor(
            es,
            i as nat,
            j as nat,
        )
}

/// Every two events that clash are ordered by a chain of predecessors.
#[verifier::opaque]
pub open spec fn events_ordered_hb(es: Seq<EventData>, a: Seq<Access>) -> bool {
    forall|i: int, j: int, t: int|
        0 <= i < j < es.len() && #[trigger] clash(a, i, j, t) ==> ev_before(es, i as nat, j as nat)
}

/// A predecessor's predecessors are predecessors (the contract half of the core's `plans_closed`).
#[verifier::opaque]
pub open spec fn preds_closed(es: Seq<EventData>) -> bool {
    forall|j: int, p: int, p2: int|
        0 <= j < es.len() && 0 <= p < es[j].preds@.len() && es[j].preds@[p] < es.len() && 0 <= p2
            < es[es[j].preds@[p] as int].preds@.len() ==> es[j].preds@.contains(
            #[trigger] es[es[j].preds@[p] as int].preds@[p2],
        )
}

/// With predecessors back and closed, a chain of them is one direct predecessor.
proof fn lemma_path_direct(es: Seq<EventData>, i: nat, j: nat, n: nat)
    requires
        preds_back(es),
        preds_closed(es),
        ev_path(es, i, j, n),
    ensures
        lists_predecessor(es, i, j),
    decreases n,
{
    reveal(ev_path);
    reveal(lists_predecessor);
    reveal(preds_back);
    reveal(preds_closed);
    if n > 0 {
        assert forall|x: nat| #[trigger]
            lists_predecessor(es, i, x) && ev_path(
                es,
                x,
                j,
                (n - 1) as nat,
            ) implies lists_predecessor(es, i, j) by {
            lemma_path_direct(es, x, j, (n - 1) as nat);
            let k = choose|k: int|
                0 <= k < es[j as int].preds@.len() && #[trigger] es[j as int].preds@[k] == x;
            let k2 = choose|k2: int|
                0 <= k2 < es[x as int].preds@.len() && #[trigger] es[x as int].preds@[k2] == i;
            assert(es[j as int].preds@[k] < j);
            assert(es[j as int].preds@.contains(es[es[j as int].preds@[k] as int].preds@[k2]));
        }
    }
}

/// With predecessors back and closed, the direct and the transitive order agree on clashes.
proof fn lemma_ordered_direct(es: Seq<EventData>, a: Seq<Access>)
    requires
        preds_back(es),
        preds_closed(es),
    ensures
        events_ordered(es, a) == events_ordered_hb(es, a),
{
    reveal(ev_before);
    reveal(ev_path);
    reveal(lists_predecessor);
    reveal(events_ordered);
    reveal(events_ordered_hb);
    reveal(preds_back);
    reveal(preds_closed);
    if events_ordered(es, a) {
        assert forall|i: int, j: int, t: int|
            0 <= i < j < es.len() && #[trigger] clash(a, i, j, t) implies ev_before(
            es,
            i as nat,
            j as nat,
        ) by {
            assert(ev_path(es, i as nat, j as nat, 0));
        }
    }
    if events_ordered_hb(es, a) {
        assert forall|i: int, j: int, t: int|
            0 <= i < j < es.len() && #[trigger] clash(a, i, j, t) implies lists_predecessor(
            es,
            i as nat,
            j as nat,
        ) by {
            assert forall|n: nat| #[trigger]
                ev_path(es, i as nat, j as nat, n) implies lists_predecessor(
                es,
                i as nat,
                j as nat,
            ) by {
                lemma_path_direct(es, i as nat, j as nat, n);
            }
        }
    }
}

/// `x` is in `ps`.
fn has_pred(ps: &Vec<u64>, x: u64, steps: &mut u64) -> (r: bool)
    ensures
        r == ps@.contains(x),
{
    let mut k: usize = 0;
    while k < ps.len()
        invariant
            k <= ps@.len(),
            forall|i: int| 0 <= i < k ==> ps@[i] != x,
        decreases ps@.len() - k,
    {
        *steps = add_steps(*steps, 1);
        if ps[k] == x {
            assert(ps@[k as int] == x);
            return true;
        }
        k += 1;
    }
    false
}

/// **Every event's predecessors are earlier events**, computed.
pub fn check_predecessors_earlier(es: &Vec<EventData>, steps: &mut u64) -> (ok: bool)
    ensures
        ok == preds_back(es@),
{
    proof {
        reveal(preds_back);
        reveal(preds_closed);
    }
    let n = es.len();
    let mut j: usize = 0;
    while j < n
        invariant
            n == es@.len(),
            j <= n,
            forall|jj: int, k: int|
                0 <= jj < j && 0 <= k < es@[jj].preds@.len() ==> #[trigger] es@[jj].preds@[k] < jj,
        decreases n - j,
    {
        proof {
            reveal(preds_back);
            reveal(preds_closed);
        }
        let mut k: usize = 0;
        while k < es[j].preds.len()
            invariant
                n == es@.len(),
                j < n,
                k <= es@[j as int].preds@.len(),
                forall|jj: int, k2: int|
                    0 <= jj < j && 0 <= k2 < es@[jj].preds@.len() ==> #[trigger] es@[jj].preds@[k2]
                        < jj,
                forall|k2: int| 0 <= k2 < k ==> #[trigger] es@[j as int].preds@[k2] < j,
            decreases es@[j as int].preds@.len() - k,
        {
            proof {
                reveal(preds_back);
                reveal(preds_closed);
            }
            *steps = add_steps(*steps, 1);
            let back = es[j].preds[k] >= j as u64;
            if back {
                assert(es@[j as int].preds@[k as int] >= j);
                return false;
            }
            k += 1;
        }
        j += 1;
    }
    assert(preds_back(es@));
    true
}

/// **A predecessor's predecessors are listed**, computed, for events whose predecessors are
/// earlier.
pub fn check_predecessors_closed(es: &Vec<EventData>, steps: &mut u64) -> (ok: bool)
    requires
        preds_back(es@),
    ensures
        ok == preds_closed(es@),
{
    proof {
        reveal(preds_back);
        reveal(preds_closed);
    }
    let n = es.len();
    let mut j: usize = 0;
    while j < n
        invariant
            n == es@.len(),
            j <= n,
            preds_back(es@),
            forall|jj: int, p: int, p2: int|
                0 <= jj < j && 0 <= p < es@[jj].preds@.len() && es@[jj].preds@[p] < n && 0 <= p2
                    < es@[es@[jj].preds@[p] as int].preds@.len() ==> es@[jj].preds@.contains(
                    #[trigger] es@[es@[jj].preds@[p] as int].preds@[p2],
                ),
        decreases n - j,
    {
        proof {
            reveal(preds_back);
            reveal(preds_closed);
        }
        let mut p: usize = 0;
        while p < es[j].preds.len()
            invariant
                n == es@.len(),
                j < n,
                preds_back(es@),
                p <= es@[j as int].preds@.len(),
                forall|jj: int, p1: int, p2: int|
                    0 <= jj < j && 0 <= p1 < es@[jj].preds@.len() && es@[jj].preds@[p1] < n && 0
                        <= p2 < es@[es@[jj].preds@[p1] as int].preds@.len()
                        ==> es@[jj].preds@.contains(
                        #[trigger] es@[es@[jj].preds@[p1] as int].preds@[p2],
                    ),
                forall|p1: int, p2: int|
                    0 <= p1 < p && 0 <= p2 < es@[es@[j as int].preds@[p1] as int].preds@.len()
                        ==> es@[j as int].preds@.contains(
                        #[trigger] es@[es@[j as int].preds@[p1] as int].preds@[p2],
                    ),
            decreases es@[j as int].preds@.len() - p,
        {
            proof {
                reveal(preds_back);
                reveal(preds_closed);
            }
            let x = es[j].preds[p] as usize;
            assert(x < j);
            let mut p2: usize = 0;
            while p2 < es[x].preds.len()
                invariant
                    n == es@.len(),
                    j < n,
                    x < j,
                    x == es@[j as int].preds@[p as int],
                    p < es@[j as int].preds@.len(),
                    p2 <= es@[x as int].preds@.len(),
                    forall|k: int|
                        0 <= k < p2 ==> es@[j as int].preds@.contains(
                            #[trigger] es@[x as int].preds@[k],
                        ),
                decreases es@[x as int].preds@.len() - p2,
            {
                proof {
                    reveal(preds_back);
                    reveal(preds_closed);
                }
                if !has_pred(&es[j].preds, es[x].preds[p2], steps) {
                    assert(!es@[j as int].preds@.contains(
                        es@[es@[j as int].preds@[p as int] as int].preds@[p2 as int],
                    ));
                    return false;
                }
                p2 += 1;
            }
            p += 1;
        }
        j += 1;
    }
    proof {
        reveal(preds_closed);
    }
    true
}

/// A unit's waits name the event numbers `p`, in order.
#[verifier::opaque]
pub open spec fn waits_are(w: Seq<UnitIx>, p: Seq<u64>) -> bool {
    &&& w.len() == p.len()
    &&& forall|k: int| 0 <= k < w.len() ==> (#[trigger] w[k]).0 == p[k]
}

/// `us` are the events of `es` as units: one stream each, waiting for their predecessors.
#[verifier::opaque]
pub open spec fn as_units(es: Seq<EventData>, us: Seq<UnitData>) -> bool {
    &&& us.len() == es.len()
    &&& forall|j: int|
        0 <= j < es.len() ==> (#[trigger] us[j]).stream.0 == j && waits_are(
            us[j].waits@,
            es[j].preds@,
        )
}

proof fn lemma_direct(es: Seq<EventData>, us: Seq<UnitData>, i: nat, j: nat)
    requires
        as_units(es, us),
    ensures
        direct(us, i, j) == lists_predecessor(es, i, j),
{
    reveal(as_units);
    reveal(lists_predecessor);
    reveal(waits_are);
    reveal(waits_for);
    if j < us.len() {
        assert(waits_are(us[j as int].waits@, es[j as int].preds@));
        if i < j {
            assert(us[i as int].stream.0 != us[j as int].stream.0);
        }
        if lists_predecessor(es, i, j) {
            let k = choose|k: int|
                0 <= k < es[j as int].preds@.len() && #[trigger] es[j as int].preds@[k] == i;
            assert(us[j as int].waits@[k].0 == i);
        }
        if waits_for(us, j, i) {
            let k = choose|k: int|
                0 <= k < us[j as int].waits@.len() && #[trigger] us[j as int].waits@[k].0 == i;
            assert(es[j as int].preds@[k] == i);
        }
    }
}

proof fn lemma_path(es: Seq<EventData>, us: Seq<UnitData>, i: nat, j: nat, n: nat)
    requires
        as_units(es, us),
    ensures
        path(us, i, j, n) == ev_path(es, i, j, n),
    decreases n,
{
    reveal(as_units);
    reveal(ev_path);
    reveal(lists_predecessor);
    reveal(path);
    if n == 0 {
        lemma_direct(es, us, i, j);
    } else {
        if path(us, i, j, n) {
            let x = choose|x: nat| #[trigger] direct(us, i, x) && path(us, x, j, (n - 1) as nat);
            lemma_direct(es, us, i, x);
            lemma_path(es, us, x, j, (n - 1) as nat);
            assert(lists_predecessor(es, i, x));
        }
        if ev_path(es, i, j, n) {
            let x = choose|x: nat| #[trigger]
                lists_predecessor(es, i, x) && ev_path(es, x, j, (n - 1) as nat);
            lemma_direct(es, us, i, x);
            lemma_path(es, us, x, j, (n - 1) as nat);
            assert(direct(us, i, x));
        }
    }
}

proof fn lemma_before(es: Seq<EventData>, us: Seq<UnitData>, i: nat, j: nat)
    requires
        as_units(es, us),
    ensures
        ordered(us, i, j) == ev_before(es, i, j),
{
    reveal(as_units);
    reveal(ev_before);
    reveal(ev_path);
    reveal(path);
    reveal(ordered);
    if ordered(us, i, j) {
        let n = choose|n: nat| #[trigger] path(us, i, j, n);
        lemma_path(es, us, i, j, n);
        assert(ev_path(es, i, j, n));
    }
    if ev_before(es, i, j) {
        let n = choose|n: nat| #[trigger] ev_path(es, i, j, n);
        lemma_path(es, us, i, j, n);
        assert(path(us, i, j, n));
    }
}

proof fn lemma_clashes(es: Seq<EventData>, us: Seq<UnitData>, a: Seq<Access>)
    requires
        as_units(es, us),
    ensures
        clashes_ordered(us, a) == events_ordered_hb(es, a),
{
    reveal(as_units);
    reveal(clashes_ordered);
    reveal(ev_before);
    reveal(events_ordered_hb);
    reveal(unit_ok);
    reveal(ordered);
    if clashes_ordered(us, a) {
        assert forall|i: int, j: int, t: int|
            0 <= i < j < es.len() && #[trigger] clash(a, i, j, t) implies ev_before(
            es,
            i as nat,
            j as nat,
        ) by {
            assert(unit_ok(us, a, j));
            lemma_before(es, us, i as nat, j as nat);
        }
    }
    if events_ordered_hb(es, a) {
        assert forall|j: int| 0 <= j < us.len() implies #[trigger] unit_ok(us, a, j) by {
            assert forall|i: int, t: int|
                0 <= i < j && #[trigger] clash(a, i, j, t) implies ordered(
                us,
                i as nat,
                j as nat,
            ) by {
                lemma_before(es, us, i as nat, j as nat);
            }
        }
    }
}

fn no_affine() -> AffineData {
    AffineData {
        linear: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    }
}

/// Event `j`'s predecessors, if all are earlier.
fn preds_of(e: &EventData, j: usize, steps: &mut u64) -> (r: Option<Vec<UnitIx>>)
    ensures
        r matches Some(w) ==> waits_are(w@, e.preds@) && forall|k: int|
            0 <= k < e.preds@.len() ==> #[trigger] e.preds@[k] < j,
        r is None ==> exists|k: int| 0 <= k < e.preds@.len() && #[trigger] e.preds@[k] >= j,
{
    proof {
        reveal(waits_are);
    }
    let mut w: Vec<UnitIx> = Vec::new();
    let mut k: usize = 0;
    while k < e.preds.len()
        invariant
            k <= e.preds@.len(),
            waits_are(w@, e.preds@.take(k as int)),
            forall|x: int| 0 <= x < k ==> #[trigger] e.preds@[x] < j,
        decreases e.preds@.len() - k,
    {
        proof {
            reveal(waits_are);
        }
        *steps = add_steps(*steps, 1);
        if e.preds[k] >= j as u64 {
            assert(e.preds@[k as int] >= j);
            return None;
        }
        w.push(UnitIx(e.preds[k]));
        assert(waits_are(w@, e.preds@.take(k + 1)));
        k += 1;
    }
    assert(e.preds@.take(k as int) =~= e.preds@);
    Some(w)
}

/// Renumbered lists give the same answer.
proof fn lemma_renamed_events(
    es: Seq<EventData>,
    n: LocalTileNumbers,
    turn: int,
    m: int,
    a: Seq<Access>,
    b: Seq<Access>,
)
    requires
        a.len() == es.len(),
        local_numbers_distinct(n, turn, m),
        all_renamed(n, turn, a, b),
    ensures
        events_ordered_hb(es, a) == events_ordered_hb(es, b),
{
    reveal(all_renamed);
    reveal(ev_before);
    reveal(events_ordered_hb);
    reveal(local_numbers_distinct);
    if events_ordered_hb(es, a) {
        assert forall|i: int, j: int, c: int|
            0 <= i < j < es.len() && #[trigger] clash(b, i, j, c) implies ev_before(
            es,
            i as nat,
            j as nat,
        ) by {
            lemma_same_clash(n, turn, m, a, b, i, j);
            let t = choose|t: int| #[trigger] clash(a, i, j, t);
            assert(clash(a, i, j, t));
        }
    }
    if events_ordered_hb(es, b) {
        assert forall|i: int, j: int, t: int|
            0 <= i < j < es.len() && #[trigger] clash(a, i, j, t) implies ev_before(
            es,
            i as nat,
            j as nat,
        ) by {
            lemma_same_clash(n, turn, m, a, b, i, j);
            let c = choose|c: int| #[trigger] clash(b, i, j, c);
            assert(clash(b, i, j, c));
        }
    }
}

/// The numbers of renumbered lists are below the count.
proof fn lemma_renamed_below(n: LocalTileNumbers, turn: int, m: int, a: Seq<Access>, b: Seq<Access>)
    requires
        local_numbers_distinct(n, turn, m),
        all_renamed(n, turn, a, b),
    ensures
        forall|v: int, i: int|
            0 <= v < b.len() && 0 <= i < b[v].reads@.len() ==> #[trigger] b[v].reads@[i] < m,
        forall|v: int, i: int|
            0 <= v < b.len() && 0 <= i < b[v].writes@.len() ==> #[trigger] b[v].writes@[i] < m,
{
    reveal(all_renamed);
    reveal(has);
    reveal(local_numbers_distinct);
    reveal(renamed);
    assert forall|v: int, i: int|
        0 <= v < b.len() && 0 <= i < b[v].reads@.len() implies #[trigger] b[v].reads@[i] < m by {
        assert(access_renamed(n, turn, a[v], b[v]));
        assert(numbered(n, turn, a[v].reads@[i] as int));
    }
    assert forall|v: int, i: int|
        0 <= v < b.len() && 0 <= i < b[v].writes@.len() implies #[trigger] b[v].writes@[i] < m by {
        assert(access_renamed(n, turn, a[v], b[v]));
        assert(numbered(n, turn, a[v].writes@[i] as int));
    }
}

/// **The events of one contract are ordered wherever they clash**, on lists that use the plan's
/// tile numbers. `nos`: the plan-wide arrays (`renum`); `turn`: a number above every earlier
/// call's. `None` only when a count overflows.
pub fn check_events(
    es: &Vec<EventData>,
    a: &Vec<Access>,
    nos: &mut LocalTileNumbers,
    turn: usize,
    steps: &mut u64,
) -> (ok: Option<bool>)
    requires
        a@.len() == es@.len(),
        fresh_for(*old(nos), old(nos).stamp@.len() as int, turn as int),
        forall|v: int, i: int|
            0 <= v < a@.len() && 0 <= i < a@[v].reads@.len() ==> #[trigger] a@[v].reads@[i] < old(
                nos,
            ).stamp@.len(),
        forall|v: int, i: int|
            0 <= v < a@.len() && 0 <= i < a@[v].writes@.len() ==> #[trigger] a@[v].writes@[i] < old(
                nos,
            ).stamp@.len(),
    ensures
        fresh_for(*final(nos), old(nos).stamp@.len() as int, turn + 1),
        ok matches Some(r) ==> r == (preds_back(es@) && preds_closed(es@) && events_ordered(
            es@,
            a@,
        )),
{
    proof {
        reveal(lists_predecessor);
        reveal(events_ordered);
        reveal(fresh_for);
        reveal(has);
        reveal(preds_back);
        reveal(preds_closed);
    }
    if !check_predecessors_earlier(es, steps) || !check_predecessors_closed(es, steps) {
        return Some(false);
    }
    if es.len() <= 1 {
        // One event clashes with nothing, so its tiles are not read.
        let mut none: Vec<Access> = Vec::new();
        if es.len() == 1 {
            none.push(Access { reads: Vec::new(), writes: Vec::new() });
        }
        let r = check_local(es, &none, 0, steps);
        proof {
            reveal(events_ordered);
            reveal(events_ordered_hb);
            assert(events_ordered(es@, a@));
            assert(events_ordered_hb(es@, none@));
        }
        return Some(r);
    }
    let (b, m) = match rename_all(nos, turn, a, steps) {
        Some(x) => x,
        None => return None,
    };
    proof {
        reveal(all_renamed);
        assert(b@.len() == a@.len());
        lemma_renamed_events(es@, *nos, turn as int, m as int, a@, b@);
        lemma_renamed_below(*nos, turn as int, m as int, a@, b@);
    }
    let r = check_local(es, &b, m, steps);
    proof {
        if preds_back(es@) {
            lemma_ordered_direct(es@, a@);
        }
    }
    Some(r)
}

/// The same on lists numbered below `nt`, with a table of `nt` tiles.
fn check_local(es: &Vec<EventData>, a: &Vec<Access>, nt: usize, steps: &mut u64) -> (ok: bool)
    requires
        a@.len() == es@.len(),
        forall|v: int, i: int|
            0 <= v < a@.len() && 0 <= i < a@[v].reads@.len() ==> #[trigger] a@[v].reads@[i] < nt,
        forall|v: int, i: int|
            0 <= v < a@.len() && 0 <= i < a@[v].writes@.len() ==> #[trigger] a@[v].writes@[i] < nt,
    ensures
        ok == (preds_back(es@) && events_ordered_hb(es@, a@)),
{
    proof {
        reveal(as_units);
        reveal(events_ordered_hb);
        reveal(preds_back);
        reveal(waits_are);
    }
    let n = es.len();
    if n <= 1 {
        // One event clashes with nothing; it must still name no predecessor.
        if n == 1 {
            let r = preds_of(&es[0], 0, steps);
            return r.is_some();
        }
        return true;
    }
    let mut us: Vec<UnitData> = Vec::new();
    let mut j: usize = 0;
    while j < n
        invariant
            n == es@.len(),
            j <= n,
            us@.len() == j,
            forall|x: int|
                0 <= x < j ==> (#[trigger] us@[x]).stream.0 == x && waits_are(
                    us@[x].waits@,
                    es@[x].preds@,
                ),
            forall|x: int, k: int|
                0 <= x < j && 0 <= k < es@[x].preds@.len() ==> #[trigger] es@[x].preds@[k] < x,
        decreases n - j,
    {
        proof {
            reveal(as_units);
            reveal(events_ordered_hb);
            reveal(preds_back);
            reveal(waits_are);
        }
        let stream = StreamIx(j as u64);
        let waits = match preds_of(&es[j], j, steps) {
            Some(w) => w,
            None => {
                assert(!preds_back(es@));
                return false;
            },
        };
        us.push(
            UnitData {
                contract: ContractIx(0),
                binding: BindingData {
                    body_nodes: Vec::new(),
                    item_group: no_affine(),
                    item_index: no_affine(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                },
                stream,
                waits,
                int_srcs: Vec::new(),
            },
        );
        j += 1;
    }
    proof {
        reveal(waits_back);
        assert(as_units(es@, us@));
        assert forall|v: int, i: int|
            0 <= v < us@.len() && 0 <= i < us@[v].waits@.len() implies #[trigger] us@[v].waits@[i].0
            < v by {
            assert(waits_are(us@[v].waits@, es@[v].preds@));
            assert(es@[v].preds@[i] < v);
        }
        assert forall|u: nat| u < us@.len() implies #[trigger] stream(us@, u) < n by {
            assert(us@[u as int].stream.0 == u);
        }
        lemma_clashes(es@, us@, a@);
    }
    let (ok, s, _clash) = check_order_steps(&us, a, n, nt);
    *steps = add_steps(*steps, s);
    ok
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// Events as (preds, reads, writes), on a plan of 4,000 tiles; the arrays are used twice.
    fn run(evs: &[(&[u64], &[usize], &[usize])]) -> bool {
        let es: Vec<EventData> = evs
            .iter()
            .map(|e| EventData {
                launches: vec![],
                preds: e.0.to_vec(),
                reads: vec![],
                writes: vec![],
                int_pre: vec![],
                int_post: vec![],
            })
            .collect();
        let up = |ts: &[usize]| ts.iter().map(|t| t + 3000).collect();
        let a: Vec<Access> = evs
            .iter()
            .map(|e| Access {
                reads: up(e.1),
                writes: up(e.2),
            })
            .collect();
        let (mut nos, mut steps) = (new_local_tile_numbers(4000), 0);
        let first = check_events(&es, &a, &mut nos, 1, &mut steps).unwrap();
        assert_eq!(check_events(&es, &a, &mut nos, 2, &mut steps), Some(first));
        assert!(
            steps < 200,
            "the cost must not follow the plan's tiles: {steps}"
        );
        first
    }

    #[test]
    fn declared_orders_pass() {
        // One event; two in order; two hops, with the predecessors closed; two unordered readers.
        assert!(run(&[(&[], &[0], &[0])]));
        assert!(run(&[(&[], &[], &[0]), (&[0], &[0], &[])]));
        assert!(run(&[
            (&[], &[], &[0]),
            (&[0], &[], &[1]),
            (&[0, 1], &[0], &[])
        ]));
        assert!(run(&[(&[], &[0], &[]), (&[], &[0], &[])]));
    }

    #[test]
    fn undeclared_orders_are_refused() {
        // A chain of predecessors that is not closed (the core reads only direct ones).
        assert!(!run(&[
            (&[], &[], &[0]),
            (&[0], &[], &[1]),
            (&[1], &[0], &[])
        ]));
        // A chunk read before its writer is a predecessor; two writers; a predecessor that is not
        // earlier.
        assert!(!run(&[(&[], &[], &[0]), (&[], &[0], &[])]));
        assert!(!run(&[(&[], &[], &[0]), (&[], &[], &[0])]));
        assert!(!run(&[(&[1], &[], &[0]), (&[], &[], &[1])]));
        assert!(!run(&[(&[0], &[], &[0])]));
    }
}
