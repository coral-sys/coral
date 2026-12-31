//! **What a graph of a run must order**, from the plan's own order of its events.
//!
//! The plan orders two events of one unit by the unit's contract, and two of two units by the waits
//! and the streams over any number of steps, where the two meet (`plan_before`, the core's
//! `plan_hb`). A run is the launches of one GPU. What orders two of them may go through a unit of
//! another GPU, which is not in the run, so the plan's clocks are asked, which count every way, and
//! never the waits that a unit of the run names itself.
//!
//! [`run_needs`] lists, for each event of a run, the earlier ones that it must come behind. The
//! backend lays the launches as it likes and says which order its graph has; [`first_lost`]
//! compares the two. A graph that keeps every need keeps the plan's order (`lemma_needs_kept`). Two
//! events that the plan orders but that do not meet need nothing: they may run side by side.
#[cfg(verus_keep_ghost)]
use crate::runner::graph::{lemma_order_pairs, order_pairs};
use crate::runner::plan_events::PlanEvent;
use coral_collections::ragged::{Ragged, RaggedRef};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::hb::{contract_lists_predecessor, lemma_plan_hb_data};
use coral_plan_analysis::hb::check_waits_earlier;
use coral_plan_analysis::meets_earlier::{all_earlier, meets_earlier};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::meets_earlier::{names_earlier, names_met};
use coral_plan_analysis::order::unit_clocks;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::order::{clock_ok, clocks_ok, stream, upto};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::waits_back;
use coral_plan_ir::data::{DeploymentData, EventData, UnitData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, PlanData};
use coral_runtime_plugin::device_order::LaneOrder;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ContractId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, events_meet, plan_event, plan_hb, Deployment};
use vstd::prelude::*;

verus! {

/// The events of plan `q` that come before its event `(u, j)`, each by its unit and its index
/// there.
// verus-lint: allow(no-new-open-spec): opaque: the core's plan_hb as a set; the engine's proof reveals it
#[verifier::opaque]
pub open spec fn plan_before(d: Deployment, q: nat, u: int, j: int) -> ISet<(nat, nat)> {
    ISet::new(|x: (nat, nat)| plan_hb(d, q, x.0 as int, x.1 as int, u, j))
}

/// The plan puts event `a` of the list `pe` from `lo` on before event `b`.
// verus-lint: allow(no-new-open-spec): one pair of `keeps_plan`, which both sides of a capture name
pub open spec fn plan_puts(
    d: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    lo: int,
    a: int,
    b: int,
) -> bool {
    plan_before(d.den(), q as nat, pe[lo + b].unit as int, pe[lo + b].local as int).contains(
        (pe[lo + a].unit as nat, pe[lo + a].local as nat),
    )
}

/// **`before`, an order of the `n` events of the list `pe` of plan `q` from `lo` on, has every pair
/// that the plan has.**
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the run; the engine's proof reveals it to say it of a record
#[verifier::opaque]
pub open spec fn keeps_plan(
    d: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    lo: int,
    n: nat,
    before: ISet<(int, int)>,
) -> bool {
    forall|a: int, b: int|
        0 <= a < b < n && plan_puts(d, q, pe, lo, a, b) ==> #[trigger] before.contains((a, b))
}

/// `needs[b]` names every earlier event of the run that the plan puts before event `b`.
// verus-lint: allow(no-new-open-spec): opaque: what `run_needs` promises; the session's proof only carries it
#[verifier::opaque]
pub open spec fn needs_right(
    d: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    lo: int,
    needs: Ragged<usize>,
) -> bool {
    forall|a: usize, b: int|
        a < b < needs@.len() && #[trigger] plan_puts(d, q, pe, lo, a as int, b)
            ==> needs@[b].contains(a)
}

/// `before` puts every event that `needs` names before the one that needs it.
// verus-lint: allow(no-new-open-spec): opaque: what `first_lost` found; the session's proof only carries it
#[verifier::opaque]
pub open spec fn keeps_needs(needs: RaggedRef<'_, usize>, before: ISet<(int, int)>) -> bool {
    forall|b: int, k: int|
        0 <= b < needs@.len() && 0 <= k < needs@[b].len() ==> before.contains(
            (#[trigger] needs@[b][k] as int, b),
        )
}

/// **An order that keeps every need keeps the plan's.** `asked` is the list as the capture was
/// given it.
pub proof fn lemma_needs_kept(
    d: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    lo: int,
    needs: Ragged<usize>,
    asked: RaggedRef<'_, usize>,
    before: ISet<(int, int)>,
)
    requires
        needs_right(d, q, pe, lo, needs),
        needs@ == asked@ && keeps_needs(asked, before),
        needs@.len() <= usize::MAX,
    ensures
        keeps_plan(d, q, pe, lo, needs@.len(), before),
{
    reveal(needs_right);
    reveal(keeps_needs);
    reveal(keeps_plan);
    assert forall|a: int, b: int|
        0 <= a < b < needs@.len() && plan_puts(
            d,
            q,
            pe,
            lo,
            a,
            b,
        ) implies #[trigger] before.contains((a, b)) by {
        let x = a as usize;
        assert(plan_puts(d, q, pe, lo, x as int, b));
        let k = choose|k: int| 0 <= k < needs@[b].len() && needs@[b][k] == x;
        assert(before.contains((needs@[b][k] as int, b)));
    }
}

/// **The first need that `order` does not keep**: the event that has to come first, and the one
/// that needs it. None when the order keeps them all.
pub fn first_lost(needs: RaggedRef<'_, usize>, order: &LaneOrder) -> (r: Option<(usize, usize)>)
    requires
        order.wf() && order.view().len() == needs@.len(),
    ensures
        r is None ==> keeps_needs(needs, order_pairs(order.view())),
        r matches Some((a, b)) ==> !order_pairs(order.view()).contains((a as int, b as int)),
{
    proof {
        lemma_order_pairs(order.view());
        reveal(crate::runner::graph::goes_forward);
        reveal(keeps_needs);
    }
    let ghost before = order_pairs(order.view());
    let mut b: usize = 0;
    while b < needs.rows()
        invariant
            b <= needs@.len() == order.view().len(),
            order.wf() && before == order_pairs(order.view()),
            forall|x: int, y: int| #[trigger]
                order_pairs(order.view()).contains((x, y))
                    <==> coral_runtime_plugin::device_order::before(order.view(), x, y),
            crate::runner::graph::goes_forward(before, order.view().len()),
            forall|j: int, k: int|
                0 <= j < b && 0 <= k < needs@[j].len() ==> before.contains(
                    (#[trigger] needs@[j][k] as int, j),
                ),
        decreases needs@.len() - b,
    {
        let of = needs.row(b);
        let mut k: usize = 0;
        while k < of.len()
            invariant
                b < needs@.len() == order.view().len() && of@ == needs@[b as int],
                k <= of@.len(),
                order.wf() && before == order_pairs(order.view()),
                forall|x: int, y: int| #[trigger]
                    order_pairs(order.view()).contains((x, y))
                        <==> coral_runtime_plugin::device_order::before(order.view(), x, y),
                crate::runner::graph::goes_forward(before, order.view().len()),
                forall|i: int| 0 <= i < k ==> before.contains((#[trigger] of@[i] as int, b as int)),
            decreases of@.len() - k,
        {
            let a = of[k];
            if a >= b || !order.is_before(a, b) {
                proof {
                    reveal(crate::runner::graph::goes_forward);
                    if before.contains((a as int, b as int)) {
                        assert(a < b);
                    }
                }
                return Some((a, b));
            }
            k += 1;
        }
        b += 1;
    }
    None
}

/// **Every unit's clock in a plan's order** (`coral-plan-analysis`, `order.rs`): for each stream,
/// how many of its first units come before the unit or are it. A path of waits over a unit of
/// another GPU counts as any other.
pub struct PlanClocks {
    /// One row a unit, one number a stream.
    rows: Ragged<usize>,
}

impl PlanClocks {
    /// What `comes_first` answers. Where there is no number for the two, unit `u` comes first:
    /// needs made of the answers are rather too many than too few.
    pub closed spec fn first(self, us: Seq<UnitData>, u: int, v: int) -> bool {
        u >= us.len() || v >= us.len() || v >= self.rows@.len() || us[u].stream.0
            >= self.rows@[v].len() || u < self.rows@[v][us[u].stream.0 as int]
    }

    /// They are the clocks of the units `us`: a unit that comes before another, or is it, is among
    /// those that the other's clock counts.
    #[verifier::opaque]
    pub open spec fn right(self, us: Seq<UnitData>) -> bool {
        forall|u: nat, v: nat|
            u < us.len() && v < us.len() && #[trigger] upto(us, u, v) ==> self.first(
                us,
                u as int,
                v as int,
            )
    }

    /// Whether unit `u` comes before unit `v` in the plan's order, or is it.
    fn comes_first(&self, us: &[UnitData], u: usize, v: usize) -> (b: bool)
        ensures
            b == self.first(us@, u as int, v as int),
    {
        if u >= us.len() || v >= us.len() || v >= self.rows.rows() {
            return true;
        }
        let row = self.rows.row(v);
        let s = us[u].stream.0;
        s >= row.len() as u64 || u < row[s as usize]
    }

    /// The clocks of plan `q`. A plan in which a unit waits for a later one, or names a stream that
    /// the plan does not have, has none: then every unit comes first. No plan that was opened is
    /// one.
    pub fn of(d: &DeploymentData, q: usize) -> (c: PlanClocks)
        requires
            q < d.plans@.len(),
        ensures
            c.right(d.plans@[q as int].units@),
    {
        proof {
            reveal(PlanClocks::right);
        }
        let us = &d.plans[q].units;
        let mut steps: u64 = 0;
        let ns = d.plans[q].streams;
        let mut ok = ns <= usize::MAX as u64 && check_waits_earlier(us, &mut steps);
        let mut v: usize = 0;
        while v < us.len()
            invariant
                v <= us@.len(),
                ok ==> waits_back(us@) && ns <= usize::MAX,
                ok ==> forall|u: nat| u < v ==> #[trigger] stream(us@, u) < ns,
            decreases us@.len() - v,
        {
            ok = ok && us[v].stream.0 < ns;
            v += 1;
        }
        if !ok {
            return PlanClocks { rows: Ragged::new() };
        }
        let rows = unit_clocks(us, ns as usize, &mut steps);
        proof {
            reveal(clocks_ok);
            reveal(clock_ok);
            assert forall|u: nat, v: nat|
                u < us@.len() && v < us@.len() && #[trigger] upto(us@, u, v) implies u
                < rows@[v as int][stream(us@, u)] by {
                assert(clock_ok(us@, v, rows@[v as int]));
            }
        }
        PlanClocks { rows }
    }
}

/// Event `(unit, local)` is one of the plan's.
spec fn event_there(d: DeploymentData, q: int, p: (usize, usize)) -> bool {
    let us = d.plans@[q].units@;
    &&& p.0 < us.len() && us[p.0 as int].contract.0 < d.contracts@.len()
    &&& p.1 < d.contracts@[us[p.0 as int].contract.0 as int].events@.len()
}

/// The event `(unit, local)` of the plan, by its data.
spec fn data_of(d: DeploymentData, q: int, p: (usize, usize)) -> EventData {
    d.contracts@[d.plans@[q].units@[p.0 as int].contract.0 as int].events@[p.1 as int]
}

/// The two events of plan `q` meet.
spec fn pair_meets(d: DeploymentData, q: int, a: (usize, usize), b: (usize, usize)) -> bool {
    events_meet(
        d.den().plans[q].frame,
        contract_of(d.den(), q as nat, a.0 as int).events[a.1 as int],
        contract_of(d.den(), q as nat, b.0 as int).events[b.1 as int],
    )
}

/// The plan puts event `a` before event `b`, whether they meet or not: in one unit `b` names `a`
/// among those it waits for, and of two units the clocks say it.
spec fn event_first(
    d: DeploymentData,
    q: int,
    c: PlanClocks,
    a: (usize, usize),
    b: (usize, usize),
) -> bool {
    if a.0 == b.0 {
        contract_lists_predecessor(data_of(d, q, b).preds@, a.1 as int)
    } else {
        c.first(d.plans@[q].units@, a.0 as int, b.0 as int)
    }
}

/// The event `p` of plan `q`, if there is one.
fn event_at(d: &DeploymentData, q: usize, p: (usize, usize)) -> (r: Option<&EventData>)
    requires
        q < d.plans@.len(),
    ensures
        r is Some <==> event_there(*d, q as int, p),
        r matches Some(e) ==> *e == data_of(*d, q as int, p),
{
    let us = &d.plans[q].units;
    if p.0 >= us.len() {
        return None;
    }
    let c = us[p.0].contract.0;
    if c >= d.contracts.len() as u64 {
        return None;
    }
    let events = &d.contracts[c as usize].events;
    if p.1 < events.len() {
        Some(&events[p.1])
    } else {
        None
    }
}

/// Whether event `e` waits for event `local` of its unit.
fn waits_for(e: &EventData, local: usize) -> (b: bool)
    ensures
        b == contract_lists_predecessor(e.preds@, local as int),
{
    proof {
        reveal(contract_lists_predecessor);
    }
    let mut k: usize = 0;
    while k < e.preds.len()
        invariant
            k <= e.preds@.len(),
            forall|i: int| 0 <= i < k ==> #[trigger] e.preds@[i] as int != local as int,
        decreases e.preds@.len() - k,
    {
        if e.preds[k] == local as u64 {
            proof {
                reveal(contract_lists_predecessor);
                assert(e.preds@[k as int] as int == local as int);
            }
            return true;
        }
        k += 1;
    }
    false
}

/// **What the plan puts before an event comes first and meets it.**
proof fn lemma_plan_first(
    d: DeploymentData,
    q: int,
    c: PlanClocks,
    a: (usize, usize),
    b: (usize, usize),
)
    requires
        0 <= q < d.plans@.len(),
        c.right(d.plans@[q].units@),
        event_there(d, q, a) && event_there(d, q, b),
        plan_before(d.den(), q as nat, b.0 as int, b.1 as int).contains((a.0 as nat, a.1 as nat)),
    ensures
        event_first(d, q, c, a, b) && pair_meets(d, q, a, b),
{
    reveal(plan_before);
    lemma_plan_hb_data(d, q, a.0 as int, a.1 as int, b.0 as int, b.1 as int);
    if a.0 != b.0 {
        reveal(PlanClocks::right);
        assert(upto(d.plans@[q].units@, a.0 as nat, b.0 as nat));
    }
}

/// An event of the plan's data is an event of the plan.
proof fn lemma_event_there(d: DeploymentData, q: int, p: (usize, usize))
    requires
        0 <= q < d.plans@.len(),
        event_there(d, q, p),
    ensures
        plan_event(d.den(), q as nat, p.0 as int, p.1 as int),
{
    reveal(PlanData::den);
    reveal(ContractData::den);
    let g = d.den();
    let u = d.plans@[q].units@[p.0 as int];
    assert(g.plans[q] == d.plans@[q].den());
    assert(g.plans[q].units[p.0 as int] == u.den());
    let c = ContractId(u.contract.0 as nat);
    assert(g.contracts.contains_key(c));
    assert(g.contracts[c] == d.contracts@[c.0 as int].den());
}

/// Needs that name every earlier event (`all_earlier`) are right for any plan: those of a run that
/// stays in one line.
pub proof fn lemma_all_needed(
    d: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    lo: int,
    needs: Ragged<usize>,
)
    requires
        forall|a: usize, b: int| a < b < needs@.len() ==> #[trigger] needs@[b].contains(a),
    ensures
        needs_right(d, q, pe, lo, needs),
{
    reveal(needs_right);
}

/// **Of the events `had`, which meet event `b` of `evs`, those that the plan puts before it.**
fn needs_of(
    d: &DeploymentData,
    q: usize,
    evs: &[(usize, usize)],
    clocks: &PlanClocks,
    b: usize,
    had: &[usize],
) -> (r: Vec<usize>)
    requires
        q < d.plans@.len(),
        b < evs@.len() && event_there(*d, q as int, evs@[b as int]),
        forall|k: int| 0 <= k < had@.len() ==> #[trigger] had@[k] < b,
    ensures
        forall|a: usize| #[trigger]
            had@.contains(a) && event_first(*d, q as int, *clocks, evs@[a as int], evs@[b as int])
                ==> r@.contains(a),
{
    let us = d.plans[q].units.as_slice();
    let mut r: Vec<usize> = Vec::new();
    let to = evs[b];
    if let Some(e) = event_at(d, q, to) {
        let mut k: usize = 0;
        while k < had.len()
            invariant
                q < d.plans@.len() && us@ == d.plans@[q as int].units@,
                b < evs@.len() && to == evs@[b as int] && *e == data_of(*d, q as int, to),
                k <= had@.len(),
                forall|k: int| 0 <= k < had@.len() ==> #[trigger] had@[k] < b,
                forall|i: int|
                    0 <= i < k && event_first(
                        *d,
                        q as int,
                        *clocks,
                        evs@[#[trigger] had@[i] as int],
                        to,
                    ) ==> r@.contains(had@[i]),
            decreases had@.len() - k,
        {
            let a = had[k];
            let from = evs[a];
            let first = if from.0 == to.0 {
                waits_for(e, from.1)
            } else {
                clocks.comes_first(us, from.0, to.0)
            };
            let ghost r0 = r@;
            if first {
                r.push(a);
                proof {
                    assert(r@[r0.len() as int] == a);
                    assert forall|x: usize| r0.contains(x) implies r@.contains(x) by {
                        let i = r0.index_of(x);
                        assert(r@[i] == x);
                    }
                }
            }
            k += 1;
        }
    }
    r
}

/// **What the events `lo..hi` of the list `pe` of plan `q` need of each other**: for each of them,
/// by its place in the run, the earlier ones that a graph of the run must put before it.
pub fn run_needs(
    d: &DeploymentData,
    q: usize,
    pe: &[PlanEvent],
    lo: usize,
    hi: usize,
    clocks: &PlanClocks,
) -> (r: Ragged<usize>)
    requires
        q < d.plans@.len(),
        lo <= hi <= pe@.len(),
        clocks.right(d.plans@[q as int].units@),
    ensures
        r@.len() == hi - lo,
        needs_right(*d, q as int, pe@, lo as int, r),
{
    let n = hi - lo;
    let mut evs: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut there = true;
    let mut i: usize = 0;
    while i < n
        invariant
            q < d.plans@.len() && lo + n == hi <= pe@.len(),
            i <= n && evs@.len() == i,
            forall|k: int|
                0 <= k < i ==> #[trigger] evs@[k] == (pe@[lo + k].unit, pe@[lo + k].local),
            there ==> forall|k: int| 0 <= k < i ==> event_there(*d, q as int, #[trigger] evs@[k]),
        decreases n - i,
    {
        let e = &pe[lo + i];
        let p = (e.unit, e.local);
        there = there && event_at(d, q, p).is_some();
        evs.push(p);
        i += 1;
    }
    if !there {
        let r = all_earlier(n);
        proof {
            lemma_all_needed(*d, q as int, pe@, lo as int, r);
        }
        return r;
    }
    let meets = meets_earlier(d, q, evs.as_slice());
    let mut r: Ragged<usize> = Ragged::with_capacity(n, 0);
    let mut b: usize = 0;
    while b < n
        invariant
            q < d.plans@.len() && lo + n <= pe@.len(),
            clocks.right(d.plans@[q as int].units@),
            b <= n && r@.len() == b && evs@.len() == n && meets@.len() == n,
            forall|k: int|
                0 <= k < n ==> #[trigger] evs@[k] == (pe@[lo + k].unit, pe@[lo + k].local),
            forall|k: int| 0 <= k < n ==> event_there(*d, q as int, #[trigger] evs@[k]),
            names_earlier(meets) && names_met(*d, q as nat, evs@, meets),
            forall|a: usize, j: int|
                a < j < b && #[trigger] plan_puts(*d, q as int, pe@, lo as int, a as int, j)
                    ==> r@[j].contains(a),
        decreases n - b,
    {
        proof {
            reveal(names_earlier);
        }
        let of = needs_of(d, q, evs.as_slice(), clocks, b, meets.row(b));
        proof {
            assert forall|a: usize|
                a < b && #[trigger] plan_puts(
                    *d,
                    q as int,
                    pe@,
                    lo as int,
                    a as int,
                    b as int,
                ) implies of@.contains(a) by {
                let (x, y) = (evs@[a as int], evs@[b as int]);
                lemma_plan_first(*d, q as int, *clocks, x, y);
                lemma_event_there(*d, q as int, x);
                lemma_event_there(*d, q as int, y);
                assert(meets@[b as int].contains(a)) by {
                    reveal(names_met);
                }
            }
        }
        r.append_row(of);
        b += 1;
    }
    proof {
        reveal(needs_right);
    }
    r
}

} // verus!
#[cfg(test)]
mod tests;
