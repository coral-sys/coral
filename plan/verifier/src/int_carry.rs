//! Integer facts across plans: every integer entry fact of any plan is an exit fact of every plan,
//! compared exactly as data (buffer and parameter ids included). The engine needs it to carry a
//! step's integer exit facts into whichever plan runs next (`int_carry_next`, with equal
//! arguments): the core's `carried` asks for the same fact word for word and the same base address
//! under the same buffer id in both records, so no map between two plans' frames is needed; the
//! builder numbers the buffers integer facts mention first, alike in every plan of a deployment.
//!
//! Linear in the plans' facts for each integer fact: one pass keeps the integer exit facts of plan
//! 0 that every plan has (`common`, each compared with every plan's exit facts), then every plan's
//! integer entry facts are looked up in it. A fact missing from `common` is refused with the plan
//! that needs it and a plan that lacks it.
//!
//! The statement is the core's `entry_facts_at_exits`
//! (core/spec/src/execution/run/physical_safety/ownership.rs), which with the engine's
//! `neighbour_args_agree` gives `int_carry_next`.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_plan_analysis::int_pass::int_fact_eq;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_facts_at_exits, in_exits};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The refusal cause of an entry fact some plan does not pass on (`values` = the fact's index, the
/// plan that lacks it).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NOT_CARRIED: &'static str =
    "an integer entry fact of a plan is not an exit fact of every plan";

/// Plan `q`'s exit facts hold one equal to `a`, as core facts.
spec fn exit_has(d: DeploymentData, q: int, a: AssertData) -> bool {
    exists|y: int|
        0 <= y < d.plans@[q].exit@.len() && #[trigger] d.plans@[q].exit@[y].den() == a.den()
}

/// Whether plan `q` has an exit fact equal to `a`, compared as data. It finds no stored value.
fn find_exit(d: &DeploymentData, q: usize, a: &AssertData, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> exit_has(*d, q as int, *a) && !(a.den() is Stores),
{
    let xs = &d.plans[q].exit;
    count(steps, add_steps(xs.len() as u64, 1));
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            q < d.plans@.len(),
            *xs == d.plans@[q as int].exit,
            y <= xs@.len(),
        decreases xs@.len() - y,
    {
        if int_fact_eq(&xs[y], a) {
            proof {
                assert(d.plans@[q as int].exit@[y as int].den() == a.den());
            }
            return true;
        }
        y += 1;
    }
    false
}

/// Exit fact `y` of plan 0 is an exit fact of every plan.
spec fn common_ok(d: DeploymentData, y: int) -> bool {
    &&& 0 < d.plans@.len()
    &&& 0 <= y < d.plans@[0].exit@.len()
    &&& !(d.plans@[0].exit@[y].den() is Stores)
    &&& forall|q2: int|
        0 <= q2 < d.plans@.len() ==> #[trigger] exit_has(d, q2, d.plans@[0].exit@[y])
}

fn refuse_carry(q1: usize, x: usize, q2: usize) -> (r: Refusal) {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_NOT_CARRIED,
        site: Site {
            plan: Some(q1 as u64),
            unit: None,
            contract: None,
            buffer: None,
            port: None,
            node: None,
        },
        values: vec![x as i64, q2 as i64],
    }
}

/// The plan that lacks entry fact `x` of plan `q1`, for the refusal (plan 0 when every plan has
/// one).
fn lacking(d: &DeploymentData, q1: usize, x: usize, steps: &mut u64) -> (q2: usize)
    requires
        q1 < d.plans@.len(),
        x < d.plans@[q1 as int].entry@.len(),
{
    let mut q2: usize = 0;
    while q2 < d.plans.len()
        invariant
            q1 < d.plans@.len(),
            x < d.plans@[q1 as int].entry@.len(),
        decreases d.plans@.len() - q2,
    {
        if !find_exit(d, q2, &d.plans[q1].entry[x], steps) {
            return q2;
        }
        q2 += 1;
    }
    0
}

/// **Every integer entry fact of every plan is an exit fact of every plan**, compared exactly, or
/// the refusal naming the plan, the fact and a plan that lacks it.
pub fn check_entries_carried(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> entry_facts_at_exits(d.den()),
{
    let n = d.plans.len();
    let mut common: Vec<usize> = Vec::new();
    if n > 0 {
        let xs = &d.plans[0].exit;
        let mut y: usize = 0;
        while y < xs.len()
            invariant
                n == d.plans@.len(),
                0 < n,
                *xs == d.plans@[0].exit,
                y <= xs@.len(),
                forall|i: int|
                    0 <= i < common@.len() ==> #[trigger] common_ok(*d, common@[i] as int),
            decreases xs@.len() - y,
        {
            // A stored value is no integer fact: nobody looks for it, and it would be held against
            // every fact of the plan.
            let mut all = !matches!(xs[y], AssertData::Stores { .. });
            let mut q2: usize = 0;
            while q2 < n && all
                invariant
                    n == d.plans@.len(),
                    0 < n,
                    *xs == d.plans@[0].exit,
                    y < xs@.len(),
                    q2 <= n,
                    all ==> forall|q3: int|
                        0 <= q3 < q2 ==> #[trigger] exit_has(*d, q3, xs@[y as int]),
                    all ==> !(xs@[y as int].den() is Stores) || q2 == 0,
                decreases
                        n - q2 + (if all {
                            1int
                        } else {
                            0int
                        }),
            {
                if find_exit(d, q2, &xs[y], steps) {
                    q2 += 1;
                } else {
                    all = false;
                }
            }
            if all {
                proof {
                    assert(exit_has(*d, 0, xs@[y as int]));
                    assert(common_ok(*d, y as int));
                }
                common.push(y);
            }
            y += 1;
        }
    }
    let mut q1: usize = 0;
    while q1 < n
        invariant
            n == d.plans@.len(),
            q1 <= n,
            forall|i: int| 0 <= i < common@.len() ==> #[trigger] common_ok(*d, common@[i] as int),
            forall|q3: int, x: int, q2: int|
                0 <= q3 < q1 && 0 <= x < d.plans@[q3].entry@.len() && !(
                d.plans@[q3].entry@[x].den() is Stores) && 0 <= q2 < n ==> #[trigger] exit_has(
                    *d,
                    q2,
                    d.plans@[q3].entry@[x],
                ),
        decreases n - q1,
    {
        let es = &d.plans[q1].entry;
        let mut x: usize = 0;
        while x < es.len()
            invariant
                n == d.plans@.len(),
                q1 < n,
                *es == d.plans@[q1 as int].entry,
                x <= es@.len(),
                forall|i: int|
                    0 <= i < common@.len() ==> #[trigger] common_ok(*d, common@[i] as int),
                forall|q3: int, x2: int, q2: int|
                    0 <= q3 < q1 && 0 <= x2 < d.plans@[q3].entry@.len() && !(
                    d.plans@[q3].entry@[x2].den() is Stores) && 0 <= q2 < n ==> #[trigger] exit_has(
                        *d,
                        q2,
                        d.plans@[q3].entry@[x2],
                    ),
                forall|x2: int, q2: int|
                    0 <= x2 < x && !(es@[x2].den() is Stores) && 0 <= q2 < n
                        ==> #[trigger] exit_has(*d, q2, es@[x2]),
            decreases es@.len() - x,
        {
            if !matches!(es[x], AssertData::Stores { .. }) {
                let mut found = false;
                let mut i: usize = 0;
                count(steps, add_steps(common.len() as u64, 1));
                while i < common.len() && !found
                    invariant
                        n == d.plans@.len(),
                        0 < n || common@.len() == 0,
                        x < es@.len(),
                        i <= common@.len(),
                        forall|i2: int|
                            0 <= i2 < common@.len() ==> #[trigger] common_ok(
                                *d,
                                common@[i2] as int,
                            ),
                        found ==> forall|q2: int|
                            0 <= q2 < n ==> #[trigger] exit_has(*d, q2, es@[x as int]),
                    decreases
                            common@.len() - i + (if found {
                                0int
                            } else {
                                1int
                            }),
                {
                    let c = common[i];
                    proof {
                        assert(common_ok(*d, c as int));
                    }
                    if int_fact_eq(&d.plans[0].exit[c], &es[x]) {
                        proof {
                            assert forall|q2: int| 0 <= q2 < n implies #[trigger] exit_has(
                                *d,
                                q2,
                                es@[x as int],
                            ) by {
                                assert(exit_has(*d, q2, d.plans@[0].exit@[c as int]));
                            }
                        }
                        found = true;
                    } else {
                        i += 1;
                    }
                }
                if !found {
                    let q2 = lacking(d, q1, x, steps);
                    return Err(refuse_carry(q1, x, q2));
                }
            }
            proof {
                reveal(AssertData::den);
            }
            x += 1;
        }
        q1 += 1;
    }
    proof {
        lemma_carried(*d, d.den());
    }
    Ok(())
}

/// The data result gives the core statement, for `g` the deployment the data denotes.
proof fn lemma_carried(d: DeploymentData, g: Deployment)
    requires
        g == d.den(),
        forall|q3: int, x: int, q2: int|
            0 <= q3 < d.plans@.len() && 0 <= x < d.plans@[q3].entry@.len() && !(
            d.plans@[q3].entry@[x].den() is Stores) && 0 <= q2 < d.plans@.len()
                ==> #[trigger] exit_has(d, q2, d.plans@[q3].entry@[x]),
    ensures
        entry_facts_at_exits(g),
{
    reveal(entry_facts_at_exits);
    reveal(in_exits);
    reveal(PlanData::den);
    assert(g.plans.len() == d.plans@.len());
    assert forall|q: int, q2: int, x: int|
        0 <= q < g.plans.len() && 0 <= q2 < g.plans.len() && 0 <= x < g.plans[q2].entry.len() && !(
        g.plans[q2].entry[x] is Stores) implies #[trigger] in_exits(
        g.plans[q].exit,
        g.plans[q2].entry[x],
    ) by {
        let (pe, px) = (d.plans@[q2], d.plans@[q]);
        assert(g.plans[q2] == pe.den() && g.plans[q] == px.den());
        assert(g.plans[q2].entry == asserts_den(pe.entry@));
        assert(g.plans[q2].entry[x] == pe.entry@[x].den());
        assert(exit_has(d, q, pe.entry@[x]));
        let y = choose|y: int|
            0 <= y < px.exit@.len() && #[trigger] px.exit@[y].den() == pe.entry@[x].den();
        assert(g.plans[q].exit == asserts_den(px.exit@));
        assert(g.plans[q].exit[y] == px.exit@[y].den());
        assert(0 <= y < g.plans[q].exit.len() && g.plans[q].exit[y] == g.plans[q2].entry[x]);
    }
}

} // verus!
