//! The inner values of a written invocation's units are the ones that were chosen for them, and no
//! memory of the run depends on them.
use crate::execution::run::written::*;
use coral_spec::execution::run::written::*;

verus! {

/// Unit `u` of the first `n` units of an invocation has the chosen values.
proof fn lemma_units_bodies(
    d: Deployment,
    t: DeviceTrace,
    bodies: BodyValues,
    k: nat,
    s: SubmittedInvocation,
    m: Mem,
    n: nat,
)
    ensures
        units_from(d, t, bodies, k, s, m, n).len() == n,
        forall|u: int|
            0 <= u < n ==> (#[trigger] units_from(d, t, bodies, k, s, m, n)[u]).body_values
                == bodies(k, u),
    decreases n,
{
    reveal(coral_spec::execution::run::written::unit_from);
    reveal(coral_spec::execution::run::written::units_from);
    if n > 0 {
        lemma_units_bodies(d, t, bodies, k, s, m, (n - 1) as nat);
    }
}

/// The same of the first `n` invocations.
proof fn lemma_invocations_bodies(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    n: nat,
)
    ensures
        invocations_from(d, l, t, bodies, n).len() == n,
        forall|k: int, u: int|
            0 <= k < n && 0 <= u < invocations_from(d, l, t, bodies, n)[k].units.len() ==> (
            #[trigger] invocations_from(d, l, t, bodies, n)[k].units[u]).body_values == bodies(
                k as nat,
                u,
            ),
    decreases n,
{
    reveal(coral_spec::execution::run::written::invocation_from);
    reveal(coral_spec::execution::run::written::invocations_from);
    if n > 0 {
        let less = invocations_from(d, l, t, bodies, (n - 1) as nat);
        lemma_invocations_bodies(d, l, t, bodies, (n - 1) as nat);
        let at = if n == 1 {
            t.mem0
        } else {
            invocation_exit(less.last())
        };
        lemma_units_bodies(
            d,
            t,
            bodies,
            (n - 1) as nat,
            l[n - 1],
            at,
            d.plans[l[n - 1].plan as int].units.len(),
        );
    }
}

/// **Unit `u` of invocation `k` has the inner values `bodies(k, u)`.** Nobody observes them, so
/// whoever makes a run chooses them.
pub proof fn lemma_written_bodies(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
)
    ensures
        forall|k: int, u: int|
            0 <= k < l.len() && 0 <= u < written(d, l, t, bodies)[k].units.len() ==> (
            #[trigger] written(d, l, t, bodies)[k].units[u]).body_values == bodies(k as nat, u),
{
    reveal(written);
    lemma_invocations_bodies(d, l, t, bodies, l.len());
}

/// The first `n` units of an invocation have the same events for any inner values.
proof fn lemma_units_events(
    d: Deployment,
    t: DeviceTrace,
    bs: (BodyValues, BodyValues),
    k: nat,
    s: SubmittedInvocation,
    m: Mem,
    n: nat,
)
    ensures
        units_from(d, t, bs.0, k, s, m, n).len() == n,
        units_from(d, t, bs.1, k, s, m, n).len() == n,
        forall|u: int|
            0 <= u < n ==> (#[trigger] units_from(d, t, bs.0, k, s, m, n)[u]).events == units_from(
                d,
                t,
                bs.1,
                k,
                s,
                m,
                n,
            )[u].events,
    decreases n,
{
    reveal(coral_spec::execution::run::written::unit_from);
    reveal(coral_spec::execution::run::written::units_from);
    if n > 0 {
        lemma_units_events(d, t, bs, k, s, m, (n - 1) as nat);
        let a = units_from(d, t, bs.0, k, s, m, (n - 1) as nat);
        if n > 1 {
            assert(a[n - 2].events == units_from(d, t, bs.1, k, s, m, (n - 1) as nat)[n
                - 2].events);
        }
    }
}

/// The same of the first `n` invocations.
proof fn lemma_invocations_events(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bs: (BodyValues, BodyValues),
    n: nat,
)
    requires
        plans_run(d, l),
        n <= l.len(),
    ensures
        invocations_from(d, l, t, bs.0, n).len() == n,
        invocations_from(d, l, t, bs.1, n).len() == n,
        forall|k: int|
            0 <= k < n ==> (#[trigger] invocations_from(d, l, t, bs.0, n)[k]).units.len()
                == d.plans[l[k].plan as int].units.len() && invocations_from(
                d,
                l,
                t,
                bs.1,
                n,
            )[k].units.len() == d.plans[l[k].plan as int].units.len(),
        forall|k: int, u: int|
            0 <= k < n && 0 <= u < d.plans[l[k].plan as int].units.len() ==> (
            #[trigger] invocations_from(d, l, t, bs.0, n)[k].units[u]).events == invocations_from(
                d,
                l,
                t,
                bs.1,
                n,
            )[k].units[u].events,
    decreases n,
{
    reveal(coral_spec::execution::run::written::invocation_from);
    reveal(coral_spec::execution::run::written::invocations_from);
    if n > 0 {
        lemma_invocations_events(d, l, t, bs, (n - 1) as nat);
        let (a, b) = (
            invocations_from(d, l, t, bs.0, (n - 1) as nat),
            invocations_from(d, l, t, bs.1, (n - 1) as nat),
        );
        let at = if n == 1 {
            t.mem0
        } else {
            invocation_exit(a.last())
        };
        assert(n > 1 ==> invocation_exit(b.last()) == at) by {
            if n > 1 {
                assert(d.plans[l[n - 2].plan as int].units.len() >= 1) by {
                    reveal(plans_run);
                }
                assert(a[n - 2].units.len() == b[n - 2].units.len());
                assert(a[n - 2].units[a[n - 2].units.len() - 1].events == b[n - 2].units[a[n
                    - 2].units.len() - 1].events);
            }
        }
        lemma_units_events(
            d,
            t,
            bs,
            (n - 1) as nat,
            l[n - 1],
            at,
            d.plans[l[n - 1].plan as int].units.len(),
        );
    }
}

/// **No event of a run depends on the inner values**, so the memory that a unit starts from does
/// not. A host unit's values are computed from that memory: whoever makes a run reads it from a run
/// with any values, and then chooses them.
pub proof fn lemma_written_events(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    a: BodyValues,
    b: BodyValues,
    k: int,
    u: int,
)
    requires
        plans_run(d, l),
        0 <= k < l.len(),
        0 <= u < written(d, l, t, a)[k].units.len(),
    ensures
        written(d, l, t, a)[k].units[u].events == written(d, l, t, b)[k].units[u].events,
{
    reveal(written);
    let bs = (a, b);
    assert(bs.0 == a && bs.1 == b);
    lemma_invocations_events(d, l, t, bs, l.len());
    assert(invocations_from(d, l, t, bs.0, l.len())[k].units.len()
        == d.plans[l[k].plan as int].units.len());
    assert(invocations_from(d, l, t, bs.0, l.len())[k].units[u].events == invocations_from(
        d,
        l,
        t,
        bs.1,
        l.len(),
    )[k].units[u].events);
}

} // verus!
