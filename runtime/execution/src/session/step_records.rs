//! **The run's records take its steps in turn** (`steps_in_turn`), and so they are valid
//! (`lemma_records_ok`, the core's `invocations_ok`): each step is in one record, its parents are
//! in that record or an earlier one, and every name in a record is a step of that record or an
//! earlier one.
//!
//! The session fixes a record's steps, plan, arguments and names before it submits the record. So
//! this holds for an idle session, with a record in flight, and after a record that failed half
//! way, which is then the last. A record that reached no log is not in the run, and neither are its
//! steps. A record may run no step (a table update), and it names no step that has no record.
//!
//! The form of each record (its plan's units, back to back) and that it starts where the one before
//! it ends come from the definition of the plan invocations (`written`). The plan verifier shows
//! that no step is padding (`verified`).
//!
//! `r` is the run with the trace in it. `steps_in_turn` reads neither the trace nor the records'
//! memories. So the session shows it for the run that it keeps, and it holds for the run with the
//! trace too (`lemma_in_turn_same`).
pub mod cut_whole;
#[cfg(verus_keep_ghost)]
use super::steps_took::steps_ran;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run, written};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// How many steps the records before record `k` run: the number of record `k`'s first step.
pub closed spec fn first_step(rs: Seq<PlanInvocation>, k: int) -> nat
    decreases k,
{
    if k <= 0 {
        0
    } else {
        first_step(rs, k - 1) + rs[k - 1].steps.len()
    }
}

/// **The records take the run's steps in turn**: the steps of a record are numbered consecutively
/// from where the record before it stopped, and together the records have all steps of the run. A
/// record names only its own steps and earlier ones, and a record that runs a step runs all steps
/// that are computed together with it.
#[verifier::opaque]
pub closed spec fn steps_in_turn(r: Run) -> bool {
    &&& r.step_graph.steps.len() == first_step(r.invocations, r.invocations.len() as int)
    &&& forall|k: int, i: int|
        0 <= k < r.invocations.len() && 0 <= i < r.invocations[k].steps.len()
            ==> #[trigger] r.invocations[k].steps[i] == StepId(
            first_step(r.invocations, k) + i as nat,
        )
    &&& forall|k: int, key: ItemKey|
        0 <= k < r.invocations.len() && #[trigger] r.invocations[k].names.contains_key(key)
            ==> r.invocations[k].names[key].0 < first_step(r.invocations, k + 1)
    &&& forall|k: int, i: int|
        0 <= k < r.invocations.len() && 0 <= i < r.invocations[k].steps.len() ==> first_step(
            r.invocations,
            k,
        ) + i <= #[trigger] last_at(r, k, i) < first_step(r.invocations, k + 1)
}

/// The number of the last step that is computed together with step `i` of record `k`.
// verus-lint: allow(no-new-open-spec): one lookup, which steps_in_turn is triggered on
pub open spec fn last_at(r: Run, k: int, i: int) -> nat {
    r.step_graph.steps[r.invocations[k].steps[i].0 as int].last.0
}

/// **A record that runs a step runs the last one that is computed together with it.**
pub proof fn lemma_record_whole(r: Run, k: int, s: StepId)
    requires
        steps_in_turn(r),
        in_invocation(r, k, s),
    ensures
        s.0 < r.step_graph.steps.len() && in_invocation(r, k, r.step_graph.steps[s.0 as int].last),
{
    lemma_in_part(r, k, s);
    reveal(steps_in_turn);
    let i = choose|i: int| 0 <= i < r.invocations[k].steps.len() && r.invocations[k].steps[i] == s;
    let n = last_at(r, k, i);
    assert(r.step_graph.steps[s.0 as int].last.0 == n);
    let j = n - first_step(r.invocations, k);
    assert(0 <= j < r.invocations[k].steps.len());
    assert(r.invocations[k].steps[j] == StepId(first_step(r.invocations, k) + j as nat));
}

/// The run's step graph has at least the steps of each record.
pub(crate) proof fn lemma_step_graph_holds(r: Run, k: int)
    requires
        steps_in_turn(r),
        0 <= k < r.invocations.len(),
    ensures
        r.step_graph.steps.len() >= r.invocations[k].steps.len(),
{
    reveal(steps_in_turn);
    lemma_first_grows(r.invocations, k + 1, r.invocations.len() as int);
}

/// The first step of a later record has no smaller number.
proof fn lemma_first_grows(rs: Seq<PlanInvocation>, j: int, k: int)
    requires
        j <= k,
    ensures
        first_step(rs, j) <= first_step(rs, k),
    decreases k - j,
{
    if j < k {
        lemma_first_grows(rs, j, k - 1);
    }
}

/// `first_step` reads only how many steps each earlier record runs.
proof fn lemma_first_same(a: Seq<PlanInvocation>, b: Seq<PlanInvocation>, k: int)
    requires
        k <= a.len() && k <= b.len(),
        forall|j: int| 0 <= j < k ==> (#[trigger] a[j]).steps.len() == b[j].steps.len(),
    ensures
        first_step(a, k) == first_step(b, k),
    decreases k,
{
    if k > 0 {
        lemma_first_same(a, b, k - 1);
        assert(a[k - 1].steps.len() == b[k - 1].steps.len());
    }
}

/// The number of a step that record `k` runs is in that record's range.
proof fn lemma_in_part(r: Run, k: int, s: StepId)
    requires
        steps_in_turn(r),
        in_invocation(r, k, s),
    ensures
        first_step(r.invocations, k) <= s.0 < first_step(r.invocations, k + 1)
            <= r.step_graph.steps.len(),
{
    reveal(steps_in_turn);
    let i = choose|i: int| 0 <= i < r.invocations[k].steps.len() && r.invocations[k].steps[i] == s;
    assert(r.invocations[k].steps[i] == StepId(first_step(r.invocations, k) + i as nat));
    lemma_first_grows(r.invocations, k + 1, r.invocations.len() as int);
}

/// **A step that one of the first `n` records runs is among the steps that they run together**,
/// counted on the session's own list.
pub proof fn lemma_step_ran(r: Run, l: Seq<SubmittedInvocation>, n: int, k: int, s: StepId)
    requires
        steps_in_turn(r),
        in_invocation(r, k, s),
        0 <= k < n <= l.len() && l.len() == r.invocations.len(),
        forall|j: int| 0 <= j < l.len() ==> (#[trigger] l[j]).steps == r.invocations[j].steps,
    ensures
        s.0 < steps_ran(l.take(n)),
{
    lemma_in_part(r, k, s);
    lemma_first_grows(r.invocations, k + 1, n);
    lemma_first_ran(r, l, n);
}

/// **The steps of record `k` start where those of the records before it end**, counted on the
/// session's own list.
pub proof fn lemma_steps_are(r: Run, l: Seq<SubmittedInvocation>, k: int)
    requires
        steps_in_turn(r),
        0 <= k < l.len() && l.len() == r.invocations.len(),
        forall|j: int| 0 <= j < l.len() ==> (#[trigger] l[j]).steps == r.invocations[j].steps,
    ensures
        l[k].steps == Seq::new(
            l[k].steps.len(),
            |i: int| StepId((steps_ran(l.take(k)) + i) as nat),
        ),
{
    reveal(steps_in_turn);
    lemma_first_ran(r, l, k);
    assert(l[k].steps == r.invocations[k].steps);
    assert(l[k].steps =~= Seq::new(
        l[k].steps.len(),
        |i: int| StepId((steps_ran(l.take(k)) + i) as nat),
    ));
}

/// **A record names only steps of the run.**
pub proof fn lemma_name_ran(r: Run, k: int, key: ItemKey)
    requires
        steps_in_turn(r),
        0 <= k < r.invocations.len() && r.invocations[k].names.contains_key(key),
    ensures
        r.invocations[k].names[key].0 < r.step_graph.steps.len(),
{
    reveal(steps_in_turn);
    lemma_first_grows(r.invocations, k + 1, r.invocations.len() as int);
}

/// The first step of record `n` is the number of steps that the records before it run.
proof fn lemma_first_ran(r: Run, l: Seq<SubmittedInvocation>, n: int)
    requires
        0 <= n <= l.len() && l.len() == r.invocations.len(),
        forall|j: int| 0 <= j < l.len() ==> (#[trigger] l[j]).steps == r.invocations[j].steps,
    ensures
        first_step(r.invocations, n) == steps_ran(l.take(n)),
    decreases n,
{
    if n > 0 {
        lemma_first_ran(r, l, n - 1);
        assert(l.take(n).drop_last() =~= l.take(n - 1));
        assert(l.take(n).last() == l[n - 1]);
    }
}

/// A step before record `n`'s first one belongs to an earlier record.
proof fn lemma_has_record(r: Run, n: int, s: StepId) -> (k: int)
    requires
        steps_in_turn(r),
        0 <= n <= r.invocations.len(),
        s.0 < first_step(r.invocations, n),
    ensures
        0 <= k < n,
        in_invocation(r, k, s),
    decreases n,
{
    if s.0 < first_step(r.invocations, n - 1) {
        lemma_has_record(r, n - 1, s)
    } else {
        reveal(steps_in_turn);
        let i = s.0 - first_step(r.invocations, n - 1);
        assert(r.invocations[n - 1].steps[i] == s);
        n - 1
    }
}

/// **The records and the run's step graph have the same steps**, each in some record. It follows
/// from `steps_in_turn`, for a proof outside this module.
pub proof fn lemma_same_steps(r: Run)
    requires
        steps_in_turn(r),
    ensures
        forall|k: int, s: StepId| #[trigger]
            in_invocation(r, k, s) ==> s.0 < r.step_graph.steps.len(),
        forall|s: StepId| s.0 < r.step_graph.steps.len() ==> #[trigger] step_has_invocation(r, s),
        forall|k: int, k2: int, s: StepId| #[trigger]
            in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s) ==> k == k2,
{
    assert forall|k: int, k2: int, s: StepId| #[trigger]
        in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s) implies k == k2 by {
        lemma_parts_apart(r, k, k2, s, s);
    }
    assert forall|k: int, s: StepId| #[trigger] in_invocation(r, k, s) implies s.0
        < r.step_graph.steps.len() by {
        lemma_in_part(r, k, s);
    }
    assert(r.step_graph.steps.len() == first_step(r.invocations, r.invocations.len() as int)) by {
        reveal(steps_in_turn);
    }
    assert forall|s: StepId| s.0 < r.step_graph.steps.len() implies #[trigger] step_has_invocation(
        r,
        s,
    ) by {
        let k = lemma_has_record(r, r.invocations.len() as int, s);
        assert(in_invocation(r, k, s));
    }
}

/// Of two records, the one with the smaller step is no later.
proof fn lemma_parts_apart(r: Run, k: int, k2: int, s: StepId, s2: StepId)
    requires
        steps_in_turn(r),
        in_invocation(r, k, s),
        in_invocation(r, k2, s2),
    ensures
        k < k2 ==> s.0 < s2.0,
        s == s2 ==> k == k2,
{
    lemma_in_part(r, k, s);
    lemma_in_part(r, k2, s2);
    if k < k2 {
        lemma_first_grows(r.invocations, k + 1, k2);
    } else if k2 < k {
        lemma_first_grows(r.invocations, k2 + 1, k);
    }
}

/// If the graph has no padding stage, no step is padding, as the step graph's padding rule asks.
proof fn lemma_unpadded(d: Deployment, r: Run)
    requires
        operator_graph_shape_ok(optimized_graph(d)),
        d.reference_graph.padding.pad is None,
    ensures
        step_graph_pads_ok(optimized_graph(d), r.step_graph),
        forall|s: StepId| !#[trigger] is_pad(optimized_graph(d), r.step_graph, s),
{
    lemma_derive_fields(d.reference_graph, d.cert);
    assert forall|s: StepId, e: EdgeId|
        #![trigger parent(r.step_graph, s, e)]
        s.0 < r.step_graph.steps.len() implies step_pads_ok(
        optimized_graph(d),
        r.step_graph,
        s,
        e,
    ) by {
        assert(!optimized_graph(d).padding.padded.contains_key(e));
    }
}

/// **Records that take the run's steps in turn are valid**, including one in flight and one that
/// failed half way. The session gives `step_graph_wf`. `l` is the list of submitted records that
/// the plan invocations are written from. The first two premises come from the accepted plan
/// (`verified`).
pub proof fn lemma_records_ok(
    d: Deployment,
    r: Run,
    l: Seq<SubmittedInvocation>,
    bodies: BodyValues,
)
    requires
        admissible_data(d.reference_graph, d.cert),
        d.reference_graph.padding.pad is None,
        step_graph_wf(r.step_graph),
        steps_in_turn(r),
        plans_run(d, l),
        r.invocations == written(d, l, r.trace, bodies),
    ensures
        invocations_ok(d, r),
{
    lemma_written_shape(d, l, r.trace, bodies);
    let n = r.invocations.len() as int;
    lemma_unpadded(d, r);
    assert(r.step_graph.steps.len() == first_step(r.invocations, n)) by {
        reveal(steps_in_turn);
    }
    assert forall|s: StepId| s.0 < r.step_graph.steps.len() implies #[trigger] step_has_invocation(
        r,
        s,
    ) by {
        let k = lemma_has_record(r, n, s);
        assert(in_invocation(r, k, s));
    }
    assert forall|k: int, k2: int, s: StepId| #[trigger]
        in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s) implies k == k2 by {
        lemma_parts_apart(r, k, k2, s, s);
    }
    assert forall|k: int, s: StepId| #[trigger] in_invocation(r, k, s) implies s.0
        < r.step_graph.steps.len() && parents_not_later(r, k, s) by {
        lemma_in_part(r, k, s);
        assert forall|e: EdgeId|
            #![trigger parent(r.step_graph, s, e)]
            match parent(r.step_graph, s, e) {
                Some(p) => forall|k2: int| #[trigger] in_invocation(r, k2, p) ==> k2 <= k,
                None => true,
            } by {
            if let Some(p) = parent(r.step_graph, s, e) {
                assert forall|k2: int| #[trigger] in_invocation(r, k2, p) implies k2 <= k by {
                    lemma_parts_apart(r, k, k2, s, p);
                }
            }
        }
    }
    assert forall|k: int, k2: int, s: StepId, s2: StepId| #[trigger]
        in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s2) && k < k2 implies s.0
        < s2.0 by {
        lemma_parts_apart(r, k, k2, s, s2);
    }
    assert(groups_in_one_invocation(optimized_graph(d), r)) by {
        reveal(groups_in_one_invocation);
        reveal(runs_last_of_group);
        assert forall|k: int, s: StepId| #[trigger] in_invocation(r, k, s) implies in_invocation(
            r,
            k,
            r.step_graph.steps[s.0 as int].last,
        ) by {
            lemma_record_whole(r, k, s);
        }
    }
    assert(names_below_later(r)) by {
        reveal(names_below_later);
        assert forall|k: int, k2: int, key: ItemKey, s2: StepId|
            0 <= k < k2 && #[trigger] r.invocations[k].names.contains_key(key)
                && #[trigger] in_invocation(r, k2, s2) implies r.invocations[k].names[key].0
            < s2.0 by {
            reveal(steps_in_turn);
            lemma_in_part(r, k2, s2);
            lemma_first_grows(r.invocations, k + 1, k2);
        }
    }
    assert forall|k: int, key: ItemKey|
        0 <= k < r.invocations.len() && #[trigger] r.invocations[k].names.contains_key(
            key,
        ) implies exists|k2: int|
        k2 <= k && #[trigger] in_invocation(r, k2, r.invocations[k].names[key]) by {
        reveal(steps_in_turn);
        let k2 = lemma_has_record(r, k + 1, r.invocations[k].names[key]);
        assert(k2 <= k && in_invocation(r, k2, r.invocations[k].names[key]));
    }
}

// ---------------------------------------------------------------- How a session keeps it
/// A run without steps or records.
pub proof fn lemma_in_turn_none(r: Run)
    requires
        r.step_graph.steps.len() == 0,
        r.invocations.len() == 0,
    ensures
        steps_in_turn(r),
{
    reveal(steps_in_turn);
}

/// **A run with one more record**: the record runs exactly the steps that the run gains, in order,
/// or none, and it names only steps that the run then has. The records before it keep their steps
/// and names.
pub proof fn lemma_in_turn_added(r0: Run, r1: Run)
    requires
        steps_in_turn(r0),
        r1.invocations.len() == r0.invocations.len() + 1,
        forall|k: int|
            0 <= k < r0.invocations.len() ==> (#[trigger] r1.invocations[k]).steps
                == r0.invocations[k].steps && r1.invocations[k].names == r0.invocations[k].names,
        r1.step_graph.steps.len() == r0.step_graph.steps.len() + r1.invocations.last().steps.len(),
        forall|i: int|
            0 <= i < r1.invocations.last().steps.len() ==> #[trigger] r1.invocations.last().steps[i]
                == StepId((r0.step_graph.steps.len() + i) as nat),
        forall|key: ItemKey| #[trigger]
            r1.invocations.last().names.contains_key(key) ==> r1.invocations.last().names[key].0
                < r1.step_graph.steps.len(),
        r0.step_graph.steps.is_prefix_of(r1.step_graph.steps),
        // Each new step is computed together with new steps only.
        forall|i: int|
            r0.step_graph.steps.len() <= i < r1.step_graph.steps.len() ==> i <= (
            #[trigger] r1.step_graph.steps[i]).last.0 < r1.step_graph.steps.len(),
    ensures
        steps_in_turn(r1),
{
    reveal(steps_in_turn);
    let n = r0.invocations.len() as int;
    assert forall|k: int| 0 <= k <= n implies #[trigger] first_step(r1.invocations, k)
        == first_step(r0.invocations, k) by {
        lemma_first_same(r1.invocations, r0.invocations, k);
    }
    assert(first_step(r1.invocations, n + 1) == first_step(r1.invocations, n)
        + r1.invocations[n].steps.len());
    assert forall|k: int, i: int|
        0 <= k < r1.invocations.len() && 0 <= i
            < r1.invocations[k].steps.len() implies #[trigger] r1.invocations[k].steps[i] == StepId(
        first_step(r1.invocations, k) + i as nat,
    ) by {
        if k < n {
            assert(r1.invocations[k].steps[i] == r0.invocations[k].steps[i]);
        } else {
            assert(r1.invocations.last().steps[i] == StepId(
                (r0.step_graph.steps.len() + i) as nat,
            ));
        }
    }
    assert forall|k: int, key: ItemKey|
        0 <= k < r1.invocations.len() && #[trigger] r1.invocations[k].names.contains_key(
            key,
        ) implies r1.invocations[k].names[key].0 < first_step(r1.invocations, k + 1) by {
        if k < n {
            assert(r0.invocations[k].names.contains_key(key));
        } else {
            assert(r1.invocations.last().names.contains_key(key));
        }
    }
    assert forall|k: int, i: int|
        0 <= k < r1.invocations.len() && 0 <= i < r1.invocations[k].steps.len() implies first_step(
        r1.invocations,
        k,
    ) + i <= #[trigger] last_at(r1, k, i) < first_step(r1.invocations, k + 1) by {
        assert(r1.invocations[k].steps[i] == StepId(first_step(r1.invocations, k) + i as nat));
        if k < n {
            lemma_first_grows(r0.invocations, k + 1, n);
            assert(first_step(r0.invocations, k + 1) == first_step(r0.invocations, k)
                + r0.invocations[k].steps.len());
            assert(first_step(r1.invocations, k + 1) == first_step(r0.invocations, k + 1));
            let x = first_step(r0.invocations, k) + i;
            assert(r1.step_graph.steps.subrange(0, r0.step_graph.steps.len() as int)[x]
                == r1.step_graph.steps[x]);
            assert(r0.step_graph.steps[x] == r1.step_graph.steps[x]);
            assert(last_at(r0, k, i) == last_at(r1, k, i));
        }
    }
}

/// `steps_in_turn` reads only which of the run's steps are computed together, and the steps and
/// names of its records. The steps' parents, the trace and the records' memories may differ.
pub proof fn lemma_in_turn_same(r0: Run, r1: Run)
    requires
        steps_in_turn(r0),
        r1.step_graph.steps.len() == r0.step_graph.steps.len() && forall|i: int|
            0 <= i < r0.step_graph.steps.len() ==> (#[trigger] r1.step_graph.steps[i]).last
                == r0.step_graph.steps[i].last,
        r1.invocations.len() == r0.invocations.len(),
        forall|k: int|
            0 <= k < r0.invocations.len() ==> (#[trigger] r1.invocations[k]).steps
                == r0.invocations[k].steps && r1.invocations[k].names == r0.invocations[k].names,
    ensures
        steps_in_turn(r1),
{
    reveal(steps_in_turn);
    assert forall|k: int| 0 <= k <= r0.invocations.len() implies #[trigger] first_step(
        r1.invocations,
        k,
    ) == first_step(r0.invocations, k) by {
        lemma_first_same(r1.invocations, r0.invocations, k);
    }
    assert forall|k: int, i: int|
        0 <= k < r1.invocations.len() && 0 <= i
            < r1.invocations[k].steps.len() implies #[trigger] r1.invocations[k].steps[i] == StepId(
        first_step(r1.invocations, k) + i as nat,
    ) by {
        assert(r1.invocations[k].steps[i] == r0.invocations[k].steps[i]);
    }
    assert forall|k: int, key: ItemKey|
        0 <= k < r1.invocations.len() && #[trigger] r1.invocations[k].names.contains_key(
            key,
        ) implies r1.invocations[k].names[key].0 < first_step(r1.invocations, k + 1) by {
        assert(r0.invocations[k].names.contains_key(key));
    }
    assert forall|k: int, i: int|
        0 <= k < r1.invocations.len() && 0 <= i < r1.invocations[k].steps.len() implies first_step(
        r1.invocations,
        k,
    ) + i <= #[trigger] last_at(r1, k, i) < first_step(r1.invocations, k + 1) by {
        assert(r1.invocations[k].steps == r0.invocations[k].steps);
        lemma_first_grows(r0.invocations, k + 1, r0.invocations.len() as int);
        assert(r0.invocations[k].steps[i] == StepId(first_step(r0.invocations, k) + i as nat));
        assert(first_step(r0.invocations, k + 1) == first_step(r0.invocations, k)
            + r0.invocations[k].steps.len());
        assert(last_at(r0, k, i) == last_at(r1, k, i));
        assert(first_step(r1.invocations, k + 1) == first_step(r0.invocations, k + 1));
    }
}

/// **The steps of the first `k` records are whole**: no group of steps that are computed together
/// extends past the last of them.
pub proof fn lemma_floor_whole(r: Run, k: int)
    requires
        steps_in_turn(r),
        0 <= k <= r.invocations.len(),
    ensures
        first_step(r.invocations, k) <= r.step_graph.steps.len(),
        forall|i: int|
            0 <= i < first_step(r.invocations, k) ==> (#[trigger] r.step_graph.steps[i]).last.0
                < first_step(r.invocations, k),
{
    lemma_first_grows(r.invocations, k, r.invocations.len() as int);
    reveal(steps_in_turn);
    assert forall|i: int| 0 <= i < first_step(r.invocations, k) implies (
    #[trigger] r.step_graph.steps[i]).last.0 < first_step(r.invocations, k) by {
        let s = StepId(i as nat);
        let k2 = lemma_has_record(r, k, s);
        lemma_first_grows(r.invocations, k2 + 1, k);
        let j = choose|j: int|
            0 <= j < r.invocations[k2].steps.len() && r.invocations[k2].steps[j] == s;
        assert(last_at(r, k2, j) < first_step(r.invocations, k2 + 1));
    }
}

} // verus!
