//! **How many draft tokens a row of a plan invocation may have**, derived from what the plan states
//! about the recurrent states that it finds and leaves. A rejected draft token sends its request
//! back to the state after the last accepted token. So a plan takes `n` draft tokens in a row only
//! if it keeps, of each state, the one after each of the row's first `n + 1` steps, wherever the
//! row stands in the batch.
//!
//! A plan that also takes pieces of prompts keeps, of a longer piece, only the state after its last
//! step (`state_slots_per_request`).
use super::names::one_step_back;
use super::{BuildError, PlanOut, PlanRole};
use coral_plan_schema::data::{
    AffineWire, AssertWire, LinearWire, PlanWire, TargetWire, ViewWire, WordWire,
};
use coral_plan_schema::kernel::BatchBucketWire;

/// The constant `constant`, without terms.
pub(super) fn number(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The table word by which `t` names step `j` of its row. `None`: `t` names the step in another
/// way.
pub(super) fn word(t: &TargetWire, j: i64) -> Option<&WordWire> {
    match &t.index.words[..] {
        [(1, w)] if t.index.linear == number(j) => Some(w),
        _ => None,
    }
}

/// Whether `fact` states the state after step `j` of every row that has such a step, where the word
/// `start` says where the row's steps begin. The state must be whole and in the store of `found`,
/// and the only guard allowed is the one that leaves out rows that are too short.
fn keeps(
    fact: &AssertWire,
    (view, found): (&ViewWire, &TargetWire),
    start: &WordWire,
    j: i64,
) -> bool {
    let AssertWire::Stores { view: left, target } = fact else {
        return false;
    };
    let mut next = start.clone();
    next.index.constant += 1;
    let there = AffineWire {
        linear: number(-1 - j),
        words: vec![(1, next), (-1, start.clone())],
    };
    let store = |v: &ViewWire| v.cells.first().map(|c| c.buffer);
    target.node == found.node
        && target.group
            == AffineWire {
                linear: number(-2),
                words: vec![],
            }
        && word(target, j) == Some(start)
        && target.element == found.element
        && target.pin.is_none()
        && left.bounds == view.bounds
        && store(left) == store(view)
        && left.guards.iter().all(|g| *g == there)
}

/// Whether the two are the same, with their words in any order.
fn same(a: &AffineWire, b: &AffineWire) -> bool {
    let holds = |x: &AffineWire, y: &AffineWire| x.words.iter().all(|w| y.words.contains(w));
    a.linear == b.linear && a.words.len() == b.words.len() && holds(a, b) && holds(b, a)
}

/// **How many places for a state each request has, in a plan that takes pieces of prompts beside
/// rows with an emitted token and draft tokens**, by what `plan` states about the state that it
/// finds as `found`. `None`: it does not state the whole rule. For a request with `n` steps and `K`
/// places, where `has` is 1 if it has a state from before and 0 if not, the rule is:
/// - place `j < K - 1` has the state after its step `j`, if `j + 1 <= n` and `n <= K has`;
/// - the last place has the state after its last step, if `n >= (K - 1) has + 1`.
///
/// So a request that has a state and at most `K` steps keeps the state after each step, and any
/// other request keeps the last one. Without one of the guards, a request would have no state to
/// continue from, or two states would be stated for one place. So a plan that states only a part of
/// the rule counts as stating nothing.
pub(super) fn state_slots_per_request(
    plan: &PlanWire,
    (view, found): (&ViewWire, &TargetWire),
) -> Option<u64> {
    let at = word(found, 0)?;
    let stores = plan.exit.iter().filter_map(|a| match a {
        AssertWire::Stores { view, target } => Some((view, target)),
        _ => None,
    });
    let facts: Vec<(&ViewWire, &TargetWire)> =
        stores.filter(|(_, t)| t.node == found.node).collect();
    let places = i64::try_from(facts.len()).ok().filter(|n| *n > 1)?;
    // The plan invocation finds the tables in the host's block and leaves them in the device's, at
    // the same place in the block.
    let mut starts = facts.iter().filter_map(|(_, t)| word(t, 0));
    let start = starts.find(|w| (&w.index, &w.kind) == (&at.index, &at.kind))?;
    let staged = view.guards.iter().find_map(|g| match &g.words[..] {
        [(1, w)] if g.linear == number(-1) => Some(w),
        _ => None,
    })?;
    // In the device's block too, the word that says whether there is a state from before must be in
    // the same buffer as the starts exactly where it is in the host's. Before the blocks are laid
    // out, each table is a buffer of its own.
    let beside = |w: &WordWire| {
        (&w.index, &w.kind) == (&staged.index, &staged.kind)
            && (w.buffer == start.buffer) == (staged.buffer == at.buffer)
    };
    let mut words = facts[0].0.guards.iter().flat_map(|g| &g.words);
    let has = words
        .find(|(by, w)| *by == places && beside(w))
        .map(|(_, w)| w.clone())?;
    let mut next = start.clone();
    next.index.constant += 1;
    let of = |c, words| AffineWire {
        linear: number(c),
        words,
    };
    let short = of(
        0,
        vec![
            (1, start.clone()),
            (places, has.clone()),
            (-1, next.clone()),
        ],
    );
    let store = |v: &ViewWire| v.cells.first().map(|c| c.buffer);
    let says = |j: i64, step: (&WordWire, i64), guards: &[AffineWire]| {
        let (v, t) = facts.get(usize::try_from(j).ok()?)?;
        let own = t.group == of(-2, vec![]) && t.element == found.element && t.pin.is_none();
        let there =
            v.bounds == view.bounds && store(v) == store(view) && word(t, step.1) == Some(step.0);
        let guarded =
            v.guards.len() == guards.len() && v.guards.iter().zip(guards).all(|(a, b)| same(a, b));
        (own && there && guarded).then_some(())
    };
    for j in 0..places - 1 {
        let runs = of(-1 - j, vec![(1, next.clone()), (-1, start.clone())]);
        says(j, (start, j), &[runs, short.clone()])?;
    }
    let last = of(
        -1,
        vec![(1, next.clone()), (-1, start.clone()), (1 - places, has)],
    );
    says(places - 1, (&next, -1), &[last])?;
    u64::try_from(places).ok()
}

/// The most draft tokens that a row may have by the states of `plan`. `None`: it has no state, so
/// the states set no bound.
fn by_states(plan: &PlanWire) -> Option<u64> {
    let found = plan.entry.iter().filter_map(|a| match a {
        AssertWire::Stores { view, target } if one_step_back(target) => Some((view, target)),
        _ => None,
    });
    let kept = found.map(|f| {
        // A state named by its row alone belongs to rows of one step.
        let Some(at) = word(f.1, 0) else { return 1 };
        if let Some(places) = state_slots_per_request(plan, f) {
            return places;
        }
        let count = |w| {
            (0..)
                .take_while(|j| plan.exit.iter().any(|a| keeps(a, f, w, *j)))
                .count() as u64
        };
        // The plan invocation finds the table in the host's block and leaves it in the device's, at
        // the same place in the block.
        let first = plan.exit.iter().filter_map(|a| match a {
            AssertWire::Stores { target, .. } if target.node == f.1.node => word(target, 0),
            _ => None,
        });
        first
            .filter(|w| (&w.index, &w.kind) == (&at.index, &at.kind))
            .map(count)
            .max()
            .unwrap_or(0)
    });
    kept.min().map(|n| n.saturating_sub(1))
}

/// The most draft tokens that a row may have in a plan of the class `bucket` whose model has no
/// recurrent state, where the rule keeps up to `width` steps of a request in one plan invocation. A
/// class with as many steps as requests takes none: it is for one step of each request, and its
/// kernels may rely on that.
pub(super) fn without_states(bucket: BatchBucketWire, width: u64) -> u64 {
    if bucket.requests == bucket.tokens {
        return 0;
    }
    width.min(bucket.tokens).saturating_sub(1)
}

/// The same for `plan`, by the states that it finds and leaves too.
pub(super) fn max_draft_tokens(plan: &PlanWire, bucket: BatchBucketWire, width: u64) -> u64 {
    let steps = without_states(bucket, width);
    by_states(plan).map_or(steps, |n| n.min(steps))
}

/// The most draft tokens that a row may have by the outputs for which `plan` has room, in the class
/// `rows`: a row with `n` draft tokens gives `n + 1` outputs, and every request may have such a
/// row. `None`: each step may give an output, so the outputs set no bound.
fn by_outputs(plan: &PlanWire, bucket: BatchBucketWire) -> Option<u64> {
    // The most requests of a plan invocation, and the most outputs.
    let most = |at: usize| {
        plan.frame
            .params
            .get(at)
            .and_then(|(_, most)| u64::try_from(*most).ok())
            .unwrap_or(0)
    };
    let (requests, outputs) = (most(2), most(3));
    (outputs < bucket.tokens).then(|| (outputs / requests.max(1)).saturating_sub(1))
}

/// Checks what `out` says about draft tokens against the facts of `plans`. Refused: a plan for
/// which `out` says more than its class has steps for, than its states allow, or than it has room
/// for outputs; a plan that serves no request and for which `out` says any; and a list of plans
/// that is not as long as `out`.
pub fn check_draft_tokens(plans: &[PlanWire], out: &[PlanOut]) -> Result<(), BuildError> {
    if plans.len() != out.len() {
        return Err(BuildError::PlanCount {
            plans: plans.len(),
            out: out.len(),
        });
    }
    for (plan, (p, o)) in plans.iter().zip(out).enumerate() {
        let most = match o.role {
            PlanRole::Serving(bucket) => {
                let most = max_draft_tokens(p, bucket, u64::MAX);
                by_outputs(p, bucket).map_or(most, |room| room.min(most))
            }
            PlanRole::Load
            | PlanRole::Update { .. }
            | PlanRole::Value(_)
            | PlanRole::Using(_)
            | PlanRole::Proposes { .. }
            | PlanRole::MovesPages { .. }
            | PlanRole::MovesState { .. } => 0,
        };
        if o.draft_tokens > most {
            return Err(BuildError::DraftTokens {
                plan,
                says: o.draft_tokens,
                most,
            });
        }
    }
    Ok(())
}
