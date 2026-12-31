//! **How many prompt tokens go beside requests that already decode**, for a loop that keeps its
//! requests by slot: the rule of [`crate::mixed`], over [`pack_batch`].
//!
//! A batch with as many prompt tokens as fit makes each running request
//! wait for all of them, and it takes as long as its whole step class even if half of that is
//! empty. So such a batch may get fewer prompt tokens, by [`Mix`]. It keeps the same running
//! requests and the same oldest prompt, so no prompt waits for ever. The batch is shared out once
//! more for each smaller class.
use super::{beside_a_prompt, pack_batch, Dealing, RequestAsk};
use crate::{fits, Asks, Mix};
use coral_runtime_requests::PlanLimits;

/// Buffers for the batches that are tried, kept from call to call.
#[derive(Clone, Debug, Default)]
pub struct MixRoom {
    trial: Vec<u32>,
    best: Vec<u32>,
}

/// The contents of a batch that was shared out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) plan: u32,
    /// The steps of its plan.
    pub(super) class: u64,
    /// Its running requests.
    pub(super) runs: u32,
    /// Its prompt tokens.
    pub(super) tokens: u32,
    /// The prompts whose last token is in it.
    ends: u32,
    /// The index of the request with its oldest prompt.
    pub(super) first: Option<usize>,
}

pub(super) fn shape<'a>(
    plan: Option<u32>,
    takes: &[u32],
    request: impl Fn(usize) -> RequestAsk<'a>,
    plans: &[Option<PlanLimits>],
) -> Option<Shape> {
    let plan = plan?;
    let class = plans.get(plan as usize)?.as_ref()?.max_steps;
    let mut s = Shape {
        plan,
        class,
        runs: 0,
        tokens: 0,
        ends: 0,
        first: None,
    };
    for (i, take) in takes.iter().enumerate().filter(|(_, t)| **t > 0) {
        let r = request(i);
        if r.at >= r.len {
            s.runs += take;
        } else {
            s.tokens += take;
            s.ends += u32::from(r.at + take >= r.len);
            s.first = s.first.or(Some(i));
        }
    }
    Some(s)
}

/// As [`pack_batch`], but a batch of running requests and prompt tokens may get fewer prompt
/// tokens, by `m`. In that batch too the steps of the running requests' draft tokens are kept free,
/// and only the oldest prompt's next piece goes before them. The tokens of requests that wait for a
/// request slot do not count, because the rule was measured that way.
pub fn pack_batch_mixed<'a>(
    n: usize,
    request: impl Fn(usize) -> RequestAsk<'a> + Copy,
    (plans, how, m): (&[Option<PlanLimits>], impl Into<Dealing>, Mix),
    takes: &mut Vec<u32>,
    room: &mut MixRoom,
) -> Option<u32> {
    let k: Dealing = how.into();
    let whole = shape(
        pack_batch(n, request, plans, k, u32::MAX, takes),
        takes,
        request,
        plans,
    )?;
    if whole.runs == 0 || whole.tokens == 0 {
        return Some(whole.plan);
    }
    let (_, kept) = beside_a_prompt((0..n).map(request).filter(|r| r.runs), plans);
    // The batch with at most `steps` steps, if it keeps every running request and has tokens of
    // the oldest prompt, which no later one may pass.
    let within = |steps: u64, takes: &mut Vec<u32>| {
        let left = u32::try_from(steps).ok()?.checked_sub(whole.runs)?;
        let input = left.saturating_sub(kept).max(left.min(k.knobs.grain));
        let s = shape(
            pack_batch(n, request, plans, k, input, takes),
            takes,
            request,
            plans,
        )?;
        ((s.runs, s.first) == (whole.runs, whole.first) && s.class <= steps).then_some(s)
    };
    let mut start = whole;
    if whole.runs >= m.from && whole.class > u64::from(m.most) {
        if let Some(s) = within(m.most.into(), &mut room.trial) {
            std::mem::swap(takes, &mut room.trial);
            start = s;
        }
    }
    let waits = (0..n)
        .map(|i| request(i).remaining())
        .fold(0, u32::saturating_add);
    // The steps of `s` and of the next batch together. The next one runs the same requests, those
    // whose prompt ends in `s`, and all prompt tokens that are left. `None`: no plan takes all of
    // them.
    let both = |s: &Shape| {
        let (requests, more) = (s.runs + s.ends, waits.saturating_sub(s.tokens));
        let left = more > 0;
        let x = Asks {
            requests: requests + u32::from(left),
            steps: requests.saturating_add(more),
            draft_tokens: 0,
            silent: left,
            prompts: left,
            answers: requests > 0,
        };
        Some(
            s.class
                + plans
                    .iter()
                    .flatten()
                    .filter(|p| fits(p, x))
                    .map(|p| p.max_steps)
                    .min()?,
        )
    };
    let Some(uncut) = both(&start) else {
        return Some(start.plan);
    };
    let mut best: Option<(u64, Shape)> = None;
    for p in plans
        .iter()
        .flatten()
        .filter(|p| p.max_steps >= m.least.into() && p.max_steps < start.class)
    {
        let Some(s) = within(p.max_steps, &mut room.trial) else {
            continue;
        };
        let Some(cost) =
            both(&s).filter(|c| s.class < start.class && best.is_none_or(|(b, _)| *c < b))
        else {
            continue;
        };
        best = Some((cost, s));
        std::mem::swap(&mut room.trial, &mut room.best);
    }
    match best {
        Some((cost, s)) if cost + u64::from(m.saves) <= uncut => {
            std::mem::swap(takes, &mut room.best);
            Some(s.plan)
        }
        _ => Some(start.plan),
    }
}
