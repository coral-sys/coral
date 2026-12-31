//! **How many prompt tokens go beside requests that already decode.** [`crate::pick`] fills a
//! batch with as many as fit. Then each running request waits for all
//! of them, and the step takes as long as its whole step class even if part of that is empty.
//! [`mixed`] starts from that batch and may choose a smaller one, with the same running requests,
//! the same oldest prompt and fewer prompt tokens. It never leaves the prompts out, so none waits
//! for ever.
//!
//! The serving loop applies the same rule with [`crate::active_requests::pack_batch_mixed`].
use crate::{pick_in, Asks, Choice, Knobs, Portion, Req};
use coral_runtime_requests::PlanLimits;

/// When a batch gets fewer prompt tokens than fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mix {
    /// The most steps of a batch, running requests and prompt tokens together, once `from`
    /// requests run in it. It does not apply if no batch within it keeps every running request and
    /// the oldest prompt.
    pub most: u32,
    /// The number of running requests from which on `most` applies.
    pub from: u32,
    /// A smaller class is chosen if it and the class of the next batch together have at least this
    /// many steps less than they would without the cut. This is asked only if the next batch can
    /// take all prompt tokens that wait. In a longer queue a cut only adds a batch later and saves
    /// nothing.
    pub saves: u32,
    /// No class of fewer steps than this is chosen to save steps.
    pub least: u32,
}

/// The running requests and the prompt tokens of `c`.
fn shape(c: &Choice) -> (u32, u32) {
    let mut runs = 0u32;
    let mut tokens = 0u32;
    for p in &c.parts {
        if p.input.is_some() {
            tokens += p.steps;
        } else {
            runs += p.steps;
        }
    }
    (runs, tokens)
}

fn first_prompt(c: &Choice) -> Option<u64> {
    c.parts
        .iter()
        .filter(|p| p.input.is_some())
        .map(|p| p.id)
        .min()
}

fn within_shape(
    runs: u32,
    first_id: Option<u64>,
    queue: &[Req],
    buckets: &[Option<PlanLimits>],
    k: Knobs,
    steps: u32,
    parts: Vec<Portion>,
) -> Result<Choice, Vec<Portion>> {
    let Some(input) = steps.checked_sub(runs) else {
        return Err(parts);
    };
    let c = pick_in(parts, queue, buckets, k, input)?;
    if shape(&c).0 == runs && first_prompt(&c) == first_id && c.bucket.max_steps <= u64::from(steps)
    {
        Ok(c)
    } else {
        Err(c.parts)
    }
}

/// The next batch by `m`. It differs from that of [`pick`](crate::pick) only if that one has both
/// prompt tokens and running requests.
pub fn mixed(queue: &[Req], buckets: &[Option<PlanLimits>], k: Knobs, m: Mix) -> Option<Choice> {
    let mut alt = Vec::new();
    mixed_in(Vec::new(), &mut alt, queue, buckets, k, m).ok()
}

/// As [`mixed`], reusing `parts` and `alt` across calls without heap allocations.
pub(crate) fn mixed_in(
    parts: Vec<Portion>,
    alt: &mut Vec<Portion>,
    queue: &[Req],
    buckets: &[Option<PlanLimits>],
    k: Knobs,
    m: Mix,
) -> Result<Choice, Vec<Portion>> {
    let whole = pick_in(parts, queue, buckets, k, u32::MAX)?;
    let (runs, tokens) = shape(&whole);
    if runs == 0 || tokens == 0 {
        return Ok(whole);
    }
    let first_id = first_prompt(&whole);
    let over = runs >= m.from && whole.bucket.max_steps > u64::from(m.most);
    let start = if over {
        match within_shape(
            runs,
            first_id,
            queue,
            buckets,
            k,
            m.most,
            std::mem::take(alt),
        ) {
            Ok(c) => {
                *alt = whole.parts;
                c
            }
            Err(buf) => {
                *alt = buf;
                whole
            }
        }
    } else {
        whole
    };
    // The prompt tokens of the whole queue, before this batch.
    let waits: u32 = queue
        .iter()
        .map(Req::remaining)
        .fold(0, u32::saturating_add);
    // The steps of `c` and of the next batch together. The next one runs the same requests, those
    // whose prompt ends in `c`, and all prompt tokens that are left. `None`: no plan takes all of
    // them.
    let both = |c: &Choice| {
        let ends = |id: u64, to: u32| queue.iter().any(|q| q.id == id && q.len == to);
        let done = c
            .parts
            .iter()
            .filter(|p| p.input.is_some_and(|lo| ends(p.id, lo + p.steps)))
            .count();
        let requests = runs.saturating_add(u32::try_from(done).unwrap_or(u32::MAX));
        let more = waits.saturating_sub(shape(c).1);
        let next = |silent: bool, steps: u32| {
            let asks = Asks {
                requests: requests + u32::from(more > 0),
                steps,
                draft_tokens: 0,
                silent,
                prompts: more > 0,
                answers: requests > 0,
            };
            let fit = buckets.iter().flatten().filter(|b| crate::fits(b, asks));
            fit.map(|b| b.max_steps).min()
        };
        Some(c.bucket.max_steps + next(more > 0, requests.saturating_add(more))?)
    };
    let Some(uncut) = both(&start) else {
        return Ok(start);
    };
    let mut best: Option<(u64, Choice)> = None;
    for b in buckets
        .iter()
        .flatten()
        .filter(|b| b.max_steps >= u64::from(m.least) && b.max_steps < start.bucket.max_steps)
    {
        let Ok(steps) = u32::try_from(b.max_steps) else {
            continue;
        };
        let c = match within_shape(
            runs,
            first_id,
            queue,
            buckets,
            k,
            steps,
            std::mem::take(alt),
        ) {
            Ok(c) => c,
            Err(buf) => {
                *alt = buf;
                continue;
            }
        };
        if c.bucket.max_steps < start.bucket.max_steps {
            if let Some(cost) = both(&c) {
                if best.as_ref().is_none_or(|(best_cost, _)| cost < *best_cost) {
                    if let Some((_, old)) = best.replace((cost, c)) {
                        *alt = old.parts;
                    }
                    continue;
                }
            }
        }
        *alt = c.parts;
    }
    match best {
        Some((steps, c)) if steps + u64::from(m.saves) <= uncut => {
            *alt = start.parts;
            Ok(c)
        }
        Some((_, c)) => {
            *alt = c.parts;
            Ok(start)
        }
        None => Ok(start),
    }
}
