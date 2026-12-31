//! **Cuts a batch with prompt tokens to a smaller step class, by measured times**, for a loop that
//! keeps its requests by slot: the rule of `src/classes.rs`, over [`pack_batch`].
use super::mix::shape;
use super::{pack_batch, RequestAsk};
use crate::classes::{Prompt, Scratch, Times};
use super::Dealing;
use coral_runtime_requests::PlanLimits;
use std::num::NonZeroU32;

/// Brings a batch's time of `us` microseconds, with `before` tokens in front of its prompt tokens,
/// to what it would be with none in front, if `doubles_at` such tokens double the time. The time
/// grows with the text in front because attention reads all of it.
fn behind_none(us: u64, before: u32, doubles_at: NonZeroU32) -> u64 {
    let all = u128::from(doubles_at.get());
    u64::try_from(u128::from(us) * all / (all + u128::from(before))).unwrap_or(u64::MAX)
}

/// The times of a server's batches by their step class, and buffers for the rule, kept from call to
/// call.
#[derive(Default)]
pub struct ByTimes {
    /// As measured, for the reported counts.
    times: Times,
    /// Each brought to what it would be with no text in front, for the choice. Without this the
    /// class that ended a long prompt would look slow to the next prompt, which begins in another
    /// class, and all of that prompt would go in by the smaller class, though two of its batches
    /// take longer than one of the larger.
    level: Times,
    /// How many tokens in front of its prompt tokens double a batch's time ([`behind_none`]), as
    /// measured with a model on a card. `None`: batches are not cut by time.
    doubles_at: Option<NonZeroU32>,
    scratch: Scratch,
    trial: Vec<u32>,
}

impl ByTimes {
    /// No times yet. `doubles_at`: how many tokens in front of its prompt tokens double a batch's
    /// time. With it the times choose the class; without it they are only reported.
    pub fn new(doubles_at: Option<NonZeroU32>) -> Self {
        ByTimes {
            doubles_at,
            ..ByTimes::default()
        }
    }

    /// With the times `level` for the choice.
    #[cfg(test)]
    pub(crate) fn of(level: Times) -> Self {
        ByTimes {
            level,
            ..ByTimes::default()
        }
    }

    /// Whether the times choose the class.
    pub fn cuts(&self) -> bool {
        self.doubles_at.is_some()
    }

    /// A batch of `plan` took `us` microseconds, and its prompt tokens had `before` tokens in
    /// front of them on average. Only plans that take prompts and their silent steps are timed.
    pub fn observe_step_time(&mut self, plan: &PlanLimits, us: u64, before: u32) {
        if plan.takes_silent_steps && plan.takes_prompts {
            self.times.observe_step_time(plan.max_steps, us);
            if let Some(doubles_at) = self.doubles_at {
                self.level
                    .observe_step_time(plan.max_steps, behind_none(us, before, doubles_at));
            }
        }
    }

    /// The steps of each class that has been measured, with its time in microseconds.
    pub fn all(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.times.all()
    }

    /// As [`pack_batch`], but a batch with prompt tokens gets fewer of them if a smaller class
    /// gives the oldest waiting prompt its first token clearly sooner. The running requests stay
    /// the same, and the oldest prompt is still in the batch.
    pub fn share<'a>(
        &mut self,
        n: usize,
        request: impl Fn(usize) -> RequestAsk<'a> + Copy,
        (plans, how): (&[Option<PlanLimits>], impl Into<Dealing>),
        takes: &mut Vec<u32>,
    ) -> Option<u32> {
        let k: Dealing = how.into();
        let whole = shape(
            pack_batch(n, request, plans, k, u32::MAX, takes),
            takes,
            request,
            plans,
        )?;
        if whole.tokens == 0 {
            return Some(whole.plan);
        }
        let asks = (0..n).map(request).filter(|r| r.runs && r.at < r.len);
        self.scratch.prompts.clear();
        self.scratch.prompts.extend(asks.map(|r| Prompt {
            taken: r.at,
            left: r.len - r.at,
        }));
        let requests = plans.get(whole.plan as usize)?.as_ref()?.max_requests;
        let cut = self
            .level
            .cap(
                whole.runs,
                (whole.class, requests),
                plans,
                k.knobs,
                &mut self.scratch,
            )
            .and_then(|cap| {
                let input = cap.checked_sub(whole.runs)?;
                let s = shape(
                    pack_batch(n, request, plans, k, input, &mut self.trial),
                    &self.trial,
                    request,
                    plans,
                )?;
                ((s.runs, s.first) == (whole.runs, whole.first) && s.class <= cap.into())
                    .then_some(s.plan)
            });
        if cut.is_some() {
            std::mem::swap(takes, &mut self.trial);
        }
        cut.or(Some(whole.plan))
    }
}
