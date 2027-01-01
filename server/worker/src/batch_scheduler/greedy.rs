//! **A second plan of a size, for steps that draw nothing** ([`GreedyTwins`]). A target may have
//! such a twin beside a plan: it takes the same batches, and its sampler only looks for the largest
//! logit, so it is quicker and right for no other request. The policy does not know the twins. It
//! picks a plan by size, and the twin goes in its place if every request that the batch gives a
//! token to is greedy.
//!
//! **Nothing rests on a note being right.** A twin asks of each batch that the settings in it are
//! those of a greedy request, and the session checks that before it launches anything. If a note is
//! wrong the batch is refused, its requests count as ones that draw from then on, and the full plan
//! takes them.
use super::BatchScheduler;
use crate::request_notes::RequestNotes;
use crate::BatchExecutor;
use coral_runtime_requests::PlanLimits;

/// The twins of a target, and which requests are greedy.
#[derive(Clone, Default)]
pub struct GreedyTwins {
    /// The number of a plan, and that of its twin.
    pub plans: Vec<(u32, u32)>,
    /// The requests whose tokens are the likeliest ones.
    pub requests: RequestNotes,
}

impl GreedyTwins {
    /// The twin of `plan`.
    fn twin(&self, plan: u32) -> Option<u32> {
        let of = |(full, twin): &(u32, u32)| (*full == plan).then_some(*twin);
        self.plans.iter().find_map(of)
    }

    /// The plan whose twin `plan` is.
    fn full(&self, plan: u32) -> Option<u32> {
        let of = |(full, twin): &(u32, u32)| (*twin == plan).then_some(*full);
        self.plans.iter().find_map(of)
    }
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Takes the twin of a plan for each batch that gives tokens to greedy requests alone. A plan
    /// of batches that read an auxiliary input may have one too, so [`Self::with_values`] goes
    /// before.
    ///
    /// # Errors
    /// A twin of a plan that this scheduler does not have, one that it has as a plan of its own, or
    /// a second one of the same plan; or a twin beside speculative decoding, whose batches judge
    /// tokens that no twin was made for.
    pub fn with_greedy_twins(mut self, of: GreedyTwins) -> Result<Self, String> {
        if self.passes.is_some() {
            return Err("a plan for greedy requests alone does not go with draft tokens".into());
        }
        let at = |plan: u32| {
            let of = |all: &[Option<PlanLimits>]| all.get(plan as usize).copied().flatten();
            of(&self.plans).or_else(|| of(self.values.plans()))
        };
        let mut sizes: Vec<Option<PlanLimits>> = vec![];
        for (i, (full, twin)) in of.plans.iter().enumerate() {
            let size = at(*full).ok_or_else(|| {
                format!("plan {twin} is the greedy twin of plan {full}, which takes no batch")
            })?;
            if at(*twin).is_some() {
                return Err(format!(
                    "plan {twin} is a greedy twin, and the policy has it as well"
                ));
            }
            let again = |(f, t): &(u32, u32)| f == full || t == twin;
            if of.plans[..i].iter().any(again) {
                return Err(format!("plan {full} or its twin {twin} is named twice"));
            }
            let slot = *twin as usize;
            if sizes.len() <= slot {
                sizes.resize_with(slot + 1, || None);
            }
            sizes[slot] = Some(size);
        }
        self.events.count_more_plans(&sizes)?;
        self.greedy = Some(of);
        Ok(self)
    }

    /// Whether nothing is drawn for request `number`. It is asked once.
    pub(super) fn takes_greedy_note(&self, number: u64) -> bool {
        self.greedy
            .as_ref()
            .is_some_and(|g| g.requests.take(number))
    }

    /// The plan for the batch that was dealt out for `plan`: its twin, if there is one and all to
    /// whom the batch gives a token are greedy. A batch that gives none, of pieces of prompts
    /// alone, draws nothing whoever is in it; it goes by the twin if all in it are greedy. So a
    /// twin that is refused is never tried again for the same batch: from then on none in it is.
    pub(super) fn or_greedy_twin(&self, plan: u32) -> u32 {
        let Some(twin) = self.greedy.as_ref().and_then(|g| g.twin(plan)) else {
            return plan;
        };
        let gives = (0..self.ones.len()).any(|slot| self.emits_token(slot));
        let mut asked = (0..self.ones.len())
            .filter(|slot| !gives || self.emits_token(*slot))
            .filter_map(|slot| self.ones[slot].as_ref())
            .filter(|o| o.take > 0)
            .peekable();
        if asked.peek().is_some() && asked.all(|o| o.greedy) {
            twin
        } else {
            plan
        }
    }

    /// The plan by whose size a batch of `plan` was dealt out: `plan`, or the one whose twin it is.
    pub(super) fn plan_of_size(&self, plan: u32) -> u32 {
        self.greedy
            .as_ref()
            .and_then(|g| g.full(plan))
            .unwrap_or(plan)
    }

    /// The session refused a batch of `plan`. If that is a twin, its requests count as ones that
    /// draw from now on, and the batch is worth another try, by the full plan.
    pub(super) fn gives_up_greedy_twin(&mut self, plan: u32) -> bool {
        if self.plan_of_size(plan) == plan {
            return false;
        }
        self.ones
            .iter_mut()
            .flatten()
            .filter(|o| o.take > 0)
            .for_each(|o| o.greedy = false);
        true
    }
}
