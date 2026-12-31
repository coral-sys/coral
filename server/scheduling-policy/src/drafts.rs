//! **How many draft tokens go in a step**, for draft tokens whose worth differs ([`DraftRule`]):
//! those found in a request's own text are accepted more often the longer the match before them,
//! and those of a draft model less often from one to the next. Where a request has both, those from
//! its text stand behind those of the draft model ([`DraftCandidates`]).
//!
//! Each draft token makes the step longer for all requests in it, and gives a token only if it and
//! all before it are accepted. So the candidates are sorted, the likeliest first, and as many go as
//! bring the most: the expected number of accepted tokens, less what the server would produce at
//! its present pace in the time that the step gets longer. Acceptance is counted for each request
//! on its own ([`AcceptanceCounts`]), so what one request gets does not depend on another's text.
//! The server times each plan. The rule names no number of requests. A plan's time jumps with its
//! size, so a draft token that fits in a plan that runs anyway costs nothing.
use crate::{fits, rank, Asks};
use coral_runtime_requests::PlanLimits;
use std::collections::BTreeMap;

/// Match lengths are counted in groups: each group goes from one of these up to the next.
const MATCHES: [u32; 9] = [1, 2, 3, 4, 6, 8, 12, 16, 24];

/// How many positions of draft tokens from a text are counted separately. What a later one counts
/// as stands at [`AcceptanceCounts::likely`].
const PLACES: usize = 5;

/// The same for the draft tokens of a draft model.
const DRAFTER_PLACES: usize = 8;

/// **How often draft tokens were accepted in recorded sessions of a model.** A request starts from
/// this until it has counts of its own. Each target that takes draft tokens from the text measures
/// its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcceptancePrior {
    /// The share of a draft model's tokens that were accepted together with all before them, from
    /// the first on: as many as it proposes for a request. Empty: the target has no draft model, or
    /// takes nothing from the text beside it.
    pub drafter: &'static [f64],
    /// The share of the draft tokens from a text that were accepted together with all before them.
    /// A line for each match length of 1, 2, 3, 4, 6, 8, 12, 16 and 24 tokens or more, up to the
    /// next line's; in it the 1st to the 5th draft token. Behind those of a draft model: where all
    /// of these were accepted.
    pub rates: [[f64; PLACES]; MATCHES.len()],
    /// The weight of these rates: they count as this many submitted draft tokens at each position.
    pub submitted: f64,
}

/// The time of a plan is the median of this many of its last steps.
const LAST: usize = 5;

/// A plan's times are dropped once it has not run for this many steps, so a plan that was held up
/// once is tried again.
const FRESH: u64 = 512;

/// Until a step with a prompt has been timed, a prompt leaves room for the draft tokens that are
/// accepted more often than this.
const LIKELY: f64 = 0.1;

/// The share of the pace that is forgotten with each step.
const FORGETS: f64 = 1.0 / 128.0;

/// How often draft tokens were accepted at one position behind one group of match lengths.
#[derive(Clone, Copy, Debug)]
struct DraftCounts {
    submitted: f64,
    accepted: f64,
}

/// The last times of one plan, in microseconds, the newest at the end, and the number of the step
/// that gave the newest.
#[derive(Clone, Debug, Default)]
struct Took {
    last: Vec<u64>,
    at: u64,
}

impl DraftCounts {
    fn share(&self) -> f64 {
        self.accepted / self.submitted
    }

    fn counts(&mut self, accepted: bool) {
        self.submitted += 1.0;
        self.accepted += f64::from(u8::from(accepted));
    }
}

/// **The draft tokens that a request may submit in its next step, in the order in which they stand
/// there**: first those of a draft model, then those found in its own text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftCandidates {
    /// How many a draft model proposed.
    pub drafter: u32,
    /// How many were found in its text.
    pub text: u32,
    /// The length of the match by which these were found.
    pub same: u32,
}

impl DraftCandidates {
    /// How many they are.
    pub fn all(self) -> u32 {
        self.drafter + self.text
    }

    /// The first `most` of them.
    #[must_use]
    pub fn first(self, most: u32) -> Self {
        let drafter = self.drafter.min(most);
        DraftCandidates {
            drafter,
            text: self.text.min(most - drafter),
            ..self
        }
    }
}

/// How often the draft tokens of one request were accepted, by where they came from, by match
/// length and by position.
#[derive(Clone, Copy, Debug)]
pub struct AcceptanceCounts {
    drafter: [DraftCounts; DRAFTER_PLACES],
    text: [[DraftCounts; PLACES]; MATCHES.len()],
}

impl AcceptanceCounts {
    /// The counts of a request that has submitted none yet.
    pub fn new(prior: &AcceptancePrior) -> Self {
        let of = |rate| DraftCounts {
            submitted: prior.submitted,
            accepted: prior.submitted * rate,
        };
        let known = |place| prior.drafter.get(place).or(prior.drafter.last());
        AcceptanceCounts {
            drafter: std::array::from_fn(|place| of(known(place).copied().unwrap_or(0.0))),
            text: prior.rates.map(|line| line.map(of)),
        }
    }

    /// How likely each of `drafts` is accepted together with all before it. None is likelier than
    /// the one before it, whatever the counts say. Behind the last of the [`PLACES`] from a text
    /// each is less likely than the one before it as that last one is than the one before: of 6,246
    /// places of DeepSeek-V2-Lite's answers with a match of 24 tokens or more 0.61 had the first
    /// eight right and 0.44 the first fifteen, and this gives 0.66 and 0.46.
    fn likely(&self, drafts: DraftCandidates) -> impl Iterator<Item = f64> + '_ {
        let line = &self.text[Self::of_match(drafts.same)];
        let [.., last_but_one, last] = line.each_ref().map(DraftCounts::share);
        // The least share so far among those of one source, and that of the last one of the source
        // before it.
        let (mut share, mut before) = (1.0f64, 1.0f64);
        (0..drafts.all()).map(move |i| {
            let of = if let Some(place) = i.checked_sub(drafts.drafter) {
                if place == 0 {
                    (share, before) = (1.0, share);
                }
                line.get(place as usize).map_or_else(
                    || share * (last / last_but_one).min(1.0),
                    DraftCounts::share,
                )
            } else {
                self.drafter[(i as usize).min(DRAFTER_PLACES - 1)].share()
            };
            share = share.min(of);
            before * share
        })
    }

    fn of_match(same: u32) -> usize {
        MATCHES
            .partition_point(|from| *from <= same)
            .saturating_sub(1)
    }

    /// The request submitted `drafts`, and the first `accepted` of them were accepted. Those from
    /// its text count only where all before them were accepted: else nothing is known of them.
    pub fn record_outcome(&mut self, drafts: DraftCandidates, accepted: u32) {
        for (place, of) in (0..drafts.drafter).zip(&mut self.drafter) {
            of.counts(place < accepted);
        }
        let Some(accepted) = accepted.checked_sub(drafts.drafter) else {
            return;
        };
        for (place, of) in (0..drafts.text).zip(&mut self.text[Self::of_match(drafts.same)]) {
            of.counts(place < accepted);
        }
    }
}

/// The rule, with what it has timed so far.
#[derive(Clone, Debug, Default)]
pub struct DraftRule {
    /// By plan, and by whether prompt tokens went in.
    took: BTreeMap<(u32, bool), Took>,
    steps: u64,
    /// The tokens that decode steps gave and the microseconds that they took, newer ones weighted
    /// more.
    pace: (f64, f64),
    /// For each draft token that may go in the next step, how likely it is accepted and which
    /// request it belongs to.
    line: Vec<(f64, usize)>,
    /// [`Self::unpriced`].
    unpriced: bool,
}

impl DraftRule {
    /// Starts the next step: [`Self::set_max_drafts`] then says what each of its requests may
    /// submit.
    pub fn next_step(&mut self) {
        self.line.clear();
        self.unpriced = false;
    }

    /// Whether the last [`Self::deal`] gave draft tokens although no time of a step without any was
    /// known, so they counted as free.
    pub fn unpriced(&self) -> bool {
        self.unpriced
    }

    /// Request `who` of the step may submit `drafts`, or fewer of them from the first on.
    pub fn set_max_drafts(
        &mut self,
        who: usize,
        drafts: DraftCandidates,
        shares: &AcceptanceCounts,
    ) {
        self.line
            .extend(shares.likely(drafts).map(|share| (share, who)));
    }

    /// A step of plan `plan` took `us` microseconds and gave `tokens` tokens. `prompts`: it took in
    /// prompt tokens.
    pub fn observe_step_time(&mut self, plan: u32, prompts: bool, us: u64, tokens: u32) {
        self.steps += 1;
        let of = self.took.entry((plan, prompts)).or_default();
        of.at = self.steps;
        of.last.push(us.max(1));
        if of.last.len() > LAST {
            of.last.remove(0);
        }
        let now = self.steps;
        self.took.retain(|_, t| now - t.at < FRESH);
        // The pace of the answers is measured on steps without a prompt.
        if !prompts {
            let keeps = 1.0 - FORGETS;
            self.pace = (
                self.pace.0 * keeps + f64::from(tokens),
                self.pace.1 * keeps + us as f64,
            );
        }
    }

    /// For how many of a request's `drafts` a prompt gives up a token of its step. A prompt with
    /// one token less in a step takes longer by the time of that token; a draft token is worth it
    /// if it brings more tokens than all decoding requests would get in that time. The other draft
    /// tokens may still go in a step that has room left over ([`Self::deal`]).
    pub fn worth_a_prompt_token(
        &self,
        drafts: DraftCandidates,
        shares: &AcceptanceCounts,
        plans: &[Option<PlanLimits>],
    ) -> u32 {
        let steps = |plan: u32| {
            plans
                .get(plan as usize)
                .copied()
                .flatten()
                .map(|p| p.max_steps)
        };
        let prompts = self
            .took
            .keys()
            .filter(|(_, prompts)| *prompts)
            .filter_map(|(plan, _)| Some((steps(*plan)?, *plan)));
        let token_time = prompts
            .max()
            .and_then(|(steps, plan)| Some(self.time(plans, plan, true)? / steps.max(1) as f64));
        let least = match token_time {
            Some(us) if self.pace.1 > 0.0 => us * self.pace.0 / self.pace.1,
            _ => LIKELY,
        };
        shares
            .likely(drafts)
            .take_while(|share| *share > least)
            .count() as u32
    }

    /// The time of plan `plan` of `plans`. One that is not timed counts as the longest of the timed
    /// ones that are no larger, so it is tried once it could win, and then has its own time.
    /// `None`: there is none.
    fn time(&self, plans: &[Option<PlanLimits>], plan: u32, prompts: bool) -> Option<f64> {
        let own = |t: &Took| {
            let mut last = t.last.clone();
            last.sort_unstable();
            last.get(last.len() / 2).map(|us| *us as f64)
        };
        if let Some(t) = self.took.get(&(plan, prompts)) {
            return own(t);
        }
        let steps = |p: u32| {
            plans
                .get(p as usize)
                .copied()
                .flatten()
                .map(|p| p.max_steps)
        };
        let most = steps(plan)?;
        let smaller = self
            .took
            .iter()
            .filter(|((p, with), _)| *with == prompts && steps(*p).is_some_and(|s| s <= most));
        smaller.filter_map(|(_, t)| own(t)).reduce(f64::max)
    }

    /// **Decides how many draft tokens each request submits in the next step**, written to `takes`,
    /// and returns the plan that carries them, which is `plan` if there are none. `asks`: what the
    /// step's `requests` requests need without draft tokens. `widest`: the most steps of a plan
    /// that may run. What each request may submit was given before ([`Self::set_max_drafts`]).
    pub fn deal(
        &mut self,
        (plan, plans): (u32, &[Option<PlanLimits>]),
        (asks, requests): (Asks, usize),
        widest: u64,
        takes: &mut Vec<u32>,
    ) -> u32 {
        takes.clear();
        takes.resize(requests, 0);
        let mut line = std::mem::take(&mut self.line);
        // The sort is stable, so a request's own draft tokens stay in their order.
        line.sort_by(|a, b| b.0.total_cmp(&a.0));
        let worth = if self.pace.1 > 0.0 {
            self.pace.0 / self.pace.1
        } else {
            0.0
        };
        let base = self.time(plans, plan, asks.prompts);
        // Other plans were timed, but nothing says what a step without draft tokens takes. Making
        // it longer would then seem free, and no step without them would ever be timed. So this one
        // goes without.
        if base.is_none()
            && self
                .took
                .keys()
                .any(|(_, prompts)| *prompts == asks.prompts)
        {
            self.line = line;
            return plan;
        }
        let (mut best, mut chosen, mut gain) = (0.0f64, (0, plan), 0.0f64);
        let mut now: Option<(u32, PlanLimits, f64)> = None;
        let mut x = asks;
        for (n, (share, who)) in line.iter().enumerate() {
            takes[*who] += 1;
            x = Asks {
                steps: x.steps + 1,
                draft_tokens: x.draft_tokens.max(takes[*who]),
                ..x
            };
            gain += share;
            if now.is_none_or(|(_, p, _)| !fits(&p, x)) {
                let of = (0u32..)
                    .zip(plans)
                    .filter_map(|(i, p)| Some((i, p.as_ref()?)));
                let next = of
                    .filter(|(_, p)| p.max_steps <= widest && fits(p, x))
                    .min_by_key(|(_, p)| rank(p, x));
                let Some((i, p)) = next else { break };
                let longer = match (self.time(plans, i, x.prompts), base) {
                    (Some(us), Some(base)) => us - base,
                    _ => 0.0,
                };
                now = Some((i, *p, longer));
            }
            let Some((i, _, longer)) = now else { break };
            let value = gain - worth * longer;
            if value > best {
                (best, chosen) = (value, (n + 1, i));
            }
        }
        takes.fill(0);
        line[..chosen.0]
            .iter()
            .for_each(|(_, who)| takes[*who] += 1);
        self.line = line;
        self.unpriced = chosen.0 > 0 && base.is_none();
        chosen.1
    }
}

#[cfg(test)]
#[path = "drafts_tests.rs"]
mod tests;
