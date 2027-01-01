//! The serving loop's scheduling decisions, as pure functions of its own bookkeeping. No handle and
//! no engine value goes in or out.
//!
//! The scheduler (`coral-server-worker`) applies them through the engine's session. A "batch" is
//! one submission: a plan, and the steps that each of its requests runs in it. A request
//! is named by the number of its `ReqId`, which the engine hands out in arrival order, so ordering
//! by it is first come, first served.
//!
//! A wrong decision here never gives a wrong token, since the engine checks every batch. It can
//! cost speed, fail a request, or leave the session with nothing it can send.
#![forbid(unsafe_code)]
mod classes;
mod copy_pacing;
mod drafts;
mod ids;
mod mix;
mod policy;
mod short_prompts;
pub mod slot_line;
pub mod active_requests;
mod window;
use coral_runtime_requests::PlanLimits;
pub use drafts::{AcceptancePrior, DraftCandidates, DraftRule, AcceptanceCounts};
pub use copy_pacing::CopyPacing;
pub use ids::{ArrivalOrder, CachedTokens, UnreadTokens};
pub use mix::{mixed, Mix};
pub use policy::{
    as_long_as_reading, fewest_unread_first, by_class_then_arrival, most_cached_first,
    describe_most_cached_first, short_first, waited_long, ByArrival, InputsTogether, Moment,
    NextStep, SchedulingPolicy, WaitingPrompt, GUARD,
};
pub use short_prompts::ShortPromptsFirst;
use window::WindowRequests;
pub use window::{WindowPoolSizing, Window};

/// How batches are cut, and how many pages and positions requests may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knobs {
    /// The most input tokens that one request takes in per batch. With `chunk` and `grain` 1 a
    /// prompt goes in one token a batch, for plans that take one step a request.
    pub chunk: u32,
    /// The cells (positions) of a KV-cache page.
    pub page: u32,
    /// An input chunk ends at a multiple of this, at the input's end, at a stop, or at the edge of
    /// tokens that must go in together. Every step can be continued from, so any number is correct
    /// for the engine, but for a model with recurrent states, which are kept where a page ends: it
    /// needs `page`. The prefix cache shares a page by the step that fills it, wherever the piece
    /// of that step began.
    pub grain: u32,
    /// The most steps that a batch adds to a request whose input is all taken in. For a
    /// `token_from_host` rule these are the token that it was given last and its draft tokens.
    pub steps_per_batch: u32,
    /// How many pages a request takes at once when it needs more ([`take`]).
    pub pages_at_once: u32,
    /// The host gives each continuing step its input token: the one that was delivered before it.
    pub token_from_host: bool,
    /// For a rule that is `token_from_host`: the GPU keeps the outputs of the last batch, and the
    /// next batch may take its input tokens from there. So a request may have a step in flight
    /// before the host has read the token that the step takes in. This needs a `depth` of 2 or
    /// more.
    pub token_from_gpu: bool,
    /// Batches in flight at once. More than 1 helps only if a request can be in two of them, that
    /// is if the device feeds the next step. Otherwise each batch would hold a part of the
    /// requests.
    pub depth: usize,
    /// The most positions that one request may hold: the model's context, or what a request's page
    /// lists and the pool have room for if that is less. The session refuses a longer request at
    /// submission.
    pub places: u32,
    /// Pages in the pool. A request gets a request slot if its input fits and some more pages stay
    /// free for each request with a slot. Pages are given out in arrival order
    /// ([`active_requests`]).
    pub pages: u32,
    /// The stores whose pages leave a request once the window has passed them. `None`: a request
    /// keeps every page until it ends. `pages`, `pages_at_once` and the other rules for pages are
    /// about the stores that keep all positions.
    pub window: Option<Window>,
}

impl Knobs {
    /// The pages that hold `places` positions.
    fn pages_for(&self, places: u32) -> u32 {
        places.div_ceil(self.page.max(1))
    }

    /// The most decode steps that a request may have in flight, beside prompt tokens.
    pub fn ahead(&self) -> u32 {
        self.steps_per_batch.saturating_mul(self.batches())
    }

    /// The most batches in flight at once, as a number of the page counts.
    pub fn batches(&self) -> u32 {
        u32::try_from(self.depth.max(1)).unwrap_or(u32::MAX)
    }

    /// The page budget of the stores with a sliding window, for plans of the sizes `buckets`.
    /// `None`: there is no such store.
    fn window_requests(&self, buckets: &[Option<PlanLimits>]) -> Option<WindowRequests> {
        self.window
            .map(|w| WindowRequests::new(w, self.ahead(), (most_steps(buckets), self.batches())))
    }
}

/// How many pages of `page_cells` cells a request takes before its next batch, after which it
/// holds `need` cells, where its pages have room for `have`. None if they suffice, else at least
/// `pages_at_once`, but never more than `most` pages in all, the request's own limit
/// ([`Req::need`]).
///
/// Pages are taken in runs as the request grows, not all at admission. So memory is held only for
/// tokens that come, and the block table changes only once a run.
pub fn take(have: u32, need: u32, page_cells: u32, run: u32, most: u32) -> u32 {
    let page = page_cells.max(1);
    match need.checked_sub(have) {
        None | Some(0) => 0,
        Some(short) => short
            .div_ceil(page)
            .max(run)
            .min(most.saturating_sub(have.div_ceil(page))),
    }
}

/// The state of one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Req {
    /// The number of its `ReqId`.
    pub id: u64,
    /// Tokens of the client's input.
    pub len: u32,
    /// Input tokens already taken in by linked steps, a reused prefix included.
    pub taken: u32,
    /// Steps linked after the input's.
    pub more: u32,
    /// Draft tokens that its next batch may take beside the token that it was given last.
    pub draft_tokens: u32,
    /// The most positions that its steps may reach: the prompt, the longest answer, and the steps
    /// that a rule of several steps may run past them (one less than its width). `None`: unknown.
    pub most: Option<u32>,
    /// The newest batch in flight that has a step of this request.
    pub batch_in_flight: Option<u64>,
    /// It was in a refused batch with others, so it goes alone until a batch of its own is
    /// accepted.
    pub alone: bool,
    /// Its request slot. `None`: it waits for a free one.
    pub request_slot: Option<u32>,
    /// The most pages that it may hold before it ends: those of its prompt and its longest answer.
    pub need: u32,
    /// A batch of it was accepted, so the engine gave it a request slot.
    pub started: bool,
    /// It has no request slot yet and the engine had none free. It waits until a batch finishes.
    pub parked: bool,
    /// Its client had no room for one more output. It is paused until a batch finishes, and keeps
    /// its request slot and pages.
    pub client_full: bool,
    /// Prompt positions at which a batch must stop. The tokens behind a stop wait until the batch
    /// that reached it has finished.
    pub stops: Vec<u32>,
}

impl Req {
    /// A request that has run nothing yet and reuses a cached prefix of `reused` tokens.
    pub fn new(id: u64, len: u32, reused: u32) -> Self {
        Req {
            id,
            len,
            taken: reused,
            more: 0,
            draft_tokens: 0,
            most: None,
            batch_in_flight: None,
            alone: false,
            request_slot: None,
            need: 0,
            started: false,
            parked: false,
            client_full: false,
            stops: Vec::new(),
        }
    }

    /// The positions that its submitted steps fill.
    fn pos(&self) -> u32 {
        self.taken + self.more
    }

    /// The same request in request slot `index`.
    pub fn at(self, index: u32) -> Self {
        Req {
            request_slot: Some(index),
            ..self
        }
    }

    /// Input tokens not yet taken in.
    pub fn remaining(&self) -> u32 {
        self.len.saturating_sub(self.taken)
    }

    /// Whether the input taken in so far ends at one of its stops.
    fn at_stop(&self) -> bool {
        self.stops.contains(&self.taken)
    }

    /// Whether all of its steps are submitted, so its last answer token is delivered or in flight.
    pub fn full(&self) -> bool {
        self.most.is_some_and(|m| self.pos() >= m)
    }
}

/// One request's part of a batch: `steps` new steps. While input is left, they take the input
/// tokens `lo..lo + steps`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Portion {
    /// The request.
    pub id: u64,
    /// New steps.
    pub steps: u32,
    /// `Some(lo)`: the steps take input tokens from `lo` on. `None`: they continue from the
    /// request's last step.
    pub input: Option<u32>,
    /// Its request slot. The parts of a batch are sorted by it, with gaps where a running request
    /// has no part. The caller numbers the batch's own requests 0, 1, 2.
    pub request_slot: u32,
    /// The pages that the request takes before the batch. [`pick`] leaves it 0.
    pub pages: u32,
}

/// The next batch: its plan and what each of its requests runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    /// The plan's index in the deployment. It is the one of the plans that fit which [`rank`] puts
    /// first.
    pub plan: u32,
    /// That plan's bucket.
    pub bucket: PlanLimits,
    /// One part a request, in rising order of their request slots.
    pub parts: Vec<Portion>,
    /// Each request names all its pages, instead of changes to the list that the engine keeps for
    /// it. [`pick`] never sets it.
    pub whole: bool,
}

/// Whether a request may get steps in the next batch.
///
/// With nothing in flight it may, if it has a request slot and is not paused. With a batch in
/// flight:
/// - An input chunk may follow a submitted one, except behind a stop ([`Req::stops`]).
/// - A decode step may follow only if the rule has width 1 and the device passes the token on: the
///   rule is not fed by the host, or [`Knobs::token_from_gpu`] is set. Otherwise the next step
///   needs the delivered token, or, for a wider rule, needs to know which of its candidates was
///   kept.
/// - A request whose steps are all submitted ([`Req::full`]) waits: the delivery ends it, and a
///   further step would need a position, and maybe a page, that it may not have.
pub fn ready(q: &Req, k: Knobs) -> bool {
    let carried = k.steps_per_batch == 1 && (!k.token_from_host || k.token_from_gpu) && !q.full();
    let goes_on = if q.remaining() > 0 {
        !q.at_stop()
    } else {
        carried
    };
    q.request_slot.is_some()
        && !q.parked
        && !q.client_full
        && (q.batch_in_flight.is_none() || goes_on)
}

/// What a batch needs from its plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Asks {
    /// How many requests.
    pub requests: u32,
    /// The steps over all of them.
    pub steps: u32,
    /// The most draft tokens that any one request has.
    pub draft_tokens: u32,
    /// Some step gives no output: an input step before the input's last token. A plan that takes no
    /// such step reads an output from each, so it takes only batches in which every step gives one.
    pub silent: bool,
    /// Some request takes in tokens of its input.
    pub prompts: bool,
    /// Some request whose input is in has a step.
    pub answers: bool,
}

/// Whether plan size `b` takes a batch that needs `x`.
pub fn fits(b: &PlanLimits, x: Asks) -> bool {
    let holds = b.max_requests >= u64::from(x.requests) && b.max_steps >= u64::from(x.steps);
    holds
        && b.max_proposed_tokens >= u64::from(x.draft_tokens)
        && (!x.silent || b.takes_silent_steps)
        && (!x.prompts || b.takes_prompts)
        && (!x.answers || b.takes_answers)
}

/// The sort key of the plan sizes that take a batch needing `x` ([`fits`]): the smallest key wins,
/// which is the one with the fewest steps. A plan for draft tokens beside prompts runs the kernels
/// of both, so a batch without prompt tokens takes one only if no other plan fits.
pub fn rank(b: &PlanLimits, x: Asks) -> (bool, u64, u64) {
    (
        b.takes_prompts && b.max_proposed_tokens > 0 && !x.prompts,
        b.max_steps,
        b.max_requests,
    )
}

/// Checks at start that every request the session accepts can run. Refused, with the reason:
/// - No request slot, or a GPU that feeds tokens with fewer than two batches in flight. It keeps
///   the tokens of the last batch only, so with one batch in flight no step would take its token
///   there.
/// - A pool that cannot hold the longest request, of `places` positions, when it runs alone. The
///   same for the stores behind a window, whose page lists must have room for a batch's steps too.
/// - Input that could get stuck. A chunk must be able to reach the next multiple of `grain`, and
///   some plan that takes prompts and their silent steps must have that many steps, and at least
///   `steps_per_batch`. Otherwise the first request in the queue could get no step and would block
///   all behind it.
/// - No plan in which `slots` requests may have a step behind their prompts.
/// - No such plan for `slots` requests. A prompt must be able to go in beside every running
///   request, or it would wait for an earlier request to end.
pub fn check_limits(buckets: &[Option<PlanLimits>], slots: u32, k: Knobs) -> Result<(), String> {
    if slots == 0 {
        return Err("no request may run at once".into());
    }
    if k.token_from_gpu && k.depth < 2 {
        return Err(format!(
            "a GPU that feeds has two batches on their way or more, not {}",
            k.depth
        ));
    }
    let need = k.pages_for(k.places);
    if need > k.pages {
        return Err(format!(
            "the session lets in requests of {} positions, {need} pages, and the pool has {}",
            k.places, k.pages
        ));
    }
    if let (Some(w), Some(requests)) = (k.window, k.window_requests(buckets)) {
        if !requests.fits_alone(k.places) {
            return Err(format!(
                "behind a window of {} steps a request may hold {} pages beside the {} for prompt tokens, and the pool has {}",
                w.steps,
                w.costs(k.places, k.ahead()),
                w.apart(most_steps(buckets), k.batches()),
                w.pages
            ));
        }
        let listed = w
            .listed(k.chunk.max(k.steps_per_batch))
            .min(w.filled(k.places));
        if listed > w.max_listed_pages {
            return Err(format!(
                "behind a window of {} steps a request may list {listed} pages, and it has room for {}",
                w.steps, w.max_listed_pages
            ));
        }
    }
    if k.chunk < k.grain.max(1) {
        return Err(format!(
            "an input chunk of at most {} tokens never reaches a multiple of {} tokens",
            k.chunk, k.grain
        ));
    }
    let steps = k.grain.max(k.steps_per_batch);
    let input = plans(buckets).filter(|(_, b)| {
        b.takes_silent_steps && b.takes_prompts && b.max_steps >= u64::from(steps)
    });
    let top = input.map(|(_, b)| b.max_requests).max().unwrap_or(0);
    let answers = plans(buckets).filter(|(_, b)| b.takes_answers);
    let most = answers.map(|(_, b)| b.max_requests).max().unwrap_or(0);
    if u64::from(slots) > most {
        return Err(format!(
            "no class takes a step of more than {most} requests behind their prompts"
        ));
    }
    match u64::from(slots) <= top {
        true => Ok(()),
        false => Err(format!(
            "no class takes {steps} input steps in a batch of more than {top} requests"
        )),
    }
}

/// The most steps that any plan's batch has.
fn most_steps(buckets: &[Option<PlanLimits>]) -> u32 {
    let most = plans(buckets).map(|(_, b)| b.max_steps).max().unwrap_or(0);
    u32::try_from(most).unwrap_or(u32::MAX)
}

/// The plans that add steps, each with its bucket: `buckets[p]` is plan `p`'s, `None` for a plan
/// that adds no step.
fn plans(buckets: &[Option<PlanLimits>]) -> impl Iterator<Item = (u32, PlanLimits)> + Clone + '_ {
    (0u32..).zip(buckets).filter_map(|(p, b)| b.map(|b| (p, b)))
}

/// The next batch, first come, first served.
///
/// Each request in turn adds an input chunk of at most `chunk` tokens, cut to the room left and to
/// a multiple of `grain`. Once its input is in, it adds `steps_per_batch` steps, or one step for
/// the token that it was given last if the host feeds. Packing stops when the requests or the steps
/// run out, so a later request never overtakes an earlier one for room. For a rule that the host
/// feeds, the steps left over go to draft tokens ([`Req::draft_tokens`]), so these keep nobody out.
///
/// A request marked `alone` goes in a batch of its own, before all others, so one batch settles
/// whether it is at fault.
///
/// The room for an input chunk is first sought in every plan. If the chunk would have a step
/// without output, it is sought again in the plans that take one.
pub fn pick(queue: &[Req], buckets: &[Option<PlanLimits>], k: Knobs) -> Option<Choice> {
    pick_with(queue, buckets, k, u32::MAX)
}

/// As [`pick`], with at most `input` prompt tokens in the batch, over all of its requests. A
/// prompt for which `input` leaves no room is passed over, and the running requests behind it still
/// get their steps.
pub fn pick_with(
    queue: &[Req],
    buckets: &[Option<PlanLimits>],
    k: Knobs,
    input: u32,
) -> Option<Choice> {
    pick_in(Vec::new(), queue, buckets, k, input).ok()
}

/// As [`pick_with`]. The batch's parts are written into the list `parts`, which is cleared first.
/// `Err(parts)`: no request can run, and the list comes back for reuse.
pub(crate) fn pick_in(
    mut parts: Vec<Portion>,
    queue: &[Req],
    buckets: &[Option<PlanLimits>],
    k: Knobs,
    mut input: u32,
) -> Result<Choice, Vec<Portion>> {
    parts.clear();
    parts.reserve(queue.len());
    let mut has = Asks::default();
    let own = if k.token_from_host {
        1
    } else {
        k.steps_per_batch
    };
    let alone = queue.iter().find(|q| q.alone && ready(q, k)).map(|q| q.id);
    // `requests` and `has.steps` only grow. So while the best plan for `(silent, prompts, answers)`
    // still fits, no other plan has more steps, and the search need not be repeated.
    let mut best_cache: Option<([bool; 3], u64, u64)> = None;
    for q in queue
        .iter()
        .filter(|q| ready(q, k) && alone.is_none_or(|id| id == q.id))
    {
        let request_slot = q.request_slot.unwrap_or(0);
        let (requests, prompts, answers) = (
            has.requests.saturating_add(1),
            has.prompts || q.remaining() > 0,
            has.answers || q.remaining() == 0,
        );
        let mut room = |silent: bool| {
            let max_steps = match best_cache {
                Some((kinds, br, bs))
                    if kinds == [silent, prompts, answers]
                        && br >= u64::from(requests)
                        && bs >= u64::from(has.steps) =>
                {
                    Some(bs)
                }
                _ => {
                    let asks = Asks {
                        requests,
                        silent,
                        prompts,
                        answers,
                        ..has
                    };
                    let mut best: Option<(u64, u64)> = None;
                    for b in buckets.iter().flatten() {
                        if fits(b, asks) {
                            match best {
                                Some((bs, br))
                                    if b.max_steps < bs
                                        || (b.max_steps == bs && b.max_requests <= br) => {}
                                _ => best = Some((b.max_steps, b.max_requests)),
                            }
                        }
                    }
                    if let Some((bs, br)) = best {
                        best_cache = Some(([silent, prompts, answers], br, bs));
                        Some(bs)
                    } else {
                        best_cache = None;
                        None
                    }
                }
            };
            max_steps.map(|r| {
                u32::try_from(r)
                    .unwrap_or(u32::MAX)
                    .saturating_sub(has.steps)
            })
        };
        let (n, quiet) = match q.remaining() {
            0 => (
                room(has.silent).filter(|r| *r >= own).map_or(0, |_| own),
                has.silent,
            ),
            _ if cut(q, input, k.grain) == 0 => continue,
            _ => {
                let n = cut(
                    q,
                    k.chunk.min(input).min(room(has.silent).unwrap_or(0)),
                    k.grain,
                );
                let mute = |n: u32| n > 1 || q.taken + n < q.len;
                match mute(n) && !has.silent {
                    false => (n, has.silent || mute(n)),
                    true => (
                        cut(q, k.chunk.min(input).min(room(true).unwrap_or(0)), k.grain),
                        true,
                    ),
                }
            }
        };
        if n == 0 {
            break;
        }
        parts.push(Portion {
            id: q.id,
            steps: n,
            input: (q.remaining() > 0).then_some(q.taken),
            request_slot,
            pages: 0,
        });
        input -= if q.remaining() > 0 { n } else { 0 };
        has = Asks {
            requests,
            steps: has.steps + n,
            silent: quiet,
            prompts,
            answers,
            ..has
        };
    }
    if parts.is_empty() {
        return Err(parts);
    }
    // The steps left over go to draft tokens, so these keep nobody out. Only plans that take as
    // many draft tokens in one request can hold the batch.
    if k.token_from_host && queue.iter().any(|q| q.draft_tokens > 0) {
        // The parts are still in the order of the queue.
        let mut of = queue.iter();
        for p in parts.iter_mut().filter(|p| p.input.is_none()) {
            let wanted = of.find(|q| q.id == p.id).map_or(0, |q| q.draft_tokens);
            let with = |n: u32| Asks {
                steps: has.steps + n,
                draft_tokens: has.draft_tokens.max(n),
                ..has
            };
            let n = (1..=wanted)
                .rev()
                .find(|n| plans(buckets).any(|(_, b)| fits(&b, with(*n))))
                .unwrap_or(0);
            (has, p.steps) = (with(n), p.steps + n);
        }
    }
    // Request slots are distinct, so the order is unique.
    if !parts
        .windows(2)
        .all(|w| w[0].request_slot <= w[1].request_slot)
    {
        parts.sort_unstable_by_key(|p| p.request_slot);
    }
    let Some((plan, bucket)) = plans(buckets)
        .filter(|(_, b)| fits(b, has))
        .min_by_key(|(_, b)| rank(b, has))
    else {
        return Err(parts);
    };
    Ok(Choice {
        plan,
        bucket,
        parts,
        whole: false,
    })
}

/// How many input tokens `q` takes in, at most `most`: up to its next stop or its input's end, or
/// else up to a multiple of `grain`.
fn cut(q: &Req, most: u32, grain: u32) -> u32 {
    let end = q.taken + q.remaining().min(most);
    let stop = q.stops.iter().copied().filter(|stop| *stop > q.taken).min();
    let end = match stop {
        Some(stop) if stop <= end => stop,
        _ if end == q.len => end,
        _ => end - end % grain.max(1),
    };
    end.saturating_sub(q.taken)
}

#[cfg(test)]
mod mix_tests;
#[cfg(test)]
mod tests;
