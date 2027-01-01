//! **Scheduling for a loop that keeps its requests by slot**: which of them may take pages, and
//! what each runs in the next batch. Both rules go over the loop's own
//! requests, the oldest first, and never look one up by its number.
//!
//! [`pack_batch`] packs a batch as [`crate::pick`] does, with one difference: a prompt leaves a
//! step for each running request behind it, so a long prompt holds back none of their tokens.
//! [`grant`] decides who may take pages.
//!
//! **Pages are given out in arrival order, as long as one is free.** Nobody knows how long an
//! answer gets, so a request counts with the pages that it holds, never with those that it may come
//! to need. So no page stays empty for an answer that may never get that long. The price is that
//! the pool can fill while all requests are in the middle of their answers. Then the one that
//! arrived last is preempted: it gives its pages back and continues later ([`preemption_victim`]).
//! It follows that:
//! - The oldest request is never denied for long and is never preempted, so some request always
//!   makes progress, and each request is the oldest at some time.
//! - A further request gets a request slot only if some more pages are free for each request with a
//!   slot ([`spare`]). So a preempted request does not come back into a pool that is full again at
//!   the next token, and preemption is rare.
//! - Requests with a slot get pages before those that wait for one.
//! - A request that lacks a page never preempts itself or an older one. If only the youngest lacks
//!   a page, it waits until another request ends or lacks one too.
//!
//! **A page that several requests read is held once**, and is free only when the last of them has
//! ended. It is counted for the youngest of them. A cached page that no request here reads counts
//! as free, since the cache can evict it. A page that did not come back when its request ended
//! counts as held.
//!
//! **A new request counts its whole input as held from the start**, so none is denied a page for
//! its input. Pages that it then finds in the cache are among those already counted.
use crate::{fits, Asks, Knobs};
use coral_runtime_requests::PlanLimits;

mod groups;
mod mix;
mod timed;
pub use groups::{check_row_lists, groups_needed, keep_to_groups};
pub use mix::{pack_batch_mixed, MixRoom};
pub use timed::ByTimes;

/// The pages of one running request, or of one that ended and still holds some.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RequestPageUse {
    /// The pages of its input. They count as held from the start, so none is denied a page for its
    /// input.
    pub input: u32,
    /// The pages that it holds.
    pub pages: u32,
    /// Those of them that come back when it ends: no younger request with a slot reads them. The
    /// caller finds the free pages as the pool less the sum of these, so a page that is counted for
    /// nobody would seem free.
    pub own: u32,
    /// It ended and takes no more pages.
    pub ended: bool,
}

impl RequestPageUse {
    /// The pages of its input that it has not taken yet.
    fn promised(&self) -> i64 {
        i64::from(if self.ended {
            0
        } else {
            self.input.saturating_sub(self.pages)
        })
    }
}

/// Whether a pool of `whole` pages can ever hold a request that needs `need`. The caller ends one
/// that needs more at once, since it would wait for ever and block those behind it.
pub fn fits_whole_pool(need: u32, whole: u32) -> bool {
    need <= whole
}

/// How many more tokens each request with a slot can produce before the pool is full, counted when
/// a further request gets a slot. In a replay of recorded chats, 32 at once, about one answer in a
/// hundred was preempted without this reserve and none with it. Four times as much made first
/// tokens later.
const SPARE_TOKENS: u32 = 256;

/// How many pages must stay free beside the input of a further request, for each request with a
/// slot and for that one. It is the pages of 256 tokens, in pages of `cells` tokens, but for all
/// `request_slots` together no more than a quarter of the pool of `whole` pages.
pub fn spare(cells: u32, whole: u32, request_slots: u32) -> u32 {
    SPARE_TOKENS
        .div_ceil(cells.max(1))
        .min(whole / request_slots.max(1).saturating_mul(4))
}

/// The result of a pass over the running requests ([`grant`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Granted {
    /// The first request that may not have the pages that its next step needs, and so is paused.
    /// While there is one, no further request gets a slot.
    pub denied: Option<usize>,
    /// The pages that are neither held nor promised. Below 0: more are promised than are free.
    pub room: i64,
}

/// Goes over the requests that hold pages, **the oldest first**, and decides what each may take.
/// `free`: the pages that no running request holds, with those that only the cache has, as it can
/// evict them. `wants(i)`: the pages that request `i` cannot continue without, and those that it
/// would take at once if it may. `may(i, n)` is called for a request that may take `n`. One for
/// which it is not called may take nothing now, and keeps what it has.
pub fn grant(
    free: u32,
    held: impl Iterator<Item = RequestPageUse> + Clone,
    mut wants: impl FnMut(usize) -> Option<(u32, u32)>,
    mut may: impl FnMut(usize, u32),
) -> Granted {
    // The free pages, less those promised to inputs.
    let mut room = i64::from(free) - held.clone().map(|h| h.promised()).sum::<i64>();
    let mut denied = None;
    for (i, h) in held.enumerate() {
        let Some((least, most)) = wants(i) else {
            continue;
        };
        let top = h.promised() + room.max(0);
        if i64::from(least) > top {
            denied = denied.or(Some(i));
            continue;
        }
        let n = i64::from(most.max(least)).min(top);
        room -= (n - h.promised()).max(0);
        may(i, u32::try_from(n).unwrap_or(0));
    }
    Granted { denied, room }
}

/// **Which request is preempted when the one at place `lacks` may not have a page.** Of the `n`
/// requests with a slot, the oldest first, it is the last one behind that place for which `can`
/// holds. So the oldest is never preempted, and some request continues. `None`: no request behind
/// that place can be, or there is none.
pub fn preemption_victim(lacks: usize, n: usize, can: impl Fn(usize) -> bool) -> Option<usize> {
    (lacks + 1..n).rev().find(|i| can(*i))
}

/// **Counts pages that several requests read.** Each is counted for the youngest of its readers, so
/// it comes back only when all of them have ended. It keeps one number for each page of the pool.
#[derive(Clone, Debug, Default)]
pub struct SharedPages {
    /// For each page, the number of the last count in which it was seen.
    seen: Vec<u32>,
    count: u32,
}

impl SharedPages {
    /// For a pool of `pages` pages, numbered from 0. It grows if a page has a greater number.
    pub fn new(pages: u32) -> Self {
        SharedPages {
            seen: vec![0; pages as usize],
            count: 0,
        }
    }

    /// Goes over the pages of each request, **the youngest first**, and calls `own` with how many
    /// come back when it ends ([`RequestPageUse::own`]). Returns how many pages they read together,
    /// each counted once: the rest of the pool is free, or only the cache holds it. Call it when a
    /// request starts behind cached pages, or leaves. A page that a request takes in between is its
    /// own.
    pub fn count<'a>(
        &mut self,
        lists: impl Iterator<Item = &'a [u32]>,
        mut own: impl FnMut(usize, u32),
    ) -> u32 {
        self.count = self.count.wrapping_add(1);
        if self.count == 0 {
            self.seen.fill(0);
            self.count = 1;
        }
        let mut all = 0;
        for (i, list) in lists.enumerate() {
            let mut n = 0;
            for p in list {
                // Every page that is read counts, whatever its number: one left out would seem
                // free.
                if *p as usize >= self.seen.len() {
                    self.seen.resize(*p as usize + 1, 0);
                }
                if let Some(s) = self.seen.get_mut(*p as usize).filter(|s| **s != self.count) {
                    (*s, n) = (self.count, n + 1);
                }
            }
            own(i, n);
            all += n;
        }
        all
    }
}

/// One request with a slot, as the next batch sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RequestAsk<'a> {
    /// It may run in the next batch: its client has room for output, and its pages are there.
    pub runs: bool,
    /// The tokens of it that went in: of its prompt, and once that is in, of its answer too.
    pub at: u32,
    /// The tokens of its prompt. Once all of them are in, it runs one step a batch.
    pub len: u32,
    /// Its next piece of prompt ends here at the latest, because a state is kept there or its pages
    /// reach no further. 0, or a place that it has passed: no such bound.
    pub stop: u32,
    /// Ranges of prompt tokens that must go in together: from the first of each pair on, before the
    /// second. A batch has all tokens of a range or none. In rising order, without overlap.
    pub groups: &'a [(u32, u32)],
    /// The draft tokens that it would try behind its last token. Steps are kept free for them, and
    /// only the oldest prompt's next piece goes before them.
    pub draft_tokens: u32,
}

impl RequestAsk<'_> {
    /// The tokens of its prompt that have not gone in yet.
    fn remaining(&self) -> u32 {
        self.len.saturating_sub(self.at)
    }

    /// It may run and has prompt tokens to go in.
    fn reads(&self) -> bool {
        self.runs && self.at < self.len
    }

    /// Where its next piece ends at the latest: at its stop, or at the prompt's end.
    fn end(&self) -> u32 {
        if self.stop > self.at {
            self.stop.min(self.len)
        } else {
            self.len
        }
    }

    /// How many prompt tokens go in where `room` steps are left: up to its stop or its end if that
    /// is within the room, or else up to a multiple of `grain`. If a later place within the room
    /// ends a group ([`Self::groups`]), it goes on to there. If the cut would fall inside a group,
    /// it ends in front of that group.
    fn piece(&self, room: u32, k: Knobs) -> u32 {
        let end = self.end();
        let most = self.at.saturating_add(room.min(k.chunk)).min(end);
        let to = if end <= most {
            end
        } else {
            most - most % k.grain.max(1)
        };
        let whole = self
            .groups
            .iter()
            .rev()
            .find(|(_, behind)| to < *behind && *behind <= most)
            .map(|(_, behind)| *behind);
        let cut = || {
            self.groups
                .iter()
                .find(|(first, behind)| *first < to && to < *behind)
                .map(|(first, _)| *first)
        };
        whole.or_else(cut).unwrap_or(to).saturating_sub(self.at)
    }

    /// The least that goes in at once where `room` steps are left: up to the next multiple of
    /// `grain`, or the whole group that begins here.
    fn least(&self, room: u32, k: Knobs) -> u32 {
        let group = self
            .groups
            .iter()
            .find(|(first, _)| *first == self.at)
            .map_or(0, |(first, behind)| behind - first);
        self.piece(room.min(group.max(k.grain).max(1)), k)
    }
}

/// **Sets tokens aside for short prompts**, so that a short question does not wait until a long
/// prompt that arrived earlier is in. With `n` prompts that may run, a prompt is short if the rest
/// of it, up to its stop or its end, is no more than an `n`th of `tokens`. `takes` gets the tokens
/// of each short prompt and is left as it is for the others. The oldest prompt gets nothing here.
/// Returns how many tokens are set aside.
///
/// **The oldest is never kept out, however many short ones come.** At most `n - 1` pass it, each
/// with an `n`th or less, so at least an `n`th is left for it, and never less than its next piece,
/// also where that is a group.
fn reserve_short_prompts<'a>(
    request: impl Fn(usize) -> RequestAsk<'a>,
    k: Knobs,
    tokens: u32,
    takes: &mut [u32],
) -> u32 {
    let n = takes.len();
    let prompts = || (0..n).map(|i| (i, request(i))).filter(|(_, r)| r.reads());
    let Some((_, oldest)) = prompts().next() else {
        return 0;
    };
    let each = tokens
        .checked_div(prompts().count() as u32)
        .unwrap_or(0)
        .min(k.chunk);
    let most = tokens.saturating_sub(oldest.least(u32::MAX, k));
    let mut aside = 0;
    for (i, r) in prompts().skip(1) {
        let needs = r.end() - r.at;
        if needs <= each && aside + needs <= most {
            takes[i] = needs;
            aside += needs;
        }
    }
    aside
}

/// **An attention that is quick for a long piece of a prompt while its text finds room**
/// ([`Dealing::long_prompts`]): a request with more than `over` tokens in a step takes the quick
/// form if its whole text, read before and in this step, in tiles of `tile`, fits into `room`
/// behind those before it. One that does not fit is read by the form for short pieces, which takes
/// many times as long.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LongPrompts {
    /// The tokens of all texts together that the quick form holds in a step.
    pub room: u32,
    /// The most tokens of a request in a step that take the form for short pieces.
    pub over: u32,
    /// A text takes a whole number of these.
    pub tile: u32,
}

/// How the tokens of a batch are dealt out ([`pack_batch`]). From [`Knobs`] alone: in the order of
/// the requests, and as many as a plan holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dealing {
    /// How large a piece of a prompt is, and where it may end.
    pub knobs: Knobs,
    /// The most tokens of a batch that has prompt tokens while a request is decoding, draft tokens
    /// among them. A larger plan is used only if none within the limit holds a token of each
    /// decoding request and the prompt's next piece.
    pub most_beside_answers: Option<u32>,
    /// A prompt that needs no more than an equal share of a batch's prompt tokens goes in whole,
    /// before longer ones that came sooner.
    pub short_pass: bool,
    /// The plans' attention holds so much of long prompts in its quick form. One whose text finds
    /// no room there waits for the next batch, but for the first prompt of the batch. `None`:
    /// nothing waits for it.
    pub long_prompts: Option<LongPrompts>,
}

impl From<Knobs> for Dealing {
    fn from(knobs: Knobs) -> Self {
        Dealing {
            knobs,
            most_beside_answers: None,
            short_pass: false,
            long_prompts: None,
        }
    }
}

/// What a plan must take to run a prompt beside `requests`, all of which may run, and how many
/// steps are kept free for their draft tokens. If no plan takes those beside a prompt, none are
/// kept.
fn beside_a_prompt<'a>(
    requests: impl Iterator<Item = RequestAsk<'a>>,
    plans: &[Option<PlanLimits>],
) -> (Asks, u32) {
    let mut wide = Asks {
        silent: true,
        prompts: true,
        ..Asks::default()
    };
    let mut kept = 0u32;
    for r in requests {
        let answers = r.at >= r.len;
        let tries = if answers { r.draft_tokens } else { 0 };
        wide.requests += 1;
        wide.answers |= answers;
        wide.draft_tokens = wide.draft_tokens.max(tries);
        kept = kept.saturating_add(tries);
    }
    if !plans.iter().flatten().any(|p| fits(p, wide)) {
        (wide.draft_tokens, kept) = (0, 0);
    }
    (wide, kept)
}

/// Decides what the requests of the next batch run, and its plan: the smallest that holds them. Of
/// two equally small ones, a batch without prompt tokens takes the one that is not for draft
/// tokens. `request(i)` gives the requests, **the oldest first**. `dealt[i]` becomes the steps of
/// request `i`, 0 for one that has no part. `input`: the most prompt tokens, over all requests.
/// `None`: no request runs.
///
/// A running request takes one step. A prompt takes what is left of the widest plan, less one step
/// for each running request behind it. The oldest prompt never takes less than its next piece, so
/// it cannot be kept out for ever. The first prompt that finds no room in the plan ends the packing
/// of prompts, so that no later one overtakes it. One that only `input` keeps out is passed over.
///
/// **Draft tokens** ([`RequestAsk::draft_tokens`]) are added afterwards by the caller. Here the
/// steps that they want are left free: a prompt takes only what the running requests and all draft
/// tokens leave, except that the oldest prompt gets at least its next piece.
///
/// While a request is decoding, the batch is bounded by [`Dealing::most_beside_answers`].
///
/// With [`Dealing::short_pass`] the tokens of the short prompts are kept for them as a running
/// request's step is, and the others share the rest in this order. If the plans are too small for
/// all running requests beside a prompt, no short prompt passes another.
///
/// **Where no plan takes prompts and answers together, a batch has one kind, and prompts go
/// first.** That keeps no answer waiting for ever: a further prompt comes only with a free request
/// slot, and a slot gets free only as an answer ends.
///
/// With [`Dealing::long_prompts`] a long piece whose text no longer fits into that room is passed
/// over, and later prompts may go in. The first prompt goes in whatever its text is, so the one
/// that stands first in the caller's order is never passed over.
pub fn pack_batch<'a>(
    n: usize,
    request: impl Fn(usize) -> RequestAsk<'a>,
    plans: &[Option<PlanLimits>],
    how: impl Into<Dealing>,
    input: u32,
    dealt: &mut Vec<u32>,
) -> Option<u32> {
    let Dealing {
        knobs: k,
        most_beside_answers,
        short_pass,
        long_prompts,
    } = how.into();
    dealt.clear();
    dealt.resize(n, 0);
    // Where no plan takes both, prompts and answers go in batches of their own, and prompts first:
    // the requests that decode wait for the prompts that may run.
    let of_prompts = || plans.iter().flatten().filter(|p| p.takes_prompts);
    let apart =
        input > 0 && of_prompts().next().is_some() && !of_prompts().any(|p| p.takes_answers);
    let reads = apart && (0..n).any(|i| request(i).reads());
    let request = |i: usize| {
        let r = request(i);
        RequestAsk {
            runs: r.runs && !(reads && r.at >= r.len),
            ..r
        }
    };
    let all = || (0..n).map(&request).filter(|r| r.runs);
    let running = all().filter(|r| r.at >= r.len).count() as u32;
    // The widest plan that takes prompts beside so many requests, and their draft tokens too if
    // some plan takes those beside a prompt.
    let (wide, kept) = beside_a_prompt(all(), plans);
    let sizes = || {
        plans
            .iter()
            .flatten()
            .filter(|p| fits(p, wide))
            .map(|p| p.max_steps)
    };
    let bound = most_beside_answers
        .filter(|_| running > 0)
        .map_or(u64::MAX, u64::from);
    // The cap keeps no decoding request out: a plan without a step for a prompt beside them is not
    // chosen because of it.
    let roomy = || sizes().filter(|n| *n > u64::from(running));
    let most = roomy()
        .filter(|n| *n <= bound)
        .max()
        .or_else(|| roomy().min())
        .or_else(|| sizes().max());
    let most = u32::try_from(most.unwrap_or(0)).unwrap_or(u32::MAX);
    // The plans are so small that not every request can run beside a prompt. Then each request is
    // tried on its own, the oldest first, and one that no plan holds beside those before it is
    // paused.
    let tight = most < running || most == 0;
    let holds = |x: Asks| plans.iter().flatten().any(|p| fits(p, x));
    let widest = plans
        .iter()
        .flatten()
        .map(|p| p.max_steps)
        .max()
        .and_then(|n| u32::try_from(n).ok());
    let room = if tight { widest.unwrap_or(0) } else { most };
    // The steps that are left free for draft tokens.
    let kept = if tight { 0 } else { kept };
    // The tokens that are kept for short prompts whose turn is still to come.
    let mut aside = match short_pass && !tight {
        true => reserve_short_prompts(
            request,
            k,
            room.saturating_sub(running.saturating_add(kept)).min(input),
            dealt,
        ),
        false => 0,
    };
    let mut quick = long_prompts.map_or(0, |l| l.room);
    let mut x = Asks::default();
    let (mut left, mut input, mut behind, mut open, mut first) =
        (room, input, if tight { 0 } else { running }, true, true);
    for (i, take) in dealt.iter_mut().enumerate() {
        let (r, whole) = (request(i), std::mem::take(take));
        aside -= whole;
        if !r.runs {
            continue;
        }
        let token = r.at >= r.len;
        // What is left of `input` is less than its next piece. It is passed over, and a shorter one
        // may still go in, as in [`crate::pick`].
        if !token && r.piece(input - aside, k) == 0 {
            first = false;
            continue;
        }
        let mut n = 0;
        if token {
            behind = behind.saturating_sub(1);
            n = left.min(1);
        } else if whole > 0 {
            n = whole;
        } else if open {
            let tokens = r.piece(
                left.saturating_sub(behind.saturating_add(aside).saturating_add(kept))
                    .min(input - aside),
                k,
            );
            // The oldest prompt takes its next piece, whatever stands behind it.
            let least = if first {
                r.least(left.min(input), k)
            } else {
                0
            };
            (n, first) = (tokens.max(least), false);
        }
        if let Some(l) = long_prompts.filter(|l| !token && n > l.over) {
            let text = (r.at + n).next_multiple_of(l.tile.max(1));
            match quick.checked_sub(text) {
                Some(rest) => quick = rest,
                None if x.prompts => continue,
                None => {}
            }
        }
        let with = |n: u32| Asks {
            requests: x.requests + 1,
            steps: x.steps + n,
            prompts: x.prompts || !token,
            answers: x.answers || token,
            // Of a prompt only the step of its last token gives an output.
            silent: x.silent || !token && (n > 1 || r.at + 1 < r.len),
            ..x
        };
        if tight && n > 0 && !holds(with(n)) {
            // A smaller piece may still find room: the least that goes in at once.
            n = if token { 0 } else { r.least(n, k) };
            n = if n > 0 && holds(with(n)) { n } else { 0 };
        }
        open &= token || n > 0;
        if n > 0 {
            x = with(n);
            (*take, left) = (n, left - n);
            input -= if token { 0 } else { n };
        }
    }
    let of = (0u32..)
        .zip(plans)
        .filter_map(|(i, p)| Some((i, p.as_ref()?)));
    // Of two plans with equally many steps the one for draft tokens may run other kernels, so a
    // batch of decode steps alone takes it only if no other holds it. A request with draft tokens
    // gets a plan for them afterwards.
    let plan = of
        .filter(|(_, p)| x.steps > 0 && fits(p, x))
        .min_by_key(|(_, p)| {
            (
                p.max_steps,
                !x.prompts && p.max_proposed_tokens > 0,
                p.max_requests,
            )
        });
    plan.map(|(i, _)| i)
}

#[cfg(test)]
#[path = "active_requests_tests.rs"]
mod tests;
