//! **Which step class a batch with prompt tokens is cut to.** The class
//! of a batch is the number of steps that its plan holds. A step takes as long as its
//! class, however few tokens it runs, and no request gets its first token before the step that
//! takes in its last prompt token is over. So a wide class can hold back prompts that a narrower
//! one would have finished sooner.
//!
//! [`Times::cap`] works out for each class, from the times that this server measured, when every
//! waiting request would get its first token. Of the classes that give the oldest prompt its first
//! token clearly sooner it takes the one with the smallest sum of these times. The rule only makes
//! a batch smaller. The oldest prompt still goes in first, so nobody waits for ever, and a long
//! prompt does not pay for short ones behind it.
use crate::{plans, Knobs};
use coral_runtime_requests::PlanLimits;
use std::cmp::Reverse;
use std::collections::BTreeMap;

/// The time of a class is the median of this many of its last batches, so one batch that was held
/// up changes nothing.
const LAST: usize = 5;

/// A class counts as measured from this many batches on.
const LEAST: usize = 3;

/// A class is no longer measured once this many batches of other classes were timed since its last
/// one. Otherwise a few batches that were held up could keep a class out for good.
const FRESH: u64 = 256;

/// A batch is cut only if the oldest prompt gets its first token sooner by at least one part in
/// this many. So a prompt too long for a narrower class keeps the widest one, whoever waits behind
/// it. The margin is needed because two narrow batches in place of a wide one can look a little
/// faster than they are: the two classes may have been timed behind texts of different length, and
/// the correction for that ([`ByTimes`](crate::active_requests::ByTimes)) is off by some
/// hundredths.
const SOONER: u64 = 8;

/// How many microseconds the batches of each prompt class took in this server. They are only
/// measured: no table and no option supplies them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Times {
    /// The last batches of each class, by its steps, the newest at the end.
    of: BTreeMap<u64, Vec<u64>>,
    /// How many batches were timed so far, and for each class the value of that count at its last
    /// batch.
    now: u64,
    at: BTreeMap<u64, u64>,
    /// The time of each class that is measured, by rising steps.
    known: Vec<(u64, u64)>,
}

/// Reusable scratch lists for [`Times::cap`], cleared before each call.
#[derive(Default)]
pub(crate) struct Scratch {
    pub(crate) prompts: Vec<Prompt>,
    wait: Vec<Prompt>,
    /// Eligible prompt plans `(steps, max_requests, interpolated_us)`, sorted by rising `steps`
    /// with distinct `steps`.
    classes: Vec<(u64, u64, Option<u64>)>,
    /// Distinct narrower candidate caps.
    caps: Vec<u32>,
}

/// The median of `last`, once there are enough of them.
fn median(last: &[u64]) -> Option<u64> {
    if last.len() < LEAST {
        return None;
    }
    let mut all = [0u64; LAST];
    let n = last.len().min(LAST);
    all[..n].copy_from_slice(&last[..n]);
    all[..n].sort_unstable();
    Some(all[n / 2])
}

/// A request that still has prompt tokens to take in: how many are in, and how many are left.
#[derive(Clone, Copy)]
pub(crate) struct Prompt {
    pub(crate) taken: u32,
    pub(crate) left: u32,
}

impl Prompt {
    /// The tokens that go in a batch with room for `room`: all that are left, or up to a multiple
    /// of `grain`.
    fn takes(&self, room: u32, grain: u32) -> u32 {
        let end = self.taken + self.left.min(room);
        let end = if self.left <= room {
            end
        } else {
            end - end % grain
        };
        end.saturating_sub(self.taken)
    }
}

/// When prompts get their first tokens, in microseconds from now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Firsts {
    /// The times of all of them, added up.
    sum: u64,
    /// The time of the oldest one.
    first: u64,
}

impl Times {
    /// A batch of a class of `steps` steps took `us` microseconds. Counted as at most what 32 bits
    /// hold, over an hour.
    pub(crate) fn observe_step_time(&mut self, steps: u64, us: u64) {
        self.now += 1;
        self.at.insert(steps, self.now);
        let last = self.of.entry(steps).or_default();
        last.push(us.clamp(1, u32::MAX.into()));
        if last.len() > LAST {
            last.remove(0);
        }
        let (at, now) = (&self.at, self.now);
        self.of
            .retain(|steps, _| at.get(steps).is_some_and(|at| now - at < FRESH));
        self.known.clear();
        for (steps, last) in &self.of {
            if let Some(m) = median(last) {
                self.known.push((*steps, m));
            }
        }
    }

    /// The classes that are measured, by their steps, each with its time.
    pub(crate) fn all(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.known.iter().copied()
    }

    /// The time of a class of `steps` steps: as measured, or interpolated between the measured
    /// classes on both sides. A class narrower than all measured ones counts as the narrowest of
    /// them. `None` for a wider one, and before two are measured.
    fn at(&self, steps: u64) -> Option<u64> {
        if self.known.len() <= 1 {
            return None;
        }
        let pos = self.known.partition_point(|(x, _)| *x < steps);
        let (x1, y1) = *self.known.get(pos)?;
        if x1 == steps || pos == 0 {
            return Some(y1);
        }
        let (x, y) = self.known[pos - 1];
        let [x, y, x1, y1, at] = [x, y, x1, y1, steps].map(i128::from);
        u64::try_from(y + (y1 - y) * (at - x) / (x1 - x)).ok()
    }

    /// Builds the sorted prompt-class lookup table in `classes`.
    fn fill_classes(
        &self,
        buckets: &[Option<PlanLimits>],
        classes: &mut Vec<(u64, u64, Option<u64>)>,
    ) {
        classes.clear();
        for (_, b) in plans(buckets) {
            if b.takes_silent_steps && b.takes_prompts {
                classes.push((b.max_steps, b.max_requests, None));
            }
        }
        classes.sort_unstable_by_key(|&(steps, _, _)| steps);
        // Merge duplicate step counts, keeping the largest number of requests for each step count.
        let mut out = 0;
        for i in 0..classes.len() {
            let (steps, requests, _) = classes[i];
            if out > 0 && classes[out - 1].0 == steps {
                classes[out - 1].1 = classes[out - 1].1.max(requests);
            } else {
                classes[out] = (steps, requests, self.at(steps));
                out += 1;
            }
        }
        classes.truncate(out);
    }

    /// The time of a batch with `steps` steps of `requests` requests, some of them without output:
    /// that of the smallest class that holds it.
    #[inline]
    fn batch_from(classes: &[(u64, u64, Option<u64>)], requests: u32, steps: u32) -> Option<u64> {
        let req_steps = u64::from(steps);
        let of_requests = u64::from(requests);
        classes
            .iter()
            .find(|&&(s, r, _)| s >= req_steps && r >= of_requests)
            .and_then(|&(_, _, us)| us)
    }

    /// [`Self::firsts_in`] with the classes of `buckets`.
    #[cfg(test)]
    fn firsts(
        &self,
        prompts: &[Prompt],
        runs: u32,
        cap: u32,
        buckets: &[Option<PlanLimits>],
        grain: u32,
    ) -> Option<Firsts> {
        let mut classes = Vec::new();
        self.fill_classes(buckets, &mut classes);
        let mut wait = Vec::new();
        Self::firsts_in(prompts, runs, cap, &classes, grain, &mut wait)
    }

    /// When `prompts` get their first tokens if no batch from now on has more than `cap` steps, by
    /// the batches that [`pack_batch`](crate::active_requests::pack_batch) then makes. `runs`
    /// requests run beside them, and so does each of `prompts` once it has its first token. `None`:
    /// a batch would take no token, the time of a class is not known, or the times are too large to
    /// add.
    fn firsts_in(
        prompts: &[Prompt],
        runs: u32,
        cap: u32,
        classes: &[(u64, u64, Option<u64>)],
        grain: u32,
        wait: &mut Vec<Prompt>,
    ) -> Option<Firsts> {
        let grain = grain.max(1);
        wait.clear();
        wait.extend_from_slice(prompts);
        let (mut now, mut all, mut requests) = (0u64, Firsts::default(), runs);
        while let Some((head, behind)) = wait.split_first_mut() {
            let mut room = cap.checked_sub(requests)?;
            // As many batches as the first prompt fills alone, all at once, so a long prompt is not
            // walked batch by batch. Its last tokens need not fill a page.
            let whole = room - room % grain;
            let alone = head.taken % grain == 0
                && whole > 0
                && behind.iter().all(|p| p.takes(room - whole, grain) == 0);
            if alone && head.left > room {
                let n = (head.left - room).div_ceil(whole);
                now = now.checked_add(
                    Self::batch_from(classes, requests + 1, requests + whole)?
                        .checked_mul(n.into())?,
                )?;
                (head.taken, head.left) = (head.taken + n * whole, head.left - n * whole);
            }
            // One batch. The room that a prompt leaves because its piece ends at a page may hold
            // the last tokens of a later one.
            let (mut some, mut parts) = (0u32, 0u32);
            for p in wait.iter_mut() {
                let n = p.takes(room, grain);
                (p.taken, p.left) = (p.taken + n, p.left - n);
                (some, room, parts) = (some + n, room - n, parts + u32::from(n > 0));
            }
            if some == 0 {
                return None;
            }
            now = now.checked_add(Self::batch_from(
                classes,
                requests + parts,
                requests + some,
            )?)?;
            let before = wait.len();
            if wait.first().is_some_and(|p| p.left == 0) && all.first == 0 {
                all.first = now;
            }
            wait.retain(|p| p.left > 0);
            let done = u32::try_from(before - wait.len()).ok()?;
            all.sum = all.sum.checked_add(now.checked_mul(done.into())?)?;
            requests += done;
        }
        Some(all)
    }

    /// The steps of the class that a batch is cut to, for `runs` running requests and the prompts
    /// in `scratch`. `(steps, requests)`: the size of the class that it would run in otherwise.
    /// `None`: it stays whole.
    pub(crate) fn cap(
        &self,
        runs: u32,
        (steps, requests): (u64, u64),
        buckets: &[Option<PlanLimits>],
        k: Knobs,
        scratch: &mut Scratch,
    ) -> Option<u32> {
        let widest = u32::try_from(steps).unwrap_or(u32::MAX);
        if self.known.len() <= 1
            || k.chunk < widest
            || (k.steps_per_batch != 1 && !k.token_from_host)
        {
            return None;
        }
        self.fill_classes(buckets, &mut scratch.classes);
        let uncut = Self::firsts_in(
            &scratch.prompts,
            runs,
            widest,
            &scratch.classes,
            k.grain,
            &mut scratch.wait,
        )?;
        let good = |f: &Firsts| f.first <= uncut.first - uncut.first / SOONER && f.sum < uncut.sum;
        scratch.caps.clear();
        for (_, b) in plans(buckets) {
            if b.takes_silent_steps
                && b.takes_prompts
                && b.max_steps < steps
                && b.max_requests >= requests
            {
                if let Ok(cap) = u32::try_from(b.max_steps) {
                    scratch.caps.push(cap);
                }
            }
        }
        scratch.caps.sort_unstable();
        scratch.caps.dedup();
        let mut best: Option<(u64, Reverse<u32>)> = None;
        for &cap in &scratch.caps {
            let Some(f) = Self::firsts_in(
                &scratch.prompts,
                runs,
                cap,
                &scratch.classes,
                k.grain,
                &mut scratch.wait,
            ) else {
                continue;
            };
            if good(&f) {
                let key = (f.sum, Reverse(cap));
                if best.is_none_or(|b| key < b) {
                    best = Some(key);
                }
            }
        }
        best.map(|(_, Reverse(cap))| cap)
    }
}

#[cfg(test)]
#[path = "classes_tests.rs"]
mod tests;
