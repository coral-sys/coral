//! **How many pages are restored from host memory, or offloaded to it, in one iteration**
//! ([`Pace`]). Each restored page is a submission of its own, which this thread submits while the
//! devices run a step or a draft pass. If that takes longer than the step, it holds up the next
//! launch, and with it every request's token. So an iteration submits no more than half of that
//! step has time for, or most of that pass, judged by how long the last one ran and by what a page
//! has cost this thread. Beside a pass it may take longer on purpose ([`Pace::pages_to_restore`]).
//!
//! **Where the copies share the queue of the steps**, the GPU makes them between that step and the
//! next one, and every token waits for them there too. So half of the step also has to be enough
//! for the GPU, by what a page has taken it, and for both directions together
//! ([`Pace::copy_time_budget`]). No other limit is needed there: the copies of the iteration before
//! come before the step that runs, whether their end was seen or not, so there is no need to wait
//! for them.
//!
//! **Where they have a queue of their own beside draft passes**, the GPU copies a step's tokens to
//! the host in turn with offloaded pages, whatever their queues. So an offloaded piece has to be
//! over before the next tokens are due: it gets half of the step that runs, by how long the last
//! one of its plan ran and what a page takes the GPU ([`Pace::pages_to_offload`]). It goes after
//! the last pages that are restored, since a request waits for those.
//!
//! The scheduler measures all of these times. Until it has, values that were measured with the
//! model on the card are used ([`CopyPacing`]), so no number here is specific to one GPU. This is
//! about timing only: which pages are copied, and that each arrives in its place, is up to the
//! session.
use coral_server_scheduling_policy::CopyPacing;
use std::collections::VecDeque;
use std::time::Duration;

/// After how many copies in a row that were over in time a GPU that seems slow is tried with more
/// pages at once. So at most one in this many holds up tokens for it.
const IN_TIME: u32 = 64;

/// The direction in which a page is copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Direction {
    /// From the host's memory to the GPU.
    Restore,
    /// From the GPU to the host's memory.
    Offload,
}

/// A batch in flight.
struct Went {
    plan: u32,
    at: Duration,
    /// When its submission began: before `at` where the submission itself takes long.
    began: Duration,
    /// It has no token of a prompt.
    quiet: bool,
    /// How many copied pages come between it and the batch before it, on the queue of the steps.
    behind_pages: u32,
}

/// Pages that were submitted after one batch, on the queue of the steps.
struct QueuedCopies {
    /// The pages whose end was not seen yet, and those whose end was seen.
    pages: u32,
    ended: u32,
    /// How many batches had been submitted by then. The GPU begins with these pages once all of
    /// those are over.
    batches: u64,
    /// When that was the case. `None`: one of those batches still runs.
    began: Option<Duration>,
    /// Something other than pages is among them, so their time says nothing about a page.
    mixed: bool,
}

/// The measured times, from which the limits follow.
#[derive(Default)]
pub(super) struct Pace {
    clock: Option<Box<dyn Fn() -> Duration + Send>>,
    /// What is used until a step and a page were timed. `None`: nothing was given, and pages go one
    /// by one.
    pub(super) first: Option<CopyPacing>,
    /// The copies share the queue of the steps.
    pub(super) shared: bool,
    /// The batches in flight, the oldest first.
    out: VecDeque<Went>,
    /// How many batches were submitted, and how many pages since the last of them, where copies
    /// share its queue.
    batches: u64,
    pages_since: u32,
    /// The pages on that queue whose end was not seen yet, the oldest first.
    copies: VecDeque<QueuedCopies>,
    /// When the last batch was over. The next one began then, if it had been submitted by then.
    back: Duration,
    /// By plan: how long its last batch ran, in nanoseconds. 0: not known.
    ran: Vec<u64>,
    /// The same for the batch that finished last.
    last: u64,
    /// How long the last batch without a prompt ran. 0: not known.
    quiet: u64,
    /// What a restored page costs this thread, in nanoseconds: a running mean. 0: none was
    /// submitted yet.
    page_thread_ns: u64,
    /// `pass`: when the draft pass in flight was submitted. `pass_waited`: how long after that this
    /// thread began to wait for it. `pass_ran`: how long the last pass ran, in nanoseconds. 0: not
    /// known.
    pass: Option<Duration>,
    pass_waited: u64,
    pass_ran: u64,
    /// What a page takes the GPU, on whichever queue the copies are, in nanoseconds. 0: not known.
    page_card_ns: u64,
    /// For the copies' own queue. `late`: how many times in a row nothing was over at the first
    /// look after the queue began. `counted_late`: whether that was so since it last began.
    /// `in_time`: how many times in a row everything was over.
    late: u32,
    counted_late: bool,
    in_time: u32,
    /// A step with prompt tokens ran since that queue last began. It can be as long as twenty
    /// turns, so that all pages are over by the end of it says nothing about what a page takes.
    beside_prompt: bool,
    /// Since when that queue has had work without a gap, with all that ended before already
    /// counted. `None`: it is empty, or its times say nothing about pages.
    busy: Option<Duration>,
}

fn nanos(t: Duration) -> u64 {
    u64::try_from(t.as_nanos()).unwrap_or(u64::MAX)
}

/// The running mean `mean` with one more value. A single value that something else held up loses
/// its influence soon.
fn mean_with(mean: u64, one: u64) -> u64 {
    if mean == 0 {
        one.max(1)
    } else {
        (3 * (mean / 4)).saturating_add(one / 4).max(1)
    }
}

impl Pace {
    /// How many pages go at once while the time of a step is not known.
    fn first_pages(&self) -> u32 {
        self.first.map_or(1, |f| f.pages)
    }

    /// The assumed cost of a page until one was submitted, in nanoseconds.
    fn first_time(&self) -> u64 {
        self.first.map_or(1, |f| nanos(f.page_time).max(1))
    }

    /// `cost`, or the assumed cost if none was measured.
    fn known(&self, cost: u64) -> u64 {
        if cost == 0 {
            self.first_time()
        } else {
            cost
        }
    }

    /// Measures by `clock`, which must never go backwards, and uses `first` until it has measured
    /// something.
    pub(super) fn by(&mut self, clock: impl Fn() -> Duration + Send + 'static, first: CopyPacing) {
        self.clock = Some(Box::new(clock));
        self.first = Some(first);
    }

    /// What the clock says. Without one it stands still.
    pub(super) fn now(&self) -> Duration {
        self.clock.as_ref().map_or(Duration::ZERO, |c| c())
    }

    /// Notes that a batch of `plan` was submitted. `quiet`: it has no prompt token.
    pub(super) fn went(&mut self, plan: u32, quiet: bool) {
        self.beside_prompt |= !quiet;
        if let Some(clock) = &self.clock {
            let behind_pages = std::mem::take(&mut self.pages_since);
            self.batches += 1;
            let at = clock();
            self.out.push_back(Went {
                plan,
                at,
                began: at,
                quiet,
                behind_pages,
            });
        }
    }

    /// Notes that the submission of the newest batch began at `began`, by [`Pace::now`]. A backend
    /// may let a submission wait for the first launches of the same batch, so that the devices work
    /// long before [`Pace::went`] hears of it.
    pub(super) fn submission_began(&mut self, began: Duration) {
        if let Some(went) = self.out.back_mut() {
            went.began = began.min(went.at);
        }
    }

    /// Notes that the oldest batch is over. Returns how long it took, in nanoseconds, for the
    /// counts: since its submission began or the one before it was over, whichever was later,
    /// including the copies before it. 0 without a clock. The limits for copies go by the time from
    /// the end of its submission on, since no copy is submitted during one.
    pub(super) fn record_arrival(&mut self) -> u64 {
        let (
            Some(clock),
            Some(Went {
                plan,
                at,
                began,
                quiet,
                behind_pages,
            }),
        ) = (&self.clock, self.out.pop_front())
        else {
            return 0;
        };
        let now = clock();
        let slot = plan as usize;
        if self.ran.len() <= slot {
            self.ran.resize(slot + 1, 0);
        }
        let took = nanos(now.saturating_sub(at.max(self.back)));
        // The GPU made the copies before it first.
        let copied = u64::from(behind_pages).saturating_mul(self.page_card_ns);
        self.last = took.saturating_sub(copied).max(1);
        self.ran[slot] = self.last;
        if quiet {
            self.quiet = self.last;
        }
        let whole = nanos(now.saturating_sub(began.max(self.back)));
        self.back = now;
        let back = self.batches - self.out.len() as u64;
        self.copies
            .iter_mut()
            .filter(|c| c.began.is_none() && c.batches <= back)
            .for_each(|c| c.began = Some(now));
        whole
    }

    /// How many pages may be submitted for restore now, while the oldest batch runs: at least one.
    pub(super) fn pages(&self) -> u32 {
        let runs = self
            .out
            .front()
            .and_then(|went| self.ran.get(went.plan as usize))
            .filter(|t| **t > 0);
        self.pages_in(runs.map(|t| t / 2), Direction::Restore)
            .max(1)
    }

    /// **The time for copies in one turn on the queue of the steps**, in nanoseconds: half of the
    /// oldest batch in flight. Restores and offloads share it, since both come before the next
    /// step. With nothing in flight, the next request waits for this thread and behind these pages,
    /// so half of the last batch is used. `None`: not known.
    pub(super) fn copy_time_budget(&self) -> Option<u64> {
        let runs = self
            .out
            .front()
            .map_or(Some(&self.last), |went| self.ran.get(went.plan as usize));
        runs.filter(|t| **t > 0).map(|t| t / 2)
    }

    /// What a page costs in `direction`, in nanoseconds. For a restore that is the time of this
    /// thread, or of the GPU if that is longer and the next step waits for it. For an offload it is
    /// the time of the GPU.
    ///
    /// **What an offloaded piece costs this thread is not counted as a cost of its pages.** Nearly
    /// all of it is the search for the piece, which takes as long for one page as for hundreds.
    /// Divided among the pages, it would make each page of a small piece as expensive as a search.
    /// No turn would have time for a second page then, the next piece would be one page again, and
    /// so on for good.
    fn cost(&self, direction: Direction) -> u64 {
        match direction {
            Direction::Restore => self.known(self.page_thread_ns).max(if self.shared {
                self.known(self.page_card_ns)
            } else {
                0
            }),
            Direction::Offload => self.known(self.page_card_ns),
        }
    }

    /// How many pages `time` has room for in `direction`.
    pub(super) fn pages_in(&self, time: Option<u64>, direction: Direction) -> u32 {
        time.map_or(self.first_pages(), |t| {
            u32::try_from(t / self.cost(direction)).unwrap_or(u32::MAX)
        })
    }

    /// The pages of an offloaded piece in the turn `time`, on the queue of the steps, after `back`
    /// restored pages in the same turn: as many as the remaining time has room for. **For a request
    /// that lacks room there are at least as many as half of the turn has time for**, and at least
    /// one. It waits just as the restored requests do, so each direction gets its half. The next
    /// piece goes only once the end of this one is seen, so with the little that a full turn leaves
    /// it would wait a step for next to nothing.
    pub(super) fn piece(&self, time: Option<u64>, back: u32, lacks: bool) -> u32 {
        let left = self.left_of(time, back, Direction::Restore);
        if lacks {
            self.pages_in(left.max(time.map(|t| t / 2)), Direction::Offload)
                .max(1)
        } else {
            self.pages_in(left, Direction::Offload)
        }
    }

    /// What `pages` copied in `direction` leave of `time`.
    fn left_of(&self, time: Option<u64>, pages: u32, direction: Direction) -> Option<u64> {
        time.map(|t| t.saturating_sub(u64::from(pages).saturating_mul(self.cost(direction))))
    }

    /// Notes that `pages` were submitted now. `mixed`: together with something else, such as a
    /// state.
    pub(super) fn copies_went(&mut self, pages: u32, mixed: bool) {
        if !self.shared || self.clock.is_none() || pages == 0 {
            return;
        }
        self.pages_since += pages;
        // With no batch in flight the GPU begins at once.
        let began = if self.out.is_empty() {
            Some(self.now())
        } else {
            None
        };
        match self
            .copies
            .back_mut()
            .filter(|c| c.batches == self.batches && c.began.is_none() == began.is_none())
        {
            Some(c) => (c.pages, c.mixed) = (c.pages + pages, c.mixed || mixed),
            None => self.copies.push_back(QueuedCopies {
                pages,
                ended: 0,
                batches: self.batches,
                began,
                mixed,
            }),
        }
    }

    /// Notes that the `over` oldest pages in flight have ended, as this thread sees now. **If some
    /// that followed a batch have ended while others that followed the same one still run, they
    /// ran one after another since its end**, which gives a page's time. If all of them are over it
    /// is unknown when the last one ended, so this only bounds a page's time from above.
    pub(super) fn copies_ended(&mut self, over: u32) {
        let (mut over, now) = (over, self.now());
        while let Some(c) = self.copies.front_mut().filter(|_| over > 0) {
            let n = over.min(c.pages);
            (over, c.pages, c.ended) = (over - n, c.pages - n, c.ended + n);
            let took = c
                .began
                .filter(|_| !c.mixed)
                .map(|b| (nanos(now.saturating_sub(b)) / u64::from(c.ended)).max(1));
            let some_run = c.pages > 0;
            if !some_run {
                self.copies.pop_front();
            }
            // This look says nothing about pages that followed an earlier batch: a step ran since
            // they ended.
            if let Some(took) = took.filter(|_| some_run || self.copies.is_empty()) {
                self.page_card_ns = if some_run {
                    mean_with(self.page_card_ns, took)
                } else {
                    self.known(self.page_card_ns).min(took)
                };
            }
        }
    }

    /// Notes that a draft pass was submitted. No step is in flight then, and the next one waits for
    /// the pass.
    pub(super) fn pass_went(&mut self) {
        self.pass = self.clock.as_ref().map(|c| c());
    }

    /// Notes that all work beside the pass is submitted, and this thread begins to wait for it.
    pub(super) fn pass_waits(&mut self) {
        if let (Some(clock), Some(went)) = (&self.clock, self.pass) {
            self.pass_waited = nanos(clock().saturating_sub(went));
        }
    }

    /// Notes that the pass is over. If this thread worked beside it for at least as long as the
    /// last pass ran, it was over before this thread looked, and the time is only an upper bound.
    /// **How long the thread waited does not tell which case it is**: the driver gets the last list
    /// of copies as the wait begins ([`Self::hands`]), so there is always something to wait for.
    pub(super) fn pass_came(&mut self) {
        let (Some(clock), Some(went)) = (&self.clock, self.pass.take()) else {
            return;
        };
        let all = nanos(clock().saturating_sub(went));
        let late = self.pass_ran > 0 && self.pass_waited >= self.pass_ran;
        self.pass_ran = if late { all.min(self.pass_ran) } else { all };
    }

    /// How many pages may be submitted for restore now, beside the oldest batch in flight or the
    /// draft pass that runs: at least one. `writes` requests go on, and `waits` have request slots
    /// and wait for their pages.
    ///
    /// **Beside a pass the next step waits for this thread.** Three quarters of the pass hold up no
    /// request. With more pages in a turn a waiting request needs fewer turns, each as long as a
    /// step and a pass, but all decoding requests wait for what goes beyond the pass in each turn.
    /// Over the whole restore, whatever its length, that pays off if there are fewer decoding
    /// requests for each waiting one than passes in a step. Then half of a step is allowed here
    /// too, and no token waits longer than that for it.
    ///
    /// The step's tokens are also delivered beside the pass, before any page is submitted, so the
    /// time that took is subtracted.
    pub(super) fn pages_to_restore(&self, writes: u32, waits: u32) -> u32 {
        let time = match (self.out.front(), self.pass) {
            (Some(went), _) => self
                .ran
                .get(went.plan as usize)
                .filter(|t| **t > 0)
                .map(|t| t / 2),
            (None, Some(went)) if self.pass_ran > 0 => {
                let on_purpose = u64::from(writes) * self.pass_ran < u64::from(waits) * self.quiet;
                let time = (self.pass_ran / 4 * 3).max(if on_purpose { self.quiet / 2 } else { 0 });
                Some(time.saturating_sub(nanos(self.now().saturating_sub(went))))
            }
            _ => None,
        };
        time.map_or(self.first_pages(), |t| {
            u32::try_from(t / self.known(self.page_thread_ns))
                .unwrap_or(u32::MAX)
                .max(1)
        })
    }

    /// How many restores may be in flight at once on the copies' own queue: **what the GPU copies
    /// in one turn**, a step without a prompt and its pass. Each turn submits as many as the last
    /// one finished, so the link always has work. More would only wait in line, and a request that
    /// lacks room would wait for an offload behind all of them.
    pub(super) fn in_flight(&self) -> u32 {
        if self.quiet == 0 {
            return self.first_pages();
        }
        u32::try_from((self.quiet + self.pass_ran) / self.known(self.page_card_ns))
            .unwrap_or(u32::MAX)
            .max(1)
    }

    /// How many restores may be in flight beside the step that runs, before its pass is submitted:
    /// what the GPU copies while the step runs. The session takes in its finished batches with the
    /// oldest first, so the pass does not count as over before these copies are.
    pub(super) fn pages_beside_step(&self) -> u32 {
        u32::try_from(self.running() / self.known(self.page_card_ns)).unwrap_or(u32::MAX)
    }

    /// How long the last batch of the plan that runs now took, in nanoseconds. 0: none runs, or it
    /// is not known.
    fn running(&self) -> u64 {
        let went = self.out.front();
        went.and_then(|went| self.ran.get(went.plan as usize))
            .copied()
            .unwrap_or(0)
    }

    /// How many pages may be offloaded before the tokens of the step that runs are due: at least
    /// one, however short a step is. A step with a prompt can take fifty times as long as one
    /// without, and a text's state goes only with the piece that has its last page: a piece sized
    /// for the short one takes three turns for a text, and its place waits for them. While the time
    /// of its plan is not known, that of a step without a prompt counts.
    pub(super) fn pages_to_offload(&self) -> u32 {
        let step = match self.running() {
            0 => self.quiet,
            ran => ran,
        };
        if step == 0 {
            return self.first_pages();
        }
        u32::try_from(step / 2 / self.cost(Direction::Offload))
            .unwrap_or(u32::MAX)
            .max(1)
    }

    /// What a restored page costs this thread, and any page the GPU, in nanoseconds. 0: not known.
    pub(super) fn page_costs(&self) -> (u64, u64) {
        (self.page_thread_ns, self.page_card_ns)
    }

    /// Drops all copies in flight: they failed, or the session ended.
    pub(super) fn copies_dropped(&mut self) {
        self.copies.clear();
    }

    /// Submits restores by calling `one`, which returns whether a page went, until it returns
    /// `false` or `most` calls succeeded. Returns how many succeeded.
    ///
    /// Where the driver takes many copies in one call, the last list goes later, with whatever the
    /// driver is asked next. That time is not in a page's cost: on an H100 some 3 us of 15 a page,
    /// for at most 128 pages. The quarter of a pass that is left free has room for it.
    pub(super) fn hands(&mut self, most: u32, mut one: impl FnMut() -> bool) -> u32 {
        let since = self.clock.as_ref().map(|c| c());
        let mut n = 0;
        while n < most && one() {
            n += 1;
        }
        if let (Some(clock), Some(since), 1..) = (&self.clock, since, n) {
            self.page_thread_ns = mean_with(
                self.page_thread_ns,
                nanos(clock().saturating_sub(since)) / u64::from(n),
            );
        }
        n
    }

    /// Notes that the copies' own queue is empty and pages are about to go there.
    pub(super) fn copies_begin(&mut self) {
        (self.busy, self.counted_late) = (self.clock.as_ref().map(|c| c()), false);
        self.beside_prompt = self.out.iter().any(|went| !went.quiet);
    }

    /// Notes that something other than a page, such as a state, went there: until the queue is
    /// empty its times say nothing about pages.
    pub(super) fn other_copy(&mut self) {
        self.busy = None;
    }

    /// Notes that of the pages on the copies' own queue `over` ended since the last look, and
    /// `left` are still in flight. If some are left, the queue had work all the time, so the others
    /// ran one after another, which gives a page's time. If none is left the queue may have been
    /// idle, so this bounds a page's time from above. If none ended a page takes longer, **or
    /// something held them up once**, so that counts only from the second time in a row on. A time
    /// above the first guess is lowered a little each time that all were over in time [`IN_TIME`]
    /// times in a row, since one that was too long would otherwise stay.
    ///
    /// If all restores of a whole turn were over, the next turn tries an eighth more, until some
    /// are left and the time is known. An offloaded piece is over whole or not at all, so none of
    /// it is ever left, and that rule would try more forever. The same goes for restores beside a
    /// step with prompt tokens, which is longer than the turn that their number is chosen for.
    pub(super) fn copies_seen(&mut self, direction: Direction, over: u32, left: u32) {
        let (Some(clock), Some(busy)) = (&self.clock, self.busy) else {
            return;
        };
        let now = clock();
        let each = |pages: u32| (nanos(now.saturating_sub(busy)) / u64::from(pages.max(1))).max(1);
        match (over, left) {
            (0, 0) => {}
            (0, _) => {
                if !std::mem::replace(&mut self.counted_late, true) {
                    (self.late, self.in_time) = (self.late + 1, 0);
                }
                if self.late > 1 {
                    self.page_card_ns = self.known(self.page_card_ns).max(each(left));
                }
            }
            (_, 0) => {
                let whole = self.quiet > 0
                    && direction == Direction::Restore
                    && !self.beside_prompt
                    && over >= self.in_flight();
                let card = self.known(self.page_card_ns).min(each(over));
                (self.page_card_ns, self.busy) = (if whole { card - card / 8 } else { card }, None);
                if !self.counted_late {
                    (self.late, self.in_time) = (0, self.in_time + 1);
                }
                if self.in_time >= IN_TIME {
                    self.in_time = 0;
                    let first = self.first_time();
                    self.page_card_ns = if self.page_card_ns > first {
                        (self.page_card_ns - self.page_card_ns / 8).max(first)
                    } else {
                        self.page_card_ns
                    };
                }
            }
            _ => {
                (self.page_card_ns, self.busy, self.late) =
                    (mean_with(self.page_card_ns, each(over)), Some(now), 0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch_scheduler_tests::FIRST_COPIES;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::Arc;

    /// A pace over a clock that the test sets, in microseconds.
    fn paced() -> (Pace, Arc<AtomicU64>) {
        let (mut p, now) = (Pace::default(), Arc::new(AtomicU64::new(0)));
        let t = Arc::clone(&now);
        p.by(move || Duration::from_micros(t.load(Relaxed)), FIRST_COPIES);
        (p, now)
    }

    /// The time of a batch is told with its submission, and the limit for pages goes by the time
    /// behind it.
    #[test]
    fn a_submission_is_told_and_sets_no_limit() {
        let mut limits = vec![];
        for began in [None, Some(1_000)] {
            let (mut p, now) = paced();
            now.store(16_000, Relaxed);
            p.went(3, true);
            if let Some(began) = began {
                p.submission_began(Duration::from_micros(began));
            }
            now.store(34_000, Relaxed);
            let told = p.record_arrival();
            assert_eq!(told, 1_000 * (34_000 - began.unwrap_or(16_000)));
            p.went(3, true);
            limits.push(p.pages_to_restore(1_000, 1));
        }
        assert_eq!(limits[0], limits[1]);
    }

    /// Half of the step that runs, by the last one of its own plan and by what earlier pages cost.
    #[test]
    fn half_the_step_that_runs() {
        let (mut p, now) = paced();
        p.went(3, true);
        assert_eq!(
            p.pages_to_restore(9, 1),
            FIRST_COPIES.pages,
            "no batch of the plan was back yet"
        );
        now.store(18_000, Relaxed);
        p.record_arrival();
        p.went(3, true);
        assert_eq!(
            p.pages_to_restore(9, 1),
            100,
            "9 ms, at 90 us each until one was handed in"
        );
        assert_eq!(p.hands(100, || now.fetch_add(300, Relaxed) > 0), 100);
        assert_eq!(
            p.pages_to_restore(9, 1),
            30,
            "9 ms, at the 300 us that each took"
        );
        p.went(4, false);
        assert_eq!(
            p.pages_to_restore(9, 1),
            30,
            "the oldest one runs, and the one behind it waits"
        );
        now.store(60_000, Relaxed);
        p.record_arrival();
        assert_eq!(
            p.pages_to_restore(9, 1),
            FIRST_COPIES.pages,
            "a plan that never ran"
        );
        // It began when the one before it was over, not when it was submitted.
        now.store(61_000, Relaxed);
        p.record_arrival();
        p.went(4, false);
        assert_eq!(
            p.pages_to_restore(9, 1),
            1,
            "half a millisecond, and one page goes in each iteration"
        );
    }

    /// **While a draft pass runs no step is in flight, and the next one waits for this thread**:
    /// three quarters of the last pass count. If the pages took longer than the pass, it is not
    /// known how long that ran. Then fewer go each time, until the pass is the longer one.
    #[test]
    fn beside_a_pass_its_own_time_counts() {
        let (mut p, now) = paced();
        assert_eq!(
            [p.pages_to_restore(99, 1), p.pages_to_offload()],
            [FIRST_COPIES.pages; 2],
            "no step was back yet"
        );
        for (plan, quiet, us) in [(1, true, 12_000), (2, false, 90_000)] {
            p.went(plan, quiet);
            now.fetch_add(us, Relaxed);
            p.record_arrival();
        }
        let pass = |p: &mut Pace, us: u64, (writes, waits)| {
            let from = now.load(Relaxed);
            p.pass_went();
            let n = p.pages_to_restore(writes, waits);
            assert_eq!(p.hands(n, || now.fetch_add(25, Relaxed) > 0), n);
            p.pass_waits();
            now.fetch_max(from + us, Relaxed);
            p.pass_came();
            n
        };
        assert_eq!(
            [4_000; 3].map(|us| pass(&mut p, us, (99, 1))),
            [64, 120, 120],
            "3 ms, at 25 us each"
        );
        assert_eq!(
            [1_000; 7].map(|us| pass(&mut p, us, (99, 1))),
            [120, 90, 67, 50, 37, 30, 30]
        );
        // Twelve passes in a step: with fewer decoding requests than that for each waiting one,
        // half of the step counts, and the time of the pass stays known.
        let who = [(11, 1), (12, 1), (23, 2), (24, 2), (0, 1)];
        assert_eq!(
            who.map(|who| pass(&mut p, 1_000, who)),
            [240, 30, 240, 30, 240]
        );
        // The last list of copies goes as the wait begins, which takes 450 us here. A pass of 2.5
        // ms is not mistaken for one of 6.4 because of it, and three decoding requests do not make
        // the pages fewer from turn to turn.
        let with_a_list = |p: &mut Pace| {
            let from = now.load(Relaxed);
            p.pass_went();
            let n = p.pages_to_restore(3, 1);
            assert_eq!(p.hands(n, || now.fetch_add(25, Relaxed) > 0), n);
            p.pass_waits();
            now.fetch_add(450, Relaxed);
            now.fetch_max(from + 2_500, Relaxed);
            p.pass_came();
            n
        };
        assert_eq!(pass(&mut p, 2_500, (99, 1)), 30);
        assert_eq!([0; 4].map(|_| with_a_list(&mut p)), [240; 4]);
        // Tokens are delivered while the pass runs, and that is subtracted: 1.875 ms less 1, and 6
        // ms less 1 where half of a step counts. If it takes longer than all of that, one page
        // goes.
        for (told, who, pages) in [
            (1_000, (99, 1), 35),
            (1_000, (0, 1), 200),
            (5_000, (99, 1), 1),
        ] {
            p.pass_went();
            now.fetch_add(told, Relaxed);
            assert_eq!(
                p.pages_to_restore(who.0, who.1),
                pages,
                "{told} us for the clients"
            );
            now.fetch_add(2_500_u64.saturating_sub(told), Relaxed);
            p.pass_came();
        }
        assert_eq!(
            p.pages_to_restore(0, 1),
            FIRST_COPIES.pages,
            "neither a step nor a pass runs"
        );
        // The step without a prompt counts.
        assert_eq!(
            p.pages_to_offload(),
            66,
            "6 ms, at 90 us each until the card's time was seen"
        );
    }

    /// **What a page takes the GPU is measured as the copies end**: exactly while some are left,
    /// else as an upper bound, or as a lower bound if none ended.
    #[test]
    fn the_cards_time_of_a_page_is_seen() {
        let (mut p, now) = paced();
        p.went(1, true);
        now.fetch_add(12_000, Relaxed);
        p.record_arrival();
        let look = |p: &mut Pace, us: u64, over, left| {
            now.fetch_add(us, Relaxed);
            p.copies_seen(Direction::Offload, over, left);
            p.pages_to_offload()
        };
        assert_eq!(look(&mut p, 9_000, 0, 0), 66, "nothing went");
        p.copies_begin();
        assert_eq!(
            look(&mut p, 16_000, 64, 0),
            66,
            "250 us a page at the most, and the guess is less"
        );
        p.copies_begin();
        assert_eq!(look(&mut p, 3_200, 64, 0), 120, "50 us at the most");
        for (late, pages) in [
            ("once: something held them up", 120),
            ("again: 200 us at the least", 30),
        ] {
            p.copies_begin();
            assert_eq!(
                look(&mut p, 12_000, 0, 60),
                pages,
                "none of 60 ended in 12 ms, {late}"
            );
        }
        // 40 ended in the 16 ms since they began: 400 us each, and one look alone does not decide.
        assert_eq!(look(&mut p, 4_000, 40, 200), 24);
        // Measured from the last look, not from the beginning.
        let seen = (0..40).map(|_| look(&mut p, 6_000, 100, 200)).last();
        assert!(
            seen.is_some_and(|n| (98..=101).contains(&n)),
            "60 us each: {seen:?}"
        );
        // A state is no page: what is seen until the queue is empty says nothing.
        p.copies_begin();
        p.other_copy();
        assert!((98..=101).contains(&look(&mut p, 90_000, 1, 3)));
    }

    /// **One stall does not make the pieces small for good**: one page that is not over within 15
    /// ms changes nothing, and after two such in a row the pieces grow large again in the end.
    #[test]
    fn a_stall_does_not_rule_for_good() {
        let (mut p, now) = paced();
        p.went(1, true);
        now.fetch_add(12_000, Relaxed);
        p.record_arrival();
        let piece = |p: &mut Pace, over_in_time: bool| {
            let n = p.pages_to_offload();
            p.copies_begin();
            now.fetch_add(15_000, Relaxed);
            if !over_in_time {
                p.copies_seen(Direction::Offload, 0, 1);
                now.fetch_add(15_000, Relaxed);
            }
            p.copies_seen(Direction::Offload, n, 0);
            p.pages_to_offload()
        };
        assert_eq!(
            [true, false, true].map(|x| piece(&mut p, x)),
            [66; 3],
            "one stall"
        );
        assert_eq!(
            [false, false].map(|x| piece(&mut p, x))[1],
            13,
            "two in a row are a slow card: 66 in 30 ms"
        );
        let again = (0..5_000).position(|_| piece(&mut p, true) == 66);
        assert!(
            again.is_some_and(|n| n < 1_000),
            "large again behind {again:?} pieces"
        );
    }

    /// **That a turn of pages is over behind a step with prompt tokens says nothing about a page's
    /// time**, however often it happens. Behind a short step it does, and the next turn tries more.
    #[test]
    fn a_long_step_makes_no_page_seem_quicker() {
        let (mut p, now) = paced();
        p.went(1, true);
        now.fetch_add(12_000, Relaxed);
        p.record_arrival();
        // 12 ms in one turn, at 90 us a page.
        assert_eq!(p.in_flight(), 133);
        let turn = |p: &mut Pace, plan, us| {
            p.went(plan, plan == 1);
            p.copies_begin();
            let n = p.in_flight();
            now.fetch_add(us, Relaxed);
            p.record_arrival();
            p.copies_seen(Direction::Restore, n, 0);
            p.in_flight()
        };
        for _ in 0..20 {
            assert_eq!(turn(&mut p, 2, 240_000), 133, "beside a prompt");
        }
        // The same if the pages went before the long step did.
        p.copies_begin();
        p.went(2, false);
        now.fetch_add(240_000, Relaxed);
        p.record_arrival();
        p.copies_seen(Direction::Restore, 133, 0);
        assert_eq!(p.in_flight(), 133, "in front of a prompt");
        assert!(turn(&mut p, 1, 12_000) > 133, "beside a short step");
    }

    /// **At most one turn of the GPU is in flight for restores, and its size is found by trying**:
    /// from the first guess on each turn tries more while all are over by the next look, and stays
    /// where the link always has work.
    #[test]
    fn one_turn_of_the_card_is_on_its_way() {
        let (mut p, now) = paced();
        assert_eq!(p.in_flight(), FIRST_COPIES.pages, "no step was back yet");
        p.went(1, true);
        now.fetch_add(12_000, Relaxed);
        p.record_arrival();
        p.pass_went();
        p.pass_waits();
        now.fetch_add(3_000, Relaxed);
        p.pass_came();
        assert_eq!(
            p.in_flight(),
            166,
            "15 ms, at 90 us each until the card's time was seen"
        );
        // A GPU that takes 50 us a page: 300 in a turn.
        let mut left = 0;
        let turns = [0; 30].map(|_| {
            let all = p.in_flight().max(left);
            if left == 0 {
                p.copies_begin();
            }
            now.fetch_add(15_000, Relaxed);
            let over = 300.min(all);
            left = all - over;
            p.copies_seen(Direction::Restore, over, left);
            all
        });
        assert!(
            turns.is_sorted_by(|a, b| a <= b || *b > 280),
            "it never tries less on the way there: {turns:?}"
        );
        assert!(
            turns[10..].iter().all(|n| (285..=350).contains(n)),
            "a turn's 300, and few behind them: {turns:?}"
        );
    }

    /// **A piece is sized by the step that it goes beside**: 30 pages beside one of 5.4 ms, and
    /// 1,333 beside one of 240 ms with a prompt. Beside a plan that has not run yet the step
    /// without a prompt counts.
    #[test]
    fn a_piece_has_half_of_the_step_that_runs() {
        let (mut p, now) = paced();
        let runs = |p: &mut Pace, plan: u32, quiet: bool, us: u64| {
            p.went(plan, quiet);
            let beside = p.pages_to_offload();
            now.fetch_add(us, Relaxed);
            p.record_arrival();
            beside
        };
        assert_eq!(runs(&mut p, 1, true, 5_400), FIRST_COPIES.pages);
        assert_eq!(runs(&mut p, 2, false, 240_000), 30, "it never ran");
        assert_eq!(runs(&mut p, 2, false, 240_000), 1_333);
        assert_eq!(runs(&mut p, 1, true, 5_400), 30);
    }

    /// One page is offloaded however short a step is, or none ever would be.
    #[test]
    fn beside_the_shortest_step_one_page_goes() {
        let (mut p, now) = paced();
        p.went(1, true);
        now.fetch_add(100, Relaxed);
        p.record_arrival();
        assert_eq!(p.pages_to_offload(), 1, "50 us");
    }

    /// Without a clock nothing is known, and pages go one by one.
    #[test]
    fn without_a_clock_one_by_one() {
        let mut p = Pace::default();
        p.went(0, true);
        p.record_arrival();
        p.went(0, true);
        assert_eq!(p.pages_to_restore(9, 1), 1);
        assert_eq!(p.hands(p.pages_to_restore(9, 1), || true), 1);
        assert_eq!(p.hands(5, || false), 0);
    }

    /// After one iteration that something else held up the next ones restore fewer pages, and then
    /// the mean recovers.
    #[test]
    fn a_slow_iteration_does_not_rule() {
        let (mut p, now) = paced();
        let step = |p: &mut Pace, each: u64| {
            p.went(0, true);
            now.fetch_add(20_000, Relaxed);
            p.record_arrival();
            p.went(0, true);
            let n = p.pages_to_restore(9, 1);
            p.hands(n, || now.fetch_add(each, Relaxed) > 0);
            now.fetch_add(20_000, Relaxed);
            p.record_arrival();
            p.pages_after(20_000)
        };
        let quick = (0..9).map(|_| step(&mut p, 100)).last();
        let slow = step(&mut p, 10_000);
        let again = (0..30).map(|_| step(&mut p, 100)).last();
        assert!(Some(slow) < quick.map(|q| q / 10), "{slow} after {quick:?}");
        assert!(
            again > quick.map(|q| q * 9 / 10),
            "{again:?} after {quick:?}"
        );
    }

    /// **Where copies share the queue of the steps, the GPU's time counts like this thread's**: a
    /// page that takes the GPU longer than the thread limits an iteration, by the ends that this
    /// thread saw of the copies after the step before, and the step's own time is known without the
    /// copies before it. No copy is waited for: as many go after each step, though the end of those
    /// before was not seen. The control is a queue of their own, where the GPU's time does not
    /// count.
    #[test]
    fn half_the_step_on_the_card_too() {
        for shared in [true, false] {
            let (mut p, now) = paced();
            p.shared = shared;
            let mut went = vec![];
            // Steps of 20 ms, 30 us a page on the GPU and 5 of this thread. It looks 1 ms after the
            // end of each step, and sees the pages after the step before and the first 33 of those
            // after this one.
            let (step, page, seen) = (20_000, 30, 33);
            let (mut before, mut ahead) = (0, 0);
            for _ in 0..12 {
                p.went(0, true);
                let from = now.load(Relaxed);
                let n = p.pages_in(p.copy_time_budget(), Direction::Restore).max(1);
                p.hands(n, || now.fetch_add(5, Relaxed) > 0);
                p.copies_went(n, false);
                went.push(n);
                now.store((from + ahead * page + step).max(now.load(Relaxed)), Relaxed);
                p.record_arrival();
                now.fetch_add(1_000, Relaxed);
                p.copies_ended(before + seen.min(n));
                before = n.saturating_sub(seen);
                ahead = u64::from(before);
            }
            let last = went[went.len() - 1];
            if shared {
                assert!(
                    (250..=400).contains(&last),
                    "half of 20 ms at 30 us each: {went:?}"
                );
            } else {
                assert!(last > 1_500, "half of 20 ms at 5 us each: {went:?}");
            }
        }
    }

    /// **A piece is as large as the GPU has time for, however long the search for the last one
    /// took**, also after a piece of one page: 40 ms of search, for a step of 50 ms. If the search
    /// counted, one page would go from then on.
    #[test]
    fn a_long_search_makes_no_page_dear() {
        let (mut p, now) = paced();
        p.shared = true;
        p.went(0, true);
        now.fetch_add(50_000, Relaxed);
        p.record_arrival();
        for pages in [1, 1, 500, 1] {
            p.went(0, true);
            let (time, before) = (
                p.copy_time_budget(),
                p.pages_in(p.copy_time_budget(), Direction::Offload),
            );
            now.fetch_add(40_000, Relaxed);
            p.copies_went(pages, false);
            assert_eq!(
                (before, p.pages_in(time, Direction::Offload)),
                (277, 277),
                "25 ms at 90 us each until the card's time was seen"
            );
            now.fetch_add(10_000, Relaxed);
            p.record_arrival();
        }
    }

    /// A request that lacks room gets half of the turn, however much of it the restores took, and
    /// an offload for any other reason gets only what they left. If they left more than half, it
    /// gets that. In a turn without time it gets one page.
    #[test]
    fn who_lacks_room_has_half_of_the_turn() {
        let p = Pace {
            shared: true,
            first: Some(FIRST_COPIES),
            ..Pace::default()
        };
        let turn = Some(100 * nanos(FIRST_COPIES.page_time));
        let pieces = |time, back| [false, true].map(|lacks| p.piece(time, back, lacks));
        assert_eq!(
            [0, 30, 80, 100, 400].map(|back| pieces(turn, back)),
            [[100; 2], [70; 2], [20, 50], [0, 50], [0, 50]]
        );
        assert_eq!(
            (pieces(Some(0), 0), pieces(None, 9)),
            ([0, 1], [FIRST_COPIES.pages; 2])
        );
    }

    /// **Both directions share one turn**: the time of the restores is subtracted from that of the
    /// offloaded piece, since both come before the next step. While no time is known, a few pages
    /// go each way.
    #[test]
    fn both_ways_share_a_turn() {
        let (mut p, now) = paced();
        p.shared = true;
        assert_eq!(
            (p.copy_time_budget(), p.pages_in(None, Direction::Offload)),
            (None, FIRST_COPIES.pages)
        );
        p.went(0, true);
        now.store(18_000, Relaxed);
        p.record_arrival();
        assert_eq!(
            p.copy_time_budget(),
            Some(9_000_000),
            "nothing runs: half of the last one"
        );
        p.went(0, true);
        let time = p.copy_time_budget();
        assert_eq!(
            p.pages_in(time, Direction::Restore),
            100,
            "9 ms at 90 us each"
        );
        assert_eq!([70, 100].map(|back| p.piece(time, back, false)), [30, 0]);
        assert_eq!(p.hands(10, || now.fetch_add(300, Relaxed) > 0), 10);
        assert_eq!(
            p.pages_in(time, Direction::Restore),
            30,
            "300 us each, by what the last ones cost this thread"
        );
        assert_eq!(
            p.pages_in(time, Direction::Offload),
            100,
            "which says nothing of those that go out"
        );
    }

    /// Pages that ended after an earlier step than the last say nothing about a page's time, nor do
    /// any beside a state.
    #[test]
    fn what_ended_long_ago_says_nothing() {
        let (mut p, now) = paced();
        p.shared = true;
        p.copies_went(10, true);
        now.store(9, Relaxed);
        p.copies_ended(10);
        assert_eq!(p.page_card_ns, 0, "a state was among them");
        p.went(0, true);
        p.copies_went(10, false);
        now.store(20_000, Relaxed);
        p.record_arrival();
        p.went(0, true);
        p.copies_went(10, false);
        now.store(40_000, Relaxed);
        p.record_arrival();
        now.store(40_300, Relaxed);
        p.copies_ended(15);
        assert_eq!(
            p.page_card_ns, 60_000,
            "300 us for the five of the last step, and the ten before them ended nobody knows when"
        );
        p.copies_dropped();
        assert!(p.copies.is_empty());
    }

    impl Pace {
        /// The pages of half a step of `us` microseconds.
        fn pages_after(&self, us: u64) -> u32 {
            (us * 1_000 / 2 / self.page_thread_ns.max(1)) as u32
        }
    }
}
