//! **Chats that come back from host memory**, over the made-up session. It says how many tokens of
//! each request it has there, copies their pages back one by one, and ends one copy each time that
//! it is asked.
use crate::policies_for_tests::Order;
use coral_runtime_requests::AuxiliaryInputKind;
use super::*;

#[path = "window_pages_tests.rs"]
mod window_pages;

/// The time of a session whose batches take `step` microseconds each, and
/// whose thread needs `page` microseconds for each page that it submits.
pub(super) struct Time {
    now: std::sync::Arc<std::sync::atomic::AtomicU64>,
    step: u64,
    /// How long the call that submits a batch takes. The devices work on the batch meanwhile.
    launch: u64,
    page: u64,
    /// When each batch in flight is over, the oldest first.
    over: VecDeque<u64>,
    /// How much later than each batch was over this thread took in its end. The devices stood
    /// still for that long, since the next batch goes after that.
    held: Vec<u64>,
    /// How long a draft pass takes, and when the one that runs is over.
    pass: u64,
    pass_over: Option<u64>,
    /// How long a page takes the device, on a queue of the copies' own. 0: each look ends some
    /// copies, whatever the time.
    card: u64,
    /// The copies on that queue, the oldest first: when each is over, and whether it goes out to
    /// host memory.
    copies: VecDeque<(u64, bool)>,
    /// How many of these were submitted before the pass that runs and whose end was not yet taken
    /// in: a wait for the pass wakes at each of them first. `woke`: how many such a wait took in
    /// and whose end the scheduler has not asked for yet.
    before_pass: usize,
    woke: usize,
    /// How often a wait for a pass woke at an older copy.
    woke_early: usize,
    /// Each piece that went out to host memory.
    pieces: Vec<Piece>,
    /// How often the tokens of a step or a pass were due while a piece went out: the device sends
    /// both to the host in turn.
    tokens_held: usize,
    /// How many pages were submitted to come back before each launch, and (`back_in_pass`) how many
    /// while a pass ran.
    back: Vec<u32>,
    back_in_pass: u32,
    /// How much later than each pass was over the scheduler's thread went on: so long the next step
    /// waited.
    behind_pass: Vec<u64>,
    /// How many pieces went out while pages came back.
    beside_back: usize,
    /// The most pages that were on their way back at once.
    most_back: usize,
    /// How much later than they were ready the tokens of steps and passes were taken in, because
    /// older pages were still on their way back.
    behind_copies: u64,
}

/// A piece that went out to host memory.
struct Piece {
    pages: u32,
    /// When its copy began and when it was over.
    time: std::ops::Range<u64>,
    /// It was submitted while a draft pass ran.
    in_pass: bool,
    /// It was submitted while the device had nothing to do, so the device stood still during that
    /// whole call.
    idle: bool,
    /// How many pages had been submitted to come back until then.
    came: u32,
}

impl Time {
    fn of(step: u64, page: u64) -> Time {
        let (now, over, copies) = (std::sync::Arc::default(), VecDeque::new(), VecDeque::new());
        let (held, pieces, back) = (vec![], vec![], vec![0]);
        Time {
            now,
            step,
            launch: 0,
            page,
            over,
            held,
            pass: 0,
            pass_over: None,
            card: 0,
            copies,
            before_pass: 0,
            woke: 0,
            woke_early: 0,
            pieces,
            tokens_held: 0,
            back,
            back_in_pass: 0,
            behind_pass: vec![],
            beside_back: 0,
            most_back: 0,
            behind_copies: 0,
        }
    }

    /// The same with draft passes that take `pass`, and with copies on a queue of their own where a
    /// page takes `card`.
    fn beside_passes(self, pass: u64, card: u64) -> Time {
        Time { pass, card, ..self }
    }

    /// A copy of `pages` pages goes to the queue of the copies. Returns when it begins and when it
    /// is over.
    fn copies_go(&mut self, pages: u32, out: bool) -> std::ops::Range<u64> {
        let from = self.copies.back().map_or(0, |c| c.0).max(self.now());
        let over = from + u64::from(pages) * self.card;
        self.copies.push_back((over, out));
        let now = self.now();
        self.most_back = self
            .most_back
            .max(self.copies.iter().filter(|c| !c.1 && c.0 > now).count());
        from..over
    }

    /// A draft pass goes. Returns how many copies are in flight in front of it.
    pub(super) fn pass_goes(&mut self) -> u64 {
        self.pass_over = Some(self.heard(self.now() + self.pass));
        self.before_pass = self.copies.len() - self.woke;
        self.before_pass as u64
    }

    /// Whether no draft pass runs.
    pub(super) fn is_over(&self) -> bool {
        self.pass_over.is_none()
    }

    /// The scheduler asked for the end of the oldest copy.
    fn ends_a_copy(&mut self) {
        if self.woke > 0 {
            self.woke -= 1;
        } else {
            self.before_pass = self.before_pass.saturating_sub(1);
        }
    }

    /// When the end of something that is over at `over` is noticed. The session takes in its
    /// batches the oldest first, so not before all pages are back that were submitted by now. (It
    /// would also wait for a piece that goes out, which is not modeled here.)
    fn heard(&mut self, over: u64) -> u64 {
        let back = self.copies.iter().rev().find(|c| !c.1).map_or(0, |c| c.0);
        self.behind_copies += back.saturating_sub(over);
        over.max(back)
    }

    /// The pass is waited for. The wait first wakes at each older copy.
    pub(super) fn pass_waits(&mut self) {
        if self.pass_over.is_some() && self.before_pass > 0 {
            let over = self.copies.get(self.woke).map_or(0, |c| c.0);
            (self.before_pass, self.woke, self.woke_early) =
                (self.before_pass - 1, self.woke + 1, self.woke_early + 1);
            return self.passes(over.saturating_sub(self.now()));
        }
        let Some(over) = self.pass_over.take() else {
            return;
        };
        self.behind_pass.push(self.now().saturating_sub(over));
        self.tokens_due(over);
        self.passes(over.saturating_sub(self.now()));
    }

    fn tokens_due(&mut self, at: u64) {
        self.tokens_held += usize::from(
            self.pieces
                .iter()
                .any(|p| p.time.start < at && at < p.time.end),
        );
    }

    fn passes(&self, us: u64) {
        self.now.fetch_add(us, std::sync::atomic::Ordering::Relaxed);
    }

    fn now(&self) -> u64 {
        self.now.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A batch goes: it runs after the last one, or from now on.
    pub(super) fn goes(&mut self) {
        let from = self
            .over
            .back()
            .map_or(self.now(), |t| (*t).max(self.now()));
        let over = self.heard(from + self.step);
        self.over.push_back(over);
        self.back.push(0);
        self.passes(self.launch);
    }

    /// The oldest batch is waited for.
    pub(super) fn waits(&mut self) {
        let Some(over) = self.over.pop_front() else {
            return;
        };
        self.held.push(self.now().saturating_sub(over));
        self.tokens_due(over);
        self.passes(over.saturating_sub(self.now()));
    }
}

/// What the session has in host memory.
#[derive(Default)]
pub(super) struct Host {
    /// How many copies may be in flight. 0: there is no such memory.
    pub(super) most: u32,
    /// By request: after how many tokens it could continue if they came back.
    pub(super) has: BTreeMap<u64, u32>,
    /// It does not say what a request lacks in the window store.
    silent: bool,
    /// How many texts have a place there; `None`: all. A copy that goes out takes a place for a
    /// text that counts as used last, and the text that was used longest ago loses its place.
    /// `used`: when each was used.
    texts: Option<usize>,
    used: BTreeMap<u64, u64>,
    now: u64,
    taken: u64,
    /// How many copies went, and how many are over.
    pub(super) copies: [u64; 2],
    /// How many of them went with a batch in flight, and how many with none.
    by_batches: [u32; 2],
    /// The pages of the copies that are over, there and back.
    pages_over: [u64; 2],
    /// When a restore still has the first number of pages to send, it sends none for the second
    /// number of calls: as if the next page had to wait for the end of a copy that reads the same
    /// place.
    holds: (usize, u32),
    /// For how many batches each decoding request has gone without a step until now, and the most
    /// for which any did.
    stands: BTreeMap<u64, u32>,
    stood: u32,
    /// How many batches in a row each prompt was left out of though they had tokens of a younger
    /// prompt, and the most for any.
    passed: BTreeMap<u64, u32>,
    passes: u32,
    /// How often it was asked for the end of copies while a request waited for its pages.
    waited: u32,
    /// All copies in flight of a request that comes back end together, as on a real device. Else
    /// one ends each time that the session is asked.
    quick: bool,
    /// The requests whose copy fails.
    fails: BTreeSet<u64>,
    /// How many resting pages have no copy there, and how many of them the copy in flight has.
    rests: u32,
    offloading: u32,
    /// By the session's count there is room, so a copy goes out only for a caller that asks for one
    /// whatever that count says.
    counts_room: bool,
    /// No copy ever goes out.
    stuck: bool,
    /// The time, in tests that need it.
    pub(super) time: Option<Time>,
    /// As in the real session (`HostCache::copies`), no copy goes out while a request that comes
    /// back still has pages to submit. That no copy went then does not say whether one could go
    /// later.
    one_way: bool,
    /// No page leaves the device, with a copy or without: all that rests is the text of the request
    /// that waits.
    all_its_own: bool,
    /// Requests that got a slot while another one's pages were still to come, each with how many
    /// equal pages at the beginning of its text that one brought too.
    beside: Vec<(u64, usize)>,
}

/// A request slot whose pages come back.
pub(super) struct RestoringSlot {
    pub(super) request_slot: RequestSlot,
    q: u64,
    /// The pages whose copies are not submitted yet, and those in flight.
    unsent: usize,
    flies: u32,
    /// Its request left: these are the pages that copies still write.
    pub(super) left: Option<[Vec<u32>; STORES]>,
}

impl Made {
    /// The request at `request_slot` gets pages for all that comes back, in the window store for
    /// the last pages alone. None of its text is on the device in these tests.
    pub(super) fn fetches(
        &mut self,
        s: &mut MadeActiveRequests,
        request_slot: RequestSlot,
    ) -> PrefixReuse {
        self.sweep(s);
        let o = s.active_requests[request_slot.index()]
            .as_mut()
            .expect("it has a request slot");
        let Some(tokens) = self.host.has.get(&o.q).map(|n| *n as usize) else {
            return PrefixReuse::NotReused;
        };
        let n = tokens / PAGE;
        for c in s.comes.iter().filter(|c| c.left.is_none()) {
            let other = &self.asked[&c.q].prompt[..self.host.has[&c.q] as usize];
            let alike = other
                .chunks(PAGE)
                .zip(o.text[..tokens].chunks(PAGE))
                .take_while(|(a, b)| a == b)
                .count();
            self.host.beside.push((o.q, alike));
        }
        for e in 0..STORES {
            let first = if e == 1 { self.first_read(tokens) } else { 0 };
            assert!(
                self.free_of(e) >= n - first,
                "request {} sits down without room in store {e}",
                o.q
            );
            o.lists[e].extend(std::iter::repeat_n(GONE, first));
            for text in o.text[first * PAGE..tokens].chunks(PAGE) {
                let p = self.pool[e]
                    .iter()
                    .position(|p| p.readers == 0 && !p.cached)
                    .expect("a free page");
                assert!(
                    !s.uses.iter().any(|u| u.contains(&(e, p as u32))),
                    "a batch on its way uses page {p}"
                );
                self.pool[e][p] = Paper {
                    tokens: text.to_vec(),
                    readers: 1,
                    ..Paper::default()
                };
                o.lists[e].push(p as u32);
            }
        }
        (o.pos, o.ran, o.began, o.kept) = (tokens, tokens, tokens, n);
        s.comes.push(RestoringSlot {
            request_slot,
            q: o.q,
            unsent: n,
            flies: 0,
            left: None,
        });
        self.did.push(Did::Fetch(o.q));
        self.show(s);
        PrefixReuse::Restoring(tokens as u32)
    }

    /// No text leaves for good that will have a copy: until all resting texts have theirs, no room
    /// is made.
    pub(super) fn gives_room(
        &mut self,
        s: &mut MadeActiveRequests,
        q: u64,
        want: usize,
    ) -> (usize, usize) {
        if self.host.rests > 0 || self.host.all_its_own {
            return (0, self.comes_to(s, 0));
        }
        let near = self.window_of(q);
        let (went, there) = self.evict_for_room(s, want, near);
        (went, there.0.expect("a store that keeps every page"))
    }

    /// How many pages of the window store the next step of request `q` reads if it continues after
    /// its tokens in host memory.
    fn window_of(&self, q: u64) -> usize {
        let copied = self.host.has.get(&q).map_or(0, |n| *n as usize);
        if self.window.is_some() {
            copied / PAGE - self.first_read(copied)
        } else {
            0
        }
    }

    /// All of those, since none of its text is on the device. `None`: the session does not say.
    pub(super) fn lacks_windowed_pages(&self, q: u64) -> Option<usize> {
        (!self.host.silent).then(|| self.window_of(q))
    }

    pub(super) fn offloads(
        &mut self,
        s: &MadeActiveRequests,
        most: u32,
        enough: u32,
    ) -> TransferCounts {
        assert_eq!(self.host.offloading, 0, "one copy at a time");
        if self.host.one_way && s.comes.iter().any(|c| c.left.is_none() && c.unsent > 0) {
            return TransferCounts::default();
        }
        if self.host.stuck || self.host.counts_room && enough < u32::MAX {
            return TransferCounts::default();
        }
        self.host.offloading = self.host.rests.min(most);
        if self.host.offloading > 0 {
            self.host.copies[0] += 1;
            self.host.by_batches[usize::from(s.flight.is_empty())] += 1;
            self.host.takes_a_place();
            if let Some(t) = &mut self.host.time {
                t.beside_back += usize::from(t.copies.iter().any(|c| c.0 > t.now()));
                let (in_pass, came) = (t.pass_over.is_some(), t.back.iter().sum());
                let idle = t.over.is_empty() && !in_pass;
                let time = t.copies_go(self.host.offloading, true);
                t.pieces.push(Piece {
                    pages: self.host.offloading,
                    time,
                    in_pass,
                    idle,
                    came,
                });
            }
        }
        TransferCounts {
            pages: self.host.offloading,
            recurrent_states: 0,
        }
    }

    pub(super) fn sends_back(&mut self, s: &mut MadeActiveRequests) -> TransferCounts {
        let Some(c) = s
            .comes
            .iter_mut()
            .find(|c| c.left.is_none() && c.unsent > 0)
        else {
            return TransferCounts::default();
        };
        if c.unsent == self.host.holds.0 && self.host.holds.1 > 0 {
            self.host.holds.1 -= 1;
            return TransferCounts::default();
        }
        self.host.copies[0] += 1;
        self.host.by_batches[usize::from(s.flight.is_empty())] += 1;
        (c.unsent, c.flies) = (c.unsent - 1, c.flies + 1);
        if let Some(t) = &mut self.host.time {
            t.passes(t.page);
            let _when = t.copies_go(1, false);
            *t.back.last_mut().expect("one for each launch") += 1;
            t.back_in_pass += u32::from(t.pass_over.is_some());
        }
        TransferCounts {
            pages: 1,
            recurrent_states: 0,
        }
    }

    pub(super) fn ends_one(
        &mut self,
        s: &mut MadeActiveRequests,
        came: &mut Vec<(RequestSlot, bool)>,
    ) -> CopiesInFlight {
        self.host.waited += u32::from(!s.comes.is_empty());
        if self.host.time.as_ref().is_some_and(|t| t.card > 0) {
            self.ends_by_the_time(s);
        } else {
            self.host.copies[1] += u64::from(self.host.offloading > 0);
            self.host.pages_over[0] += u64::from(self.host.offloading);
            self.host.rests -= std::mem::take(&mut self.host.offloading);
            if let Some(c) = s.comes.iter_mut().find(|c| c.flies > 0) {
                let over = if self.host.quick { c.flies } else { 1 };
                c.flies -= over;
                self.host.copies[1] += u64::from(over);
                self.host.pages_over[1] += u64::from(over);
            }
        }
        self.frees_gone(s);
        let fails = |c: &RestoringSlot| {
            self.host.fails.contains(&c.q) && c.unsent + (c.flies as usize) < 10
        };
        let over = |c: &mut RestoringSlot| {
            c.flies == 0 && (c.unsent == 0 || c.left.is_some()) || c.left.is_none() && fails(c)
        };
        for c in s.comes.extract_if(.., over).collect::<Vec<_>>() {
            let whole = c.left.is_none() && !self.host.fails.contains(&c.q);
            let its = s.active_requests[c.request_slot.index()]
                .as_mut()
                .filter(|o| o.q == c.q && !whole);
            let lists = c.left.or(its.map(|o| std::mem::take(&mut o.lists)));
            lists.iter().for_each(|l| self.lets_go(l));
            came.push((c.request_slot, whole));
        }
        self.show(s);
        CopiesInFlight {
            offloads: u32::from(self.host.offloading > 0),
            restores: s.comes.iter().map(|c| c.flies).sum(),
        }
    }

    /// Ends the copies whose time is over, the oldest first.
    fn ends_by_the_time(&mut self, s: &mut MadeActiveRequests) {
        let Some(t) = &mut self.host.time else { return };
        while let Some((_, out)) = t
            .copies
            .pop_front_if(|c| c.0 <= t.now.load(std::sync::atomic::Ordering::Relaxed))
        {
            t.ends_a_copy();
            self.host.copies[1] += 1;
            self.host.pages_over[usize::from(!out)] += if out {
                u64::from(self.host.offloading)
            } else {
                1
            };
            if out {
                self.host.rests -= std::mem::take(&mut self.host.offloading);
            } else {
                s.comes
                    .iter_mut()
                    .find(|c| c.flies > 0)
                    .expect("a page that comes back")
                    .flies -= 1;
            }
        }
    }

    /// A scheduler that goes by this session's clock, with copies on a queue of their own or on
    /// that of the steps.
    fn timed_scheduler(&self, own_queue: bool) -> BatchScheduler<Made> {
        let now = std::sync::Arc::clone(&self.host.time.as_ref().expect("a time").now);
        let clock = move || Duration::from_micros(now.load(std::sync::atomic::Ordering::Relaxed));
        // As the server's start does: where nothing counts the copies, at most 64 are in flight.
        self.scheduler()
            .copies_have_own_queue(own_queue)
            .uncounted_copies(64)
            .paced_by(clock, FIRST_COPIES)
    }

    fn time(&self) -> &Time {
        self.host.time.as_ref().expect("a time")
    }

    /// Those of `who` that got a request slot with their pages still to come.
    fn fetched(&self, who: &[u64]) -> Vec<u64> {
        who.iter()
            .copied()
            .filter(|q| self.did.contains(&Did::Fetch(*q)))
            .collect()
    }
}

/// How many batches went between the first lookup of request `q` and the first entry that `is`
/// finds. `None`: there is none.
fn batches_until(h: &Made, q: u64, is: impl Fn(&Did) -> bool) -> Option<usize> {
    let from = h.did.iter().position(|d| *d == Did::Look(q))?;
    let n = h.did[from..].iter().position(is)?;
    Some(
        h.did[from..from + n]
            .iter()
            .filter(|d| **d == Did::Go)
            .count(),
    )
}

/// **Room is asked for again after a batch in which a copy ended, also if that batch filled a
/// page.** The resting texts have no copy yet when the chat comes, so the first request for room
/// brings none. Meanwhile a long prompt runs. Each of its pieces fills a page, and each time the
/// scheduler's lookups become outdated. The chat still gets its slot long before that prompt is
/// through.
#[test]
fn room_is_asked_for_behind_a_batch_that_filled_a_page() {
    let mut h = Made {
        host: Host {
            most: 4,
            ..Host::default()
        },
        ..Made::new(40)
    };
    h.plans[2] = Some(PlanLimits {
        max_requests: 4,
        max_steps: 4,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    });
    let mut scheduler = h.scheduler();
    // Three chats rest and leave ten pages free.
    let rest = [1_000, 2_000, 3_000].map(|w| (0, tokens(w, 41), 2));
    let _them = serve(&mut h, &mut scheduler, &rest);
    assert_eq!(h.free_of(0), 10);
    h.host.rests = 20;
    let q = h.asked.len() as u64 + 2;
    h.host.has.insert(q, 40);
    let _both = serve(
        &mut h,
        &mut scheduler,
        &[(0, tokens(5_000, 60), 2), (3, tokens(9_000, 45), 3)],
    );
    let asked = h.did.iter().filter(|d| **d == Did::RestoreRoom(q)).count();
    let sat = batches_until(&h, q, |d| *d == Did::Fetch(q));
    assert!(
        asked > 1 && sat.is_some_and(|n| n <= 8),
        "asked {asked} times, sat {sat:?} batches behind"
    );
}

/// **If a request lacks room, the next copy goes out though by the session's count there is room.**
/// That count includes pages that have a copy but cannot leave, since a page after them has none.
/// Nothing runs, and the chat still comes back. If no copy ever goes, that is known after one try,
/// and the chat begins after what is on the device.
#[test]
fn who_lacks_room_has_a_copy_go_and_waits_no_longer_than_one_does() {
    for stuck in [false, true] {
        let mut h = Made {
            host: Host {
                most: 4,
                ..Host::default()
            },
            ..Made::new(36)
        };
        let mut scheduler = h.scheduler().offload_free_divisor(4);
        let rest = [1_000, 2_000, 3_000].map(|w| (0, tokens(w, 41), 2));
        let _them = serve(&mut h, &mut scheduler, &rest);
        assert_eq!(h.free_of(0), 6, "too few for the ten that come back");
        (h.host.rests, h.host.counts_room, h.host.stuck) = (20, true, stuck);
        let q = h.asked.len() as u64 + 1;
        h.host.has.insert(q, 40);
        let who = serve(&mut h, &mut scheduler, &[(0, tokens(9_000, 45), 3)]);
        assert_eq!(who, [q]);
        let of = |x: Did| h.did.iter().filter(|d| **d == x).count();
        assert_eq!(
            (of(Did::Fetch(q)), of(Did::Begin(q, PrefixReuse::Hit(0)))),
            if stuck { (0, 1) } else { (1, 0) }
        );
        let asked = of(Did::RestoreRoom(q));
        assert!(asked > 0 && (!stuck || asked <= 3), "asked {asked} times");
    }
}

/// **If a request lacks room beside steps too short for a single page, all that rests goes out in
/// one piece** on the queue of the steps. Page by page it would take twenty.
#[test]
fn who_lacks_room_beside_short_steps_waits_for_one_piece() {
    let time = Some(Time::of(100, 1));
    let mut h = Made {
        host: Host {
            most: 512,
            counts_room: true,
            time,
            ..Host::default()
        },
        ..Made::new(36)
    };
    let now = std::sync::Arc::clone(&h.host.time.as_ref().expect("a time").now);
    let clock = move || Duration::from_micros(now.load(std::sync::atomic::Ordering::Relaxed));
    let mut turn = h
        .scheduler()
        .offload_free_divisor(4)
        .paced_by(clock, FIRST_COPIES)
        .copies_have_own_queue(false)
        .uncounted_copies(1);
    let rest = [1_000, 2_000, 3_000].map(|w| (0, tokens(w, 41), 2));
    let _them = serve(&mut h, &mut turn, &rest);
    h.host.rests = 20;
    let (q, before) = (h.asked.len() as u64 + 1, h.host.copies[0]);
    h.host.has.insert(q, 40);
    let _it = serve(&mut h, &mut turn, &[(0, tokens(9_000, 45), 3)]);
    assert!(h.did.contains(&Did::Fetch(q)), "it came back");
    assert_eq!(
        (h.host.rests, h.host.copies[0] - before),
        (0, 1 + 10),
        "one piece out, and its ten pages back"
    );
}

/// **That no copy went out while another chat came back does not count against the next one**: once
/// that chat is whole, the request that lacks room asks again, a copy goes out, and it comes back
/// too.
#[test]
fn who_got_no_copy_out_while_one_came_back_asks_again() {
    let host = Host {
        most: 4,
        one_way: true,
        counts_room: true,
        ..Host::default()
    };
    let mut h = Made {
        host,
        ..Made::new(36)
    };
    let mut scheduler = h.scheduler().offload_free_divisor(4);
    let rest = [1_000, 2_000].map(|w| (0, tokens(w, 41), 2));
    let _them = serve(&mut h, &mut scheduler, &rest);
    h.host.rests = 20;
    let q = h.asked.len() as u64 + 1;
    h.host.has.extend([(q, 40), (q + 1, 40)]);
    let who = serve(
        &mut h,
        &mut scheduler,
        &[(0, tokens(5_000, 45), 3), (0, tokens(9_000, 45), 3)],
    );
    assert_eq!(who, [q, q + 1]);
    let of = |x: Did| h.did.iter().filter(|d| **d == x).count();
    assert!(
        of(Did::RestoreRoom(q + 1)) > 0,
        "the second one never lacked room"
    );
    assert_eq!(
        (of(Did::Fetch(q)), of(Did::Fetch(q + 1))),
        (1, 1),
        "one ran its tokens again"
    );
    assert!(h.host.rests < 20, "no copy went at all");
}

/// **The only resting text is that of the waiting request, and it has no copy**: it is copied once,
/// but none of it leaves, so no room comes. The chat is told so and begins after what is on the
/// device.
#[test]
fn who_waits_for_its_own_text_alone_begins_behind_what_is_here() {
    let mut h = Made {
        host: Host {
            most: 4,
            counts_room: true,
            ..Host::default()
        },
        ..Made::new(16)
    };
    let mut scheduler = h.scheduler().offload_free_divisor(4);
    let _it = serve(&mut h, &mut scheduler, &[(0, tokens(1_000, 41), 2)]);
    assert_eq!(h.free_of(0), 6, "too few for the ten that come back");
    (h.host.rests, h.host.all_its_own) = (6, true);
    let q = h.asked.len() as u64 + 1;
    h.host.has.insert(q, 40);
    let who = serve(&mut h, &mut scheduler, &[(0, tokens(9_000, 45), 3)]);
    assert_eq!(who, [q]);
    let of = |x: Did| h.did.iter().filter(|d| **d == x).count();
    assert_eq!(
        (
            of(Did::Fetch(q)),
            of(Did::Begin(q, PrefixReuse::Hit(0))),
            h.host.rests
        ),
        (0, 1, 0)
    );
    let asked = of(Did::RestoreRoom(q));
    assert!(asked > 0 && asked <= 6, "asked {asked} times");
}

/// **Two chats come back, and there is room for one**: the second waits until the first is over,
/// and then comes back. When the first one's last copy ends, no batch runs and no copy is in
/// flight. But the first has a slot, and its pages will be free once it is over, so the second
/// one's tokens need not run again. A short text runs first, since the waiting requests are looked
/// up after its batches.
#[test]
fn who_waits_for_the_room_of_one_who_just_came_back_comes_back_too() {
    // Ten pages come back for each chat, and each needs twelve in all.
    let mut h = Made {
        host: Host {
            most: 4,
            ..Host::default()
        },
        ..Made::new(18)
    };
    let mut scheduler = h.scheduler();
    h.host.has.extend([(2, 40), (3, 40)]);
    let who = serve(
        &mut h,
        &mut scheduler,
        &[
            (0, tokens(1_000, 5), 4),
            (0, tokens(5_000, 45), 6),
            (0, tokens(9_000, 45), 6),
        ],
    );
    assert_eq!(who, [1, 2, 3]);
    let of = |x: Did| h.did.iter().filter(|d| **d == x).count();
    assert!(
        of(Did::RestoreRoom(3)) > 0,
        "the second one never asked for room"
    );
    assert_eq!(
        (of(Did::Fetch(2)), of(Did::Fetch(3))),
        (1, 1),
        "one of them ran its tokens again"
    );
}

/// **A request whose copy failed runs its tokens again**, asks for no second copy, and its client
/// gets the same tokens as otherwise: alone, and beside a decoding request.
#[test]
fn who_got_no_copy_runs_its_tokens_again() {
    for beside in [false, true] {
        let mut h = Made {
            host: Host {
                most: 4,
                ..Host::default()
            },
            ..Made::new(60)
        };
        let mut scheduler = h.scheduler();
        let mut comes = vec![(1, tokens(9_000, 45), 3)];
        comes.extend(beside.then(|| (0, tokens(5_000, 5), 30)));
        let q = 1 + u64::from(beside);
        h.host.has.insert(q, 40);
        h.host.fails.insert(q);
        let who = serve(&mut h, &mut scheduler, &comes);
        assert_eq!(who[0], q);
        let of = |x: &Did| h.did.iter().filter(|d| *d == x).count();
        assert_eq!(
            (of(&Did::Fetch(q)), of(&Did::Begin(q, PrefixReuse::Hit(0)))),
            (1, 1),
            "beside {beside}"
        );
        // All tokens of both, except the last one of each.
        assert_eq!(h.steps, 47 + if beside { 34 } else { 0 }, "beside {beside}");
    }
}

/// **Its waiting time still counts from its arrival**, on a server where many wait and those with
/// few unread tokens go first. Without its copy it has the most unread tokens, so it goes after the
/// others. If its arrival time were lost it would seem to have waited longest, on any server that
/// has run for five minutes, and would go before all.
#[test]
fn who_got_no_copy_keeps_the_time_at_which_it_came() {
    let mut h = Made {
        host: Host {
            most: 4,
            ..Host::default()
        },
        ..Made::new(200)
    };
    let by = Order {
        beyond: 12,
        short: None,
        max_wait: Duration::from_secs(300),
        turns: false,
        rides: 0,
    };
    let mut scheduler = h
        .scheduler()
        // No more wait than there are slots, so the target's own order holds.
        .with_request_slots(64)
        .with_policy(Box::new(by))
        .paced_by(|| Duration::from_secs(1_000), FIRST_COPIES);
    let mut comes: Vec<_> = (0..24)
        .map(|i| (0, tokens(2_000 + 100 * i, 20), 9))
        .collect();
    comes.push((0, tokens(1_000, 45), 3));
    let q = comes.len() as u64;
    h.host.has.insert(q, 40);
    h.host.fails.insert(q);
    let who = serve(&mut h, &mut scheduler, &comes);
    assert_eq!(who[24], q);
    assert_eq!(
        h.did.iter().filter(|d| **d == Did::Fetch(q)).count(),
        1,
        "its copy was on its way"
    );
    let begins: Vec<u64> = h
        .did
        .iter()
        .filter_map(|d| {
            if let Did::Begin(q, _) = d {
                Some(*q)
            } else {
                None
            }
        })
        .collect();
    let place = begins.iter().position(|b| *b == q).expect("it began");
    println!("BEGINS {place} of {}: {begins:?}", begins.len());
    assert!(place >= 20, "it went before others: {begins:?}");
}

/// **It still knows its picture**, whose tokens go in together: the piece before the picture ends
/// where it begins, and none ends inside it. Otherwise a piece of 32 tokens would cut it.
#[test]
fn who_got_no_copy_has_no_picture_cut() {
    let (picture, first) = (28, 11);
    let mut h = Made {
        host: Host {
            most: 4,
            ..Host::default()
        },
        ..Made::new(200)
    };
    let using = vec![None, None, None, None, None, h.plans[2]];
    let mut scheduler = h
        .scheduler()
        .with_values(AuxInputPlans {
            plan: 9,
            kind: AuxiliaryInputKind(0),
            units: 1,
            tokens_per_value: picture,
            reader_plan_sizes: using.clone(),
        })
        .expect("a batch takes a picture");
    h.plans = [&h.plans[..], &using[3..]].concat();
    let q = h.ask(tokens(9_000, first + picture + 5), 3);
    h.groups.insert(q, vec![(first, first + picture)]);
    h.host.has.insert(q, 8);
    h.host.fails.insert(q);
    let (clients, mut new, mut ends) = (Clients::default(), vec![root(q)], BTreeSet::new());
    for _ in 0..200 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        ends.extend(
            scheduler
                .ones
                .iter()
                .flatten()
                .filter(|o| !o.is_restoring())
                .map(|o| o.pos),
        );
        if h.asked[&q].ended.is_some() {
            break;
        }
    }
    assert_eq!(
        h.did.iter().filter(|d| **d == Did::Fetch(q)).count(),
        1,
        "its copy was on its way"
    );
    assert_eq!(h.asked[&q].ended, Some(EndWire::Done));
    println!("ENDS {ends:?}");
    assert!(
        !ends
            .iter()
            .any(|p| (first + 1..first + picture).contains(p)),
        "a piece cut the picture: {ends:?}"
    );
    assert!(
        ends.contains(&first),
        "the piece before it ends elsewhere: {ends:?}"
    );
}

/// **A page is counted once its copy is over**, not when the copy is submitted: a server that ends
/// drops the copies that are not over, and its closing line says how many pages were copied.
#[test]
fn a_page_is_counted_once_its_copy_is_over() {
    let mut h = Made {
        host: Host {
            most: 4,
            rests: 20,
            ..Host::default()
        },
        ..Made::new(60)
    };
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    let q = h.ask(tokens(9_000, 45), 3);
    h.host.has.insert(q, 40);
    let (mut new, mut waited) = (vec![root(q)], false);
    for _ in 0..200 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        let counts = scheduler.events.counts();
        let counted = [&counts.pages_offloaded, &counts.pages_restored]
            .map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(counted, h.host.pages_over, "there and back");
        waited |= h.host.offloading > 0;
    }
    assert!(waited, "no copy was on its way behind an iteration");
    assert_eq!(h.host.pages_over, [20, 10]);
}

/// **When no request is left, the scheduler is asked about the copies in flight until all are
/// over**, and no new one begins.
#[test]
fn no_copy_is_left_on_its_way_when_nobody_is_there() {
    let mut h = Made {
        host: Host {
            most: 4,
            rests: 20,
            ..Host::default()
        },
        ..Made::new(60)
    };
    let mut scheduler = h.scheduler();
    serve(&mut h, &mut scheduler, &[(0, tokens(9_000, 9), 2)]);
    let (left, went) = (h.host.offloading, h.host.copies[0]);
    assert!(left > 0, "the last one is on its way still");
    let asks = (0..10)
        .take_while(|_| scheduler.has_unfinished_copies(&mut h))
        .count();
    assert!(asks < 10, "they are never over");
    assert_eq!(
        (h.host.offloading, h.host.copies),
        (0, [went; 2]),
        "on its way, and those that went and are over"
    );
}

/// **A long restore holds up no step.** Three chats run, and one comes back with 14 pages, whose
/// copies cost this thread three and a half steps together. The cost of a page is known from a chat
/// that came back with two pages before. Each step still has the next one right after it. With all
/// pages submitted in one iteration the devices would stand still for two and a half steps.
#[test]
fn a_long_way_back_holds_no_step_up() {
    let (step, page) = (20_000, 5_000);
    let mut h = Made {
        host: Host {
            most: 512,
            time: Some(Time::of(step, page)),
            ..Host::default()
        },
        ..Made::new(200)
    };
    let now = std::sync::Arc::clone(&h.host.time.as_ref().expect("a time").now);
    let clock = move || Duration::from_micros(now.load(std::sync::atomic::Ordering::Relaxed));
    let mut scheduler = h.scheduler().paced_by(clock, FIRST_COPIES);
    let mut comes: Vec<_> = [1_000, 2_000, 3_000]
        .map(|w| (0, tokens(w, 9), 50))
        .to_vec();
    let first = h.asked.len() as u64 + 1;
    for (scheduler, from, pages) in [(12, 8_000, 2), (24, 9_000, 14)] {
        h.host
            .has
            .insert(first + comes.len() as u64, pages * PAGE as u32);
        comes.push((scheduler, tokens(from, pages * PAGE as u32 + 3), 3));
    }
    let who = serve(&mut h, &mut scheduler, &comes);
    let fetched = |q: u64| h.did.iter().filter(|d| **d == Did::Fetch(q)).count();
    assert_eq!(
        [who[3], who[4]].map(|q| (q, fetched(q))),
        [(first + 3, 1), (first + 4, 1)],
        "both came back"
    );
    let held = &h.host.time.as_ref().expect("a time").held;
    let late: Vec<_> = held.iter().filter(|t| **t > 0).collect();
    assert!(
        late.is_empty(),
        "{} of {} steps were held up, by so many microseconds: {late:?}",
        late.len(),
        held.len()
    );
    assert!(held.len() > 40, "{} batches", held.len());
}

/// **If copies share the queue of the steps, as many are submitted after each step as half of it
/// has time for**, and none waits until the end of those before was seen, since they all stand in
/// front of the step that runs. Here 14 pages go after one step. Control: on a queue of their own,
/// with at most 1 in flight, they take 14 steps.
#[test]
fn a_long_way_back_on_the_steps_own_queue_is_counted() {
    let steps = [false, true].map(|own| {
        let time = Some(Time::of(20_000, 10));
        let mut h = Made {
            host: Host {
                most: 512,
                quick: true,
                time,
                ..Host::default()
            },
            ..Made::new(200)
        };
        let now = std::sync::Arc::clone(&h.host.time.as_ref().expect("a time").now);
        let clock = move || Duration::from_micros(now.load(std::sync::atomic::Ordering::Relaxed));
        let mut scheduler = h
            .scheduler()
            .paced_by(clock, FIRST_COPIES)
            .copies_have_own_queue(own)
            .uncounted_copies(1);
        let q = h.asked.len() as u64 + 2;
        h.host.has.insert(q, 14 * PAGE as u32);
        let comes = [
            (0, tokens(1_000, 9), 50),
            (12, tokens(9_000, 14 * PAGE as u32 + 3), 3),
        ];
        let _both = serve(&mut h, &mut scheduler, &comes);
        assert!(h.did.contains(&Did::Fetch(q)), "it came back");
        h.host.waited
    });
    assert!(
        steps[0] <= 2 && steps[1] >= 13,
        "{steps:?} looks with pages of its still to send, or on their way"
    );
}

/// **Draft tokens from the text hold no copy back.** No draft pass runs for them, so copies are
/// submitted after the launch, as without draft tokens. If they waited for the end of the batch,
/// nothing would be in flight then, the next launch would wait until they are submitted, and a
/// chat's old pages would stay on the device for a batch longer.
#[test]
fn beside_draft_tokens_from_the_text_copies_go_behind_the_launch() {
    let copies = [false, true].map(|text| {
        let mut h = Made {
            host: Host {
                most: 4,
                ..Host::default()
            },
            passes: u64::from(text),
            ..Made::new(60)
        };
        let mut scheduler = h.scheduler();
        if text {
            h.passes = 0;
            scheduler = scheduler
                .drafting_from_text(
                    crate::TextDraftsPerStep::Fixed(1, 1),
                    false,
                    Duration::default,
                )
                .expect("a rule of two");
        }
        h.host.rests = 20;
        let q = h.asked.len() as u64 + 2;
        h.host.has.insert(q, 40);
        let _both = serve(
            &mut h,
            &mut scheduler,
            &[(0, tokens(1_000, 30), 30), (6, tokens(9_000, 45), 3)],
        );
        assert!(
            h.did.contains(&Did::Fetch(q)),
            "one came back, draft tokens: {text}"
        );
        h.host.by_batches
    });
    assert_eq!(
        copies[1], copies[0],
        "with a batch on its way, and with none"
    );
    assert!(copies[0][0] >= 10, "{copies:?}");
}

/// A session with a draft pass after each step, and with the host memory `host`.
fn with_passes(pages: usize, longest: u32, host: Host) -> Made {
    Made {
        passes: 1,
        sure: true,
        by_positions: true,
        longest,
        host,
        ..Made::new(pages)
    }
}

/// **A piece goes out after the launch of a step and is over before that step's tokens are due**,
/// if copies have a queue of their own. 640 pages go out while three chats run, no token waits for
/// one, and each client gets its own. **No piece is submitted while the device has nothing to do**:
/// in front of the launch the device would stand still during that whole call. On the queue of the
/// steps the pieces are submitted while the pass runs.
#[test]
fn pages_go_out_behind_the_launch_and_before_its_tokens() {
    for own_queue in [true, false] {
        let time = Some(Time::of(12_000, 25).beside_passes(2_500, 62));
        let mut h = with_passes(
            200,
            64,
            Host {
                most: 64,
                time,
                rests: 640,
                ..Host::default()
            },
        );
        let mut scheduler = h.timed_scheduler(own_queue);
        let _them = serve(
            &mut h,
            &mut scheduler,
            &[1_000, 2_000, 3_000].map(|w| (0, tokens(w, 9), 50)),
        );
        let t = h.time();
        let in_pass = t.pieces.iter().filter(|p| p.in_pass).count();
        assert_eq!(
            (h.host.rests, t.pieces.len()),
            (0, 10),
            "64 pages each, own queue: {own_queue}"
        );
        assert_eq!(
            in_pass,
            if own_queue { 0 } else { 10 },
            "handed in while a pass ran, own queue: {own_queue}"
        );
        assert_eq!(
            t.tokens_held > 0,
            !own_queue,
            "tokens waited {} times, own queue: {own_queue}",
            t.tokens_held
        );
        let idle = t.pieces.iter().filter(|p| p.idle).count();
        assert_eq!(
            idle, 0,
            "pieces handed in while the card stood still, own queue: {own_queue}"
        );
    }
}

/// **The end of a copy that is older than the pass is not taken for the end of the pass.** Pages
/// that come back are submitted beside the step, so before its pass, and the session's wait wakes
/// at the oldest entry in flight. Here a page takes the device 400 us, where the server assumes 90
/// at first, so many copies outlast the step. The pass is still waited for, all clients get their
/// tokens, and the chat comes back.
#[test]
fn the_pass_is_waited_for_behind_older_copies() {
    let time = Some(Time::of(12_000, 5).beside_passes(2_500, 400));
    let mut h = with_passes(
        500,
        700,
        Host {
            most: 10_000,
            time,
            ..Host::default()
        },
    );
    let mut scheduler = h.timed_scheduler(true);
    h.host.has.insert(3, 160 * PAGE as u32);
    let comes = [
        (0, tokens(1_000, 9), 50),
        (0, tokens(2_000, 9), 50),
        (12, tokens(9_000, 643), 3),
    ];
    let who = serve(&mut h, &mut scheduler, &comes);
    assert_eq!(h.fetched(&who), [3], "it came back");
    assert!(
        h.time().woke_early > 0,
        "no wait for a pass ever woke at a copy"
    );
}

/// **A slower device gets smaller pieces**: at 400 us a page 64 pages would last two steps. The
/// first pieces hold up tokens of a pass or a step, since a single late one may be a stall. After
/// that they fit.
#[test]
fn a_piece_is_as_large_as_the_card_has_time_for() {
    let time = Some(Time::of(12_000, 25).beside_passes(2_500, 400));
    let mut h = with_passes(
        200,
        64,
        Host {
            most: 64,
            time,
            rests: 3_000,
            ..Host::default()
        },
    );
    let mut scheduler = h.timed_scheduler(true);
    let _them = serve(
        &mut h,
        &mut scheduler,
        &[1_000, 2_000, 3_000].map(|w| (0, tokens(w, 9), 50)),
    );
    let t = h.time();
    let mut pages: Vec<u32> = t.pieces.iter().map(|p| p.pages).collect();
    // The last one goes when no request runs any more.
    let _alone = pages.pop();
    // The estimate starts at 90 us and may settle slightly low: at 375 us, 16 pages fit into 6 ms.
    assert!(
        pages.len() > 20 && pages[4..].iter().all(|n| (10..=16).contains(n)),
        "6 ms at 400 us each: {pages:?}"
    );
    assert!(
        t.tokens_held <= 5,
        "tokens waited {} times: {pages:?}",
        t.tokens_held
    );
}

/// **While no request runs, a text does not go out in one piece**, though the session has room for
/// all pages of the device: a request that comes just then waits for its own pages behind that
/// piece, on the same queue. 3,000 pages rest and all chats are over. Each piece is at most what
/// the device copies in one turn (a step and its pass), 14.5 ms at 62 us a page, or at the assumed
/// time until that is known. In the end all pages are out.
#[test]
fn no_whole_text_goes_out_while_nobody_runs() {
    let time = Some(Time::of(12_000, 25).beside_passes(2_500, 62));
    let mut h = with_passes(
        200,
        64,
        Host {
            most: 19_456,
            time,
            ..Host::default()
        },
    );
    let mut scheduler = h.timed_scheduler(true);
    let _them = serve(
        &mut h,
        &mut scheduler,
        &[1_000, 2_000, 3_000].map(|w| (0, tokens(w, 9), 20)),
    );
    h.host.rests = 3_000;
    let before = h.time().pieces.len();
    for _ in 0..200 {
        h.time().passes(5_000);
        scheduler.submit_transfers_now(&mut h, false);
    }
    let pieces: Vec<u32> = h.time().pieces[before..].iter().map(|p| p.pages).collect();
    let longest = pieces.iter().max().copied().unwrap_or(0);
    assert_eq!(
        (pieces.iter().sum::<u32>(), h.host.rests),
        (3_000, 0),
        "{pieces:?}"
    );
    assert!(
        (150..=300).contains(&longest),
        "14.5 ms at 62 us a page: {pieces:?}"
    );
}

/// **A chat comes back in as few turns as the limit `most` allows.** It has 160 pages, which cost
/// this thread 25 us each, beside steps of 12 ms. What a page costs is known from a chat that came
/// back with two pages before. Pages are submitted while the step runs as well as beside its pass.
/// So all of them go in one turn if `most` allows, and in two with 64 at once. No step waits for
/// them, neither beside three decoding requests with a pass of 5 ms nor beside one with a pass of 3
/// ms.
#[test]
fn a_chat_comes_back_in_as_few_turns_as_the_size_allows() {
    let went = [(256, 5_000, 3), (256, 3_000, 1), (64, 5_000, 3)].map(|(most, pass, decoding)| {
        let time = Some(Time::of(12_000, 25).beside_passes(pass, 62));
        let mut h = with_passes(
            500,
            700,
            Host {
                most,
                time,
                ..Host::default()
            },
        );
        let mut scheduler = h.timed_scheduler(true);
        let mut comes: Vec<_> = (1..=decoding)
            .map(|w| (0, tokens(1_000 * w, 9), 50))
            .collect();
        let small = u64::from(decoding) + 1;
        h.host
            .has
            .extend([(small, 2 * PAGE as u32), (small + 1, 160 * PAGE as u32)]);
        comes.extend([(12, tokens(8_000, 11), 3), (24, tokens(9_000, 643), 3)]);
        let who = serve(&mut h, &mut scheduler, &comes);
        assert_eq!(h.fetched(&who), [small, small + 1], "both came back");
        let t = h.time();
        assert_eq!(t.back.iter().sum::<u32>(), 162, "pages that came back");
        (
            t.back.iter().filter(|n| **n > 2).count(),
            t.behind_pass.iter().sum(),
        )
    });
    assert_eq!(
        went,
        [(1, 0), (1, 0), (2, 0)],
        "turns that brought pages of the long one, and how long steps waited"
    );
}

/// **If the start gives a number of pages, only that limits them.** Then 64 pages are in flight at
/// once beside steps of 2 ms, though the device copies only 20 in one turn, at 125 us each. Without
/// a number the scheduler limits them by what it measures, and fewer are in flight.
#[test]
fn the_starts_number_of_pages_binds_alone() {
    let most_at_once = [64, 0].map(|said| {
        let time = Some(Time::of(2_000, 5).beside_passes(500, 125));
        let mut h = with_passes(
            500,
            700,
            Host {
                most: if said > 0 { said } else { 10_000 },
                time,
                ..Host::default()
            },
        );
        let mut scheduler = h.timed_scheduler(true);
        h.host
            .has
            .extend([(2, 2 * PAGE as u32), (3, 160 * PAGE as u32)]);
        let comes = [
            (0, tokens(1_000, 9), 50),
            (12, tokens(8_000, 11), 3),
            (24, tokens(9_000, 643), 3),
        ];
        let who = serve(&mut h, &mut scheduler, &comes);
        assert_eq!(h.fetched(&who), [2, 3], "both came back");
        h.time().most_back
    });
    // Some of them are back while this thread submits the others.
    assert!(
        (60..=64).contains(&most_at_once[0]),
        "as the start says: {most_at_once:?}"
    );
    assert!(
        most_at_once[1] < 60,
        "as the server counts: {most_at_once:?}"
    );
}

/// **A limit by measured times costs no more than a fixed one of 256 pages**, however long a turn
/// is. 1,700 pages come back, at 5 us of this thread each, beside three decoding requests. 256
/// pages may be more than the device copies in a turn. The chat is then back a little sooner, but
/// the decoding requests wait for the rest in each turn. So the test adds up how long the chat is
/// away and, for each of the three, how long its tokens were held. The first chat is where the
/// scheduler learns what a page takes the device, so it may take a turn longer. The second one
/// comes when that is known.
#[test]
fn a_counted_chat_costs_no_more_than_with_256_on_the_line() {
    // A step without a prompt, its pass, and a page on the device, in microseconds.
    for (step, pass, card) in [
        (6_000, 1_500, 50),
        (12_000, 2_500, 50),
        (20_000, 3_000, 50),
        (12_000, 2_500, 100),
        (12_000, 2_500, 25),
    ] {
        let [with_256, counted] = [256, 19_456].map(|most| {
            let time = Some(Time::of(step, 5).beside_passes(pass, card));
            let mut h = with_passes(
                6_000,
                8_000,
                Host {
                    most,
                    time,
                    ..Host::default()
                },
            );
            let mut scheduler =
                h.timed_scheduler(true)
                    .uncounted_copies(if most == 256 { 256 } else { 64 });
            let clients = Clients::default();
            let mut new: Vec<_> = [1_000, 2_000, 3_000]
                .map(|w| root(h.ask(tokens(w, 9), 600)))
                .to_vec();
            let took = [10_000, 30_000].map(|from| {
                for _ in 0..12 {
                    scheduler
                        .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                        .expect("the session goes on");
                }
                let q = h.ask(tokens(from, 1_700 * PAGE as u32 + 3), 3);
                h.host.has.insert(q, 1_700 * PAGE as u32);
                new.push(root(q));
                let (asked, held) = (h.time().now(), h.time().behind_copies);
                while h.asked[&q].heard.is_empty() {
                    scheduler
                        .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                        .expect("the session goes on");
                }
                assert_eq!(
                    h.fetched(&[q]),
                    [q],
                    "it came back, and ran none of these tokens again"
                );
                (h.time().now() - asked, h.time().behind_copies - held)
            });
            assert!(h.asked[&2].ended.is_none(), "three wrote all the time");
            took
        });
        let turn = step + pass;
        println!("step {step}, pass {pass}, page {card}, how long away and how long tokens were held: 256 {with_256:?}, counted {counted:?}");
        let [all_256, all_counted] =
            [with_256, counted].map(|chats| chats.map(|(away, held)| away + 3 * held));
        assert!(
            all_counted[0] <= all_256[0] + turn && all_counted[1] <= all_256[1],
            "step {step}, pass {pass}, page {card}: 256 {with_256:?}, counted {counted:?}"
        );
    }
}

/// **A request that comes back is not held up for one that lacks room.** The session lets no piece
/// go out until all pages of the requests with a slot are submitted, so a turn that submits none
/// would not help the other one. The first chat's 40 pages come back with no turn between them that
/// brings none, the first piece goes after the last of them, and then both chats are back.
#[test]
fn who_lacks_room_holds_nobody_up_who_comes_back() {
    let time = Some(Time::of(4_000, 100).beside_passes(1_000, 700));
    let mut h = with_passes(
        110,
        200,
        Host {
            most: 64,
            time,
            counts_room: true,
            one_way: true,
            ..Host::default()
        },
    );
    // The start gives a limit of 64 at once. A server that limits by measured times also submits
    // none while the device still has a turn's pages, and that would look like a turn given up.
    let mut scheduler = h.timed_scheduler(true).offload_free_divisor(4);
    let _it = serve(&mut h, &mut scheduler, &[(0, tokens(1_000, 161), 2)]);
    let (pieces, came) = (h.time().pieces.len(), h.time().back.iter().sum::<u32>());
    assert_eq!((pieces, came), (0, 0));
    h.host.rests = 4;
    let q = h.asked.len() as u64 + 2;
    h.host.has.extend([(q, 160), (q + 1, 160)]);
    let comes = [
        (0, tokens(5_000, 9), 100),
        (12, tokens(8_000, 165), 3),
        (12, tokens(9_000, 165), 3),
    ];
    let who = serve(&mut h, &mut scheduler, &comes);
    assert_eq!(h.fetched(&who), [q, q + 1], "one ran its tokens again");
    assert_eq!(
        h.time().pieces.first().map(|p| p.came),
        Some(40),
        "the first piece went behind all of the first chat's pages"
    );
    let mut sum = 0;
    let first: Vec<u32> = h
        .time()
        .back
        .iter()
        .copied()
        .skip_while(|n| *n == 0)
        .take_while(|n| (sum < 40, sum += n).0)
        .collect();
    assert!(
        first.iter().all(|n| *n > 0),
        "a turn brought none while pages were left: {first:?}"
    );
}

/// **A piece goes right after the launch that follows the last pages that come back**, while those
/// are still in flight. It takes what they leave of the device's time, and no token waits for it.
/// 64 pages are submitted after the first launch and 35 beside the pass of the second step.
#[test]
fn a_piece_goes_out_behind_the_last_pages_that_come_back() {
    let time = Some(Time::of(12_000, 5).beside_passes(2_500, 100));
    let mut h = with_passes(
        500,
        700,
        Host {
            most: 256,
            time,
            one_way: true,
            ..Host::default()
        },
    );
    let mut scheduler = h.timed_scheduler(true);
    h.host.has.insert(2, 99 * PAGE as u32);
    let clients = Clients::default();
    let mut new = vec![
        root(h.ask(tokens(1_000, 9), 60)),
        root(h.ask(tokens(9_000, 99 * PAGE as u32 + 3), 3)),
    ];
    // How many pieces had gone after each call, from the one that submitted the last pages on. That
    // call took in a step, and the next one launches.
    let mut pieces = vec![];
    for _ in 0..40 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        let came: u32 = h.time().back.iter().sum();
        if came == 99 {
            pieces.push(h.time().pieces.len());
        }
        if came == 64 {
            h.host.rests = 20;
        }
    }
    let t = h.time();
    assert!(
        pieces.starts_with(&[0, 1]),
        "no piece behind the launch after the last pages: {pieces:?}, {:?}",
        t.back
    );
    let first = t.pieces.first().map(|p| (p.came, p.pages));
    assert_eq!(
        (first, t.beside_back, t.tokens_held),
        (Some((99, 20)), 1, 0),
        "{:?}",
        t.back
    );
}

/// **The slot of a request that left stays empty until its copies are over**, since they still
/// write there. A request that waits for a slot gets it then, and no page is lost.
#[test]
fn who_leaves_while_its_pages_come_keeps_its_request_slot_from_others() {
    let mut h = Made {
        host: Host {
            most: 4,
            ..Host::default()
        },
        ..Made::new(60)
    };
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    let mut new: Vec<_> = [5_000, 6_000, 7_000]
        .map(|w| root(h.ask(tokens(w, 5), 30)))
        .to_vec();
    let q = h.ask(tokens(9_000, 45), 3);
    h.host.has.insert(q, 40);
    new.push(root(q));
    let (mut next, mut held) = (0, 0);
    for _ in 0..80 {
        let mut gone = vec![];
        if next == 0 && h.did.contains(&Did::Fetch(q)) {
            h.end_request(req(q), ServerEndReason::Cancelled);
            gone.push(req(q));
            next = h.ask(tokens(3_000, 6), 4);
            new.push(root(next));
        }
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &gone)
            .expect("the session goes on");
        held += scheduler.held_by_copies();
    }
    assert!(held > 0, "no request slot was ever held by a copy");
    assert_eq!(
        (&h.asked[&next].heard, scheduler.held_by_copies()),
        (&story(&tokens(3_000, 6), 4), 0)
    );
    assert!(
        h.asked[&q].heard.is_empty() && h.pool.iter().flatten().all(|p| p.readers == 0),
        "a page is still read"
    );
}

/// **With a sliding window, pages that copies still write do not count as free for one more request
/// slot** until the copies are over.
#[test]
fn pages_that_copies_still_write_behind_a_window_give_no_request_slot() {
    let mut h = Made {
        window: Some(16),
        host: Host {
            most: 4,
            ..Host::default()
        },
        ..Made::new(60)
    };
    h.pool[1] = vec![Paper::default(); 60];
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    let answer = h.ask(tokens(5_000, 5), 30);
    scheduler
        .schedule(&mut h, &clients, vec![root(answer)], &[])
        .expect("the session goes on");
    let free = |scheduler: &BatchScheduler<Made>| {
        scheduler.free_windowed_pages(
            scheduler
                .windowed_stores
                .as_ref()
                .expect("a store behind a window"),
        )
    };
    let before = free(&scheduler);
    let back = h.ask(tokens(9_000, 45), 3);
    h.host.has.insert(back, 40);
    let (mut new, mut left, mut seen) = (vec![root(back)], false, vec![]);
    for _ in 0..60 {
        let mut gone = vec![];
        if !left && h.did.contains(&Did::Fetch(back)) {
            h.end_request(req(back), ServerEndReason::Cancelled);
            gone.push(req(back));
            left = true;
        }
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &gone)
            .expect("the session goes on");
        let his = scheduler
            .request_slots
            .iter()
            .flat_map(|s| &s.comes)
            .filter_map(|c| c.left.as_ref());
        let his: usize = his
            .map(|l| l[1].iter().filter(|p| **p != GONE).count())
            .sum();
        if his > 0 {
            seen.push((free(&scheduler), before - his as u64));
        }
    }
    assert!(!seen.is_empty(), "he left with no copy on its way");
    assert!(
        seen.iter().all(|(says, is)| says <= is),
        "free for one more request slot, and what is: {seen:?}"
    );
    // By now the answer is over too, so all pages are free but the eight set apart for a batch.
    assert_eq!(free(&scheduler), 60 - 8, "his pages came free");
}

/// **The pages of a request that left while its copies came are not free before these are over**,
/// since they still write them. One request decodes. A chat comes back with ten pages and is
/// cancelled as soon as it has a slot, and then a text comes that needs what the scheduler says is
/// free. The scheduler never counts more pages as free than no request holds.
#[test]
fn pages_that_copies_still_write_are_not_free() {
    let mut too_many = vec![];
    for (near, pages, text) in [(None, 24, 45), (Some(60), 40, 100)] {
        let mut h = Made {
            host: Host {
                most: 4,
                ..Host::default()
            },
            ..Made::new(pages)
        };
        if let Some(near) = near {
            h.window = Some(16);
            h.pool[1] = vec![Paper::default(); near];
        }
        let (mut scheduler, clients) = (h.scheduler(), Clients::default());
        let answer = h.ask(tokens(5_000, 5), 30);
        let back = h.ask(tokens(9_000, 45), 3);
        h.host.has.insert(back, 40);
        let (mut new, mut next) = (vec![root(answer), root(back)], None);
        let (mut most, mut lacked, mut iterations) = (0, 0, 0);
        for _ in 0..400 {
            let mut gone = vec![];
            if next.is_none() && h.did.contains(&Did::Fetch(back)) {
                h.end_request(req(back), ServerEndReason::Cancelled);
                gone.push(req(back));
                let q = h.ask(tokens(3_000, text), 4);
                new.push(root(q));
                next = Some(q);
            }
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &gone)
                .expect("the session goes on");
            let writes = scheduler
                .request_slots
                .iter()
                .flat_map(|s| &s.comes)
                .any(|c| c.left.is_some());
            if writes {
                let nobodys = h.pool[0].iter().filter(|p| p.readers == 0).count();
                most = most.max((scheduler.free() as usize).saturating_sub(nobodys));
                lacked += usize::from(scheduler.ones.iter().flatten().any(|o| !o.runs));
                iterations += 1;
            }
        }
        println!(
            "window {}: {iterations} iterations with such copies, {most} pages too many, somebody who sits lacks one in {lacked}",
            near.is_some()
        );
        assert!(iterations > 0, "he left with no copy on its way");
        assert!(
            h.asked
                .iter()
                .all(|(q, a)| *q == back || a.ended == Some(EndWire::Done)),
            "the others are served"
        );
        too_many.push(most);
    }
    assert_eq!(
        too_many,
        [0, 0],
        "so many pages are free by the scheduler while a copy writes them, without and with a window"
    );
}

/// **Room is made for all pages that come back, though a text with equal tokens is on the device.**
/// A resting chat began alike, but its five pages are not among those that this one gets, and there
/// is room for only six of its ten.
#[test]
fn who_comes_back_beside_a_sibling_gets_room_for_its_own_pages() {
    let mut h = Made {
        host: Host {
            most: 4,
            ..Host::default()
        },
        ..Made::new(36)
    };
    let mut scheduler = h.scheduler();
    let rest = [1_000, 2_000, 3_000].map(|w| (0, tokens(w, 41), 2));
    let _them = serve(&mut h, &mut scheduler, &rest);
    assert_eq!(h.free_of(0), 6);
    let q = h.asked.len() as u64 + 1;
    h.host.has.insert(q, 40);
    let text: Vec<u32> = tokens(1_000, 20)
        .into_iter()
        .chain(tokens(9_000, 25))
        .collect();
    let _it = serve(&mut h, &mut scheduler, &[(0, text, 3)]);
    let of = |x: Did| h.did.iter().filter(|d| **d == x).count();
    assert!(of(Did::RestoreRoom(q)) > 0, "it never asked for room");
    assert_eq!(
        of(Did::Fetch(q)),
        1,
        "it ran tokens again that lay in the host's memory"
    );
}

/// **Two chats that began alike do not both bring that beginning back.** A mark of the cache takes
/// one page. The second one's would belong to no mark, so no page after them would be kept, and its
/// next question would run the whole text again. So the second one waits until the first one's
/// pages are there. A chat that began otherwise comes back beside it.
#[test]
fn who_began_alike_waits_for_the_beginning_that_another_one_brings() {
    for alike in [true, false] {
        let mut h = Made {
            host: Host {
                most: 1,
                ..Host::default()
            },
            ..Made::new(60)
        };
        let mut scheduler = h.scheduler();
        let text = |begin, end| {
            tokens(begin, 20)
                .into_iter()
                .chain(tokens(end, 25))
                .collect::<Vec<u32>>()
        };
        for q in [1, 2] {
            h.host.has.insert(q, 40);
        }
        let _both = serve(
            &mut h,
            &mut scheduler,
            &[
                (0, text(1_000, 8_000), 3),
                (0, text(if alike { 1_000 } else { 2_000 }, 9_000), 3),
            ],
        );
        for q in [1, 2] {
            assert_eq!(
                h.did.iter().filter(|d| **d == Did::Fetch(q)).count(),
                1,
                "request {q} ran tokens again"
            );
        }
        assert_eq!(
            h.host.beside,
            if alike { vec![] } else { vec![(2, 0)] },
            "alike: {alike}"
        );
    }
}

/// **A request that waits for a common beginning goes on by itself if the one that brings it does
/// not**: that one's copy fails, or its client leaves. Then this one brings the beginning itself,
/// once and right away, though a third one's pages are still to come. In the end no slot is held by
/// a copy.
#[test]
fn who_waits_for_a_beginning_goes_on_when_the_other_one_fails_or_leaves() {
    for leaves in [false, true] {
        let mut h = Made {
            host: Host {
                most: 1,
                ..Host::default()
            },
            ..Made::new(60)
        };
        let (mut scheduler, clients) = (h.scheduler(), Clients::default());
        let text = |end| {
            tokens(1_000, 20)
                .into_iter()
                .chain(tokens(end, 25))
                .collect::<Vec<u32>>()
        };
        let (it, other, third) = (
            h.ask(text(8_000), 3),
            h.ask(text(9_000), 3),
            h.ask(tokens(5_000, 45), 3),
        );
        h.host.has.extend([(it, 40), (other, 40), (third, 40)]);
        if !leaves {
            h.host.fails.insert(it);
        }
        let (mut new, mut left) = (vec![root(it), root(other), root(third)], false);
        for _ in 0..200 {
            let mut gone = vec![];
            if leaves && !left && h.did.contains(&Did::Fetch(it)) {
                h.end_request(req(it), ServerEndReason::Cancelled);
                gone.push(req(it));
                left = true;
            }
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &gone)
                .expect("the session goes on");
        }
        assert_eq!(left, leaves, "it sat down");
        assert_eq!(
            h.asked[&other].heard,
            story(&text(9_000), 3),
            "leaves: {leaves}"
        );
        assert_eq!(
            h.did.iter().filter(|d| **d == Did::Fetch(other)).count(),
            1,
            "leaves: {leaves}"
        );
        assert_eq!(
            h.host.beside,
            [(third, 0), (other, 0)],
            "it waited for the third one's pages too, leaves: {leaves}"
        );
        assert_eq!(
            h.asked[&it].heard,
            if leaves {
                vec![]
            } else {
                story(&text(8_000), 3)
            },
            "leaves: {leaves}"
        );
        assert!(
            scheduler.held_by_copies() == 0 && h.pool.iter().flatten().all(|p| p.readers == 0),
            "a page is still read"
        );
    }
}

/// **The time in which a batch is submitted is counted as that batch's**, where the devices work on
/// it meanwhile, as a backend does that lets a batch of many launches wait for its first ones. The
/// clock of this session stands still but for such calls and for waits, so the times of all batches
/// together are the whole time, also with batches that nothing was prepared for.
#[test]
fn a_slow_submission_is_in_the_time_of_its_batch() {
    for launch in [0, 15_000] {
        let mut h = Made {
            host: Host {
                time: Some(Time {
                    launch,
                    ..Time::of(20_000, 100)
                }),
                ..Host::default()
            },
            ..Made::new(200)
        };
        let mut scheduler = h.timed_scheduler(false);
        // The second one comes while the first writes, so that some batches are picked anew.
        let comes = [(0, tokens(1_000, 40), 12), (4, tokens(2_000, 40), 12)];
        serve(&mut h, &mut scheduler, &comes);
        let counts = scheduler.counts().expect("it counts");
        let sizes = counts.step_sums.now();
        let (batches, us) = sizes
            .values()
            .fold((0, 0), |(n, us), s| (n + s[0], us + s[1]));
        assert_eq!(batches as usize, h.went.len(), "every batch is counted");
        assert_eq!(us, h.time().now(), "launches of {launch} us");
    }
}
