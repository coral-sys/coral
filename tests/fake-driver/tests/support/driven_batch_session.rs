//! **What [`super`] asks of a running session, by request slots** ([`DrivenRequests`]): requests
//! get a slot, a record names each one's steps, and the session says whose the words are. The pages
//! are the request slots' own.
//!
//! The tokens are the fake sampler's, no model's tokens. Nothing here is proved.
use super::{heard, request, Driven, Shares, StreamOf, SampleToken, CELLS};
use coral_runtime_requests::{BatchIndex, RequestSlot};
use coral_server_worker::wire::StoreIdWire;
use coral_ffi_fakes::recorder::take_calls;
use coral_server_worker::{BatchExecutor, FollowingSubmission};
use coral_runtime_requests::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};

/// The request slots that a session is opened with here.
pub const REQUEST_SLOTS: u16 = 8;

/// A session whose requests have slots.
pub struct DrivenRequests<S: BatchExecutor> {
    pub x: Driven<S>,
    request_slots: S::ActiveRequests,
}

/// Who has a request slot.
pub struct Guest<S: BatchExecutor> {
    pub name: ReqIdWire,
    root: StepIdWire,
    request_slot: RequestSlot,
    /// Its steps in records that went.
    place: u32,
    pub pages: u32,
    pub stream: StreamOf<S>,
}

impl<S: BatchExecutor> DrivenRequests<S> {
    /// The request slots of a new session, which was opened with [`REQUEST_SLOTS`] of them.
    pub fn new(x: Driven<S>) -> Self {
        Self::with_records(x, 1)
    }

    /// The same with at most `depth` records on their way, of a session that was opened for so
    /// many.
    pub fn with_records(x: Driven<S>, depth: usize) -> Self {
        let request_slots =
            x.s.new_active_requests(depth, REQUEST_SLOTS.into(), REQUEST_SLOTS, CELLS)
                .expect("a session with request slots");
        DrivenRequests { x, request_slots }
    }

    /// Lets one request in and gives it a slot, without a page.
    pub fn admit(&mut self, r: RequestWire) -> Guest<S> {
        let c = self.x.admit(r);
        let request_slot = self
            .x
            .s
            .try_admit_request(&mut self.request_slots, c.root, u32::MAX)
            .expect("a free request slot");
        Guest {
            name: c.name,
            root: c.root,
            request_slot,
            place: 0,
            pages: 0,
            stream: c.stream,
        }
    }

    /// **`g` gives way**: the root by which it comes again ([`Self::again`]). It has its request
    /// slot until then. `None`: the session refused.
    pub fn preempt(&mut self, g: &Guest<S>) -> Option<StepIdWire> {
        self.x.s.set_aside(&self.request_slots, g.request_slot)
    }

    /// `g` leaves its request slot, and its pages are free once nothing of it is on its way.
    pub fn release_slot(&mut self, g: &Guest<S>) {
        assert!(
            self.x
                .s
                .remove_request(&mut self.request_slots, g.request_slot),
            "it had a request slot"
        );
    }

    /// `g`, which gave way, leaves its request slot and gets a request slot again by `root`,
    /// without a page. Its client keeps its stream.
    pub fn again(&mut self, g: Guest<S>, root: StepIdWire) -> Guest<S> {
        self.release_slot(&g);
        let request_slot = self
            .x
            .s
            .try_admit_request(&mut self.request_slots, root, u32::MAX)
            .expect("a free request slot");
        Guest {
            root,
            request_slot,
            place: 0,
            pages: 0,
            ..g
        }
    }

    /// A page more for `g`. `false`: none is free.
    pub fn grow(&mut self, g: &mut Guest<S>) -> bool {
        let more = self.x.s.try_allocate_pages(
            &mut self.request_slots,
            g.request_slot,
            &[StoreIdWire(0)],
            (1, 1),
        );
        g.pages += more.unwrap_or(0);
        more == Some(1)
    }

    /// One call for the next record: how many steps each row makes, by the request slots' order.
    pub fn go(&mut self, plan: u32, takes: &[u32]) -> Result<InvocationIdWire, BatchRefusedWire> {
        self.x
            .s
            .submit_batch(&mut self.request_slots, plan, takes, &mut vec![])
    }

    /// **A record goes** in which each of `rows` makes so many steps, on pages of its own. Who has
    /// a request slot and is not named is paused.
    pub fn send(
        &mut self,
        gs: &mut [Guest<S>],
        rows: &[(usize, u32)],
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        let steps = rows.iter().map(|(_, n)| u64::from(*n)).sum();
        let plan = self.x.plan(rows.len() as u64, steps);
        self.send_on(plan, gs, rows)
    }

    /// The same on plan `plan`.
    pub fn send_on(
        &mut self,
        plan: u32,
        gs: &mut [Guest<S>],
        rows: &[(usize, u32)],
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        for (p, (i, n)) in rows.iter().enumerate() {
            while gs[*i].pages * CELLS < gs[*i].place + n {
                assert!(self.grow(&mut gs[*i]), "no page is free");
            }
            // Those that run stand first.
            let at = S::order(&self.request_slots)
                .iter()
                .position(|s| *s == gs[*i].request_slot)
                .expect("it has a request slot");
            S::swap_batched_requests(
                &mut self.request_slots,
                BatchIndex(p as u32),
                BatchIndex(at as u32),
            );
        }
        let mut takes = vec![0; S::order(&self.request_slots).len()];
        takes.iter_mut().zip(rows).for_each(|(t, (_, n))| *t = *n);
        let record = self.go(plan, &takes)?;
        rows.iter().for_each(|(i, n)| gs[*i].place += n);
        Ok(record)
    }

    /// Waits for the oldest record, and hands its tokens to their clients. An entry for each of its
    /// rows.
    pub fn back(&mut self) -> Vec<BatchedRequestResultWire> {
        let mut js = vec![];
        self.request_results_out(&mut js)
            .expect("the record comes back, and its tokens are given out");
        assert!(
            self.x.s.deliver_tokens(&mut vec![]),
            "no client has its list just now"
        );
        js
    }

    /// Waits for the oldest record and gives its tokens to whom they are for. None goes after it.
    fn request_results_out(
        &mut self,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> Result<(), CallErrWire> {
        self.x
            .s
            .wait_and_maybe_submit(&mut self.request_slots, None, false, &mut vec![])?;
        self.x
            .s
            .deliver_completed_tokens(&mut self.request_slots, js)
    }

    /// How many pages are free.
    fn spare(&self) -> Option<usize> {
        self.x.s.free_page_count(StoreIdWire(0))
    }

    /// **The next record is refused as `want`**, no reader sees that it was asked for, and no GPU
    /// is asked for anything.
    fn no_go(&mut self, what: &str, want: BatchRefusedWire, plan: u32, takes: &[u32]) {
        let (_before, seen, spare) = (take_calls(), self.x.seen(), self.spare());
        assert_eq!(self.go(plan, takes), Err(want), "{what}");
        assert_eq!(
            (self.x.seen(), self.spare()),
            (seen, spare),
            "{what}: a reader sees that it was asked"
        );
        assert!(take_calls().is_empty(), "{what}: a refusal asks no GPU");
    }
}

fn engine(why: CallRefusalWire) -> BatchRefusedWire {
    BatchRefusedWire::Refused(why)
}

/// A request with a prompt of three tokens and an answer of four, each handed out before the next
/// record goes. It leaves the session as a new one is, but for names.
pub fn to_its_end<S: BatchExecutor + Shares>(x: &mut DrivenRequests<S>, token: SampleToken) {
    let info = x.x.s.model_info().expect("a session that goes on");
    assert_eq!(
        (info.name.as_slice(), info.max_request_tokens, x.spare()),
        (&b"small"[..], 96, Some(6))
    );
    let mut gs = [x.admit(request(&[5, 6, 7], 4))];
    for k in 0..4 {
        let sent = x
            .send(&mut gs, &[(0, if k == 0 { 3 } else { 1 })])
            .expect("a record");
        let back = x.back();
        assert_eq!(x.x.s.try_wait_for(sent), Ok(true));
        let end = (k == 3).then_some(EndWire::Done);
        assert_eq!(
            (back.len(), back[0].request_slot, back[0].ended),
            (1, gs[0].request_slot, end),
            "record {k}"
        );
        assert_eq!(
            heard(&mut gs[0].stream),
            (vec![token(k, 0)], end),
            "token {k}"
        );
    }
    assert!(
        !x.x.s.is_live(gs[0].name) && x.back().is_empty(),
        "nothing is on its way"
    );
    assert_eq!(
        (x.spare(), x.x.s.broken()),
        (Some(6), None),
        "its page came back"
    );
}

/// **Two requests in the same records to their ends**, of 4 tokens and of 2, and nothing of it
/// read: the stream of each, with the tokens that the sampler left for it.
pub fn two_side_by_side<S: BatchExecutor + Shares>(
    x: &mut DrivenRequests<S>,
    token: SampleToken,
) -> [(StreamOf<S>, Vec<i128>); 2] {
    let mut gs = [
        x.admit(request(&[5, 6, 7], 4)),
        x.admit(request(&[8, 9], 2)),
    ];
    let mut said = [vec![], vec![]];
    let mut rows = vec![(0, 3), (1, 2)];
    for k in 0..4 {
        x.send(&mut gs, &rows).expect("a record");
        let back = x.back();
        assert_eq!(back.len(), rows.len());
        (0..)
            .zip(&rows)
            .for_each(|(at, (g, _))| said[*g].push(token(k, at)));
        rows = rows
            .iter()
            .zip(&back)
            .filter(|(_, b)| b.ended.is_none())
            .map(|((g, _), _)| (*g, 1))
            .collect();
    }
    assert!(rows.is_empty(), "both ended");
    let ([a, b], [for_a, for_b]) = (gs, said);
    [(a.stream, for_a), (b.stream, for_b)]
}

/// **Each call goes to the session's own of its name**, where two of one type could be taken for
/// each other. For a session whose clients may leave two tokens unread.
pub fn no_two_calls_are_swapped<S: BatchExecutor + Shares>(mut x: DrivenRequests<S>) {
    let mut gs = [
        x.admit(request(&[5, 6, 7], 4)),
        x.admit(request(&[8, 9], 4)),
    ];
    let (name, root) = (gs[0].name, gs[0].root);
    assert_eq!(
        (x.x.s.input_token_count(root), x.x.s.max_places(root)),
        (Some(3), Some(6))
    );
    assert!(
        x.x.s.is_live(name) && x.x.s.can_reserve(name),
        "a new request"
    );
    // Who changes places is who was named, and who leaves too.
    let order = |x: &DrivenRequests<S>| S::order(&x.request_slots);
    let (a, b) = (gs[0].request_slot, gs[1].request_slot);
    assert_eq!(order(&x), [a, b]);
    S::swap_batched_requests(&mut x.request_slots, BatchIndex(0), BatchIndex(1));
    assert_eq!(order(&x), [b, a]);
    // Nothing is on its way, so its page is free before any other call.
    let free = x.spare();
    assert!(x.grow(&mut gs[1]) && x.spare() < free);
    assert!(x.x.s.remove_request(&mut x.request_slots, b), "it sat");
    assert_eq!((order(&x), x.spare()), (vec![a], free));
    assert!(
        !x.x.s.remove_request(&mut x.request_slots, b),
        "it left before"
    );
    // One with a part in a record on its way keeps its page until that record's tokens are given
    // out.
    gs[1] = x.admit(request(&[8, 9], 4));
    let b = gs[1].request_slot;
    x.send(&mut gs, &[(1, 2)]).expect("a record");
    assert!(x.x.s.remove_request(&mut x.request_slots, b), "it sat");
    assert!(x.spare() < free, "the record still writes its page");
    x.back();
    assert_eq!((order(&x), x.spare()), (vec![a], free));
    for k in 0..3 {
        if !x.x.s.can_reserve(name) {
            break;
        }
        x.send(&mut gs, &[(0, if k == 0 { 3 } else { 1 })])
            .expect("a record");
        x.back();
    }
    assert!(
        x.x.s.is_live(name) && !x.x.s.can_reserve(name),
        "its client reads nothing: it is there, and has no room"
    );
    x.x.s.shutdown(ServerEndReason::Stopped);
    x.x.s.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
}

/// One row past the pages of the pool is refused when it is asked for, with both numbers, and takes
/// no place. A request of exactly as many runs alone to its end, on every page. It leaves the
/// session as a new one is, but for names.
pub fn the_most_rows<S: BatchExecutor + Shares>(x: &mut DrivenRequests<S>, token: SampleToken) {
    assert_eq!(
        x.x.s
            .model_info()
            .expect("a session that goes on")
            .max_request_tokens,
        6 * 16
    );
    let prompt = vec![5; 96];
    for (what, r) in [
        ("a token more", request(&prompt, 2)),
        ("a row more", request(&[5; 97], 1)),
    ] {
        let (answer, let_in) = x.x.ask(r);
        assert!(let_in.requests.is_empty(), "{what}");
        let told = answer.err();
        assert!(
            matches!(
                told,
                Some(SubmitErrorWire::TooLarge {
                    asked: 97,
                    limit: 96
                })
            ),
            "{what}: {told:?}"
        );
    }
    let mut gs = [x.admit(request(&prompt, 1))];
    assert_eq!(
        (
            x.x.s.input_token_count(gs[0].root),
            x.x.s.max_places(gs[0].root)
        ),
        (Some(96), Some(96))
    );
    x.send(&mut gs, &[(0, 48)]).expect("a record");
    assert_eq!(x.back()[0].token_id, None, "its prompt goes on");
    x.send(&mut gs, &[(0, 48)]).expect("a record");
    assert_eq!(
        (gs[0].pages, x.spare()),
        (6, Some(0)),
        "every page of the pool"
    );
    assert!(!x.grow(&mut gs[0]), "a seventh page");
    assert_eq!(x.back()[0].ended, Some(EndWire::Done));
    assert_eq!(
        heard(&mut gs[0].stream),
        (vec![token(1, 0)], Some(EndWire::Done))
    );
    assert!(
        x.back().is_empty() && x.spare() == Some(6),
        "all of them came back"
    );
}

/// **A prompt goes in one token a record**, as long as `rows` tokens: no token comes before the
/// prompt's last one, in the middle of a page and at its end, and the answer goes on from it. A
/// plan that hands the host a token of every row takes no inner token of a prompt. `fresh`: the
/// sampler counts its records from 0 again, as it has a token of its own for a few only.
pub fn a_prompt_token_by_token<S: BatchExecutor + Shares>(
    x: &mut DrivenRequests<S>,
    token: SampleToken,
    fresh: fn(),
    rows: u32,
) {
    let prompt: Vec<u32> = (0..rows).map(|i| 5 + i % 7).collect();
    let mut gs = [x.admit(request(&prompt, 3))];
    // One with more steps than requests, and one that takes a step a request.
    let (some, every) = (x.x.plan(1, 2), x.x.plan(1, 1));
    for at in 1..=rows {
        if gs[0].pages * CELLS < at {
            assert!(x.grow(&mut gs[0]), "a page for token {at}");
        }
        if at < rows {
            x.no_go(
                "an inner token on a plan of every row",
                engine(CallRefusalWire::BadBinding),
                every,
                &[1],
            );
        }
        if at == rows || at % 8 == 0 {
            fresh();
        }
        x.send_on(some, &mut gs, &[(0, 1)])
            .unwrap_or_else(|e| panic!("token {at}: {e:?}"));
        let back = x.back();
        assert_eq!(
            (back.len(), back[0].token_id.is_some(), back[0].over),
            (1, at == rows, false),
            "token {at} of {rows}"
        );
        let got = if at == rows {
            vec![token(0, 0)]
        } else {
            vec![]
        };
        assert_eq!(
            heard(&mut gs[0].stream),
            (got, None),
            "after token {at} of {rows}"
        );
    }
    assert_eq!(gs[0].pages, rows.div_ceil(CELLS));
    for k in 1..3 {
        x.send(&mut gs, &[(0, 1)]).expect("the answer goes on");
        let end = (k == 2).then_some(EndWire::Done);
        assert_eq!(x.back()[0].ended, end);
        assert_eq!(
            heard(&mut gs[0].stream),
            (vec![token(k, 0)], end),
            "answer {k}"
        );
    }
    assert_eq!((x.spare(), x.x.s.broken()), (Some(6), None));
}

/// **`claim_for_stream` may be asked of any stream at any time, and changes nothing**: of a request
/// that goes on, of one that ended, and beside one that was refused; and no GPU is asked for
/// anything. What it says is proved, and no test can see it.
pub fn claim_for_each_stream<S: BatchExecutor + Shares>(
    mut x: DrivenRequests<S>,
    token: SampleToken,
) {
    let mut gs = [
        x.admit(request(&[5, 6, 7], 4)),
        x.admit(request(&[8, 9], 1)),
    ];
    let (refused, _) = x.x.ask(request(&[5; 97], 1));
    assert!(
        matches!(refused, Err(SubmitErrorWire::TooLarge { .. })),
        "it asks for more than there is"
    );
    x.send(&mut gs, &[(0, 3), (1, 2)]).expect("two prompts");
    assert_eq!(
        x.back().iter().map(|b| b.ended).collect::<Vec<_>>(),
        [None, Some(EndWire::Done)]
    );
    // Before the clients read, and after.
    for read in [false, true] {
        if read {
            assert_eq!(heard(&mut gs[0].stream), (vec![token(0, 0)], None));
            assert_eq!(
                heard(&mut gs[1].stream),
                (vec![token(0, 1)], Some(EndWire::Done))
            );
        }
        let (_before, seen) = (take_calls(), x.x.seen());
        gs.iter().for_each(|g| x.x.s.claim_for_stream(&g.stream));
        assert_eq!(x.x.seen(), seen, "a reader sees that it was asked");
        assert!(take_calls().is_empty(), "it asked a GPU");
    }
    x.x.s.shutdown(ServerEndReason::Stopped);
    x.x.s.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
}

/// **One session serves one after another**: a request to its end, one of the most rows, then two
/// among refused calls; and it closes. `begin` starts the sampler's steps at 0 again.
pub fn one_after_another<S: BatchExecutor + Shares>(
    mut x: DrivenRequests<S>,
    token: SampleToken,
    begin: fn(),
) {
    to_its_end(&mut x, token);
    begin();
    the_most_rows(&mut x, token);
    begin();
    refusals(x, token);
}

/// The host's copy kernel panics in the middle of a submission. The session is gone: every call
/// says that it was a panic, and none goes on. `panics` plants it.
pub fn a_panic<S: BatchExecutor + Shares>(mut x: DrivenRequests<S>, panics: &AtomicBool) {
    let mut gs = [x.admit(request(&[5, 6, 7], 4))];
    let sent = x.send(&mut gs, &[(0, 3)]).expect("a record");
    x.back();
    let plan = x.x.plan(1, 1);
    panics.store(true, Ordering::SeqCst);
    let got = catch_unwind(AssertUnwindSafe(|| x.go(plan, &[1])));
    assert!(
        !panics.swap(false, Ordering::SeqCst),
        "the copy kernel was asked"
    );
    let why = got.expect_err("the call panics");
    assert_eq!(
        why.downcast_ref::<&str>(),
        Some(&"planted"),
        "where it was planted"
    );

    let stopped = CallErrWire::Stopped(FaultWire::Panicked);
    assert_eq!(
        x.go(plan, &[1]),
        Err(BatchRefusedWire::Stopped(FaultWire::Panicked))
    );
    assert_eq!(
        x.x.s
            .wait_and_maybe_submit(&mut x.request_slots, None, false, &mut vec![])
            .err(),
        Some(stopped)
    );
    assert!(
        !x.grow(&mut gs[0]) && x.spare().is_none(),
        "nobody has a page any more"
    );
    let (g, s) = (&gs[0], &mut x.x.s);
    assert_eq!(s.broken(), Some(FaultWire::Panicked));
    assert_eq!(s.wait_for(sent).err(), Some(stopped));
    assert_eq!(s.drop_step(g.root).err(), Some(stopped));
    assert!(s.intake().is_none() && s.model_info().is_none() && s.shape().is_none());
    assert_eq!(
        s.admit_waiting(),
        AdmittedWire {
            requests: vec![],
            wake: vec![]
        }
    );
    assert!(!s.is_live(g.name) && !s.can_reserve(g.name));
    assert_eq!(s.try_wait_for(sent).err(), Some(stopped));
    assert_eq!(
        (
            s.request_of(g.root),
            s.input_token_count(g.root),
            s.max_places(g.root)
        ),
        (None, None, None)
    );
    assert_eq!(s.end_request(g.name, ServerEndReason::Cancelled), None);
    s.give_up();
    assert!(s.shutdown(ServerEndReason::Stopped).is_empty());
    assert_eq!(
        s.broken(),
        Some(FaultWire::Panicked),
        "nothing brings it back"
    );
    assert_eq!(x.x.s.close().err(), Some(FaultWire::Panicked));
}

/// **An abort begins while a step is taken in**: the client hears no token, the session has
/// stopped, and it closes. `plant` orders the abort, and `begun` takes the order back and says
/// whether it was met. `false`: it was not, so the step gave its token, and the session closed.
pub fn an_aborted_step<S: BatchExecutor>(
    mut x: DrivenRequests<S>,
    plant: impl FnOnce(),
    begun: impl FnOnce() -> bool,
) -> bool {
    let mut gs = [x.admit(request(&[5, 6, 7], 1))];
    x.send(&mut gs, &[(0, 3)]).expect("a record");
    plant();
    let mut js = vec![];
    let back =
        x.x.s
            .wait_and_maybe_submit(&mut x.request_slots, None, false, &mut vec![]);
    let got = back.and_then(|_| {
        x.x.s
            .deliver_completed_tokens(&mut x.request_slots, &mut js)
    });
    let met = begun();
    if met {
        assert!(got.is_err(), "the record was taken in after an abort");
        assert!(
            js.iter().all(|b| b.token_id.is_none()),
            "a token that was read after an abort: {js:?}"
        );
        assert!(
            x.x.s.broken().is_some(),
            "the session goes on after an abort"
        );
    } else {
        got.expect("no abort began");
        assert!(js[0].token_id.is_some(), "its token");
    }
    x.x.s.deliver_tokens(&mut vec![]);
    x.x.s.shutdown(ServerEndReason::Stopped);
    let (tokens, end) = heard(&mut gs[0].stream);
    let want = if met {
        (0, EndWire::Fault)
    } else {
        (1, EndWire::Done)
    };
    assert_eq!(
        (tokens.len(), end),
        (want.0, Some(want.1)),
        "what the client heard"
    );
    let _closed = x.x.s.close().expect("the GPUs come to rest");
    met
}

/// **Each call refuses what is wrong by its own reason, and no reader sees that it was asked.**
/// Then both requests go on as if nothing had been, the server gives the session up, and it closes.
/// A row names no step, no token and no page here, so nobody can name another request's.
pub fn refusals<S: BatchExecutor + Shares>(mut x: DrivenRequests<S>, token: SampleToken) {
    // The first request's next token fills its page of 16 cells.
    let prompt: Vec<u32> = (5..20).collect();
    let mut gs = [x.admit(request(&prompt, 4)), x.admit(request(&[8, 9], 4))];
    let (one, two) = (x.x.plan(1, 1), x.x.plan(2, 2));
    x.no_go(
        "a prompt's token without a page",
        engine(CallRefusalWire::NotStored),
        x.x.plan(1, 2),
        &[1, 0],
    );
    x.send(&mut gs, &[(0, 15), (1, 2)]).expect("the prompts");
    x.no_go("a second record", BatchRefusedWire::Busy, one, &[1, 0]);
    assert_eq!(x.back().len(), 2);

    x.no_go(
        "an entry too few",
        BatchRefusedWire::InvalidStepCounts,
        one,
        &[1],
    );
    x.no_go(
        "nobody runs",
        BatchRefusedWire::InvalidStepCounts,
        one,
        &[0, 0],
    );
    x.no_go(
        "two steps from one token",
        BatchRefusedWire::RequestCannotStep(0),
        x.x.plan(1, 2),
        &[2, 0],
    );
    S::set_output_capacity(&mut x.request_slots, gs[1].request_slot, 0);
    x.no_go(
        "a client without room",
        BatchRefusedWire::RequestCannotStep(1),
        two,
        &[1, 1],
    );
    S::set_output_capacity(&mut x.request_slots, gs[1].request_slot, u32::MAX);
    let (load, update) = (x.x.load, x.x.update);
    x.no_go(
        "no such plan",
        engine(CallRefusalWire::OutOfRange),
        u32::MAX,
        &[1, 0],
    );
    x.no_go(
        "the load plan",
        engine(CallRefusalWire::BadBinding),
        load,
        &[1, 0],
    );
    x.no_go(
        "a plan of the block table",
        engine(CallRefusalWire::BadBinding),
        update,
        &[1, 0],
    );

    let (root, spare) = (gs[0].root, x.spare());
    let other = StepIdWire {
        session: root.session + 1,
        ..root
    };
    x.x.refuses(
        "drop_step of another session",
        CallRefusalWire::OtherSession,
        |s| s.drop_step(other),
    );
    let old = StepIdWire {
        generation: root.generation + 1,
        ..root
    };
    x.x.refuses("drop_step of no step", CallRefusalWire::NotLive, |s| {
        s.drop_step(old)
    });
    assert_eq!(
        x.x.s.try_allocate_pages(
            &mut x.request_slots,
            gs[0].request_slot,
            &[StoreIdWire(0), StoreIdWire(1)],
            (1, 1)
        ),
        None,
        "a page of no store"
    );
    assert_eq!(
        x.x.s.try_allocate_pages(
            &mut x.request_slots,
            RequestSlot(u16::MAX),
            &[StoreIdWire(0)],
            (1, 1)
        ),
        None,
        "a page for no request slot"
    );
    assert_eq!(
        (x.spare(), x.x.s.free_page_count(StoreIdWire(1))),
        (spare, None)
    );

    // Both go on, and hear their own tokens.
    x.send(&mut gs, &[(0, 1), (1, 1)]).expect("the next record");
    x.back();
    for (r, g) in (0..).zip(&mut gs) {
        assert_eq!(heard(&mut g.stream), (vec![token(0, r), token(1, r)], None));
    }

    // The server gives the session up: every call says that it has stopped, and the streams end
    // with a fault.
    x.x.s.give_up();
    assert_eq!(x.x.s.broken(), Some(FaultWire::GivenUp));
    x.no_go(
        "a record behind the stop",
        BatchRefusedWire::Stopped(FaultWire::GivenUp),
        two,
        &[1, 1],
    );
    x.x.refuses("wait_for", CallRefusalWire::Faulted, |s| {
        s.wait_for(InvocationIdWire(0))
    });
    x.x.refuses("drop_step", CallRefusalWire::Faulted, |s| s.drop_step(root));
    assert!(x.x.s.shape().is_none());
    x.x.s.shutdown(ServerEndReason::Stopped);
    for g in &mut gs {
        assert_eq!(heard(&mut g.stream), (vec![], Some(EndWire::Fault)));
    }
    x.x.s.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
}

/// **An abort begins while two records are on their way**, each of a request of its own: in the
/// wait for the first one, or, if `second`, in that for the second, once the first one's token is
/// with its client. No client hears a token that was still to come, the session has stopped, and it
/// closes. `plant` orders the abort, and `begun` says whether it was met. `second` needs GPUs whose
/// records take time: else the second one comes back with the first.
pub fn an_aborted_step_of_two<S: BatchExecutor>(
    mut x: DrivenRequests<S>,
    token: SampleToken,
    second: bool,
    plant: impl FnOnce(),
    begun: impl FnOnce() -> bool,
) {
    let mut gs = [5, 8].map(|first| x.admit(request(&[first, 6, 7], 1)));
    let sent = [0, 1].map(|k| x.send(&mut gs, &[(k, 3)]).expect("a record"));
    let mut told = (vec![], Some(EndWire::Fault));
    if second {
        assert_eq!(x.back()[0].ended, Some(EndWire::Done));
        assert_eq!(
            sent.map(|s| x.x.s.try_wait_for(s)),
            [Ok(true), Ok(false)],
            "the first alone is home"
        );
        told = (vec![token(0, 0)], Some(EndWire::Done));
    }
    plant();
    let mut js = vec![];
    let got = x.request_results_out(&mut js);
    assert!(begun(), "the abort did not begin in that wait");
    assert!(
        got.is_err() && js.iter().all(|b| b.token_id.is_none()),
        "the record was taken in after an abort: {js:?}"
    );
    assert!(
        x.x.s.broken().is_some(),
        "the session goes on after an abort"
    );
    let mut later = vec![];
    let after = x.request_results_out(&mut later);
    assert!(
        after.is_err() && later.iter().all(|b| b.token_id.is_none()),
        "one behind it was taken in: {later:?}"
    );
    x.x.s.deliver_tokens(&mut vec![]);
    x.x.s.shutdown(ServerEndReason::Stopped);
    let heard = gs.each_mut().map(|g| heard(&mut g.stream));
    assert_eq!(
        heard,
        [told, (vec![], Some(EndWire::Fault))],
        "what the clients heard"
    );
    let _closed = x.x.s.close().expect("the GPUs come to rest after an abort");
}

/// **An abort begins where the server's scheduler waits for a record while the next one of the same
/// two requests is ready to go after it**; or, if `second`, in the wait for that next one, once it
/// went and the tokens of the first one are with their clients. No client hears a token that was
/// still to come, no record goes after an abort, the session has stopped, and it closes. For
/// request slots with one record on its way.
pub fn an_abort_with_the_next_one_ready<S: BatchExecutor>(
    mut x: DrivenRequests<S>,
    token: SampleToken,
    second: bool,
    plant: impl FnOnce(),
    begun: impl FnOnce() -> bool,
) {
    let mut gs = [5, 8].map(|first| x.admit(request(&[first, 6, 7], 3)));
    x.send(&mut gs, &[(0, 3), (1, 3)]).expect("a record");
    let next = x.x.plan(2, 2);
    let mut plant = Some(plant);
    let mut goes =
        |x: &mut DrivenRequests<S>, js: &mut Vec<BatchedRequestResultWire>, abort: bool| {
            if abort {
                plant.take().expect("one abort")();
            }
            let went = x.x.s.wait_and_maybe_submit(
                &mut x.request_slots,
                Some((next, &[1, 1])),
                false,
                &mut vec![],
            )?;
            x.x.s.deliver_completed_tokens(&mut x.request_slots, js)?;
            Ok::<_, CallErrWire>(went)
        };
    let (mut js, mut told) = (vec![], [vec![], vec![]]);
    if second {
        let went = goes(&mut x, &mut js, false).expect("the first record comes back");
        assert!(
            matches!(went, FollowingSubmission::Attempted(Ok(_), _)),
            "the next one goes after the wait: {went:?}"
        );
        assert!(
            x.x.s.deliver_tokens(&mut vec![]),
            "no client has its list just now"
        );
        told = [vec![token(0, 0)], vec![token(0, 1)]];
        assert_eq!(
            gs.each_mut().map(|g| heard(&mut g.stream)),
            told.clone().map(|w| (w, None)),
            "the first tokens"
        );
        told.iter_mut().for_each(Vec::clear);
        js.clear();
    }
    let got = goes(&mut x, &mut js, true);
    assert!(begun(), "the abort did not begin in that wait");
    assert!(
        got.is_err() && js.iter().all(|b| b.token_id.is_none()),
        "a record was taken in after an abort: {got:?}, {js:?}"
    );
    assert!(
        x.x.s.broken().is_some(),
        "the session goes on after an abort"
    );
    let later = goes_no_more(&mut x, next);
    assert!(later, "a record goes behind an abort");
    x.x.s.deliver_tokens(&mut vec![]);
    x.x.s.shutdown(ServerEndReason::Stopped);
    let ends = gs.each_mut().map(|g| heard(&mut g.stream));
    assert_eq!(
        ends,
        told.map(|w| (w, Some(EndWire::Fault))),
        "what the clients heard"
    );
    let _closed = x.x.s.close().expect("the GPUs come to rest after an abort");
}

/// Neither way to send a record sends one.
fn goes_no_more<S: BatchExecutor>(x: &mut DrivenRequests<S>, plan: u32) -> bool {
    let alone = x.go(plan, &[1, 1]).is_err();
    let after = x.x.s.wait_and_maybe_submit(
        &mut x.request_slots,
        Some((plan, &[1, 1])),
        false,
        &mut vec![],
    );
    alone && !matches!(after, Ok(FollowingSubmission::Attempted(Ok(_), _)))
}
