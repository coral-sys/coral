//! Draft pass inputs, target verification, and output equivalence with ordinary decoding.
use crate::fake::{Asked, Fake, SentRequest, INPUT, PAGE};
use crate::batch_scheduler_tests::{ask, knobs, nth, whole, Run};
use crate::{
    Drafter, DraftOutput, Scheduler, DraftBatch, DraftRequest, BatchScheduler, TextDraftsPerStep,
};
use coral_server_scheduling_policy::{Knobs, SchedulingPolicy, WindowPoolSizing, Window};
use coral_runtime_executor::Executor;
use coral_runtime_requests::{
    EndWire, InvocationIdWire, IntKind, PassRunWire, PassWire, PassValue, PlanLimits,
    ServerEndReason, CallRefusalWire as Why, BEHIND_A_PAGE, BatchIndex,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// How many steps the decode rule verifies at once.
const WIDTH: u32 = 4;
/// The most positions of a request.
const PLACES: u32 = 240;
/// The plan of the draft passes.
const PASSES: u32 = 9;

/// Proposes tokens starting at `n`. The fake target emits 0, 1, 2, and so on.
type DraftRule = fn(n: u32) -> Vec<u32>;

/// Each rule with how many of its draft tokens are accepted in a step.
const DRAFT_CASES: [(&str, DraftRule, u32); 7] = [
    ("nothing", |_| vec![], 0),
    ("all right", RIGHT, 3),
    ("the first is wrong", |n| vec![n + 9, n + 1, n + 2], 0),
    ("the second is wrong", |n| vec![n, n + 9, n + 2], 1),
    ("the last is wrong", |n| vec![n, n + 1, n + 9], 2),
    ("more than the rule judges", |n| (n..n + 9).collect(), 3),
    ("one, right", |n| vec![n], 1),
];

const RIGHT: DraftRule = |n| vec![n, n + 1, n + 2];

/// Requests of every kind, more than there are request slots.
fn mixed() -> [Asked; 8] {
    [
        ask(50, 20),
        ask(9, 80),
        ask(100, 7),
        ask(33, 33),
        ask(1, 50),
        ask(120, 100),
        ask(64, 1),
        ask(5, 2),
    ]
}

/// Proposes `draft_rule(n)` after token `n - 1`, using one contiguous pass buffer for all requests.
struct TestDrafter {
    session: Fake,
    draft_rule: DraftRule,
    /// How many positions past a request's last step a pass writes for it.
    past: u32,
    /// The batches that it was asked to draft for.
    batches: Mutex<Vec<DraftBatch>>,
    /// If set, no number that it computes is finite.
    broken: AtomicBool,
    /// If set, the client of the first request leaves while the next pass that proposes draft
    /// tokens runs.
    leaves: AtomicBool,
    /// Its network makes a position from the token after it too ([`Drafter::needs_next_token`]).
    needs_next: AtomicBool,
    /// It drafts from such a place all the same ([`Drafter::drafts_behind_a_page`]).
    behind_a_page: AtomicBool,
    made: Mutex<PassWire>,
}

impl TestDrafter {
    fn batches(&self) -> MutexGuard<'_, Vec<DraftBatch>> {
        self.batches.lock().expect("no panic held it")
    }
}

fn no_pass() -> PassWire {
    PassWire {
        plan: PASSES,
        behind: InvocationIdWire(0),
        params: Vec::new(),
        runs: Vec::new(),
        stages: Vec::new(),
    }
}

impl Drafter for TestDrafter {
    fn prepare_draft_pass(
        &self,
        plan: u32,
        batch: &DraftBatch,
    ) -> Result<Option<MutexGuard<'_, PassWire>>, String> {
        assert_ne!(plan, PASSES);
        let mut w = self.session.lock();
        if batch.requests.iter().any(|r| r.resume_step.is_some())
            && self.leaves.swap(false, Ordering::SeqCst)
        {
            w.leaves_in_pass = Some(nth(0));
        }
        for request in &batch.requests {
            // The pages that this batch listed reach to the last position that the pass writes for
            // the request.
            let room = w.rooms[&request.batch_index];
            assert!(
                request
                    .resume_step
                    .is_none_or(|f| request.first + f + 1 + self.past <= room),
                "{room} places for {request:?}"
            );
        }
        drop(w);
        self.batches().push(batch.clone());
        let words = batch
            .requests
            .iter()
            .flat_map(|r| r.step_inputs.iter().copied())
            .collect();
        let runs = vec![PassRunWire {
            buffer: 0,
            kind: IntKind::I64,
            words,
        }];
        let mut made = self.made.lock().expect("no panic held it");
        *made = PassWire {
            behind: batch.invocation,
            runs,
            ..no_pass()
        };
        Ok(Some(made))
    }

    fn read_draft_outputs(
        &self,
        _: u32,
        batch: &DraftBatch,
        left: &[u8],
        each: &mut dyn FnMut(BatchIndex, DraftOutput),
    ) {
        let has_invalid_output = self.broken.load(Ordering::SeqCst);
        let told: Vec<i64> = left
            .chunks_exact(8)
            .map(|w| i64::from_le_bytes(w.try_into().expect("8 bytes")))
            .collect();
        let mut start = 0;
        for (i, request) in batch.requests.iter().enumerate() {
            let next = |from: u32| {
                let told = told[start + from as usize];
                let token = match request.resume_token {
                    PassValue::Number(token) if self.behind_a_page.load(Ordering::SeqCst) => token,
                    _ => told,
                };
                u32::try_from(token + 1).expect("a word")
            };
            // A request with non-finite output reports tokens too. The scheduler must not submit
            // them.
            let draft_tokens = request
                .resume_step
                .map(|from| (self.draft_rule)(next(from)));
            each(
                BatchIndex(i as u32),
                DraftOutput {
                    token_ids: draft_tokens.unwrap_or_default(),
                    has_invalid_output: has_invalid_output && request.resume_step.is_some(),
                },
            );
            start += request.step_inputs.len();
        }
    }

    fn past(&self, _: u32) -> u32 {
        self.past
    }

    fn needs_next_token(&self) -> bool {
        self.needs_next.load(Ordering::SeqCst)
    }

    fn drafts_behind_a_page(&self) -> bool {
        !self.needs_next_token() || self.behind_a_page.load(Ordering::SeqCst)
    }
}

/// Plans of one request, of four with a step each, and of four with 32 steps, with the most draft
/// tokens that each takes for one request.
fn plans(draft_tokens: [u64; 3]) -> Vec<Option<PlanLimits>> {
    let of = |requests, steps, draft_tokens| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: requests != steps,
            max_proposed_tokens: draft_tokens,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let [one, each, wide] = draft_tokens;
    vec![None, of(1, 1, one), of(4, 4, each), of(4, 32, wide)]
}

/// As many draft tokens as the decode rule verifies, in every plan.
const ALL: [u64; 3] = [WIDTH as u64 - 1; 3];

/// One plan for prompts, which takes no draft tokens, and one for draft tokens, which takes no
/// prompts.
fn apart() -> Vec<Option<PlanLimits>> {
    let of = |steps, draft_tokens, prompts| {
        Some(PlanLimits {
            max_requests: 4,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: draft_tokens,
            takes_prompts: prompts,
            takes_answers: true,
        })
    };
    vec![None, of(32, 0, true), of(16, 3, false)]
}

fn width(pages: u32) -> Knobs {
    Knobs {
        places: PLACES,
        steps_per_batch: WIDTH,
        ..knobs(pages)
    }
}

/// The plans of [`apart`], and one that takes prompts beside draft tokens.
fn beside() -> Vec<Option<PlanLimits>> {
    let mixed = PlanLimits {
        max_requests: 4,
        max_steps: 32,
        takes_silent_steps: true,
        max_proposed_tokens: 3,
        takes_prompts: true,
        takes_answers: true,
    };
    apart().into_iter().chain([Some(mixed)]).collect()
}

/// Runs `asked`, with `draft_rule` proposing after each target batch. The session accepts only what
/// `plans` allow.
fn run_by(
    plans: Vec<Option<PlanLimits>>,
    k: Knobs,
    draft_rule: DraftRule,
    asked: &[Asked],
) -> (Run, Arc<TestDrafter>) {
    run_with(plans, k, draft_rule, asked, [false; 2])
}

/// The same, with passes that write `past` positions past a request's last step.
fn run_past(
    plans: Vec<Option<PlanLimits>>,
    k: Knobs,
    (draft_rule, past): (DraftRule, u32),
    asked: &[Asked],
) -> (Run, Arc<TestDrafter>) {
    run_so(plans, k, (draft_rule, past), asked, [false; 2])
}

/// The same, for a model that keeps recurrent states or not: first what the session does, then what
/// the scheduler is told.
fn run_with(
    plans: Vec<Option<PlanLimits>>,
    k: Knobs,
    draft_rule: DraftRule,
    asked: &[Asked],
    states: [bool; 2],
) -> (Run, Arc<TestDrafter>) {
    run_so(plans, k, (draft_rule, WIDTH - 2), asked, states)
}

/// Sets both `past` and `states`.
fn run_so(
    plans: Vec<Option<PlanLimits>>,
    k: Knobs,
    (draft_rule, past): (DraftRule, u32),
    asked: &[Asked],
    [does, told]: [bool; 2],
) -> (Run, Arc<TestDrafter>) {
    let mixed = |p: &Option<PlanLimits>| {
        does && p.is_some_and(|p| p.takes_prompts && p.max_proposed_tokens > 0)
    };
    let pieces = (0u32..)
        .zip(&plans)
        .filter(|(_, p)| mixed(p))
        .map(|(i, _)| i)
        .collect();
    let (most, no_prompts) = {
        let of = |f: fn(&PlanLimits) -> u64| {
            plans
                .iter()
                .map(|p| p.as_ref().map_or(0, f))
                .collect::<Vec<_>>()
        };
        let prompts = of(|p| p.takes_prompts.into());
        (
            of(|p| p.max_proposed_tokens),
            (1u32..)
                .zip(&prompts[1..])
                .filter(|(_, p)| **p == 0)
                .map(|(i, _)| i)
                .collect(),
        )
    };
    let run = Run::with(plans, k, asked);
    let by = Arc::new(TestDrafter {
        session: run.s.clone(),
        draft_rule,
        past,
        batches: Mutex::default(),
        broken: AtomicBool::new(false),
        leaves: AtomicBool::new(false),
        needs_next: AtomicBool::new(false),
        behind_a_page: AtomicBool::new(false),
        made: Mutex::new(no_pass()),
    });
    {
        let mut w = run.s.lock();
        (w.limit, w.past, w.drafts) = (Some(k.places.into()), WIDTH - 1, true);
        (w.max_draft_tokens, w.no_prompts, w.pieces) = (most, no_prompts, pieces);
    }
    let t = run
        .t
        .drafting(Arc::<TestDrafter>::clone(&by), told)
        .expect("a rule that verifies draft tokens");
    (Run { t, ..run }, by)
}

/// Runs `asked` with room for all, and with plans that take every draft token.
fn run(draft_rule: DraftRule, asked: &[Asked]) -> (Run, Arc<TestDrafter>) {
    run_by(plans(ALL), width(PLACES), draft_rule, asked)
}

/// The line of the server's counters.
fn counts(run: &Run) -> String {
    crate::counts::line(
        &Scheduler::<Fake>::counts(&run.t).expect("it counts").list(),
        "",
    )
}

/// Whether the counters have the entry `name`, given as `name=value`.
fn counted(run: &Run, name: &str) -> bool {
    counts(run).split(' ').any(|c| c == name)
}

/// How many draft tokens were submitted and accepted, as the session counted them. The scheduler's
/// counts are no higher: they leave out each request's last batch.
fn draft_token_counts(run: &Run) -> (u32, u32) {
    let (of, went) = (run.s.lock().draft_counts, run.t.went());
    assert!(
        went.submitted_drafts <= of.0.into() && went.accepted_drafts <= of.1.into(),
        "{went:?}, and the session took {of:?}"
    );
    of
}

/// The batches that were not draft passes.
fn batches(run: &Run) -> u64 {
    let w = run.s.lock();
    w.batches() - w.passes.len() as u64
}

/// Each request got its tokens in order and its end. No batch was refused or retried.
fn got_all(run: &Run, asked: &[Asked], what: &str) {
    for (i, a) in (0..).zip(asked) {
        assert_eq!(
            run.s.read(nth(i)),
            whole(a.outputs),
            "{what}: request {i}, {a:?}"
        );
    }
    let w = run.s.lock();
    assert_eq!((w.refusals, w.whys.as_slice()), (0, &[][..]), "{what}");
    drop(w);
    assert_eq!((run.unserved(), run.t.went().undelivered), (0, 0), "{what}");
    assert!(
        counted(run, "batches_retried_without_drafts=0"),
        "{what}: {}",
        counts(run)
    );
}

/// Each accepted draft token saves one target launch. The final target batch does not launch a
/// draft pass. The test covers both split and unsplit prefill.
#[test]
fn accepted_drafts_reduce_target_launches() {
    for (tokens, input) in [(8, 1), (9, 2)] {
        for (what, draft_rule, stay) in DRAFT_CASES {
            let asked = [ask(tokens, 41)];
            let (mut run, by) = run(draft_rule, &asked);
            run.finish();
            got_all(&run, &asked, what);
            let sent = input + 40u64.div_ceil(u64::from(stay) + 1);
            assert_eq!(
                (batches(&run), by.batches().len() as u64),
                (sent, sent - 1),
                "{what}"
            );
            assert_eq!(run.s.lock().passes.len(), by.batches().len(), "{what}");
            // The accepted count equals the number of launches saved. The last batch gets only as
            // many draft tokens as its request has steps left.
            let (took, right) = draft_token_counts(&run);
            assert_eq!(
                (took > 0, u64::from(right)),
                (what != "nothing", 40 + input - sent),
                "{what}"
            );
        }
    }
}

/// **Whatever is proposed, each client gets its own tokens, and the draft pass gets the right
/// inputs**: after each step of a prompt the next token of that prompt, after a kept step its
/// output, also for a request that is over by its length, and 0 after the others. There are more
/// requests than request slots, and everything is freed.
#[test]
fn rejected_drafts_preserve_target_output() {
    let asked = mixed();
    for (what, draft_rule, _) in DRAFT_CASES {
        let (mut run, by) = run(draft_rule, &asked);
        run.finish();
        got_all(&run, &asked, what);
        let (w, batches) = (run.s.lock(), by.batches());
        assert_eq!(batches.len(), w.passes.len(), "{what}");
        let (mut pieces, mut without, mut last) = (0, 0, 0);
        for (batch, told) in batches.iter().zip(&w.passes) {
            let mut told = told.iter().copied();
            for r in &batch.requests {
                let mine: Vec<i64> = told.by_ref().take(r.step_inputs.len()).collect();
                match r.resume_step {
                    Some(from) => assert_emitted_matches(r, from, &mine, what),
                    None if mine.iter().all(|w| *w >= INPUT) => {
                        let first = INPUT + i64::from(r.first) + 1;
                        assert!(
                            mine.iter().copied().eq((first..).take(mine.len())),
                            "{what}: {r:?}, {mine:?}"
                        );
                        pieces += 1;
                    }
                    None => {
                        let kept = mine.iter().rposition(|w| *w != 0).unwrap_or(0) as u32;
                        assert_emitted_matches(r, kept, &mine, what);
                        (without, last) = (without + 1, last + u32::from(mine[kept as usize] != 0));
                    }
                }
            }
        }
        assert!(
            pieces > 20,
            "{what}: {pieces} pieces of a prompt that goes on"
        );
        assert!(
            without > 0 && last > 0,
            "{what}: {last} of {without} requests that are over have their last tokens"
        );
    }
}

/// Checks the draft-pass inputs `mine` of a request that resumes from step `from`.
fn assert_emitted_matches(r: &DraftRequest, from: u32, mine: &[i64], what: &str) {
    let (stay, others) = mine.split_at(from as usize + 1);
    // Output 0 follows the prompt's last token.
    let next = |w: i64| [w + 1, 0].into_iter().take(if w >= INPUT { 2 } else { 1 });
    assert!(
        stay.windows(2).all(|w| next(w[0]).any(|n| n == w[1])),
        "{what}: {r:?}, {mine:?}"
    );
    assert!(others.iter().all(|w| *w == 0), "{what}: {r:?}, {mine:?}");
}

/// **The last position of a page is written without the token after it**, in a prompt and in an
/// answer: that token is in the next page, and a request that reuses this page need not have it. A
/// batch whose last token would be at such a position asks for no draft tokens if that position
/// would propose them. If the network makes them from the real token instead, it is asked, it is
/// told that one, and all its draft tokens are right. Every client gets its own tokens in each
/// case. A network that does not use the next token gets it at every position, and proposes there
/// too.
#[test]
fn a_position_at_a_pages_last_place_has_no_token_behind_it() {
    let asked = mixed();
    let mut went = vec![];
    for (needs_next, behind_a_page) in [(true, false), (true, true), (false, false)] {
        let (mut run, by) = run(RIGHT, &asked);
        by.needs_next.store(needs_next, Ordering::SeqCst);
        by.behind_a_page.store(behind_a_page, Ordering::SeqCst);
        run.finish();
        got_all(&run, &asked, "a page's last place");
        let (mut ends, mut asks_there, mut asks, mut led_there) = (0, 0, 0, 0);
        for r in by.batches().iter().flat_map(|b| &b.requests) {
            let last_place = |j: u32| (r.first + j + 1).is_multiple_of(PAGE);
            for (j, w) in (0..).zip(&r.step_inputs) {
                match w {
                    // A prompt position gets its own next token, except at a page's end.
                    PassValue::Input { token_index, .. } => {
                        assert!(!(needs_next && last_place(j)), "{r:?}");
                        assert_eq!(*token_index, r.first + j + 1, "{r:?}");
                    }
                    w if needs_next && last_place(j) => {
                        assert_eq!(*w, PassValue::Number(BEHIND_A_PAGE), "{r:?}")
                    }
                    _ => {}
                }
                ends += u32::from(last_place(j));
            }
            // Every draft token stands here, so the last row of an answer's round is the one that
            // it goes on from. Of a request that ended all words are 0, also of a prompt.
            let goes_on = r
                .step_inputs
                .first()
                .is_some_and(|w| *w != PassValue::Number(0));
            let answers = goes_on
                && r.step_inputs
                    .iter()
                    .all(|w| matches!(w, PassValue::Number(_)))
                && r.step_inputs.len() > 1;
            led_there += u32::from(answers && last_place(r.step_inputs.len() as u32 - 1));
            let told = r.resume_step.map(|f| r.step_inputs[f as usize]);
            if !r.resume_step.is_some_and(last_place) {
                assert_eq!(
                    r.resume_token,
                    told.unwrap_or(PassValue::Number(0)),
                    "{r:?}"
                );
            }
            asks += u32::from(r.resume_step.is_some());
            asks_there += u32::from(r.resume_step.is_some_and(last_place));
        }
        assert!(
            ends > 40 && asks > 40,
            "{ends} positions at a page's end, {asks} rounds with draft tokens"
        );
        assert_eq!(
            asks_there > 0,
            !needs_next || behind_a_page,
            "{asks_there} rounds whose last token stands at a page's end"
        );
        assert_eq!(
            led_there > 0,
            !needs_next || behind_a_page,
            "{led_there} rounds whose draft tokens led there"
        );
        let (sent, right) = draft_token_counts(&run);
        assert_eq!(sent, right, "each is made from the token that is there");
        went.push(batches(&run));
    }
    let [without, from_the_real_token, always] = went[..] else {
        panic!("three networks")
    };
    assert!(
        from_the_real_token < without && from_the_real_token == always,
        "{went:?} batches"
    );
}

/// **A request has the pages for its draft tokens before the target batch is launched**, wherever
/// it is in a page, so every pass proposes draft tokens except those for its last tokens. This also
/// holds right after the prompt, wherever that ends in its page: the prompt's pages include those
/// positions.
#[test]
fn draft_kv_pages_are_reserved_before_the_target_launch() {
    for tokens in 5..5 + 2 * PAGE {
        let asked = [ask(tokens, 41)];
        let (mut run, by) = run(|n| vec![n, n + 9, n + 2], &asked);
        run.finish();
        got_all(&run, &asked, "pages");
        for batch in &*by.batches() {
            let r = &batch.requests[0];
            let end = r.first + r.step_inputs.len() as u32;
            assert!(
                r.resume_step.is_some() || end < tokens || end + WIDTH >= tokens + 40,
                "a prompt of {tokens} tokens: {r:?}"
            );
        }
    }
}

/// **A pass that writes more positions past a request's last step has the pages for them too**,
/// such as one with a position for each draft token: wherever the request is in a page, it asks for
/// draft tokens and its positions fit.
#[test]
fn a_pass_that_writes_further_has_its_pages_too() {
    for (past, tokens) in [WIDTH - 1, WIDTH]
        .into_iter()
        .flat_map(|past| (5..5 + 2 * PAGE).map(move |tokens| (past, tokens)))
    {
        let asked = [ask(tokens, 41)];
        let draft_rule: DraftRule = |n| vec![n, n + 9, n + 2];
        let (mut run, by) = run_past(plans(ALL), width(PLACES), (draft_rule, past), &asked);
        run.finish();
        got_all(&run, &asked, "pages");
        for batch in &*by.batches() {
            let r = &batch.requests[0];
            let end = r.first + r.step_inputs.len() as u32;
            let last = end + past + 2 >= tokens + 40;
            assert!(
                r.resume_step.is_some() || end < tokens || last,
                "{past} places behind a prompt of {tokens} tokens: {r:?}"
            );
        }
    }
}

/// **With no page to spare, a request continues without draft tokens**: the pool has only the pages
/// of the longest request, so no request waits for a page that only draft tokens need.
#[test]
fn a_full_pool_keeps_nobody_from_going_on() {
    let asked = [ask(30, 31), ask(30, 31), ask(7, 54)];
    for (what, draft_rule, _) in DRAFT_CASES {
        let (mut run, _) = run_by(
            plans(ALL),
            Knobs {
                places: 60,
                ..width(60 / PAGE)
            },
            draft_rule,
            &asked,
        );
        run.s.lock().past = 0;
        run.finish();
        got_all(&run, &asked, what);
    }
}

/// **A request that was preempted has its draft passes in its next run too.** The tokens that it
/// had emitted then go in with its prompt, and a pass gets each of them as a number. The session
/// knows only the original prompt, so a pass that asked it for a later token would be refused.
#[test]
fn a_request_that_was_set_aside_has_its_passes_again() {
    const PROMPT: u32 = 30;
    let asked = [ask(PROMPT, 90), ask(PROMPT, 90), ask(PROMPT, 90)];
    let (mut preemptions, mut told) = (0, 0);
    // Room for the longest request, and for some pages of the others.
    for more in 1..8 {
        let k = Knobs {
            places: 128,
            ..width(128 / PAGE + more)
        };
        let (mut run, by) = run_by(plans(ALL), k, RIGHT, &asked);
        run.finish();
        let what = format!("{more} pages more");
        got_all(&run, &asked, &what);
        assert!(
            counted(&run, "passes_refused=0"),
            "{what}: {}",
            counts(&run)
        );
        preemptions += run.t.went().preemptions;
        for request in by.batches().iter().flat_map(|b| &b.requests) {
            // A request that is over gets 0 after each step.
            if request
                .step_inputs
                .iter()
                .all(|w| matches!(w, PassValue::Number(0)))
                && request.resume_step.is_none()
            {
                continue;
            }
            // The fake target emits 0, 1, 2 and so on after a prompt.
            for (place, word) in (request.first + 1..).zip(&request.step_inputs) {
                let right = match word {
                    PassValue::Number(n) => *n == i64::from(place) - i64::from(PROMPT),
                    _ => place < PROMPT,
                };
                assert!(right, "{what}: at place {place}: {request:?}");
            }
            // Past the prompt and without a step to resume from: these are tokens of the run
            // before.
            told += u32::from(request.first >= PROMPT && request.resume_step.is_none());
        }
    }
    assert!(
        preemptions > 0 && told > 0,
        "{preemptions} were set aside, and {told} requests had tokens of the run before"
    );
}

/// A drafter whose passes do not fit their plan's buffer.
struct NoRoom;

impl Drafter for NoRoom {
    fn prepare_draft_pass(
        &self,
        _: u32,
        _: &DraftBatch,
    ) -> Result<Option<MutexGuard<'_, PassWire>>, String> {
        Err("no room".into())
    }

    fn read_draft_outputs(
        &self,
        _: u32,
        _: &DraftBatch,
        _: &[u8],
        _: &mut dyn FnMut(BatchIndex, DraftOutput),
    ) {
        unreachable!("no pass went")
    }
}

/// A drafter that has no pass for any batch.
struct ForNobody;

impl Drafter for ForNobody {
    fn prepare_draft_pass(
        &self,
        _: u32,
        _: &DraftBatch,
    ) -> Result<Option<MutexGuard<'_, PassWire>>, String> {
        Ok(None)
    }

    fn read_draft_outputs(
        &self,
        _: u32,
        _: &DraftBatch,
        _: &[u8],
        _: &mut dyn FnMut(BatchIndex, DraftOutput),
    ) {
        unreachable!("no pass went")
    }
}

/// **If no request of a batch has room for a draft token, there is no pass, and that is not a
/// refusal**: it has a count of its own, and each client gets its tokens.
#[test]
fn a_batch_without_room_for_draft_tokens_is_no_refusal() {
    let asked = [ask(9, 41), ask(20, 12)];
    let (mut run, _) = run(RIGHT, &asked);
    run.t = run
        .t
        .drafting(Arc::new(ForNobody), false)
        .expect("a rule that verifies draft tokens");
    run.finish();
    got_all(&run, &asked, "nobody");
    let line = counts(&run);
    let has = |said: &str| line.split(' ').any(|c| c == said);
    assert!(
        has("passes_refused=0") && has("passes_sent=0") && !has("passes_for_nobody=0"),
        "{line}"
    );
}

/// **A pass that fails costs no token of an answer, and is counted with its reason**: the session
/// refuses it, or has no plan for it, or it does not fit. Without the count, a server that lost its
/// draft tokens would be slow and not say why.
#[test]
fn refused_draft_pass_falls_back_to_target_decode() {
    let asked = [ask(9, 41), ask(20, 12)];
    for why in ["NotLive", "OutOfRange", "no room"] {
        let (mut run, _) = run(RIGHT, &asked);
        match why {
            "NotLive" => run.s.lock().no_pass = Some(Why::NotLive),
            "OutOfRange" => run.s.lock().drafts = false,
            _ => {
                run.t = run
                    .t
                    .drafting(Arc::new(NoRoom), false)
                    .expect("a rule that verifies draft tokens")
            }
        }
        run.finish();
        got_all(&run, &asked, why);
        assert_eq!(
            (draft_token_counts(&run), run.s.lock().passes.len()),
            ((0, 0), 0),
            "{why}"
        );
        let line = counts(&run);
        assert!(
            line.contains(&format!("passes_refused[{why}]")) && line.contains("passes_sent=0"),
            "{line}"
        );
    }
}

/// **The scheduler waits for the pass itself**, not only for a copy that was submitted before it
/// and still runs: the server goes on, and every draft token counts.
#[test]
fn a_copy_that_outlasts_its_step_ends_nobody() {
    let asked = [ask(9, 41), ask(20, 12)];
    let taken = [0, 1, 9].map(|copies| {
        let (mut run, by) = run(RIGHT, &asked);
        run.s.lock().copies_before_a_pass = copies;
        run.finish();
        got_all(&run, &asked, "copies before a pass");
        assert_eq!(run.s.lock().passes.len(), by.batches().len(), "{copies}");
        draft_token_counts(&run)
    });
    assert!(
        taken[0].1 > 0 && taken.iter().all(|t| *t == taken[0]),
        "{taken:?}"
    );
}

/// **One refused pass costs every request of its batch its later recurrent states**, if the model
/// has any, and no token. A later request with the same text then runs it again, so the counters
/// say how many requests are affected.
#[test]
fn one_refused_pass_ends_the_states_of_all_its_requests() {
    let asked = [ask(9, 41), ask(20, 12)];
    for (states, ended) in [(true, 2), (false, 0)] {
        let (mut run, _) = run_with(beside(), width(PLACES), RIGHT, &asked, [states; 2]);
        run.s.lock().no_pass = Some(Why::NotLive);
        let refused = (0..50).any(|_| {
            run.schedule();
            counted(&run, "passes_refused[NotLive]=1")
        });
        assert!(refused, "{}", counts(&run));
        run.s.lock().no_pass = None;
        run.finish();
        got_all(&run, &asked, "one refused pass");
        let line = counts(&run);
        assert!(
            line.contains("passes_refused[NotLive]=1 ") && !line.contains("passes_sent=0 "),
            "{line}"
        );
        assert!(
            counted(
                &run,
                &format!("requests_stopped_caching_states_without_draft_pass={ended}")
            ),
            "states {states}: {line}"
        );
    }
}

/// Non-finite draft output is discarded, and counted for each affected request.
#[test]
fn invalid_draft_output_falls_back_to_target_decode() {
    let asked = [ask(9, 41), ask(20, 12)];
    let (mut run, by) = run(RIGHT, &asked);
    by.broken.store(true, Ordering::SeqCst);
    run.finish();
    got_all(&run, &asked, "broken");
    let asking = by
        .batches()
        .iter()
        .flat_map(|r| &r.requests)
        .filter(|r| r.resume_step.is_some())
        .count();
    assert!(
        asking > 40 && counted(&run, &format!("invalid_draft_rows={asking}")),
        "{asking}: {}",
        counts(&run)
    );
    assert_eq!(draft_token_counts(&run), (0, 0));
}

/// **A client may leave while a draft pass runs, or while a target batch runs that verifies its
/// draft tokens**: the other client gets all its tokens, no batch is refused, and all pages are
/// freed.
#[test]
fn client_can_disconnect_during_drafting_or_verification() {
    // How many clients left while a pass ran, and while a batch ran that verified draft tokens of
    // theirs.
    let mut left = [0; 2];
    for (pass, iterations) in [true, false]
        .into_iter()
        .flat_map(|pass| (1..30).map(move |iterations| (pass, iterations)))
    {
        let case = format!("behind {iterations} iterations, in a pass: {pass}");
        let (mut run, by) = run(|n| vec![n, n + 1, n + 9], &[ask(9, 41), ask(20, 30)]);
        for _ in 0..iterations {
            run.schedule();
        }
        let mut w = run.s.lock();
        // The last batch is on its way, and the next iteration waits for it.
        let of_first = |b: &Vec<SentRequest>| {
            b.iter()
                .any(|r| r.request == nth(0) && !r.prefill && r.tokens > 1)
        };
        let verifies = !pass && w.sent_batches.last().is_some_and(of_first);
        match pass {
            true => by.leaves.store(true, Ordering::SeqCst),
            false => w.leaves_in_wait = Some(nth(0)),
        }
        drop(w);
        run.finish();
        let in_pass =
            pass && !by.leaves.load(Ordering::SeqCst) && run.s.lock().leaves_in_pass.is_none();
        assert_eq!(run.s.read(nth(1)), whole(30), "{case}");
        let (tokens, end) = run.s.read(nth(0));
        assert!(
            tokens.iter().copied().eq(0..tokens.len() as u32),
            "{case}: {tokens:?}"
        );
        assert!(
            end == Some(if tokens.len() == 41 {
                EndWire::Done
            } else {
                EndWire::Cancelled
            }),
            "{case}: {end:?}"
        );
        assert_eq!((run.refusals(), run.unserved()), (0, 0), "{case}");
        let cancelled = end == Some(EndWire::Cancelled);
        left[0] += u32::from(cancelled && in_pass);
        left[1] += u32::from(cancelled && verifies);
    }
    assert!(
        left.iter().all(|n| *n >= 10),
        "{left:?} left while a pass ran, and while draft tokens were verified"
    );
}

/// Imaginary acceptance rates, high enough that some draft tokens are tried.
const PRIOR: coral_server_scheduling_policy::AcceptancePrior =
    coral_server_scheduling_policy::AcceptancePrior {
        drafter: &[],
        rates: [[0.7; 5]; 9],
        submitted: 50.0,
    };

/// **Draft tokens can come from a request's own text, without a pass**: each client gets its
/// tokens, and most draft tokens are accepted. The fake prompt counts up in the same way as the
/// answer, so a lookup finds the right next tokens until the prompt ends, and then wrong ones or
/// none.
#[test]
fn drafts_come_from_the_text_of_a_request() {
    use TextDraftsPerStep::{ByWorth, Fixed};
    let asked = mixed();
    for how in [
        Fixed(3, 1),
        Fixed(1, 1),
        Fixed(3, 3),
        Fixed(0, 1),
        ByWorth(3, &PRIOR),
    ] {
        let (mut run, by) = run(RIGHT, &asked);
        let most = match how {
            Fixed(most, _) | ByWorth(most, _) => most,
        };
        // Each look at the clock is a millisecond later, so a step with draft tokens takes no
        // longer than one without.
        let now = std::sync::atomic::AtomicU64::new(0);
        let clock = move || Duration::from_millis(now.fetch_add(1, Ordering::Relaxed));
        run.t = run
            .t
            .drafting_from_text(how, false, clock)
            .expect("a rule that verifies draft tokens");
        run.finish();
        got_all(&run, &asked, "from the text");
        let (submitted, accepted) = draft_token_counts(&run);
        assert_eq!(
            (by.batches().len(), run.s.lock().passes.len()),
            (0, 0),
            "no pass runs"
        );
        assert_eq!(submitted > 0, most > 0, "{how:?}");
        assert!(
            most == 0 || accepted * 10 >= submitted * 8 && accepted > 30,
            "{accepted} of {submitted}"
        );
        let line = counts(&run);
        assert!(
            line.contains("passes_refused=0") && line.contains("passes_sent=0"),
            "{line}"
        );
        // The rule hands out draft tokens before it has timed a batch. After that it knows what
        // they cost.
        let unpriced = line
            .split(' ')
            .find_map(|c| c.strip_prefix("batches_with_unpriced_drafts="));
        let unpriced: u64 = unpriced.expect("the count").parse().expect("a number");
        assert_eq!(unpriced > 0, matches!(how, ByWorth(..)), "{how:?}: {line}");
        assert!(unpriced * 10 < batches(&run), "{how:?}: {line}");
    }
}

/// **What one request said is tried for the ones after it** where the answers of all are searched,
/// and for nobody without it, nor where a fixed number is tried. A prompt of three tokens has
/// little in its own text to try; the made-up answers count up, so a later request with the same
/// prompt gives the same tokens. Each client gets its own tokens either way. Requests that all
/// asked for their own text alone are served as if nobody searched the answers of others.
#[test]
fn an_answer_is_tried_for_the_requests_after_it() {
    use TextDraftsPerStep::{ByWorth, Fixed};
    let asked: Vec<Asked> = (0..12).map(|_| ask(3, 30)).collect();
    let tried_as = |how, all: bool, own_text: bool| {
        let (mut run, _) = run(RIGHT, &asked);
        let now = std::sync::atomic::AtomicU64::new(0);
        let clock = move || Duration::from_millis(now.fetch_add(1, Ordering::Relaxed));
        run.t = run
            .t
            .drafting_from_text(how, false, clock)
            .expect("a rule that verifies draft tokens");
        if all {
            run.t = run.t.drafting_from_all_answers();
        }
        if own_text {
            let own = crate::RequestNotes::default();
            for n in 0..1_000 {
                own.asks(n);
                own.admitted(n, n);
            }
            run.t = run.t.own_text_only(own);
        }
        run.finish();
        got_all(&run, &asked, "with the answers of all");
        draft_token_counts(&run)
    };
    let tried = |how, all| tried_as(how, all, false);
    let worth = ByWorth(3, &PRIOR);
    let (own, all) = (tried(worth, false), tried(worth, true));
    assert!(
        all.0 > own.0 + 30 && all.1 > own.1 + 30,
        "{own:?} submitted and accepted from its own text, {all:?} from all answers"
    );
    assert_eq!(tried(Fixed(3, 1), false), tried(Fixed(3, 1), true));
    assert_eq!(
        tried_as(worth, true, true),
        own,
        "all asked for their own text alone"
    );
}

/// Takes the text's draft tokens after a match of at least so many tokens.
struct From(u32);

impl SchedulingPolicy for From {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn text_before_drafter(&self) -> Option<u32> {
        Some(self.0)
    }
}

/// **Beside a draft model a request's own text is searched too, and the target's policy says which
/// draft tokens it takes.** The model's are all wrong here, or all right; those of the text are
/// right as long as the prompt goes on, which counts up as the answer does. Each client gets its
/// tokens either way. A pass goes after each batch as without the text, but it is asked for no
/// draft tokens where every request has some from its text.
#[test]
fn the_text_beside_a_draft_model_is_taken_where_the_target_says_so() {
    const WRONG: DraftRule = |n| vec![n + 9, n + 1, n + 2];
    let asked = mixed();
    let of = |rule: DraftRule, choice: Option<From>| {
        let (mut run, by) = run(rule, &asked);
        if let Some(choice) = choice {
            run.t = run.t.with_policy(Box::new(choice));
        }
        run.finish();
        got_all(&run, &asked, "two sources");
        assert_eq!(by.batches().len(), run.s.lock().passes.len());
        assert!(!by.batches().is_empty(), "the passes go on");
        let asks_for_none = |b: &&DraftBatch| b.requests.iter().all(|r| r.resume_step.is_none());
        let none = by.batches().iter().filter(asks_for_none).count();
        (draft_token_counts(&run), batches(&run), none)
    };
    let (wrong, right) = (of(WRONG, None), of(RIGHT, None));
    assert_eq!(wrong.0 .1, 0, "no draft token of the model is right");
    // Never taken: nothing is another than without the text.
    assert_eq!(of(WRONG, Some(From(u32::MAX))), wrong);
    assert_eq!(of(RIGHT, Some(From(u32::MAX))), right);
    // Taken after any match: those of the text save steps where the model's are wrong. A request
    // without a match keeps the model's.
    let both = of(WRONG, Some(From(1)));
    assert!(both.0 .1 > 30 && both.1 < wrong.1, "{both:?} for {wrong:?}");
    assert!(both.2 > wrong.2, "{both:?} for {wrong:?}");
    let both = of(RIGHT, Some(From(1)));
    assert!(
        both.0 .1 > 30 && both.1 >= right.1,
        "{both:?} for {right:?}"
    );
    // The longer the match has to be, the fewer are taken.
    let longer = of(WRONG, Some(From(8)));
    assert!(
        longer.0 .1 > 0 && longer.0 .1 < of(WRONG, Some(From(1))).0 .1,
        "{longer:?}"
    );
}

/// **A request with one token left asks a pass for no draft token**, since none can save it a
/// batch: of an answer whose draft tokens are all refused, every batch but the last two is followed
/// by a pass that is asked for some. Nor does it keep a pass alive beside a request that takes its
/// text's.
#[test]
fn a_request_with_one_token_left_asks_for_no_draft_token() {
    let asks = |asked: &[Asked], before: Option<u32>| {
        let (mut run, by) = run(|n| vec![n + 9], asked);
        by.needs_next.store(false, Ordering::SeqCst);
        if let Some(least) = before {
            run.t = run.t.with_policy(Box::new(From(least)));
        }
        run.finish();
        got_all(&run, asked, "one token left");
        let mut asks = 0u32;
        for batch in by.batches().iter() {
            asks += batch
                .requests
                .iter()
                .map(|r| u32::from(r.resume_step.is_some()))
                .sum::<u32>();
        }
        asks
    };
    for outputs in 2..7 {
        assert_eq!(asks(&[ask(5, outputs)], None), outputs - 2);
    }
    // The second one's text goes on as its answer does, from its first token on.
    assert_eq!(asks(&[ask(1, 2), ask(60, 20)], Some(1)), 0);
}

/// **A prompt is indexed while it is read**: a request that gets its first token finds the whole
/// prompt indexed, however many batches it took to read it, and also beside one that answers.
#[test]
fn a_prompt_is_indexed_before_its_answer_begins() {
    let asked = [ask(9, 200), ask(1_500, 20), ask(1_100, 20)];
    let k = Knobs {
        places: 2_000,
        ..width(1_000)
    };
    let (mut run, _) = run_by(plans(ALL), k, RIGHT, &asked);
    run.t = run
        .t
        .drafting_from_text(TextDraftsPerStep::Fixed(3, 1), false, Duration::default)
        .expect("a rule that verifies draft tokens");
    // Two launches, and most of both long prompts is still to be read.
    run.schedule();
    run.schedule();
    assert_eq!(run.t.indexed_tokens(), [9, 1_500, 1_100]);
    run.finish();
    got_all(&run, &asked, "behind long prompts");
    let (submitted, accepted) = draft_token_counts(&run);
    assert!(accepted * 10 >= submitted * 8, "{accepted} of {submitted}");
}

/// The same for a draft model that proposes one token, and a text behind it.
const BEHIND_ONE: coral_server_scheduling_policy::AcceptancePrior =
    coral_server_scheduling_policy::AcceptancePrior {
        drafter: &[0.9],
        ..PRIOR
    };

/// `run` with each request's text behind the draft model's tokens, and a clock that goes on by a
/// millisecond with each look.
fn with_text_behind((run, by): (Run, Arc<TestDrafter>)) -> (Run, Arc<TestDrafter>) {
    let now = std::sync::atomic::AtomicU64::new(0);
    let clock = move || Duration::from_millis(now.fetch_add(1, Ordering::Relaxed));
    let t = run.t.with_text_behind_drafter(2, &BEHIND_ONE, clock);
    (Run { t, ..run }, by)
}

/// **A text goes on behind the draft model's tokens, never in their place**: a draft model that
/// proposes one right token gets two more from the text, a batch then gives more tokens, and each
/// client gets its own. Behind a wrong one no token of the text is accepted, and one that proposes
/// nothing leaves all to the text.
#[test]
fn a_text_goes_on_behind_the_draft_models_tokens() {
    let asked = [ask(60, 50), ask(70, 60)];
    let of = |draft_rule, text| {
        let run = run(draft_rule, &asked);
        let (mut run, by) = if text { with_text_behind(run) } else { run };
        run.finish();
        got_all(&run, &asked, "behind the draft model's");
        assert!(!by.batches().is_empty() && counted(&run, "passes_refused=0"));
        (batches(&run), draft_token_counts(&run))
    };
    let one: DraftRule = |n| vec![n];
    let (alone, both) = (of(one, false), of(one, true));
    assert!(
        both.0 * 4 < alone.0 * 3 && both.1 .1 * 3 > alone.1 .1 * 4,
        "batches and draft tokens {alone:?} without the text, {both:?} with it"
    );
    let wrong: DraftRule = |n| vec![n + 9];
    let (alone, both) = (of(wrong, false), of(wrong, true));
    assert_eq!((alone.1 .1, both.1 .1), (0, 0), "{both:?}");
    let (alone, both) = (of(|_| vec![], false), of(|_| vec![], true));
    assert!(alone.1 .0 == 0 && both.1 .1 > 30, "{both:?}");
}

/// **No answer's draft tokens end at a page's last position**, also where the rule takes fewer than
/// there are: the draft model proposes nothing from there, so the next batch would have none. It
/// goes by what was submitted, right or wrong.
#[test]
fn a_text_behind_the_draft_models_tokens_stops_before_a_pages_end() {
    // There are up to three draft tokens and no plan takes more than two, so the rule stops before
    // the last one, wherever that is in a page.
    let one: DraftRule = |n| vec![n];
    let (mut rounds, mut there) = (0, 0);
    for tokens in 40..40 + PAGE {
        let asked = [ask(tokens, 60), ask(tokens + 3, 60), ask(tokens + 6, 60)];
        let (mut run, by) = with_text_behind(run_by(plans([2; 3]), width(WHOLE), one, &asked));
        by.needs_next.store(true, Ordering::SeqCst);
        run.finish();
        got_all(&run, &asked, "a page's end");
        for r in by.batches().iter().flat_map(|b| &b.requests) {
            let steps = r.step_inputs.len() as u32;
            // A prompt has tokens of its own there, and of a request that ended all are 0.
            let answers = r.step_inputs.first() != Some(&PassValue::Number(0))
                && r.step_inputs
                    .iter()
                    .all(|w| matches!(w, PassValue::Number(_)));
            if steps > 1 && answers {
                rounds += 1;
                there += u32::from((r.first + steps).is_multiple_of(PAGE));
            }
        }
    }
    println!("PAGE-END: {rounds} rounds with draft tokens, {there} of them to a page's end");
    assert!(rounds > 50, "{rounds} rounds with draft tokens");
    assert_eq!(there, 0, "of {rounds} rounds that end at a page's end");
}

/// **A text goes behind the draft model's tokens, or behind a long match in their place**: with
/// both asked for, every client gets its tokens, also where the model's are wrong at one place or
/// another, and a batch gives more tokens than with either alone.
#[test]
fn a_text_stands_behind_the_draft_models_tokens_or_before_them() {
    let asked = mixed();
    // `behind`: at most so many tokens of the text behind the model's, and all of them dealt by
    // worth. With 0 there are none, and the number of batches is held against a run by the same
    // rule.
    let of = |behind: Option<u32>, before: Option<u32>| {
        [ANY, RIGHT, |n: u32| vec![n + 9]].map(|rule| {
            let one: DraftRule = rule;
            let (mut run, by) = run(one, &asked);
            if let Some(least) = before {
                run.t = run.t.with_policy(Box::new(From(least)));
            }
            if let Some(most) = behind {
                let now = std::sync::atomic::AtomicU64::new(0);
                let clock = move || Duration::from_millis(now.fetch_add(1, Ordering::Relaxed));
                run.t = run.t.with_text_behind_drafter(most, &BEHIND_ONE, clock);
            }
            run.finish();
            got_all(&run, &asked, "behind or before");
            assert_eq!(by.batches().len(), run.s.lock().passes.len());
            (batches(&run), draft_token_counts(&run))
        })
    };
    // From 24 tokens on: shorter matches are left for the place behind the model's.
    let all = [
        (None, None),
        (Some(2), None),
        (Some(0), Some(24)),
        (Some(2), Some(24)),
    ]
    .map(|(x, y)| of(x, y));
    let [neither, behind, before, both] =
        all.map(|of| of.iter().map(|(batches, _)| batches).sum::<u64>());
    assert!(
        behind < neither && before < neither && both < behind.min(before),
        "neither, behind, before, both: {all:?}"
    );
}

/// **An answer that a text makes wider has the pages for it**: wherever it is in a page, its pages
/// reach as far as the draft tokens of both, also in a sliding-window store. So no batch is refused
/// and no more batches go than with one large store.
#[test]
fn a_text_behind_the_draft_models_tokens_has_its_pages() {
    let one: DraftRule = |n| vec![n];
    for (steps, tokens) in [1, 4, 16]
        .into_iter()
        .flat_map(|s| (5..5 + 2 * PAGE).map(move |r| (s, r)))
    {
        let asked = [ask(tokens, 41)];
        let what = format!("window {steps}, a prompt of {tokens} tokens");
        let (mut near, _) = with_text_behind(run_windowed(steps, 4, one, &asked));
        all_iterations(&mut near, &what);
        got_all(&near, &asked, &what);
        let (mut whole, _) = with_text_behind(run_by(plans(ALL), width(WHOLE), one, &asked));
        all_iterations(&mut whole, &what);
        let of = |run: &Run| (batches(run), draft_token_counts(run));
        assert_eq!(of(&near), of(&whole), "{what}");
    }
}

/// **Where pages are short an answer goes on with fewer draft tokens**: in a pool with room for the
/// longest request and few pages more, nobody gets a batch that reaches past its pages, and those
/// that were preempted go on with the draft tokens of both.
#[test]
fn a_text_behind_the_draft_models_tokens_keeps_to_the_pages_there_are() {
    let one: DraftRule = |n| vec![n];
    let (mut preemptions, mut right) = (0, 0);
    for (more, prompt) in (0..8).flat_map(|more| (28..28 + PAGE).map(move |n| (more, n))) {
        let asked = [ask(prompt, 90), ask(prompt + 1, 88), ask(prompt + 2, 87)];
        let k = Knobs {
            places: 128,
            ..width(128 / PAGE + more)
        };
        let what = format!("{more} pages more, prompts from {prompt} tokens on");
        let (mut run, _) = with_text_behind(run_by(plans(ALL), k, one, &asked));
        all_iterations(&mut run, &what);
        got_all(&run, &asked, &what);
        (preemptions, right) = (
            preemptions + run.t.went().preemptions,
            right + draft_token_counts(&run).1,
        );
    }
    assert!(
        preemptions > 0 && right > 1_000,
        "{preemptions} were preempted, {right} draft tokens were accepted"
    );
}

/// **Whatever is drafted by both, every client gets its tokens**, also across page ends, beside a
/// sliding-window store and in a pool of exactly the pages that admission counts on.
#[test]
fn random_drafts_and_a_text_behind_them_change_no_token() {
    let (mut took, mut right) = (0, 0);
    for seed in 1..=300_u64 {
        let mut r = seed;
        let mut below = |n: u32| {
            r = r
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            u32::try_from((r >> 33) % u64::from(n)).expect("below a number of 32 bits")
        };
        let (steps, request_slots) = (1 + below(24), 1 + below(4));
        let asked: Vec<Asked> = (0..2 + below(9))
            .map(|_| ask(1 + below(120), 1 + below(60)))
            .collect();
        let few: DraftRule = |n| ANY(n).into_iter().take(1).collect();
        let (mut run, _) = with_text_behind(run_windowed(steps, request_slots, few, &asked));
        let what = format!("seed {seed}, window {steps}, pages for {request_slots}");
        all_iterations(&mut run, &what);
        got_all(&run, &asked, &what);
        let of = draft_token_counts(&run);
        (took, right) = (took + of.0, right + of.1);
    }
    println!("{took} draft tokens submitted, {right} accepted");
    // The rule soon leaves out the ones of a request that are often wrong.
    let wrong = took - right;
    assert!(
        right > 10_000 && wrong > 1_000,
        "{right} right, {wrong} wrong"
    );
}

/// **A number in a request's text that is no token is not tried as a draft token**, nor what
/// follows it, for example where a prompt has a picture. The fake prompt counts up in the same way
/// as the answer, so after the answer's token 9 the lookup finds 10, 11 and 12.
#[test]
fn what_is_no_token_in_a_text_is_not_tried() {
    use TextDraftsPerStep::{ByWorth, Fixed};
    for how in [Fixed(3, 1), ByWorth(3, &PRIOR)] {
        let tried = |first_invalid_token| {
            let asked = [ask(40, 30)];
            let (mut run, _) = run(RIGHT, &asked);
            run.s.lock().first_invalid_token = first_invalid_token;
            let now = std::sync::atomic::AtomicU64::new(0);
            let clock = move || Duration::from_millis(now.fetch_add(1, Ordering::Relaxed));
            run.t = run
                .t
                .drafting_from_text(how, false, clock)
                .expect("a rule that verifies draft tokens");
            run.finish();
            got_all(&run, &asked, "from a text with other things than tokens");
            draft_token_counts(&run).0
        };
        let (some, all) = (tried(Some(10)), tried(None));
        assert!(
            some > 0 && some < 10 && all > 10,
            "{how:?}: {some} tried of the tokens 1 to 9, and {all} of all"
        );
    }
}

/// Speculative decoding requires a rule that supports draft verification.
#[test]
fn drafting_requires_a_decode_rule_with_verification() {
    let one = |k| {
        BatchScheduler::<Fake>::new(plans(ALL), k, 4)
            .expect("the plans take input")
            .drafting(Arc::new(NoRoom), false)
    };
    assert!(one(width(PLACES)).is_ok());
    assert!(one(Knobs {
        steps_per_batch: 1,
        ..width(PLACES)
    })
    .is_err_and(|why| why.starts_with("speculative decoding needs")));
    let k = Knobs {
        steps_per_batch: 1,
        ..width(PLACES)
    };
    let from_text = BatchScheduler::<Fake>::new(plans(ALL), k, 4)
        .expect("the plans take input")
        .drafting_from_text(TextDraftsPerStep::Fixed(3, 1), false, Duration::default);
    assert!(from_text.is_err_and(|why| why.starts_with("speculative decoding needs")));
}

/// **A request with draft tokens goes only to a plan that takes them**, so the session never has to
/// refuse one: prompts run in a plan that takes none, beside decoding requests. If no plan of
/// several steps takes a draft token, none is tried.
#[test]
fn drafts_require_a_compatible_target_plan() {
    let asked = mixed();
    for takes in [[3, 3, 0], [3, 0, 0], [0, 0, 3], [1, 2, 0], [0, 0, 0]] {
        for (what, draft_rule, _) in DRAFT_CASES {
            let (mut run, _) = run_by(plans(takes), width(PLACES), draft_rule, &asked);
            run.finish();
            got_all(&run, &asked, &format!("{what}, {takes:?}"));
            assert_eq!(
                draft_token_counts(&run).0 > 0,
                takes[1..] != [0, 0] && what != "nothing",
                "{what}, {takes:?}"
            );
        }
    }
}

/// **A prompt is not sent to the plan for draft tokens**, which takes no prompt tokens: with
/// requests that come one after the other, each kind finds its plan.
#[test]
fn prefill_requires_a_plan_that_supports_prompts() {
    let asked: Vec<Asked> = (1..=40).map(|tokens| ask(tokens, 6)).collect();
    for (what, draft_rule, _) in DRAFT_CASES {
        let (mut run, _) = run_by(apart(), width(PLACES), draft_rule, &asked);
        run.finish();
        got_all(&run, &asked, what);
        assert_eq!(draft_token_counts(&run).0 > 0, what != "nothing", "{what}");
    }
}

/// **Draft tokens go beside prompt tokens, also for a model that keeps recurrent states**: in the
/// one plan that takes both, the requests that have a state before them stand before the prompt
/// pieces, however few tokens a piece has, so the session refuses nothing. The control is a
/// scheduler that was not told of the states: some of its batches are refused.
#[test]
fn draft_tokens_go_beside_a_prompt_and_the_short_ones_stand_first() {
    let few = (1..=6).map(|tokens| ask(tokens, 9));
    let asked: Vec<Asked> = mixed()
        .into_iter()
        .chain(few)
        .chain([ask(37, 60), ask(38, 5), ask(90, 40)])
        .collect();
    for (what, draft_rule, _) in DRAFT_CASES {
        let (mut run, _) = run_with(beside(), width(PLACES), draft_rule, &asked, [true; 2]);
        run.finish();
        got_all(&run, &asked, what);
        assert_eq!(
            run.s.lock().beside > 0,
            what != "nothing",
            "{what}: draft tokens beside a prompt"
        );
    }
    let (mut run, _) = run_with(beside(), width(PLACES), RIGHT, &asked, [true, false]);
    run.finish();
    assert!(run.refusals() > 0, "an iteration that knows of no states");
}

/// **The limit on the size of a step with a prompt holds for draft tokens too**: they take what it
/// leaves, and no wider plan is used for them. Without a limit the widest of the three plans is
/// used.
#[test]
fn draft_tokens_beside_a_prompt_keep_to_the_bound() {
    let of = |steps| {
        Some(PlanLimits {
            max_requests: 4,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: 3,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let asked = [ask(8, 60), ask(8, 60), ask(8, 60), ask(90, 5), ask(50, 9)];
    for (most, widest) in [(None, 3), (Some(16), 2), (Some(8), 1)] {
        let (mut run, _) = run_with(
            vec![None, of(8), of(16), of(32)],
            width(PLACES),
            RIGHT,
            &asked,
            [true; 2],
        );
        if let Some(most) = most {
            run.t = run
                .t
                .with_policy(Box::new(crate::policies_for_tests::AtMost(most)));
        }
        run.finish();
        got_all(&run, &asked, "a bound");
        let w = run.s.lock();
        assert!(w.beside > 0, "{most:?}: no draft token beside a prompt");
        assert_eq!(
            w.plans_beside.last(),
            Some(&widest),
            "{most:?}: {:?}",
            w.plans_beside
        );
    }
}

/// **Draft tokens take only the room that is left**: with one step for each request slot they keep
/// nobody out, and two requests use the room of the other two. With room for all, each request
/// takes three.
#[test]
fn draft_verification_uses_spare_batch_capacity() {
    for (wide, requests, most) in [(0, 4, 41), (0, 2, 21), (3, 4, 11), (3, 2, 11)] {
        let asked = vec![ask(8, 41); requests];
        let (mut run, _) = run_by(plans([3, 3, wide]), width(PLACES), RIGHT, &asked);
        run.finish();
        got_all(&run, &asked, "side by side");
        let (took, right) = draft_token_counts(&run);
        assert_eq!(took, right, "{requests} requests: each was right");
        assert!(
            batches(&run) <= most + requests as u64,
            "{requests} requests: {} batches",
            batches(&run)
        );
    }
}

/// **Draft tokens take the places for states that there are, in rounds, and none is refused.** Each
/// of four requests has a place set aside. With four more each runs one draft token, with none it
/// runs none, and with twelve all three. So no step loses all of them for want of one place.
/// Control: a scheduler that is not told of the states asks for all, is refused, and sends every
/// such step again without any.
#[test]
fn draft_tokens_take_the_places_for_states_that_there_are() {
    let plans = vec![
        None,
        Some(PlanLimits {
            max_requests: 4,
            max_steps: 32,
            takes_silent_steps: true,
            max_proposed_tokens: 3,
            takes_prompts: true,
            takes_answers: true,
        }),
    ];
    let asked = [ask(8, 41); 4];
    let run = |more: u32, told: bool| {
        let (mut run, _) = run_with(plans.clone(), width(PLACES), RIGHT, &asked, [true, told]);
        run.s.lock().states_free = Some([4, more]);
        run.finish();
        let most = run.s.lock().places_most;
        (run, most)
    };
    for (more, places, most) in [(0, 4, 41), (4, 8, 21), (6, 10, 21), (12, 16, 11)] {
        let (run, took) = run(more, true);
        got_all(&run, &asked, "side by side");
        assert!(took <= places, "{took} places of {places}");
        assert!(
            batches(&run) <= most + 4,
            "{more} more places: {} batches",
            batches(&run)
        );
        assert_eq!(
            counted(&run, "draft_tokens_without_state_slot=0"),
            more == 12,
            "{}",
            counts(&run)
        );
    }
    let (control, _) = run(4, false);
    assert!(
        control.s.lock().refusals > 5,
        "a record for all of them was refused"
    );
}

/// **A step without draft tokens asks for the places that it lacks, and what still lacks one
/// waits**: four prompts of three tokens each leave twelve states and four places are set aside, so
/// any state that nobody reads is freed for the other eight. Where fewer can be, the last prompts
/// wait for the next step, and none is refused. Control: a scheduler that is not told of the states
/// is refused, and each request runs alone.
#[test]
fn short_pieces_of_prompts_ask_for_more_places_than_are_set_aside() {
    let plans = vec![
        None,
        Some(PlanLimits {
            max_requests: 4,
            max_steps: 32,
            takes_silent_steps: true,
            max_proposed_tokens: 3,
            takes_prompts: true,
            takes_answers: true,
        }),
    ];
    let asked = [ask(3, 20); 4];
    for (more, told, first) in [
        (8, true, 12),
        (7, true, 9),
        (2, true, 6),
        (0, true, 3),
        (0, false, 12),
    ] {
        let k = Knobs {
            chunk: 32,
            ..width(PLACES)
        };
        let (mut run, _) = run_with(plans.clone(), k, RIGHT, &asked, [true, told]);
        run.s.lock().states_free = Some([4, more]);
        run.schedule();
        assert_eq!(
            run.s.lock().places_most,
            first,
            "{more} places more: the prompts of the first step"
        );
        run.finish();
        for (i, a) in (0..).zip(&asked) {
            assert_eq!(
                run.s.read(nth(i)),
                whole(a.outputs),
                "{more} places more: request {i}"
            );
        }
        let w = run.s.lock();
        assert_eq!(w.refusals > 0, !told, "{more} places more: {:?}", w.whys);
    }
}

/// **Refusing a batch without draft tokens discards none**: beside a prompt a request runs without
/// its draft tokens, and it still has them when it runs alone after the refusal.
#[test]
fn target_refusal_without_drafts_preserves_pending_drafts() {
    let (mut run, _) = run_by(apart(), width(PLACES), RIGHT, &[ask(8, 41)]);
    while draft_token_counts(&run).1 == 0 {
        run.schedule();
    }
    let _told = run.s.put(ask(20, 5));
    run.s.lock().parts = 1;
    let mut before = draft_token_counts(&run).0;
    while run.refusals() == 0 {
        before = draft_token_counts(&run).0;
        run.schedule();
    }
    assert_eq!(run.s.lock().whys, [Why::BadBinding]);
    assert_eq!(
        draft_token_counts(&run).0,
        before + 3,
        "its draft tokens were submitted in the same iteration"
    );
    run.finish();
    assert_eq!(
        (run.refusals(), run.unserved()),
        (1, 0),
        "nobody was ended for it"
    );
    // The request that came later has a number that the test must look up.
    let (first, late) = (run.s.read(nth(0)), run.s.lock().last_name());
    assert_eq!((first, run.s.read(late)), (whole(41), whole(5)));
}

/// A draft token outside the vocabulary is dropped, with those after it.
#[test]
fn out_of_vocabulary_draft_token_drops_those_after_it() {
    let none: [(DraftRule, u64); 3] = [
        (|n| vec![5_000, n + 1, n + 2], 41),
        (|n| vec![n, 5_000, n + 2], 21),
        (|n| vec![n, n + 1, 5_000], 15),
    ];
    for (draft_rule, sent) in none {
        let asked = [ask(8, 41)];
        let (mut run, _) = run(draft_rule, &asked);
        run.s.lock().first_invalid_token = Some(5_000);
        run.finish();
        got_all(&run, &asked, "a token that is none");
        let (took, right) = draft_token_counts(&run);
        assert_eq!((batches(&run), took), (sent, right));
    }
}

/// **A client with room for one token but not for four gets its tokens**: the batch is retried
/// without draft tokens, and that is counted.
#[test]
fn client_backpressure_falls_back_to_single_token_decode() {
    let (mut run, _) = run(
        RIGHT,
        &[Asked {
            unread: 2,
            ..ask(8, 9)
        }],
    );
    let mut got = (vec![], None);
    for _ in 0..200 {
        run.schedule();
        let (tokens, end) = run.s.read(nth(0));
        got.0.extend(tokens);
        got.1 = got.1.or(end);
    }
    assert_eq!(got, whole(9));
    let w = run.s.lock();
    assert!(
        w.is_drained() && w.refusals > 0 && w.whys.iter().all(|why| *why == Why::Full),
        "{:?}",
        w.whys
    );
    assert!(
        counted(
            &run,
            &format!("batches_retried_without_drafts[Full]={}", w.refusals)
        ),
        "{}",
        counts(&run)
    );
}

/// **A stop token among the draft tokens ends the request**: no token after it is delivered, though
/// its steps ran, and every page is freed.
#[test]
fn accepted_stop_token_ends_the_request() {
    for stop in 1..9 {
        let (mut run, _) = run(
            RIGHT,
            &[Asked {
                stop_at: Some(stop),
                ..ask(30, 40)
            }],
        );
        run.finish();
        assert_eq!(
            (run.s.read(nth(0)), run.refusals()),
            (whole(stop + 1), 0),
            "stop at {stop}"
        );
    }
}

/// **Clients get a batch's tokens only after its draft pass was launched**, since the devices wait
/// for that: for each batch that a pass follows, the pass is in flight when the tokens are judged.
#[test]
fn tokens_are_told_behind_the_draft_pass() {
    for (what, draft_rule, _) in DRAFT_CASES {
        let asked = mixed();
        let (mut run, by) = run(draft_rule, &asked);
        run.finish();
        got_all(&run, &asked, what);
        let (w, followed) = (
            run.s.lock(),
            by.batches()
                .iter()
                .map(|b| b.invocation.0)
                .collect::<Vec<_>>(),
        );
        assert!(followed.len() > 40, "{what}: {} passes", followed.len());
        for invocation in followed {
            let told: Vec<_> = w
                .judged
                .iter()
                .filter(|(of, _)| *of == invocation)
                .collect();
            assert_eq!(
                told,
                [&(invocation, invocation + 1)],
                "{what}: a batch and the last launch before its tokens were told"
            );
        }
    }
}

/// **If a device fails as the pass is launched, the session stops, and no client gets a wrong
/// token**: the tokens of the batch before the pass go to nobody, as when the next batch fails
/// right after the wait. What was delivered before stays, and each client is told of the fault.
#[test]
fn a_draft_pass_that_fails_ends_each_request_with_the_fault() {
    let asked = [ask(9, 41), ask(20, 41)];
    let mut stopped = 0;
    for stops_at in 2..20 {
        let (mut run, _) = run(RIGHT, &asked);
        run.s.lock().stops_at = Some(stops_at);
        let why = (0..60)
            .find_map(|_| run.schedule_with(|_| ()).err())
            .expect("the session stops");
        if why != "a draft pass" {
            assert!(why.starts_with("a batch"), "batch {stops_at}: {why}");
            continue;
        }
        stopped += 1;
        let told = run.s.lock().judged.last().map_or(0, |j| j.0);
        assert!(
            told < stops_at - 1,
            "batch {stops_at}: the tokens of batch {told} were told behind the failure"
        );
        let _woken = run.s.shutdown(ServerEndReason::Stopped);
        for i in 0..2 {
            let (tokens, end) = run.s.read(nth(i));
            assert!(
                tokens.iter().copied().eq(0..tokens.len() as u32),
                "batch {stops_at}, request {i}: {tokens:?}"
            );
            assert_eq!(end, Some(EndWire::Fault), "batch {stops_at}, request {i}");
        }
    }
    assert!(stopped > 6, "{stopped} passes failed");
}

/// **A request that ends in the batch before a pass gets its last tokens and its end, and holds up
/// nobody**, here by a stop token, which the scheduler does not foresee. Its part of the pass ran
/// for nothing, and the other request goes on with its draft tokens.
#[test]
fn a_request_may_end_while_its_draft_pass_runs() {
    for stop in 1..12 {
        let asked = [
            Asked {
                stop_at: Some(stop),
                ..ask(9, 41)
            },
            ask(20, 41),
        ];
        let (mut run, by) = run(RIGHT, &asked);
        run.finish();
        assert_eq!(
            (run.s.read(nth(0)), run.s.read(nth(1))),
            (whole(stop + 1), whole(41)),
            "stop at {stop}"
        );
        assert_eq!((run.refusals(), run.unserved()), (0, 0), "stop at {stop}");
        // The first batch of the second request gives one token, and each later one four.
        assert!(
            draft_token_counts(&run).1 >= 27,
            "stop at {stop}: {:?}",
            draft_token_counts(&run)
        );
        assert_eq!(
            by.batches().len(),
            run.s.lock().passes.len(),
            "stop at {stop}"
        );
    }
}

/// **If the decode rule keeps other tokens than were foreseen, the draft tokens of that step are
/// not used**, since they continue from another token. The clients still get their own tokens.
#[test]
fn draft_tokens_from_other_tokens_than_stayed_are_not_used() {
    let asked = [ask(9, 41), ask(20, 12)];
    let (mut run, _) = run(RIGHT, &asked);
    run.s.lock().tells_another = true;
    run.finish();
    got_all(&run, &asked, "told another");
    assert!(!run.s.lock().passes.is_empty(), "passes went");
    assert_eq!(draft_token_counts(&run), (0, 0));
}

/// **A request that continues from other tokens than were foreseen keeps no recurrent state from
/// then on**, if the model has any: its pass wrote the positions of other tokens. The counters say
/// how many requests are affected.
#[test]
fn a_request_that_goes_on_from_other_tokens_keeps_no_state() {
    let asked = [ask(9, 41), ask(20, 12)];
    for (states, another, ended) in [(true, true, 2), (true, false, 0), (false, true, 0)] {
        let (mut run, _) = run_with(beside(), width(PLACES), RIGHT, &asked, [states; 2]);
        run.s.lock().tells_another = another;
        run.finish();
        got_all(&run, &asked, "other tokens");
        let line = counts(&run);
        let said = format!("requests_stopped_caching_states_without_draft_pass={ended}");
        assert!(
            counted(&run, &said),
            "states {states}, another token {another}: {line}"
        );
    }
}

/// The most steps in a batch of [`plans`].
const STEPS: u32 = 32;
/// The pages of the store that keeps every page: enough for all four request slots.
const WHOLE: u32 = 4 * PLACES / PAGE;

/// A run with a second store that is read `steps` steps back and has exactly the pages that
/// admission counts on for `request_slots` request slots.
fn run_windowed(
    steps: u32,
    request_slots: u32,
    draft_rule: DraftRule,
    asked: &[Asked],
) -> (Run, Arc<TestDrafter>) {
    let load = WindowPoolSizing {
        request_slots,
        places: PLACES,
        ahead: WIDTH,
        batches: 1,
        steps: STEPS,
        kept: 0,
    };
    let window = Window::sized(steps, PAGE, load);
    run_in_window(window, width(WHOLE), draft_rule, asked)
}

/// The same with a second store of this `window`, for a scheduler told of `k` and that store.
fn run_in_window(
    window: Window,
    k: Knobs,
    draft_rule: DraftRule,
    asked: &[Asked],
) -> (Run, Arc<TestDrafter>) {
    let k = Knobs {
        window: Some(window),
        ..k
    };
    let (mut run, by) = run_by(plans(ALL), k, draft_rule, asked);
    run.s = run.s.with_pools([WHOLE, window.pages]);
    let mut w = run.s.lock();
    (w.windows, w.width) = ([None, Some(window.steps)], window.max_listed_pages);
    drop(w);
    (run, by)
}

/// Runs the scheduler until no request is served and everything is freed. Returns the number of
/// iterations.
fn all_iterations(run: &mut Run, what: &str) -> u32 {
    for iterations in 1..5_000 {
        run.schedule();
        if run.s.idle() && run.s.lock().is_drained() {
            return iterations;
        }
    }
    panic!("{what}: requests, pages or tokens are left");
}

/// **A sliding-window store costs a request no draft token**: wherever the request is in a page,
/// its pages there reach as far as its part with the draft tokens. So no batch is refused, no more
/// batches are sent than without such a store, no draft token is left out, and the client gets its
/// tokens, whatever is drafted. A pass writes positions behind the request's last one, and it has
/// pages for them in that store too: the draft network checks it of each request that it is asked
/// for.
#[test]
fn beside_a_window_no_draft_token_is_lost() {
    for (steps, tokens) in [1, 3, 4, 10, 16, 21]
        .into_iter()
        .flat_map(|s| (5..5 + 2 * PAGE).map(move |r| (s, r)))
    {
        for (what, draft_rule, _) in DRAFT_CASES {
            let (asked, what) = (
                [ask(tokens, 41)],
                format!("window {steps}, a prompt of {tokens} tokens, {what}"),
            );
            let (mut near, _) = run_windowed(steps, 4, draft_rule, &asked);
            all_iterations(&mut near, &what);
            got_all(&near, &asked, &what);
            let (mut whole, _) = run_by(plans(ALL), width(WHOLE), draft_rule, &asked);
            all_iterations(&mut whole, &what);
            assert_eq!(
                (batches(&near), draft_token_counts(&near)),
                (batches(&whole), draft_token_counts(&whole)),
                "{what}"
            );
        }
    }
}

/// **Where a pass finds no page for what it writes, it is asked for no draft token, and nothing
/// else changes**: the page lists of the sliding-window store have places for the request's own
/// steps and no more, so at some places in a page the next one cannot be listed yet. The request
/// goes on, the pass is not refused, and at the other places there are draft tokens.
#[test]
fn a_pass_without_a_page_in_the_window_is_asked_for_nothing() {
    // Both prompts end right before the last place of a page, where the list is too short.
    let asked = [ask(11, 60), ask(31, 41)];
    let load = WindowPoolSizing {
        request_slots: 4,
        places: PLACES,
        ahead: WIDTH,
        batches: 1,
        steps: PAGE,
        kept: 0,
    };
    let window = Window::sized(PAGE, PAGE, load);
    let k = Knobs {
        chunk: PAGE,
        ..width(WHOLE)
    };
    let of = |window: Window| {
        let (mut run, by) = run_in_window(window, k, RIGHT, &asked);
        all_iterations(&mut run, "short page lists");
        got_all(&run, &asked, "short page lists");
        assert!(counted(&run, "passes_refused=0") && !by.batches().is_empty());
        draft_token_counts(&run)
    };
    let (short, long) = (
        of(window),
        of(Window {
            max_listed_pages: window.max_listed_pages + 1,
            ..window
        }),
    );
    assert!(short.0 > 20 && short.0 < long.0, "{short:?} and {long:?}");
    assert_eq!((short.0, long.0), (short.1, long.1), "each is right");
}

/// Sometimes nothing, sometimes one token or three, right or wrong at one place or another.
const ANY: DraftRule = |n| match n.wrapping_mul(2_654_435_761) >> 29 {
    0 => vec![],
    1 => vec![n + 9],
    2 => vec![n],
    3 => vec![n, n + 9, n + 2],
    4 => vec![n, n + 1, n + 9],
    _ => vec![n, n + 1, n + 2],
};

/// **Whatever comes and whatever is drafted, every client gets its tokens beside a sliding-window
/// store**, in a pool of exactly the pages that admission counts on for one to four request slots:
/// nothing is refused, no request waits forever, and all pages are freed. Some draft tokens are
/// right and some are not, also across page ends.
#[test]
fn random_drafts_beside_a_window_change_no_token() {
    let (mut iterations, mut took, mut right) = (0, 0, 0);
    for seed in 1..=300_u64 {
        let mut r = seed;
        let mut below = |n: u32| {
            r = r
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            u32::try_from((r >> 33) % u64::from(n)).expect("below a number of 32 bits")
        };
        let (steps, request_slots) = (1 + below(24), 1 + below(4));
        let asked: Vec<Asked> = (0..2 + below(9))
            .map(|_| ask(1 + below(120), 1 + below(60)))
            .collect();
        let (mut run, _) = run_windowed(steps, request_slots, ANY, &asked);
        let what = format!("seed {seed}, window {steps}, pages for {request_slots}");
        iterations += all_iterations(&mut run, &what);
        got_all(&run, &asked, &what);
        let of = draft_token_counts(&run);
        (took, right) = (took + of.0, right + of.1);
    }
    println!("{iterations} iterations, {took} draft tokens submitted, {right} accepted");
    assert!(
        iterations > 10_000 && right > took / 4 && right < took / 10 * 9,
        "{iterations} iterations, {right} of {took} right"
    );
}

/// **A request that lacks the page its draft tokens reach into runs without those, and they are
/// counted**, and so is each time that the draft pass proposes none for want of a page. The pools
/// have the pages of one request and a few more, so one writes at a page's end while another holds
/// the rest. Control: with pages for both none is counted.
#[test]
fn draft_tokens_without_a_page_are_counted() {
    // A step with three right draft tokens takes as many positions as a page has. So a prompt ends
    // inside a page here, or no step would reach into the next one.
    let asked = [ask(10, 200), ask(11, 198)];
    let run = |pages: u32| {
        let (mut run, _) = run_by(apart(), width(pages), RIGHT, &asked);
        run.finish();
        for (i, a) in (0..).zip(&asked) {
            assert_eq!(
                run.s.read(nth(i)),
                whole(a.outputs),
                "{pages} pages: request {i}"
            );
        }
        assert_eq!(run.unserved(), 0, "{pages} pages");
        [
            counted(&run, "draft_tokens_without_page=0"),
            counted(&run, "draft_requests_without_page=0"),
        ]
    };
    // The session lets in requests of `PLACES` positions, so a pool has the pages of one such.
    let (least, need) = (PLACES.div_ceil(PAGE), (10_u32 + 200).div_ceil(PAGE) + 1);
    assert_eq!(run(2 * PLACES), [true; 2], "pages for all");
    let short: Vec<(u32, [bool; 2])> = (least..2 * need).map(|n| (n, run(n))).collect();
    // Tokens that were proposed and held back, and requests for which none was proposed.
    for (what, name) in ["tokens", "requests"].into_iter().enumerate() {
        let lacked: Vec<u32> = short
            .iter()
            .filter(|(_, none)| !none[what])
            .map(|(n, _)| *n)
            .collect();
        println!("one needs {need} pages; draft {name} lacked one with {lacked:?} for two");
        assert!(!lacked.is_empty(), "no short pool held {name} back");
    }
}
