//! **The checked execution on fake GPUs, one and two, driven by request slots**
//! (`coral_runtime_session::execution_state`): requests get a slot, records go and come back, every
//! refusal by its name, and a fault in each call that asks a GPU. Compiled only with
//! `--cfg coral_fake_driver`.
//!
//! What it shows: that each client hears the tokens of its own row at its own steps, in order,
//! once, and how its request ended; and that a refused call changes nothing and asks no GPU. The
//! tokens are the fake sampler's, no model's tokens. It proves nothing. Many requests at once, stop
//! tokens and clients that leave are in `scheduler_random.rs`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_runtime_execution::session::control::{CallErr, SessionFault, CallRefusal};
use coral_runtime_table_checks::staged_facts::FactScratch;
use coral_fake_driver::all_without_loader_variables;
use coral_ffi_fakes::faults::{self, Call as Fault};
use coral_ffi_fakes::recorder::take_calls;
use coral_runtime_session::execution_state::names::{InvocationId, RequestEndReason, StepName};
use coral_runtime_session::execution_state::checked_execution::go::{SubmitRefusal, BatchRefusal};
use coral_runtime_session::execution_state::propose::{AskedRun, AskedWord};
use coral_planner_lm::plan::PlanRole;
use coral_runtime_plugin::plugin::backend::FaultOrigin;
use coral_runtime_plugin::plugin::SubmitError;
use coral_spec::model::value::WordKindData;
use std::sync::{LazyLock, Mutex, PoisonError};
use two_gpus::held::{heard, request, why, Served};
use two_gpus::pick::{plant, token, Mistake};
use two_gpus::driven_session::{Guest, DrivenSession};
use two_gpus::{small_on, Small};

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

static ONE: LazyLock<Small> =
    LazyLock::new(|| small_on(1).unwrap_or_else(|e| panic!("one GPU: {e}")));
static TWO: LazyLock<Small> =
    LazyLock::new(|| small_on(2).unwrap_or_else(|e| panic!("two GPUs: {e}")));

/// The fake's records, its faults and the sampler are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, alone and without the loader's variables.
fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        faults::clear();
        body();
        assert_eq!(faults::left(), [], "a planted fault that no call met");
    }
}

fn open(small: &'static Small) -> DrivenSession<'static> {
    let x = DrivenSession::open(small, 256)
        .unwrap_or_else(|e| panic!("{} GPUs: {e}", small.gpus().len()));
    let _startup_calls = take_calls();
    x
}

fn admit(x: &mut DrivenSession<'_>, prompt: &[u32], most: u32) -> Guest {
    x.admit(request(prompt, most, None))
        .unwrap_or_else(|e| panic!("{e}"))
}

fn listen(g: &mut Guest) -> (Vec<i64>, Option<&'static str>) {
    heard(g.stream.as_mut().expect("the client left"))
}

/// Why a record did not go, where the engine refused it.
fn refused(r: Result<InvocationId, BatchRefusal>) -> Option<CallRefusal> {
    match r {
        Err(BatchRefusal::Row(SubmitRefusal::Engine(CallErr::Refused(w)))) => Some(w),
        _ => None,
    }
}

/// One request from its prompt to its end, each token handed out before the next record goes.
fn one_request(
    small: &'static Small,
    mistake: Option<Mistake>,
) -> (Vec<i64>, Option<&'static str>) {
    let mut x = open(small);
    let mut gs = [admit(&mut x, &[5, 6, 7], 4)];
    for k in 0..4 {
        if let (1, Some(m)) = (k, mistake) {
            plant(0, m);
        }
        let sent = x
            .send(&mut gs, &[(0, if k == 0 { 3 } else { 1 })])
            .unwrap_or_else(|_| panic!("record {k}"));
        assert!(!x.served.look().is_complete(sent));
        let back = x.back().expect("its token");
        assert!(x.served.look().is_complete(sent));
        assert_eq!(
            (back.len(), back[0].request_slot, back[0].over),
            (1, gs[0].request_slot, k == 3),
            "record {k}"
        );
        x.hand_out();
    }
    let got = listen(&mut gs[0]);
    assert!(x.back().expect("nothing is on its way").is_empty());
    let all = usize::try_from(two_gpus::PAGES).expect("a pool");
    assert_eq!(
        x.served.look().free_page_count(0),
        Some(all),
        "its pages came back"
    );
    x.served.shutdown();
    x.served.close().expect("the close");
    got
}

fn first_tokens(row: u64) -> Vec<i64> {
    (0..4).map(|k| token(0, k, row)).collect()
}

#[test]
fn one_request_to_its_end() {
    alone("one_request_to_its_end", || {
        assert_eq!(one_request(&ONE, None), (first_tokens(0), Some("done")));
        assert_eq!(
            one_request(&TWO, None),
            (first_tokens(0), Some("done")),
            "two GPUs"
        );
    });
}

/// The control: a sampler that leaves the token of the step before is heard.
#[test]
fn a_token_of_the_step_before_is_noticed() {
    alone("a_token_of_the_step_before_is_noticed", || {
        assert_ne!(
            one_request(&ONE, Some(Mistake::KeepsTheLast)).0,
            first_tokens(0)
        );
    });
}

/// **Each refusal by its name, and none asks a GPU anything**: the requests then go on as if
/// nothing had been asked.
#[test]
fn a_refused_call_changes_nothing() {
    alone("a_refused_call_changes_nothing", || {
        let mut x = open(&ONE);
        // The first request's next token fills its page of 16 cells.
        let prompt: Vec<u32> = (5..20).collect();
        let mut gs = [admit(&mut x, &prompt, 4), admit(&mut x, &[8, 9], 4)];
        x.send(&mut gs, &[(0, 15), (1, 2)])
            .unwrap_or_else(|_| panic!("the prompts"));
        let _sent = take_calls();
        let one = x.plan(&[1]);
        let go = |x: &mut DrivenSession<'_>, plan: u32, takes: &[u32]| {
            x.call(|o, s| o.submit_batch(s, plan, takes))
        };
        assert!(
            matches!(
                go(&mut x, one, &[1, 0]),
                Err(BatchRefusal::Row(SubmitRefusal::Full))
            ),
            "no second record"
        );
        assert!(take_calls().is_empty(), "a refusal asks no GPU");

        assert_eq!(x.back().expect("the tokens").len(), 2);
        x.hand_out();
        let _the_wait = take_calls();
        assert!(
            matches!(
                go(&mut x, one, &[1]),
                Err(BatchRefusal::Row(SubmitRefusal::Takes))
            ),
            "one entry for two request slots"
        );
        assert!(
            matches!(
                go(&mut x, one, &[0, 0]),
                Err(BatchRefusal::Row(SubmitRefusal::Takes))
            ),
            "nobody runs"
        );
        assert!(
            matches!(
                go(&mut x, one, &[2, 0]),
                Err(BatchRefusal::Row(SubmitRefusal::Row(0)))
            ),
            "two steps, and one token is there"
        );
        x.request_slots.has_room(gs[1].request_slot, 0);
        let two = x.plan(&[1, 1]);
        assert!(
            matches!(
                go(&mut x, two, &[1, 1]),
                Err(BatchRefusal::Row(SubmitRefusal::Row(1)))
            ),
            "a client without room"
        );
        x.request_slots.has_room(gs[1].request_slot, u32::MAX);
        // Only a serving plan takes a record: the load plan and an update plan are of the wrong
        // kind, and the last number is no plan.
        let (plans, load) = (&ONE.plans().plans, ONE.load().expect("a load plan"));
        let update = plans
            .iter()
            .position(|p| matches!(p.role, PlanRole::Update { .. }))
            .expect("an update plan");
        for (plan, want) in [
            (load, CallRefusal::BadBinding),
            (update, CallRefusal::BadBinding),
            (usize::MAX, CallRefusal::OutOfRange),
        ] {
            let plan = u32::try_from(plan).unwrap_or(u32::MAX);
            assert_eq!(
                refused(go(&mut x, plan, &[1, 0])),
                Some(want),
                "plan {plan}"
            );
        }
        let root = gs[0].root;
        let drops =
            |x: &mut DrivenSession<'_>, step: StepName| why(x.call(|o, _| o.drop_step(step)));
        assert_eq!(
            drops(
                &mut x,
                StepName {
                    session: root.session + 1,
                    ..root
                }
            ),
            Some(CallRefusal::OtherSession)
        );
        assert_eq!(
            drops(
                &mut x,
                StepName {
                    generation: root.generation + 1,
                    ..root
                }
            ),
            Some(CallRefusal::NotLive)
        );
        assert_eq!(
            x.call(|o, s| o.try_allocate_pages(s, gs[0].request_slot, &[0, 1], (1, 1))),
            None,
            "a store that is none"
        );
        assert_eq!(
            x.call(|o, s| o.try_allocate_pages(s, u16::MAX, &[0], (1, 1))),
            None,
            "a request slot that is none"
        );
        assert!(take_calls().is_empty(), "a refusal asks no GPU");

        // Nothing was lost: both go on, and hear their own tokens.
        x.send(&mut gs, &[(0, 1), (1, 1)])
            .unwrap_or_else(|_| panic!("the next record"));
        x.back().expect("its tokens");
        x.hand_out();
        for (r, g) in (0..).zip(&mut gs) {
            assert_eq!(listen(g), (vec![token(0, 0, r), token(0, 1, r)], None));
        }
        assert!(x
            .call(|o, _| o.end_request(gs[0].name, RequestEndReason::Cancelled))
            .is_none());
        assert_eq!(listen(&mut gs[0]), (vec![], Some("cancelled")));
        x.served.shutdown();
        assert_eq!(listen(&mut gs[1]), (vec![], Some("shutdown")));
        x.served.close().expect("the close");
    });
}

/// Checks that `e` stopped the session with the planted device fault and that the session keeps
/// that reason, and gives the index of the GPU that it names.
fn stopped_at(x: &DrivenSession<'_>, e: CallErr) -> usize {
    let CallErr::Stopped(why) = e else {
        panic!("the call did not stop the session: {e:?}")
    };
    assert_eq!(
        x.served.look().broken(),
        Some(why),
        "the call's answer is the reason that the session keeps"
    );
    let SessionFault::Device(at) = why else {
        panic!("no device's fault: {why:?}")
    };
    assert_eq!(
        (at.fault.origin, at.fault.driver_code),
        (FaultOrigin::Driver, faults::FAILED)
    );
    at.device
}

/// A wait fails while a record is on its way: the session stops, every call says so, the client's
/// stream ends with the fault, and the session still closes.
fn a_fault(small: &'static Small, gpu: i32) {
    let mut x = open(small);
    let mut gs = [admit(&mut x, &[5, 6, 7], 4)];
    x.send(&mut gs, &[(0, 3)])
        .unwrap_or_else(|_| panic!("the prompt"));
    x.back().expect("its first token");
    x.send(&mut gs, &[(0, 1)])
        .unwrap_or_else(|_| panic!("the next record"));
    faults::fail(gpu, Fault::EventWait, 0);
    let waited = x.back().expect_err("the wait fails");
    assert_eq!(
        i32::try_from(stopped_at(&x, waited)),
        Ok(gpu),
        "the wait names its GPU"
    );
    let first = x.served.look().broken();
    let _the_wait = take_calls();
    assert_eq!(why(x.back()), Some(CallRefusal::Faulted));
    let sent = x.call(|o, s| o.submit_batch(s, 1, &[1]));
    assert!(matches!(
        sent,
        Err(BatchRefusal::Row(
            SubmitRefusal::Full | SubmitRefusal::Engine(CallErr::Refused(CallRefusal::Faulted))
        ))
    ));
    assert_eq!(
        why(x.call(|o, _| o.drop_step(gs[0].root))),
        Some(CallRefusal::Faulted)
    );
    assert!(x.served.look().shape().is_none());
    let mut late = x.served.ask(request(&[1], 1, None));
    assert!(
        x.call(|o, _| o.admit_waiting()).requests.is_empty(),
        "a stopped session lets nobody in"
    );
    assert!(take_calls().is_empty(), "a stopped session asks no GPU");
    x.served.shutdown();
    assert_eq!(
        x.served.look().broken(),
        first,
        "a later stop leaves the first reason"
    );
    assert!(matches!(late.take(), Some(Err(_))), "who waits is told");
    let (tokens, end) = listen(&mut gs[0]);
    assert!(
        tokens.len() <= 1 && end == Some("fault"),
        "{tokens:?}, {end:?}"
    );
    x.served
        .close()
        .unwrap_or_else(|f| panic!("GPU {gpu}, the close: {f:?}"));
}

#[test]
fn a_failed_wait_stops_the_session() {
    alone("a_failed_wait_stops_the_session", || {
        a_fault(&ONE, 0);
        for gpu in [0, 1] {
            a_fault(&TWO, gpu);
        }
    });
}

/// A close whose wait for GPU 1 fails, of a session that a failed wait for GPU 0 `stopped` before,
/// or that ran well. The close says its own fault and that it was GPU 1; the session keeps its own
/// reason, whatever a later stop says. A GPU that was given up opens no more, and each test has its
/// own GPUs, so a test closes one session.
fn a_failed_close(stopped: bool) {
    let mut x = open(&TWO);
    let mut gs = [admit(&mut x, &[5, 6, 7], 4)];
    x.send(&mut gs, &[(0, 3)])
        .unwrap_or_else(|_| panic!("the prompt"));
    if stopped {
        faults::fail(0, Fault::EventWait, 0);
        let waited = x.back().expect_err("the wait fails");
        assert_eq!(stopped_at(&x, waited), 0);
    } else {
        x.back().expect("its first token");
    }
    let first = x.served.look().broken();
    x.served.shutdown();
    assert_eq!(
        x.served.look().broken(),
        first.or(Some(SessionFault::GivenUp)),
        "the first reason stays"
    );
    faults::fail(1, Fault::StreamWait, 0);
    let closed = x.served.close();
    let Err(SessionFault::Device(at)) = closed else {
        panic!("the close: {closed:?}")
    };
    assert_eq!(
        (at.device, at.fault.origin, at.fault.driver_code),
        (1, FaultOrigin::Driver, faults::FAILED)
    );
}

#[test]
fn a_close_that_fails_after_a_clean_run_says_its_fault() {
    alone(
        "a_close_that_fails_after_a_clean_run_says_its_fault",
        || a_failed_close(false),
    );
}

#[test]
fn a_close_that_fails_after_a_fault_leaves_the_first_reason() {
    alone(
        "a_close_that_fails_after_a_fault_leaves_the_first_reason",
        || a_failed_close(true),
    );
}

/// **A record that GPU 1 fails stops the session with that fault, and says that it was GPU 1**: a
/// copy of the record, and the launch of its graph.
#[test]
fn a_failed_submission_stops_the_session_with_its_fault() {
    alone(
        "a_failed_submission_stops_the_session_with_its_fault",
        || {
            for call in [Fault::GraphLaunch, Fault::Copy] {
                let mut x = open(&TWO);
                let mut gs = [admit(&mut x, &[5, 6, 7], 4)];
                x.send(&mut gs, &[(0, 3)])
                    .unwrap_or_else(|_| panic!("the prompt"));
                x.back().expect("its first token");
                faults::fail(1, call, 0);
                let Err(BatchRefusal::Row(SubmitRefusal::Engine(e))) = x.send(&mut gs, &[(0, 1)])
                else {
                    panic!("{call:?}: it went")
                };
                assert_eq!(stopped_at(&x, e), 1, "{call:?}");
                let _the_half = take_calls();
                assert_eq!(
                    why(x.call(|o, _| o.wait_for(InvocationId(0)))),
                    Some(CallRefusal::Faulted)
                );
                assert!(take_calls().is_empty(), "a stopped session asks no GPU");
                x.served.shutdown();
                x.served
                    .close()
                    .unwrap_or_else(|f| panic!("{call:?}, the close: {f:?}"));
            }
        },
    );
}

/// **A request that can never fit is refused when it is submitted.** One place more than the pool,
/// or its row of the block table, holds is `TooLarge` with both numbers and lets nobody in. A
/// request for exactly that many runs alone to its end, and has every page; one more is not there.
#[test]
fn a_request_is_admitted_only_if_its_pages_can_fit() {
    alone("a_request_is_admitted_only_if_its_pages_can_fit", || {
        let limit = Served::most_places(&ONE).expect("a limit");
        let rows = u32::try_from(limit).expect("a length");
        let mut x = DrivenSession::open(&ONE, limit).unwrap_or_else(|e| panic!("{e}"));
        let prompt = vec![5; rows as usize];
        let mut over = x.served.ask(request(&prompt, 2, None));
        assert!(
            x.call(|o, _| o.admit_waiting()).requests.is_empty(),
            "it takes no place"
        );
        let told = over.take().expect("an answer").map(drop);
        assert!(
            matches!(told, Err(SubmitError::TooLarge { asked, limit: l }) if (asked, l) == (limit + 1, limit))
        );

        let mut gs = [admit(&mut x, &prompt, 1)];
        while gs[0].place < rows {
            x.send(&mut gs, &[(0, 64)])
                .unwrap_or_else(|_| panic!("a record at {}", gs[0].place));
            let back = x.back().expect("it comes back");
            assert_eq!(back[0].over, gs[0].place == rows, "at {}", gs[0].place);
        }
        x.hand_out();
        assert_eq!(
            (gs[0].pages, listen(&mut gs[0]).0.len()),
            (rows / 16, 1),
            "every page that a request can have"
        );
        x.served.shutdown();
        x.served.close().expect("the close");
    });
}

/// **A pass on any plan of a session without one that only proposes is refused by name**, asks no
/// GPU and changes nothing: after each record of a request, on every plan and on one that is none,
/// with the token that was just told.
#[test]
fn a_session_without_a_proposing_plan_refuses_every_pass() {
    alone(
        "a_session_without_a_proposing_plan_refuses_every_pass",
        || {
            let plans = u32::try_from(ONE.data().plans.len()).expect("few plans");
            let mut x = open(&ONE);
            let mut gs = [admit(&mut x, &[5, 6, 7], 3)];
            for k in 0..3 {
                let sent = x
                    .send(&mut gs, &[(0, if k == 0 { 3 } else { 1 })])
                    .unwrap_or_else(|_| panic!("record {k}"));
                let told = x.back().expect("its token")[0].tokens[0];
                let _before = take_calls();
                for plan in 0..=plans {
                    let words = vec![AskedWord::Number(told.into())];
                    let runs = [AskedRun {
                        buffer: 0,
                        kind: WordKindData::U32,
                        words,
                    }];
                    let want = if plan == plans {
                        CallRefusal::OutOfRange
                    } else {
                        CallRefusal::BadBinding
                    };
                    let asked = x.call(|o, _| {
                        o.propose(plan, sent, &[], &runs, &[], &mut FactScratch::new())
                    });
                    assert_eq!(why(asked), Some(want), "record {k}, plan {plan}");
                }
                assert!(take_calls().is_empty(), "a refusal asks no GPU");
                assert!(
                    x.served.look().proposals(sent).is_none(),
                    "a serving record leaves no proposals"
                );
                x.hand_out();
            }
            assert_eq!(
                listen(&mut gs[0]),
                ((0..3).map(|k| token(0, k, 0)).collect(), Some("done"))
            );
            x.served.shutdown();
            x.served.close().expect("the close");
        },
    );
}

/// A session's names are refused by the next one.
#[test]
fn a_session_knows_its_names() {
    alone("a_session_knows_its_names", || {
        let mut x = open(&ONE);
        let g = admit(&mut x, &[5], 2);
        x.served.shutdown();
        x.served.close().expect("the close");
        let mut y = open(&ONE);
        assert!(!y.served.look().is_live(g.name));
        assert!(y
            .call(|o, _| o.end_request(g.name, RequestEndReason::Cancelled))
            .is_none());
        y.served.shutdown();
        y.served.close().expect("the close");
    });
}
