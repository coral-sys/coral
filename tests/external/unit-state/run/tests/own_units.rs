//! **A store that hands out its own units, in a session of Coral's**, against the tokens of the
//! 64-bit reference. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::open::SessionConfig;
use coral_server_worker::wire::tensor::of_u32s;
use coral_server_worker::wire::{NamedTensorWire, RequestWire, StatesKept};
use coral_server_worker::{BatchExecutor, Executor, HowMade, RequestQueue};
use external_state_session::preempting::{run_on, Preempting};
use external_state_session::{begun, Three};
use external_unit_state_run::{reference_cases, OwnUnits};
use rwkv7_run::served::{session_of, start, Client, Server, SessionOf, Tiny};

/// The units of the plans, but for the one that nobody has. The largest record has as many
/// requests.
const UNITS: u32 = 4;

/// So many live requests. The request slots stay as many as the scheduler of the harness takes for
/// its own.
fn live(n: u64) -> impl FnOnce(&mut SessionConfig) {
    move |c| c.max_live_requests = n
}

/// The six prompts by a scheduler that preempts, with `slots` at once: what each heard, and how
/// many were taken out.
fn preempted(slots: u16, after: usize, in_prompt: u64) -> (Vec<Vec<u32>>, usize) {
    let (session, plans) =
        session_of::<OwnUnits, _, _>(UNITS, live(3)).unwrap_or_else(|n| panic!("{:?}", n.why));
    let mut scheduler =
        Preempting::new(&session, plans, slots, after).unwrap_or_else(|e| panic!("{e}"));
    scheduler.in_prompt = in_prompt;
    run_on(session, scheduler, &reference_cases().0)
}

/// By the server's own scheduler, three at once in one record, so that units go from one request to
/// the next.
#[test]
fn six_requests_hear_the_references_tokens() {
    let (asked, tokens) = reference_cases();
    let mut server =
        start::<OwnUnits, _, _>(UNITS, live(3)).unwrap_or_else(|n| panic!("{:?}", n.why));
    begun();
    let mut clients: Vec<Client> = asked
        .iter()
        .map(|(prompt, most)| server.ask_until_let_in(prompt, *most))
        .collect();
    server.whole(&mut clients);
    server.close();
    let heard: Vec<_> = clients.iter().map(Client::heard).collect();
    let right: Vec<_> = tokens.into_iter().map(|t| (t, true)).collect();
    assert_eq!(heard, right);
    assert_eq!(begun(), 6, "each began once without a state");
}

/// **The next batch is made ready while the one before it runs**, over a store that finds its units
/// itself as over Coral's own, whose units the request slots have: the same number of batches, and
/// more than none. A store whose actions did not outlive the wait would have each batch made after
/// it (`Looked`).
#[test]
fn batches_are_made_ready_before_the_wait() {
    let own = start::<OwnUnits, _, _>(UNITS, live(3)).unwrap_or_else(|n| panic!("{:?}", n.why));
    let coral = start::<Three, _, _>(UNITS, live(3)).unwrap_or_else(|n| panic!("{:?}", n.why));
    let (own, coral) = (how_made(own), how_made(coral));
    println!("made ready before the wait, only looked up: {own:?} over its own units, {coral:?} at the request slots");
    assert!(own.0 > 0, "no batch was made ready before the wait");
    assert_eq!(own, coral);
}

/// Serves the six prompts, each with the reference's tokens. How many batches were made ready
/// before the wait, and how many were only looked up there.
fn how_made<M: Tiny>(mut server: Server<M>) -> (u64, u64) {
    let (asked, tokens) = reference_cases();
    let mut clients: Vec<Client> = asked
        .iter()
        .map(|(prompt, most)| server.ask_until_let_in(prompt, *most))
        .collect();
    server.whole(&mut clients);
    let heard: Vec<_> = clients.iter().map(Client::heard).collect();
    let right: Vec<_> = tokens.into_iter().map(|t| (t, true)).collect();
    assert_eq!(heard, right);
    let counts = server.counts();
    server.close();
    (
        counts.made.of(HowMade::Closed),
        counts.made.of(HowMade::Looked),
    )
}

/// It goes on under a new number, and that run takes in the prompt and the tokens given.
#[test]
fn a_request_preempted_after_tokens_goes_on_under_a_new_number() {
    let tokens = reference_cases().1;
    for (slots, after) in [(1, 1), (1, 5), (3, 2)] {
        begun();
        assert_eq!(preempted(slots, after, 0), (tokens.clone(), 6));
        assert_eq!(begun(), 12, "each began twice without a state");
    }
}

/// It keeps its number, and its unit still has a step when its first one comes again.
#[test]
fn a_request_taken_out_in_its_prompt_begins_anew_under_its_number() {
    let (asked, tokens) = reference_cases();
    let long = asked.iter().filter(|(prompt, _)| prompt.len() > 1).count();
    assert!(long > 0, "some prompt is longer than one step");
    begun();
    assert_eq!(preempted(2, usize::MAX, 1), (tokens, long));
    assert_eq!(begun(), 6 + long);
}

fn refused(edit: impl FnOnce(&mut SessionConfig)) -> String {
    match session_of::<OwnUnits, _, _>(UNITS, edit) {
        Ok(_) => "it started".into(),
        Err(n) => format!("{:?}", n.why),
    }
}

/// Four places for four live requests: the last one could not be given a second number.
#[test]
fn a_session_without_a_place_to_spare_is_refused_at_the_start() {
    let why = refused(live(4));
    assert!(
        why.contains("no place beside those of the live requests"),
        "{why}"
    );
}

/// The first two steps of a prompt, the second submitted while the first is in flight: what the
/// session said to the second.
fn two_steps_in_flight<S: BatchExecutor>(mut session: S) -> Result<(), String> {
    let named = |name: &str, w: &[u32]| NamedTensorWire {
        name: name.into(),
        data: of_u32s(w),
    };
    let _answer = session.intake().ok_or("no queue")?.ask(RequestWire {
        inputs: vec![named("prompt", &[1, 2, 3])],
        params: vec![
            named("max_new", &[1]),
            named("sampling", &[0, 0, 1f32.to_bits(), 0]),
        ],
        rule: 0,
        label: 0,
    });
    let root = *session
        .admit_waiting()
        .roots()
        .first()
        .ok_or("not let in")?;
    let mut active = session
        .new_active_requests(2, 3, 3, 1 << 15)
        .ok_or("no request slots")?;
    let slot = session
        .try_admit_request(&mut active, root, 1)
        .ok_or("no request slot")?;
    if session
        .try_allocate_pages(&mut active, slot, &[], (1, 1))
        .is_none()
    {
        return Err("no place".into());
    }
    let mut ends = vec![];
    // Plan 1 is the smallest that serves: plan 0 loads the weights.
    let mut step = |session: &mut S| {
        let sent = session.submit_batch(&mut active, 1, &[1], &mut ends);
        sent.map(|_| ()).map_err(|e| format!("{e:?}"))
    };
    step(&mut session).map_err(|e| format!("the first step: {e}"))?;
    step(&mut session)
}

/// Coral's own store takes the second step while the first is in flight, and this one would not:
/// the session that could ask it so does not start.
#[test]
fn two_submissions_in_flight_are_refused_at_the_start() {
    let two = |c: &mut SessionConfig| {
        c.max_live_requests = 3;
        c.max_submissions_in_flight = 2;
    };
    let (coral, _): (SessionOf<Three>, _) =
        session_of::<Three, _, _>(UNITS, two).unwrap_or_else(|n| panic!("{:?}", n.why));
    assert_eq!(two_steps_in_flight(coral), Ok(()));
    match session_of::<OwnUnits, _, _>(UNITS, two) {
        Ok((session, _)) => panic!("it started: {:?}", two_steps_in_flight(session)),
        Err(n) => {
            let why = format!("{:?}", n.why);
            assert!(why.contains("takes one submission in flight"), "{why}");
        }
    }
}

/// The session says it before it looks for pages, which this model has none of.
#[test]
fn a_prefix_cache_is_refused_by_name() {
    let (mut session, _) =
        session_of::<OwnUnits, _, _>(UNITS, live(3)).unwrap_or_else(|n| panic!("{:?}", n.why));
    let mut active = session
        .new_active_requests(1, 3, 3, 1 << 15)
        .expect("request slots");
    let how = StatesKept {
        tokens_between_states: 0,
        lookback: 1,
        max_pages_searched: 1,
        prompt_ends_offloaded: false,
    };
    let why = session
        .enable_prefix_reuse(&mut active, how)
        .expect_err("refused");
    assert!(why.contains("hands out its own units"), "{why}");
}
