//! **Several requests of the block model in one record, chosen by Coral's own batch scheduler.**
//! Prompts and rounds have a plan each, and the scheduler is told what the planner says of them.
//! Every client's answer is held after every round against the program that serves one request
//! alone. The weights are made up and the device is simulated: a test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_server_scheduling_policy::Knobs;
use coral_frontend_traits::{EngineClient, OutputStream};
use coral_server_startup::{policy::PlanLimits, sizes};
use coral_server_worker::wire::{
    EndWire, IntKind, NamedTensorWire, RequestWire, StreamItemWire, TensorCodecWire, TensorDataWire,
};
use coral_server_worker::{standard_engine, BatchScheduler, RequestQueue, ServedEngine};
use external_block_run::answers::{kept_answers, schedule};
use external_block_run::several::{model, planned, plans, table, try_open, PAGE_ROWS, TOGETHER};
use external_block_run::words;
use std::time::{Duration, Instant};

const PLACES: u64 = 12;
const PAGES: u64 = 24;

/// What each plan takes, as the planner says and the shared start of a server tells the scheduler.
fn limits() -> Vec<Option<PlanLimits>> {
    let (m, nodes) = model(PLACES, true);
    let made = plans(&m, &nodes, PLACES, PAGES).unwrap_or_else(|e| panic!("the plans: {e:?}"));
    sizes(&made.uses().unwrap_or_else(|e| panic!("their uses: {e}")))
}

/// **One plan takes prompts alone, and one what comes behind them alone**: the first gives the host
/// nothing, and the host gives the second no token of a prompt, which is in the pages.
#[test]
fn a_plan_takes_prompts_or_rounds_and_none_takes_both() {
    let kinds: Vec<_> = limits()
        .iter()
        .flatten()
        .map(|p| {
            let kind = (p.takes_prompts, p.takes_silent_steps, p.takes_answers);
            (p.max_requests, p.max_steps, kind)
        })
        .collect();
    let (prompts, rounds) = ((true, true, false), (false, false, true));
    assert_eq!(kinds.len(), 2, "{kinds:?}");
    assert!(kinds.contains(&(TOGETHER, 18, prompts)), "{kinds:?}");
    assert!(kinds.contains(&(TOGETHER, TOGETHER, rounds)), "{kinds:?}");
}

fn request(prompt: &[i64]) -> RequestWire {
    let data = TensorDataWire {
        codec: TensorCodecWire::Int(IntKind::U32),
        shape: vec![prompt.len() as u64],
        bytes: prompt
            .iter()
            .flat_map(|w| (*w as u32).to_le_bytes())
            .collect(),
    };
    RequestWire {
        inputs: vec![NamedTensorWire {
            name: "prompt".into(),
            data,
        }],
        params: vec![],
        rule: 0,
        label: 0,
    }
}

/// The answer after the first round.
fn first_round(stream: &mut impl OutputStream) -> Vec<i64> {
    let until = Instant::now() + Duration::from_secs(20);
    loop {
        match stream.try_next() {
            Some(StreamItemWire::Chunk(c)) => return words(&c.data.bytes),
            Some(StreamItemWire::End(end)) => panic!("{end:?} before a round"),
            None => assert!(Instant::now() < until, "no round in 20 s"),
        }
        std::thread::sleep(Duration::from_micros(50));
    }
}

/// The answer after each round, and how the stream ended.
fn heard(stream: &mut impl OutputStream) -> (Vec<Vec<i64>>, EndWire) {
    let (mut rounds, until) = (vec![], Instant::now() + Duration::from_secs(20));
    loop {
        match stream.try_next() {
            Some(StreamItemWire::Chunk(c)) => rounds.push(words(&c.data.bytes)),
            Some(StreamItemWire::End(end)) => return (rounds, end),
            None => {
                assert!(Instant::now() < until, "no end in 20 s, after {rounds:?}");
                std::thread::sleep(Duration::from_micros(200));
            }
        }
    }
}

/// The scheduler and its loop over a session of the model.
fn served() -> ServedEngine<impl RequestQueue> {
    let of = planned(PLACES, true, PAGES).unwrap_or_else(|e| panic!("the plans: {e}"));
    let mut session = try_open(of, table).unwrap_or_else(|e| panic!("no session: {e:?}"));
    let longest = session.model_info().expect("a model").max_request_tokens;
    let knobs = Knobs {
        chunk: 18,
        page: PAGE_ROWS as u32,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 1,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: longest as u32,
        pages: PAGES as u32,
        window: None,
    };
    let scheduler = BatchScheduler::new(limits(), knobs, TOGETHER as u16)
        .and_then(|s| s.opened(&mut session))
        .unwrap_or_else(|why| panic!("no scheduler: {why}"));
    ServedEngine::start(5, |handle| standard_engine(session, scheduler, handle))
        .unwrap_or_else(|why| panic!("no engine: {why}"))
}

/// The number that the scheduler counted as `name`, of all reasons.
fn counted(engine: &impl EngineClient, name: &str) -> u64 {
    let of = engine.counts().into_iter().filter(|c| c.name == name);
    of.map(|c| c.value).sum()
}

/// **Five clients at once share the records of rounds**, and each gets the reference's answer after
/// every round. They take fewer records than one request a record would.
#[test]
fn five_clients_share_records_and_each_gets_the_references_answer() {
    let (engine, all) = (served(), kept_answers(PLACES));
    std::thread::scope(|s| {
        for case in &all {
            let engine = &engine;
            s.spawn(move || {
                let mut stream = engine.submit(request(&case.prompt)).expect("it is let in");
                assert_eq!(
                    heard(&mut stream),
                    (case.after.clone(), EndWire::Done),
                    "{:?}",
                    case.prompt
                );
            });
        }
    });
    let sent = counted(&engine, "records_sent");
    let alone = all.len() as u64 * (1 + schedule(PLACES).len() as u64);
    println!("{sent} records, one by one {alone}");
    assert!(sent < alone, "{sent} of {alone}: no record was shared");
    assert_eq!(counted(&engine, "records_refused"), 0);
}

/// **A prompt that comes while others are between two rounds**: it goes in by a record of its own,
/// and no record that the scheduler makes is refused. The first client has had its first round when
/// the second one asks, and so on, twenty times over.
#[test]
fn a_prompt_that_comes_between_two_rounds_goes_in_by_itself() {
    let (engine, all) = (served(), kept_answers(PLACES));
    for n in 0..20 {
        let these = [n % 5, (n + 1) % 5, (n + 3) % 5].map(|i| &all[i]);
        let mut streams = vec![];
        for case in these {
            let mut stream = engine.submit(request(&case.prompt)).expect("it is let in");
            let first = first_round(&mut stream);
            streams.push((case, first, stream));
        }
        for (case, first, mut stream) in streams {
            let (rest, end) = heard(&mut stream);
            let got: Vec<_> = std::iter::once(first).chain(rest).collect();
            assert_eq!((got, end), (case.after.clone(), EndWire::Done), "{n}");
        }
    }
    let sent = counted(&engine, "records_sent");
    let alone = 20 * 3 * (1 + schedule(PLACES).len() as u64);
    println!("{sent} records, one by one {alone}");
    assert!(sent < alone, "{sent} of {alone}: the requests never met");
    assert_eq!(counted(&engine, "records_refused"), 0);
}
