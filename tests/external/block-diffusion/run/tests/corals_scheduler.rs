//! **The model behind Coral's own batch scheduler and serving loop**, one request a record. The
//! scheduler is told what the model's planner says of its plans, and nothing of rounds: a round is
//! one step of its request. Every client's answer is held after every round against the separate
//! program's. The weights are made up and the device is simulated: a test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_frontend_traits::{EngineClient, EngineCount, OutputStream};
use coral_server_worker::wire::{
    EndWire, IntKind, NamedTensorWire, RequestWire, StreamItemWire, SubmitErrorWire,
    TensorCodecWire, TensorDataWire,
};
use external_block_run::answers::{answers, schedule};
use external_block_run::served::{served, LONGEST, PLACES};
use external_block_run::words;
use std::time::{Duration, Instant};

/// A request for the answer to `prompt`. It has no setting: how long an answer is, the model says.
fn request(prompt: &[i64]) -> RequestWire {
    RequestWire {
        inputs: vec![NamedTensorWire {
            name: "prompt".into(),
            data: TensorDataWire {
                codec: TensorCodecWire::Int(IntKind::U32),
                shape: vec![prompt.len() as u64],
                bytes: prompt
                    .iter()
                    .flat_map(|w| (*w as u32).to_le_bytes())
                    .collect(),
            },
        }],
        params: vec![],
        rule: 0,
        label: 0,
    }
}

/// The next item of a stream.
fn next(stream: &mut impl OutputStream) -> StreamItemWire {
    let until = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(item) = stream.try_next() {
            return item;
        }
        assert!(Instant::now() < until, "nothing came in 20 s");
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// The answer after each round, and how the stream ended.
fn heard(stream: &mut impl OutputStream) -> (Vec<Vec<i64>>, EndWire) {
    let mut rounds = vec![];
    loop {
        match next(stream) {
            StreamItemWire::Chunk(c) => rounds.push(words(&c.data.bytes)),
            StreamItemWire::End(end) => return (rounds, end),
        }
    }
}

/// The number that the scheduler counted as `name`, of all reasons.
fn counted(counts: &[EngineCount], name: &str) -> u64 {
    let of = counts.iter().filter(|c| c.name == name);
    of.map(|c| c.value).sum()
}

/// **Five clients at once, and each gets the reference's answer after every round.** A record for
/// each prompt and each round, and none more.
#[test]
fn five_clients_get_the_references_answer_after_every_round() {
    let engine = served(LONGEST.into());
    let all = answers(PLACES);
    assert_eq!(all.len(), 5);
    std::thread::scope(|s| {
        for case in &all {
            let engine = &engine;
            s.spawn(move || {
                let mut stream = engine.submit(request(&case.prompt)).expect("it is let in");
                let got = heard(&mut stream);
                assert_eq!(
                    got,
                    (case.after.clone(), EndWire::Done),
                    "{:?}",
                    case.prompt
                );
            });
        }
    });
    let (clients, rounds) = (all.len() as u64, schedule(PLACES).len() as u64);
    let counts = engine.counts();
    assert_eq!(counted(&counts, "records_sent"), clients * (1 + rounds));
}

/// **One client hangs up after its first round.** The next in line gets its whole answer, and so
/// does one that asks later.
#[test]
fn a_client_that_hangs_up_leaves_the_next_ones_their_answers() {
    let engine = served(LONGEST.into());
    let all = answers(PLACES);
    let mut leaves = engine
        .submit(request(&all[4].prompt))
        .expect("it is let in");
    let mut stays = engine
        .submit(request(&all[1].prompt))
        .expect("it is let in");
    assert!(matches!(next(&mut leaves), StreamItemWire::Chunk(_)));
    drop(leaves);
    assert_eq!(heard(&mut stays), (all[1].after.clone(), EndWire::Done));
    let mut later = engine
        .submit(request(&all[2].prompt))
        .expect("it is let in");
    assert_eq!(heard(&mut later), (all[2].after.clone(), EndWire::Done));
}

/// **The server's limit**: a request whose prompt and rounds are more than it takes is refused with
/// both numbers, and one that comes to exactly as many gets its answer.
#[test]
fn a_request_over_the_limit_is_refused_and_one_at_it_is_served() {
    let all = answers(PLACES);
    let (short, long) = (&all[1], &all[4]);
    let steps = |prompt: &[i64]| (prompt.len() + schedule(PLACES).len()) as u64;
    let (limit, asked) = (steps(&short.prompt), steps(&long.prompt));
    assert!(limit < asked);
    let engine = served(limit);
    assert_eq!(
        engine.submit(request(&long.prompt)).err(),
        Some(SubmitErrorWire::TooLarge { asked, limit })
    );
    let mut fits = engine.submit(request(&short.prompt)).expect("it is let in");
    assert_eq!(heard(&mut fits), (short.after.clone(), EndWire::Done));
}
