//! The model of three values from prompt to token through the start that a server uses, on the CPU,
//! against the 64-bit reference of `reference/three_values.py`, which keeps a plain list of all
//! values, has no state and knows nothing of Coral. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tcb::digest::sha256;
use external_state_session::{reference, take_the_second, Three};
use rwkv7_run::served::{start, Client, Server, Tiny};
use rwkv7_run::watch::{logits, plant, Fault};
use serde_json::Value;

/// How far a logit may be from the reference's: the kernels store 32-bit numbers. The reference's
/// tokens lead by 0.015 or more.
const NEAR: f64 = 1e-4;

/// All six prompts. Two of them are shorter than the three steps that the model reads back, so
/// their first steps find fewer values than they read.
const ALL: [usize; 6] = [0, 1, 2, 3, 4, 5];

struct Case {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    /// The tokens of the model that reads two steps back in place of three.
    second: Vec<u32>,
    first: Vec<f64>,
    last: Vec<f64>,
}

fn cases() -> Vec<Case> {
    let ids = |v: &Value| {
        v.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("an id") as u32)
            .collect()
    };
    let row = |v: &Value| {
        v.as_array()
            .expect("a row")
            .iter()
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let of = |c: &Value| Case {
        prompt: ids(&c["prompt"]),
        tokens: ids(&c["tokens"]),
        second: ids(&c["far_tokens"]),
        first: row(&c["first_logits"]),
        last: row(&c["last_logits"]),
    };
    reference()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(of)
        .collect()
}

fn server(slots: u32) -> Server<Three> {
    start::<Three, _, _>(slots, |c| assert!(c.stores.is_empty()))
        .unwrap_or_else(|n| panic!("no start: {:?}", n.why))
}

fn ask(server: &mut Server<Three>, c: &Case) -> Client {
    server
        .ask(&c.prompt, c.tokens.len() as u32)
        .expect("it is not refused")
}

/// Runs `of` at once with room for `slots`. What each heard, all of them with a right end.
fn heard(slots: u32, of: &[usize]) -> Vec<Vec<u32>> {
    let all = cases();
    let mut server = server(slots);
    let mut asked: Vec<Client> = of.iter().map(|c| ask(&mut server, &all[*c])).collect();
    server.whole(&mut asked);
    server.close();
    asked
        .iter()
        .map(Client::heard)
        .map(|(tokens, ended)| if ended { tokens } else { panic!("no end") })
        .collect()
}

/// Whether each of `of` heard its own tokens.
fn check_own_tokens(slots: u32, of: &[usize]) -> Vec<bool> {
    let all = cases();
    heard(slots, of)
        .into_iter()
        .zip(of)
        .map(|(tokens, at)| tokens == all[*at].tokens)
        .collect()
}

fn far(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - y).abs())
        .fold(0.0, f64::max)
}

/// The weights here are the numbers that the reference ran on.
#[test]
fn the_weights_are_the_references() {
    let mut sources = Three::model().expect("a model").reference.data.weights;
    sources.sort_by(|a, b| a.tensors[0].name.cmp(&b.tensors[0].name));
    let bytes = sources.iter().flat_map(|w| {
        let t = &w.tensors[0];
        let of = Three::numbers(&t.name, t.shape.iter().product());
        t.name
            .bytes()
            .chain([0])
            .chain(of.into_iter().flat_map(f32::to_le_bytes))
            .collect::<Vec<u8>>()
    });
    let digest: String = sha256(&bytes.collect::<Vec<u8>>())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(reference()["weights_sha256"], digest);
}

/// Each prompt alone, one after another in one session, so each after the first gets the place of
/// an ended one. Its tokens are the reference's, and so are the logits of its first and its last
/// token.
#[test]
fn a_prompt_alone_hears_the_references_tokens() {
    let mut server = server(1);
    for case in cases() {
        logits();
        let mut alone = [ask(&mut server, &case)];
        server.whole(&mut alone);
        assert_eq!(
            alone[0].heard(),
            (case.tokens.clone(), true),
            "{:?}",
            case.prompt
        );
        // A record that gives no token samples nothing that anybody reads, so the rows are those of
        // the last records.
        let seen = logits();
        let seen = &seen[seen.len() - case.tokens.len()..];
        let (first, last) = (
            far(&seen[0], &case.first),
            far(&seen[seen.len() - 1], &case.last),
        );
        println!(
            "prompt of {}: first {first:.1e}, last {last:.1e}",
            case.prompt.len()
        );
        assert!(first < NEAR && last < NEAR, "{first} {last}");
    }
    server.close();
}

/// Six requests at once with room for three: three wait and get the places of ended ones, while
/// others go on. Each hears its own tokens.
#[test]
fn six_at_once_each_hear_their_own_tokens() {
    assert_eq!(check_own_tokens(3, &ALL), [true; 6]);
}

/// Planted: each step takes the value of two steps before in place of three. All six hear the
/// tokens of the model that does so, which are other ones. So the tokens above depend on the value
/// of exactly three steps before.
#[test]
fn the_value_of_two_steps_before_gives_other_tokens() {
    take_the_second(true);
    let with = heard(3, &ALL);
    assert!(take_the_second(false) > 0, "it struck");
    for (tokens, case) in with.into_iter().zip(cases()) {
        assert_eq!(tokens, case.second);
        assert_ne!(tokens, case.tokens);
    }
}

/// Planted: two requests go on from each other's states. Both hear other tokens.
#[test]
fn another_requests_state_gives_other_tokens() {
    assert_eq!(check_own_tokens(2, &[0, 3]), [true; 2]);
    plant(Fault::Exchanged);
    let with = check_own_tokens(2, &[0, 3]);
    assert!(plant(Fault::None) > 0, "it struck");
    assert_eq!(with, [false; 2]);
}

/// Planted: each token goes on from the state before the last one. All six hear other tokens.
#[test]
fn a_stale_state_gives_other_tokens() {
    plant(Fault::StepOld);
    let with = check_own_tokens(3, &ALL);
    assert!(plant(Fault::None) > 0, "it struck");
    assert_eq!(with, [false; 6]);
}

/// Planted: a request's first token goes on from what the ended request left at its place. Somebody
/// who came later hears other tokens, and nobody of the first three does.
#[test]
fn the_state_of_an_ended_request_gives_other_tokens() {
    plant(Fault::LeftOver);
    let with = check_own_tokens(3, &ALL);
    assert!(plant(Fault::None) > 0, "it struck");
    assert!(
        with[..3] == [true; 3] && with[3..].contains(&false),
        "{with:?}"
    );
}
