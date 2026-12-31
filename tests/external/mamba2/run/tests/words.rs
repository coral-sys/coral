//! Mamba-2 from prompt to token through the start that a server uses, on the CPU, against the
//! 64-bit reference of `reference/tiny_mamba2.py`, which keeps no state and knows nothing of Coral.
//! A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tcb::digest::sha256;
use mamba2_run::{reference, window_off, Mamba};
use rwkv7_run::served::{start, Client, Server, Tiny};
use rwkv7_run::watch::{logits, plant, Fault};
use serde_json::Value;
use std::sync::atomic::Ordering;

/// How far a logit may be from the reference's: the kernels store 32-bit numbers. The reference's
/// tokens lead by 0.029 or more.
const NEAR: f64 = 1e-4;

struct Case {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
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

fn server(slots: u32) -> Server<Mamba> {
    start::<Mamba, _, _>(slots, |c| assert!(c.stores.is_empty()))
        .unwrap_or_else(|n| panic!("no start: {:?}", n.why))
}

fn ask(server: &mut Server<Mamba>, c: &Case) -> Client {
    server
        .ask(&c.prompt, c.tokens.len() as u32)
        .expect("it is not refused")
}

/// Runs `of` at once with room for `slots`, and says of each if it heard the reference's tokens and
/// a right end.
fn heard(slots: u32, of: &[usize]) -> Vec<bool> {
    let all = cases();
    let mut server = server(slots);
    let mut asked: Vec<Client> = of.iter().map(|c| ask(&mut server, &all[*c])).collect();
    server.whole(&mut asked);
    server.close();
    asked
        .iter()
        .zip(of)
        .map(|(c, at)| c.heard() == (all[*at].tokens.clone(), true))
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
    let mut sources = Mamba::model().expect("a model").reference.data.weights;
    sources.sort_by(|a, b| a.tensors[0].name.cmp(&b.tensors[0].name));
    let bytes = sources.iter().flat_map(|w| {
        let t = &w.tensors[0];
        let of = Mamba::numbers(&t.name, t.shape.iter().product());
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

/// Each prompt alone, one after another in one session. Its tokens are the reference's, and so are
/// the logits of its first and its last token.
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

/// Six requests at once with room for three, so three wait for a request slot and get those of
/// others. Each hears the reference's tokens, and nobody holds a page.
#[test]
fn six_at_once_each_hear_the_references_tokens() {
    let all = cases();
    let mut server = server(3);
    let mut asked: Vec<Client> = all.iter().map(|c| ask(&mut server, c)).collect();
    let waits: Vec<bool> = asked.iter().map(Client::waits).collect();
    assert_eq!(
        waits, [false; 6],
        "the session lets all six in, and the loop has the queue for a request slot"
    );
    server.whole(&mut asked);
    for (c, case) in asked.iter().zip(all) {
        assert_eq!(c.heard(), (case.tokens, true), "{:?}", case.prompt);
    }
    assert_eq!(
        server.counts().held_most.load(Ordering::Relaxed),
        0,
        "no request held a page"
    );
    server.close();
}

/// Planted: two requests go on from each other's states. Both hear other tokens.
#[test]
fn another_requests_state_gives_other_tokens() {
    assert_eq!(heard(2, &[0, 3]), [true; 2]);
    plant(Fault::Exchanged);
    let with = heard(2, &[0, 3]);
    assert!(plant(Fault::None) > 0, "it struck");
    assert_eq!(with, [false; 2]);
}

/// Planted: each token goes on from the state before the last one. All six hear other tokens.
#[test]
fn a_state_one_step_old_gives_other_tokens() {
    plant(Fault::StepOld);
    let with = heard(3, &[0, 1, 2, 3, 4, 5]);
    assert!(plant(Fault::None) > 0, "it struck");
    assert_eq!(with, [false; 6]);
}

/// Planted: the convolution's window lies one token off. All six hear other tokens.
#[test]
fn a_window_one_token_off_gives_other_tokens() {
    window_off(true);
    let with = heard(3, &[0, 1, 2, 3, 4, 5]);
    assert!(window_off(false) > 0, "it struck");
    assert_eq!(with, [false; 6]);
}
