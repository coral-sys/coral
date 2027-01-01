//! **The first word of the simulated mesh**, alone in its process, so that a failure says all that
//! is known: the client's reply, the chips' own words and the server's last lines. And the server
//! ends as an operator ends it, with nothing left over.
use super::Model;
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::model::{prompt, WordProgram};
use std::sync::Mutex;

/// A server is ended by a signal, which ends every one of the process: so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// `n` words for `prompt` on a server of its own, which ends clean behind them.
fn alone(name: &'static str, prompt: &[u32], n: usize) {
    let _turn = TURN.lock();
    let server = start_for::<Model, EmittedPrograms>(name).unwrap_or_else(|e| panic!("{e:#?}"));
    let reply = server.ask(prompt, n);
    let Some(words) = reply.words() else {
        panic!("{}", server.why::<EmittedPrograms>(&reply));
    };
    let right = WordProgram::new(true).told(prompt, n).words;
    assert!(n > 0 && right.len() == n, "{} of {n} words", right.len());
    println!("held {n} of {n} words of 1 of 1 requests");
    let (code, lines) = server.ended();
    assert_eq!(words, right, "after {prompt:?}");
    assert_eq!(code, 0, "{lines:#?}");
    let said = said::<EmittedPrograms>();
    println!("{} results compared over the chips", said.compared());
    assert!(said.compared() > 0, "no copies were compared");
    assert_eq!(said.all(), Vec::<String>::new());
    assert!(
        said.unwritten() >= 16,
        "the pools of two layers on eight chips"
    );
}

/// **Steps of the small size alone**: a prompt of one word is one row that gives a token, as every
/// later step of the request is.
#[test]
fn a_request_of_small_steps_has_its_words() {
    alone("small", &prompt(31_000, 1), 8);
}

/// **One step of the large size alone**: a prompt of several words, and one word behind it.
#[test]
fn a_request_of_one_large_step_has_its_word() {
    alone("large", &prompt(1_002, 5), 1);
}

/// **Both sizes in one run**: the prompt by the large one, every further word by the small one.
#[test]
fn a_request_of_both_sizes_has_its_words() {
    alone("both", &prompt(1_002, 5), 8);
}
