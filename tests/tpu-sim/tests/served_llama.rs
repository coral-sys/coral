//! **The served targets of Llama, `tpu` and `tpu-v6e`, start and answer**: each as `coral serve`
//! starts it, by the shared boot, with its own plans, table of programs, policy and limits, and
//! asked for words over HTTP by many clients at once, in chats that go on from kept pages too.
//!
//! **It shows a start and an answer, and nothing of a number**: the chips compute nothing and give
//! every row one word, and the programs' files are stand-ins (`coral_tpu_sim::published`).
//!
//! Planted: chips that give no word for a row. The same questions are red then.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_llama31_tpu::{Tpu, TpuV6e};
use coral_tpu_sim::client::{start_served, Running, WebReply};
use coral_tpu_sim::published::{Gives, NoWord, OneWord, Served};

/// How many clients ask at once.
const CLIENTS: u32 = 24;

/// The server of the target `F`, whose chips give `G`.
fn started<F: Served, G: Gives>(name: &'static str) -> Running {
    start_served::<F, G>(name).unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"))
}

/// The reply to `prompt`, for `n` words.
fn ask(server: &Running, prompt: &[u32], n: usize) -> WebReply {
    let body = format!(
        r#"{{"prompt":{prompt:?},"max_tokens":{n},"temperature":0,"ignore_eos":true,"return_token_ids":true}}"#
    );
    server.post("/v1/completions", &body)
}

/// What is wrong with `reply` as an answer of `n` words.
fn wrong(reply: &WebReply, n: usize) -> Option<String> {
    let word = u32::try_from(OneWord::WORD).expect("a word");
    let said = format!(r#""completion_tokens":{n}"#);
    let right = reply.words() == Some(vec![word; n]) && reply.0.contains(&said);
    (!right).then(|| format!("{n} words were asked for: {}", reply.0))
}

/// **Many clients at once, each for a chat of two rounds**: prompts of 3 to 1,200 words, so that
/// some are cut and a step has parts of several, and answers of 1 to 24. The second round has the
/// first one's prompt and answer before its own words, and finds pages of them again where they
/// fill one.
fn what_is_wrong(server: &Running) -> Vec<String> {
    let chat = |client: u32| {
        let long = [3, 40, 300, 1_200][client as usize % 4];
        let n = 1 + client as usize;
        let mut text: Vec<u32> = (0..long).map(|i| 1_000 * (client + 1) + i % 900).collect();
        let first = ask(server, &text, n);
        text.extend(first.words().unwrap_or_default());
        text.extend([11, 12, 13]);
        let second = ask(server, &text, n);
        let had = second.had();
        println!(
            "client {client}: {long} words, then {} of which the server had {had}",
            text.len()
        );
        let lost = (long >= 300 && had == 0).then(|| format!("client {client}: nothing was kept"));
        let all = [wrong(&first, n), wrong(&second, n), lost];
        all.into_iter().flatten().collect::<Vec<_>>()
    };
    std::thread::scope(|s| {
        let chats: Vec<_> = (0..CLIENTS).map(|c| s.spawn(move || chat(c))).collect();
        let found = chats.into_iter().flat_map(|c| c.join().expect("a chat"));
        found.collect()
    })
}

#[test]
fn llama_is_served_on_eight_v5e_chips() {
    let server = started::<Tpu, OneWord>("v5e");
    assert_eq!(what_is_wrong(&server), Vec::<String>::new());
}

/// Its programs are each of all 32 layers, so it loads a checkpoint of 16 GB.
#[test]
#[ignore = "20 GB and minutes, for a checkpoint of all 32 layers"]
fn llama_is_served_on_eight_v6e_chips() {
    let server = started::<TpuV6e, OneWord>("v6e");
    assert_eq!(what_is_wrong(&server), Vec::<String>::new());
}

/// **Planted: a server whose chips give no word is red by these questions**, by each of them, and
/// none of its answers is a whole one with another word.
#[test]
fn a_server_that_gives_no_word_is_seen() {
    let server = started::<Tpu, NoWord>("no-word");
    let found = what_is_wrong(&server);
    println!("{} are wrong, the first: {:?}", found.len(), found.first());
    assert!(found.len() >= 2 * CLIENTS as usize);
    let whole = |why: &&String| why.contains(r#""finish_reason":"length""#);
    assert_eq!(found.iter().find(whole), None, "an answer has its words");
}
