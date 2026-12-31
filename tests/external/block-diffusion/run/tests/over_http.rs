//! **The model behind Coral's HTTP frontend.** What a client may set is said by the rule's own
//! function (`application::settings`): the frontend writes no setting of a language model into a
//! request of this rule. The weights are made up and the device is simulated: a test run, not
//! verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_frontend_traits::Listen;
use coral_server_startup::openai_frontend;
use coral_test_plans::block::VOCAB;
use external_block_run::answers::answers;
use external_block_run::application::BLOCK_DIFFUSION;
use external_block_run::served::{served, LONGEST, PLACES};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

/// Longer than any answer takes.
const LONG: Duration = Duration::from_secs(20);
const NOWHERE: Listen = Listen {
    host: [127, 0, 0, 1],
    port: 0,
};

/// The whole reply to a completion request with this body.
fn ask(at: &str, body: &str) -> String {
    let mut to = TcpStream::connect(at).expect("the server listens");
    to.set_read_timeout(Some(LONG)).expect("a time limit");
    let head = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: t\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    to.write_all((head + body).as_bytes()).expect("it reads");
    let mut reply = String::new();
    to.read_to_string(&mut reply)
        .expect("a whole reply in time");
    reply
}

fn listed(tokens: &[i64]) -> String {
    let each: Vec<String> = tokens.iter().map(ToString::to_string).collect();
    each.join(",")
}

/// **Five clients at once get the reference's whole answer over HTTP**, whole and streamed, with no
/// setting and with those that ask for what the rule does. A setting that it cannot follow is
/// refused by its name, before the engine sees the request.
#[test]
fn clients_get_the_references_answer_over_http_and_no_setting_is_left_out_unsaid() {
    let engine = served(LONGEST.into());
    let config = format!(r#"{{"vocab_size":{VOCAB},"max_position_embeddings":{LONGEST}}}"#);
    let mut read = |name: &str| Ok((name == "config.json").then(|| config.clone().into_bytes()));
    let rules = BLOCK_DIFFUSION.config.rules;
    let web = openai_frontend(&engine, rules, None, "test", &mut read)
        .and_then(|web| web.listen(NOWHERE))
        .expect("it listens");
    let at = web.address().to_string();
    // It serves until this process ends.
    std::thread::spawn(move || engine.serve(web, NOWHERE));

    let all = answers(PLACES);
    std::thread::scope(|s| {
        for case in &all {
            let at = &at;
            s.spawn(move || {
                let (prompt, right) = (
                    listed(&case.prompt),
                    listed(case.after.last().expect("a last round")),
                );
                let whole = format!(r#""token_ids":[{right}]"#);
                for more in [
                    "",
                    r#","max_tokens":12"#,
                    r#","max_tokens":500,"temperature":0"#,
                ] {
                    let body = format!(r#"{{"prompt":[{prompt}],"return_token_ids":true{more}}}"#);
                    let reply = ask(at, &body);
                    assert!(reply.starts_with("HTTP/1.1 200"), "{body}: {reply}");
                    assert!(reply.contains(&whole), "{right} for {body}: {reply}");
                    assert!(
                        reply.contains(r#""finish_reason":"length""#),
                        "{body}: {reply}"
                    );
                }
                let body =
                    format!(r#"{{"prompt":[{prompt}],"return_token_ids":true,"stream":true}}"#);
                let reply = ask(at, &body);
                let sent: Vec<&str> = reply
                    .split(r#""token_ids":["#)
                    .skip(1)
                    .filter_map(|rest| rest.split(']').next())
                    .filter(|tokens| !tokens.is_empty())
                    .collect();
                assert_eq!(sent.join(","), right, "{reply}");
            });
        }
    });

    let prompt = listed(&all[1].prompt);
    for (key, value) in [
        ("max_tokens", "11"),
        ("temperature", "0.7"),
        ("top_p", "0.5"),
        ("top_k", "3"),
        ("min_p", "0.1"),
        ("seed", "7"),
        ("stop_token_ids", "[4]"),
    ] {
        let reply = ask(&at, &format!(r#"{{"prompt":[{prompt}],"{key}":{value}}}"#));
        assert!(reply.starts_with("HTTP/1.1 400"), "{key}: {reply}");
        assert!(reply.contains(&format!("`{key}`")), "{key}: {reply}");
    }
}
