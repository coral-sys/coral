//! **Prompts in pieces**, for any tiny model ([`crate::served::Tiny`]): what a session that takes
//! several tokens of a prompt in one record has to give, against the reference, which runs one
//! token a step. The session is the one that a server starts, with the server's scheduler, which
//! cuts the pieces. A test run, not verified.
use crate::served::{Client, Server, Tiny};
use crate::watch::{self, Fault};
use serde_json::Value;
use std::sync::atomic::Ordering;

/// How far a logit may be from the reference's: the kernels store 32-bit numbers.
pub const NEAR: f64 = 1e-4;
/// The most tokens of a prompt in one record. The prompts end at such a piece, a token before and a
/// token after it.
pub const PIECES: [u32; 3] = [8, 16, 64];

/// A prompt with what the reference says after it.
pub struct Case {
    pub prompt: Vec<u32>,
    pub tokens: Vec<u32>,
    first: Vec<f64>,
    last: Vec<f64>,
}

/// The prompts of `reference` under `name`.
pub fn cases(reference: &Value, name: &str) -> Vec<Case> {
    let numbers = |v: &Value| -> Vec<f64> {
        let all = v.as_array().expect("a list").iter();
        all.map(|x| x.as_f64().expect("a number")).collect()
    };
    let ids = |v: &Value| numbers(v).into_iter().map(|x| x as u32).collect();
    let all = reference[name].as_array().expect("cases").iter();
    all.map(|c| Case {
        prompt: ids(&c["prompt"]),
        tokens: ids(&c["tokens"]),
        first: numbers(&c["first_logits"]),
        last: numbers(&c["last_logits"]),
    })
    .collect()
}

fn far(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let each = a.iter().zip(b).map(|(x, y)| (f64::from(*x) - y).abs());
    each.fold(0.0, f64::max)
}

fn ask<M: Tiny>(server: &mut Server<M>, c: &Case) -> Client {
    server.ask_until_let_in(&c.prompt, c.tokens.len() as u32)
}

fn right(client: &Client, c: &Case) -> bool {
    client.heard() == (c.tokens.clone(), true)
}

fn sent<M: Tiny>(server: &Server<M>) -> u64 {
    server.counts().sent.load(Ordering::Relaxed)
}

/// What [`alone`] saw.
pub struct Alone {
    /// Of each prompt its length and its records.
    pub records: Vec<(usize, u64)>,
    /// The bits of the logits of every token of every prompt.
    pub logits: Vec<Vec<u32>>,
}

/// Each prompt alone, one after another in one session, so each gets the unit of the one before.
/// Its tokens and the logits of the first and the last are the reference's, whatever the pieces.
/// Its records are as many as its pieces and its tokens but the first.
pub fn alone<M: Tiny>(mut server: Server<M>, cases: &[Case], piece: u32) -> Alone {
    let mut all = Alone {
        records: vec![],
        logits: vec![],
    };
    for case in cases {
        watch::logits();
        let before = sent(&server);
        let mut only = [ask(&mut server, case)];
        server.whole(&mut only);
        let (n, ran) = (case.prompt.len(), sent(&server) - before);
        assert!(right(&only[0], case), "{n} tokens in pieces of {piece}");
        // A record that gives no token samples nothing that anybody reads, so the rows are those of
        // the last records.
        let seen = watch::logits();
        let seen = &seen[seen.len() - case.tokens.len()..];
        let off = [
            far(&seen[0], &case.first),
            far(&seen[seen.len() - 1], &case.last),
        ];
        println!("{n} tokens in pieces of {piece}: {ran} records, logits off by {off:?}");
        assert!(off.iter().all(|x| *x < NEAR), "{n}: {off:?}");
        let pieces = n.div_ceil(piece as usize) + case.tokens.len() - 1;
        assert_eq!(ran, pieces as u64, "{n} tokens in pieces of {piece}");
        all.records.push((n, ran));
        let bits = |row: &Vec<f32>| row.iter().map(|x| x.to_bits()).collect();
        all.logits.extend(seen.iter().map(bits));
    }
    server.close();
    all
}

/// All of `cases` with room for three at once: one ends while the others go on, and the next gets
/// its unit. Each hears the reference's tokens.
pub fn together<M: Tiny>(mut server: Server<M>, cases: &[Case]) {
    let mut asked: Vec<Client> = vec![];
    for case in cases {
        asked.push(ask(&mut server, case));
    }
    server.whole(&mut asked);
    server.close();
    for (client, case) in asked.iter().zip(cases) {
        assert!(right(client, case), "{} tokens", case.prompt.len());
    }
}

/// A request answers while the prompts of two others go in beside it, in the same records and in
/// pieces of different lengths. `answers` is a short prompt with many tokens, `long` and `short` go
/// in.
pub fn beside<M: Tiny>(
    mut server: Server<M>,
    piece: u32,
    answers: &Case,
    [long, short]: [&Case; 2],
) {
    let mut first = ask(&mut server, answers);
    while first.heard().0.is_empty() {
        server.schedule();
        first.read();
    }
    watch::pieces();
    let mut asked = [first, ask(&mut server, long), ask(&mut server, short)];
    server.whole(&mut asked);
    server.close();
    for (client, case) in asked.iter().zip([answers, long, short]) {
        assert!(right(client, case), "{} tokens", case.prompt.len());
    }
    // The first request has the first unit, and every record of it from here on is one token that
    // it gave.
    let three = [1, piece, short.prompt.len() as u32];
    assert!(short.prompt.len() > 1 && short.prompt.len() < piece as usize);
    let records = watch::pieces();
    assert!(
        records.iter().any(|r| r[..] == three),
        "no record of {three:?}: {records:?}"
    );
}

/// With room for two, the client of `long` leaves in the middle of its prompt. `next`, which
/// waited, gets its unit, and hears its own tokens as `answers` does beside it.
pub fn one_leaves<M: Tiny>(mut server: Server<M>, answers: &Case, [long, next]: [&Case; 2]) {
    let mut first = ask(&mut server, answers);
    watch::pieces();
    let leaver = ask(&mut server, long);
    let waits = ask(&mut server, next);
    for _ in 0..4 {
        server.schedule();
    }
    // A record has several launches with a state, all of the same pieces.
    let (records, all) = (watch::pieces(), long.prompt.len() as u32);
    let most = records.iter().filter_map(|r| r.get(1)).max();
    assert!(most.is_some_and(|n| *n > 1), "a piece went in: {records:?}");
    first.read();
    assert!(!first.heard().1, "the first goes on");
    assert!(
        leaver.heard().0.is_empty() && all > 64,
        "it is in its prompt"
    );
    server.leave(leaver);
    let mut asked = [first, waits];
    server.whole(&mut asked);
    server.close();
    for (client, case) in asked.iter().zip([answers, next]) {
        assert!(right(client, case), "{} tokens", case.prompt.len());
    }
}

/// What a prompt heard with a fault planted.
#[derive(Debug)]
pub struct Faulted {
    /// The length of the prompt.
    pub n: usize,
    /// It still heard the reference's tokens.
    pub same_tokens: bool,
    /// The logits of its first and last token are still the reference's.
    pub same_logits: bool,
    /// In how many launches the fault struck.
    pub struck: usize,
}

/// Each prompt alone with `fault` planted.
pub fn with_fault<M: Tiny>(mut server: Server<M>, cases: &[Case], fault: Fault) -> Vec<Faulted> {
    let mut heard = vec![];
    for case in cases {
        watch::plant(fault);
        watch::logits();
        let mut only = [ask(&mut server, case)];
        server.whole(&mut only);
        let struck = watch::plant(Fault::None);
        let seen = watch::logits();
        let seen = &seen[seen.len() - case.tokens.len()..];
        let near =
            far(&seen[0], &case.first) < NEAR && far(&seen[seen.len() - 1], &case.last) < NEAR;
        heard.push(Faulted {
            n: case.prompt.len(),
            same_tokens: right(&only[0], case),
            same_logits: near,
            struck,
        });
    }
    server.close();
    println!("{fault:?}: {heard:?}");
    heard
}

/// Two prompts side by side with `fault` planted: whether each still heard the reference's tokens,
/// and in how many launches the fault struck.
pub fn two_with_fault<M: Tiny>(
    mut server: Server<M>,
    cases: [&Case; 2],
    fault: Fault,
) -> ([bool; 2], usize) {
    let mut asked = cases.map(|c| ask(&mut server, c));
    watch::plant(fault);
    server.whole(&mut asked);
    let struck = watch::plant(Fault::None);
    server.close();
    ([0, 1].map(|i| right(&asked[i], cases[i])), struck)
}
