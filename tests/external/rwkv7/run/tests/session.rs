//! RWKV-7 from prompt to token in Coral's session on the CPU, against the 64-bit reference of
//! `reference/tiny_rwkv7.py`, which knows nothing of Coral. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tcb::digest::sha256;
use rwkv7_run::watch::{logits, plant, Fault};
use rwkv7_run::{model, numbers, plans, reference, with_session, Client, Live};
use serde_json::Value;

/// How far a logit may be from the reference's: the kernels store 32-bit numbers. The reference's
/// tokens lead by 0.0027 or more.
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

fn admit(live: &mut Live<'_>, c: &Case) -> Client {
    live.admit(&c.prompt, c.tokens.len() as u32)
}

fn expected(c: &Case) -> (Vec<u32>, bool) {
    (c.tokens.clone(), true)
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
    let mut sources = model().expect("a model").reference.data.weights;
    sources.sort_by(|a, b| a.tensors[0].name.cmp(&b.tensors[0].name));
    let bytes = sources.iter().flat_map(|w| {
        let t = &w.tensors[0];
        let of = numbers(&t.name, t.shape.iter().product());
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

/// The plan builder takes a model that keeps states and no page.
#[test]
fn the_builder_makes_plans_without_a_page() {
    let m = model().expect("a model");
    assert!(m.stores.iter().all(|s| s.cells == Some(1)) && m.regions.len() == 6);
    let p = plans(&m, 3).unwrap_or_else(|e| panic!("{e}"));
    assert!(p.built.stores.is_empty(), "no store of pages");
    let requests = p.deployment.plans.iter().map(|q| q.frame.params[2]);
    assert!(
        requests.clone().any(|(_, most)| most > 1),
        "a record of several requests"
    );
    assert!(
        requests.into_iter().all(|(least, most)| least == most),
        "nothing names the requests, so their count is no choice"
    );
}

/// Each prompt alone, one after another. Its tokens are the reference's, and so are the logits of
/// its first and its last token.
#[test]
fn a_prompt_alone_hears_the_references_tokens() {
    with_session(3, |mut live| {
        for case in cases() {
            logits();
            let mut alone = [admit(&mut live, &case)];
            live.whole(&mut alone);
            assert_eq!(alone[0].heard(), expected(&case), "{:?}", case.prompt);
            // A record that gives no token samples nothing that anybody reads, so the rows are
            // those of the last records.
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
        live.close();
    });
}

/// Two and then three side by side, prompts and tokens in one record. Each hears its own tokens.
#[test]
fn side_by_side_each_hears_its_own_tokens() {
    let all = cases();
    for of in [&[0, 3][..], &[1, 2, 5]] {
        with_session(3, |mut live| {
            let mut cs: Vec<Client> = of.iter().map(|c| admit(&mut live, &all[*c])).collect();
            live.whole(&mut cs);
            for (c, at) in cs.iter_mut().zip(of) {
                assert_eq!(c.heard(), expected(&all[*at]), "{:?}", all[*at].prompt);
            }
            live.close();
        });
    }
}

/// With room for two, a third waits, whose prompt is one token: after 9 tokens or more a state left
/// over moves the logits and no token (the reference says so). The first ends, or its client leaves
/// in the middle, and the third gets its state's place while the second goes on.
fn a_third_takes_the_place(leaves: bool, fault: Fault) -> (Vec<bool>, usize) {
    let all = cases();
    let mut heard = vec![];
    let mut struck = 0;
    with_session(2, |mut live| {
        let mut cs = vec![admit(&mut live, &all[0]), admit(&mut live, &all[4])];
        let mut third = live.ask(&all[1].prompt, all[1].tokens.len() as u32);
        assert!(live.let_in(&mut third).is_none(), "there is room for two");
        for _ in 0..5 {
            live.record(&mut cs).unwrap_or_else(|e| panic!("{e}"));
        }
        if leaves {
            live.cancel(&mut cs[0]);
        } else {
            while !cs[0].over {
                live.record(&mut cs).unwrap_or_else(|e| panic!("{e}"));
            }
            live.free(&mut cs[0]);
        }
        assert!(!cs[1].over, "the second goes on");
        plant(fault);
        cs.push(live.let_in(&mut third).expect("the place of the first"));
        live.whole(&mut cs);
        struck = plant(Fault::None);
        for (c, at) in cs.iter_mut().zip([0, 4, 1]) {
            heard.push(c.heard() == expected(&all[at]));
        }
        live.close();
    });
    (heard, struck)
}

#[test]
fn a_request_that_takes_an_ended_ones_place_hears_its_own_tokens() {
    assert_eq!(
        a_third_takes_the_place(false, Fault::None),
        (vec![true; 3], 0)
    );
    assert_eq!(
        a_third_takes_the_place(true, Fault::None),
        (vec![false, true, true], 0),
        "the first left"
    );
}

/// Planted: the kernels go on from what the place held. The third hears other tokens, the others
/// their own. So the tokens above say that it began anew.
#[test]
fn a_state_left_over_gives_other_tokens() {
    // Three values in each of two layers.
    assert_eq!(
        a_third_takes_the_place(false, Fault::LeftOver),
        (vec![true, true, false], 6)
    );
}

/// Planted: for one record two requests find each other's states. Both hear other tokens from there
/// on, and the third its own.
#[test]
fn two_exchanged_states_give_other_tokens() {
    let all = cases();
    let of = [1, 2, 5];
    with_session(3, |mut live| {
        let mut cs = of.map(|c| admit(&mut live, &all[c]));
        for record in 0..5 {
            plant(if record == 3 {
                Fault::Exchanged
            } else {
                Fault::None
            });
            live.record(&mut cs).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(plant(Fault::None), if record == 3 { 6 } else { 0 });
        }
        live.whole(&mut cs);
        let heard: Vec<bool> = cs
            .iter_mut()
            .zip(of)
            .map(|(c, at)| c.heard() == expected(&all[at]))
            .collect();
        assert_eq!(heard, [false, false, true]);
        live.close();
    });
}
