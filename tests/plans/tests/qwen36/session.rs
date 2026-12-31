//! **The tiny Qwen3.6 from prompt to token in the engine's own session on the CPU backend**
//! ([`crate::cpu_session`]). The tokens are those of the published code
//! (`tests/hardware/bench/reference/tiny_qwen36.json`: transformers' own class on the same
//! weights). A prompt goes in one token a record. The session gives each request its unit of
//! recurrent state; no test names one.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::exchange;
use crate::cpu_session::{with_session, Client, Live, Small, Store};
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_plan_verifier::model_wire::model_of;
use coral_tcb::digest::sha256;
use coral_test_plans::qwen36::{build_plans_with, classes, model, weights, TinyPart};
use coral_test_plans::made_up::Kernels;
use coral_test_plans::qwen36::{PAGES, PAGE_ROWS, PUBLISHED, TABLE};
use serde_json::Value;

/// The rows of the largest class.
pub const ROWS: u64 = 4;
/// The least lead of the published tokens over the next best.
const LEAD: f64 = 0.05;
/// The one leaf that the checkpoint does not hold: a table that the configuration defines.
const ANGLES: &str = "rope.cos_sin";

pub type Session<'a> = Live<'a, LmLibrary<Kernels>, LmRule>;

/// A prompt of the published code, and its greedy tokens.
pub type Case = (Vec<u32>, Vec<u32>);

fn published() -> Value {
    serde_json::from_str(PUBLISHED).expect("json")
}

pub fn cases() -> Vec<Case> {
    let ids = |v: &Value| {
        v.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("an id") as u32)
            .collect()
    };
    published()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| (ids(&c["prompt"]), ids(&c["tokens"])))
        .collect()
}

/// Opens the whole tiny model and gives `run` the session.
pub fn tiny(run: impl FnOnce(Session<'_>)) {
    with_tiny(|small| with_session::<LmLibrary<Kernels>, LmRule, _, _>(small, run));
}

/// The same with `units` units in its store of states, one of which is nobody's.
pub fn tiny_with(units: u64, run: impl FnOnce(Session<'_>)) {
    with_units(Some(units), |small| {
        with_session::<LmLibrary<Kernels>, LmRule, _, _>(small, run)
    });
}

/// Gives `open` what a session of the whole tiny model opens on.
pub fn with_tiny(open: impl FnOnce(Small<'_>)) {
    with_units(None, open);
}

fn with_units(units: Option<u64>, open: impl FnOnce(Small<'_>)) {
    let stored = weights(TinyPart::Whole).expect("weights");
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let m = model(TinyPart::Whole).expect("a model");
    let plans = build_plans_with(&m, &classes(ROWS), units).expect("plans");
    let small = Small {
        plans,
        model: model_of(m.reference.data),
        weights: &numbers,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores: Store::one(PAGES, TABLE),
        request_slots: ROWS as u16,
    };
    open(small);
}

pub fn admit(live: &mut Session<'_>, (prompt, want): &Case) -> Client {
    live.admit(prompt, want.len() as u32)
}

/// Runs `cs` to their ends, one prompt token a record.
fn run_to_end(live: &mut Session<'_>, cs: &mut [Client]) {
    live.whole(cs, 1).unwrap_or_else(|e| panic!("{e}"));
}

/// The published tokens, and a good end.
pub fn right(case: &Case) -> (Vec<u32>, bool) {
    (case.1.clone(), true)
}

/// The weights here are the numbers that the published code ran on.
#[test]
fn the_weights_are_the_published_codes() {
    let mut stored = weights(TinyPart::Whole).expect("weights");
    stored.retain(|w| w.name != ANGLES);
    stored.sort_by(|a, b| a.name.cmp(&b.name));
    let bytes = stored.iter().flat_map(|w| {
        w.name
            .bytes()
            .chain([0])
            .chain(w.values.iter().flat_map(|x| x.to_le_bytes()))
            .collect::<Vec<u8>>()
    });
    let digest: String = sha256(&bytes.collect::<Vec<u8>>())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(published()["weights_sha256"], digest);
}

/// Each prompt alone, of 3 to 40 tokens, one after another: the next takes the state and the pages
/// that the last gave back.
#[test]
fn a_prompt_alone_hears_the_published_tokens() {
    tiny(|mut live| {
        for case in cases() {
            let mut alone = [admit(&mut live, &case)];
            run_to_end(&mut live, &mut alone);
            assert_eq!(alone[0].heard(), right(&case), "{:?}", case.0);
        }
        live.close();
    });
}

/// Three side by side, of 3, 9 and 14 tokens: a record holds prompts and tokens together. Each
/// hears its own tokens.
#[test]
fn three_side_by_side_hear_their_own_tokens() {
    let of = [0, 2, 3].map(|c| cases().remove(c));
    tiny(|mut live| {
        let mut cs = of.each_ref().map(|case| admit(&mut live, case));
        run_to_end(&mut live, &mut cs);
        assert_eq!(cs.each_mut().map(Client::heard), of.each_ref().map(right));
        live.close();
    });
}

/// A client leaves in the middle of its prompt and another in the middle of its tokens. The others
/// hear their tokens, and so does a request that comes after them.
#[test]
fn a_client_that_leaves_changes_no_other_token() {
    let all = cases();
    tiny(|mut live| {
        let mut cs: Vec<_> = all[..4].iter().map(|case| admit(&mut live, case)).collect();
        for _ in 0..7 {
            live.record(&mut cs, 1).unwrap_or_else(|e| panic!("{e}"));
        }
        // Prompt 0 has 3 tokens, prompt 3 has 14.
        assert!(!cs[0].heard().0.is_empty() && cs[3].reads_its_prompt());
        for c in [0, 3] {
            live.cancel(&mut cs[c]).unwrap_or_else(|e| panic!("{e}"));
        }
        // It comes while the two others go on.
        cs.push(admit(&mut live, &all[4]));
        run_to_end(&mut live, &mut cs);
        for c in [1, 2, 4] {
            assert_eq!(cs[c].heard(), right(&all[c]), "{:?}", all[c].0);
        }
        live.close();
    });
}

/// Planted: for one record two requests find each other's states. They hear other tokens from there
/// on, and the third beside them its own. So the tokens above say that each request had its own
/// state.
#[test]
fn two_exchanged_states_give_other_tokens() {
    let of = [1, 2, 3].map(|c| cases().remove(c));
    tiny(|mut live| {
        let mut cs = of.each_ref().map(|case| admit(&mut live, case));
        for record in 0..5 {
            assert_eq!(exchange(record == 3), 0);
            live.record(&mut cs, 1).unwrap_or_else(|e| panic!("{e}"));
            // Two layers keep a state, each two values.
            assert!(record != 3 || exchange(false) == 4);
        }
        run_to_end(&mut live, &mut cs);
        let heard = cs.each_mut().map(Client::heard);
        for (c, case) in of.iter().enumerate() {
            assert_eq!(
                heard[c] == right(case),
                c == 2,
                "{:?}: {:?}",
                case.0,
                heard[c]
            );
        }
        live.close();
    });
}

/// Every published token leads the next best by more than any rounding of 32-bit kernels, so a
/// token that differs is a fault.
#[test]
fn every_published_token_has_its_lead() {
    let all = published();
    let leads = all["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .flat_map(|c| c["margins"].as_array().expect("leads"));
    assert!(leads.map(|l| l.as_f64().expect("a lead")).all(|l| l > LEAD));
}
