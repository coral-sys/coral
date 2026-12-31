//! **The tiny Gemma 3 from prompt to token in the engine's own session on the CPU backend**
//! ([`crate::cpu_session`]). The tokens are those that the published code says
//! ([`published`](coral_test_plans::authors::published)).
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::{sampled, spoil, Row};
use crate::cpu_session::{
    with_session, with_stores_numbered, Client, Live, Small, Store, REQUEST_SLOTS,
};
use crate::graph::{share, NEAR};
use crate::wide_rule::{widened, Wide, WideRule};
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_plan_schema::planned::PagedStore;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::authors::gemma3::{by_name, greedy, model, weights, CONFIG};
use coral_test_plans::made_up::Kernels;
use coral_test_plans::authors::published::{gemma3, Published};
use coral_test_plans::read::ReadPlans;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_test_plans::gemma3::{
    build_paged_at, build_paged_with, WINDOW_PAGES, PAGES, PAGE_ROWS, TABLE, WINDOW,
};
use coral_test_plans::tiny::StoredTensor;

/// Three prompts, of 3, 9 and 14 tokens: the longest needs records of its own while the others give
/// tokens.
const SIDE: [usize; 3] = [0, 2, 3];
/// The prompt rows that a client brings to a record: four clients fill the 8 rows of the largest
/// class.
const ROWS: u32 = 2;

/// Opens the model with its weights changed by `change`, over a store that keeps every page and one
/// with a sliding window with as many `pages` as said, told to verified startup as `told` leaves
/// them; and gives `run` the session. In [`Live::held`] the store with a sliding window comes
/// first, as its table does.
pub fn opened(
    pages: [u64; 2],
    change: impl Fn(&mut [StoredTensor]),
    told: impl Fn(&mut [Store]),
    run: impl FnOnce(Live<'_, LmLibrary<Kernels>, LmRule>),
) {
    let plans = build_paged_with(pages, |_| ()).expect("plans");
    of_plans(plans, change, told, |small| {
        with_session::<LmLibrary<Kernels>, LmRule, _, _>(small, run)
    });
}

/// A record in which one writes with three draft tokens beside a piece of a prompt, and one of one
/// token.
const WRITES_BESIDE: [BatchBucketWire; 2] = [
    BatchBucketWire {
        requests: 5,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
];

/// The same with a prefix cache and up to three draft tokens a request. The store that keeps every
/// page is number 0, as a server's start has it.
pub fn beside_a_cache(pages: [u64; 2], run: impl FnOnce(Live<'_, Wide, WideRule>)) {
    let plans = build_paged_at(pages, &WRITES_BESIDE).expect("plans");
    let run = |live: Live<'_, Wide, WideRule>| run(live.with_a_cache());
    of_plans(
        plans,
        |_| (),
        |_| (),
        |small| with_stores_numbered::<Wide, WideRule, _, _>(widened(small), true, run),
    );
}

/// The model by `plans`, for `run` to open.
fn of_plans(
    plans: ReadPlans,
    change: impl Fn(&mut [StoredTensor]),
    told: impl Fn(&mut [Store]),
    run: impl FnOnce(Small<'_>),
) {
    let mut stored = weights().expect("weights");
    change(&mut stored);
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let model = model_of(model().expect("a model").data);
    // Layers 0 and 2 have the window.
    let of = |s: &PagedStore| Store {
        table: s.table.clone(),
        regions: if s.store == WINDOW {
            vec![0, 2]
        } else {
            vec![1, 3]
        },
        pages: s.units,
        size: TABLE,
        back: s.back.map(|n| n as u32),
        told: true,
    };
    let mut stores: Vec<Store> = plans.built.stores.iter().map(of).collect();
    told(&mut stores);
    let small = Small {
        plans,
        model,
        weights: &numbers,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores,
        request_slots: REQUEST_SLOTS,
    };
    run(small);
}

/// The same over [`PAGES`] and [`WINDOW_PAGES`] pages.
fn tiny(
    change: impl Fn(&mut [StoredTensor]),
    run: impl FnOnce(Live<'_, LmLibrary<Kernels>, LmRule>),
) {
    opened([PAGES, WINDOW_PAGES], change, |_| (), run);
}

/// The published answers.
pub fn all() -> Vec<Published> {
    gemma3().expect("the published answers")
}

/// Lets the client of `at` in, for all its tokens.
pub fn admit(live: &mut Live<'_, LmLibrary<Kernels>, LmRule>, at: &Published) -> Client {
    live.admit(&at.prompt, at.tokens.len() as u32)
}

/// What the client of `at` should hear: all the published tokens, and its end.
fn expected_answer(at: &Published) -> (Vec<u32>, bool) {
    (at.tokens.clone(), true)
}

pub fn heard(cs: &mut [Client]) -> Vec<(Vec<u32>, bool)> {
    cs.iter_mut().map(Client::heard).collect()
}

/// One request alone: its first token after the record that ends its prompt, and then all of them.
#[test]
fn a_request_alone_hears_the_published_tokens() {
    tiny(
        |_| (),
        |mut live| {
            for (p, at) in all().iter().enumerate() {
                let mut alone = [admit(&mut live, at)];
                let mut first = None;
                while first.is_none() {
                    first = live.record(&mut alone, 8).unwrap_or_else(|e| panic!("{e}"))[0];
                }
                assert_eq!(first, Some(at.tokens[0]), "the first word of prompt {p}");
                live.whole(&mut alone, 8).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(heard(&mut alone), [expected_answer(at)], "prompt {p}");
            }
            live.close();
        },
    );
}

/// Three requests in one record at a time, prompts beside tokens. One leaves after its first
/// tokens; a fourth comes on the pages that it gave back. The one that left heard its first tokens
/// and no good end, and the others all of theirs.
#[test]
fn requests_side_by_side_hear_their_own_tokens() {
    tiny(
        |_| (),
        |mut live| {
            let all = all();
            let mut cs = SIDE.map(|p| admit(&mut live, &all[p]));
            live.whole(&mut cs, ROWS).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(heard(&mut cs), SIDE.map(|p| expected_answer(&all[p])));

            let mut cs = Vec::from(SIDE.map(|p| admit(&mut live, &all[p])));
            // The second prompt is in after 5 records, so it has 3 tokens after 7.
            for _ in 0..7 {
                live.record(&mut cs, ROWS).unwrap_or_else(|e| panic!("{e}"));
            }
            live.cancel(&mut cs[1]).unwrap_or_else(|e| panic!("{e}"));
            cs.push(admit(&mut live, &all[1]));
            live.whole(&mut cs, ROWS).unwrap_or_else(|e| panic!("{e}"));
            let mut want = SIDE.map(|p| expected_answer(&all[p])).to_vec();
            want[1] = (want[1].0[..3].to_vec(), false);
            want.push(expected_answer(&all[1]));
            assert_eq!(heard(&mut cs), want);
            live.close();
        },
    );
}

/// How far row `row` of the logits that the last of `launches` of the sampler read is from the
/// published one, as a share of the largest number of that.
fn off(launches: &[Vec<Vec<f32>>], row: usize, at: &Published) -> f64 {
    let last: Vec<f64> = launches.last().expect("a record that chose a word")[row]
        .iter()
        .map(|x| f64::from(*x))
        .collect();
    // The largest of a list leaves out what is no number.
    assert!(
        last.iter().all(|x| x.is_finite()),
        "a logit that is not finite: {last:?}"
    );
    share(&last, &at.last)
}

/// Every published prompt alone, by 8 and by 3 tokens a record, and twice side by side: the tokens,
/// and the logits that chose the last of them, which show faults that no token does.
#[test]
fn the_last_logits_are_the_published_ones() {
    tiny(
        |_| (),
        |mut live| {
            for n in [8, 3] {
                for (p, at) in all().iter().enumerate() {
                    let mut alone = [admit(&mut live, at)];
                    live.whole(&mut alone, n).unwrap_or_else(|e| panic!("{e}"));
                    assert_eq!(heard(&mut alone), [expected_answer(at)], "prompt {p}");
                    let off = off(&sampled(), 0, at);
                    println!("prompt {p}, {n} a record: the last logits are off by {off:e}");
                    assert!(off < NEAR, "prompt {p}, {n} a record: {off}");
                }
            }
            // By the plan for several requests, each of which has a row of its own.
            for (p, at) in all().iter().enumerate() {
                let mut two = [admit(&mut live, at), admit(&mut live, at)];
                live.whole(&mut two, 4).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(
                    heard(&mut two),
                    [expected_answer(at), expected_answer(at)],
                    "prompt {p}"
                );
                let launches = sampled();
                let off = [0, 1].map(|row| off(&launches, row, at));
                println!("prompt {p}, twice: the last logits are off by {off:?}");
                assert!(off.iter().all(|x| *x < NEAR), "prompt {p}, twice: {off:?}");
            }
            live.close();
        },
    );
}

/// Exchanges the numbers of two tensors.
fn exchange(all: &mut [StoredTensor], a: &str, b: &str) {
    let at = |name: &str| {
        all.iter()
            .position(|w| w.name == name)
            .unwrap_or_else(|| panic!("no tensor {name}"))
    };
    let (a, b) = (at(a), at(b));
    let first = std::mem::take(&mut all[a].values);
    all[a].values = std::mem::replace(&mut all[b].values, first);
}

/// Planted: two tensors of one shape exchanged. Some pairs change no token of a prompt, and all
/// move the logits. The published tokens go in as a prompt, so the last row is the published one
/// whatever token a fault would choose.
#[test]
fn exchanged_tensors_move_the_logits() {
    let at = &all()[3];
    let asked = [&at.prompt[..], &at.tokens[..at.tokens.len() - 1]].concat();
    for (a, b) in [
        (
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
        ),
        (
            "model.layers.2.self_attn.q_norm.weight",
            "model.layers.2.self_attn.k_norm.weight",
        ),
        (
            "model.layers.1.mlp.gate_proj.weight",
            "model.layers.1.mlp.up_proj.weight",
        ),
        (
            "rope.cos_sin.sliding_attention",
            "rope.cos_sin.full_attention",
        ),
    ] {
        tiny(
            |all| exchange(all, a, b),
            |mut live| {
                let mut alone = [live.admit(&asked, 1)];
                live.whole(&mut alone, 8).unwrap_or_else(|e| panic!("{e}"));
                let off = off(&sampled(), 0, at);
                println!(
                    "{a} for {b}: off by {off}, the word is the same: {}",
                    heard(&mut alone)[0].0[..] == at.tokens[at.tokens.len() - 1..]
                );
                assert!(off > 10.0 * NEAR, "{a} for {b}: {off}");
                live.close();
            },
        );
    }
}

/// Planted: what the last row of a record looks up, its embedding and its angles, is no number. The
/// prompts are shorter than a record, so that row is after the live ones, and no token changes. In
/// the first row, which is live, the same is noticed.
#[test]
fn what_stands_behind_the_live_rows_changes_no_token() {
    tiny(
        |_| (),
        |mut live| {
            spoil(Some(Row::Last));
            for at in &all()[..2] {
                assert!(at.prompt.len() < 8);
                let mut alone = [admit(&mut live, at)];
                live.whole(&mut alone, 8).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(heard(&mut alone), [expected_answer(at)]);
            }
            spoil(Some(Row::First));
            let at = &all()[0];
            let mut alone = [admit(&mut live, at)];
            let ran = live.whole(&mut alone, 8);
            assert!(
                ran.is_err() || heard(&mut alone)[0].0 != at.tokens,
                "no word noticed it"
            );
            spoil(None);
        },
    );
}

/// Planted: a file with the gate and the value of one layer exchanged, pinned as it is. Nothing is
/// refused, and the tokens are not the model's: they are those of the authors' forward with the
/// same fault.
#[test]
fn a_wrong_weight_gives_other_tokens() {
    let wrong = |all: &mut [StoredTensor]| {
        exchange(
            all,
            "model.layers.1.mlp.gate_proj.weight",
            "model.layers.1.mlp.up_proj.weight",
        );
    };
    let mut stored = weights().expect("weights");
    wrong(&mut stored);
    let at = &all()[0];
    let (tokens, lead) =
        greedy(CONFIG, &by_name(&stored), &at.prompt, at.tokens.len()).expect("the authors' words");
    println!("the least lead with the fault: {lead}");
    tiny(wrong, |mut live| {
        let mut alone = [admit(&mut live, at)];
        live.whole(&mut alone, 8).unwrap_or_else(|e| panic!("{e}"));
        let got = heard(&mut alone);
        assert_ne!(got, [expected_answer(at)]);
        assert_eq!(got, [(tokens, true)]);
        live.close();
    });
}
