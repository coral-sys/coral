//! **The tiny DeepSeek from prompt to token in the engine's own session on the CPU backend**
//! ([`crate::cpu_session`]), with dense layers alone and with experts. The tokens and logits are
//! the published code's ([`crate::published`]); those of a planted fault are a separate program's
//! ([`crate::reference`]).
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::{places, sampled, spoil, Row};
use crate::cpu_session::{with_session, Live, Small, Store, REQUEST_SLOTS};
use crate::published::{cases, distance};
use crate::reference::greedy;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_test_plans::authors::published::Published;
use coral_test_plans::made_up::Kernels;
use coral_test_plans::deepseek::{
    plans, reference, weights, CLASSES, LAYERS, ONE, PAGES, PAGE_ROWS, TABLE, TWO,
};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::StoredTensor;

/// [`tiny_with`] of all classes.
fn tiny(
    dense: u64,
    change: &dyn Fn(&mut [StoredTensor]),
    run: impl FnOnce(Live<'_, LmLibrary<Kernels>, LmRule>),
) {
    tiny_with(&CLASSES, dense, change, run);
}

/// Opens the model whose first `dense` layers have no experts, with a plan for each of `classes`
/// and its weights changed by `change`, and gives `run` the session.
fn tiny_with(
    classes: &[BatchBucketWire],
    dense: u64,
    change: &dyn Fn(&mut [StoredTensor]),
    run: impl FnOnce(Live<'_, LmLibrary<Kernels>, LmRule>),
) {
    let model = model_of(reference(dense).expect("a model").data);
    of_model(model, classes, dense, change, run);
}

/// [`tiny_with`] of a model that is given.
fn of_model(
    model: ModelData,
    classes: &[BatchBucketWire],
    dense: u64,
    change: &dyn Fn(&mut [StoredTensor]),
    run: impl FnOnce(Live<'_, LmLibrary<Kernels>, LmRule>),
) {
    with_plans(
        model,
        plans(dense, classes).expect("plans"),
        dense,
        change,
        run,
    );
}

/// The same with plans that are given.
pub fn with_plans(
    model: ModelData,
    plans: ReadPlans,
    dense: u64,
    change: &dyn Fn(&mut [StoredTensor]),
    run: impl FnOnce(Live<'_, LmLibrary<Kernels>, LmRule>),
) {
    let mut stored = weights(dense).expect("weights");
    change(&mut stored);
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let stores = Store::one(PAGES, TABLE);
    let small = Small {
        plans,
        model,
        weights: &numbers,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores,
        request_slots: REQUEST_SLOTS,
    };
    with_session::<LmLibrary<Kernels>, LmRule, _, _>(small, run);
}

/// What the clients of `cases` hear that are served side by side, prompts by `n` tokens a record.
pub fn side_by_side(
    live: &mut Live<'_, LmLibrary<Kernels>, LmRule>,
    cases: &[Published],
    n: u32,
) -> Vec<(Vec<u32>, bool)> {
    let mut cs: Vec<_> = cases
        .iter()
        .map(|c| live.admit(&c.prompt, c.tokens.len() as u32))
        .collect();
    live.whole(&mut cs, n).unwrap_or_else(|e| panic!("{e}"));
    cs.iter_mut().map(|c| c.heard()).collect()
}

/// The published tokens, and a good end.
pub fn right(cases: &[Published]) -> Vec<(Vec<u32>, bool)> {
    cases.iter().map(|c| (c.tokens.clone(), true)).collect()
}

pub fn as_is(_: &mut [StoredTensor]) {}

/// Each request alone, its prompt in one record, then all side by side, with prompts in pieces and
/// token by token. Each client hears the published tokens and its end; alone, the logits that chose
/// its last token are the published ones too.
fn serves(dense: u64) {
    let cases = cases(dense);
    tiny(dense, &as_is, |mut live| {
        for (c, want) in cases.iter().zip(right(&cases)) {
            sampled();
            let mut alone = [live.admit(&c.prompt, c.tokens.len() as u32)];
            live.whole(&mut alone, 64).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(alone[0].heard(), want);
            let launches = sampled();
            assert_eq!(
                launches.len(),
                c.tokens.len(),
                "a launch of the sampler a word"
            );
            let last: Vec<f64> = launches[launches.len() - 1][0]
                .iter()
                .map(|x| f64::from(*x))
                .collect();
            let far = distance(&last, &c.last);
            assert!(
                far < 1e-4,
                "after {:?} the last logits are {far} away",
                c.prompt
            );
        }
        assert_eq!(side_by_side(&mut live, &cases, 8), right(&cases));
        // Prompts one token a record: most rows of a record give no token, in a class of one step a
        // request.
        assert_eq!(side_by_side(&mut live, &cases, 1), right(&cases));
        assert_eq!(side_by_side(&mut live, &cases[..1], 1), right(&cases[..1]));
        live.close();
    });
}

#[test]
fn a_session_serves_latent_attention_in_dense_layers() {
    serves(LAYERS);
}

#[test]
fn a_session_serves_the_model_with_experts() {
    serves(1);
}

/// One class alone, one row a step: a request's prompt goes in token by token. A record with a
/// second request is refused by name, and the two go on in turns, a record each, to their published
/// tokens.
fn one_row_a_step(dense: u64) {
    let cases = cases(dense);
    tiny_with(&ONE, dense, &as_is, |mut live| {
        assert_eq!(side_by_side(&mut live, &cases[..1], 1), right(&cases[..1]));
        let mut cs: Vec<_> = cases[1..3]
            .iter()
            .map(|c| live.admit(&c.prompt, c.tokens.len() as u32))
            .collect();
        let rows: Vec<_> = cs.iter().map(|c| live.row(c, 1)).collect();
        let only = live.plans[0].0;
        assert_eq!(
            live.send_to(only, &mut cs, &[0, 1], &rows),
            Err("Refused(BadBinding)".to_string())
        );
        while cs.iter().any(|c| !c.over) {
            for c in cs.iter_mut().filter(|c| !c.over) {
                live.record(std::slice::from_mut(c), 1)
                    .unwrap_or_else(|e| panic!("{e}"));
            }
        }
        live.whole(&mut cs, 1).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            cs.iter_mut().map(|c| c.heard()).collect::<Vec<_>>(),
            right(&cases[1..3])
        );
        live.close();
    });
}

/// Two step sizes with as many rows, for at most two requests and for eight.
const PLACES: [BatchBucketWire; 2] = [
    BatchBucketWire {
        requests: 2,
        tokens: 16,
    },
    BatchBucketWire {
        requests: 8,
        tokens: 16,
    },
];

/// **A step of more requests than its plan has places for is refused before any launch**, though
/// its rows fit: three requests by the plan for two. Nothing has changed by it, and the three go on
/// by the plan with places for eight, which the choice by size gives them. Two of them get the
/// plan for two.
#[test]
fn more_requests_than_the_places_of_a_plan_are_refused() {
    let cases = cases(LAYERS);
    tiny_with(&PLACES, LAYERS, &as_is, |mut live| {
        let of = |live: &Live<'_, LmLibrary<Kernels>, LmRule>, places| {
            let of_size = live.plans.iter().find(|(_, c)| c.requests == places);
            of_size.expect("a plan of that size").0
        };
        let (two, eight) = (of(&live, 2), of(&live, 8));
        assert_eq!([2, 3].map(|n| live.plan(n, 2 * n)), [two, eight]);
        let mut cs: Vec<_> = cases[..3]
            .iter()
            .map(|c| live.admit(&c.prompt, c.tokens.len() as u32))
            .collect();
        let rows: Vec<_> = cs.iter().map(|c| live.row(c, 1)).collect();
        assert_eq!(
            live.send_to(two, &mut cs, &[0, 1, 2], &rows),
            Err("Refused(BadBinding)".to_string())
        );
        live.whole(&mut cs, 1).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            cs.iter_mut().map(|c| c.heard()).collect::<Vec<_>>(),
            right(&cases[..3])
        );
        live.close();
    });
}

#[test]
fn one_class_of_one_row_serves_dense_layers() {
    one_row_a_step(LAYERS);
}

#[test]
fn one_class_of_one_row_serves_the_model_with_experts() {
    one_row_a_step(1);
}

/// A class of two rows alone, one token a record. A request alone hears its published tokens, also
/// with an embedding of no numbers planted in the row after its own; then two hear theirs side by
/// side.
#[test]
fn one_class_of_two_rows_serves_a_request_alone_and_two() {
    for dense in [LAYERS, 1] {
        let cases = cases(dense);
        tiny_with(&TWO, dense, &as_is, |mut live| {
            assert_eq!(side_by_side(&mut live, &cases[..1], 1), right(&cases[..1]));
            spoil(Some(Row::Last));
            assert_eq!(
                side_by_side(&mut live, &cases[..1], 1),
                right(&cases[..1]),
                "a spoiled row behind the live one"
            );
            spoil(None);
            assert_eq!(
                side_by_side(&mut live, &cases[1..3], 1),
                right(&cases[1..3])
            );
            live.close();
        });
    }
}

/// One of the clients leaves in the middle. It heard its first tokens and no good end, the others
/// hear all of theirs, and so does a request that comes after it, on pages that it gave back.
#[test]
fn a_client_leaves_in_the_middle() {
    let cases = cases(1);
    tiny(1, &as_is, |mut live| {
        let mut cs: Vec<_> = cases
            .iter()
            .map(|c| live.admit(&c.prompt, c.tokens.len() as u32))
            .collect();
        for _ in 0..6 {
            live.record(&mut cs, 10).unwrap_or_else(|e| panic!("{e}"));
        }
        live.cancel(&mut cs[1]).unwrap_or_else(|e| panic!("{e}"));
        cs.push(live.admit(&cases[0].prompt, cases[0].tokens.len() as u32));
        live.whole(&mut cs, 8).unwrap_or_else(|e| panic!("{e}"));
        let heard: Vec<_> = cs.iter_mut().map(|c| c.heard()).collect();
        let mut want = right(&cases);
        let some = heard[1].0.len();
        assert!(
            (1..want[1].0.len()).contains(&some),
            "it left after {some} words"
        );
        want[1] = (want[1].0[..some].to_vec(), false);
        want.push(want[0].clone());
        assert_eq!(heard, want);
        live.close();
    });
}

/// A record does not fill its class: every row after its live ones, up to the last of the class,
/// has place 0, and nothing of them comes into a live row. With an embedding of no numbers planted
/// in the last row of every launch, a request alone hears the published tokens.
#[test]
fn the_rows_behind_the_live_ones_reach_no_token() {
    let cases = cases(1);
    tiny(1, &as_is, |mut live| {
        spoil(Some(Row::Last));
        let mut after = 0;
        for c in &cases {
            places();
            let mut alone = [live.admit(&c.prompt, c.tokens.len() as u32)];
            live.whole(&mut alone, 64).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(
                alone[0].heard(),
                (c.tokens.clone(), true),
                "after {:?}",
                c.prompt
            );
            let launches = places();
            // Every layer makes its own cosines, so each record has a launch for each, all of the
            // same places.
            assert_eq!(
                launches.len(),
                c.tokens.len() * LAYERS as usize,
                "a launch a layer of a record"
            );
            for (at, rows) in launches.iter().enumerate() {
                let record = at / LAYERS as usize;
                let (first, count) = if record == 0 {
                    (0, c.prompt.len())
                } else {
                    (c.prompt.len() + record - 1, 1)
                };
                after += rows.len() - count;
                let want = (0..rows.len()).map(|t| if t < count { (first + t) as i64 } else { 0 });
                assert_eq!(
                    *rows,
                    want.collect::<Vec<_>>(),
                    "record {record}, launch {at}"
                );
            }
        }
        assert!(after > 0, "every record fills its class");
        spoil(None);
        live.close();
    });
}

/// Control: the same plant in the first row, which is live, reaches the tokens.
#[test]
fn a_spoiled_live_row_is_noticed() {
    let case = cases(1).swap_remove(0);
    tiny(1, &as_is, |mut live| {
        spoil(Some(Row::First));
        let mut alone = [live.admit(&case.prompt, case.tokens.len() as u32)];
        let ran = live.whole(&mut alone, 64);
        assert!(
            ran.is_err() || alone[0].heard().0 != case.tokens,
            "no word noticed it"
        );
        spoil(None);
    });
}

/// Exchanges the numbers of two tensors of one shape.
fn exchanged(all: &mut [StoredTensor], a: &str, b: &str) {
    let at = |name: &str| all.iter().position(|w| w.name == name).expect("a weight");
    let (a, b) = (at(a), at(b));
    let first = all[a].values.clone();
    all[a].values = std::mem::replace(&mut all[b].values, first);
}

/// Planted: the file has two tensors of one shape exchanged and is pinned as it is. Nothing is
/// refused, and the tokens are not the model's: they are those of the separate program with the
/// same fault.
#[test]
fn an_exchanged_weight_gives_other_tokens() {
    let of = |layer: u64, name: &str| format!("model.layers.{layer}.{name}.weight");
    let faults = [
        [of(0, "self_attn.kv_b_proj"), of(1, "self_attn.kv_b_proj")],
        [
            of(1, "mlp.experts.1.up_proj"),
            of(1, "mlp.experts.3.up_proj"),
        ],
        [
            of(2, "mlp.experts.0.gate_proj"),
            of(2, "mlp.experts.0.up_proj"),
        ],
    ];
    let cases = cases(1);
    for [a, b] in &faults {
        let wrong = |all: &mut [StoredTensor]| exchanged(all, a, b);
        tiny(1, &wrong, |mut live| {
            let heard = side_by_side(&mut live, &cases, 8);
            assert_ne!(heard, right(&cases), "{a} and {b}");
            let same = |c: &Published| (greedy(1, &c.prompt, c.tokens.len(), &wrong).0, true);
            assert_eq!(
                heard,
                cases.iter().map(same).collect::<Vec<_>>(),
                "{a} and {b}"
            );
            live.close();
        });
    }
}

/// Planted: the file is right, and a weight's list names two experts in each other's place, or an
/// expert's up before its gate. Nothing is refused, and the tokens are those of the separate
/// program with these tensors exchanged. So the order of a list is the model's word, which only a
/// test against the authors' order holds (`the_experts_stand_in_the_authors_order` in the model's
/// crate).
#[test]
fn an_exchanged_order_in_a_list_gives_other_tokens() {
    let cases = cases(1);
    let of =
        |layer: u64, name: &str| format!("model.layers.{layer}.mlp.experts.{name}_proj.weight");
    for [a, b] in [
        [of(1, "1.gate"), of(1, "3.gate")],
        [of(2, "0.gate"), of(2, "0.up")],
        [of(1, "1.down"), of(1, "3.down")],
    ] {
        let mut model = model_of(reference(1).expect("a model").data);
        let mut lists = model.weights.iter_mut().map(|source| &mut source.tensors);
        let list = lists
            .find(|list| list.iter().any(|t| t.name == a))
            .expect("a list");
        let at = |name: &str| {
            list.iter()
                .position(|t| t.name == name)
                .expect("in the same list")
        };
        let (i, j) = (at(&a), at(&b));
        assert_eq!(list[i].shape, list[j].shape);
        list.swap(i, j);
        of_model(model, &CLASSES, 1, &as_is, |mut live| {
            let heard = side_by_side(&mut live, &cases, 8);
            assert_ne!(heard, right(&cases), "{a} and {b}");
            let wrong = |all: &mut [StoredTensor]| exchanged(all, &a, &b);
            let same = |c: &Published| (greedy(1, &c.prompt, c.tokens.len(), &wrong).0, true);
            assert_eq!(
                heard,
                cases.iter().map(same).collect::<Vec<_>>(),
                "{a} and {b}"
            );
            live.close();
        });
    }
}
