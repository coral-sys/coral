//! **The tiny language model from prompt to token in the engine's own session on the CPU backend**
//! ([`crate::cpu_session`]). The tokens are compared with the separate program of
//! [`crate::reference`].
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
//!
//! The tokens notice a fault in the model: a weight with another sign, two tensors exchanged
//! (here), a norm left out ([`crate::reference`]) and a wrong page ([`crate::paged`]) each change
//! one.
use crate::cut::{cut, cut_values};
use crate::cpu_session::{with_session, Live, Small, Store, REQUEST_SLOTS};
use crate::reference::{greedy, Change};
use coral_runtime_session::execution_state::names::BlockOrigin;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_plan_ir::model::WeightSourceData;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::tiny::paged::{build_paged, state_ranges, PAGES, PAGE_ROWS};
use coral_test_plans::made_up::Kernels;
use coral_test_plans::tiny::{model, weights, StoredTensor, CLIENTS};

/// The tokens of each request.
const TOKENS: usize = 20;
/// Three prompts of [`CLIENTS`]: of 3 tokens, and of 13 and 40, which are several pages. The leads
/// of all their tokens are above the reference's bound.
const PROMPTS: [usize; 3] = [2, 3, 7];

/// Opens the model with its weights changed by `change`, and gives `run` the session.
fn tiny(change: Change<'_>, run: impl FnOnce(Live<'_, LmLibrary<Kernels>, LmRule>)) {
    tiny_in(change, |_| (), &[], run);
}

/// The same with the model's rows changed by `rows` and the tensors `apart` in a second file. A row
/// may name the parts of a tensor that [`cut`] makes of it.
fn tiny_in(
    change: Change<'_>,
    rows: impl FnOnce(&mut [WeightSourceData]),
    apart: &[String],
    run: impl FnOnce(Live<'_, LmLibrary<Kernels>, LmRule>),
) {
    let mut stored = weights().expect("weights");
    change(&mut stored);
    let whole = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .map(|w| w.values.clone())
    };
    let numbers = |name: &str| cut_values(whole, name, PARTS as usize);
    let mut plans = build_paged().expect("plans");
    state_ranges(&mut plans.deployment);
    let mut model = model_of(model().expect("a model").data);
    rows(&mut model.weights);
    let stores = Store::one(PAGES, (32, 16));
    let small = Small {
        plans,
        model,
        weights: &numbers,
        apart,
        page_rows: PAGE_ROWS,
        stores,
        request_slots: REQUEST_SLOTS,
    };
    with_session::<LmLibrary<Kernels>, LmRule, _, _>(small, run);
}

/// What three clients hear that are served side by side, prompts by 8 tokens a record.
fn side_by_side(live: &mut Live<'_, LmLibrary<Kernels>, LmRule>) -> Vec<(Vec<u32>, bool)> {
    let mut cs: Vec<_> = PROMPTS
        .iter()
        .map(|p| live.admit(CLIENTS[*p].prompt, TOKENS as u32))
        .collect();
    live.whole(&mut cs, 8).unwrap_or_else(|e| panic!("{e}"));
    cs.iter_mut().map(|c| c.heard()).collect()
}

/// What they should hear of the model with its weights changed by `change`.
fn right(change: Change<'_>) -> Vec<(Vec<u32>, bool)> {
    PROMPTS
        .iter()
        .map(|p| (greedy(CLIENTS[*p].prompt, TOKENS, change), true))
        .collect()
}

fn as_is(_: &mut [StoredTensor]) {}

/// One request alone, then three in one record at a time: each client hears the tokens of the
/// separate program and its end.
#[test]
fn a_session_serves_a_language_model() {
    tiny(&as_is, |mut live| {
        let prompt = CLIENTS[0].prompt;
        let mut alone = [live.admit(prompt, TOKENS as u32)];
        live.whole(&mut alone, 64).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(alone[0].heard(), (greedy(prompt, TOKENS, &as_is), true));
        assert_eq!(side_by_side(&mut live), right(&as_is));
        live.close();
    });
}

/// **A client hears its token in the call that hands it out**, not at the next one: after each
/// record, each of three clients hears the one token that its request slot brought back, and its
/// end with the last. So the gate, which lets a token out when the call has ended, keeps nobody
/// waiting.
#[test]
fn a_token_is_heard_when_it_is_handed_out() {
    tiny(&as_is, |mut live| {
        let mut cs: Vec<_> = PROMPTS
            .iter()
            .map(|p| live.admit(CLIENTS[*p].prompt, TOKENS as u32))
            .collect();
        let mut heard = 0;
        while cs.iter().any(|c| !c.over) {
            let shown = live.record(&mut cs, 8).unwrap_or_else(|e| panic!("{e}"));
            for (c, token) in cs.iter_mut().zip(shown) {
                let last = c.over && token.is_some();
                assert_eq!(c.heard(), (token.into_iter().collect(), last));
                heard += usize::from(token.is_some());
            }
        }
        assert_eq!(heard, PROMPTS.len() * TOKENS);
        live.close();
    });
}

/// One of three clients leaves in the middle. It heard its first tokens and no good end, and the
/// other two hear all of theirs. A request that comes after it, on pages that it gave back, hears
/// its own.
#[test]
fn a_client_leaves_in_the_middle() {
    tiny(&as_is, |mut live| {
        let mut cs: Vec<_> = PROMPTS
            .iter()
            .map(|p| live.admit(CLIENTS[*p].prompt, TOKENS as u32))
            .collect();
        for _ in 0..4 {
            live.record(&mut cs, 64).unwrap_or_else(|e| panic!("{e}"));
        }
        live.cancel(&mut cs[1]).unwrap_or_else(|e| panic!("{e}"));
        cs.push(live.admit(CLIENTS[0].prompt, TOKENS as u32));
        live.whole(&mut cs, 8).unwrap_or_else(|e| panic!("{e}"));
        let mut want = right(&as_is);
        want[1] = (want[1].0[..4].to_vec(), false);
        want.push((greedy(CLIENTS[0].prompt, TOKENS, &as_is), true));
        assert_eq!(cs.iter_mut().map(|c| c.heard()).collect::<Vec<_>>(), want);
        live.close();
    });
}

/// **A record that was made ahead and does not go gives its plan's block back.** Three clients go
/// on from token to token, and their next record is made while the last one runs. Then a fourth
/// asks for a request slot, so the next record does not go: every plan has its block again, and all
/// four hear their tokens.
#[test]
fn a_record_made_ahead_that_does_not_go_gives_its_block_back() {
    tiny(&as_is, |mut live| {
        let mut cs: Vec<_> = PROMPTS
            .iter()
            .map(|p| live.admit(CLIENTS[*p].prompt, TOKENS as u32))
            .collect();
        while cs.iter().any(|c| c.reads_its_prompt()) {
            live.record(&mut cs, 64).unwrap_or_else(|e| panic!("{e}"));
        }
        let home = |live: &Live<'_, LmLibrary<Kernels>, LmRule>| live.session().look().blocks_home;
        let went = live
            .one_record_after_another(&mut cs, true)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            went,
            Some(BlockOrigin::Closed),
            "the next record was made ahead, and got its words"
        );
        let mut fourth = live.ask(CLIENTS[0].prompt, TOKENS as u32);
        let went = live
            .one_record_after_another(&mut cs, true)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(went, None, "somebody waits for a request slot");
        let (there, all) = home(&live);
        assert!(
            there == all && all > 0,
            "a record that did not go kept its plan's block: {there} of {all} are there"
        );
        cs.push(live.let_in(&mut fourth).expect("a request slot is free"));
        live.whole(&mut cs, 8).unwrap_or_else(|e| panic!("{e}"));
        let mut want = right(&as_is);
        want.push((greedy(CLIENTS[0].prompt, TOKENS, &as_is), true));
        assert_eq!(cs.iter_mut().map(|c| c.heard()).collect::<Vec<_>>(), want);
        live.close();
    });
}

/// The numbers of the tensor `name`.
fn numbers_of<'w>(all: &'w mut [StoredTensor], name: &str) -> &'w mut Vec<f32> {
    &mut all
        .iter_mut()
        .find(|w| w.name == name)
        .expect("a weight")
        .values
}

/// Exchanges the numbers of tensor `name` between the two layers.
fn exchanged(all: &mut [StoredTensor], name: &str) {
    let [a, b] = [0, 1].map(|layer| format!("model.layers.{layer}.{name}.weight"));
    let first = numbers_of(all, &a).clone();
    let second = std::mem::replace(numbers_of(all, &b), first);
    *numbers_of(all, &a) = second;
}

/// Planted: the file has another sign in one tensor, or two tensors of one shape exchanged, and is
/// pinned as it is. Nothing is refused, and the tokens are not the model's: they are those of the
/// separate program with the same fault.
#[test]
fn a_wrong_weight_gives_other_tokens() {
    let sign = |all: &mut [StoredTensor]| {
        numbers_of(all, "model.layers.0.self_attn.o_proj.weight")
            .iter_mut()
            .for_each(|x| *x = -*x);
    };
    let faults: [Change<'_>; 3] = [&sign, &|all| exchanged(all, "self_attn.q_proj"), &|all| {
        exchanged(all, "mlp.gate_proj")
    }];
    for (i, wrong) in faults.into_iter().enumerate() {
        tiny(wrong, |mut live| {
            let heard = side_by_side(&mut live);
            assert_ne!(heard, right(&as_is), "fault {i}");
            assert_eq!(heard, right(wrong), "fault {i}");
            live.close();
        });
    }
}

/// The matrix that the test below cuts, of 24 rows.
const CUT: &str = "model.layers.0.mlp.gate_proj.weight";
/// Its parts, each a tensor of the checkpoint.
const PARTS: u64 = 4;

/// **A weight of several tensors serves the same tokens as the whole matrix.** Its four parts stand
/// in two files, and in neither in the row's order: parts 1 and 3 with the rest of the model, parts
/// 0 and 2 in the second file. Planted: the model's list has two parts exchanged. No check can
/// refuse that, since every shape is right; the tokens are other ones.
#[test]
fn a_weight_of_several_tensors_serves_the_tokens_of_the_whole() {
    let apart = [2, 0].map(|p| format!("{CUT}.{p}"));
    tiny_in(
        &as_is,
        |rows| cut(rows, CUT, PARTS),
        &apart,
        |mut live| {
            assert_eq!(side_by_side(&mut live), right(&as_is));
            live.close();
        },
    );
    let exchanged = |rows: &mut [WeightSourceData]| {
        cut(rows, CUT, PARTS);
        let row = rows
            .iter_mut()
            .find(|r| r.tensors.len() > 1)
            .expect("the row that was cut");
        row.tensors.swap(1, 2);
    };
    tiny_in(&as_is, exchanged, &apart, |mut live| {
        assert_ne!(side_by_side(&mut live), right(&as_is));
        live.close();
    });
}
