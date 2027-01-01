//! What the check says of the units that choose a row's experts and add up what they give, with the
//! shared expert in the same sum: nothing of right ones, and of each wrong one the fault by its
//! name. Faults are planted in the contract that the text is held against, or in the walk's word of
//! where the nodes are.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand};
use super::experts::{behind_one_gate, RANKS};
use crate::calls::{Generation, PinnedCalls};
use crate::checked::unit::WhoHasWhat;
use crate::emit::experts::tests::{D, E, R};
use crate::ir::Element::{Bf16, F32, I32};
use coral_plan_schema::data::{AssertWire, OpKindWire, OperandWire, WordKindWire};
use coral_plan_schema::ids::BufferIxWire;

/// What the check says of `h`'s text for chips of `generation`, against the contract that `change`
/// makes of `h`'s, where the walk says what `lie` makes of its word.
pub(super) fn said(
    h: &Hand,
    generation: Generation,
    change: impl FnOnce(&mut Hand),
    lie: impl FnOnce(&mut WhoHasWhat),
) -> String {
    let mut asked = h.clone();
    change(&mut asked);
    let calls = PinnedCalls::of(generation, vec![]);
    format!("{:?}", h.checked_with(&asked, RANKS as u64, &calls, lie))
}

/// It says this.
pub(super) fn says(all: &str, wanted: &str) {
    assert!(all.contains(wanted), "{wanted}: {all}");
}

/// Which nodes are operator `id`.
pub(super) fn nodes(h: &Hand, id: &str) -> Vec<usize> {
    let is = |b: &usize| h.ops[h.contract.body[*b].op as usize].id == id;
    (0..h.contract.body.len()).filter(is).collect()
}

/// The two generations: v5e gives the choice and what goes with it in a sum each, v6e in one.
const BOTH: [Generation; 2] = [Generation::V5e, Generation::V6e];

/// A layer's experts with the choice of them, whose weights and whose shared expert's gate are the
/// first chip's on all. Every node is taken: those of the routed experts, of the shared one, and
/// the two sums behind.
#[test]
fn a_choice_and_the_sum_over_its_experts_are_taken() {
    let h = behind_one_gate(true);
    for generation in BOTH {
        assert_eq!(said(&h, generation, |_| {}, |_| {}), "[]", "{generation:?}");
    }
}

/// The router alone, with the facts that it leaves of the experts' numbers: each is an expert's,
/// and no two of a row are one.
#[test]
fn a_routers_facts_are_taken() {
    for generation in BOTH {
        let h = with_facts(RANKS as i64);
        assert_eq!(said(&h, generation, |_| {}, |_| {}), "[]", "{generation:?}");
    }
}

/// The router as the served contracts have it, with the facts that they promise where there are so
/// many experts: a rank makes one score of each row, all ranks' scores are one row, and the choice
/// with its weights is left on every rank.
fn with_facts(experts: i64) -> Hand {
    let (rows, d, e) = (R as i64, D as i64, E as i64);
    let mut h = Hand::new(rows, 0);
    let mut each = |element, shape: &[u64]| {
        let one = |rank| {
            let b = h.array(element, shape);
            h.on_chip(b.0 as usize, rank);
            b
        };
        (0..RANKS).map(one).collect::<Vec<_>>()
    };
    let (x, share) = (
        each(Bf16, &[R as u64, D as u64]),
        each(Bf16, &[1, D as u64]),
    );
    let weights = each(F32, &[R as u64, E as u64]);
    let ids = each(I32, &[R as u64, E as u64]);
    let score = |(x, share)| {
        let args = [h.row(x, Bf16, d), h.shared(share, Bf16, 0, d)];
        h.node("coral/matmul", &[1, 1, D as u64, 0], &args, 1)
    };
    let scores: Vec<_> = x.into_iter().zip(share).map(score).collect();
    let row = h.node("coral/concat", &[1; 1 + RANKS], &scores, RANKS as i64);
    let words = [RANKS as u64, E as u64, 0, 1, 1, 1, 1];
    let of = std::slice::from_ref(&row);
    let chosen = h.node("coral/expert-choice", &words[..5], of, e);
    *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
    let shares = h.node("coral/expert-weights", &words, &[row, chosen.clone()], e);
    for (to, own) in weights.into_iter().zip(&ids) {
        h.store(to, F32, e, shares.clone());
        h.store(*own, I32, e, chosen.clone());
    }
    for ids in ids {
        h.event().int_post.extend(facts_of(ids, experts));
    }
    h
}

/// What is promised of one table of experts' numbers: each is from 0 to below so many, and no two
/// of a row are one.
fn facts_of(ids: BufferIxWire, experts: i64) -> [AssertWire; 3] {
    let (rows, e) = (R as i64, E as i64);
    let own = word(ids, WordKindWire::I32, 0, &[(1, dim(0))]);
    let range = |constant, factor| AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(rows * e, &[])],
        guards: vec![],
        conclusion: sum(constant, &[], &[(factor, own.clone())]),
    };
    let own = word(ids, WordKindWire::I32, 0, &[(e, dim(0)), (1, dim(1))]);
    let distinct = AssertWire::Distinct {
        rank: 2,
        bounds: vec![linear(rows, &[]), linear(e, &[])],
        guards: vec![],
        value: sum(0, &[(experts, dim(0))], &[(1, own)]),
    };
    [range(0, 1), range(experts - 1, -1), distinct]
}

/// DeepSeek-V4's router over ranks, its ports as in the contract `all_routes_biased`: the first
/// one's choice by the score and a bias, of which each rank has a copy, on every rank with the
/// facts of it, and on each rank the weights of its own logits. First come the ranks' logits.
fn by_score() -> Hand {
    let (rows, e, x) = (R as i64, E as i64, RANKS as i64);
    let mut h = Hand::new(rows, 0);
    let mut each = |element, shape: &[u64]| {
        let one = |rank| {
            let b = h.array(element, shape);
            h.on_chip(b.0 as usize, rank);
            b
        };
        (0..RANKS).map(one).collect::<Vec<_>>()
    };
    let logits = each(Bf16, &[R as u64, RANKS as u64]);
    let bias = each(F32, &[RANKS as u64]);
    let weights = each(F32, &[R as u64, E as u64]);
    let ids = each(I32, &[R as u64, E as u64]);
    let logits: Vec<_> = logits.into_iter().map(|b| h.row(b, Bf16, x)).collect();
    let first = h.contract.inputs.len();
    let its_bias = h.shared(bias[0], F32, 0, x);
    for (copy, b) in (first + 1..).zip(&bias[1..]) {
        h.shared(*b, F32, 0, x);
        h.contract.inputs[copy].mirror = Some(first as u64);
    }
    let args = [logits[0].clone(), its_bias];
    let chosen = h.node("coral/routed-choice", &[RANKS as u64, E as u64], &args, e);
    *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
    let words = [RANKS as u64, E as u64, 15, 10, 1];
    for (p, own) in ids.into_iter().enumerate() {
        let args = [logits[p].clone(), chosen.clone()];
        let shares = h.node("coral/routed-weights", &words, &args, e);
        h.store(weights[p], F32, e, shares);
        h.store(own, I32, e, chosen.clone());
        h.event().int_post.extend(facts_of(own, x));
    }
    h
}

#[test]
fn a_choice_by_the_score_and_its_weights_are_taken() {
    let h = by_score();
    assert_eq!(said(&h, Generation::V6e, |_| {}, |_| {}), "[]");
    let choice = nodes(&h, "coral/routed-choice")[0];
    let weights = nodes(&h, "coral/routed-weights")[1];
    let other = |b: usize| format!("Node({b}, \"another operator than the node's");
    let changed = |change: &dyn Fn(&mut Hand)| said(&h, Generation::V6e, |h| change(h), |_| {});
    let wider = changed(&|h| h.ops[h.contract.body[choice].op as usize].attributes[1] += 1);
    says(&wider, &other(choice));
    let by_another = changed(&|h| h.ops[h.contract.body[weights].op as usize].attributes[2] = 20);
    says(&by_another, &other(weights));
    // The contract's node takes two operands, and the note's bias is the second.
    let no_bias = changed(&|h| h.contract.body[choice].args.truncate(1));
    says(
        &no_bias,
        &format!("Node({choice}, \"another number of operands than the node has"),
    );
    let moved = said(
        &h,
        Generation::V6e,
        |_| {},
        |who| who.nodes[choice].chip = 3,
    );
    says(&moved, &format!("Node({choice}, \"the first chip's"));
}

/// Planted: the one choice is made by the scores of another chip than the first. The text gives
/// chip 0's choice to all, so it would be another one.
#[test]
fn a_choice_by_another_chips_scores_is_refused() {
    let choice = nodes(&by_score(), "coral/routed-choice")[0];
    let by = |chip: u64| {
        let mut h = by_score();
        h.contract.body[choice].args[0] = OperandWire::Input(chip);
        format!("{:?}", h.on(RANKS as u64).map(|_| ()))
    };
    assert_eq!(by(0), "Ok(())");
    for chip in 1..RANKS as u64 {
        assert!(by(chip).contains("a choice that a chip makes from values of its own"));
    }
}

/// A range that is one too narrow, and numbers of two rows that could be alike, since the rows
/// stand one closer than there are experts. And a table of weights has no such fact.
#[test]
fn facts_that_the_choice_does_not_give_are_refused() {
    let h = with_facts(RANKS as i64);
    let facts = |change: fn(&mut Hand)| said(&h, Generation::V6e, change, |_| {});
    let narrow =
        facts(|h| h.event().int_post = with_facts(RANKS as i64 - 1).event().int_post.clone());
    says(&narrow, "Fact(1, \"a narrower range than the note's");
    says(
        &narrow,
        "Fact(2, \"another sum than a row's first number and an expert's",
    );
    assert!(!narrow.contains("Fact(0,"), "{narrow}");
    let twice = facts(|h| {
        if let AssertWire::Distinct { value, .. } = &mut h.event().int_post[2] {
            value.words[0].1.index.terms[0].0 = 1;
        }
    });
    says(
        &twice,
        "Fact(2, \"another sum than a row's first number and an expert's",
    );
    let other = facts(|h| {
        if let AssertWire::Distinct { value, .. } = &mut h.event().int_post[2] {
            value.words[0].1.buffer = BufferIxWire(2 * RANKS as u64);
        }
    });
    says(
        &other,
        "Fact(2, \"that no two numbers are alike, of words that no result",
    );
}

/// More experts than the text takes, and the weights that another divisor gives.
#[test]
fn another_choice_and_other_weights_are_refused() {
    let h = behind_one_gate(true);
    let (choice, weights) = (
        nodes(&h, "coral/expert-choice"),
        nodes(&h, "coral/expert-weights"),
    );
    let other = |b: usize| format!("Node({b}, \"another operator than the node's");
    let changed = |change: &dyn Fn(&mut Hand)| said(&h, Generation::V6e, |h| change(h), |_| {});
    let wider = changed(&|h| h.ops[h.contract.body[choice[0]].op as usize].attributes[1] += 1);
    says(&wider, &other(choice[0]));
    let among_all = changed(&|h| h.ops[h.contract.body[weights[0]].op as usize].attributes[3] = 0);
    says(&among_all, &other(weights[0]));
    // Said to be another chip's: each would weigh by numbers of its own.
    for b in [choice[0], weights[0]] {
        let moved = said(&h, Generation::V6e, |_| {}, |who| who.nodes[b].chip = 3);
        says(&moved, &format!("Node({b}, \"the first chip's"));
    }
}

/// A chip's part left out and another's taken twice, in the routed experts' sum and in the shared
/// one's; and scores of the chips in another order, so that the gate is not the first one's.
#[test]
fn a_sum_that_leaves_a_chips_part_out_is_refused() {
    let h = behind_one_gate(true);
    let sums = nodes(&h, "coral/add");
    let beside = nodes(&h, "coral/concat");
    let part = |b: usize| format!("Node({b}, \"a sum that does not take every chip's part");
    let changed = |change: &dyn Fn(&mut Hand)| said(&h, Generation::V6e, |h| change(h), |_| {});
    for b in [sums[0], sums[1]] {
        let twice = changed(&|h| {
            let args = &mut h.contract.body[b].args;
            args[2] = args[1].clone();
        });
        says(&twice, &part(b));
    }
    let turned = changed(&|h| h.contract.body[beside[0]].args.swap(0, 1));
    says(&turned, &part(beside[0]));
}

/// The shared expert twice and the routed ones not at all; the routed ones twice; and the shared
/// expert without its gate.
#[test]
fn a_sum_of_other_halves_is_refused() {
    let h = behind_one_gate(true);
    let sums = nodes(&h, "coral/add");
    let last = *sums.last().expect("the sum of both");
    let changed = |change: &dyn Fn(&mut Hand)| said(&h, Generation::V6e, |h| change(h), |_| {});
    for (from, to) in [(1, 0), (0, 1)] {
        let all = changed(&|h| {
            let args = &mut h.contract.body[last].args;
            args[to] = args[from].clone();
        });
        says(
            &all,
            &format!("Node({last}, \"another node than the one before it"),
        );
    }
    let open = changed(&|h| h.contract.body[last].args[1] = OperandWire::Body(sums[1] as u64));
    says(
        &open,
        &format!("Node({last}, \"another node than the one before it"),
    );
}

/// The gate and the up matrix of the shared expert exchanged, and one of the routed experts'
/// matrices in the place of one of its own.
#[test]
fn matrices_of_another_expert_are_refused() {
    let h = behind_one_gate(true);
    let products = nodes(&h, "coral/matmul");
    let (gate, up) = (products[0], products[1]);
    let numbers = |b: usize| format!("Node({b}, \"other numbers of the array than the port's");
    let changed = |change: &dyn Fn(&mut Hand)| said(&h, Generation::V6e, |h| change(h), |_| {});
    let turned = changed(&|h| {
        let own = h.contract.body[gate].args[1].clone();
        h.contract.body[gate].args[1] = h.contract.body[up].args[1].clone();
        h.contract.body[up].args[1] = own;
    });
    says(&turned, &numbers(gate));
    says(&turned, &numbers(up));
}

/// The walk puts the last sum's halves where they are not.
#[test]
fn a_walk_that_exchanges_the_nodes_of_a_group_is_refused() {
    let h = behind_one_gate(true);
    let opened = nodes(&h, "coral/gated-sigmoid")[0];
    let routed = nodes(&h, "coral/expert-sum")[0];
    let all = said(
        &h,
        Generation::V6e,
        |_| {},
        |who| {
            let own = who.nodes[opened].at;
            who.nodes[opened].at = who.nodes[routed].at;
            who.nodes[routed].at = own;
        },
    );
    says(
        &all,
        &format!("Node({opened}, \"another operator than the routed sum has there"),
    );
    says(
        &all,
        &format!("Node({routed}, \"another operator than the routed sum has there"),
    );
}
