//! RWKV-7's prompts in pieces: a record takes several tokens of a request and carries its state
//! through them, beside the answers of others. Against the 64-bit reference of
//! `reference/tiny_rwkv7.py`, which runs one token a step. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_params::{
    InvocationParams, ParamFault, ParamNames,
};
use coral_plan_ir::data::{AssertData, PlanData, VarData};
use coral_plan_ir::ids::ParamIx;
use coral_plan_schema::token_step::PromptForm;
use rwkv7_model::Rwkv7;
use rwkv7_run::{model, plans_for, reference, PIECE_ROWS};
use rwkv7_run::pieces::{self, cases, Case, Faulted, PIECES};
use rwkv7_run::served::{start_with, Server};
use rwkv7_run::watch::Fault;

/// The frame's parameters that count a record's tokens, requests and outputs.
const TOKENS: u64 = 1;
const REQUESTS: u64 = 2;
const OUTPUTS: u64 = 3;

fn server(slots: u32, piece: u32) -> Server<Rwkv7> {
    start_with::<Rwkv7, _, _>(slots, piece, |c| assert!(c.stores.is_empty()))
        .unwrap_or_else(|n| panic!("no start: {:?}", n.why))
}

/// Of 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65 and 300 tokens.
fn long() -> Vec<Case> {
    cases(&reference(), "long")
}

/// The one of `n` tokens.
fn of(all: &[Case], n: usize) -> &Case {
    all.iter().find(|c| c.prompt.len() == n).expect("a case")
}

/// A prompt of 300 tokens takes 300 records at one token a record, and 38, 19 or 5 in pieces of 8,
/// 16 or 64. The last of them gives the first of its four tokens, and three more records the
/// others. Every logit of every prompt is the same number, bit for bit, wherever the prompt is cut.
#[test]
fn a_prompt_in_pieces_hears_the_same_in_fewer_records() {
    let sequential = pieces::alone(server(1, 1), &long(), 1);
    assert_eq!(sequential.records.last(), Some(&(300, 300 + 3)));
    assert_eq!(sequential.logits.len(), 12 * 4);
    for (piece, records) in PIECES.into_iter().zip([38, 19, 5]) {
        let all = pieces::alone(server(1, piece), &long(), piece);
        assert_eq!(all.records.last(), Some(&(300, records + 3)));
        assert!(all.logits == sequential.logits, "pieces of {piece}");
    }
}

#[test]
fn many_prompts_in_pieces_with_room_for_three_each_hear_their_own_tokens() {
    for piece in PIECES {
        let mut all = long();
        all.extend(cases(&reference(), "cases"));
        assert_eq!(all.len(), 18);
        pieces::together(server(3, piece), &all);
    }
}

#[test]
fn pieces_of_two_prompts_go_in_beside_a_request_that_answers() {
    let (all, short) = (long(), cases(&reference(), "cases"));
    for (piece, n) in [(8, 7), (16, 15), (16, 7)] {
        pieces::beside(
            server(3, piece),
            piece,
            &short[4],
            [of(&all, 300), of(&all, n)],
        );
    }
}

#[test]
fn a_request_takes_the_unit_of_one_that_left_in_the_middle_of_its_prompt() {
    let (all, short) = (long(), cases(&reference(), "cases"));
    for n in [1, 17] {
        pieces::one_leaves(server(2, 8), &short[4], [of(&all, 300), of(&all, n)]);
    }
}

/// Planted: a piece is told one row too few. A prompt of one token has no such piece, and hears its
/// own tokens.
#[test]
fn a_piece_told_one_too_few_gives_other_tokens() {
    let heard = pieces::with_fault(server(1, 16), &long(), Fault::OneTooFew);
    judged(&heard, &[]);
}

/// Planted: the state that a piece leaves is the one after half of it. The prompt of 9 tokens hears
/// its own four tokens all the same, and its logits show the fault.
#[test]
fn a_state_from_the_middle_of_a_piece_gives_other_tokens() {
    let heard = pieces::with_fault(server(1, 16), &long(), Fault::MidPiece);
    judged(&heard, &[9]);
}

/// Planted: two prompts that go in beside each other go on from each other's states at every
/// record. Both hear other tokens.
#[test]
fn another_requests_state_in_pieces_gives_other_tokens() {
    let all = long();
    let two = [of(&all, 64), of(&all, 65)];
    let as_it_is = pieces::two_with_fault(server(2, 16), two, Fault::None);
    assert_eq!(as_it_is, ([true; 2], 0));
    let (heard, struck) = pieces::two_with_fault(server(2, 16), two, Fault::Exchanged);
    assert!(struck > 0, "it struck");
    assert_eq!(heard, [false; 2]);
}

/// Planted: a prompt goes on from the state that the one before it left in its unit. The first
/// prompt finds an empty unit. A long prompt may outlive what was left, so this asks it of the
/// short one.
#[test]
fn a_state_left_in_the_unit_gives_other_tokens() {
    let heard = pieces::with_fault(server(1, 16), &long(), Fault::LeftOver);
    assert!(heard[0].same_logits && heard[0].struck == 0);
    assert!(heard[1..].iter().all(|h| h.struck > 0));
    assert_eq!((heard[1].n, heard[1].same_tokens), (2, false));
}

/// The fault struck each prompt of more than one token, and moved the logits of each and the tokens
/// of all but those of `lucky` lengths.
fn judged(heard: &[Faulted], lucky: &[usize]) {
    assert_eq!(heard.len(), 12);
    for h in heard {
        assert_eq!((h.struck > 0, h.same_logits), (h.n > 1, h.n == 1), "{h:?}");
        assert_eq!(h.same_tokens, h.n == 1 || lucky.contains(&h.n), "{h:?}");
    }
}

/// **The start finds the parameter that counts a record's requests** in the facts about the states
/// before the pieces, though there is no page. Planted: these facts are bounded by the count of the
/// tokens or of the outputs. The name is then the wrong one, and the start refuses the requests'
/// own parameter, which has several values and no name.
#[test]
fn the_requests_parameter_has_its_name_and_a_wrong_one_is_refused() {
    let m = model().expect("a model");
    let d = plans_for(&m, rwkv7_kernels::catalog, 3, PromptForm::Pieces)
        .unwrap_or_else(|e| panic!("{e}"))
        .deployment;
    let in_pieces = |p: &PlanData| p.frame.params[TOKENS as usize].1 > 3;
    let all: Vec<usize> = (0..d.plans.len())
        .filter(|q| in_pieces(&d.plans[*q]))
        .collect();
    assert_eq!(all.len(), PIECE_ROWS.len());
    for q in all {
        let opened = |bound: u64| {
            let mut d = d.clone();
            let mut states = 0;
            for a in &mut d.plans[q].entry {
                if let AssertData::Stores { view, target } = a {
                    if target.group.words.is_empty() && target.group.linear.constant == -3 {
                        let of = &mut view.bounds[0].terms[0].1;
                        assert!(matches!(of, VarData::Param(ParamIx(REQUESTS))));
                        *of = VarData::Param(ParamIx(bound));
                        states += 1;
                    }
                }
            }
            assert_eq!(states, 6, "three values in each of two layers");
            let places = open_places(&d, q, &mut 0).unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
            assert!(places.cells.is_empty(), "no page");
            let names = ParamNames {
                steps: TOKENS,
                picks: OUTPUTS,
                batched_requests: places.requests_param.unwrap_or(u64::MAX),
                input: u64::MAX,
                back: u64::MAX,
                buffer_part: u64::MAX,
                prev: u64::MAX,
                per_gpu_counts: (u64::MAX, 0),
                each: 0,
            };
            let ranges = &d.plans[q].frame.params;
            let params = InvocationParams::open(ranges, names, InvocationKind::Tokens);
            (places.requests_param, params.map(|_| ()))
        };
        assert_eq!(opened(REQUESTS), (Some(REQUESTS), Ok(())), "plan {q}");
        for wrong in [TOKENS, OUTPUTS] {
            let refused = Err(ParamFault::Unnamed(REQUESTS));
            assert_eq!(opened(wrong), (Some(wrong), refused), "plan {q}");
        }
    }
}
