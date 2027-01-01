//! Controls for the link checks on edges: each refused link differs from an accepted twin in one
//! parent.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test that cannot set up fails"
)]
mod aux_inputs;
mod find;
mod lines;
mod delivered;

use super::*;
use coral_spec::model::value::{TensorCodec, WordKindData};
use coral_runtime_plugin::plugin::tensor::{TensorData, TensorRef};

/// The form of an input token: one `u32`.
fn token_id() -> StepInputForm {
    StepInputForm {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: Vec::new(),
        width: 4,
    }
}

/// A schema with a prompt edge (the input edge) and a round edge (the chain edge), as block
/// refinement has.
fn rounds_schema(prompt_kept: bool) -> StepSchema {
    StepSchema {
        rule: RuleStages {
            stage: 0,
            input_stage: 2,
            first_stage: 3,
            input_first: true,
            fed: true,
            across: 0,
            within: 0,
            feed: None,
        },
        edges: vec![
            StepEdge {
                id: 0,
                chains: false,
                kept: prompt_kept,
            },
            StepEdge {
                id: 1,
                chains: false,
                kept: false,
            },
        ],
        input: 0,
        chain: 1,
        windows: Vec::new(),
        load_edge: 9,
        load_stage: 1,
        input_form: token_id(),
        values: Vec::new(),
        numbers: crate::lineage::keys::ledger_for_kinds(&[], 0),
    }
}

/// The schema of a rule whose first output step takes in no input token: round 1 follows the last
/// prompt step on the prompt edge alone.
fn block_schema() -> StepSchema {
    let mut g = rounds_schema(true);
    g.rule = RuleStages {
        input_first: false,
        fed: false,
        across: 1,
        within: 1,
        ..g.rule
    };
    g
}

fn link<'t>(parents: &'t [(u64, &'t [&'t StepHandle])], take: LinkInputs<'t>) -> StepsToLink<'t> {
    StepsToLink {
        parents,
        take,
        marks: &[],
    }
}

fn check(s: &Lineage, l: &StepsToLink) -> Result<(), CallRefusal> {
    s.check_link(l)
}

/// Adds the link's steps after checking it; the token of the last one.
fn add(s: &mut Lineage, l: &StepsToLink) -> StepHandle {
    assert!(check(s, l).is_ok());
    s.link(l).pop().unwrap()
}

/// Block refinement: prompt steps one at a time, round 1 after the last prompt step, then round 2.
/// Round 2 must keep the prompt parent of round 1; a round 2 on the first prompt step is refused.
#[test]
fn a_link_that_moves_a_kept_parent_is_refused() {
    let mut s = Lineage::open(rounds_schema(true), 1);
    let r = s
        .register(
            ReqId(0),
            vec![7, 0, 0, 0, 8, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let p1 = add(
        &mut s,
        &link(
            &[(0, &[&r]), (1, &[&r])],
            LinkInputs::Input {
                root: &r,
                lo: 0,
                hi: 1,
            },
        ),
    );
    let p2 = add(
        &mut s,
        &link(
            &[(0, &[&p1]), (1, &[&r])],
            LinkInputs::Input {
                root: &r,
                lo: 1,
                hi: 2,
            },
        ),
    );
    let r1 = add(
        &mut s,
        &link(&[(0, &[&p2]), (1, &[&r])], LinkInputs::Parent),
    );
    // Twin: round 2 keeps round 1's prompt parent.
    assert!(check(&s, &link(&[(0, &[&p2]), (1, &[&r1])], LinkInputs::Parent)).is_ok());
    // Control: two prompt tokens in one link, on a prompt edge that does not chain (twin: one token
    // a link, above).
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&r]), (1, &[&r])],
                LinkInputs::Input {
                    root: &r,
                    lo: 0,
                    hi: 2
                }
            )
        ),
        Err(CallRefusal::BadBinding)
    ));
    // Control: round 2 moves the prompt parent to round 1, which follows all of the prompt too.
    assert!(matches!(
        check(&s, &link(&[(0, &[&r1]), (1, &[&r1])], LinkInputs::Parent)),
        Err(CallRefusal::BadBinding)
    ));
}

/// A step after a request's input reads no input step that stopped short of the last input token
/// (here the prompt edge is not kept, so only this rule tells the two links apart).
#[test]
fn a_step_after_the_input_on_an_unfinished_input_step_is_refused() {
    let mut s = Lineage::open(rounds_schema(false), 1);
    let r = s
        .register(
            ReqId(0),
            vec![7, 0, 0, 0, 8, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let p1 = add(
        &mut s,
        &link(
            &[(0, &[&r]), (1, &[&r])],
            LinkInputs::Input {
                root: &r,
                lo: 0,
                hi: 1,
            },
        ),
    );
    let p2 = add(
        &mut s,
        &link(
            &[(0, &[&p1]), (1, &[&r])],
            LinkInputs::Input {
                root: &r,
                lo: 1,
                hi: 2,
            },
        ),
    );
    let r1 = add(
        &mut s,
        &link(&[(0, &[&p2]), (1, &[&r])], LinkInputs::Parent),
    );
    // Twin: round 2 on the last prompt step.
    assert!(check(&s, &link(&[(0, &[&p2]), (1, &[&r1])], LinkInputs::Parent)).is_ok());
    // Control: round 2 on the first prompt step.
    assert!(matches!(
        check(&s, &link(&[(0, &[&p1]), (1, &[&r1])], LinkInputs::Parent)),
        Err(CallRefusal::BadBinding)
    ));
    // Control: round 2 on no prompt step. Its input chain would be itself alone.
    assert!(matches!(
        check(&s, &link(&[(0, &[&r]), (1, &[&r1])], LinkInputs::Parent)),
        Err(CallRefusal::BadBinding)
    ));
}

/// A request's last input token is linked once. A second link that takes it in (recomputing the
/// request after its prompt) is refused, even after the first one's step is dropped. A link that
/// stops short of it is accepted, and so is linking again tokens that were lost during the prompt.
/// A refusal ends that link only: the session goes on.
#[test]
fn the_last_input_row_is_linked_once() {
    let mut s = Lineage::open(chain_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0, 2, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    // Input tokens lost during the prompt are linked again.
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    assert!(s.forget_live_step(a1).is_ok());
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    let a2 = add(
        &mut s,
        &link(
            &[(0, &[&a1])],
            LinkInputs::Input {
                root: &a,
                lo: 1,
                hi: 2,
            },
        ),
    );
    // Twin: a link that stops short of the last input token.
    assert!(check(
        &s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1
            }
        )
    )
    .is_ok());
    // Controls: the last input token again, from the root and from the first step.
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a])],
                LinkInputs::Input {
                    root: &a,
                    lo: 0,
                    hi: 2
                }
            )
        ),
        Err(CallRefusal::InputAlreadyComplete)
    ));
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a1])],
                LinkInputs::Input {
                    root: &a,
                    lo: 1,
                    hi: 2
                }
            )
        ),
        Err(CallRefusal::InputAlreadyComplete)
    ));
    // The request goes on from its last input step, and another request links as before.
    let a3 = add(
        &mut s,
        &link(
            &[(0, &[&a2])],
            LinkInputs::Fed {
                token_count: 1,
                token_id: FedToken::Known(&[5, 0, 0, 0]),
            },
        ),
    );
    assert!(s.is_live(&a3));
    // The last input step is the one that took the last input token: not the root, an earlier input
    // step or a fed step.
    assert!(s.is_last_input(&a2));
    assert!(!s.is_last_input(&a) && !s.is_last_input(&a1) && !s.is_last_input(&a3));
    let b = s
        .register(
            ReqId(1),
            vec![3, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let b1 = add(
        &mut s,
        &link(
            &[(0, &[&b])],
            LinkInputs::Input {
                root: &b,
                lo: 0,
                hi: 1,
            },
        ),
    );
    assert!(matches!(s.request(&b1), Some(ReqId(1))));
    // Dropping the last input step does not let the last input token be linked again.
    assert!(s.forget_live_step(a3).is_ok());
    assert!(s.forget_live_step(a2).is_ok());
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a1])],
                LinkInputs::Input {
                    root: &a,
                    lo: 1,
                    hi: 2
                }
            )
        ),
        Err(CallRefusal::InputAlreadyComplete)
    ));
}

/// A request always takes in its last input token itself. If another request's steps hold its whole
/// prompt, it has no input token left to take after them, and takes its last one again on the step
/// before. A step that goes on from the other request's last input step is the other request's.
#[test]
fn a_request_that_shares_its_whole_prompt_takes_its_last_row_itself() {
    let mut s = Lineage::open(chain_schema(), 1);
    let token_ids = vec![1, 0, 0, 0, 2, 0, 0, 0];
    let a = s
        .register(
            ReqId(0),
            token_ids.clone(),
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let b = s
        .register(
            ReqId(1),
            token_ids,
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    let a2 = add(
        &mut s,
        &link(
            &[(0, &[&a1])],
            LinkInputs::Input {
                root: &a,
                lo: 1,
                hi: 2,
            },
        ),
    );
    // Control: nothing left for b after a's whole prompt.
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a2])],
                LinkInputs::Input {
                    root: &b,
                    lo: 2,
                    hi: 3
                }
            )
        ),
        Err(CallRefusal::OutOfRange)
    ));
    // A step on a's last input step is a's.
    let n = add(&mut s, &link(&[(0, &[&a2])], LinkInputs::Parent));
    assert!(matches!(s.request(&n), Some(ReqId(0))));
    // Twin: b takes its last input token on a's first step.
    let b2 = add(
        &mut s,
        &link(
            &[(0, &[&a1])],
            LinkInputs::Input {
                root: &b,
                lo: 1,
                hi: 2,
            },
        ),
    );
    assert!(matches!(s.request(&b2), Some(ReqId(1))));
    assert!(check(&s, &link(&[(0, &[&b2])], LinkInputs::Parent)).is_ok());
}

/// A link that takes in input has its own request's root on every edge but the input edge: another
/// request's root there is refused.
#[test]
fn a_fresh_link_on_another_requests_root_is_refused() {
    let mut s = Lineage::open(rounds_schema(false), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0, 2, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let b = s
        .register(
            ReqId(1),
            vec![3, 0, 0, 0, 4, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    // Twin: the request's own root on the round edge.
    assert!(check(
        &s,
        &link(
            &[(0, &[&a]), (1, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1
            }
        )
    )
    .is_ok());
    // Control: the other request's root on the round edge.
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a]), (1, &[&b])],
                LinkInputs::Input {
                    root: &a,
                    lo: 0,
                    hi: 1
                }
            )
        ),
        Err(CallRefusal::BadBinding)
    ));
}

/// A schema with one edge, on which a request's steps follow each other, as in a model that makes
/// one token after another.
fn chain_schema() -> StepSchema {
    StepSchema {
        rule: RuleStages {
            stage: 0,
            input_stage: 2,
            first_stage: 3,
            input_first: true,
            fed: true,
            across: 0,
            within: 0,
            feed: None,
        },
        edges: vec![StepEdge {
            id: 0,
            chains: true,
            kept: false,
        }],
        input: 0,
        chain: 0,
        windows: Vec::new(),
        load_edge: 1,
        load_stage: 1,
        input_form: token_id(),
        values: Vec::new(),
        numbers: crate::lineage::keys::ledger_for_kinds(&[], 0),
    }
}

/// A request attaches to another request's chain, fed steps included, when that chain's bytes begin
/// its input: one byte different is refused.
#[test]
fn attaching_to_a_chain_with_fed_steps_compares_bytes() {
    let mut s = Lineage::open(chain_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0, 2, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a2 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 2,
            },
        ),
    );
    let a3 = add(
        &mut s,
        &link(
            &[(0, &[&a2])],
            LinkInputs::Fed {
                token_count: 1,
                token_id: FedToken::Known(&[5, 0, 0, 0]),
            },
        ),
    );
    assert!(s.took(&a3, &[1, 0, 0, 0, 2, 0, 0, 0, 5, 0, 0, 0]));
    assert_eq!(
        s.token_ids_of(&a3),
        Some(vec![1, 0, 0, 0, 2, 0, 0, 0, 5, 0, 0, 0])
    );
    assert_eq!(s.token_ids_of(&a), Some(vec![]));
    // Step 0 is the load step, so the input link made steps 1 and 2, and the fed link step 3 on
    // step 2.
    assert_eq!(s.step_number(&a2), Some(2));
    assert_eq!(s.step_number(&a3), Some(3));
    assert_eq!(s.input_parent_number(&a3), Some(Some(2)));
    assert_eq!(s.step_number(&a), None);
    // Twin: the input begins with the chain's three tokens, the fed one included.
    let b = s
        .register(
            ReqId(1),
            vec![1, 0, 0, 0, 2, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    assert!(check(
        &s,
        &link(
            &[(0, &[&a3])],
            LinkInputs::Input {
                root: &b,
                lo: 3,
                hi: 4
            }
        )
    )
    .is_ok());
    // Control: the third token differs in one byte.
    let c = s
        .register(
            ReqId(2),
            vec![1, 0, 0, 0, 2, 0, 0, 0, 5, 1, 0, 0, 6, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a3])],
                LinkInputs::Input {
                    root: &c,
                    lo: 3,
                    hi: 4
                }
            )
        ),
        Err(CallRefusal::TokensDiffer)
    ));
}

/// The session refuses a graph whose kept edge and chain edge both chain, or whose two edges share
/// an id, before it opens.
#[test]
fn a_kept_edge_that_chains_a_repeated_id_or_a_load_clash_is_refused() {
    // Twin: the graph of block refinement.
    assert!(Lineage::check_schema(&rounds_schema(true)));
    // Controls.
    let mut g = rounds_schema(true);
    g.edges[0].chains = true;
    // Twin: a kept edge may chain when the chain edge does not: no step inside a link has a
    // predecessor there.
    assert!(Lineage::check_schema(&g));
    g.edges[1].chains = true;
    assert!(!Lineage::check_schema(&g));
    let mut g = rounds_schema(true);
    g.edges[1].id = 0;
    assert!(!Lineage::check_schema(&g));
    // A kept edge in a graph whose chain edge is its input edge.
    let mut g = rounds_schema(true);
    g.chain = 0;
    assert!(!Lineage::check_schema(&g));
    // The load step's edge is one of the edges, or its stage is the links' stage.
    let mut g = rounds_schema(true);
    g.load_edge = 1;
    assert!(!Lineage::check_schema(&g));
    let mut g = rounds_schema(true);
    g.load_stage = 0;
    assert!(!Lineage::check_schema(&g));
    let mut g = rounds_schema(true);
    g.load_stage = 2;
    assert!(!Lineage::check_schema(&g));
    // An edge between records that names no edge.
    let mut g = rounds_schema(true);
    g.rule.across = 2;
    assert!(!Lineage::check_schema(&g));
}

/// A request's input is accepted only as whole input tokens of the session's form: the format, the
/// shape and the width.
#[test]
fn an_input_of_another_form_is_refused() {
    let t = TensorData::of_u32s(&[1, 2]);
    // Twin: two u32 tokens.
    assert!(token_id().holds(t.as_ref()));
    // Controls: another format, another shape, bytes that are not two tokens.
    let other = TensorRef {
        codec: TensorCodec::Int(WordKindData::I32),
        shape: &[2],
        bytes: &t.bytes,
    };
    assert!(!token_id().holds(other));
    assert!(!token_id().holds(TensorRef {
        codec: t.codec,
        shape: &[2, 1],
        bytes: &t.bytes
    }));
    assert!(!token_id().holds(TensorRef {
        codec: t.codec,
        shape: &[3],
        bytes: &t.bytes
    }));
}

/// A new step's stage follows from its link, both when the last input step is the first output step
/// and when a step after it is. And the token fed at a step is kept.
#[test]
fn a_new_steps_stage_follows_from_its_link() {
    let mut s = Lineage::open(chain_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0, 2, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    let a2 = add(
        &mut s,
        &link(
            &[(0, &[&a1])],
            LinkInputs::Input {
                root: &a,
                lo: 1,
                hi: 2,
            },
        ),
    );
    let a3 = add(
        &mut s,
        &link(
            &[(0, &[&a2])],
            LinkInputs::Fed {
                token_count: 1,
                token_id: FedToken::Known(&[5, 0, 0, 0]),
            },
        ),
    );
    assert_eq!(
        [&a, &a1, &a2, &a3].map(|t| s.step_stage(t)),
        [None, Some(2), Some(3), Some(0)]
    );
    assert!(s.fed_input_token(&a2).is_none());
    assert_eq!(s.fed_input_token(&a3), Some(&[5u8, 0, 0, 0][..]));
    // The prompt edge is not kept here: the step after the first output step has the root there.
    let mut g = block_schema();
    g.edges[0].kept = false;
    let mut s = Lineage::open(g, 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a]), (1, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    let a2 = add(
        &mut s,
        &link(&[(0, &[&a1]), (1, &[&a])], LinkInputs::Parent),
    );
    let a3 = add(
        &mut s,
        &link(&[(0, &[&a]), (1, &[&a2])], LinkInputs::Parent),
    );
    assert_eq!(
        [&a1, &a2, &a3].map(|t| s.step_stage(t)),
        [Some(2), Some(3), Some(0)]
    );
}

/// A rule whose later steps read the output through a window takes no fed tokens.
#[test]
fn a_fed_link_is_refused_when_the_rule_does_not_feed() {
    let mut g = chain_schema();
    g.rule.fed = false;
    let mut s = Lineage::open(g, 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    // Twin: a link that takes in nothing.
    assert!(check(&s, &link(&[(0, &[&a1])], LinkInputs::Parent)).is_ok());
    // Control: a fed token.
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a1])],
                LinkInputs::Fed {
                    token_count: 1,
                    token_id: FedToken::Known(&[5, 0, 0, 0])
                }
            )
        ),
        Err(CallRefusal::Unsupported)
    ));
}

/// Whether a step's tokens are the first tokens of its request's input is read off its entry: the
/// right number of tokens is accepted, another is refused. The count is the chain's; for a fed step
/// or another request's root there is none.
#[test]
fn a_parent_of_the_same_request_is_read_off_its_row() {
    let mut s = Lineage::open(chain_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let b = s
        .register(
            ReqId(1),
            vec![1, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    assert_eq!(s.input_token_count(&a1, &a), Some(1));
    assert_eq!(s.input_token_count(&a1, &b), None);
    // Twin: the next input token after the one taken.
    assert!(check(
        &s,
        &link(
            &[(0, &[&a1])],
            LinkInputs::Input {
                root: &a,
                lo: 1,
                hi: 2
            }
        )
    )
    .is_ok());
    // Controls: one input token too far, and one already taken.
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a1])],
                LinkInputs::Input {
                    root: &a,
                    lo: 2,
                    hi: 3
                }
            )
        ),
        Err(CallRefusal::TokensDiffer)
    ));
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a1])],
                LinkInputs::Input {
                    root: &a,
                    lo: 0,
                    hi: 1
                }
            )
        ),
        Err(CallRefusal::TokensDiffer)
    ));
    let a3 = add(
        &mut s,
        &link(
            &[(0, &[&a1])],
            LinkInputs::Input {
                root: &a,
                lo: 1,
                hi: 3,
            },
        ),
    );
    assert_eq!(s.input_token_count(&a3, &a), Some(3));
    let a4 = add(
        &mut s,
        &link(
            &[(0, &[&a3])],
            LinkInputs::Fed {
                token_count: 1,
                token_id: FedToken::Known(&[9, 0, 0, 0]),
            },
        ),
    );
    assert_eq!(s.input_token_count(&a4, &a), None);
}

/// When the first output step takes in no input token, a step that goes on has an input step on the
/// input edge, and an output step or the root on the edge between records.
#[test]
fn a_step_that_goes_on_from_a_step_of_a_wrong_stage_is_refused() {
    let mut s = Lineage::open(block_schema(), 1);
    let r = s
        .register(
            ReqId(0),
            vec![7, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let p = add(
        &mut s,
        &link(
            &[(0, &[&r]), (1, &[&r])],
            LinkInputs::Input {
                root: &r,
                lo: 0,
                hi: 1,
            },
        ),
    );
    // Control: the one prompt step on the round edge. It has no parent on the prompt edge, so the
    // kept edge asks for the root there.
    assert!(matches!(
        check(&s, &link(&[(0, &[&r]), (1, &[&p])], LinkInputs::Parent)),
        Err(CallRefusal::BadBinding)
    ));
    // Twin: round 1 on the prompt step, over the prompt edge.
    let r1 = add(&mut s, &link(&[(0, &[&p]), (1, &[&r])], LinkInputs::Parent));
    // Control: a round 1 that reads a round over the prompt edge. It follows no earlier round on
    // the round edge, so no kept edge is compared.
    assert!(matches!(
        check(&s, &link(&[(0, &[&r1]), (1, &[&r])], LinkInputs::Parent)),
        Err(CallRefusal::BadBinding)
    ));
    // Twin: round 2.
    assert!(check(&s, &link(&[(0, &[&p]), (1, &[&r1])], LinkInputs::Parent)).is_ok());
}

/// A round with the root on the prompt edge and on both edges of records is refused, also when it
/// follows the last prompt step over an edge of another use: its request would have output steps
/// but no first one.
#[test]
fn a_first_round_that_follows_no_input_step_is_refused() {
    let mut g = block_schema();
    g.edges.push(StepEdge {
        id: 2,
        chains: false,
        kept: false,
    });
    assert!(Lineage::check_schema(&g));
    let mut s = Lineage::open(g, 1);
    let r = s
        .register(
            ReqId(0),
            vec![7, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let p = add(
        &mut s,
        &link(
            &[(0, &[&r]), (1, &[&r]), (2, &[&r])],
            LinkInputs::Input {
                root: &r,
                lo: 0,
                hi: 1,
            },
        ),
    );
    // Control: the prompt step on the third edge only.
    assert!(matches!(
        check(
            &s,
            &link(&[(0, &[&r]), (1, &[&r]), (2, &[&p])], LinkInputs::Parent)
        ),
        Err(CallRefusal::BadBinding)
    ));
    // Twin: the prompt step on the prompt edge too. It is the first output step.
    let r1 = add(
        &mut s,
        &link(&[(0, &[&p]), (1, &[&r]), (2, &[&p])], LinkInputs::Parent),
    );
    assert_eq!(s.step_stage(&r1), Some(3));
}

/// Whether a link's last step gives an output: it does with the last input token, where the first
/// output step takes that in, and after the input. Where that step takes in no input token, a whole
/// input gives none.
#[test]
fn a_link_gives_an_output_with_the_last_input_row_or_after_it() {
    let mut s = Lineage::open(chain_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0, 2, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    // Twin and control: both tokens of the input, and a link that stops short of the last.
    assert!(s.check_ends_in_output(&link(
        &[(0, &[&a])],
        LinkInputs::Input {
            root: &a,
            lo: 0,
            hi: 2
        }
    )));
    assert!(!s.check_ends_in_output(&link(
        &[(0, &[&a])],
        LinkInputs::Input {
            root: &a,
            lo: 0,
            hi: 1
        }
    )));
    let a2 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 2,
            },
        ),
    );
    assert!(s.check_ends_in_output(&link(
        &[(0, &[&a2])],
        LinkInputs::Fed {
            token_count: 1,
            token_id: FedToken::Known(&[5, 0, 0, 0])
        }
    )));
    let mut s = Lineage::open(block_schema(), 1);
    let r = s
        .register(
            ReqId(0),
            vec![7, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    assert!(!s.check_ends_in_output(&link(
        &[(0, &[&r]), (1, &[&r])],
        LinkInputs::Input {
            root: &r,
            lo: 0,
            hi: 1
        }
    )));
    let p = add(
        &mut s,
        &link(
            &[(0, &[&r]), (1, &[&r])],
            LinkInputs::Input {
                root: &r,
                lo: 0,
                hi: 1,
            },
        ),
    );
    assert!(s.check_ends_in_output(&link(&[(0, &[&p]), (1, &[&r])], LinkInputs::Parent)));
}

/// Which steps of a link give outputs: of an input link, the step that takes in the input's end, or
/// none; of fed tokens, each; of a round, its one step.
#[test]
fn an_input_gives_its_last_step_and_fed_tokens_give_each() {
    const FOUR: [u8; 16] = [5, 0, 0, 0, 6, 0, 0, 0, 8, 0, 0, 0, 9, 0, 0, 0];
    let mut s = Lineage::open(chain_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0, 2, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    assert_eq!(
        s.outputs(&link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 2
            }
        )),
        (1, 1)
    );
    assert_eq!(
        s.outputs(&link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1
            }
        )),
        (0, 0)
    );
    let a2 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 2,
            },
        ),
    );
    let fed = |rows: u32| LinkInputs::Fed {
        token_count: rows,
        token_id: FedToken::Known(&FOUR[..4 * rows as usize]),
    };
    assert_eq!(s.outputs(&link(&[(0, &[&a2])], fed(1))), (0, 1));
    assert_eq!(s.outputs(&link(&[(0, &[&a2])], fed(4))), (0, 4));
    let mut s = Lineage::open(block_schema(), 1);
    let r = s
        .register(
            ReqId(0),
            vec![7, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let p = add(
        &mut s,
        &link(
            &[(0, &[&r]), (1, &[&r])],
            LinkInputs::Input {
                root: &r,
                lo: 0,
                hi: 1,
            },
        ),
    );
    assert_eq!(
        s.outputs(&link(&[(0, &[&p]), (1, &[&r])], LinkInputs::Parent)),
        (0, 1)
    );
}

/// What the leaf holds for a step that reads its token on the GPU: 2147483647. It is one number
/// both in the leaf's format and in a request's, and no token of any vocabulary.
const FILLER: [u8; 4] = [0xff, 0xff, 0xff, 0x7f];

/// `chain_schema` with an edge over which a step reads its token on the GPU; the leaf holds
/// [`FILLER`] then.
fn feed_schema() -> StepSchema {
    let mut g = chain_schema();
    g.edges.push(StepEdge {
        id: 2,
        chains: false,
        kept: false,
    });
    g.rule.feed = Some(DeviceFeed {
        at: 1,
        filler: FILLER.to_vec(),
    });
    g
}

/// A token that only the GPU has is a single one, the output of the very step that the link
/// follows, and the feed edge names that step. Its leaf holds the filler, and no request may share
/// its chain.
#[test]
fn a_token_on_the_gpu_is_the_output_of_the_step_before() {
    let mut s = Lineage::open(feed_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0, 2, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a]), (2, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    let a2 = add(
        &mut s,
        &link(
            &[(0, &[&a1]), (2, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 1,
                hi: 2,
            },
        ),
    );
    let from = |rows, n| LinkInputs::Fed {
        token_count: rows,
        token_id: FedToken::FromStep(n),
    };
    let bad = |l: &StepsToLink| matches!(check(&s, l), Err(CallRefusal::BadBinding));
    // Twins: the output of step 2, which the link follows, on the GPU and from the host.
    assert!(check(&s, &link(&[(0, &[&a2]), (2, &[&a2])], from(1, 2))).is_ok());
    let known = || LinkInputs::Fed {
        token_count: 1,
        token_id: FedToken::Known(&[5, 0, 0, 0]),
    };
    assert!(check(&s, &link(&[(0, &[&a2]), (2, &[&a])], known())).is_ok());
    // Control: two input tokens from one output.
    assert!(bad(&link(&[(0, &[&a2]), (2, &[&a2])], from(2, 2))));
    // Control: the output of another step than the one the link follows.
    assert!(bad(&link(&[(0, &[&a2]), (2, &[&a2])], from(1, 1))));
    // Controls: the feed edge names another step, or none.
    assert!(bad(&link(&[(0, &[&a2]), (2, &[&a1])], from(1, 2))));
    assert!(bad(&link(&[(0, &[&a2]), (2, &[&a])], from(1, 2))));
    // Control: the host has the token, and the feed edge names a step.
    assert!(bad(&link(&[(0, &[&a2]), (2, &[&a2])], known())));
    // The step's leaf holds the filler, and its chain's tokens are not known: no input begins with
    // them.
    let a3 = add(&mut s, &link(&[(0, &[&a2]), (2, &[&a2])], from(1, 2)));
    assert_eq!(s.fed_input_token(&a3), Some(&FILLER[..]));
    assert!(s.took(&a2, &[1, 0, 0, 0, 2, 0, 0, 0]));
    assert!(!s.took(&a3, &[1, 0, 0, 0, 2, 0, 0, 0, 0xff, 0xff, 0xff, 0x7f]));
    assert_eq!(s.token_ids_of(&a3), None);
}

/// A chain of three steps, two of which took their tokens on the GPU, learns its tokens in the
/// order in which the host reads them. Then the chain's tokens are known, so a second request whose
/// input begins with them goes on from it, and one byte different is refused.
#[test]
fn a_learned_token_opens_the_chain_to_another_request() {
    let mut s = Lineage::open(feed_schema(), 1);
    let new = |s: &mut Lineage, q, token_ids: Vec<u8>| {
        s.register(
            ReqId(q),
            token_ids,
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap()
    };
    let a = new(&mut s, 0, vec![1, 0, 0, 0]);
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a]), (2, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    let on_gpu = |s: &mut Lineage, p: &StepHandle, n| {
        add(
            s,
            &link(
                &[(0, &[p]), (2, &[p])],
                LinkInputs::Fed {
                    token_count: 1,
                    token_id: FedToken::FromStep(n),
                },
            ),
        )
    };
    let a2 = on_gpu(&mut s, &a1, 1);
    let a3 = on_gpu(&mut s, &a2, 2);
    // A step that the host feeds after them does not know its chain's tokens either.
    let a4 = add(
        &mut s,
        &link(
            &[(0, &[&a3]), (2, &[&a])],
            LinkInputs::Fed {
                token_count: 1,
                token_id: FedToken::Known(&[8, 0, 0, 0]),
            },
        ),
    );
    let b = new(
        &mut s,
        1,
        vec![1, 0, 0, 0, 5, 0, 0, 0, 7, 0, 0, 0, 9, 0, 0, 0],
    );
    let c = new(
        &mut s,
        2,
        vec![1, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 9, 0, 0, 0],
    );
    let goes_on = |s: &Lineage, root: &StepHandle| {
        check(
            s,
            &link(
                &[(0, &[&a3]), (2, &[root])],
                LinkInputs::Input { root, lo: 3, hi: 4 },
            ),
        )
    };
    s.outputs_read(Ghost::assume_new());
    s.outputs_read(Ghost::assume_new());
    // The two tokens are read; no live step knows them yet.
    assert!(goes_on(&s, &b).is_err());
    // Controls: the later step first, a step of the input, the step itself, a root, and a token of
    // three bytes.
    assert_eq!(
        s.learn(&a3, &a2, &[7, 0, 0, 0]),
        Err(CallRefusal::NotCompleted)
    );
    assert_eq!(
        s.learn(&a1, &a1, &[1, 0, 0, 0]),
        Err(CallRefusal::BadBinding)
    );
    assert_eq!(
        s.learn(&a2, &a2, &[5, 0, 0, 0]),
        Err(CallRefusal::NotCompleted)
    );
    assert_eq!(
        s.learn(&a2, &a, &[5, 0, 0, 0]),
        Err(CallRefusal::BadBinding)
    );
    assert_eq!(s.learn(&a2, &a1, &[5, 0, 0]), Err(CallRefusal::OutOfRange));
    assert_eq!(s.token_ids_of(&a2), None);
    // Twins: in the order of the chain.
    assert_eq!(s.learn(&a2, &a1, &[5, 0, 0, 0]), Ok(()));
    assert_eq!(s.token_ids_of(&a2), Some(vec![1, 0, 0, 0, 5, 0, 0, 0]));
    assert_eq!(s.fed_input_token(&a2), Some(&[5, 0, 0, 0][..]));
    // Control: the tokens of step 1 are known too, but step 3 did not follow it.
    assert_eq!(
        s.learn(&a3, &a1, &[7, 0, 0, 0]),
        Err(CallRefusal::BadBinding)
    );
    assert_eq!(s.learn(&a3, &a2, &[7, 0, 0, 0]), Ok(()));
    // Control: a step learns once.
    assert_eq!(
        s.learn(&a3, &a2, &[7, 0, 0, 0]),
        Err(CallRefusal::BadBinding)
    );
    assert!(goes_on(&s, &b).is_ok());
    assert!(matches!(goes_on(&s, &c), Err(CallRefusal::TokensDiffer)));
    // The step that the host fed learns by the same call.
    assert_eq!(s.learn(&a4, &a3, &[8, 0, 0, 0]), Ok(()));
    assert_eq!(
        s.token_ids_of(&a4),
        Some(vec![1, 0, 0, 0, 5, 0, 0, 0, 7, 0, 0, 0, 8, 0, 0, 0])
    );
}

/// **Two requests whose texts differ in the learned token alone never share a page's key.** The key
/// of a page is made of `last_token_ids` of the step at its end: before that step learned its token
/// there is none, afterwards each request has its own, and what is known is never written again.
#[test]
fn a_page_has_no_key_before_its_last_token_is_learned() {
    let mut s = Lineage::open(feed_schema(), 1);
    let mut ends = Vec::new();
    for q in 0..2 {
        let root = s
            .register(
                ReqId(q),
                vec![1, 0, 0, 0],
                Ghost::assume_new(),
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .ok()
            .unwrap();
        let first = add(
            &mut s,
            &link(
                &[(0, &[&root]), (2, &[&root])],
                LinkInputs::Input {
                    root: &root,
                    lo: 0,
                    hi: 1,
                },
            ),
        );
        let n = s.step_number(&first).unwrap();
        let end = add(
            &mut s,
            &link(
                &[(0, &[&first]), (2, &[&first])],
                LinkInputs::Fed {
                    token_count: 1,
                    token_id: FedToken::FromStep(n),
                },
            ),
        );
        ends.push((first, end));
    }
    let key = |s: &Lineage, k: usize| s.last_token_ids(&ends[k].1, 8);
    assert_eq!([key(&s, 0), key(&s, 1)], [None, None]);
    s.outputs_read(Ghost::assume_new());
    assert_eq!(s.learn(&ends[0].1, &ends[0].0, &[5, 0, 0, 0]), Ok(()));
    // The other request has none still, though its text is the same so far.
    assert_eq!(key(&s, 0), Some((0, vec![1, 0, 0, 0, 5, 0, 0, 0])));
    assert_eq!(key(&s, 1), None);
    assert_eq!(s.learn(&ends[1].1, &ends[1].0, &[6, 0, 0, 0]), Ok(()));
    assert_eq!(key(&s, 1), Some((0, vec![1, 0, 0, 0, 6, 0, 0, 0])));
    // Controls: a known token is not written again, and a step of the other request is no step
    // before this one.
    for (t, before) in [(0, 0), (1, 1), (0, 1)] {
        assert_eq!(
            s.learn(&ends[t].1, &ends[before].0, &[7, 0, 0, 0]),
            Err(CallRefusal::BadBinding)
        );
    }
    assert_eq!(key(&s, 0), Some((0, vec![1, 0, 0, 0, 5, 0, 0, 0])));
}

/// The facts of a step that verified code holds do not change: it learns its tokens before it is
/// claimed.
#[test]
fn a_held_step_learns_nothing() {
    let mut s = Lineage::open(feed_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a]), (2, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    let a2 = add(
        &mut s,
        &link(
            &[(0, &[&a1]), (2, &[&a1])],
            LinkInputs::Fed {
                token_count: 1,
                token_id: FedToken::FromStep(1),
            },
        ),
    );
    s.outputs_read(Ghost::assume_new());
    let held = s.claim(a2).ok().unwrap();
    assert_eq!(
        s.learn(held.step_handle(), &a1, &[5, 0, 0, 0]),
        Err(CallRefusal::StepClaimed)
    );
    let a2 = s.release(held);
    // Twin: the step before it may be held.
    let first = s.claim(a1).ok().unwrap();
    assert_eq!(s.learn(&a2, first.step_handle(), &[5, 0, 0, 0]), Ok(()));
}

/// A link that takes in no input token reads none on the GPU, so on the feed edge it has the
/// request's root: a step there is refused, also the one that the link follows.
#[test]
fn a_link_without_a_row_that_names_a_step_on_the_feed_edge_is_refused() {
    let mut s = Lineage::open(feed_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a]), (2, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    // Twin: the root on the feed edge.
    let a2 = add(
        &mut s,
        &link(&[(0, &[&a1]), (2, &[&a])], LinkInputs::Parent),
    );
    // Controls: the step that the link follows, and the step before that one.
    assert!(matches!(
        check(&s, &link(&[(0, &[&a2]), (2, &[&a2])], LinkInputs::Parent)),
        Err(CallRefusal::BadBinding)
    ));
    assert!(matches!(
        check(&s, &link(&[(0, &[&a2]), (2, &[&a1])], LinkInputs::Parent)),
        Err(CallRefusal::BadBinding)
    ));
    assert!(check(&s, &link(&[(0, &[&a2]), (2, &[&a])], LinkInputs::Parent)).is_ok());
}

/// A rule with no feed edge has no step that reads its token on the GPU.
#[test]
fn a_token_on_the_gpu_is_refused_when_the_rule_has_no_feed_edge() {
    let mut s = Lineage::open(chain_schema(), 1);
    let a = s
        .register(
            ReqId(0),
            vec![1, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap();
    let a1 = add(
        &mut s,
        &link(
            &[(0, &[&a])],
            LinkInputs::Input {
                root: &a,
                lo: 0,
                hi: 1,
            },
        ),
    );
    // Twin: the host has the token.
    assert!(check(
        &s,
        &link(
            &[(0, &[&a1])],
            LinkInputs::Fed {
                token_count: 1,
                token_id: FedToken::Known(&[5, 0, 0, 0])
            }
        )
    )
    .is_ok());
    // Control: only the GPU has it.
    assert!(matches!(
        check(
            &s,
            &link(
                &[(0, &[&a1])],
                LinkInputs::Fed {
                    token_count: 1,
                    token_id: FedToken::FromStep(1)
                }
            )
        ),
        Err(CallRefusal::Unsupported)
    ));
}

/// The feed edge is an edge of its own, which neither chains nor is kept, and the filler is as wide
/// as one input token.
#[test]
fn a_feed_edge_that_is_another_edge_or_a_filler_of_another_width_is_refused() {
    let with = |f: &dyn Fn(&mut StepSchema)| {
        let mut g = feed_schema();
        f(&mut g);
        Lineage::check_schema(&g)
    };
    // Twin.
    assert!(with(&|_| {}));
    // Controls: the input edge, no edge, an edge that chains, one that is kept, and a filler of
    // three bytes.
    assert!(!with(&|g| g.rule.feed = Some(DeviceFeed {
        at: 0,
        filler: FILLER.to_vec()
    })));
    assert!(!with(&|g| g.rule.feed = Some(DeviceFeed {
        at: 2,
        filler: FILLER.to_vec()
    })));
    assert!(!with(&|g| g.edges[1].chains = true));
    assert!(!with(&|g| g.edges[1].kept = true));
    assert!(!with(&|g| g.rule.feed = Some(DeviceFeed {
        at: 1,
        filler: FILLER[..3].to_vec()
    })));
}
