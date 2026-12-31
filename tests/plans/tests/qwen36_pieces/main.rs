//! **The plans of the real Qwen3.6-35B-A3B on one H100 with its prompts in pieces**: decode steps
//! of 1, 2, 4, 8 and 32 requests, and steps of up to 32 requests with 512 and with 2,048 rows. The
//! recurrent layers' contracts say that a row goes on from the row before it. On a CPU; nothing
//! runs on a GPU, and the declarations of its kernels are made up.
//!
//! This is where the pieces of the work meet: the contracts, the plan builder, each rule of the
//! plan check, and the checks of a session's startup.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_qwen36_h100::H100_QWEN36;
use coral_kernel_h100::pools::HEADS_16_2;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::PlanRole;
use coral_model_qwen36::Qwen36;
use coral_device_h100::constants;
use coral_plan_ir::data::AssertData;
use coral_plan_ir::refusal::{Refusal, Site};
use coral_plan_dataflow::reach_reindex::{CAUSE_REINDEX_NEEDS, CAUSE_REINDEX_TARGET};
use coral_plan_dataflow::values_src::CAUSE_WORD_READ;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::{
    AssertWire, ProofHintWire, OperandWire, PieceWire, PlanWire, ValSrcWire, VarWire,
};
use coral_plan_schema::ids::{ParamIxWire, UnitIxWire};
use coral_test_plans::start::check_placement;
use coral_test_plans::qwen36_h100::{plans_of, with_classes_up_to, PAGES, PUBLISHED};
use coral_test_plans::read::{self, ReadPlans};
use coral_test_plans::{config, made_up};
use std::collections::BTreeSet;
use std::sync::LazyLock;

mod open;
#[path = "../support/opens.rs"]
mod opens;

type Whole = LazyLock<Result<ReadPlans, String>>;

static PIECES: Whole = LazyLock::new(|| plans_of(PUBLISHED, &(H100_QWEN36.catalog)(), PAGES));
/// Decode steps alone: a prompt goes in token by token.
static WORDS: Whole = LazyLock::new(|| {
    plans_of(
        PUBLISHED,
        &with_classes_up_to(8, (H100_QWEN36.catalog)()),
        PAGES,
    )
});

fn plans(of: &'static Whole) -> Result<&'static ReadPlans, String> {
    of.as_ref().map_err(Clone::clone)
}

const CLASSES: [(u64, u64); 7] = [
    (1, 1),
    (2, 2),
    (4, 4),
    (8, 8),
    (32, 32),
    (32, 512),
    (32, 2048),
];

/// Each class has a plan, and only one with pieces has a table of picks and kernels that go on from
/// the row before: two in each of the 30 recurrent layers.
#[test]
fn each_class_has_a_plan_and_pieces_alone_carry() -> Result<(), String> {
    let p = plans(&PIECES)?;
    let mut classes = vec![];
    for (built, plan) in p.built.plans.iter().zip(&p.built.deployment.plans) {
        let PlanRole::Serving(class) = built.role else {
            continue;
        };
        classes.push((class.requests, class.tokens));
        let carries = plan.units.iter().filter(|u| {
            let body = &p.built.deployment.contracts[u.contract.0 as usize].body;
            body.iter()
                .flat_map(|n| &n.args)
                .any(|a| matches!(a, OperandWire::Carry { .. }))
        });
        let piece = class.tokens > class.requests;
        assert_eq!(
            (built.has_pick_table, carries.count()),
            (piece, if piece { 60 } else { 0 }),
            "{class:?}"
        );
    }
    assert_eq!(classes, CLASSES);
    Ok(())
}

/// By class: how many units compute the routed experts and the shared one in one launch, and how
/// many are of the shared expert apart.
fn folded_and_apart(p: &ReadPlans) -> Vec<(usize, usize)> {
    let serving = p
        .plans
        .iter()
        .filter(|q| matches!(q.role, PlanRole::Serving(_)));
    let units = |kernels: &[String], name| kernels.iter().filter(|k| k.contains(name)).count();
    serving
        .map(|q| {
            (
                units(&q.kernels, "/moe_pick9"),
                units(&q.kernels, "_shared_"),
            )
        })
        .collect()
}

/// **The seven plans are of one form.** Each of the 40 layers has its experts and the shared one in
/// one unit, in vLLM's order from 8 rows on. Planted: without the folded entries no plan is built,
/// and the refusal names the first cut of the experts' weights, which no other entry covers at
/// every size.
#[test]
fn every_class_takes_the_folded_experts() -> Result<(), String> {
    assert_eq!(folded_and_apart(plans(&PIECES)?), [(40, 0); 7]);
    let mut catalog = (H100_QWEN36.catalog)();
    let all = catalog.entries.len();
    catalog.entries.retain(|e| !e.id.contains("/moe_pick9"));
    assert!(catalog.entries.len() < all, "nothing was planted");
    let why = plans_of(PUBLISHED, &catalog, PAGES)
        .err()
        .ok_or("a plan without the folded experts")?;
    assert!(
        why.contains("Uncovered(") && why.contains("op: \"coral/slice\""),
        "{why}"
    );
    Ok(())
}

#[test]
fn the_plan_verifier_accepts_the_seven_classes() -> Result<(), String> {
    let model = read::model(&Qwen36, config(PUBLISHED)?)?;
    assert_eq!(
        verify_plan::<LmLibrary>(&model, &plans(&PIECES)?.deployment).err(),
        None
    );
    Ok(())
}

/// With each contract declared the whole deployment is certified.
#[test]
fn the_seven_classes_are_certified_on_made_up_kernels() -> Result<(), String> {
    let d = &plans(&PIECES)?.deployment;
    let model = read::model(&Qwen36, config(PUBLISHED)?)?;
    assert_eq!(
        made_up::refusal::<LmLibrary<made_up::Kernels>>(&model, d)?,
        None
    );
    Ok(())
}

/// **Planted, one fault each, in one exit fact of a piece's state: the plans are refused there,
/// each for its own reason.** The fact names the first row of the next request; its hint is gone;
/// its hint has a fact less.
#[test]
fn a_fault_in_a_states_end_is_refused() -> Result<(), String> {
    let model = read::model(&Qwen36, config(PUBLISHED)?)?;
    let honest = &plans(&PIECES)?.built.deployment;
    let of_state = |a: &AssertWire| matches!(a, AssertWire::Stores { target, .. } if target.group.linear.constant == -2 && !target.index.words.is_empty());
    let q = honest
        .plans
        .iter()
        .rposition(|p| p.exit.iter().any(of_state))
        .ok_or("no plan with pieces")?;
    let at = honest.plans[q]
        .exit
        .iter()
        .position(of_state)
        .ok_or("no state")?;
    let own = |h: &ProofHintWire| {
        let ProofHintWire::Pieces { unit, port, .. } = h;
        unit.is_none() && *port == at as u64
    };
    assert_eq!(honest.plans[q].hints.iter().filter(|h| own(h)).count(), 1);
    let refused = |change: &dyn Fn(&mut PlanWire)| {
        let mut d = honest.clone();
        change(&mut d.plans[q]);
        match verify_plan::<LmLibrary>(&model, &read::checked(&d)).err() {
            Some(Refusal::Failed {
                cause,
                site:
                    Site {
                        plan,
                        unit: None,
                        port,
                        ..
                    },
                ..
            }) => {
                assert_eq!((plan, port), (Some(q as u64), Some(at as u64)), "{cause}");
                Some(cause)
            }
            other => panic!("{other:?}"),
        }
    };
    let next_row = refused(&|p| {
        if let AssertWire::Stores { target, .. } = &mut p.exit[at] {
            target.index.linear.constant += 1;
        }
    });
    let no_hint = refused(&|p| p.hints.retain(|h| !own(h)));
    let a_fact_less = refused(&|p| {
        for ProofHintWire::Pieces { pieces, .. } in p.hints.iter_mut().filter(|h| own(h)) {
            pieces[0].live.pop();
        }
    });
    let causes = [CAUSE_REINDEX_TARGET, CAUSE_WORD_READ, CAUSE_REINDEX_NEEDS].map(Some);
    assert_eq!([next_row, no_hint, a_fact_less], causes);
    Ok(())
}

/// **Planted: no kernel and no plan says that each live request has a token.**
/// `T[r + 1] - T[r] >= 1` is said as `T[r + 1] - T[r] >= 0` wherever it stands, so every number
/// that names a fact stays right. A request without a token would leave no new state, and its next
/// step would read what stood in the place before: the plans are refused at their end, where the
/// state of every request has to have its source.
#[test]
fn a_request_that_may_have_no_token_is_refused_at_its_states_end() -> Result<(), String> {
    let model = read::model(&Qwen36, config(PUBLISHED)?)?;
    let mut d = read::checked(&plans(&PIECES)?.built.deployment);
    let mut said = 0;
    let mut weaker = |a: &mut AssertData| {
        if let AssertData::AllHold {
            guards,
            conclusion: c,
            ..
        } = a
        {
            let grows = matches!(&c.words[..], [(1, next), (-1, own)] if next.buffer.0 == own.buffer.0
                && next.index.constant == own.index.constant + 1);
            if grows && guards.is_empty() && c.linear.terms.is_empty() && c.linear.constant == -1 {
                c.linear.constant = 0;
                said += 1;
            }
        }
    };
    for e in d.contracts.iter_mut().flat_map(|k| &mut k.events) {
        e.int_pre
            .iter_mut()
            .chain(&mut e.int_post)
            .for_each(&mut weaker);
    }
    for p in &mut d.plans {
        p.entry.iter_mut().chain(&mut p.exit).for_each(&mut weaker);
    }
    assert!(said > 0, "the fact is said nowhere");
    match verify_plan::<LmLibrary>(&model, &d).err() {
        Some(Refusal::Failed {
            cause,
            site: Site { unit: None, .. },
            ..
        }) => assert_eq!(cause, CAUSE_REINDEX_NEEDS),
        other => panic!("{other:?}"),
    }
    Ok(())
}

/// **Each state has its source in the plan's hints at both ends**, 60 in every class: the port of
/// the old one from a fact at the record's start, whole, and the fact at the end from the kernel
/// that wrote it. The kernels name a piece's first row by the word on the device, the fact by the
/// one in the inbox.
#[test]
fn each_state_has_its_source_at_both_ends() -> Result<(), String> {
    let p = &plans(&PIECES)?.built;
    for (built, plan) in p.plans.iter().zip(&p.deployment.plans) {
        let PlanRole::Serving(class) = built.role else {
            continue;
        };
        let old = |(u, port): (u64, u64)| {
            plan.hints.iter().any(
                |ProofHintWire::Pieces {
                     unit,
                     port: at,
                     guards,
                     pieces,
                 }| {
                    (*unit, *at) == (Some(UnitIxWire(u)), port)
                        && guards.is_empty()
                        && matches!(
                            &pieces[..],
                            [PieceWire {
                                src: ValSrcWire::Entry(_),
                                ..
                            }]
                        )
                },
            )
        };
        let ports = (0..).zip(&plan.units).flat_map(|(u, unit)| {
            let named = (0..)
                .zip(&unit.binding.inputs)
                .filter(|(_, t)| t.group.linear.constant == -3);
            named.map(move |(port, _)| (u, port)).collect::<Vec<_>>()
        });
        let ports: Vec<_> = ports.collect();
        let named = |u: &u64, port: &u64| {
            plan.units[*u as usize].binding.inputs[*port as usize]
                .node
                .base
                .0
        };
        let ports_of: BTreeSet<u64> = ports.iter().map(|(u, port)| named(u, port)).collect();
        assert_eq!(
            (ports.len(), ports.into_iter().filter(|x| old(*x)).count()),
            (60, 60),
            "{class:?}"
        );
        // And what each state is at the record's end comes from the kernel that wrote it.
        let exits = (0u64..)
            .zip(&plan.exit)
            .filter(|(_, a)| matches!(a, AssertWire::Stores { target, .. } if ports_of.contains(&target.node.base.0)));
        let from_kernel = |i: u64| {
            plan.hints.iter().any(
                |ProofHintWire::Pieces {
                     unit, port, pieces, ..
                 }| {
                    (*unit, *port) == (None, i)
                        && matches!(
                            &pieces[..],
                            [PieceWire {
                                src: ValSrcWire::Out { .. },
                                ..
                            }]
                        )
                },
            )
        };
        let exits: Vec<u64> = exits.map(|(i, _)| i).collect();
        assert_eq!(
            (
                exits.len(),
                exits.iter().filter(|i| from_kernel(**i)).count()
            ),
            (60, 60),
            "{class:?}"
        );
    }
    Ok(())
}

/// Verified startup takes the store's live rows from a fact about the batched requests. In a class
/// with pieces those are the requests (parameter 2), and the 60 states are said one a request, at
/// the start and at the end.
#[test]
fn the_states_facts_are_bounded_by_the_requests() -> Result<(), String> {
    let p = &plans(&PIECES)?.built;
    let requests = VarWire::Param(ParamIxWire(2));
    for (built, plan) in p.plans.iter().zip(&p.deployment.plans) {
        let PlanRole::Serving(class) = built.role else {
            continue;
        };
        if class.tokens <= class.requests {
            continue;
        }
        // The names of a piece's start and of its end, each by a word of the batched request.
        let said = |facts: &[AssertWire], group: i64, constant: i64| {
            let of = |a: &&AssertWire| {
                let AssertWire::Stores { view, target } = a else {
                    return false;
                };
                let by_word = matches!(&target.index.words[..], [(1, w)] if w.index.terms == [(1, VarWire::Dim(0))]);
                by_word
                    && (target.group.linear.constant, target.index.linear.constant)
                        == (group, constant)
                    && view.bounds[0].terms == [(1, requests.clone())]
            };
            facts.iter().filter(of).count()
        };
        assert_eq!(
            (said(&plan.entry, -3, 0), said(&plan.exit, -2, -1)),
            (60, 60),
            "{class:?}"
        );
        let units = plan
            .units
            .iter()
            .flat_map(|u| &p.deployment.contracts[u.contract.0 as usize].events);
        let by_requests = units
            .flat_map(|e| &e.int_pre)
            .filter(|a| matches!(a, AssertWire::Distinct { bounds, .. } if bounds[0].terms == [(1, requests.clone())]));
        assert!(
            by_requests.count() >= 60,
            "{class:?}: the written rows differ among the live requests"
        );
    }
    Ok(())
}

/// The card holds the plans beside the pages that the server asks for, and each class with pieces
/// leaves room for fewer pages. Counted: the decode steps of 2 to 32 requests, then with them the
/// step of 1 and the one of 512 rows, then every class.
#[test]
fn the_plans_fit_the_card() -> Result<(), String> {
    let at = constants();
    let most = |list: &[(u64, u64)]| -> Result<u64, String> {
        let mut catalog = (H100_QWEN36.catalog)();
        catalog.batch_buckets[0]
            .buckets
            .retain(|c| list.contains(&(c.requests, c.tokens)));
        let built = plans_of(PUBLISHED, &catalog, PAGES)?.built;
        let bytes = |pages: u64| {
            check_placement(
                &built,
                &[pages as i64, 0, 0, 0, at.max_requests as i64],
                at.first_gpu,
                at.max_plan_device_bytes,
            )
            .map(|m| m.bytes)
        };
        let (one, two) = (bytes(1)?, bytes(2)?);
        assert_eq!(two - one, 10 * HEADS_16_2.PAGE_BYTES as u64);
        let pages = (at.max_plan_device_bytes - one) / (two - one) + 1;
        Ok(pages)
    };
    let (decode, small, all) = (most(&CLASSES[1..5])?, most(&CLASSES[..6])?, most(&CLASSES)?);
    assert!(
        decode > small && small > all && all >= PAGES,
        "{decode} {small} {all}"
    );
    Ok(())
}

/// **No class has more than 2,048 rows.** The bound of the state that a run of rows leaves was
/// measured up to that many, so no contract of the model says that it serves more, and a longer
/// class has no plan.
#[test]
fn a_longer_piece_than_was_measured_has_no_plan() {
    let mut catalog = (H100_QWEN36.catalog)();
    assert_eq!(
        catalog
            .entries
            .iter()
            .flat_map(|e| &e.covers.buckets)
            .map(|c| c.tokens)
            .max(),
        Some(2048)
    );
    catalog.batch_buckets[0]
        .buckets
        .last_mut()
        .expect("the longest class")
        .tokens = 4096;
    let why = plans_of(PUBLISHED, &catalog, PAGES).err().expect("no plan");
    assert!(
        why.contains("Uncovered(") && why.contains("tokens: 4096"),
        "{why}"
    );
}
