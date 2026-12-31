//! **GPUs that have rows of their own, as many as the record has there.** A step brings each GPU's
//! rows together; how many they are is a parameter of the record, and a fact about the record's
//! numbers says that all of them are live. The next step reads the record's rows. The builder cuts
//! the read where the next GPU's rows begin, and splits the cases by the facts
//! (`coral_plan_schema::pieces`); the value check takes it (`values_case_split`). Every plan is a
//! small one: an upload that leaves the facts, the step that stores the parts, and a reader.
use coral_graph_rewrites::derived::NodesData;
use coral_plan_ir::data::{DeploymentData, ProofHint};
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::reach_reindex::CAUSE_REINDEX_NEEDS;
use coral_plan_dataflow::values_src::{check_value_sources, CAUSE_NO_SOURCE};
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::pieces::pieces;
use coral_test_plans::read::nothing;
use VarWire::Dim as D;
use std::sync::Arc;

/// The numbers of a row, of four bytes each, and the most rows that a GPU has.
pub const WIDTH: i64 = 8;
const EACH: i64 = 2;

pub fn lin(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

pub fn aff(constant: i64, terms: Vec<(i64, VarWire)>) -> AffineWire {
    AffineWire {
        linear: lin(constant, terms),
        words: vec![],
    }
}

/// The record's rows are parameter 0, and GPU `q`'s own count is parameter `1 + q`.
fn count(p: usize) -> VarWire {
    VarWire::Param(ParamIxWire(p as u64))
}

/// The rows of the one buffer from row `from` on, as many as `many` says.
pub fn rows(from: i64, many: LinearWire) -> ViewWire {
    let cell = CellWire {
        buffer: BufferIxWire(0),
        offset: aff(4 * WIDTH * from, vec![(4 * WIDTH, D(0)), (4, D(2))]),
        width: 4,
    };
    ViewWire {
        rank: 3,
        bounds: vec![many, lin(1, vec![]), lin(WIDTH, vec![])],
        guards: vec![],
        cells: vec![cell.clone()],
        write_units: vec![cell],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// `rows`, where parameter `p` says how many.
fn rows_of(from: i64, p: usize) -> ViewWire {
    rows(from, lin(0, vec![(1, count(p))]))
}

/// Their name: row `from + t` of the value.
pub fn named(from: i64) -> TargetWire {
    TargetWire {
        node: NodeIdWire {
            base: NodeIxWire(5),
            sub: 0,
        },
        group: aff(-2, vec![]),
        index: aff(from, vec![(1, D(0))]),
        element: aff(0, vec![(1, D(2))]),
        pin: None,
    }
}

pub fn unit(contract: u64, inputs: Vec<TargetWire>, outputs: Vec<TargetWire>) -> UnitWire {
    UnitWire {
        contract: ContractIxWire(contract),
        binding: BindingWire {
            body_nodes: vec![],
            item_group: aff(-2, vec![]),
            item_index: aff(0, vec![(1, D(0))]),
            inputs,
            outputs,
        },
        stream: StreamIxWire(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

pub fn contract(
    inputs: Vec<ViewWire>,
    outputs: Vec<ViewWire>,
    int_post: Vec<AssertWire>,
) -> ContractWire {
    let writes = outputs.clone();
    let event = EventWire {
        launches: vec![],
        preds: vec![],
        reads: inputs.clone(),
        writes,
        int_pre: vec![],
        int_post,
    };
    let port = |view| PortWire {
        view,
        members: aff(1, vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = |view| OutputWire {
        view,
        source: OperandWire::Input(0),
        live: vec![],
        pin: None,
    };
    ContractWire {
        events: vec![event],
        items: aff(1, vec![]),
        inputs: inputs.into_iter().map(port).collect(),
        body: vec![],
        outputs: outputs.into_iter().map(output).collect(),
    }
}

/// The two facts of GPU `q`: each row that it counts is one of the record's; and where the record
/// has a row behind the ones that it counts, it has all that it can have.
fn facts(q: usize) -> [AssertWire; 2] {
    let from = q as i64 * EACH;
    let fact = |guard, conclusion| AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![guard],
        conclusion,
    };
    let behind = |slack| aff(slack - from, vec![(1, count(0)), (-1, count(1 + q))]);
    [
        fact(aff(-1, vec![(1, count(1 + q))]), behind(0)),
        fact(behind(-1), aff(-EACH, vec![(1, count(1 + q))])),
    ]
}

/// A plan of `gpus` GPUs, whose upload leaves `left`; the reader takes the rows of the whole
/// record.
fn plan(gpus: usize, left: Vec<AssertWire>) -> DeploymentWire {
    let from = |q: usize| q as i64 * EACH;
    let views = (0..gpus).map(|q| rows_of(from(q), 1 + q)).collect();
    let contracts = vec![
        contract(vec![], vec![], left),
        contract(vec![], views, vec![]),
        contract(vec![rows_of(0, 0)], vec![], vec![]),
    ];
    let units = vec![
        unit(0, vec![], vec![]),
        unit(1, vec![], (0..gpus).map(|q| named(from(q))).collect()),
        unit(2, vec![named(0)], vec![]),
    ];
    let most = gpus as i64 * EACH;
    let frame = FrameWire {
        params: [(1, most)]
            .into_iter()
            .chain((0..gpus).map(|_| (0, EACH)))
            .collect(),
        allocs: vec![AllocWire {
            device: 0,
            tiles: vec![lin(most * 4 * WIDTH, vec![])],
        }],
        buffers: vec![BufferWire {
            alloc: 0,
            first: 0,
            count: 1,
        }],
    };
    let mut plan = PlanWire {
        units,
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    };
    plan.hints = pieces(&plan, &contracts);
    DeploymentWire {
        contracts,
        plans: vec![plan],
        ..nothing()
    }
}

fn all_facts(gpus: usize) -> Vec<AssertWire> {
    (0..gpus).flat_map(facts).collect()
}

/// How many pieces the builder cut the read into, and how many of them a fact splits into cases.
fn cut(d: &DeploymentWire) -> Option<(usize, usize)> {
    let [ProofHintWire::Pieces { pieces, .. }] = &d.plans[0].hints[..] else {
        return None;
    };
    Some((
        pieces.len(),
        pieces.iter().filter(|p| !p.facts.is_empty()).count(),
    ))
}

fn check(d: &DeploymentData) -> Option<&'static str> {
    match check_value_sources(
        d,
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut 0,
    ) {
        Ok(()) => None,
        Err(Refusal::Failed { cause, .. }) => Some(cause),
        Err(other) => panic!("{other:?}"),
    }
}

/// The honest plan: the last GPUs may have fewer rows, or none.
#[test]
fn a_record_is_read_from_gpus_that_each_count_their_rows() {
    for gpus in [2, 4] {
        let d = plan(gpus, all_facts(gpus));
        let cut = cut(&d);
        println!("{gpus} GPUs: {cut:?}");
        assert!(
            matches!(cut, Some((pieces, split_by_fact)) if pieces == gpus && split_by_fact > 0),
            "{cut:?}"
        );
        assert_eq!(check(&deployment_of(d)), None, "{gpus} GPUs");
    }
}

/// Without the fact that a GPU counts all rows that fall to it, or with one that allows a row too
/// few, a row of the record may be stored by nobody. The honest plan's own hints do not help.
#[test]
fn a_count_that_may_be_too_small_is_refused() {
    let short = |q: usize| {
        let mut all = all_facts(4);
        if let AssertWire::AllHold { conclusion, .. } = &mut all[2 * q + 1] {
            conclusion.linear.constant += 1;
        }
        all
    };
    let without = |q: usize| {
        (0..4)
            .flat_map(|p| facts(p).into_iter().take(if p == q { 1 } else { 2 }))
            .collect::<Vec<_>>()
    };
    for (what, left) in [
        ("one row fewer", short(1)),
        ("no such fact", without(1)),
        ("no fact at all", vec![]),
    ] {
        let d = plan(4, left.clone());
        assert_eq!(cut(&d), None, "{what}");
        assert_eq!(
            check(&deployment_of(d.clone())),
            Some(CAUSE_NO_SOURCE),
            "{what}"
        );
        if left.len() == 8 {
            let mut lied = d;
            lied.plans[0].hints = plan(4, all_facts(4)).plans.remove(0).hints;
            assert_eq!(
                check(&deployment_of(lied)),
                Some(CAUSE_REINDEX_NEEDS),
                "{what}"
            );
        }
    }
}

/// A certificate is asked in both halves: where the fact holds, and where its guard does not.
#[test]
fn a_piece_that_leans_on_a_fact_needs_both_halves() {
    let honest = deployment_of(plan(4, all_facts(4)));
    let mut tried = 0;
    let ProofHint::Pieces { pieces, .. } = &honest.plans[0].hints[0];
    for (i, piece) in pieces
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.facts.is_empty())
    {
        for h in 0..piece.reindex.hints.len() {
            if piece.reindex.hints[h].pairs.is_empty() {
                continue;
            }
            let mut d = honest.clone();
            let ProofHint::Pieces { pieces, .. } = &mut d.plans[0].hints[0];
            pieces[i].reindex.hints[h].pairs.clear();
            assert_eq!(check(&d), Some(CAUSE_REINDEX_NEEDS), "piece {i}, hint {h}");
            tried += 1;
        }
    }
    assert!(tried >= 8, "{tried} hints taken out");
}
