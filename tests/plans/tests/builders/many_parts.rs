//! **A read of rows that several outputs stored, a part each**: a step over four GPUs brings each
//! one's rows together, with an output for each GPU's part, and the next step reads all of them as
//! one value. The builder cuts the read into a piece for each part (`coral_plan_schema::pieces`),
//! and the value check takes them. Every plan is a small one of two units.
use super::own_counts::{contract, lin, named, rows, unit, WIDTH};
use coral_graph_rewrites::derived::NodesData;
use coral_plan_ir::data::{DeploymentData, ProofHint};
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::reach_reindex::CAUSE_REINDEX_NEEDS;
use coral_plan_dataflow::values_pieces::CAUSE_PIECE_SHAPE;
use coral_plan_dataflow::values_src::{check_value_sources, CAUSE_NO_SOURCE};
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::pieces::pieces;
use coral_test_plans::read::nothing;
use std::sync::Arc;

/// `many` rows of the one buffer from row `from` on.
fn rows_of(from: i64, many: i64) -> ViewWire {
    rows(from, lin(many, vec![]))
}

/// A plan whose first unit has an output for each of `parts`, its first row and its rows, and whose
/// last unit reads the first `read` rows. `between`: rows that a unit in the middle writes and
/// names otherwise.
fn plan(parts: &[(i64, i64)], read: i64, between: Option<(i64, i64)>) -> DeploymentWire {
    let views = parts
        .iter()
        .map(|(from, rows)| rows_of(*from, *rows))
        .collect();
    let mut contracts = vec![
        contract(vec![], views, vec![]),
        contract(vec![rows_of(0, read)], vec![], vec![]),
    ];
    let mut units = vec![unit(
        0,
        vec![],
        parts.iter().map(|(from, _)| named(*from)).collect(),
    )];
    if let Some((from, rows)) = between {
        contracts.push(contract(vec![], vec![rows_of(from, rows)], vec![]));
        let other = TargetWire {
            node: NodeIdWire {
                base: NodeIxWire(6),
                sub: 0,
            },
            ..named(from)
        };
        units.push(unit(2, vec![], vec![other]));
    }
    units.push(unit(1, vec![named(0)], vec![]));
    let frame = FrameWire {
        params: vec![],
        allocs: vec![AllocWire {
            device: 0,
            tiles: vec![lin(64 * 4 * WIDTH, vec![])],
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

/// Four GPUs of two rows each.
const FOUR: [(i64, i64); 4] = [(0, 2), (2, 2), (4, 2), (6, 2)];

/// How many pieces the builder cut the read into, or none.
fn cut(d: &DeploymentWire) -> Option<usize> {
    let [ProofHintWire::Pieces { guards, pieces, .. }] = &d.plans[0].hints[..] else {
        return None;
    };
    assert_eq!(guards.len() + 1, pieces.len());
    Some(pieces.len())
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

#[test]
fn a_read_of_several_parts_has_a_piece_for_each() {
    // Parts, the rows that are read, and the pieces: a read takes no more of them than it needs,
    // and the last one may be read in part.
    for (parts, read, wanted) in [
        (&FOUR[..], 8, 4),
        (&FOUR, 7, 4),
        (&FOUR, 6, 3),
        (&FOUR, 5, 3),
        (&FOUR, 3, 2),
        (&FOUR[..2], 4, 2),
    ] {
        let d = plan(parts, read, None);
        assert_eq!(cut(&d), Some(wanted), "{read} rows of {parts:?}");
        assert_eq!(check(&deployment_of(d)), None, "{read} rows of {parts:?}");
    }
    // Parts of other sizes, in another order, and eight of them.
    let uneven = [(5, 1), (0, 3), (3, 2), (6, 4)];
    let eight: Vec<_> = (0..8).map(|q| (4 * q, 4)).collect();
    for (parts, read) in [(&uneven[..], 10), (&eight, 32)] {
        let d = plan(parts, read, None);
        assert_eq!(cut(&d), Some(parts.len()), "{parts:?}");
        assert_eq!(check(&deployment_of(d)), None, "{parts:?}");
    }
    // The rows of the first part alone are read point for point from it.
    let first = plan(&FOUR, 2, None);
    assert_eq!((cut(&first), check(&deployment_of(first))), (None, None));
}

#[test]
fn a_row_that_no_part_has_is_read_from_nowhere() {
    // A hole of one row between two parts, one behind the last, and the first row.
    for (parts, read) in [
        ([(0, 2), (2, 1), (4, 2), (6, 2)], 8),
        (FOUR, 9),
        ([(1, 1), (2, 2), (4, 2), (6, 2)], 8),
    ] {
        let d = plan(&parts, read, None);
        assert_eq!(cut(&d), None, "{parts:?}");
        assert_eq!(check(&deployment_of(d)), Some(CAUSE_NO_SOURCE), "{parts:?}");
        // Not with the row of the whole plan either.
        let mut lied = plan(&parts, read, None);
        lied.plans[0].hints = plan(&FOUR, 8, None).plans.remove(0).hints;
        let said = check(&deployment_of(lied));
        println!("PLANTED {parts:?}, {read} rows: {said:?}");
        assert!(said.is_some(), "{parts:?}");
    }
}

/// A fault, what it does to the plan's row of pieces, and why the check refuses it.
type Planted = (&'static str, fn(&mut ProofHint), &'static str);

#[test]
fn a_wrong_row_of_pieces_is_refused() {
    let honest = deployment_of(plan(&FOUR, 8, None));
    assert_eq!(check(&honest), None);
    let with = |fault: fn(&mut ProofHint)| {
        let mut d = honest.clone();
        fault(&mut d.plans[0].hints[0]);
        check(&d)
    };
    let table: [Planted; 8] = [
        (
            "two parts exchanged",
            |ProofHint::Pieces { pieces, .. }| pieces.swap(0, 1),
            CAUSE_REINDEX_NEEDS,
        ),
        (
            "the last two exchanged",
            |ProofHint::Pieces { pieces, .. }| pieces.swap(2, 3),
            CAUSE_REINDEX_NEEDS,
        ),
        (
            "two guards exchanged",
            |ProofHint::Pieces { guards, .. }| guards.swap(0, 1),
            CAUSE_REINDEX_NEEDS,
        ),
        (
            "the first part left out",
            |ProofHint::Pieces { guards, pieces, .. }| {
                guards.remove(0);
                pieces.remove(0);
            },
            CAUSE_REINDEX_NEEDS,
        ),
        (
            "the last part left out",
            |ProofHint::Pieces { guards, pieces, .. }| {
                guards.pop();
                pieces.pop();
            },
            CAUSE_REINDEX_NEEDS,
        ),
        (
            "a cut one row later",
            |ProofHint::Pieces { guards, .. }| guards[1].linear.constant -= 1,
            CAUSE_REINDEX_NEEDS,
        ),
        (
            "a guard too few",
            |ProofHint::Pieces { guards, .. }| {
                guards.pop();
            },
            CAUSE_PIECE_SHAPE,
        ),
        (
            "a guard with a stride",
            |ProofHint::Pieces { guards, .. }| guards[2].linear.stride_terms = vec![(0, 0)],
            CAUSE_PIECE_SHAPE,
        ),
    ];
    for (what, fault, cause) in table {
        assert_eq!(with(fault), Some(cause), "{what}");
    }
}

#[test]
fn a_part_that_is_written_over_is_refused() {
    // The unit in the middle writes one row of the third part.
    let d = plan(&FOUR, 8, Some((4, 1)));
    assert_eq!(cut(&d), Some(4));
    let said = check(&deployment_of(d));
    println!("PLANTED a writer between: {said:?}");
    assert!(said.is_some());
}

/// **Sixteen parts, as four GPUs with four pieces each leave them**, one behind the other and in
/// another order: the read has a piece for each. A search that goes over every order does not end
/// here.
#[test]
fn sixteen_parts_are_put_together_in_any_order() {
    let in_order: Vec<(i64, i64)> = (0..16).map(|q| (2 * q, 2)).collect();
    // The first GPU's four pieces, then the second one's: each lies every fourth place. And an
    // order that jumps.
    let by_gpu: Vec<_> = (0..16).map(|q| (2 * (q / 4 + q % 4 * 4), 2)).collect();
    let jumping: Vec<_> = (0..16).map(|q| (2 * (q * 7 % 16), 2)).collect();
    for parts in [&in_order, &by_gpu, &jumping] {
        let d = plan(parts, 32, None);
        println!("SIXTEEN {parts:?}: {:?} pieces", cut(&d));
        assert_eq!(cut(&d), Some(16), "{parts:?}");
        assert_eq!(check(&deployment_of(d)), None, "{parts:?}");
    }
    // A part that is not there: no piece gives its rows, wherever it lies.
    for gone in [0, 7, 15] {
        let mut parts = jumping.clone();
        parts.retain(|(from, _)| *from != 2 * gone);
        assert_eq!(cut(&plan(&parts, 32, None)), None, "without part {gone}");
    }
}
