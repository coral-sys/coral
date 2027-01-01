//! **One unit reads a request's old rows from the page pool and stores this step's rows there** (a
//! whole step in one unit). Its port ends at the length before the step,
//! `len[s] - T[s+1] + T[s] - 1 - j >= 0`, which is the bound of the pool's entry fact in the same
//! words. So the entry fact alone is the source, as one piece with no cut, and the unit may compute
//! the node that it reads (`nodes_order`, the case of a port that is derived from an entry fact).
//!
//! A port that ends one row too early is taken: it reads stored rows alone. That it leaves out a
//! row of the request is no matter of this rule: the key rule refuses it, which ties the member
//! count to the pin's first guard exactly.
use super::*;
use coral_plan_dataflow::nodes_order::{check_nodes_ordered, CAUSE_NODE_LATER};
use coral_plan_dataflow::reach_reindex::{CAUSE_REINDEX_NEEDS, CAUSE_REINDEX_TARGET};
use coral_plan_dataflow::reindex_words_x::CAUSE_WORDS_UNMATCHED;

/// Entry facts: the pool's rows, the table's two halves, the starts' two bounds and the lengths'
/// lower bound.
const OLD: u64 = 0;
const STARTED: u64 = 3;
const ENDED: u64 = 4;
const COUNTED: u64 = 5;

/// `extra` past the length before the step: `oldlen(s) + extra - 1 - j >= 0`, the position at
/// coordinate `j` and the request at `s`.
fn before_the_step(extra: i64, j: u64, s: u64) -> AffineData {
    aff(
        lin(extra - 1, vec![(-1, D(j))]),
        vec![(1, len_at(s)), (-1, t_at(1, s)), (1, t_at(0, s))],
    )
}

/// The port: the served read with the guard on the position ended before the step.
fn old_rows(g: Geo, extra: i64) -> ViewData {
    let mut v = read_view(g);
    v.guards[2] = before_the_step(extra, 1, 3);
    v
}

/// What the pool holds at the plan's start: the rows of each request from before the step.
fn pool_fact(g: Geo) -> AssertData {
    let mut view = exit_view(g);
    view.guards[0] = before_the_step(0, 0, 2);
    AssertData::Stores {
        view,
        target: exit_target(),
    }
}

/// `len[s] >= 0` for each live request.
fn lengths_said() -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(0, vec![(1, P(S))])],
        guards: vec![],
        conclusion: aff(lin(0, vec![]), vec![(1, len_at(0))]),
    }
}

/// Each term of `at`, and the one fact that shows each goal.
fn map(at: &[u64], shown_by: &[&[u64]]) -> ReindexData {
    ReindexData {
        sig: at.iter().map(|d| lin(0, vec![(1, D(*d))])).collect(),
        hints: shown_by
            .iter()
            .map(|by| MultipliersData {
                pairs: by.iter().map(|i| (1, *i)).collect(),
            })
            .collect(),
    }
}

/// The whole read from the entry fact: position, element, request, page and row are the read's
/// coordinates 1 to 5. The slice's facts are numbered: two a coordinate, then the guards from 12
/// on.
fn from_the_entry() -> PieceData {
    let bounds: Vec<Vec<u64>> = (2..12).map(|i| vec![i]).collect();
    let goals: Vec<&[u64]> = bounds
        .iter()
        .map(Vec::as_slice)
        .chain([&[14][..], &[15], &[16]])
        .collect();
    // A word of request `s` by a fact about each live one; the starts' first fact goes to the most
    // requests, `S <= 2` (fact 15: two a parameter, after the 12 of the box).
    let of_request = |fact, last: &[u64]| FactInstanceData {
        fact,
        map: map(&[3], &[&[6], last]),
    };
    PieceData {
        src: ValSrcData::Entry(OLD),
        reindex: map(&[1, 2, 3, 4, 5], &goals),
        facts: (1..=COUNTED).map(SrcData::Entry).collect(),
        live: vec![
            of_request(STARTED - 1, &[7, 15]),
            of_request(ENDED - 1, &[7]),
            of_request(COUNTED - 1, &[7]),
        ],
        alias: vec![],
    }
}

/// The plan: unit 0 reads the old rows and stores the step's, and computes the node of both.
fn whole_step(g: Geo, read: ViewData) -> DeploymentData {
    let mut d = plan_with(g, read.clone(), write_view(g), served_facts());
    let mut k = contract(vec![read], vec![write_view(g)], vec![write_view(g)]);
    k.body = vec![BodyNodeData {
        op: 0,
        args: vec![],
        len: aff(lin(NE, vec![]), vec![]),
    }];
    k.outputs[0].source = OperandData::Body(0);
    d.contracts = vec![k];
    let mut u = unit(0, vec![read_target()], vec![write_target()]);
    u.binding.body_nodes = vec![node()];
    let p = &mut d.plans[0];
    p.units = vec![u];
    p.entry = vec![pool_fact(g), r1(g, 0), r1(g, 1), r3(), r5(), lengths_said()];
    p.hints = vec![ProofHint::Pieces {
        unit: Some(UnitIx(0)),
        port: 0,
        guards: vec![],
        pieces: vec![from_the_entry()],
    }];
    d
}

/// What the source check and the order check refuse `d` for, and at which unit.
fn asked(d: &DeploymentData) -> [Option<(&'static str, Option<UnitIx>)>; 2] {
    let ns = Arc::new(NodesData { expansions: vec![] });
    [check(d), check_nodes_ordered(d, &ns, &Sequential, &mut 0)].map(|r| match r {
        Ok(()) => None,
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            site,
            ..
        }) => Some((cause, site.unit)),
        Err(other) => panic!("{other:?}"),
    })
}

/// Both checks ask the same piece of the port, so both refuse a wrong one, by the same name.
fn both(cause: &'static str, unit: u64) -> [Option<(&'static str, Option<UnitIx>)>; 2] {
    [Some((cause, Some(UnitIx(unit)))); 2]
}

#[test]
fn a_unit_that_stores_the_steps_rows_reads_the_old_ones_from_the_entry_fact() {
    for g in BOTH {
        assert_eq!(asked(&whole_step(g, old_rows(g, 0))), [None; 2]);
    }
}

/// One row more is the request's first of this step, which nobody stored before it. One row less is
/// stored.
#[test]
fn a_port_past_the_length_before_the_step_is_refused() {
    for g in BOTH {
        for extra in [1, 2] {
            assert_eq!(
                asked(&whole_step(g, old_rows(g, extra))),
                both(CAUSE_REINDEX_NEEDS, 0),
                "{extra} more"
            );
        }
        assert_eq!(
            asked(&whole_step(g, old_rows(g, -1))),
            [None; 2],
            "one less"
        );
        // Today's port, which ends at the row's own position.
        assert_eq!(
            asked(&whole_step(g, read_view(g))),
            both(CAUSE_REINDEX_NEEDS, 0)
        );
    }
}

/// The step's rows cut off as a second piece: no output of the unit itself is there at its entry.
#[test]
fn a_unit_is_no_source_of_its_own_port() {
    for g in BOTH {
        let mut d = whole_step(g, read_view(g));
        let mut own = from_the_entry();
        own.src = ValSrcData::Out {
            unit: UnitIx(0),
            output: 0,
        };
        own.reindex = map(&[], &[]);
        d.plans[0].hints = vec![ProofHint::Pieces {
            unit: Some(UnitIx(0)),
            port: 0,
            guards: vec![split()],
            pieces: vec![from_the_entry(), own],
        }];
        let at = Some(UnitIx(0));
        assert_eq!(
            asked(&d),
            [
                Some((CAUSE_PIECE_NO_SOURCE, at)),
                Some((CAUSE_NODE_LATER, at))
            ]
        );
    }
}

#[test]
fn the_rows_of_another_request_are_no_source() {
    for g in BOTH {
        let good = || whole_step(g, old_rows(g, 0));
        let fact = |d: &mut DeploymentData, change: &dyn Fn(&mut ViewData, &mut TargetData)| {
            let AssertData::Stores { view, target } = &mut d.plans[0].entry[OLD as usize] else {
                unreachable!("the pool's fact")
            };
            change(view, target);
        };
        // The pages are those of request `s`, and the fact says that they hold the rows of the next
        // one.
        let mut named = good();
        fact(&mut named, &|_, t| t.group.linear.constant += 1);
        assert_eq!(asked(&named), both(CAUSE_REINDEX_TARGET, 0));
        // The fact counts the rows by the length of the next one.
        let mut counted = good();
        fact(&mut counted, &|v, _| {
            v.guards[0].words[0].1.index.constant += 1;
        });
        assert_eq!(asked(&counted), both(CAUSE_WORDS_UNMATCHED, 0));
    }
}

/// A unit before the step's own that stores into the pool, and says of no row that it is free, may
/// store over an old one. Over a pool of its own it does not.
#[test]
fn a_write_of_the_pool_before_the_unit_is_refused() {
    for g in BOTH {
        let with = |buffer: u64| {
            let mut d = whole_step(g, old_rows(g, 0));
            let mut v = write_view(g);
            for c in v.cells.iter_mut().chain(&mut v.write_units) {
                c.buffer = BufferIx(buffer);
            }
            d.contracts.push(contract(vec![], vec![v], vec![]));
            let p = &mut d.plans[0];
            p.units.insert(0, unit(1, vec![], vec![]));
            let ProofHint::Pieces { unit: reader, .. } = &mut p.hints[0];
            *reader = Some(UnitIx(1));
            let pool = p.frame.allocs[POOL as usize].clone();
            p.frame.allocs.push(pool);
            p.frame.buffers.push(BufferData {
                alloc: 5,
                first: 0,
                count: 1,
            });
            d
        };
        assert_eq!(asked(&with(POOL)), both(CAUSE_WRITER_BETWEEN, 1));
        assert_eq!(asked(&with(5)), [None; 2]);
    }
}
