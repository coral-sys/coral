//! A value whose elements have two cells, a code and the scale of its block, in whole plans: the
//! smallest token model's table, 4 x 4 numbers, as 16 codes of a byte and 4 scales of 4 bytes. The
//! plans are accepted with the scales after the codes. With the scales on the codes no kernel could
//! keep to its contract, so the plan verifier refuses them by name, also when every contract has a
//! made-up kernel declaration.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_format_tensor::quant::Fp8E4m3Blk;
use coral_op_dense::copy::Lookup;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::sample::Sample;
use coral_plan_ir::plugin::Plugins;
use coral_plan_ir::refusal::Refusal;
use coral_graph_ir::{list, operators};
use coral_plan_units::value_cells::{CAUSE_CELLS_MEET, CAUSE_OUTPUTS_MEET};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::pieces::pieces;
use coral_test_plans::made_up;
use coral_test_plans::plain::Plain;
use coral_test_plans::read::checked;
use coral_test_plans::tiny::embed::{deployment, model};
use coral_test_plans::tiny::paged::state_ranges;

operators! {
    type Operators = [Sample, ClientWord, Weight, Lookup, FeedToken];
    struct Held;
}
type Linked = Plugins<
    Operators,
    (),
    list![F32, I32, I64, U32, Fp8E4m3Blk],
    list![SampleOne<Operators, Held>],
    (),
    made_up::Kernels,
>;

/// The bytes of the codes, and of the four scales, one for 2 x 2 codes.
const CODES: i64 = 16;
const SCALES: i64 = 16;
const WHOLE: i64 = CODES + SCALES;
const SERVE: usize = 0;
const LOAD: usize = 1;

fn lin(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn affine(linear: LinearWire) -> AffineWire {
    AffineWire {
        linear,
        words: vec![],
    }
}

/// The whole table's bytes in `buffer`, as an event reads them.
fn block(buffer: BufferIxWire) -> ViewWire {
    ViewWire {
        rank: 1,
        bounds: vec![lin(WHOLE, vec![])],
        guards: vec![],
        cells: vec![CellWire {
            buffer,
            offset: affine(lin(0, vec![(1, VarWire::Dim(0))])),
            width: 1,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The plain view `v` of the table in 4-byte numbers, as one of codes and scales in one buffer, the
/// first scale at byte `first`.
fn scaled(v: &mut ViewWire, codec: u64, first: i64) {
    let [cell] = &v.cells[..] else {
        panic!("a plain view: {v:?}")
    };
    let (buffer, mut code) = (cell.buffer, cell.offset.clone());
    assert!(
        cell.width == 4 && code.words.is_empty() && code.linear.stride_terms.is_empty(),
        "{v:?}"
    );
    assert!(
        code.linear.constant == 0 && code.linear.terms.iter().all(|(c, _)| c % 4 == 0),
        "{v:?}"
    );
    code.linear.terms.iter_mut().for_each(|(c, _)| *c /= 4);
    let [(1, VarWire::Dim(e))] = code.linear.terms[..] else {
        panic!("one coordinate for the element: {v:?}")
    };
    // Coordinate `x` divided by `c`: two more coordinates, the quotient and the rest, which two
    // guards fix.
    let divide = |v: &mut ViewWire, x: u64, c: i64, quotients: i64| {
        let q = v.rank;
        v.rank += 2;
        v.bounds.extend([lin(quotients, vec![]), lin(c, vec![])]);
        for s in [1, -1] {
            let terms = vec![
                (s, VarWire::Dim(x)),
                (-s * c, VarWire::Dim(q)),
                (-s, VarWire::Dim(q + 1)),
            ];
            v.guards.push(affine(lin(0, terms)));
        }
        q
    };
    let row = divide(v, e, 4, 4);
    let (a, b) = (divide(v, row, 2, 2), divide(v, row + 1, 2, 2));
    let scale = affine(lin(first, vec![(8, VarWire::Dim(a)), (4, VarWire::Dim(b))]));
    let cells = vec![
        CellWire {
            buffer,
            offset: code,
            width: 1,
        },
        CellWire {
            buffer,
            offset: scale,
            width: 4,
        },
    ];
    if !v.write_units.is_empty() {
        v.write_units = vec![cells[0].clone()];
    }
    v.cells = cells;
    v.codec = codec;
}

/// The number of the table's leaf.
fn table() -> u64 {
    deployment().expect("plans").weights[0]
}

/// The deployment with its table stored as codes and scales, the first scale at byte `first` of the
/// table's buffer in every view.
fn coded(first: i64) -> DeploymentWire {
    let tiny = deployment().expect("plans");
    let n = tiny.weights[0];
    let mut d = tiny.data.plain();
    let codec = d.policy.codecs.len() as u64;
    d.policy.codecs.push(RegisteredSpecWire {
        id: "coral/fp8-e4m3-blk".to_string(),
        attributes: vec![0],
    });
    for p in [SERVE, LOAD] {
        let plan = &mut d.plans[p];
        for a in plan.entry.iter_mut().chain(&mut plan.exit) {
            if let AssertWire::Stores { view, target } = a {
                if target.node.base.0 == n {
                    scaled(view, codec, first);
                }
            }
        }
        for unit in &plan.units {
            let k = &mut d.contracts[unit.contract.0 as usize];
            let mut has = false;
            let inputs = k
                .inputs
                .iter_mut()
                .map(|x| &mut x.view)
                .zip(&unit.binding.inputs);
            for (view, target) in inputs.chain(
                k.outputs
                    .iter_mut()
                    .map(|x| &mut x.view)
                    .zip(&unit.binding.outputs),
            ) {
                if target.node.base.0 == n {
                    scaled(view, codec, first);
                    has = true;
                }
            }
            if has {
                smaller(k, BufferIxWire(n));
            }
        }
        for t in plan
            .frame
            .allocs
            .iter_mut()
            .flat_map(|a| &mut a.tiles)
            .filter(|t| t.constant == 64)
        {
            t.constant = WHOLE;
        }
    }
    hinted(d)
}

/// The events of a contract that has the table: a copy moves 32 bytes for 64, a kernel reads the
/// whole table.
fn smaller(k: &mut ContractWire, table: BufferIxWire) {
    for v in k
        .events
        .iter_mut()
        .flat_map(|e| e.reads.iter_mut().chain(&mut e.writes))
    {
        if v.rank == 1 && v.bounds[0].constant == 64 {
            v.bounds[0].constant = WHOLE;
        } else if v.cells.iter().any(|c| c.buffer == table) {
            *v = block(table);
        }
    }
    for a in k
        .events
        .iter_mut()
        .flat_map(|e| &mut e.launches)
        .flat_map(|l| &mut l.args)
    {
        if let ArgWire::Scalar { value, width: 8 } = a {
            if value.linear.constant == 64 {
                value.linear.constant = WHOLE;
            }
        }
    }
}

fn hinted(mut d: DeploymentWire) -> DeploymentWire {
    for p in &mut d.plans {
        p.hints = pieces(p, &d.contracts);
    }
    d
}

/// What `verify_plan` says of `d`, and what `verify_deployment` says of it with each contract
/// declared.
fn answers(d: &DeploymentWire) -> (Option<Refusal>, Result<Option<Refusal>, String>) {
    let mut m = model(4).expect("model").data;
    m.weights[0].codec = RegisteredSpecWire {
        id: "coral/fp8-e4m3-blk".to_string(),
        attributes: vec![0],
    };
    let m = model_of(m);
    let plan = verify_plan::<Linked>(&m, &checked(d)).err();
    let mut data = checked(d);
    state_ranges(&mut data);
    let deployment = made_up::refusal::<Linked>(&m, &data);
    (plan, deployment)
}

/// Both refuse `d` for this cause; the refusal's plan and values.
fn refused(what: &str, d: &DeploymentWire, want: &str) -> (Option<u64>, Vec<i64>) {
    let (plan, deployment) = answers(d);
    println!(
        "{what}\n  verify_plan: {plan:?}\n  verify_deployment, on made-up kernels: {deployment:?}"
    );
    match deployment {
        Ok(Some(Refusal::Failed { cause, .. })) => assert_eq!(cause, want, "{what}"),
        other => panic!("{what}, on made-up kernels: {other:?}"),
    }
    plan_refused(what, plan, want)
}

/// `plan` is a refusal for this cause; its plan and values.
fn plan_refused(what: &str, plan: Option<Refusal>, want: &str) -> (Option<u64>, Vec<i64>) {
    match plan {
        Some(Refusal::Failed {
            cause,
            site,
            values,
            ..
        }) => {
            assert_eq!(cause, want, "{what}");
            (site.plan, values)
        }
        other => panic!("{what}: {other:?}"),
    }
}

#[test]
fn codes_with_their_scales_after_them_are_accepted() {
    assert_eq!(answers(&coded(CODES)), (None, Ok(None)));
}

/// Each view of the table has the scales on the codes, all of them or the last alone. The plans
/// agree with themselves in everything else.
#[test]
fn scales_on_the_codes_are_refused_in_a_kernels_view() {
    let on = |first| {
        refused(
            &format!("the scales from byte {first} on"),
            &coded(first),
            CAUSE_CELLS_MEET,
        )
    };
    // Plan 0, an input, its cells 0 and 1.
    let (plan, values) = on(0);
    assert_eq!(
        (plan, values[0], &values[2..]),
        (Some(SERVE as u64), 0, &[0, 1][..])
    );
    // The first scale on the last four codes, and on the last alone.
    assert_eq!(on(12), on(0));
    assert_eq!(on(CODES - 1), on(0));
}

/// The units are right, and what a plan says to be stored is not: the table on entry of the plan
/// that serves, and on entry or exit of the plan that loads.
#[test]
fn scales_on_the_codes_are_refused_in_a_stored_value() {
    let n = table();
    let facts = |entry: bool, p: usize| {
        let mut d = coded(CODES);
        let plan = &mut d.plans[p];
        let mut found = 0;
        for a in if entry {
            &mut plan.entry
        } else {
            &mut plan.exit
        } {
            if let AssertWire::Stores { view, target } = a {
                if target.node.base.0 == n {
                    view.cells[1].offset.linear.constant = 0;
                    found += 1;
                }
            }
        }
        assert!(found > 0, "no fact of the table in plan {p}");
        refused(
            &format!("a fact of plan {p}, on entry: {entry}"),
            &d,
            CAUSE_CELLS_MEET,
        )
    };
    let (plan, values) = facts(true, SERVE);
    assert_eq!((plan, values[0]), (Some(SERVE as u64), 2));
    let (plan, values) = facts(true, LOAD);
    assert_eq!(
        (plan, values[0]),
        (Some(LOAD as u64), 2),
        "the host's bytes of the weight"
    );
    let (plan, values) = facts(false, LOAD);
    assert_eq!((plan, values[0]), (Some(LOAD as u64), 3));
}

/// A kernel writes a second value beside the first into one buffer: its codes after the first
/// value, its scales on it. The codes, which are the write units, meet nothing. (No node of the
/// graph is this second value, so other rules refuse the plan too, later.) The second value hands
/// on the table's codes, each with a scale beside it.
#[test]
fn the_scales_of_one_output_on_another_output_are_refused() {
    let second = |first_scale: i64| {
        let mut d = coded(CODES);
        let n = BufferIxWire(table());
        let kernel = |u: &UnitWire| !d.contracts[u.contract.0 as usize].body.is_empty();
        let unit = d.plans[SERVE]
            .units
            .iter()
            .position(kernel)
            .expect("a kernel");
        let k = &mut d.contracts[d.plans[SERVE].units[unit].contract.0 as usize];
        let to = k.outputs[0].view.cells[0].buffer;
        let mut view = k
            .inputs
            .iter()
            .find(|p| p.view.cells[0].buffer == n)
            .expect("the table's port")
            .view
            .clone();
        for (cell, constant) in view.cells.iter_mut().zip([64, first_scale]) {
            cell.buffer = to;
            cell.offset.linear.constant = constant;
        }
        view.write_units = vec![view.cells[0].clone()];
        k.outputs.push(OutputWire {
            view,
            ..k.outputs[0].clone()
        });
        let mut bytes = block(to);
        bytes.bounds[0].constant = 128;
        bytes.write_units = bytes.cells.clone();
        k.events[0].writes.push(bytes);
        let plan = &mut d.plans[SERVE];
        let b = &plan.frame.buffers[to.0 as usize];
        plan.frame.allocs[b.alloc as usize].tiles[b.first as usize].constant += 128;
        let outputs = &mut plan.units[unit].binding.outputs;
        outputs.push(outputs[0].clone());
        d
    };
    let what = "two outputs, the second's scales on the first";
    let (plan, values) = refused(what, &second(0), CAUSE_OUTPUTS_MEET);
    assert_eq!((plan, values), (Some(SERVE as u64), vec![0, 1, 0, 1]));
    // With the scales after the codes this rule has nothing to say.
    let (right, _) = answers(&second(80));
    println!("two outputs apart\n  verify_plan: {right:?}");
    assert!(
        !matches!(
            right,
            Some(Refusal::Failed {
                cause: CAUSE_OUTPUTS_MEET | CAUSE_CELLS_MEET,
                ..
            })
        ),
        "{right:?}"
    );
}
