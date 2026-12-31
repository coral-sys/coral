//! Rule `KeyForms` on real plans: every key of the tiny, Llama and block diffusion plans is of a
//! known form, the rule finds the count parameters, edges and stages, and one changed key in a real
//! plan is refused, by its phrase and at its unit.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::result_large_err,
    reason = "a test's own helpers fail by panicking and return the refusal"
)]
use coral_planner_lm::plan::run_lengths;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_ir::ids::ParamIx;
use coral_plan_units::key_forms::{EdgeCount, KeyParts, ITEM_KEY, PORT_KEY};
use coral_runtime_execution::session::opened_plans::{open_params, buffer_part::buffer_part_param_of};
use coral_runtime_execution::session::names::plan_takes::open_kind;
use coral_runtime_table_checks::frame_names::kind::{names_batched_requests_x, InvocationKind};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_params::{
    ParamFault, ParamNames, InvocationParams,
};
use coral_plan_units::key_plans::{check_key_forms, KeyForms, TWICE, UNUSED};
use coral_test_plans::llama::plans;
use coral_test_plans::tiny::paged::build_paged;
use coral_plan_ir::refusal::{Refusal, Rule};

fn check(d: &DeploymentData) -> (Result<KeyForms, Refusal>, u64) {
    let (ns, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plan's own graph");
    let mut steps = 0;
    (check_key_forms(d, &ns, &t, &mut steps), steps)
}

/// A language model's plans: rows, picks, the two edges, and stages in the order (output, input,
/// load).
fn language_plans(d: &DeploymentData) {
    let (r, steps) = check(d);
    let f = r.expect("every key is of a known form");
    // Every parameter of every plan that runs a batch is a count of the record or has one value:
    // the pages. The load plan and, after it, the plans that update the block table's 32 rows, one
    // for each length of a run, come last; their records have lists of their own.
    let load = d.plans.len() - 1 - run_lengths(32).len();
    // Verified startup refuses a load plan that names rows of requests (`OpenRefusal::LoadCopies`):
    // only a plan that copies kept values does.
    assert!(!names_batched_requests_x(&d.plans[load]));
    for (q, p) in d.plans.iter().enumerate() {
        let places = open_places(d, q, &mut 0).unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
        let kind =
            open_kind(d, &f.parts, q, load, false).unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
        match open_params(p, &f.parts, &places, kind, None) {
            Ok(Some(x)) => {
                assert_eq!((kind, q < load), (InvocationKind::Tokens, true));
                assert_eq!(
                    x.base.first(),
                    p.frame.params.first().map(|(pages, _)| pages)
                );
            }
            Ok(None) => assert_eq!(
                kind,
                if q > load {
                    InvocationKind::Update
                } else {
                    InvocationKind::Load
                }
            ),
            Err(e) => panic!("plan {q}: {e:?}"),
        }
    }
    // Without verified startup's word on the batched requests, their parameter is refused.
    let unknown = ParamNames::new(&f.parts, None, None, None);
    let several = d
        .plans
        .iter()
        .find(|p| p.frame.params[2].1 > 1)
        .expect("a plan for several requests");
    assert_eq!(
        InvocationParams::open(&several.frame.params, unknown, InvocationKind::Tokens).err(),
        Some(ParamFault::Unnamed(2))
    );
    assert_eq!(
        f.parts,
        KeyParts {
            token_count_param: 1,
            picks: 3,
            load: 1,
            chain: 0,
            back: EdgeCount {
                edge: 0,
                count: UNUSED
            },
            past: EdgeCount {
                edge: 0,
                count: UNUSED
            },
            feed: 0,
            prev: UNUSED,
            value: 0,
            per_gpu_counts: (UNUSED, 0)
        }
    );
    let units: usize = d.plans.iter().map(|p| p.units.len()).sum();
    let mut all_rows = 0;
    for (q, p) in f.plans.iter().enumerate() {
        let [output, input, load] = &p.stages[..] else {
            panic!("three stages")
        };
        // Every kind of key can stand for an output step, and the load key only for the load step.
        assert!(
            output.batch_token
                && output.pick
                && output.kept
                && load.load
                && (!output.load || !d.plans[q].units.is_empty())
        );
        // A pick cannot stand for an input step that is not the last one: the sampler is not of its
        // stage.
        let picks = d.plans[q]
            .units
            .iter()
            .any(|u| !u.binding.item_index.words.is_empty());
        assert_eq!(input.pick, !picks, "plan {q}");
        assert!(input.kept, "plan {q}");
        // Without a pick table the sampler's items are the rows, so no row may be such a step
        // (submit_plan refuses it).
        all_rows += usize::from(!input.batch_token);
        assert!(input.batch_token || !picks, "plan {q}");
    }
    assert!(all_rows > 0, "some class samples every row");
    assert!(
        steps <= 60 * units as u64,
        "{steps} steps for {units} units"
    );
}

#[test]
fn the_tiny_plans_have_known_keys() -> Result<(), String> {
    language_plans(&build_paged()?.deployment);
    Ok(())
}

#[test]
fn llama_on_one_and_two_gpus_has_known_keys() -> Result<(), String> {
    for gpus in [1, 2] {
        language_plans(&plans(gpus)?.deployment);
    }
    Ok(())
}

/// Block diffusion's plans: two more kinds of port, one step back and before the record, each with
/// its own edge and count.
#[test]
fn the_block_plans_have_known_keys() {
    use coral_test_plans::block::{config, plans};
    let plan = plans(config(6));
    let Ok(plan) = plan else { panic!("a plan") };
    let f = check(&plan.data).0.expect("every key is of a known form");
    let ranges = |q: usize| &plan.data.plans[q].frame.params;
    let buffer_part = buffer_part_param_of(&plan.data).expect("one buffer part");
    // The input's plan and the round's: the request slot is parameter 3 in both. The load plan runs
    // no request.
    for (q, kind) in [
        (0, InvocationKind::TakesInput),
        (1, InvocationKind::RunsStep),
    ] {
        let places =
            open_places(&plan.data, q, &mut 0).unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
        let x = open_params(&plan.data.plans[q], &f.parts, &places, kind, buffer_part)
            .unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
        assert_eq!(x.map(|x| (x.kind, x.names.buffer_part)), Some((kind, 3)));
    }
    // The request slot's parameter is no count that a key names: verified startup says which it is.
    let unknown = ParamNames::new(&f.parts, None, None, None);
    assert_eq!(
        InvocationParams::open(ranges(1), unknown, InvocationKind::RunsStep).err(),
        Some(ParamFault::Unnamed(3))
    );
    assert_eq!(
        f.parts,
        KeyParts {
            token_count_param: 0,
            picks: UNUSED,
            load: 1,
            chain: 0,
            back: EdgeCount { edge: 0, count: 2 },
            past: EdgeCount { edge: 2, count: 1 },
            feed: 0,
            prev: UNUSED,
            value: 0,
            per_gpu_counts: (UNUSED, 0)
        }
    );
}

// ---------------------------------------------------------------- One changed key
fn number(c: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: c,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn variable(v: VarData) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![(1, v)],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// The first unit, of any plan, for whose contract and binding `f` holds: its plan and its place.
fn unit_where(
    d: &DeploymentData,
    f: impl Fn(&ContractData, &BindingData) -> bool,
) -> (usize, usize) {
    let mut all = d
        .plans
        .iter()
        .enumerate()
        .flat_map(|(q, p)| p.units.iter().enumerate().map(move |(u, x)| (q, u, x)));
    all.find(|(_, _, x)| f(&d.contracts[x.contract.0 as usize], &x.binding))
        .map(|(q, u, _)| (q, u))
        .expect("such a unit")
}

/// The tiny plans after `change` at a unit for which `f` holds are refused there, for `cause`.
fn refused(
    cause: &str,
    f: impl Fn(&ContractData, &BindingData) -> bool,
    change: impl Fn(&mut ContractData, &mut BindingData),
) {
    let mut d = build_paged().expect("the tiny plans").deployment;
    let (q, u) = unit_where(&d, f);
    let x = &mut d.plans[q].units[u];
    change(&mut d.contracts[x.contract.0 as usize], &mut x.binding);
    match check(&d).0 {
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause: c,
            site,
            ..
        }) => {
            assert_eq!(
                (c, site.plan, site.unit.map(|u| u.0)),
                (cause, Some(q as u64), Some(u as u64))
            );
        }
        r => panic!("not refused for its keys: {r:?}"),
    }
}

fn computes(k: &ContractData) -> bool {
    !k.body.is_empty()
}

fn keyed(t: &TargetData, group: i64) -> bool {
    t.group.linear.constant == group && t.group.linear.terms.is_empty()
}

fn own(t: &TargetData, b: &BindingData) -> bool {
    keyed(t, -2) && t.index.words.is_empty() && b.item_index.words.is_empty()
}

#[test]
fn an_item_key_of_no_form_is_refused() {
    // Picks counted by the rows, token rows counted by another parameter, a group that names
    // nothing.
    let row = |k: &ContractData, b: &BindingData| computes(k) && b.item_index.words.is_empty();
    refused(
        ITEM_KEY,
        |k, b| computes(k) && !b.item_index.words.is_empty(),
        |k, _| k.items = variable(VarData::Param(ParamIx(1))),
    );
    refused(ITEM_KEY, row, |k, _| {
        k.items = variable(VarData::Param(ParamIx(2)))
    });
    refused(ITEM_KEY, row, |_, b| b.item_group = number(-4));
    // The load step twice: two items would name one step.
    refused(
        ITEM_KEY,
        |k, b| !computes(k) && b.item_group.linear.constant == -1,
        |k, _| k.items = number(2),
    );
    // The first position of a request twice.
    refused(
        ITEM_KEY,
        |k, b| k.inputs.is_empty() && b.item_group.linear.constant == 0,
        |k, _| k.items = number(2),
    );
}

#[test]
fn a_port_key_that_does_not_fit_its_window_is_refused() {
    // The first port with a key for which `f` holds, changed.
    let port = |f: fn(&TargetData, &BindingData) -> bool,
                change: fn(&mut PortData, &mut TargetData)| {
        refused(
            PORT_KEY,
            |k, b| computes(k) && b.inputs.iter().any(|t| f(t, b)),
            |k, b| {
                let p = b.inputs.iter().position(|t| f(t, b)).expect("such a port");
                change(&mut k.inputs[p], &mut b.inputs[p]);
            },
        );
    };
    let pinned = |t: &TargetData, _: &BindingData| t.pin.is_some();
    let weight = |t: &TargetData, _: &BindingData| keyed(t, -1);
    // Read in the same step, keyed as the load step, and with two members.
    port(own, |_, t| (t.group, t.index) = (number(-1), number(0)));
    port(own, |p, _| p.members = number(2));
    // A weight keyed as the row.
    port(weight, |_, t| {
        (t.group, t.index) = (number(-2), variable(VarData::Dim(0)))
    });
    // The whole chain, read as the row itself, by another request, and with positions that are not
    // the members.
    port(pinned, |p, t| {
        (t.group, t.index, t.pin) = (number(-2), variable(VarData::Dim(0)), None);
        p.members = number(1);
    });
    port(pinned, |_, t| t.group = number(0));
    port(pinned, |_, t| t.index = variable(VarData::Dim(4)));
    // A zero guard: the port would be taken for padding.
    port(own, |p, _| p.zero = vec![number(0)]);
    // One step back and before the record are forms of their own, not of a port that reads the same
    // step.
    port(own, |p, t| {
        (t.group, p.members) = (number(-3), variable(VarData::Param(ParamIx(2))))
    });
    port(own, |p, t| {
        (t.group, t.index, p.members) = (
            number(0),
            variable(VarData::Dim(1)),
            variable(VarData::Param(ParamIx(2))),
        )
    });
}

fn clone_binding(b: &BindingData) -> BindingData {
    BindingData {
        body_nodes: b
            .body_nodes
            .iter()
            .map(|n| NodeIdData {
                base: n.base,
                sub: n.sub,
            })
            .collect(),
        item_group: b.item_group.clone(),
        item_index: b.item_index.clone(),
        inputs: b.inputs.clone(),
        outputs: b.outputs.clone(),
    }
}

#[test]
fn a_node_computed_twice_is_refused() {
    let mut d = build_paged().expect("the tiny plans").deployment;
    let (q, u) = unit_where(&d, |k, _| computes(k));
    let v = (u + 1..d.plans[q].units.len())
        .find(|v| {
            d.contracts[d.plans[q].units[*v].contract.0 as usize]
                .body
                .len()
                == d.contracts[d.plans[q].units[u].contract.0 as usize]
                    .body
                    .len()
        })
        .expect("another unit of that size");
    // The later unit computes the earlier one's nodes too; its ports still read those nodes in the
    // same step.
    let (contract, binding) = (
        d.plans[q].units[u].contract,
        clone_binding(&d.plans[q].units[u].binding),
    );
    (d.plans[q].units[v].contract, d.plans[q].units[v].binding) = (contract, binding);
    match check(&d).0 {
        Err(Refusal::Failed {
            rule: Rule::KeyForms,
            cause: TWICE,
            site,
            ..
        }) => {
            assert_eq!(site.unit.map(|x| x.0), Some(v as u64))
        }
        r => panic!("not refused: {r:?}"),
    }
}
