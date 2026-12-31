//! The plans of Qwen3.6 at toy size (the configuration that the published code ran,
//! `tiny_qwen36.json`), from the builder for one card and made-up kernels: where the states of its
//! recurrent layers lie, and how many units they have. There is one kernel for each operator, but
//! one for the two of the convolution together. The memory's kernel and the one that reads it in
//! the same step are two. Nothing here is given to the plan verifier: the contract of the
//! convolution is no form that it accepts.
use coral_plan_schema::declared::OpModeWire;
use crate::lm_build::{contract, KIND};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::frame::Home;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::{BuildError, PlanRole, Plans};
use coral_model_qwen36::graph::own_ops;
use coral_model_qwen36::Qwen36;
use coral_plan_schema::data::*;
use coral_plan_schema::graph::Kind;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::*;
use coral_plan_schema::token_step::{PromptForm, TokenFamily, TokenModel};
use std::collections::BTreeSet;

const PUBLISHED: &str = include_str!("../../../hardware/bench/reference/tiny_qwen36.json");
/// The bytes of the two states: 3 older inputs of 44 channels, and 4 heads of 6 by 5 numbers, 4
/// bytes each.
const INPUTS: u64 = 4 * 3 * 44;
const MEMORY: u64 = 4 * 4 * 6 * 5;

fn model() -> TokenModel {
    let all: serde_json::Value = serde_json::from_str(PUBLISHED).expect("the published words");
    let config = coral_test_plans::config(&all["config"].to_string()).expect("a config.json");
    // Its kernels here run one step a request.
    TokenModel {
        prompt: PromptForm::OneToken,
        ..Qwen36.read(config).expect("a model")
    }
}

/// The nodes that operator `id` makes, one a recurrent layer.
fn made_by(m: &TokenModel, id: &str) -> Vec<NodeIxWire> {
    let of = |(n, node): (u64, &coral_plan_schema::graph::Node)| {
        (m.graph.ops[node.op].id == id).then_some(NodeIxWire(n))
    };
    (0..).zip(&m.graph.nodes).filter_map(of).collect()
}

/// A kernel for the first `N` operators of a need, of which the first makes a state or reads one.
/// **It holds the store that it is told of against its own**: one state of the size it knows a
/// unit, in the region of its layer. Every buffer that holds the state is as long as that store. A
/// port of the state is that of the step before if the kernel makes it.
///
/// Its contract is no form for a plan that is checked: for the convolution it says that the second
/// operator reads the inputs that the first one keeps for the next step, where the graph has it
/// read those of the step before.
fn of_a_state<const N: usize>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = contract(need, N, false);
    let store = need.state_layout.ok_or("told of no store")?;
    let units = store.units.ok_or("told of a store of pages")?;
    let first = &need.ops[0];
    let id = &need.op_spec(first).ok_or("no row")?.id;
    let reads = id == own_ops::GATED_DELTA_READ;
    let state = if reads { &first.inputs[0] } else { &first.node };
    // The states by layer, each layer's inputs of the convolution and then its memory.
    let (made, own, page_bytes) = match &id[..] {
        own_ops::CONV_SHIFT => (own_ops::CONV_SHIFT, 0, INPUTS),
        _ => (own_ops::GATED_DELTA, 1, MEMORY),
    };
    let layer = made_by(&model(), made)
        .iter()
        .position(|n| *n == state.base)
        .ok_or("no state of the model")? as u64;
    let right = StateShapeWire {
        unit_stride_bytes: page_bytes,
        cells_per_unit: 1,
        layer: 2 * layer + own,
        max_requests: 2,
        store: 1,
        units: Some(units),
        steps_read: Some(1),
    };
    if store != right || ![3, 5].contains(&units) {
        return Err("told of another store than its state's");
    }
    let bytes = units * page_bytes;
    let ports = b.binding.inputs.len();
    for (at, t) in b
        .binding
        .inputs
        .iter_mut()
        .chain(&mut b.binding.outputs)
        .enumerate()
    {
        if t.node.base != state.base {
            continue;
        }
        b.buffers[at].bytes = Some(bytes);
        t.index.linear.terms = vec![(1, VarWire::Dim(0))];
        if at < ports && !reads {
            t.group.linear.constant = -3;
        }
    }
    Ok(b)
}

fn one(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    Ok(contract(need, 1, false))
}

/// A kernel for each operator of the graph in each way that a plan asks for it.
fn catalog(m: &TokenModel, classes: &[BatchBucketWire]) -> KernelCatalogWire {
    type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;
    let words = |id: &str| {
        m.graph
            .ops
            .iter()
            .find(|r| r.id == id)
            .expect("a row")
            .attributes
            .len()
    };
    let entry = |id: String, ops: &[(&str, usize)], mode, steps, build: Build| KernelEntryWire {
        id,
        covers: CoversWire {
            target: KIND.into(),
            ops: ops
                .iter()
                .map(|(op, words)| OpPatternWire {
                    mode,
                    steps,
                    op: op.to_string(),
                    words: vec![WordRuleWire::Any; *words],
                    len: WordRuleWire::Any,
                })
                .collect(),
            buckets: classes.to_vec(),
            items: vec![ItemFormWire::Row],
            parts: vec![PartPatternWire::Whole],
            followed_by: None,
        },
        build: KernelBuild::Whole(build),
    };
    let computed = m
        .graph
        .ops
        .iter()
        .filter(|r| matches!(r.kind, Kind::Continuous | Kind::Discrete));
    let ops: BTreeSet<(&str, usize)> = computed.map(|r| (&r.id[..], r.attributes.len())).collect();
    let states = [
        own_ops::CONV_SHIFT,
        own_ops::CONV_STEP,
        own_ops::GATED_DELTA,
        own_ops::GATED_DELTA_READ,
    ];
    let mut entries = vec![];
    for op in ops.iter().filter(|(id, _)| !states.contains(id)) {
        let ways = [
            ("all", OpModeWire::Compute, StepsWire::All),
            ("last", OpModeWire::Compute, StepsWire::Emitting),
            ("store", OpModeWire::Store(1), StepsWire::All),
            ("gather", OpModeWire::Gather, StepsWire::All),
        ];
        entries.extend(ways.map(|(way, mode, steps)| {
            entry(
                format!("t/{}/{}/{way}", op.0, op.1),
                &[*op],
                mode,
                steps,
                one,
            )
        }));
    }
    let of = |id: &'static str| (id, words(id));
    let compute = |name: &str, ops: &[(&str, usize)], build| {
        entry(
            name.to_string(),
            ops,
            OpModeWire::Compute,
            StepsWire::All,
            build,
        )
    };
    entries.push(compute(
        "t/conv",
        &[of(own_ops::CONV_SHIFT), of(own_ops::CONV_STEP)],
        of_a_state::<2>,
    ));
    entries.push(compute(
        "t/memory",
        &[of(own_ops::GATED_DELTA)],
        of_a_state::<1>,
    ));
    entries.push(compute(
        "t/memory-read",
        &[of(own_ops::GATED_DELTA_READ)],
        of_a_state::<1>,
    ));
    KernelCatalogWire {
        entries,
        batch_buckets: vec![BatchBucketListWire {
            devices: 1,
            buckets: classes.to_vec(),
        }],
        ..Default::default()
    }
}

/// The plans on a device with 2 slots, for classes of `rows` requests with a row each.
fn plans(m: &TokenModel, rows: &[u64]) -> Result<Plans, BuildError> {
    let classes: Vec<BatchBucketWire> = rows
        .iter()
        .map(|n| BatchBucketWire {
            requests: *n,
            tokens: *n,
        })
        .collect();
    let at = Placement {
        device_kind: KIND.into(),
        backend: "cpu".into(),
        devices: vec![1],
        rows_per_page: 4,
        pages: vec![65],
        slots: 2,
        recurrent_states: None,
        copy_digest: vec![9; 32],
        host_copy_digest: vec![8; 32],
        host_read_digest: vec![7; 32],
        host_slice_digest: vec![6; 32],
    };
    plans_on_gpus(m, &Parallelism::ONE, &catalog(m, &classes), &at)
}

/// Every buffer that plan `plan` reads or writes node `n` in, by its units and in the facts at its
/// two ends.
fn buffers_of_node(d: &DeploymentWire, plan: &PlanWire, n: NodeIxWire) -> BTreeSet<u64> {
    let mut found = BTreeSet::new();
    let mut add = |view: &ViewWire, t: &TargetWire| {
        if t.node.base == n {
            found.extend(view.cells.iter().map(|c| c.buffer.0));
        }
    };
    for u in &plan.units {
        let c = &d.contracts[u.contract.0 as usize];
        c.inputs
            .iter()
            .zip(&u.binding.inputs)
            .for_each(|(p, t)| add(&p.view, t));
        c.outputs
            .iter()
            .zip(&u.binding.outputs)
            .for_each(|(o, t)| add(&o.view, t));
    }
    for f in plan.entry.iter().chain(&plan.exit) {
        if let AssertWire::Stores { view, target } = f {
            add(view, target);
        }
    }
    found
}

/// **Each state has one buffer**: for the kernel that makes it, for the one that reads it in the
/// same step, and at both ends of every plan. A layer's two states have two.
#[test]
fn a_state_lies_in_one_buffer_whoever_reads_it() {
    let m = model();
    let p = plans(&m, &[1, 2]).expect("plans");
    let (inputs, memory) = (
        made_by(&m, own_ops::CONV_SHIFT),
        made_by(&m, own_ops::GATED_DELTA),
    );
    assert_eq!((inputs.len(), memory.len()), (2, 2));
    let mut serving = 0;
    for (plan, out) in p.deployment.plans.iter().zip(&p.plans) {
        // Every plan numbers all six regions, the loading one too.
        let home = |region| {
            out.homes
                .iter()
                .find(|(_, h, _)| *h == Home::Pool(region))
                .expect("a region")
                .2
                 .0
        };
        let all: Vec<u64> = (0..6).map(home).collect();
        assert_eq!(all.iter().collect::<BTreeSet<_>>().len(), 6);
        if !matches!(out.role, PlanRole::Serving(_)) {
            continue;
        }
        serving += 1;
        // Layers 0 and 2 are recurrent, with regions 0 and 1, and 3 and 4.
        for (n, region) in [
            (inputs[0], 0),
            (memory[0], 1),
            (inputs[1], 3),
            (memory[1], 4),
        ] {
            assert_eq!(
                buffers_of_node(&p.deployment, plan, n),
                BTreeSet::from([all[region]]),
                "node {} in region {region}",
                n.0
            );
            // The last step's value at the start, and this step's at the end, each once and in that
            // buffer.
            let said = |facts: &[AssertWire], group| -> Vec<Vec<u64>> {
                let of = |f: &AssertWire| match f {
                    AssertWire::Stores { view, target }
                        if target.node.base == n && target.group.linear.constant == group =>
                    {
                        Some(view.cells.iter().map(|c| c.buffer.0).collect())
                    }
                    _ => None,
                };
                facts.iter().filter_map(of).collect()
            };
            assert_eq!(
                (said(&plan.entry, -3), said(&plan.exit, -2)),
                (vec![vec![all[region]]], vec![vec![all[region]]])
            );
        }
        // The kernel that reads the memory and does not make it reads it there.
        let readers = made_by(&m, own_ops::GATED_DELTA_READ);
        for ((reader, state), region) in readers.iter().zip(&memory).zip([1, 4]) {
            let unit = plan
                .units
                .iter()
                .find(|u| u.binding.body_nodes.iter().any(|n| n.base == *reader))
                .expect("a unit");
            assert!(
                unit.binding.body_nodes.iter().all(|n| n.base != *state),
                "a kernel of its own"
            );
            let port = unit
                .binding
                .inputs
                .iter()
                .position(|t| t.node.base == *state)
                .expect("a port of the memory");
            let view = &p.deployment.contracts[unit.contract.0 as usize].inputs[port].view;
            assert_eq!(
                view.cells.iter().map(|c| c.buffer.0).collect::<Vec<_>>(),
                [all[region]]
            );
        }
        // The memory is read by a kernel that does not make it.
        assert_eq!(
            out.kernels.iter().filter(|k| *k == "t/memory-read").count(),
            2
        );
        // The words of a store above the first have the store in their role.
        let shared = |role: &str| {
            out.homes
                .iter()
                .any(|(_, h, _)| *h == Home::Shared(role.into()))
        };
        assert!(shared("lens") && shared("lens.1") && !shared("blocks.1"));
    }
    assert_eq!(serving, 2);
}

/// With 2 slots, a store of states has 3 units of each state where it is written in place, and 2
/// more where a record writes beside what it read. A class of 8 requests adds none, since only 2
/// requests are held.
#[test]
fn the_states_have_a_unit_for_each_request_held() {
    let tiles = |in_place, rows: &[u64]| {
        let mut m = model();
        m.stores[1].in_place = in_place;
        let p = plans(&m, rows).expect("plans");
        let sizes = |plan: &PlanWire| {
            [0, 1, 3, 4].map(|region| {
                assert!(plan.frame.allocs[region].tiles[0].terms.is_empty());
                plan.frame.allocs[region].tiles[0].constant as u64
            })
        };
        let sizes: BTreeSet<[u64; 4]> = p.deployment.plans.iter().map(sizes).collect();
        sizes.into_iter().collect::<Vec<_>>()
    };
    let units = |n: u64| vec![[n * INPUTS, n * MEMORY, n * INPUTS, n * MEMORY]];
    assert_eq!(
        (tiles(true, &[1, 2]), tiles(false, &[1, 2])),
        (units(3), units(5))
    );
    assert_eq!(
        (tiles(true, &[1, 8]), tiles(false, &[1, 8])),
        (units(3), units(5))
    );
}
