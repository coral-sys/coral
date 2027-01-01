//! What a session checks when it opens ([`VerifiedStartup`]), on the paged plans: the checkpoint
//! file, the shape of a request's row, and each plan's entry facts, host units and events. It
//! accepts them, and refuses each changed input by name. No device is opened, and each kernel is
//! declared to be what the plans say.
use crate::cut::{cut, cut_values};
use coral_simulated_backend::backend::CpuBackend;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::served_list::opened_stores;
use coral_runtime_table_checks::staged_facts::record_states::{StoreTableSet, StoreCopy, StoreTables};
use coral_runtime_table_checks::store_driver::StateStore;
use coral_runtime_table_checks::store_served::{StorePlaced, StoreServed};
use coral_runtime_table_checks::stores::StoreSourced;
use coral_runtime_runner::loader::{WeightSourceFault, WeightTensorRefusal, CheckpointWeightsRefusal};
use coral_runtime_runner::runner::plan_meet::MeetRefused;
use coral_runtime_execution::session::opened::weight_limits::limited_weights;
use coral_runtime_execution::session::opened::{LimitCause, LimitedInput, OpenFault};
use coral_runtime_execution::session::opened_plans::OpenRefusal;
use coral_runtime_execution::session::startup::{VerifiedStartup, VerifiedStartupError, Sources};
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::fill::FillKernel;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_planner_lm::plan::{add_moves, PlanRole};
use coral_graph_ir::data::{GraphData, NodeData, NodeIdData, RewriteData, UseData};
use coral_plan_ir::data::{
    AllocData, AssertData, BufferData, DeploymentData, DeviceData, DeviceKindData, ProofHint,
    OperandData, UnitData,
};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, UnitIx};
use coral_graph_ir::list;
use coral_plan_ir::model::ModelData;
use coral_graph_ir::plugin::list::Named;
use coral_plan_ir::plugin::{Library, Plugins};
use coral_plan_ir::refusal::Refusal;
use coral_plan_units::key_forms::KeyParts;
use coral_decode_rules::token::rule::token_links_exec;
use coral_plan_dataflow::entry_kinds::CAUSE_NO_KIND;
use coral_plan_dataflow::fed_outputs_promised::{check_fed_outputs_promised, CAUSE_FED_UNPROMISED};
use coral_plan_dataflow::std_stores::{KeptPages, KeptPicks, KeptBufferParts};
use coral_plan_dataflow::stores::StoreSpec;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_plan_units::window_stages::SourceNotHeld;
use coral_plan_units::paged_read::TableAt;
use coral_plan_schema::model::{ModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::paged::{
    build_fed, build_layers, build_paged, state_ranges, Linked, Operators,
};
use coral_test_plans::tiny::{model, weights};
use coral_test_plans::{checkpoint, made_up};
use coral_spec::model::value::WordKindData;

/// Why verified startup refuses a checkpoint pinned to `pin(its digest)` and requests with rows of
/// shape `row_shape`, if it does.
fn refusal(pin: impl Fn([u8; 32]) -> [u8; 32], row_shape: &[u64]) -> Option<VerifiedStartupError> {
    refusal_of(|_, _| {}, pin, row_shape)
}

/// The same for the model and its plans changed by `change`; the plan verifier still accepts them.
fn refusal_of(
    change: impl FnOnce(&mut ModelData, &mut DeploymentData),
    pin: impl Fn([u8; 32]) -> [u8; 32],
    row_shape: &[u64],
) -> Option<VerifiedStartupError> {
    refusal_with(change, |_, _| {}, pin, row_shape)
}

/// The same with `store` changing the numbers of each tensor, by its name, before the checkpoint is
/// written.
fn refusal_with(
    change: impl FnOnce(&mut ModelData, &mut DeploymentData),
    store: impl Fn(&str, &mut Vec<f32>),
    pin: impl Fn([u8; 32]) -> [u8; 32],
    row_shape: &[u64],
) -> Option<VerifiedStartupError> {
    let mut plans = build_paged().expect("plans");
    let mut m = model_of(model().expect("model").data);
    change(&mut m, &mut plans.deployment);
    refusal_stored(plans, &m, store, pin, row_shape)
}

/// The same for the plans `plans` of model `m`.
fn refusal_in(
    plans: ReadPlans,
    m: &ModelData,
    pin: impl Fn([u8; 32]) -> [u8; 32],
    row_shape: &[u64],
) -> Option<VerifiedStartupError> {
    refusal_stored(plans, m, |_, _| {}, pin, row_shape)
}

/// The same with `store` changing the numbers of each tensor.
fn refusal_stored(
    plans: ReadPlans,
    m: &ModelData,
    store: impl Fn(&str, &mut Vec<f32>),
    pin: impl Fn([u8; 32]) -> [u8; 32],
    row_shape: &[u64],
) -> Option<VerifiedStartupError> {
    let stored = weights().expect("weights");
    let values = |name: &str| {
        let mut v = stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone();
        store(name, &mut v);
        v
    };
    refusal_from(
        plans,
        m,
        &checkpoint::file(&m.weights, values),
        pin,
        row_shape,
    )
}

/// The same for the checkpoint file `stored`, its header and its data.
fn refusal_from(
    mut plans: ReadPlans,
    m: &ModelData,
    stored: &(Vec<u8>, Vec<u8>),
    pin: impl Fn([u8; 32]) -> [u8; 32],
    row_shape: &[u64],
) -> Option<VerifiedStartupError> {
    state_ranges(&mut plans.deployment);
    let origins = origins_of(made_up::origins(&plans.deployment).expect("origins"));
    let deployment = verify_deployment::<Linked>(m, &plans.deployment, &origins).expect("accepted");
    let (header, data) = stored.clone();
    let digest = file_digest(&[&header[..], &data[..]].concat());
    let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &digest) else {
        panic!("the file does not read")
    };
    let load = plans
        .plans
        .iter()
        .position(|p| matches!(p.role, PlanRole::Load))
        .expect("a load plan");
    let from = Sources {
        load_plan: load,
        files: &[file],
        pins: &[pin(digest)],
        row_shape,
        arguments: &[],
    };
    type Opened<'a> = VerifiedStartup<'a, Linked, LmRule, Safetensors, CpuBackend, FillKernel>;
    Opened::open::<_, ()>(deployment, FillKernel, &from).err()
}

#[test]
fn a_session_opens_on_the_paged_plans() {
    assert_eq!(refusal(|digest| digest, &[]), None);
}

/// What the check of a later step's token says of the token that `d`'s rule puts out.
#[allow(
    clippy::result_large_err,
    reason = "a test: the check returns the crate's Refusal"
)]
fn promised(d: &DeploymentData) -> Result<(), Refusal> {
    let output = NodeIdData {
        base: token_links_exec(&d.policy.decode[0].attributes).output,
        sub: 0,
    };
    check_fed_outputs_promised::<Operators, <Linked as Library>::Codecs>(d, &[output], &mut 0)
}

/// **A session opens on plans whose steps take their token on the device**, and not once a sampler
/// of theirs promises nothing of its token, though the plan verifier takes that too: the start
/// names the check, the plan, the unit and the output.
#[test]
fn a_feed_whose_sampler_promises_nothing_is_refused_by_name() {
    let (plans, reference) = build_fed().expect("plans");
    let m = model_of(reference.data);
    assert_eq!(refusal_in(plans, &m, |digest| digest, &[]), None);

    let (mut plans, _) = build_fed().expect("plans");
    let d = &mut plans.deployment;
    let token = token_links_exec(&d.policy.decode[0].attributes).output;
    let samples = |d: &DeploymentData, u: &UnitData| {
        !d.contracts[u.contract.0 as usize].body.is_empty()
            && u.binding.outputs.iter().any(|t| t.node.base == token)
    };
    let units = d.plans.iter().enumerate();
    let (plan, unit) = units
        .flat_map(|(q, p)| p.units.iter().enumerate().map(move |(u, x)| (q, u, x)))
        .find(|(_, _, x)| samples(d, x))
        .map(|(q, u, _)| (q, u))
        .expect("a sampler");
    let k = d.plans[plan].units[unit].contract.0 as usize;
    d.contracts[k].events[0].int_post.clear();
    let why = refusal_in(plans, &m, |digest| digest, &[]);
    let Some(VerifiedStartupError::FedOutput(refused)) = why else {
        panic!("{why:?}")
    };
    assert_eq!(refused.cause, CAUSE_FED_UNPROMISED);
    let site = refused.site;
    assert_eq!(
        (site.plan, site.unit, site.port),
        (Some(plan as u64), Some(UnitIx(unit as u64)), Some(0))
    );
}

/// Where the host gives each token, nobody asks for the promise: the plans' sampler makes none, and
/// the session opens.
#[test]
fn a_rule_without_a_feed_is_not_asked() {
    let mut plans = build_paged().expect("plans");
    state_ranges(&mut plans.deployment);
    let Err(Refusal::Failed { cause, .. }) = promised(&plans.deployment) else {
        panic!("the sampler promises its token")
    };
    assert_eq!(cause, CAUSE_FED_UNPROMISED);
    assert_eq!(refusal(|digest| digest, &[]), None);
}

/// **A session opens beside a plan that copies pages off the card**: the whole of
/// `verify_deployment` accepts the plan, and verified startup takes it.
#[test]
fn a_session_opens_beside_a_plan_that_copies_pages_out() {
    for pages in [1, 3] {
        let mut built = build_layers(2).expect("plans");
        add_moves(&mut built, &[pages], &[]).expect("a plan that copies");
        let m = model_of(model().expect("model").data);
        assert_eq!(
            refusal_in(built.into(), &m, |digest| digest, &[]),
            None,
            "{pages}"
        );
    }
}

/// **On two GPUs a session with a plan that copies opens as without one**: its copies stay on the
/// steps' queue, and no start is refused for them.
#[test]
fn a_session_opens_beside_copies_on_two_gpus() {
    for copies in [false, true] {
        let mut built = build_layers(2).expect("plans");
        if copies {
            add_moves(&mut built, &[1], &[]).expect("a plan that copies");
        }
        let mut plans: ReadPlans = built.into();
        let gpu = plans
            .deployment
            .devices
            .iter()
            .find(|d| !matches!(d.kind, DeviceKindData::Host))
            .expect("a GPU");
        let second = DeviceData {
            ordinal: gpu.ordinal + 1,
            ..gpu.clone()
        };
        plans.deployment.devices.push(second);
        let m = model_of(model().expect("model").data);
        assert_eq!(
            refusal_in(plans, &m, |digest| digest, &[]),
            None,
            "{copies}"
        );
    }
}

#[test]
fn another_checkpoint_or_row_shape_is_refused() {
    let other = refusal(|_| [0; 32], &[]);
    assert!(
        matches!(
            other,
            Some(VerifiedStartupError::Plans(OpenRefusal::CheckpointLoad(_)))
        ),
        "{other:?}"
    );
    // A row of the prompt is one token.
    let two = refusal(|digest| digest, &[2]);
    assert!(
        matches!(
            two,
            Some(VerifiedStartupError::Plans(OpenRefusal::ClientLeaf(
                OpenFault::LeafLength(_)
            )))
        ),
        "{two:?}"
    );
}

/// **A checkpoint may hold tensors that the model has not**, as one with an image part does, and
/// nobody reads their numbers: one that is not a number opens there, before the model's tensors in
/// the file or after them. Controls: the same value in a weight of the model is refused, and so is
/// a file without one of the model's tensors, though it has as many.
#[test]
fn a_tensor_that_the_model_has_not_is_left_alone() {
    const OTHER: &str = "visual.blocks.0.attn.qkv.weight";
    let wire = model().expect("model").data;
    let m = model_of(wire.clone());
    let stored = weights().expect("weights");
    let values = |name: &str| match stored.iter().find(|w| w.name == name) {
        Some(w) => w.values.clone(),
        None => vec![f32::NAN; 6],
    };
    let own = &wire.weights;
    let other = [WeightSourceWire {
        tensors: vec![CheckpointTensorWire {
            name: OTHER.to_string(),
            shape: vec![2, 3],
        }],
        ..own[0].clone()
    }];
    let opens = |sources: Vec<WeightSourceWire>| {
        let sources = model_of(ModelWire {
            weights: sources,
            ..wire.clone()
        })
        .weights;
        refusal_from(
            build_paged().expect("plans"),
            &m,
            &checkpoint::file(&sources, values),
            |digest| digest,
            &[],
        )
    };
    assert_eq!(opens([&other[..], own].concat()), None, "in front");
    assert_eq!(opens([own, &other[..]].concat()), None, "at the end");
    assert!(
        opens([&own[1..], &other[..]].concat()).is_some(),
        "without {}",
        own[0].tensors[0].name
    );
    assert!(with_number(&own[0].tensors[0].name, f32::NAN).is_some());
}

/// **A weight of several tensors is refused for a fault of any of them**, at the row and at the
/// tensor's place in its list. The fault stands in part 2 of four. Control: the same row opens on a
/// file that has every part.
#[test]
fn a_weight_of_several_tensors_is_refused_for_a_fault_of_one() {
    const CUT: &str = "model.layers.0.mlp.gate_proj.weight";
    let mut m = model_of(model().expect("model").data);
    cut(&mut m.weights, CUT, 4);
    let at = m
        .weights
        .iter()
        .position(|r| r.tensors.len() == 4)
        .expect("the row that was cut");
    let part = m.weights[at].tensors[2].name.clone();
    let stored = weights().expect("weights");
    let whole = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .map(|w| w.values.clone())
    };
    let values = |name: &str| cut_values(whole, name, 4);
    let opens = |file: &(Vec<u8>, Vec<u8>)| {
        refusal_from(
            build_paged().expect("plans"),
            &m,
            file,
            |digest| digest,
            &[],
        )
    };
    let refused = |why| {
        let fault = OpenFault::Weights(CheckpointWeightsRefusal::Source(at, 2, why));
        Some(VerifiedStartupError::Plans(OpenRefusal::CheckpointLoad(
            fault,
        )))
    };
    assert_eq!(opens(&checkpoint::file(&m.weights, values)), None);
    let without = checkpoint::file_with(&m.weights, |name| name != part, values);
    assert_eq!(
        opens(&without),
        refused(WeightSourceFault::Tensor(WeightTensorRefusal::Missing))
    );
    let spoiled = |name: &str| {
        let mut v = values(name);
        if name == part {
            v[5] = f32::NAN;
        }
        v
    };
    assert_eq!(
        opens(&checkpoint::file(&m.weights, spoiled)),
        refused(WeightSourceFault::NotFinite)
    );
}

/// The stage of an input step before the last.
const INPUT: usize = 1;

/// Plan `plan` as one for the middle of a long input: without the units that compute what such a
/// step does not have (the end of the last layer, the logits, the output), the copy that reads the
/// output back and the host's read of it, and without the facts at its end that state what they
/// computed. The fill and the upload of the token rows no longer name the sampler's settings, which
/// are no leaf of that step.
fn without_output(d: &mut DeploymentData, plan: usize) {
    let has = |n: &u64| d.reference_graph.stages[INPUT].nodes.contains(n);
    let nodes = |u: &UnitData| {
        u.binding
            .body_nodes
            .iter()
            .map(|n| n.base.0)
            .collect::<Vec<u64>>()
    };
    let p = &mut d.plans[plan];
    let cut = p
        .units
        .iter()
        .position(|u| nodes(u).iter().any(|n| !has(n)))
        .expect("a unit of the end");
    let gone: Vec<u64> = p.units[cut..].iter().flat_map(nodes).collect();
    assert!(
        !gone.iter().any(has),
        "a unit after the cut computes what the step has"
    );
    p.units.truncate(cut);
    let states = |a: &AssertData| matches!(a, AssertData::Stores { target, .. } if gone.contains(&target.node.base.0));
    let kept: Vec<bool> = p.exit.iter().map(|a| !states(a)).collect();
    assert!(kept.contains(&false), "plan {plan} states no output");
    let mut keep = kept.iter();
    p.exit.retain(|_| *keep.next().expect("one for each fact"));
    let mut keep = kept.iter();
    p.exit_srcs
        .retain(|_| *keep.next().expect("one for each fact"));
    // A hint names a unit's port, or an exit fact by its number.
    p.hints
        .retain(|ProofHint::Pieces { unit, port, .. }| match unit {
            Some(u) => (u.0 as usize) < cut,
            None => kept[*port as usize],
        });
    for ProofHint::Pieces { unit, port, .. } in &mut p.hints {
        if unit.is_none() {
            *port = kept[..*port as usize].iter().filter(|k| **k).count() as u64;
        }
    }
    let mut dropped = 0;
    for (x, u) in p
        .units
        .iter_mut()
        .enumerate()
        .filter(|(_, u)| u.binding.body_nodes.is_empty())
    {
        let Some(i) = u.binding.inputs.iter().position(|t| !has(&t.node.base.0)) else {
            continue;
        };
        // Contracts are shared between plans, so the unit gets one of its own.
        let mut k = d.contracts[u.contract.0 as usize].clone();
        assert!(
            matches!(k.outputs[i].source, OperandData::Input(j) if j == i as u64),
            "unit {x} passes port {i} on"
        );
        k.inputs.remove(i);
        k.outputs.remove(i);
        for o in &mut k.outputs {
            if let OperandData::Input(j) = &mut o.source {
                *j -= u64::from(*j > i as u64);
            }
        }
        u.contract.0 = d.contracts.len() as u64;
        d.contracts.push(k);
        u.binding.inputs.remove(i);
        u.binding.outputs.remove(i);
        let of = |unit: &Option<UnitIx>| unit.as_ref().is_some_and(|u| u.0 == x as u64);
        p.hints
            .retain(|ProofHint::Pieces { unit, port, .. }| !of(unit) || *port != i as u64);
        for ProofHint::Pieces { unit, port, .. } in &mut p.hints {
            *port -= u64::from(of(unit) && *port > i as u64);
        }
        dropped += 1;
    }
    assert_eq!(dropped, 2, "the fill and the upload");
}

/// A plan for the middle of a long input computes no output, and opens beside the plans that do.
/// The plan verifier takes it, since a plan that emits nothing is sound. Control: with no other
/// serving plan, the session could answer nothing, and does not open.
#[test]
fn a_plan_without_an_output_opens_beside_one_that_has_it() {
    // The plans, with the output taken out of a serving plan that has no pick table: the other
    // units of a plan with one would still read it.
    let cut = || {
        let mut plans = build_paged().expect("plans");
        let picks = |q: usize| {
            open_places(&plans.deployment, q, &mut 0)
                .expect("the block's places")
                .picks
                .is_some()
        };
        let serves = |q: &usize| matches!(plans.plans[*q].role, PlanRole::Serving(_));
        let serving: Vec<usize> = (0..plans.plans.len()).filter(serves).collect();
        let plan = serving
            .iter()
            .copied()
            .find(|q| !picks(*q))
            .expect("a serving plan without a pick table");
        without_output(&mut plans.deployment, plan);
        (plans, serving, plan)
    };
    let m = model_of(model().expect("model").data);
    let (plans, serving, plan) = cut();
    assert!(serving.len() > 1);
    assert_eq!(refusal_in(plans, &m, |digest| digest, &[]), None);
    let (mut alone, serving, _) = cut();
    for q in serving.into_iter().rev().filter(|q| *q != plan) {
        alone.deployment.plans.remove(q);
        alone.plans.remove(q);
    }
    // Only a plan with a pick table names the parameter that counts the picks. No plan has one now,
    // so it takes one value.
    let picks = &mut alone.deployment.plans[0].frame.params[3];
    picks.1 = picks.0;
    let why = refusal_in(alone, &m, |digest| digest, &[]);
    assert_eq!(
        why,
        Some(VerifiedStartupError::Plans(OpenRefusal::NoOutput))
    );
}

/// The stage of an input step without one node that later steps read back, and without what is
/// computed from it there. Every rule but verified startup's own accepts the plans.
#[test]
fn a_stage_without_a_node_that_later_steps_read_back_is_refused() {
    // The first node read over a window that goes back to the first step, and who reads it so.
    let read_back = |g: &GraphData| {
        let all = g
            .nodes
            .iter()
            .enumerate()
            .flat_map(|(n, x)| x.inputs.iter().enumerate().map(move |(i, y)| (n, i, y)));
        let (node, input, y) = all
            .into_iter()
            .find(|(_, _, y)| y.hi.is_none())
            .expect("a node reads a whole chain");
        (node as u64, input, y.source.base.0)
    };
    let without = |g: &mut GraphData| {
        let mut gone = vec![read_back(g).2];
        loop {
            let reads = |n: &u64| {
                g.nodes[*n as usize]
                    .inputs
                    .iter()
                    .any(|y| y.lo == 0 && gone.contains(&y.source.base.0))
            };
            match g.stages[INPUT]
                .nodes
                .iter()
                .find(|n| !gone.contains(n) && reads(n))
            {
                Some(n) => gone.push(*n),
                None => break,
            }
        }
        g.stages[INPUT].nodes.retain(|n| !gone.contains(n));
    };
    // The output stage still has the reader; the input step after it no longer has the node.
    let (node, input, _) = read_back(&build_paged().expect("plans").deployment.reference_graph);
    let missing = VerifiedStartupError::Windows(SourceNotHeld {
        stage: 0,
        node,
        input,
    });
    let both = |m: &mut ModelData, d: &mut DeploymentData| {
        without(&mut m.graph);
        without(&mut d.reference_graph);
    };
    assert_eq!(refusal_of(both, |digest| digest, &[]), Some(missing));
}

/// Control: a host unit that also waits for an earlier upload from its row. The plan verifier
/// accepts the longer order; the runner does not give it (it orders a host unit before an upload,
/// not after one), so verified startup names the pair.
#[test]
fn an_order_that_the_runner_does_not_give_is_refused() {
    let d = build_paged().expect("plans").deployment;
    let is_host = |x: u64| matches!(d.devices[x as usize].kind, DeviceKindData::Host);
    let found = d.plans.iter().enumerate().find_map(|(q, p)| {
        let launches = |u: usize| &d.contracts[p.units[u].contract.0 as usize].events[0].launches;
        // An upload's unit, and the host unit of a later upload from the same row.
        (0..p.units.len()).find_map(|up| {
            let row = launches(up).first().filter(|l| !is_host(l.device))?.peer?;
            let fills = |u: &usize| {
                let feeds = |w: usize| {
                    p.units[w].waits.contains(&UnitIx(*u as u64))
                        && launches(w).first().is_some_and(|l| l.peer == Some(row))
                };
                launches(*u).iter().all(|l| l.device == row) && (*u + 1..p.units.len()).any(feeds)
            };
            (up + 1..p.units.len())
                .find(fills)
                .map(|fill| (q, up, fill))
        })
    });
    let (plan, up, fill) = found.expect("an upload, then a fill on its row");
    let wait = |_: &mut ModelData, d: &mut DeploymentData| {
        d.plans[plan].units[fill].waits.push(UnitIx(up as u64))
    };
    let why = refusal_of(wait, |digest| digest, &[]);
    assert!(
        matches!(
            why,
            Some(VerifiedStartupError::Plans(OpenRefusal::Meet { plan: q, why: MeetRefused::Unordered { unit, later, .. } }))
                if (q, unit, later) == (plan, up, fill)
        ),
        "{why:?}"
    );
}

/// Why verified startup refuses the checkpoint whose tensor `name` has `x` at its place 3, if it
/// does.
fn with_number(name: &str, x: f32) -> Option<VerifiedStartupError> {
    let put = |n: &str, v: &mut Vec<f32>| {
        if n == name {
            v[3] = x;
        }
    };
    refusal_with(|_, _| {}, put, |digest| digest, &[])
}

/// The weight of a norm may be `2^16` in magnitude and no larger: the next number of 32 bits and
/// the next of 16 are refused in either sign, by the weight's row and the element. The same numbers
/// are no fault in a weight that no op limits.
#[test]
fn a_norm_weight_above_its_limit_is_refused() {
    const NORM: &str = "model.layers.1.input_layernorm.weight";
    let rows = model().expect("model").data.weights;
    let row = rows
        .iter()
        .position(|r| r.tensors.len() == 1 && r.tensors[0].name == NORM)
        .expect("the norm's row");
    for x in [65536.0, -65536.0] {
        assert_eq!(with_number(NORM, x), None, "{x}");
    }
    let leaf = rows[row].node.0;
    let nodes = build_paged()
        .expect("plans")
        .deployment
        .reference_graph
        .nodes;
    let reads = |x: &NodeData| x.inputs.len() == 2 && x.inputs[1].source.base.0 == leaf;
    let at = LimitedInput {
        base: nodes.iter().position(reads).expect("the norm"),
        sub: 0,
        input: 1,
    };
    let above = LimitCause::Above {
        weight_index: row,
        tensor: 0,
        element: 3,
        exp: 16,
        limited_input: at,
    };
    for x in [
        f32::from_bits(0x4780_0001),
        f32::from_bits(0x4781_0000),
        f32::MAX,
    ] {
        for x in [x, -x] {
            let want =
                VerifiedStartupError::Plans(OpenRefusal::CheckpointLoad(OpenFault::Limit(above)));
            assert_eq!(with_number(NORM, x), Some(want), "{x}");
            assert_eq!(
                with_number("model.layers.1.mlp.down_proj.weight", x),
                None,
                "{x}"
            );
        }
    }
}

/// The nodes whose op limits an input: every norm's weight, and nothing else. A norm that reads a
/// computed value there, or a copy of a weight, is refused by its node, whatever the value is; so
/// is a norm without that input.
#[test]
fn a_limited_input_that_is_no_weight_is_refused() {
    let d = build_paged().expect("plans").deployment;
    let m = model_of(model().expect("model").data);
    let limited = |d: &DeploymentData| limited_weights::<Operators>(&m, d);
    let list = limited(&d).expect("each a weight");
    let norms: Vec<_> = (0..m.weights.len())
        .filter(|i| m.weights[*i].tensors[0].name.contains("norm"))
        .map(|i| (i, 16))
        .collect();
    assert_eq!(norms.len(), 5);
    assert_eq!(
        list.iter()
            .map(|x| (x.weight_index, x.exp))
            .collect::<Vec<_>>(),
        norms
    );
    let is_norm =
        |n: usize| d.policy.ops[d.reference_graph.nodes[n].op as usize].id == "coral/rms-norm";
    let norm = (0..d.reference_graph.nodes.len())
        .find(|n| is_norm(*n))
        .expect("a norm");
    let refused = |source: &NodeIdData| {
        let at = LimitedInput {
            base: norm,
            sub: 0,
            input: 1,
        };
        Err(LimitCause::NotAWeight {
            limited_input: at,
            base: source.base.0,
            sub: source.sub,
        })
    };
    let mut computed = d.clone();
    computed.reference_graph.nodes[norm].inputs[1].source =
        d.reference_graph.nodes[norm].inputs[0].source.clone();
    assert_eq!(
        limited(&computed),
        refused(&d.reference_graph.nodes[norm].inputs[0].source)
    );
    let mut short = d.clone();
    short.reference_graph.nodes[norm].inputs.truncate(1);
    let at = LimitedInput {
        base: norm,
        sub: 0,
        input: 1,
    };
    assert_eq!(
        limited(&short),
        Err(LimitCause::NoInput { limited_input: at })
    );
    let mut copied = d.clone();
    let weight = d.reference_graph.nodes[norm].inputs[1].source.base.0 as usize;
    let consumer = NodeIdData {
        base: NodeIx(norm as u64),
        sub: 0,
    };
    copied.cert.resize(
        d.reference_graph.nodes.len().max(d.cert.len()),
        RewriteData::Identity,
    );
    copied.cert[weight] = RewriteData::Replicate {
        copies: 1,
        uses: vec![UseData {
            consumer,
            input: 1,
            copy: 0,
        }],
    };
    assert_eq!(
        limited(&copied),
        refused(&NodeIdData {
            base: NodeIx(weight as u64),
            sub: 1
        })
    );
}

/// A kind of kept state that no session has a store for: a token of the request's input that an
/// earlier step took in, still in host memory. Its check asks nothing, so what refuses the plan is
/// not the kind.
struct EarlierWord;

impl Named for EarlierWord {
    fn id_exec() -> &'static str {
        "test/earlier-word"
    }
}

impl StoreSpec for EarlierWord {
    fn check_is_left(_: &AssertData, _: &mut u64) -> bool {
        false
    }

    fn check_is_about(a: &AssertData, _: &mut u64) -> bool {
        matches!(a, AssertData::Stores { target, .. } if target.group.linear.constant == 0 && target.group.linear.terms.is_empty())
    }

    fn check(_: &DeploymentData, _: &KeyParts, _: &mut u64) -> Result<(), Refusal> {
        Ok(())
    }
}

/// The same facts, of a kind whose check accepts no deployment.
struct NeverKept;

const NEVER: &str = "a test's kind that no deployment keeps";

impl Named for NeverKept {
    fn id_exec() -> &'static str {
        "test/never-kept"
    }
}

impl StoreSpec for NeverKept {
    fn check_is_left(_: &AssertData, _: &mut u64) -> bool {
        false
    }

    fn check_is_about(a: &AssertData, steps: &mut u64) -> bool {
        EarlierWord::check_is_about(a, steps)
    }

    fn check(_: &DeploymentData, _: &KeyParts, _: &mut u64) -> Result<(), Refusal> {
        Err(Refusal::Unsupported(NEVER))
    }
}

/// The served library with the kind `S` after Coral's own.
type With<S> = Plugins<
    <LmLibrary as Library>::Ops,
    <LmLibrary as Library>::Laws,
    <LmLibrary as Library>::Codecs,
    <LmLibrary as Library>::Decodes,
    list![KeptPages, KeptBufferParts, KeptPicks, S],
    made_up::Kernels,
>;
type WithOwnKind = With<EarlierWord>;

/// **A kind that a library brings is judged by the plan verifier.** Plan 0 reads one kept value
/// more: the served library knows no kind for it, and the plan verifier refuses it; with the kind
/// on the list it takes the plans. No session can be asked for a library whose kind has no store:
/// that is no `SessionLibrary`, and does not compile.
#[test]
fn a_kind_of_its_own_passes_the_verifier() {
    let mut plans = build_paged().expect("plans");
    let m = model_of(model().expect("model").data);
    let p = &mut plans.deployment.plans[0];
    let own_word = |a: &&AssertData| matches!(a, AssertData::Stores { target, .. } if target.node.base == m.leaves[0].node && target.group.linear.constant == -2);
    let mut fact = p
        .entry
        .iter()
        .find(own_word)
        .expect("the plan reads a request's word")
        .clone();
    if let AssertData::Stores { view, target } = &mut fact {
        let device =
            p.frame.allocs[p.frame.buffers[view.cells[0].buffer.0 as usize].alloc as usize].device;
        let tiles = p.frame.allocs[p.frame.buffers[view.cells[0].buffer.0 as usize].alloc as usize]
            .tiles
            .clone();
        let buffer = BufferIx(p.frame.buffers.len() as u64);
        p.frame.buffers.push(BufferData {
            alloc: p.frame.allocs.len() as u64,
            first: 0,
            count: tiles.len() as u64,
        });
        p.frame.allocs.push(AllocData { device, tiles });
        view.cells.iter_mut().for_each(|c| c.buffer = buffer);
        target.group.linear.constant = 0;
    }
    p.entry.push(fact);
    state_ranges(&mut plans.deployment);

    let origins = origins_of(made_up::origins(&plans.deployment).expect("origins"));
    match verify_deployment::<Linked>(&m, &plans.deployment, &origins).err() {
        Some(Refusal::Failed { cause, .. }) => assert_eq!(cause, CAUSE_NO_KIND),
        r => panic!("without the kind: {r:?}"),
    }

    // The kind's own check is asked: one that takes nothing refuses the plans.
    assert_eq!(
        verify_deployment::<With<NeverKept>>(&m, &plans.deployment, &origins).err(),
        Some(Refusal::Unsupported(NEVER))
    );

    assert!(
        verify_deployment::<WithOwnKind>(&m, &plans.deployment, &origins).is_ok(),
        "the plan verifier knows the kind"
    );
}

/// A kind that this model does not have, and whose store nobody can make. `HAS`: whether it says
/// that plan 0 has it.
struct Unopened<const HAS: bool>;

impl<const HAS: bool> Named for Unopened<HAS> {
    fn id_exec() -> &'static str {
        "test/unopened"
    }
}

impl<const HAS: bool> StoreSpec for Unopened<HAS> {
    fn check_is_left(_: &AssertData, _: &mut u64) -> bool {
        false
    }

    fn check_is_about(_: &AssertData, _: &mut u64) -> bool {
        false
    }

    fn check(_: &DeploymentData, _: &KeyParts, _: &mut u64) -> Result<(), Refusal> {
        Ok(())
    }
}

impl<const HAS: bool> StoreSourced for Unopened<HAS> {}

impl<const HAS: bool> StorePlaced for Unopened<HAS> {
    type Driver = StateStore;

    fn compute_store_tables(_: &DeploymentData, _: &KeyParts, plan: usize) -> Option<StoreTables> {
        let word = TableAt { buf: 0, at: 0 };
        let at = StoreTableSet {
            from: word,
            to: word,
            has: word,
            cell: None,
            kind: WordKindData::I32,
            has_kind: WordKindData::I32,
            requests: 1,
            keeps: 1,
            cut: None,
        };
        (HAS && plan == 0).then_some(StoreTables {
            inbox: at,
            live: 0,
            starts: None,
            pieces: false,
        })
    }

    fn compute_store_copies(_: &DeploymentData, _: &KeyParts, _: usize) -> Vec<StoreCopy> {
        vec![]
    }

    fn compute_cell_buffers(_: &DeploymentData, _: &KeyParts) -> Vec<u64> {
        vec![]
    }

    fn open(_: &DeploymentData, _: &KeyParts) -> Option<StateStore> {
        None
    }
}

impl<const HAS: bool> StoreServed for Unopened<HAS> {}

/// **A library lists the kinds of all its models.** One that no plan has is asked for no store and
/// keeps no request out, whatever it answers; one that a plan has refuses the session.
#[test]
fn a_kind_that_no_plan_has_is_asked_for_no_store() {
    let mut plans = build_paged().expect("plans");
    state_ranges(&mut plans.deployment);
    let m = model_of(model().expect("model").data);
    let origins = origins_of(made_up::origins(&plans.deployment).expect("origins"));
    let v = verify_deployment::<Linked>(&m, &plans.deployment, &origins).expect("the plans verify");
    let (d, n) = (v.data(), &v.key_forms().parts);
    let mut none = opened_stores::<list![Unopened<false>]>(d, n).expect("no plan has the kind");
    assert_eq!(none.places(), None);
    for request in 70..75 {
        assert!(none.has_room());
        none.enter(request);
    }
    assert!(
        opened_stores::<list![Unopened<true>]>(d, n).is_none(),
        "a plan has it, and it has no store"
    );
    assert!(opened_stores::<list![Unopened<false>, Unopened<true>]>(d, n).is_none());
}
