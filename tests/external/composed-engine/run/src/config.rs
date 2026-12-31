//! What the engine is opened from ([`opens`]): the plans that Coral's plan builder makes of a tiny
//! model and its kernels, the model's made-up weights as a file in memory, and the session's
//! settings. Nothing here is believed: the start checks all of it, but for the declarations of the
//! kernels, which are made up from the plans themselves.
use crate::tiny::Tiny;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::OriginData;
use coral_plan_schema::data::{AffineWire, AssertWire, DeploymentWire, LinearWire, SrcWire, VarWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::open::{OpenConfig, SessionConfig, WeightBytes};
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use coral_server_worker::wire::PlanLimits;
use coral_runtime_serving::file_digest;
use coral_test_plans::{checkpoint, made_up};
use std::collections::BTreeMap;

/// What the engine starts from.
pub struct Opens {
    /// The model, the plans, the weights and the devices.
    pub open: OpenConfig,
    /// The session's settings.
    pub session: SessionConfig,
    /// The sizes of each plan that serves, for a scheduler; `None` for the one that loads the
    /// weights.
    pub plans: Vec<Option<PlanLimits>>,
}

/// A model and its plans as `external_composed_engine::compose` takes them.
pub struct Checks {
    /// The model.
    pub model: ModelData,
    /// Its plans.
    pub plan: DeploymentData,
    /// The declaration of each kernel.
    pub origins: Vec<Option<OriginData>>,
}

/// States in the contract of each kernel of `d` the least and the largest value of each of its
/// parameters, over the plans that run it. The plan builder leaves that to the kernels, and a
/// contract that is declared as a made-up kernel has to state it.
fn state_ranges(d: &mut DeploymentWire) {
    let mut ranges: BTreeMap<u64, Vec<(i64, i64)>> = BTreeMap::new();
    for plan in &d.plans {
        for unit in &plan.units {
            let all = ranges
                .entry(unit.contract.0)
                .or_insert_with(|| plan.frame.params.clone());
            all.truncate(plan.frame.params.len());
            for (a, b) in all.iter_mut().zip(&plan.frame.params) {
                *a = (a.0.min(b.0), a.1.max(b.1));
            }
        }
    }
    let at_least_0 = |constant: i64, times: i64, p: u64| AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineWire {
            linear: LinearWire {
                constant,
                terms: vec![(times, VarWire::Param(ParamIxWire(p)))],
                stride_terms: vec![],
            },
            words: vec![],
        },
    };
    for (contract, of) in ranges {
        let event = &mut d.contracts[contract as usize].events[0];
        // The host's own work and copies have no declaration. The device is row 1 of the plans'
        // table.
        if !event
            .launches
            .iter()
            .any(|l| l.peer.is_none() && l.device == 1)
        {
            continue;
        }
        let facts = 2 * of.len();
        event.int_pre.extend(
            (0..)
                .zip(of)
                .flat_map(|(p, (lo, hi))| [at_least_0(hi, -1, p), at_least_0(-lo, 1, p)]),
        );
        for unit in d
            .plans
            .iter_mut()
            .flat_map(|p| &mut p.units)
            .filter(|u| u.contract.0 == contract)
        {
            unit.int_srcs[0]
                .srcs
                .extend((0..facts).map(|_| SrcWire::Args));
        }
    }
}

/// The sizes of the plans that serve, by their places.
pub(crate) fn sizes(plans: &Plans) -> Vec<Option<PlanLimits>> {
    let size = |p: &PlanOut| match &p.role {
        PlanRole::Serving(c) => Some(PlanLimits {
            max_requests: c.requests,
            max_steps: c.tokens,
            takes_silent_steps: p.has_pick_table,
            max_proposed_tokens: p.draft_tokens,
            takes_prompts: p.takes_prompts,
            takes_answers: true,
        }),
        _ => None,
    };
    plans.plans.iter().map(size).collect()
}

/// `plans` for `model` on the one device. `numbers(name, n)` gives the `n` numbers of the weight
/// tensor `name`.
pub(crate) fn open_config(
    plans: Plans,
    model: ModelWire,
    numbers: impl Fn(&str, u64) -> Vec<f32>,
) -> OpenConfig {
    let load = plans
        .plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .expect("a load plan") as u64;
    let mut plan = plans.deployment;
    state_ranges(&mut plan);
    let origins = made_up::origins(&deployment_of(plan.clone()))
        .unwrap_or_else(|e| panic!("the kernels: {e}"));
    let sources = model_of(model.clone()).weights;
    let long = |name: &str| -> u64 {
        let mut tensors = sources.iter().flat_map(|w| &w.tensors);
        tensors
            .find(|t| t.name == name)
            .expect("a tensor")
            .shape
            .iter()
            .product()
    };
    let (header, data) = checkpoint::file(&sources, |name| numbers(name, long(name)));
    let pin = file_digest(&[&header[..], &data[..]].concat());
    OpenConfig {
        model,
        plan,
        declaration_origins: origins,
        weights: vec![WeightBytes {
            name: "model.safetensors".into(),
            header,
            data,
            digest: pin,
        }],
        files: vec![],
        load_plan: load,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: vec![0],
        host_memory_bytes: 1 << 30,
        step_limit_secs: 60,
        checkpoint_check_threads: 1,
    }
}

/// The settings of a session whose longest request has `longest` rows. They name no store of pages;
/// a model with pages adds its store.
pub(crate) fn session_config(name: &str, longest: u64, request_slots: u64) -> SessionConfig {
    SessionConfig {
        name: name.as_bytes().to_vec(),
        stores: vec![],
        max_request_tokens: longest,
        store_by_cache: vec![],
        max_live_requests: 8,
        max_unread_outputs: 64,
        max_submissions_in_flight: 1,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 1 << 30,
        max_remembered_aux_inputs: 16,
        salt: 3,
        request_slots,
        host_cache_sizes: Default::default(),
    }
}

/// What the engine starts from for `tiny`, with `slots` request slots.
///
/// # Panics
/// Where the model does not read, or the plan builder refuses it.
pub fn opens(tiny: &Tiny, slots: u16) -> Opens {
    let m = (tiny.model)().unwrap_or_else(|e| panic!("the model: {e}"));
    let built = rwkv7_run::plans_with(&m, tiny.catalog, slots.into());
    let built = built.unwrap_or_else(|e| panic!("the plans: {e}")).built;
    let plans = sizes(&built);
    let open = open_config(built, m.reference.data, tiny.numbers);
    Opens {
        open,
        session: session_config(tiny.name, m.max_context_tokens, slots.into()),
        plans,
    }
}

/// The same model and plans for a check without a start.
pub fn checks(tiny: &Tiny, slots: u16) -> Checks {
    let OpenConfig {
        model,
        plan,
        declaration_origins: origins,
        ..
    } = opens(tiny, slots).open;
    Checks {
        model: model_of(model),
        plan: deployment_of(plan),
        origins: origins_of(origins),
    }
}
