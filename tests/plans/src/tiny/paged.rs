//! The tiny model's plans for several requests a record, built by `coral-planner-lm` from the CPU's
//! catalog: a record of 32 requests with 64 tokens together, and records of 4 and of 32 requests
//! with a token each. Keys and values lie in pages of 4 rows, which requests with a common
//! beginning may share.
use coral_cpu_kernels::{catalog, TARGET};
use crate::libraries::LmLibrary;
use crate::made_up::Kernels;
use coral_model_llama31::plans::layer_of;
use coral_model_llama31::{Config, Llama31, Model};
use coral_planner_lm::plan::{build, PlanLayout, Plans, Target};
use coral_plan_schema::data::PolicyWire;
use coral_plan_ir::plugin::Library;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::config::reference_of;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, LaunchData, LinearData, SrcData, VarData,
};
use coral_plan_ir::ids::ParamIx;
use crate::llama::pool;
use crate::read::ReadPlans;
use crate::tiny::config_of;
use crate::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use crate::tiny::plan::DEVICE;
use std::collections::BTreeMap;

/// What a deployment of the model links: **the served library itself**, on made-up kernels, so a
/// tiny model's plan is refused where a server would refuse it.
pub type Linked = LmLibrary<Kernels>;
/// The served operators.
pub type Operators = <Linked as Library>::Ops;

/// Rows a page holds.
pub const PAGE_ROWS: u64 = 4;
/// Pages in the pool.
pub const PAGES: u64 = 161;
/// The record classes, one plan each. As Llama's, the class that takes prompts has as many requests
/// as any other, so a request in any row of the table can take input.
pub const CLASSES: [BatchBucketWire; 3] = [
    BatchBucketWire {
        requests: 32,
        tokens: 64,
    },
    BatchBucketWire {
        requests: 4,
        tokens: 4,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 32,
    },
];

/// The plans, or why there are none.
pub fn build_paged() -> Result<ReadPlans, String> {
    build_layers(2).map(Into::into)
}

/// The plans of the same model with `layers` layers.
pub fn build_layers(layers: i64) -> Result<Plans, String> {
    build_for_rule(layers, std::num::NonZeroU64::MIN)
}

/// The same for a decode rule that keeps up to `width` steps of a request in one record.
pub fn build_for_rule(layers: i64, width: std::num::NonZeroU64) -> Result<Plans, String> {
    let model = Config::read(&mut config_of(layers))
        .map_err(|e| format!("{e:?}"))
        .and_then(Model::new)?;
    let reference = reference_of(&Llama31, &mut config_of(layers)).map_err(|e| format!("{e:?}"))?;
    let policy = PolicyWire {
        ops: reference.data.ops,
        codecs: reference.codecs,
        decode: reference.data.decode,
        laws: vec![],
        parts: vec![],
    };
    let target = target(&model, width);
    let layer = layer_of(&model);
    let layout = PlanLayout::one_device(
        &model.graph,
        reference.data.graph,
        policy,
        reference.data.leaves,
        &layer,
    );
    layout
        .and_then(|layout| build(layout, &catalog(), &target))
        .map_err(|e| format!("{e:?}"))
}

/// The model whose steps may take their token from the step before on the device, as it is read,
/// and its plans.
pub fn build_fed() -> Result<(ReadPlans, ReferenceModelWire), String> {
    let model = Config::read(&mut config_of(2))
        .map_err(|e| format!("{e:?}"))
        .and_then(Model::new)?;
    let reference = reference_of(&Llama31, &mut config_of(2)).map_err(|e| format!("{e:?}"))?;
    let fed = model.token_model(reference).fed()?;
    let data = fed.reference.data.clone();
    let policy = PolicyWire {
        ops: data.ops,
        codecs: fed.reference.codecs.clone(),
        decode: data.decode,
        laws: vec![],
        parts: vec![],
    };
    let layer = |n: NodeIxWire| fed.region_of[n.0 as usize];
    let target = target(&model, std::num::NonZeroU64::MIN);
    let plans = PlanLayout::one_device(&fed.graph, data.graph, policy, data.leaves, &layer)
        .and_then(|layout| build(layout, &catalog(), &target))
        .map_err(|e| format!("{e:?}"))?;
    Ok((plans.into(), fed.reference))
}

/// The CPU, and what lies there of `model`.
fn target(model: &Model, width: std::num::NonZeroU64) -> Target {
    Target {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        ranks: vec![DEVICE],
        classes: CLASSES.to_vec(),
        pool: pool(model, PAGE_ROWS, 1),
        pages: vec![(PAGES as i64, PAGES as i64)],
        slots: 32,
        width,
        silent_steps: false,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: vec![6; 32],
    }
}

/// Adds to the contract of each kernel of `d` the range of each of its launch's parameters, over
/// all the plans that run it.
///
/// `coral-planner-lm` leaves the ranges to the kernels. The MI210's kernels state them; the CPU's,
/// which only tests run, leave them to whoever builds the plan, and a made-up declaration of such a
/// kernel asks for them.
pub fn state_ranges(d: &mut DeploymentData) {
    let mut ranges: BTreeMap<u64, Vec<(i64, i64)>> = BTreeMap::new();
    for plan in &d.plans {
        for u in &plan.units {
            let mine = &plan.frame.params;
            let all = ranges.entry(u.contract.0).or_insert_with(|| mine.clone());
            all.truncate(mine.len());
            for (a, b) in all.iter_mut().zip(mine) {
                *a = (a.0.min(b.0), a.1.max(b.1));
            }
        }
    }
    let at_least_0 = |constant: i64, times: i64, p: u64| AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: LinearData {
                constant,
                terms: vec![(times, VarData::Param(ParamIx(p)))],
                stride_terms: vec![],
            },
            words: vec![],
        },
    };
    let kernel = |l: &LaunchData| l.peer.is_none() && l.device == DEVICE;
    for (c, of) in ranges {
        let event = &mut d.contracts[c as usize].events[0];
        if !event.launches.iter().any(kernel) {
            continue;
        }
        let before = event.int_pre.len();
        event.int_pre.extend(
            (0..)
                .zip(of)
                .flat_map(|(p, (lo, hi))| [at_least_0(hi, -1, p), at_least_0(-lo, 1, p)]),
        );
        let added = event.int_pre.len() - before;
        // They hold at every argument that the plan's frame admits.
        for u in d
            .plans
            .iter_mut()
            .flat_map(|p| &mut p.units)
            .filter(|u| u.contract.0 == c)
        {
            u.int_srcs[0].srcs.extend((0..added).map(|_| SrcData::Args));
        }
    }
}
