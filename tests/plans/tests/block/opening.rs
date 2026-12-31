//! What a session checks when it opens ([`VerifiedStartup`]), on the block plans: it accepts them.
//! No device is opened, and each kernel is declared to be what the plans say.
use crate::plan::{BlockLibrary, Rounds};
use crate::run::{built, CONTEXT};
use coral_simulated_backend::backend::CpuBackend;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::fill::FillKernel;
use coral_block_diffusion_plugins::host_kernel;
use coral_model_diffusion::graph::BlockDiffusion;
use coral_planner_block_diffusion::plan::{LOAD_PLAN, ROUND_PLAN};
use coral_plan_ir::data::DeploymentData;
use coral_plan_devices::declared::not_as_declared;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::block::{config, weights};
use coral_test_plans::read::model;
use coral_test_plans::{checkpoint, made_up};

/// The library with made-up kernels.
type Library = BlockLibrary<made_up::Kernels>;

#[test]
fn a_session_opens_on_the_block_plans() {
    let plans = built(CONTEXT).0.data;
    let origins = origins_of(made_up::origins(&plans).expect("origins"));
    let m = model(&BlockDiffusion, config(CONTEXT)).expect("a model");
    let deployment = verify_deployment::<Library>(&m, &plans, &origins).expect("accepted");
    let stored = weights(CONTEXT).expect("weights");
    let values = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let (header, data) = checkpoint::file(&m.weights, values);
    let digest = file_digest(&[&header[..], &data[..]].concat());
    let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &digest) else {
        panic!("the file does not read")
    };
    let from = Sources {
        load_plan: LOAD_PLAN,
        files: &[file],
        pins: &[digest],
        row_shape: &[],
        arguments: &[],
    };
    type Opened<'a> = VerifiedStartup<'a, Library, Rounds, Safetensors, CpuBackend, FillKernel>;
    if let Err(why) = Opened::open::<_, ()>(deployment, host_kernel(), &from) {
        panic!("{why:?}");
    }
}

/// **Plans whose first kernel says less of a parameter than its declaration are refused before a
/// session opens, by that contract**: then nothing says how many rounds are the most. The plans
/// alone are accepted.
#[test]
fn a_kernel_without_the_range_of_a_parameter_is_refused() {
    let whole = built(CONTEXT).0.data;
    let origins = origins_of(made_up::origins(&whole).expect("origins"));

    let mut cut = built(CONTEXT).0.data;
    let c = cut.plans[ROUND_PLAN].units[0].contract.0 as usize;
    let facts = &mut cut.contracts[c].events[0].int_pre;
    assert_eq!(
        facts.len(),
        2 * cut.plans[ROUND_PLAN].frame.params.len(),
        "a largest and a smallest value for each"
    );
    facts.remove(0);
    cut.plans[ROUND_PLAN].units[0].int_srcs[0].srcs.remove(0);

    let m = model(&BlockDiffusion, config(CONTEXT)).expect("a model");
    assert_eq!(
        verify_plan::<Library>(&m, &cut).err(),
        None,
        "the plans alone"
    );
    let refused = |d: &DeploymentData| verify_deployment::<Library>(&m, d, &origins).err();
    assert_eq!(refused(&whole), None);
    let Some(Refusal::Failed {
        rule, cause, site, ..
    }) = refused(&cut)
    else {
        panic!("not refused by a rule")
    };
    let at = (
        site.plan,
        site.unit.map(|u| u.0),
        site.contract.map(|c| c.0),
    );
    assert_eq!(cause, not_as_declared());
    assert_eq!(
        (rule, at),
        (
            Rule::KernelDeclared,
            (Some(ROUND_PLAN as u64), Some(0), Some(c as u64))
        )
    );
}
