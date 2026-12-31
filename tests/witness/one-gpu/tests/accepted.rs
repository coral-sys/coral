//! The real checks on the deployment (`data`): the plan verifier's, whole, and all that a session's
//! startup decides. No device is opened. Two things stand in for real ones: the kernels are made
//! up, and the checkpoint's format is this file's own, as the served format has no integer tensors.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_simulated_backend::backend::CpuBackend;
use coral_runtime_execution::session::opened::OpenFault;
use coral_runtime_execution::session::opened_plans::OpenRefusal;
use coral_runtime_execution::session::startup::{VerifiedStartup, VerifiedStartupError, Sources};
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::data::{AssertData, DeploymentData, TargetData};
use coral_plan_ir::ids::ContractIx;
use coral_plan_ir::refusal::{Refusal, Rule as Check};
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_witness_one_gpu::data::{deployment, model, LOAD_PLAN};
use coral_witness_one_gpu::linked::{OneLinked, OneRule};
use coral_witness_one_gpu::opens::one_opens;
use coral_witness_one_gpu::made_kernels::{origins, Example};

#[path = "support/table.rs"]
mod table;
use table::*;

/// Why the plan verifier refuses `d`, if it does.
fn refused(d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<OneLinked>(&model(), d).err()
}

/// Why verified startup refuses `d`, which the plan verifier accepts, with rows of the shape
/// `row_shape`, if it does.
fn not_opened(d: &DeploymentData, row_shape: &[u64]) -> Option<VerifiedStartupError> {
    let m = model();
    let verified = verify_deployment::<OneLinked>(&m, d, &origins(Example::Token))
        .expect("the plan verifier accepts it");
    let (file, pin) = checkpoint();
    let from = Sources {
        load_plan: LOAD_PLAN,
        files: &[file],
        pins: &[pin],
        row_shape,
        arguments: &[],
    };
    type Opened<'a> = VerifiedStartup<'a, OneLinked, OneRule, TableFile, CpuBackend, FillKernel>;
    Opened::open::<_, ()>(verified, FillKernel, &from).err()
}

/// **The proved function that runs the plan verifier, the check of the kernels and verified startup
/// on the deployment says that they accept it.**
#[test]
fn the_deployment_opens() {
    let (file, pin) = checkpoint();
    assert!(one_opens::<TableFile, CpuBackend>(
        &origins(Example::Token),
        &[file],
        &[pin]
    ));
}

/// It says no for want of an origin of the lookup or of the sampler, with the origin of one for the
/// other, with another digest for the checkpoint, and without the checkpoint. The copies and the
/// host's work have no origin and need none.
#[test]
fn the_deployment_does_not_open_without_its_kernels_or_on_other_files() {
    let own = || origins(Example::Token);
    let opens = one_opens::<TableFile, CpuBackend>;
    let (file, pin) = checkpoint();
    let files = [file];
    assert!(
        opens(&own(), &files, &[pin]),
        "the origins and the files as they are"
    );
    for kernel in 0..own().len() {
        let mut less = own();
        let had = less[kernel].take().is_some();
        assert_eq!(had, [4, 5].contains(&kernel), "contract {kernel}");
        assert_eq!(
            opens(&less, &files, &[pin]),
            !had,
            "without the origin of contract {kernel}"
        );
    }
    let mut other = own();
    other.swap(4, 5);
    assert!(
        !opens(&other, &files, &[pin]),
        "the origin of the other kernel"
    );
    assert!(!opens(&own(), &files, &[[0; 32]]), "another digest");
    assert!(!opens(&own(), &[], &[]), "no checkpoint");
}

/// **A launch of code that no declaration has is refused, by that rule and at its contract**,
/// though the plan is right in all else: the plan verifier has nothing against it. The deployment
/// as it is, which differs in that one byte, is accepted.
#[test]
fn a_launch_that_no_kernel_declares_is_refused() {
    let (m, own) = (model(), origins(Example::Token));
    let of = |d: &DeploymentData| verify_deployment::<OneLinked>(&m, d, &own).err();
    assert_eq!(of(&deployment()), None);
    for kernel in [4, 5] {
        let mut d = deployment();
        d.contracts[kernel].events[0].launches[0].digest[0] ^= 1;
        assert_eq!(
            refused(&d),
            None,
            "the plans alone, with other code in contract {kernel}"
        );
        let why = of(&d);
        assert!(
            matches!(&why, Some(Refusal::Failed { rule: Check::KernelDeclared, site, .. }) if site.contract == Some(ContractIx(kernel as u64))),
            "contract {kernel}: {why:?}"
        );
    }
}

#[test]
fn the_plan_verifier_accepts_the_deployment() {
    assert_eq!(refused(&deployment()), None);
}

#[test]
fn a_session_opens_on_the_deployment() {
    assert_eq!(not_opened(&deployment(), &[]), None);
}

/// A token row's name moves to group 0.
fn move_to_group_0(t: &mut TargetData) {
    if t.group.linear.constant == -2 {
        t.group.linear.constant = 0;
    }
}

/// One change of the deployment.
type Change = fn(&mut DeploymentData);

/// Faults of plan data, each put into this deployment alone: the plan verifier refuses each by the
/// rule that it breaks.
#[test]
fn a_changed_deployment_is_refused() {
    let changes: [(&str, Check, Change); 5] = [
        ("a copy without its length", Check::Contract, |d| {
            d.contracts[3].events[0].launches[0].args.pop();
        }),
        (
            "a copy that reads the leaves' own views",
            Check::Contract,
            |d| {
                let view = d.contracts[3].inputs[0].view.clone();
                d.contracts[3].events[0].reads[0] = view;
            },
        ),
        ("every token row named in group 0", Check::KeyForms, |d| {
            let p = &mut d.plans[1];
            let of = |f: &mut AssertData| {
                if let AssertData::Stores { target, .. } = f {
                    move_to_group_0(target)
                }
            };
            p.entry.iter_mut().chain(&mut p.exit).for_each(of);
            for b in p.units.iter_mut().map(|u| &mut u.binding) {
                b.inputs
                    .iter_mut()
                    .chain(&mut b.outputs)
                    .for_each(move_to_group_0);
                if b.item_group.linear.constant == -2 {
                    b.item_group.linear.constant = 0;
                }
            }
        }),
        (
            "an upload that nothing orders after its fill",
            Check::Conflicts,
            |d| {
                d.plans[1].units.swap(0, 1);
                d.plans[1].units[0].waits.clear();
            },
        ),
        ("no host unit that reads the token", Check::Devices, |d| {
            d.plans[1].units.pop();
        }),
    ];
    let mut wrong = vec![];
    for (what, rule, change) in changes {
        let mut d = deployment();
        change(&mut d);
        let refused = refused(&d);
        if !matches!(&refused, Some(Refusal::Failed { rule: r, .. }) if *r == rule) {
            wrong.push(format!("{what}: {refused:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Verified startup refuses requests whose row is two words.
#[test]
fn a_startup_that_does_not_fit_is_refused() {
    let two = not_opened(&deployment(), &[2]);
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
