//! The real checks on the deployment (`session::data`): the plan verifier's, whole, and all that a
//! session's startup decides. No device is opened. The kernel is made up, and what is declared of
//! it (`session::kernels`): nothing is added to the deployment.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_simulated_backend::backend::CpuBackend;
use coral_format_tensor::safetensors::Safetensors;
use coral_plan_ir::data::{AssertData, DeploymentData, TargetData};
use coral_plan_devices::declared::{no_origin, not_as_declared, not_made_for};
use coral_plan_ir::refusal::{Refusal, Rule as Check};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_witness_block::session::data::{deployment, model};
use coral_witness_block::session::kernels::origins;
use coral_witness_block::session::linked::BlockLinked;
use coral_witness_block::session::opens::one_opens;

/// Why the plan verifier refuses `d`, if it does.
fn refused(d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<BlockLinked>(&model(), d).err()
}

/// A checkpoint file with the weight 1, 0, 0, 0, 2, 0, and its digest.
fn checkpoint() -> (CheckpointFile<Safetensors>, [u8; 32]) {
    let data: Vec<u8> = [1f32, 0.0, 0.0, 0.0, 2.0, 0.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let json = format!(
        r#"{{"w":{{"dtype":"F32","shape":[6],"data_offsets":[0,{}]}}}}"#,
        data.len()
    )
    .into_bytes();
    let mut header = (json.len() as u64).to_le_bytes().to_vec();
    header.extend(json);
    let pin = file_digest(&[&header[..], &data[..]].concat());
    let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &pin) else {
        panic!("the file does not read")
    };
    (file, pin)
}

/// **The proved function that runs the plan verifier, the check of the kernels' declarations and
/// verified startup on the deployment says that they accept it**, and not where nothing says from
/// which declaration the round's kernel comes, with another digest for the checkpoint, and without
/// the checkpoint.
#[test]
fn the_deployment_opens() {
    assert_eq!(refused(&deployment()), None);
    let (file, pin) = checkpoint();
    let files = [file];
    let opens = one_opens::<Safetensors, CpuBackend>;
    assert!(
        opens(&origins(), &files, &[pin]),
        "the origins and the files as they are"
    );
    assert!(!opens(&[], &files, &[pin]), "no origin");
    assert!(!opens(&origins(), &files, &[[0; 32]]), "another digest");
    assert!(!opens(&origins(), &[], &[]), "no checkpoint");
}

/// One change of what is proposed: the deployment, or where its contracts come from.
type Proposal = fn(&mut DeploymentData, &mut Vec<Option<OriginData>>);

/// The origin of the round's kernel.
fn of_round(all: &mut [Option<OriginData>]) -> &mut OriginData {
    all[2].as_mut().expect("the round's kernel has one")
}

/// **A proposal that is not what the target declares is refused by that rule, each for its own
/// cause**, and the one that is passes. The kernel exchanged its prompt and its block, in the call
/// alone and with the origin in step: the first is another contract, and so is the second, since
/// the views and the call name each buffer together.
#[test]
fn a_kernel_that_is_not_the_declared_one_is_refused() {
    let asked = |change: Proposal| {
        let (mut d, mut all) = (deployment(), origins());
        change(&mut d, &mut all);
        verify_deployment::<BlockLinked>(&model(), &d, &all).err()
    };
    assert_eq!(asked(|_, _| {}), None, "as it is declared");
    let wrong: [(&str, &str, Proposal); 7] = [
        ("nothing says where it comes from", no_origin(), |_, all| {
            all[2] = None
        }),
        ("a variant that there is not", not_made_for(), |_, all| {
            of_round(all).variant = 1
        }),
        ("a kernel that there is not", not_made_for(), |_, all| {
            of_round(all).name = "other".into()
        }),
        (
            "two pointers of the call exchanged",
            not_as_declared(),
            |d, _| d.contracts[2].events[0].launches[0].args.swap(1, 2),
        ),
        (
            "the same with the origin exchanged",
            not_as_declared(),
            |d, all| {
                d.contracts[2].events[0].launches[0].args.swap(1, 2);
                of_round(all).places.swap(1, 2);
            },
        ),
        ("other code", not_as_declared(), |d, _| {
            d.contracts[2].events[0].launches[0].digest[0] ^= 1
        }),
        ("the ids for the logits", not_as_declared(), |_, all| {
            of_round(all).ops.swap(0, 1)
        }),
    ];
    for (what, cause, change) in wrong {
        match asked(change) {
            Some(Refusal::Failed {
                rule: Check::KernelDeclared,
                cause: said,
                ..
            }) => assert_eq!(said, cause, "{what}"),
            other => panic!("{what}: {other:?}"),
        }
    }
}

/// The round's own block, named as if it were the prompt's kind of value.
fn move_to_group_0(t: &mut TargetData) {
    if t.group.linear.constant == -2 {
        t.group.linear.constant = 0;
    }
}

/// One change of the deployment.
type Change = fn(&mut DeploymentData);

/// The plan verifier refuses each of these changes, by the rule that it breaks.
#[test]
fn a_changed_deployment_is_refused() {
    let changes: [(&str, Check, Change); 5] = [
        ("a copy without its length", Check::Contract, |d| {
            d.contracts[1].events[0].launches[0].args.pop();
        }),
        ("the round's names in group 0", Check::KeyForms, |d| {
            let p = &mut d.plans[1];
            for f in p.entry.iter_mut().chain(&mut p.exit) {
                if let AssertData::Stores { target, .. } = f {
                    move_to_group_0(target)
                }
            }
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
                d.plans[2].units[1].waits.clear();
            },
        ),
        (
            "no entry fact for the block of the round before",
            Check::ReachingDefs,
            |d| {
                d.plans[1].entry.remove(1);
            },
        ),
        ("no host unit that reads the block", Check::Devices, |d| {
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
