//! **The host read's digest is a name** (`HOST_READ_DIGEST`): on the served Llama 3.1 8B plans, on
//! one MI210 and on two, the launches that have it are the host reads and no others, each on a host
//! row; no kernel and no other host code has the same digest, and it is in no contract that a GPU
//! runs.
use coral_kernel_host::contract::{HOST_COPY_DIGEST, HOST_SLICE_DIGEST};
use coral_test_plans::llama::catalog;
use coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS;
use coral_plan_schema::planned::Placement;
use coral_plan_devices::contract_bytes::key_bytes;
use coral_plan_ir::data::{ContractData, DeploymentData, DeviceKindData};
use coral_plan_ir::ids::PlanIx;
use coral_server_command::hex;
use coral_runtime_plugin::plugin::host::HOST_READ_DIGEST;
use coral_test_plans::llama::{placement, plans, plans_of_text, EIGHT_B};
use coral_test_plans::read::ReadPlans;
use std::collections::BTreeSet;

/// The number that the plan tests' own placement has in the name's place.
const OTHER: [u8; 32] = [2; 32];

/// The served plans on `gpus` GPUs, whose host reads have the digest `name`.
fn named(gpus: u64, name: [u8; 32]) -> Result<DeploymentData, String> {
    let at = Placement {
        host_read_digest: name.to_vec(),
        ..placement(gpus)
    };
    Ok(ReadPlans::from(plans_of_text(EIGHT_B, &catalog(), &at)?).deployment)
}

/// Whether row `device` of `d`'s table is a host.
fn is_host(d: &DeploymentData, device: u64) -> bool {
    d.devices
        .get(device as usize)
        .is_some_and(|x| matches!(x.kind, DeviceKindData::Host))
}

/// Where the launches of `d` with the digest `name` are, each as its contract, event and place, and
/// how many of them run on no host row.
fn launches(d: &DeploymentData, name: &[u8]) -> (Vec<[usize; 3]>, usize) {
    let (mut at, mut off_host) = (Vec::new(), 0);
    for (c, contract) in d.contracts.iter().enumerate() {
        for (e, event) in contract.events.iter().enumerate() {
            for (l, launch) in event
                .launches
                .iter()
                .enumerate()
                .filter(|(_, l)| l.digest == name)
            {
                at.push([c, e, l]);
                off_host += usize::from(!is_host(d, launch.device));
            }
        }
    }
    (at, off_host)
}

/// The keys of the contracts that the plans run, those with a launch on a GPU and the others.
fn keys(d: &DeploymentData) -> Result<[BTreeSet<Vec<u8>>; 2], String> {
    let mut out = [BTreeSet::new(), BTreeSet::new()];
    let gpu = |c: &ContractData| {
        c.events
            .iter()
            .flat_map(|e| &e.launches)
            .any(|l| !is_host(d, l.device))
    };
    for (p, plan) in (0u64..).zip(&d.plans) {
        for u in &plan.units {
            let c = d
                .contracts
                .get(u.contract.0 as usize)
                .ok_or("a unit names no contract")?;
            out[usize::from(!gpu(c))].insert(key_bytes(d, PlanIx(p), c).ok_or("no key")?);
        }
    }
    Ok(out)
}

#[test]
fn the_host_read_s_digest_names_host_launches_alone() -> Result<(), String> {
    let name = hex(&HOST_READ_DIGEST);
    assert!(
        LAUNCH_DIGESTS.iter().all(|(_, digest)| *digest != name),
        "a kernel with the host read's digest"
    );
    assert!(![HOST_COPY_DIGEST, HOST_SLICE_DIGEST].contains(&HOST_READ_DIGEST));
    std::thread::scope(|s| {
        let runs: Vec<_> = [1, 2]
            .into_iter()
            .map(|gpus| s.spawn(move || check_on_gpus(gpus)))
            .collect();
        runs.into_iter()
            .try_for_each(|r| r.join().map_err(|_| "a deployment panicked".to_string())?)
    })
}

/// The same on the plans of `gpus` GPUs.
fn check_on_gpus(gpus: u64) -> Result<(), String> {
    // The shared plans may have to be built too: the two side by side.
    let (d, other) = std::thread::scope(|s| {
        let d = s.spawn(move || named(gpus, HOST_READ_DIGEST));
        let other = plans(gpus);
        (d.join(), other)
    });
    let (mut d, other) = (d.map_err(|_| "the builder panicked")??, &other?.deployment);
    assert_eq!(
        placement(gpus).host_read_digest,
        OTHER,
        "the shared plans have another digest there"
    );
    let (reads, off_host) = launches(&d, &HOST_READ_DIGEST);
    assert!(
        !reads.is_empty() && off_host == 0,
        "{gpus} GPU(s): {off_host} of {} launches on no host row",
        reads.len()
    );
    // The builder puts the read's digest on the host reads alone: under another digest the same
    // launches have that one, and none has the name.
    assert_eq!(
        launches(other, &OTHER).0,
        reads,
        "{gpus} GPU(s): a launch that is no host read has the name"
    );
    assert!(
        launches(other, &HOST_READ_DIGEST).0.is_empty(),
        "{gpus} GPU(s): the name on something else"
    );
    // Another digest changes the host reads' contracts, and none that a GPU runs.
    let ([on_gpu, host], [on_gpu_2, host_2]) = (keys(&d)?, keys(other)?);
    println!(
        "{gpus} GPU(s): {} host reads; {} contracts with a launch on a GPU, {} without",
        reads.len(),
        on_gpu.len(),
        host.len()
    );
    assert!(
        !on_gpu.is_empty() && on_gpu == on_gpu_2,
        "{gpus} GPU(s): a GPU's contract has the digest"
    );
    assert_ne!(host, host_2, "{gpus} GPU(s): no contract has the digest");
    // Planted: a second use of the name is found, on a GPU's launch and on another launch of a
    // host.
    for (on_host, off) in [(false, 1), (true, 0)] {
        let second = |c: &ContractData| {
            c.events[0]
                .launches
                .first()
                .is_some_and(|l| is_host(&d, l.device) == on_host && l.digest != HOST_READ_DIGEST)
        };
        let at = d
            .contracts
            .iter()
            .position(second)
            .ok_or("no such launch")?;
        let own = std::mem::replace(
            &mut d.contracts[at].events[0].launches[0].digest,
            HOST_READ_DIGEST.to_vec(),
        );
        let (found, off_host) = launches(&d, &HOST_READ_DIGEST);
        assert_eq!(
            (found.len(), off_host),
            (reads.len() + 1, off),
            "{gpus} GPU(s), on a host: {on_host}"
        );
        assert_ne!(found, reads);
        d.contracts[at].events[0].launches[0].digest = own;
    }
    Ok(())
}
