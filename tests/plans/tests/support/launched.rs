//! The builds that plans launch against the lists of the root that opens them.
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_device_h100::constants;
use coral_plan_ir::data::DeploymentData;
use std::collections::BTreeSet;

/// How many builds `d` launches, and those that `lists` lack, each by all its names: by launch
/// digest and not by name, since several builds can share one. A launch that the kernels' table
/// does not know has to be one of the target's copies, which no list names.
pub fn unlisted(d: &DeploymentData, lists: &[&str]) -> (usize, Vec<Vec<&'static str>>) {
    let hex = |d: &[u8]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let named = |digest: &str| {
        LAUNCH_DIGESTS
            .iter()
            .filter(|x| x.1 == digest)
            .map(|x| x.0)
            .collect::<Vec<_>>()
    };
    let lines = lists
        .iter()
        .flat_map(|l| l.lines())
        .filter(|l| !l.starts_with('#'));
    let listed: Vec<&str> = lines.filter_map(|l| l.split(' ').next()).collect();
    let units = d
        .plans
        .iter()
        .flat_map(|p| &p.units)
        .map(|u| &d.contracts[u.contract.0 as usize]);
    let launched: BTreeSet<String> = units
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
        .map(|l| hex(&l.digest))
        .collect();
    let at = constants();
    let copies = [
        &at.copy_digest[..],
        &at.host_copy_digest,
        &at.host_read_digest,
        &at.host_slice_digest,
    ]
    .map(hex);
    let (kernels, other): (Vec<_>, Vec<_>) = launched.iter().partition(|x| !named(x).is_empty());
    assert!(
        other.iter().all(|x| copies.contains(x)),
        "a launch that is neither a kernel of the table nor a copy: {other:?}"
    );
    let kernels: Vec<_> = kernels.into_iter().map(|x| named(x)).collect();
    let all = kernels.len();
    (
        all,
        kernels
            .into_iter()
            .filter(|names| !names.iter().any(|n| listed.contains(n)))
            .collect(),
    )
}
