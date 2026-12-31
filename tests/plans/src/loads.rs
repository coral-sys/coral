//! Load plans made wrong, one place at a time: the controls of the plans that load weights.
use coral_plan_ir::data::{ArgData, DeploymentData, DeviceKindData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::refusal::Rule;

/// What `verify_plan` refuses each of [`wrong_loads`] for.
pub const LOAD_REFUSALS: [(Rule, &str); 3] = [
    (
        Rule::Conflicts,
        "two units the plan leaves unordered touch one tile, one of them writing it",
    ),
    (Rule::Devices, "two events of a plan write one host buffer"),
    (
        Rule::ReachingDefs,
        "no entry fact or earlier output stores the read verbatim",
    ),
];

/// Unit `u` of plan `q` runs on a host.
fn on_host(d: &DeploymentData, q: usize, u: usize) -> bool {
    let e = &d.contracts[d.plans[q].units[u].contract.0 as usize].events[0];
    matches!(
        d.devices[e.launches[0].device as usize].kind,
        DeviceKindData::Host
    )
}

/// The host units of plan `q` that read buffer `b`.
pub fn readers(d: &DeploymentData, q: usize, b: u64) -> Vec<usize> {
    let reads = |u: usize| {
        let l = &d.contracts[d.plans[q].units[u].contract.0 as usize].events[0].launches[0];
        matches!(l.args.first(), Some(ArgData::Ptr { buffer, .. }) if buffer.0 == b)
    };
    (0..d.plans[q].units.len())
        .filter(|u| on_host(d, q, *u) && reads(*u))
        .collect()
}

/// Makes unit `u` of plan `q`, a copy or a slice on the host, read buffer `to` in place of the one
/// it reads. What it says it reads, the value of its weight, stays.
pub fn read_other(d: &mut DeploymentData, q: usize, u: usize, to: u64) {
    let c = &mut d.contracts[d.plans[q].units[u].contract.0 as usize];
    let e = &mut c.events[0];
    if let Some(ArgData::Ptr { buffer, .. }) = e.launches[0].args.first_mut() {
        *buffer = BufferIx(to);
    }
    let views = e
        .reads
        .iter_mut()
        .chain(c.inputs.iter_mut().map(|p| &mut p.view));
    views
        .flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units))
        .for_each(|c| c.buffer = BufferIx(to));
}

/// The bytes of buffer `b` of plan `q`, which has constant tiles.
fn bytes(d: &DeploymentData, q: usize, b: u64) -> i64 {
    let f = &d.plans[q].frame;
    f.allocs[f.buffers[b as usize].alloc as usize]
        .tiles
        .iter()
        .map(|t| t.constant)
        .sum()
}

/// Three wrong forms of the load plan `q`, whose first two units are a weight's host unit and its
/// upload: the upload does not wait for the host unit; a second host unit fills the same slot; the
/// host unit reads another weight of the same size.
pub fn wrong_loads(d: &DeploymentData, q: usize) -> Option<[DeploymentData; 3]> {
    let [mut hasty, mut twice, mut other] = [d.clone(), d.clone(), d.clone()];
    hasty.plans[q].units[1].waits.clear();
    let again = d.plans[q].units[0].clone();
    twice.plans[q].units.push(again);
    let source = |u: usize| {
        let l = &d.contracts[d.plans[q].units[u].contract.0 as usize].events[0].launches[0];
        match l.args.first() {
            Some(ArgData::Ptr { buffer, .. }) => Some(buffer.0),
            _ => None,
        }
    };
    let hosts: Vec<(usize, u64)> = (0..d.plans[q].units.len())
        .filter(|u| on_host(d, q, *u))
        .filter_map(|u| Some((u, source(u)?)))
        .collect();
    let (u, to) = hosts.iter().enumerate().find_map(|(i, (u, b))| {
        let same = |(_, c): &&(usize, u64)| c != b && bytes(d, q, *c) == bytes(d, q, *b);
        hosts[i + 1..].iter().find(same).map(|(_, c)| (*u, *c))
    })?;
    read_other(&mut other, q, u, to);
    Some([hasty, twice, other])
}
