//! **What is checked of the plan data when a device opens** (`check_device`): in the deployment's
//! device table the device id is a device of the target that was really opened, its home host is a
//! host, and every copy that the device runs carries the code with which its backend records
//! copies. `RegisteredDevice::of` checks this before it registers the device id, so a plan made for
//! another target, or a host taken for a device, never gets a handle.
use coral_plan_ir::data::{DeploymentData, DeviceKindData};
#[cfg(test)]
use coral_graph_ir::data::{GraphData, PaddingSpecData};
#[cfg(test)]
use coral_plan_ir::data::{DeviceData, PolicyData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, EventData, LaunchData};
use coral_graph_ir::plugin::text::same_text;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, DeviceKind};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

use coral_collections::same::same_bytes;
#[cfg(verus_keep_ghost)]
use super::backend::{copies_carry_on, is_device};

verus! {

/// Why a device was not opened for a deployment, by name; it comes with the device id, or the
/// contract, that is wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceRefusal {
    /// A device id past the end of the device table.
    UnknownDevice,
    /// The device's entry in the table is a host.
    NotADevice,
    /// The device's entry names another target than the device that was opened.
    OtherTarget,
    /// A device id given for a host is a device.
    NotAHost,
    /// A launch of this contract is a copy between devices whose code is not the backend's.
    OtherCopyCode,
}

/// Device id `device_id` of the table is a host, or why it is not.
fn check_host(d: &DeploymentData, device_id: u64) -> (r: Result<(), (DeviceRefusal, u64)>)
    ensures
        r is Ok ==> is_host(d.den().devices, DeviceId(device_id as nat)),
{
    if device_id >= d.devices.len() as u64 {
        return Err((DeviceRefusal::UnknownDevice, device_id));
    }
    match &d.devices[device_id as usize].kind {
        DeviceKindData::Host => Ok(()),
        DeviceKindData::Device { .. } => Err((DeviceRefusal::NotAHost, device_id)),
    }
}

/// Launch `x` is no copy between devices, or it carries `copy`.
// verus-lint: allow(bytes): the copy's code is the core's Launch.digest, a Seq<u8>
spec fn carries(x: LaunchData, device_id: u64, copy: Seq<u8>) -> bool {
    x.peer is Some && x.device == device_id ==> x.digest@ == copy
}

/// Every launch of event `e` with a peer carries `copy`.
// verus-lint: allow(bytes): the copy's code is the core's Launch.digest, a Seq<u8>
spec fn event_carries(e: EventData, device_id: u64, copy: Seq<u8>) -> bool {
    forall|l: int|
        0 <= l < e.launches@.len() ==> carries(#[trigger] e.launches@[l], device_id, copy)
}

/// Every launch of contract `k` with a peer carries `copy`.
// verus-lint: allow(bytes): the copy's code is the core's Launch.digest, a Seq<u8>
spec fn contract_carries(k: ContractData, device_id: u64, copy: Seq<u8>) -> bool {
    forall|j: int|
        0 <= j < k.events@.len() ==> event_carries(#[trigger] k.events@[j], device_id, copy)
}

/// The check over the data is the statement about the deployment.
proof fn lemma_copies_carry(d: DeploymentData, device_id: u64, copy: Seq<u8>)
    requires
        forall|c: int|
            0 <= c < d.contracts@.len() ==> contract_carries(
                #[trigger] d.contracts@[c],
                device_id,
                copy,
            ),
    ensures
        copies_carry_on(d.den(), DeviceId(device_id as nat), copy),
{
    reveal(copies_carry_on);
    let dd = d.den();
    assert forall|c: coral_spec::execution::kernel_contract::ContractId, j: int, l: int|
        #![trigger dd.contracts[c].events[j].launches[l]]
        dd.contracts.contains_key(c) && 0 <= j < dd.contracts[c].events.len() && 0 <= l
            < dd.contracts[c].events[j].launches.len()
            && dd.contracts[c].events[j].launches[l].peer is Some
            && dd.contracts[c].events[j].launches[l].device == DeviceId(
            device_id as nat,
        ) implies dd.contracts[c].events[j].launches[l].digest == copy by {
        let k = d.contracts@[c.0 as int];
        reveal(ContractData::den);
        assert(dd.contracts[c] == k.den());
        assert(dd.contracts[c].events[j] == k.events@[j].den());
        lemma_event_den(k.events@[j]);
        lemma_launch_den(k.events@[j].launches@[l]);
        assert(event_carries(k.events@[j], device_id, copy));
        assert(carries(k.events@[j].launches@[l], device_id, copy));
    }
}

/// The first contract of `d` with a copy between devices whose code is not `copy`, if there is one.
fn other_copy_code(d: &DeploymentData, device_id: u64, copy: &[u8]) -> (r: Option<u64>)
    ensures
        r is None ==> copies_carry_on(d.den(), DeviceId(device_id as nat), copy@),
{
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            forall|i: int|
                0 <= i < c ==> contract_carries(#[trigger] d.contracts@[i], device_id, copy@),
        decreases d.contracts@.len() - c,
    {
        let k = &d.contracts[c];
        let mut j: usize = 0;
        while j < k.events.len()
            invariant
                j <= k.events@.len(),
                forall|i: int|
                    0 <= i < j ==> event_carries(#[trigger] k.events@[i], device_id, copy@),
            decreases k.events@.len() - j,
        {
            let e = &k.events[j];
            let mut l: usize = 0;
            while l < e.launches.len()
                invariant
                    l <= e.launches@.len(),
                    forall|i: int|
                        0 <= i < l ==> carries(#[trigger] e.launches@[i], device_id, copy@),
                decreases e.launches@.len() - l,
            {
                if e.launches[l].peer.is_some() && e.launches[l].device == device_id && !same_bytes(
                    e.launches[l].digest.as_slice(),
                    copy,
                ) {
                    return Some(c as u64);
                }
                l += 1;
            }
            j += 1;
        }
        c += 1;
    }
    proof {
        lemma_copies_carry(*d, device_id, copy@);
    }
    None
}

/// Whether a device of target `target` may be opened as device id `device_id` of `d`, its home host
/// `home`, its copies recorded with code `copy`: refused by name with the wrong device id, or the
/// contract of the wrong copy.
// verus-lint: allow(bytes): the copy's code is the core's Launch.digest, a Seq<u8>
pub(super) fn check_device(
    d: &DeploymentData,
    target: &str,
    device_id: u64,
    home: u64,
    copy: &[u8],
) -> (r: Result<(), (DeviceRefusal, u64)>)
    ensures
        r is Ok ==> is_device(d.den(), DeviceId(device_id as nat)),
        r is Ok ==> d.den().devices[device_id as int].kind == (DeviceKind::Device {
            backend: target@,
        }),
        r is Ok ==> is_host(d.den().devices, DeviceId(home as nat)),
        r is Ok ==> copies_carry_on(d.den(), DeviceId(device_id as nat), copy@),
{
    if device_id >= d.devices.len() as u64 {
        return Err((DeviceRefusal::UnknownDevice, device_id));
    }
    match &d.devices[device_id as usize].kind {
        DeviceKindData::Host => return Err((DeviceRefusal::NotADevice, device_id)),
        DeviceKindData::Device { backend } => {
            if !same_text(backend.as_str(), target) {
                return Err((DeviceRefusal::OtherTarget, device_id));
            }
        },
    }
    check_host(d, home)?;
    if let Some(c) = other_copy_code(d, device_id, copy) {
        return Err((DeviceRefusal::OtherCopyCode, c));
    }
    Ok(())
}

} // verus!
#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use coral_plan_ir::data::{AffineData, ContractData, EventData, LaunchData, LinearData};

    /// **A deployment of a device table alone**: device id `i` is a host for `None`, else a device
    /// of the target it names, all on one node, and there is no graph, contract or plan.
    pub fn device_table(kinds: &[Option<&str>]) -> DeploymentData {
        let device = |(i, r): (usize, &Option<&str>)| DeviceData {
            node: 0,
            kind: r.map_or(DeviceKindData::Host, |b| DeviceKindData::Device {
                backend: b.to_string(),
            }),
            // Among the device ids before it, those of its own kind and target.
            ordinal: kinds[..i].iter().filter(|x| *x == r).count() as u64,
        };
        DeploymentData {
            policy: PolicyData {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices: kinds.iter().enumerate().map(device).collect(),
            reference_graph: GraphData {
                nodes: vec![],
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                padding: PaddingSpecData {
                    pad: None,
                    padded: vec![],
                },
            },
            cert: vec![],
            contracts: vec![],
            plans: vec![],
        }
    }

    const COPY: [u8; 32] = [7; 32];

    /// Hosts at device ids 0 and 2, a device of target `t:a` at device id 1.
    fn table() -> DeploymentData {
        device_table(&[None, Some("t:a"), None])
    }

    fn check(
        d: &DeploymentData,
        target: &str,
        dev: u64,
        host: u64,
    ) -> Result<(), (DeviceRefusal, u64)> {
        check_device(d, target, dev, host, &COPY)
    }

    #[test]
    fn a_table_that_does_not_name_the_device_is_refused_by_the_name_of_what_is_wrong() {
        use DeviceRefusal::{UnknownDevice, NotADevice, NotAHost, OtherTarget};
        let d = table();
        assert_eq!(check(&d, "t:a", 1, 0), Ok(()), "control");
        assert_eq!(check(&d, "t:b", 1, 0), Err((OtherTarget, 1)));
        assert_eq!(check(&d, "t:a", 0, 2), Err((NotADevice, 0)));
        assert_eq!(check(&d, "t:a", 1, 1), Err((NotAHost, 1)));
        assert_eq!(check(&d, "t:a", 3, 0), Err((UnknownDevice, 3)));
        assert_eq!(check(&d, "t:a", 1, 3), Err((UnknownDevice, 3)));
    }

    /// A contract of one event of the launches `launches`.
    pub fn contract_of(launches: Vec<LaunchData>) -> ContractData {
        let items = AffineData {
            linear: LinearData {
                constant: 1,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        };
        let event = EventData {
            launches,
            preds: vec![],
            reads: vec![],
            writes: vec![],
            int_pre: vec![],
            int_post: vec![],
        };
        ContractData {
            events: vec![event],
            items,
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }
    }

    /// A contract of one launch of code `digest`, a copy when it has a peer.
    fn contract(device: u64, peer: Option<u64>, digest: [u8; 32]) -> ContractData {
        let launch = super::super::joined::tests::launch(device, 0, None);
        contract_of(vec![LaunchData {
            digest: digest.to_vec(),
            peer,
            ..launch
        }])
    }

    /// Two kinds of backend, each with its own copy code, are one deployment; a wrong code is
    /// refused at its own device id only.
    #[test]
    fn each_device_has_its_own_copy_code() {
        let mut d = device_table(&[None, Some("t:a"), Some("t:b")]);
        d.contracts = vec![
            contract(1, None, [1; 32]),
            contract(1, Some(0), COPY),
            contract(2, Some(0), [8; 32]),
        ];
        assert_eq!(check_device(&d, "t:a", 1, 0, &COPY), Ok(()));
        assert_eq!(check_device(&d, "t:b", 2, 0, &[8; 32]), Ok(()));
        assert_eq!(
            check_device(&d, "t:b", 2, 0, &COPY),
            Err((DeviceRefusal::OtherCopyCode, 2))
        );
        assert_eq!(
            check_device(&d, "t:a", 1, 0, &[8; 32]),
            Err((DeviceRefusal::OtherCopyCode, 1))
        );
    }
}
