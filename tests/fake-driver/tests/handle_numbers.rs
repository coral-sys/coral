//! **Every handle of the process has its own number, and a communicator token of another handle is
//! refused** (compiled only with `--cfg coral_fake_driver`, on the recording fake vendor and the
//! fake RCCL). Two pairs of handles opened on two fake devices get four numbers (the backend's open
//! takes them from the process's counter; no caller gives one). A handle given another handle's
//! communicator token, on the same device, refuses `end_comms` by name before anything ends.
//! Control: a handle ends its own communicator.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::sync::Arc;

use coral_backend_gpu::backend::REFUSED_OTHER_DEVICE;
use coral_backend_hip::HipCollectives;
use coral_fake_driver::{fake_collectives, fake_device_beside, says, told};
use coral_runtime_plugin::plugin::backend::{DeviceCollective, FaultKind};
use support::device_table::unsealed;
use support::opened_pair;

mod support;

#[test]
fn handles_have_their_own_numbers_and_another_handles_communicator_is_refused() {
    let coll: Arc<HipCollectives> = Arc::new(fake_collectives().expect("the fake RCCL"));
    let pair = || {
        let id = coll.unique_id().expect("an id");
        let devs = [0, 1].map(|d| fake_device_beside(d, |_| {}).expect("a fake device"));
        opened_pair(devs, (&coll, &id), &[], 2).expect("opened")
    };
    let (x, mut y) = (pair(), pair());
    let mut n: Vec<u64> = x.devs.iter().chain(&y.devs).map(|b| b.number()).collect();
    n.sort_unstable();
    n.dedup();
    assert_eq!(n.len(), 4, "four handles, four numbers");

    let (tx, ty) = (unsealed(x.comms).remove(0), unsealed(y.comms).remove(0));
    let f = y.devs[0]
        .end_comms(tx)
        .expect_err("another handle's communicator, on the same device");
    assert!(
        matches!(f.kind, FaultKind::NotEnqueued) && told(&f) == says(REFUSED_OTHER_DEVICE),
        "{f:?}"
    );
    assert!(
        y.devs[0].end_comms(ty).is_ok(),
        "control: a handle ends its own communicator"
    );
}
