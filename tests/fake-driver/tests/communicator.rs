//! **A collective runs only on the communicator its launch names, as the rank its launch names**,
//! through the backend's own `pack` and `collective` (compiled only with `--cfg coral_fake_driver`,
//! on two recording fake devices and the fake RCCL). Each device joins communicator 0, device 0 at
//! rank 0 and device 1 at rank 1. An all-reduce with one half for each packs on both, and
//! submitting it makes one RCCL call a device. Controls, each refused by name at pack, not in
//! flight, with no vendor call and no op that could be submitted or logged: communicator 1, no
//! communicator, the plan's ranks the other way round, one rank twice, and a half missing. A device
//! joins no group of another size than the library was prepared for. Then what no one handle can
//! see, refused by startup before any rank joins: two groups, a rank twice and a missing rank.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use std::sync::Arc;

use coral_backend_gpu::backend::comms::{
    JOINED_COMM, REFUSED_COLLECTIVE_NO_COMM, REFUSED_COMM_NOT_JOINED, REFUSED_NOT_ONE_A_RANK,
    REFUSED_OTHER_RANK,
};
use coral_backend_hip::{HipBackend, HipGroupJoinRequest};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::backend::refused_at;
use coral_backend_gpu::device::comm::RankOf;
use coral_backend_gpu::table::coll_digest;
use coral_fake_driver::{fake_collectives, fake_device_beside, told};
use coral_driver_ffi::VendorError;
use coral_ffi_fakes::rccl as fake;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::{
    DeviceStream, DeviceCollective, FaultKind, PackIn, InvocationFrame, Waits,
};
use coral_runtime_plugin::plugin::joined::{CommsRefusal, GroupRefusal, JoinedCommunicators};
use coral_runtime_plugin::plugin::open::DevicesRefused;
use vstd::prelude::{Ghost, Tracked};
use support::device_table::given;
use support::{opened, opened_alone, opened_pair, ready};

mod support;

/// RCCL's code for a bf16.
const BF16: i32 = 9;

fn constant(n: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: n,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// The all-reduce of `digest`, one half a device: rank `ranks[d]` on device `d`, on communicator
/// `comm`.
fn sum(digest: [u8; 32], ranks: [u64; 2], comm: Option<u64>) -> [LaunchData; 2] {
    [0, 1].map(|device| LaunchData {
        kernel: 0,
        rank: ranks[usize::from(device == 1)],
        device,
        digest: digest.to_vec(),
        grid: vec![constant(1); 3],
        block: vec![constant(1); 3],
        peer: None,
        args: vec![
            ArgData::Ptr {
                buffer: BufferIx(device),
                offset: constant(0),
            },
            ArgData::Scalar {
                value: constant(256),
                width: 8,
            },
        ],
        comm,
    })
}

/// The tests share the recorder's call list, so they run as one.
#[test]
fn a_collective_runs_only_on_the_communicator_and_as_the_rank_its_launch_names() {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("a digest");
    let id = c.unique_id().expect("an id");
    let gpu = |d| fake_device_beside(d, |_| {}).expect("a fake device");
    let alone = opened_alone(gpu(0), 0, 1).expect("opened");
    assert!(
        alone.joined_at() == JoinedCommunicators::none(),
        "it asked for no group"
    );
    drop(alone);
    // The library carries the list that the process's variables hold, which is the served one.
    let served = coral_device_mi210::pins::MI210
        .bands
        .expect("the pins name a band table");
    assert_eq!(
        Some(c.settings().clone()),
        coral_device_mi210::pins::TABLES
            .iter()
            .find(|table| table.bands == served)
            .and_then(|table| coral_backend_hip::rccl::settings(2, table))
    );
    assert!(c
        .settings()
        .env
        .iter()
        .filter(|(n, _)| n != "NCCL_TUNER_PLUGIN")
        .all(|(n, v)| std::env::var(n).ok() == *v));
    // The group was prepared for two ranks: no device joins as one of another size, or as a rank
    // outside it.
    let mut dev = gpu(0);
    for (rank, nranks) in [(0, 3), (0, 1), (2, 2)] {
        take_calls();
        let refused = dev.join_comm(&c, &id, RankOf { rank, nranks }).err();
        assert_eq!(
            refused,
            Some(VendorError::INVALID_VALUE),
            "rank {rank} of {nranks}"
        );
        assert_eq!(
            take_calls().len(),
            0,
            "rank {rank} of {nranks}: a vendor call"
        );
    }
    drop(dev);
    let p = opened_pair([gpu(0), gpu(1)], (&c, &id), &[(0, BF16)], 2).expect("opened");
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 512), (1, 512)],
        &[],
    )
    .expect("given");
    let (mut b, buffers) = (g.devs, g.buffers);
    for (rank, b) in (0..).zip(&b) {
        let joins = b.joined_at();
        let told = joins.get(JOINED_COMM).expect("joined");
        assert_eq!(
            (told.comm, told.group.as_slice(), told.rank, told.world),
            (JOINED_COMM, &id[..], rank, 2)
        );
    }
    let bases = [0, 1].map(|d| (d as u64, d as u64, buffers[d].base_addr()));
    let frame = InvocationFrame {
        bases: bases.to_vec(),
        params: vec![],
    };
    let none = || Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    let refused = |b: &mut HipBackend, launches: &[LaunchData], kind: i32, at: usize| {
        take_calls();
        let f = b
            .pack(&PackIn {
                launches,
                frame: &frame,
            })
            .err()
            .unwrap_or_else(|| panic!("packed: {kind}"));
        assert!(
            matches!(f.kind, FaultKind::NotEnqueued) && told(&f) == told(&refused_at(kind, at)),
            "{kind}: {f:?}"
        );
        assert_eq!(take_calls().len(), 0, "{kind}: a vendor call");
    };
    refused(
        &mut b[0],
        &sum(digest, [0, 1], Some(JOINED_COMM + 1)),
        REFUSED_COMM_NOT_JOINED,
        0,
    );
    refused(
        &mut b[0],
        &sum(digest, [0, 1], None),
        REFUSED_COLLECTIVE_NO_COMM,
        0,
    );
    // The plan has the ranks the other way round than the devices joined: each device refuses its
    // own half.
    refused(
        &mut b[0],
        &sum(digest, [1, 0], Some(JOINED_COMM)),
        REFUSED_OTHER_RANK,
        0,
    );
    refused(
        &mut b[1],
        &sum(digest, [1, 0], Some(JOINED_COMM)),
        REFUSED_OTHER_RANK,
        1,
    );
    refused(
        &mut b[0],
        &sum(digest, [0, 0], Some(JOINED_COMM)),
        REFUSED_NOT_ONE_A_RANK,
        0,
    );
    refused(
        &mut b[0],
        &sum(digest, [0, 1], Some(JOINED_COMM))[..1],
        REFUSED_NOT_ONE_A_RANK,
        0,
    );
    // Control: the ranks as joined. Both devices pack and run their half.
    take_calls();
    for b in &mut b {
        let launches = sum(digest, [0, 1], Some(JOINED_COMM));
        let p = b
            .pack(&PackIn {
                launches: &launches,
                frame: &frame,
            })
            .expect("control: its own rank's half");
        assert!(
            b.launch(0, Ghost::assume_new(), &p, &none(), false).is_ok(),
            "control: it runs"
        );
    }
    let made = take_calls();
    assert_eq!(
        made.iter().filter(|c| matches!(c, Call::Coll(_))).count(),
        2,
        "control: one RCCL call a device"
    );
    assert_eq!(fake::mismatches(&made), Vec::<String>::new());

    // What no one handle can see: whether the devices ask for one group. Refused before any join:
    // no call is made for one.
    let other = c.unique_id().expect("another id");
    assert_ne!(other, id);
    let ask = |rank, id: &[u8]| {
        let ask = HipGroupJoinRequest {
            library: Arc::clone(&c),
            id: id.to_vec(),
            at: RankOf { rank, nranks: 2 },
            loads: vec![],
        };
        (u64::from(rank), ready(gpu(i32::from(rank > 0)), Some(ask)))
    };
    let refused = Some(DevicesRefused::Group {
        why: GroupRefusal::Comms {
            why: CommsRefusal::NotWhole { comm: JOINED_COMM },
        },
    });
    assert_eq!(
        opened(vec![ask(0, &id), ask(1, &other)], 2, 3).err(),
        refused,
        "two groups"
    );
    let twice = vec![ask(0, &id), (1, ask(0, &id).1)];
    assert_eq!(opened(twice, 2, 3).err(), refused, "rank 0 twice");
    assert_eq!(
        opened(vec![ask(0, &id)], 2, 3).err(),
        refused,
        "one device of two"
    );
}
