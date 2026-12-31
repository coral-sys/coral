//! The fake GPUs of a test, opened the way a session opens its devices.
#![allow(dead_code, reason = "each test uses part of it")]
use coral_backend_hip::{HipBackend, HipCollectives, HipGpu, HipGroupJoinRequest, HipOpener};
use coral_backend_gpu::backend::vendor::one_session;
use coral_backend_gpu::device::comm::RankOf;
use coral_fake_driver::FAKE_TARGET;
use coral_runtime_plugin::plugin::open::{AtDevice, DevicesRefused, OpenedParts};
use device_table::{devices_at, given, open_table, FrozenSession};
use coral_runtime_plugin::plugin::arena::ArenaRefusedAndClosed;
use std::sync::Arc;
use vstd::prelude::Ghost;

pub mod device_table;

/// `dev` ready to open, with no kernel and no pick, asking for the group `group`.
pub fn ready(dev: HipGpu, group: Option<HipGroupJoinRequest>) -> HipOpener {
    HipOpener::new(dev, vec![], vec![], group, Ghost::assume_new())
}

/// **The GPUs `gpus`, each at its row, opened as a session opens them**
/// (`device_table::open_table`), for a table of `rows` rows whose other rows are hosts, `home` the
/// home of each.
pub fn opened(
    gpus: Vec<(u64, HipOpener)>,
    home: u64,
    rows: u64,
) -> Result<OpenedParts<HipBackend>, DevicesRefused> {
    let at: Vec<u64> = gpus.iter().map(|g| g.0).collect();
    let placed = gpus
        .into_iter()
        .map(|(row, opener)| AtDevice {
            device_id: row,
            home,
            opener,
        })
        .collect();
    open_table(&devices_at(FAKE_TARGET, &at, rows), placed)
}

/// GPU `dev` alone, at row `row` of a table whose last row is its home `home`.
pub fn opened_alone(dev: HipGpu, row: u64, home: u64) -> Result<HipBackend, String> {
    let mut p =
        opened(vec![(row, ready(dev, None))], home, home + 1).map_err(|why| format!("{why:?}"))?;
    Ok(p.devs.remove(0))
}

/// GPU `dev` alone, as [`opened_alone`] opens it, with device buffers and slots on its home row of
/// the lengths asked for.
#[allow(
    clippy::expect_used,
    reason = "a test helper: a device that does not open fails the test"
)]
pub fn given_alone(
    dev: HipGpu,
    (row, home): (u64, u64),
    buffers: &[u64],
    slots: &[u64],
) -> Result<FrozenSession<HipBackend>, ArenaRefusedAndClosed> {
    let p = opened(vec![(row, ready(dev, None))], home, home + 1).expect("opened");
    let buffers: Vec<_> = buffers.iter().map(|&n| (0, n)).collect();
    let slots: Vec<_> = slots.iter().map(|&n| (0, home, n)).collect();
    given(p.session, (p.devs, p.comms, p.hosts), &buffers, &slots)
}

/// **Two GPUs at rows 0 and 1, joined as ranks 0 and 1 to the group of `id`**, with the collectives
/// `loads`; their home is the last row, `home`.
pub fn opened_pair(
    devs: [HipGpu; 2],
    group: (&Arc<HipCollectives>, &[u8]),
    loads: &[(u8, i32)],
    home: u64,
) -> Result<OpenedParts<HipBackend>, DevicesRefused> {
    opened_group(devs, group, loads, home)
}

/// [`opened_pair`] for `N` GPUs, at rows 0 up to `N`.
pub fn opened_group<const N: usize>(
    devs: [HipGpu; N],
    (library, id): (&Arc<HipCollectives>, &[u8]),
    loads: &[(u8, i32)],
    home: u64,
) -> Result<OpenedParts<HipBackend>, DevicesRefused> {
    let ask = |rank| HipGroupJoinRequest {
        library: Arc::clone(library),
        id: id.to_vec(),
        at: RankOf {
            rank,
            nranks: library.world(),
        },
        loads: loads.to_vec(),
    };
    // One watch over all of them, as a target's startup makes it.
    let (devs, watched) = one_session(devs.into(), 60);
    assert!(watched.is_ok(), "the session has its watch");
    let gpus = (0..)
        .zip(devs)
        .map(|(rank, dev)| (u64::from(rank), ready(dev, Some(ask(rank)))))
        .collect();
    opened(gpus, home, home + 1)
}
