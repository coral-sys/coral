//! The one opener of this crate's tests: a certified device table (`device_table`), opened the way
//! a session opens.
use super::*;
use device_table::open_table;
use coral_runtime_plugin::plugin::joined::{
    CommsRefusal, GpuCommunicators, GroupRefusal, Joined, JoinedCommunicators,
};
use coral_runtime_plugin::plugin::open::{
    AtDevice, DevicesRefused, JoinAnswer, OpenedParts, DeviceOpenRefused,
};
use coral_simulated_driver::device::KernelTable;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

#[path = "../../../plans/tests/support/device_table.rs"]
#[allow(dead_code, reason = "the file is shared: this crate uses part of it")]
pub(super) mod device_table;

/// A span of 4096 bytes for the slots and one for the memory, the `i`-th pair.
pub(super) fn ranges(i: u64) -> CpuRanges {
    CpuRanges {
        host_first: 0x1000 * (i + 1),
        host_size: 0x1000,
        dev_first: 0x10000 * (i + 1),
        dev_size: 0x1000,
    }
}

type Opened = Result<OpenedParts<CpuBackend>, DevicesRefused>;

/// Opens the CPU devices at rows `at`, home row `home`, for the table `rows`.
pub(super) fn open_at(rows: &[Option<&str>], home: u64, at: Vec<(u64, CpuRanges)>) -> Opened {
    open_with(rows, home, at, |_, opener| opener)
}

/// The same, each opener wrapped by `wrap`, which also gets its place.
fn open_with<O>(
    rows: &[Option<&str>],
    home: u64,
    at: Vec<(u64, CpuRanges)>,
    wrap: impl Fn(usize, CpuOpener) -> O,
) -> Opened
where
    O: BackendOpener<B = CpuBackend> + Send + 'static,
    O::Join: Send,
{
    let one = |(i, (row, ranges)): (usize, (u64, CpuRanges))| AtDevice {
        device_id: row,
        home,
        opener: wrap(
            i,
            CpuOpener {
                number: i as u64,
                table: KernelTable::new(Vec::new()).expect("no kernel"),
                ranges,
            },
        ),
    };
    open_table(rows, at.into_iter().enumerate().map(one).collect())
}

/// One CPU at row 0, with hosts at rows 1 (its home) and 2.
pub(super) fn open_one(r: CpuRanges) -> CpuBackend {
    open_at(&[Some("cpu"), None, None], 1, vec![(0, r)])
        .expect("opened")
        .devs
        .remove(0)
}

/// The CPU at row `row`, not row 1, which is its home, with the handle number `number`, in a
/// session of its own.
pub(super) fn open_numbered(number: u64, row: u64, ranges: CpuRanges) -> CpuBackend {
    let rows: Vec<Option<&str>> = (0..=row.max(1))
        .map(|r| (r == row).then_some("cpu"))
        .collect();
    let opener = CpuOpener {
        number,
        table: KernelTable::new(Vec::new()).expect("no kernel"),
        ranges,
    };
    open_table(
        &rows,
        vec![AtDevice {
            device_id: row,
            home: 1,
            opener,
        }],
    )
    .expect("opened")
    .devs
    .remove(0)
}

/// Two CPUs at rows 0 and 2, their home at row 1, with the buffers and slots asked for.
pub(super) fn open_two(
    buffers: &[(usize, u64)],
    slots: &[(usize, u64, u64)],
) -> device_table::FrozenSession<CpuBackend> {
    let p = open_at(
        &[Some("cpu"), None, Some("cpu")],
        1,
        vec![(0, ranges(0)), (2, ranges(1))],
    )
    .expect("opened");
    device_table::given(p.session, (p.devs, p.comms, p.hosts), buffers, slots).expect("given")
}

/// Device initialization refuses each of these cases by name: a group that is not opened whole, a
/// row of the wrong kind or target, and ranges past the end.
#[test]
fn a_device_initialization_is_refused_by_name() {
    use coral_runtime_plugin::plugin::joined::GroupRefusal::{NotOpened, OpenedTwice};
    use coral_runtime_plugin::plugin::open_check::DeviceRefusal::{NotADevice, NotAHost, OtherTarget};
    let two = [Some("cpu"), None, Some("cpu")];
    let refused = |rows: &[Option<&str>], home, at: &[u64]| {
        open_at(
            rows,
            home,
            at.iter()
                .enumerate()
                .map(|(i, r)| (*r, ranges(i as u64)))
                .collect(),
        )
        .err()
    };
    assert_eq!(
        refused(&two, 1, &[0, 2]),
        None,
        "control: two devices that ask for no group open"
    );
    assert_eq!(refused(&two, 1, &[2, 0]), None, "control: another order");
    assert_eq!(
        refused(&two, 1, &[0]),
        Some(DevicesRefused::Group {
            why: NotOpened { device_id: 2 }
        })
    );
    assert_eq!(
        refused(&two, 1, &[0, 2, 0]),
        Some(DevicesRefused::Group {
            why: OpenedTwice {
                first: 0,
                second: 2
            }
        })
    );
    assert_eq!(
        refused(&two, 1, &[0, 2, 1]),
        Some(DevicesRefused::Device {
            why: NotADevice,
            at: 1
        })
    );
    assert_eq!(
        refused(&two, 2, &[0, 2]),
        Some(DevicesRefused::Device {
            why: NotAHost,
            at: 2
        })
    );
    let other = [Some("cpu"), None, Some("hip:gfx90a")];
    assert_eq!(
        refused(&other, 1, &[0, 2]),
        Some(DevicesRefused::Device {
            why: OtherTarget,
            at: 2
        })
    );
    let past = CpuRanges {
        host_first: u64::MAX,
        ..ranges(0)
    };
    let vendor = Some(DevicesRefused::Vendor {
        at: 0,
        code: RANGES_PAST_END,
    });
    assert_eq!(
        open_at(&[Some("cpu"), None], 1, vec![(0, past)]).err(),
        vendor
    );
}

/// A rank of a group whose join waits for both ranks, as a vendor's does. `loads`: whether its
/// files load.
struct Rank {
    cpu: CpuOpener,
    ask: Joined,
    loads: bool,
    group: Arc<Barrier>,
    joins: Arc<AtomicUsize>,
}

impl BackendOpener for Rank {
    type B = CpuBackend;
    type Join = (Arc<Barrier>, Arc<AtomicUsize>);

    fn target(&self) -> String {
        self.cpu.target()
    }

    fn asks(&self) -> JoinedCommunicators {
        JoinedCommunicators::one(self.ask.copy())
    }

    fn close(self) -> Result<(), Fault> {
        self.cpu.close()
    }

    fn open(
        self,
        registered: RegisteredDevice<CpuBackend>,
    ) -> Result<(CpuBackend, Self::Join), DeviceOpenRefused> {
        if !self.loads {
            return Err(DeviceOpenRefused {
                code: -7,
                file: None,
                held: None,
            });
        }
        Ok((self.cpu.open(registered)?.0, (self.group, self.joins)))
    }

    fn join(b: CpuBackend, (group, joins): Self::Join) -> JoinAnswer<CpuBackend> {
        joins.fetch_add(1, Ordering::SeqCst);
        group.wait();
        Ok((b, GpuCommunicators::new(vec![CpuComm], Ghost::assume_new())))
    }
}

/// **No rank waits at a join for one that will not come**: a rank whose files do not load, or ranks
/// that ask for another group's size, are refused before any join starts. (A join that started
/// would wait for ever here.)
#[test]
fn no_rank_joins_before_every_rank_is_ready() {
    let open = |world: u64, second_loads: bool| {
        let (group, joins) = (Arc::new(Barrier::new(2)), Arc::new(AtomicUsize::new(0)));
        let rank = |i: usize, cpu: CpuOpener| Rank {
            cpu,
            ask: Joined {
                comm: 0,
                group: vec![7; 16],
                rank: i as u64,
                world,
            },
            loads: i == 0 || second_loads,
            group: Arc::clone(&group),
            joins: Arc::clone(&joins),
        };
        let at = vec![(0, ranges(0)), (2, ranges(1))];
        let r = open_with(&[Some("cpu"), None, Some("cpu")], 1, at, rank);
        (r.err(), joins.load(Ordering::SeqCst))
    };
    assert_eq!(open(2, true), (None, 2), "control: both ranks join");
    assert_eq!(
        open(2, false),
        (Some(DevicesRefused::Vendor { at: 1, code: -7 }), 0),
        "rank 1's files do not load"
    );
    assert_eq!(
        open(3, true),
        (
            Some(DevicesRefused::Group {
                why: GroupRefusal::Comms {
                    why: CommsRefusal::NotWhole { comm: 0 }
                }
            }),
            0
        ),
        "a group of three"
    );
}
