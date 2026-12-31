//! The recorder over the CPU backend: every call passes through and is kept with its stream, work,
//! waits and ticket.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test target: helpers fail the test loudly"
)]
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_simulated_driver::device::KernelTable;
use coral_cpu_kernels::TARGET;
use device_table::{all, given, open_table};
#[path = "../../plans/tests/support/device_table.rs"]
#[allow(dead_code, reason = "the file is shared: this test uses part of it")]
mod device_table;
mod support;

use coral_premise_checker::mirrors::{evaluate, PremiseRun};
use coral_premise_checker::recording::{span, BackendCall, Ended, Recording, Work};
use support::recorder::{Recorder, RECORD_DIR};
use coral_plan_ir::data::{ContractData, FrameData};
use coral_runtime_plugin::plugin::backend::{
    Backend, Device, DeviceMemory, DeviceStream, DevRange, HostKernel, InvocationFrame, Waits,
};
use coral_runtime_plugin::plugin::fill::FillSlot;
use coral_runtime_plugin::plugin::host::{HostCall, HostRead, HostSide};
use coral_runtime_plugin::plugin::host_sources::{HostAddresses, LiveHostSlice};
use coral_runtime_plugin::plugin::joined::{GpuCommunicators, SealedCommunicators};
use coral_spec::execution::memory::Args;
use coral_runtime_plugin::plugin::open::AtDevice;
use std::sync::{Arc, Mutex};
use vstd::prelude::*;

/// The CPU backend, recorded.
type Rec = Recorder<CpuBackend>;
/// Its two slots.
type Slots = [<Rec as Device>::Slot; 2];

/// One session: a recorded handle on device row 0 with a buffer and two slots of 8 bytes, its
/// recording, the side of its host row 1, and its names. The recorder is there before the arena, so
/// it keeps what the arena asks for.
fn session() -> (
    Rec,
    Arc<Mutex<Recording>>,
    DevRange,
    Slots,
    (HostSide, HostAddresses),
) {
    let Ok(table) = KernelTable::new(Vec::new()) else {
        panic!("an empty table")
    };
    let ranges = CpuRanges {
        host_first: 0x1000,
        host_size: 0x1000,
        dev_first: 0x10000,
        dev_size: 0x1000,
    };
    let opener = CpuOpener {
        number: 0,
        table,
        ranges,
    };
    let mut p = open_table(
        &[Some(TARGET), None],
        vec![AtDevice {
            device_id: 0,
            home: 1,
            opener,
        }],
    )
    .expect("opened");
    let (b, rec) = Recorder::new(p.devs.remove(0));
    let mut comms = SealedCommunicators::none();
    comms.push(GpuCommunicators::new(Vec::new(), Ghost::assume_new()));
    let g = given(
        p.session,
        (vec![b], comms, p.hosts),
        &[(0, 8)],
        &[(0, 1, 8), (0, 1, 8)],
    )
    .expect("given");
    let ([b], [dst], [side]) = (all(g.devs), all(g.buffers), all(g.sides));
    (b, rec, dst, all(g.slots), (side, g.names))
}

fn waits<'t, B: Backend>(device: &'t [&'t B::Ticket]) -> Waits<'t, B> {
    Waits {
        device,
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

/// A host kernel that writes its source into its slot as it is: a slot is filled by a logged host
/// unit alone.
struct Put;

impl<B: Backend> HostKernel<B> for Put {
    type Unit = ();

    fn unit_of(&self, _c: &ContractData, _f: &FrameData) -> Option<()> {
        None
    }

    fn is_contract(&self, _u: &(), _c: &ContractData) -> bool {
        false
    }

    fn bind(&self, _u: &(), _frame: &InvocationFrame) -> Option<(DevRange, DevRange)> {
        None
    }

    fn run(
        &self,
        _b: &B,
        _u: &(),
        from: &LiveHostSlice<'_>,
        _args: Ghost<Args>,
        dst: FillSlot<'_, B>,
    ) {
        dst.fill(from.bytes().to_vec().as_slice());
    }
}

/// `slot` once a host unit of `host`, the slot's own session, wrote `bytes` into it.
fn filled<B: Backend>(
    b: &B,
    host: (&mut HostSide, &mut HostAddresses),
    slot: B::Slot,
    bytes: &[u8],
) -> B::Slot {
    let from = host.1.name(1, bytes, bytes.len() as u64).expect("a name");
    let call = HostCall {
        at: Ghost::assume_new(),
        from,
        args: Ghost::assume_new(),
        dones: Tracked::assume_new(),
    };
    host.0.run_host_unit(b, &Put, &(), call, slot).1
}

/// An upload, then a readback that waits on its ticket, then the host's wait and read: the
/// submissions, their order and the bytes of the host's read are kept.
#[test]
fn an_upload_and_a_readback_are_kept() {
    let (mut b, rec, dst, [slot, back], (mut side, mut names)) = session();
    let slot = filled(&b, (&mut side, &mut names), slot, &[1, 2, 3, 4, 5, 6, 7, 8]);
    rec.lock().expect("the recording").mark(1, 0, 0);
    let Ok(up) = b.upload(
        0,
        Ghost::assume_new(),
        slot,
        &dst,
        &waits::<Recorder<CpuBackend>>(&[]),
    ) else {
        panic!("an upload")
    };
    rec.lock().expect("the recording").mark(1, 1, 0);
    let Ok(read) = b.read_into(
        0,
        Ghost::assume_new(),
        &dst,
        back,
        &waits::<Recorder<CpuBackend>>(&[&up]),
    ) else {
        panic!("a readback")
    };
    assert!(b.host_wait(&read).is_ok());
    let back = b
        .recycle_event(read, Tracked::assume_new())
        .expect("the readback's slot");
    let at = span(&Rec::slot_range(&back));
    let call = HostRead {
        at: Ghost::assume_new(),
        code: Ghost::assume_new(),
        dones: Tracked::assume_new(),
    };
    let Ok((_done, (read, _back))) = side.run_host_read(&b, call, back) else {
        panic!("a read")
    };
    assert_eq!(read.as_slice(), [1, 2, 3, 4, 5, 6, 7, 8]);
    let got = rec.lock().expect("the recording");
    let calls = &got.calls;
    let submits: Vec<_> = calls
        .iter()
        .filter_map(|c| {
            if let BackendCall::Submit(s) = c {
                Some(s)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(submits.len(), 2);
    let (u, r) = (submits[0], submits[1]);
    assert!(matches!(&u.work, Work::Upload { bytes, .. } if bytes == &[1, 2, 3, 4, 5, 6, 7, 8]));
    assert!(
        matches!(calls.last(), Some(BackendCall::HostRead { slot, bytes }) if *slot == at && bytes == read.as_slice())
    );
    assert_eq!((u.ended, r.ended), (Ended::Ok, Ended::Ok));
    assert_eq!(r.waits, vec![u.ticket.expect("a ticket")]);
    assert_eq!((u.at[0].unit, r.at[0].unit), (0, 1));
    assert!(calls.iter().any(
        |c| matches!(c, BackendCall::HostWait { ticket, done: true } if Some(*ticket) == r.ticket)
    ));
    assert!(calls.iter().any(|c| matches!(
        c,
        BackendCall::Alloc {
            len: 8,
            got: Some(_)
        }
    )));
    // The run rebuilt from it meets the mirrored premises (device 0 is the CPU device here; no host
    // row submits).
    let run = PremiseRun::of(&[(0, &got)], vec![]).expect("the run");
    let report = evaluate(&run);
    assert_eq!(report.failed, vec![]);
    println!("{}", report.line());
}

/// The script that starts a recording server knows its binary by the variable that the recorder
/// reads.
#[test]
fn the_start_script_knows_a_recording_build_by_the_recorder_s_variable() {
    // Read when the test runs: no build reads a script.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../hardware/live-server/with-server.sh"
    );
    let script = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert!(
        script.contains(&format!("grep -aqF {RECORD_DIR} \"$bin\"")),
        "with-server.sh looks for another text"
    );
}
