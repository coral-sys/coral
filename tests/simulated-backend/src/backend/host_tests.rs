//! Assumption `run-host-truthful` on the CPU backend: a host unit run through
//! `HostSide::run_host_unit` changes its slot only, leaving its source and every other slot as they
//! were; a host read through `HostSide::run_host_read` returns its slot's bytes and changes
//! nothing. (That `run_host` runs the work once is `run_host_runs_its_work_once`.)
use super::test_open::{open_at, ranges};
use super::test_open::device_table::{all, given};
use super::*;
use coral_plan_ir::data::{ContractData, FrameData};
use coral_runtime_plugin::plugin::backend::{HostKernel, InvocationFrame};
use coral_runtime_plugin::plugin::fill::FillSlot;
use coral_runtime_plugin::plugin::host::{HostCall, HostRead, HostSide};
use coral_runtime_plugin::plugin::host_sources::{HostAddresses, LiveHostSlice};
use coral_runtime_submission::tokens::Done;
use coral_spec::execution::memory::Args;

verus! {

/// No evidence to wait on.
fn no_dones<'a>() -> Tracked<Seq<&'a Done>> {
    Tracked(Seq::tracked_empty())
}

} // verus!
/// One session: a handle on device row 0, the side of its host row 1, its names, and the buffers
/// and slots of the lengths asked for.
pub(super) fn session<const M: usize, const N: usize>(
    buffers: [u64; M],
    slots: [u64; N],
) -> (
    CpuBackend,
    HostSide,
    HostAddresses,
    [DevRange; M],
    [CpuSlot; N],
) {
    let p = open_at(&[Some("cpu"), None], 1, vec![(0, ranges(0))]).expect("opened");
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &buffers.map(|n| (0, n)),
        &slots.map(|n| (0, 1, n)),
    )
    .unwrap();
    let ([b], [side]) = (all(g.devs), all(g.sides));
    (b, side, g.names, all(g.buffers), all(g.slots))
}

/// A host kernel that writes its source reversed into its slot (any kernel's `run` holds only its
/// own slot, to fill it).
struct Reverse;

impl HostKernel<CpuBackend> for Reverse {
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
        _b: &CpuBackend,
        _u: &(),
        from: &LiveHostSlice<'_>,
        _args: Ghost<Args>,
        dst: FillSlot<'_, CpuBackend>,
    ) {
        let v: Vec<u8> = from.bytes().to_vec().into_iter().rev().collect();
        dst.fill(&v);
    }
}

/// The unit that reads `from`, after nothing.
fn call(from: LiveHostSlice<'_>) -> HostCall<'_> {
    HostCall {
        at: Ghost::assume_new(),
        from,
        args: Ghost::assume_new(),
        dones: no_dones(),
    }
}

/// `slot` once a host unit of the handle's own session wrote `bytes` into it: a test too fills a
/// slot by a logged unit alone.
pub(super) fn filled(
    b: &CpuBackend,
    host: (&mut HostSide, &mut HostAddresses),
    slot: CpuSlot,
    bytes: &[u8],
) -> CpuSlot {
    let from: Vec<u8> = bytes.iter().rev().copied().collect();
    let from = host.1.name(1, &from, bytes.len() as u64).unwrap();
    host.0.run_host_unit(b, &Reverse, &(), call(from), slot).1
}

#[test]
fn a_host_unit_changes_its_slot_only() {
    let (b, mut side, mut names, [], [other, dst]) = session([], [4, 4]);
    let other = filled(&b, (&mut side, &mut names), other, &[9, 9, 9, 9]);
    let from = [1u8, 2, 3, 4];
    let named = names.name(1, &from, 4).unwrap();
    let (_done, wrote) = side.run_host_unit(&b, &Reverse, &(), call(named), dst);
    assert_eq!(wrote.bytes, vec![4, 3, 2, 1]);
    assert_eq!(from, [1, 2, 3, 4], "the source changed");
    assert_eq!(other.bytes, vec![9, 9, 9, 9], "another slot changed");
}

#[test]
fn a_host_read_returns_its_slot_and_changes_nothing() {
    let (b, mut side, mut names, [], [slot, other]) = session([], [3, 2]);
    let slot = filled(&b, (&mut side, &mut names), slot, &[5, 6, 7]);
    let other = filled(&b, (&mut side, &mut names), other, &[8, 8]);
    let c = HostRead {
        at: Ghost::assume_new(),
        code: Ghost::assume_new(),
        dones: no_dones(),
    };
    let Ok((_done, (bytes, slot))) = side.run_host_read(&b, c, slot) else {
        panic!("a read")
    };
    assert_eq!(bytes.as_slice(), [5, 6, 7]);
    assert_eq!(slot.bytes, vec![5, 6, 7], "the read slot changed");
    assert_eq!(other.bytes, vec![8, 8], "another slot changed");
}
