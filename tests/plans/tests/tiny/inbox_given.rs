//! The parts of a record's block, cut for its inboxes (`give_block`), and the check that the
//! record's host units read each part whole (`check_inbox_given`).
use coral_runtime_runner::runner::plan_events::sources::HostSource;
use coral_runtime_runner::runner::record::runs_at::RunAt;
use coral_runtime_runner::runner::record::work_list::WorkList;
use coral_runtime_runner::runner::record::{Doing, EventWork, LogOwner};
use coral_runtime_execution::session::control::inbox_given::{check_inbox_given, give_block};
use coral_runtime_execution::session::homes::opened::AllocationSourceBytes;
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::{DevRange, InvocationFrame};
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use crate::names::names_above;
use vstd::prelude::Ghost;

/// Two parts: 8 bytes to buffer 3 and 4 to buffer 5.
fn parts() -> [InboxPart; 2] {
    [
        InboxPart {
            buffer: BufferIx(3),
            start: 0,
            end: 8,
        },
        InboxPart {
            buffer: BufferIx(5),
            start: 8,
            end: 12,
        },
    ]
}

/// The parts of a block of zeros under names on row 9, and one more name there with 8 bytes.
fn named() -> [LiveHostSlice<'static>; 3] {
    let (_, mut names) = names_above(0).expect("names");
    [8, 4, 8].map(|n| names.name(9, &[0; 8][..n], 8).expect("a value"))
}

/// A host unit that reads `from`, and the buffer it reads.
fn unit(buffer: u64, from: LiveHostSlice<'static>) -> (HostSource, EventWork<'static>) {
    let work = Doing::Host {
        dev: 0,
        unit: 0,
        from,
        dst: DevRange::new(9, 5000, from.at().length()),
    };
    (
        HostSource::Host { buffer },
        EventWork {
            after: Ghost::assume_new(),
            unit: 0,
            local: 0,
            owner: LogOwner::Host(0),
            work,
        },
    )
}

/// The check of `units` in a frame where buffers 3 and 5 lie at the parts' names.
fn check(units: Vec<(HostSource, EventWork<'_>)>) -> Result<(), usize> {
    let [a, b, _] = named();
    let bases = vec![(3, 9, a.at().base_addr()), (5, 9, b.at().base_addr())];
    let (of, ws): (Vec<_>, Vec<_>) = units.into_iter().unzip();
    let mut list = WorkList::new(ws.len());
    ws.into_iter()
        .for_each(|w| list.push(w, Ghost::assume_new()));
    check_inbox_given(
        &of,
        &list,
        &InvocationFrame {
            bases,
            params: vec![],
        },
        &parts(),
        Ghost::assume_new(),
        Ghost::assume_new(),
    )
}

#[test]
fn each_part_is_given_as_its_bytes_of_the_block() {
    let block: Vec<u8> = (0..12).collect();
    let given = give_block(&parts(), &block);
    let bytes = |x: &(u64, AllocationSourceBytes<'_>)| {
        if let AllocationSourceBytes::Inbox(b) = x.1 {
            (x.0, b.to_vec())
        } else {
            panic!("an inbox")
        }
    };
    assert_eq!(
        given.iter().map(bytes).collect::<Vec<_>>(),
        [(3, block[..8].to_vec()), (5, block[8..].to_vec())]
    );
}

#[test]
fn a_unit_for_each_part_passes_in_any_order() {
    let [a, b, _] = named();
    assert_eq!(check(vec![unit(5, b), unit(3, a)]), Ok(()));
}

/// A slice of two launches before the units has no entry: the units are found all the same, each at
/// its own index.
#[test]
fn a_unit_after_a_slice_is_found() {
    let [a, b, _] = named();
    let bases = vec![(3, 9, a.at().base_addr()), (5, 9, b.at().base_addr())];
    let ((from_a, a), (from_b, b)) = (unit(3, a), unit(5, b));
    let mut list = WorkList::new(2);
    let slice = RunAt {
        lo: 0,
        hi: 2,
        dev: 0,
        graph: 0,
        last: true,
    };
    list.skip(&slice, Ghost::assume_new(), Ghost::assume_new());
    [a, b]
        .into_iter()
        .for_each(|w| list.push(w, Ghost::assume_new()));
    let of = [HostSource::Nothing, HostSource::Nothing, from_a, from_b];
    let frame = InvocationFrame {
        bases,
        params: vec![],
    };
    let found = check_inbox_given(
        &of,
        &list,
        &frame,
        &parts(),
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(found, Ok(()));
}

#[test]
fn a_part_no_unit_reads_is_refused() {
    let [a, ..] = named();
    assert_eq!(check(vec![unit(3, a)]), Err(1));
    assert_eq!(check(vec![]), Err(0));
}

#[test]
fn a_part_read_in_pieces_is_refused() {
    let [a, b, _] = named();
    let half = |at| unit(3, a.part(at, 4).expect("a value"));
    assert_eq!(check(vec![half(0), half(4), unit(5, b)]), Err(0));
}

#[test]
fn a_unit_that_reads_beside_the_part_is_refused() {
    let [_, b, beside] = named();
    assert_eq!(check(vec![unit(3, beside), unit(5, b)]), Err(0));
}

#[test]
fn a_unit_that_reads_another_buffer_there_is_refused() {
    // Its range is the part's place, but the plan has it read buffer 4, whose bytes are others.
    let [a, b, _] = named();
    assert_eq!(check(vec![unit(4, a), unit(5, b)]), Err(0));
}
