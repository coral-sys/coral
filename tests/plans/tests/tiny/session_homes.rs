//! Two plans over one list of homes: they share the table's home, each has an inbox and memory of
//! its own, and a record of either gets its addresses from the list as it is then.
use coral_runtime_execution::session::homes::opened::{
    AllocationSourceBytes, AllocationRangesRefusal, SessionAllocations,
};
use coral_runtime_execution::session::homes::{FrameFault, AllocationRangeKind, AllocationRange};
use coral_runtime_execution::session::homes::kept::Ragged;
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::data::{
    AllocData, BufferData, DeploymentData, DeviceData, DeviceKindData, FrameData, LinearData,
    PlanData, PolicyData, VarData,
};
use coral_plan_ir::ids::ParamIx;
use coral_runtime_plugin::plugin::checkpoint::{
    file::CheckpointFile, CheckpointFormat, FormatError, TensorEntry,
};
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use crate::names::names_above;
use vstd::prelude::Ghost;

/// `c` bytes, and `k` more for each of parameter 0.
fn tile(c: i64, k: i64) -> LinearData {
    let terms = if k == 0 {
        vec![]
    } else {
        vec![(k, VarData::Param(ParamIx(0)))]
    };
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

/// A plan whose parameter has the range `rows`: the table, 100 bytes on device 1; its inbox, 64
/// bytes on the host's row 0; and an allocation on device 1 of 32 bytes and then 16 bytes a row.
/// Each of the four is a buffer of its own.
fn plan(rows: (i64, i64)) -> PlanData {
    let on = |device, tiles| AllocData { device, tiles };
    let buffer = |alloc, first| BufferData {
        alloc,
        first,
        count: 1,
    };
    PlanData {
        units: vec![],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![rows],
            allocs: vec![
                on(1, vec![tile(100, 0)]),
                on(0, vec![tile(64, 0)]),
                on(1, vec![tile(32, 0), tile(0, 16)]),
            ],
            buffers: vec![buffer(0, 0), buffer(1, 0), buffer(2, 0), buffer(2, 1)],
        },
        captured: None,
        hints: vec![],
    }
}

/// Plan 0 has always 4 rows, plan 1 always 8.
fn deployment() -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
                ordinal: 0,
            },
            DeviceData {
                node: 0,
                kind: DeviceKindData::Device {
                    backend: "cpu:test".into(),
                },
                ordinal: 0,
            },
        ],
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
        plans: vec![plan((4, 4)), plan((8, 8))],
    }
}

fn home(device: u64, first: u64, size: u64) -> AllocationRange {
    AllocationRange {
        device,
        first,
        size,
        kind: AllocationRangeKind::Memory,
    }
}

/// An inbox of 64 bytes on the host's row 0.
fn inbox(first: u64) -> AllocationRange {
    AllocationRange {
        kind: AllocationRangeKind::Inbox,
        ..home(0, first, 64)
    }
}

/// The table's home, the two inboxes, the plans' own, and a slot, whose last byte is 20,009.
fn list() -> Vec<AllocationRange> {
    vec![
        home(1, 0, 100),
        inbox(1000),
        inbox(1064),
        home(1, 4096, 96),
        home(1, 8192, 160),
        home(0, 20_000, 10),
    ]
}

fn rows(of: &[&[usize]]) -> Ragged<usize> {
    Ragged::from_rows(of)
}

fn open(
    list: Vec<AllocationRange>,
    of: &[&[usize]],
) -> Result<(SessionAllocations, HostAddresses), AllocationRangesRefusal> {
    open_of(&deployment(), list, of)
}

/// The homes `list` of `d`, with names above every one of them.
fn open_of(
    d: &DeploymentData,
    list: Vec<AllocationRange>,
    of: &[&[usize]],
) -> Result<(SessionAllocations, HostAddresses), AllocationRangesRefusal> {
    let end = list
        .iter()
        .map(|h| h.first.saturating_add(h.size))
        .max()
        .unwrap_or(0);
    let (_, names) = names_above(end).ok_or(AllocationRangesRefusal::NoNames)?;
    let h = SessionAllocations::open(d, list, rows(of), &names, 1)?;
    Ok((h, names))
}

const PLAN_HOMES: [&[usize]; 2] = [&[0, 1, 3], &[0, 2, 4]];

/// The buffers' first addresses in a record of plan `p`.
fn starts(h: &SessionAllocations, p: usize, n: i64) -> Result<Vec<u64>, FrameFault> {
    h.frame(&deployment(), p, &[n])
        .map(|x| x.bases.iter().map(|b| b.2).collect())
}

#[test]
fn a_record_of_either_plan_lies_in_its_homes() {
    let (h, _) = open(list(), &PLAN_HOMES).expect("homes");
    assert_eq!(starts(&h, 0, 4), Ok(vec![0, 1000, 4096, 4128]));
    assert_eq!(starts(&h, 1, 8), Ok(vec![0, 1064, 8192, 8224]));
    assert_eq!(
        (starts(&h, 0, 5), starts(&h, 1, 7)),
        (Err(FrameFault::Param(0)), Err(FrameFault::Param(0)))
    );
}

#[test]
fn an_inbox_gets_a_new_name_and_nothing_else_moves() {
    let (mut h, mut names) = open(list(), &PLAN_HOMES).expect("homes");
    let other = starts(&h, 1, 8);
    let mut firsts = vec![];
    for _ in 0..3 {
        assert!(h
            .name_allocation_range(
                &mut names,
                &deployment(),
                1,
                AllocationSourceBytes::Inbox(&[])
            )
            .is_some());
        let at = starts(&h, 0, 4).expect("a record");
        assert_eq!((at[0], at[2], at[3]), (0, 4096, 4128));
        firsts.push(at[1]);
        assert_eq!(starts(&h, 1, 8), other);
    }
    assert_eq!(firsts, [20_224, 20_480, 20_736]);
    // The other plan's inbox: above the first one's names.
    assert!(h
        .name_allocation_range(
            &mut names,
            &deployment(),
            2,
            AllocationSourceBytes::Inbox(&[])
        )
        .is_some());
    assert_eq!(starts(&h, 1, 8).map(|at| at[1]), Ok(20_992));
    let now = starts(&h, 1, 8);
    assert!(
        h.name_allocation_range(
            &mut names,
            &deployment(),
            6,
            AllocationSourceBytes::Inbox(&[])
        )
        .is_none(),
        "no such home"
    );
    assert!(
        h.name_allocation_range(
            &mut names,
            &deployment(),
            0,
            AllocationSourceBytes::Inbox(&[])
        )
        .is_none(),
        "the table is no inbox"
    );
    assert!(
        h.name_allocation_range(
            &mut names,
            &deployment(),
            5,
            AllocationSourceBytes::Inbox(&[])
        )
        .is_none(),
        "host memory that is no inbox"
    );
    assert_eq!(starts(&h, 1, 8), now);
}

#[test]
fn an_inbox_on_a_device_keeps_its_address() {
    let mut wrong = list();
    wrong[0].kind = AllocationRangeKind::Inbox;
    let (mut h, mut names) = open(wrong, &PLAN_HOMES).expect("homes");
    assert!(h
        .name_allocation_range(
            &mut names,
            &deployment(),
            0,
            AllocationSourceBytes::Inbox(&[])
        )
        .is_none());
    assert_eq!(starts(&h, 0, 4).map(|at| at[0]), Ok(0));
}

#[test]
fn every_record_names_every_inbox_of_its_plan_anew() {
    let d = deployment();
    // Plan 1 has plan 0's inbox too.
    let (mut h, mut names) = open(list(), &[PLAN_HOMES[0], &[0, 1, 4]]).expect("homes");
    let mut firsts = vec![];
    for (p, n) in [(0, 4), (1, 8), (0, 4), (1, 8)] {
        let (at, _) = h
            .record_frame(&mut names, &d, p, &[n], &[])
            .expect("a record");
        assert_eq!(
            starts(&h, p, n).as_ref(),
            Ok(&at.bases.iter().map(|b| b.2).collect())
        );
        firsts.push(at.bases[1].2);
    }
    assert_eq!(firsts, [20_224, 20_480, 20_736, 20_992]);
    assert_eq!(
        h.record_frame(&mut names, &d, 0, &[5], &[]).err(),
        Some(FrameFault::Param(0))
    );
}

/// Each record is written in the frame of its plan's last one, after the buffer that a slot stood
/// for got its base back: it is the frame that a new list gives.
#[test]
fn a_record_in_the_last_ones_frame_is_a_record_in_a_new_one() {
    let d = deployment();
    let (mut h, mut names) = open(list(), &PLAN_HOMES).expect("homes");
    let mut record = |h: &mut SessionAllocations, p: usize| {
        let n = [4, 8][p];
        let (x, _) = h
            .record_frame(&mut names, &d, p, &[n], &[])
            .expect("a record");
        let new = h.frame(&d, p, &[n]).expect("a new frame");
        assert_eq!((&x.bases, &x.params), (&new.bases, &new.params), "plan {p}");
        x
    };
    let no = || Ghost::assume_new();
    for (i, p) in (0u64..).zip([0, 1, 1, 0, 0, 1, 0]) {
        let mut x = record(&mut h, p);
        x.bases[3] = (3, 0, 9_000 + i);
        h.base_back(no(), p, &mut x, 3, Ghost::assume_new());
        h.return_spare_frame(no(), p, x);
    }
    assert_eq!(h.frame_copies(), 0);
    // One that does not come back costs the next one a copy, and no more.
    for p in [0, 0, 1] {
        let _kept = record(&mut h, p);
    }
    assert_eq!(h.frame_copies(), 1);
}

/// A thousand records of both plans in changing order, each at another place: whatever the record
/// before left in the frame, a slot's address or an inbox's, and whatever a refused record had
/// written, each one lies where a new frame would.
#[test]
fn a_thousand_records_lie_where_new_frames_would() {
    let mut d = deployment();
    for p in &mut d.plans {
        p.frame.params.push((0, 3));
    }
    let (mut h, mut names) = open_of(&d, list(), &PLAN_HOMES).expect("homes");
    let no = || Ghost::assume_new();
    let mut refused = 0;
    for i in 0..1000u64 {
        let p = (i * i / 3 % 2) as usize;
        let (n, m) = ([4, 8][p], (i % 4) as i64);
        if i % 7 == 3 {
            let wrong =
                [vec![n + 1, m], vec![n], vec![n, 4], vec![n, m, 0]][(i / 7 % 4) as usize].clone();
            let why = h.record_frame(&mut names, &d, p, &wrong, &[]).err();
            assert!(
                why.is_some() && why == h.frame(&d, p, &wrong).err(),
                "record {i} is refused by one name"
            );
            refused += 1;
        }
        let (mut x, _) = h
            .record_frame(&mut names, &d, p, &[n, m], &[])
            .expect("a record");
        let new = h.frame(&d, p, &[n, m]).expect("a new frame");
        assert_eq!(
            (&x.bases, &x.params),
            (&new.bases, &new.params),
            "record {i} of plan {p}"
        );
        for b in (2..4).filter(|b| (i + b) % 3 != 0) {
            x.bases[b as usize] = (b, 0, (1 << 40) + (i << 8) + b);
            h.base_back(no(), p, &mut x, b as usize, Ghost::assume_new());
        }
        // The inbox gets no base back: the next record writes its own.
        x.bases[1].2 = i;
        h.return_spare_frame(no(), p, x);
    }
    assert_eq!((h.frame_copies(), refused), (0, 143));
}

/// The test above would see a slot that stays in the frame: the plan's next record has it, at that
/// buffer alone.
#[test]
fn a_slot_that_stays_in_the_frame_is_seen() {
    let d = deployment();
    for b in [2, 3] {
        let (mut h, mut names) = open(list(), &PLAN_HOMES).expect("homes");
        let (mut x, _) = h
            .record_frame(&mut names, &d, 0, &[4], &[])
            .expect("a record");
        x.bases[b] = (b as u64, 0, 1 << 40);
        h.return_spare_frame(Ghost::assume_new(), 0, x);
        for (p, n, off) in [(1, 8, vec![]), (0, 4, vec![b])] {
            let (y, _) = h
                .record_frame(&mut names, &d, p, &[n], &[])
                .expect("a record");
            let new = h.frame(&d, p, &[n]).expect("a new frame");
            let differ: Vec<usize> = (0..4).filter(|&c| y.bases[c] != new.bases[c]).collect();
            assert_eq!(differ, off, "plan {p}, slot at buffer {b}");
        }
    }
}

#[test]
fn a_record_without_a_name_is_refused() {
    let d = deployment();
    // One name is left, then none.
    let mut full = list();
    full[5] = home(0, 20_000, u64::MAX - 256 - 20_000);
    let (mut h, mut names) = open(full, &PLAN_HOMES).expect("homes");
    assert!(h.record_frame(&mut names, &d, 0, &[4], &[]).is_ok());
    assert_eq!(
        h.record_frame(&mut names, &d, 0, &[4], &[]).err(),
        Some(FrameFault::NoName(1))
    );
    // An inbox on a device has no name.
    let mut on_device = list();
    on_device[0].kind = AllocationRangeKind::Inbox;
    let (mut h, mut names) = open(on_device, &PLAN_HOMES).expect("homes");
    assert_eq!(
        h.record_frame(&mut names, &d, 0, &[4], &[]).err(),
        Some(FrameFault::NoName(0))
    );
    // A home that ends at the last address leaves no number.
    let mut last = list();
    last[5] = home(0, 20_000, u64::MAX - 20_000);
    assert_eq!(
        open(last, &PLAN_HOMES).err(),
        Some(AllocationRangesRefusal::NoNames)
    );
}

#[test]
fn homes_that_do_not_fit_are_refused_with_the_plan() {
    let no = |list, of: &[&[usize]]| open(list, of).err();
    let mut near = list();
    near[3].first = 99;
    assert_eq!(
        no(near, &PLAN_HOMES),
        Some(AllocationRangesRefusal::Homes(FrameFault::RangesOverlap(
            0, 3
        )))
    );
    assert_eq!(
        no(list(), &PLAN_HOMES[..1]),
        Some(AllocationRangesRefusal::PlanCount)
    );
    // Plan 1's inbox at a home on the device, and one home for two of its allocations.
    let wrong = AllocationRangesRefusal::Plan {
        plan: 1,
        why: FrameFault::Home(1),
    };
    assert_eq!(no(list(), &[PLAN_HOMES[0], &[0, 4, 3]]), Some(wrong));
    let twice = AllocationRangesRefusal::Plan {
        plan: 1,
        why: FrameFault::SharedRange(0, 2),
    };
    assert_eq!(no(list(), &[PLAN_HOMES[0], &[0, 2, 0]]), Some(twice));
    // The host's row and the device's have one memory: the slot may not lie on the table.
    let mut slot = list();
    slot[5].first = 90;
    assert_eq!(
        no(slot, &PLAN_HOMES),
        Some(AllocationRangesRefusal::Homes(FrameFault::RangesOverlap(
            0, 5
        )))
    );
}

#[test]
fn a_size_that_a_record_could_outgrow_is_refused_at_open() {
    // Plan 1's home holds 7 rows and its records have 8. Then its records could choose their number
    // of rows, with a home that holds the most.
    let mut small = list();
    small[4].size = 144;
    let no = AllocationRangesRefusal::Plan {
        plan: 1,
        why: FrameFault::Outgrown(2),
    };
    assert_eq!(open(small, &PLAN_HOMES).err(), Some(no));
    let mut d = deployment();
    d.plans[1] = plan((1, 8));
    let no = AllocationRangesRefusal::Plan {
        plan: 1,
        why: FrameFault::Varies(2),
    };
    assert_eq!(open_of(&d, list(), &PLAN_HOMES).err(), Some(no));
}

#[test]
fn a_record_puts_its_bytes_under_the_name_of_its_inbox() {
    let (mut h, mut names) = open(list(), &PLAN_HOMES).expect("homes");
    // 3 bytes in an inbox of 64: the next record's name still starts after the whole inbox.
    let (at, given) = h
        .record_frame(
            &mut names,
            &deployment(),
            0,
            &[4],
            &[(1, AllocationSourceBytes::Inbox(&[7, 8, 9]))],
        )
        .expect("a record");
    let [(buffer, s)] = given.as_slice() else {
        panic!("one inbox")
    };
    assert_eq!(
        (*buffer, s.bytes().to_vec(), s.at().base_addr()),
        (1, vec![7, 8, 9], at.bases[1].2)
    );
    assert_eq!(names.first_free(), at.bases[1].2 + 65, "one past the home");
    // More bytes than the inbox has: no name.
    let long = h.record_frame(
        &mut names,
        &deployment(),
        0,
        &[4],
        &[(1, AllocationSourceBytes::Inbox(&[0; 65]))],
    );
    assert_eq!(long.err(), Some(FrameFault::NoName(1)));
}

/// A format whose file is one tensor of bytes and no header.
struct Whole;

impl CheckpointFormat for Whole {
    fn prefix_len() -> usize {
        0
    }

    fn header_len(_prefix: &[u8]) -> Option<u64> {
        Some(0)
    }

    fn open(_header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
        let shape = vec![file_len];
        Ok(vec![TensorEntry {
            name: vec![b'w'],
            dtype: vec![b'b'],
            shape,
            elem_bytes: 1,
            lo: 0,
            hi: file_len,
        }])
    }
}

/// Buffer 1's home as the weight that the load record, of plan 0, brings.
#[test]
fn a_weight_gets_a_name_in_the_load_record_alone() {
    let mut homes = list();
    homes[1].kind = AllocationRangeKind::Weight;
    let d = deployment();
    let pin = file_digest(&[1, 2]);
    let file = CheckpointFile::<Whole>::check(vec![], vec![1, 2], &pin).expect("the file");
    let weight = AllocationSourceBytes::Weight(file.pinned(0, &pin).expect("a tensor"));
    let (mut h, mut names) = open(homes, &PLAN_HOMES).expect("homes");
    // Loose bytes are no weight, and a weight is no inbox.
    let loose = h.record_frame(
        &mut names,
        &d,
        0,
        &[4],
        &[(1, AllocationSourceBytes::Inbox(&[1, 2]))],
    );
    assert_eq!(loose.err(), Some(FrameFault::NoName(1)));
    let inbox = h.record_frame(&mut names, &d, 1, &[8], &[(1, weight)]);
    assert_eq!(inbox.err(), Some(FrameFault::NoName(2)));
    let (at, given) = h
        .load_frame(&mut names, &d, 0, &[4], &[(1, weight)])
        .expect("the load record");
    assert_eq!(
        (
            given[0].0,
            given[0].1.bytes().to_vec(),
            given[0].1.at().base_addr()
        ),
        (1, vec![1, 2], at.bases[1].2)
    );
    let again = h.load_frame(&mut names, &d, 0, &[4], &[(1, weight)]);
    assert_eq!(
        again.err(),
        Some(FrameFault::NoName(1)),
        "after the load record"
    );
    assert!(
        h.record_frame(&mut names, &d, 1, &[8], &[]).is_ok(),
        "an inbox still gets a name"
    );
}

#[test]
fn a_buffer_given_twice_or_without_a_sources_home_is_refused() {
    let (mut h, mut names) = open(list(), &PLAN_HOMES).expect("homes");
    let mut no = |given: &[u64]| {
        let given: Vec<_> = given
            .iter()
            .map(|&b| (b, AllocationSourceBytes::Inbox(&[7])))
            .collect();
        h.record_frame(&mut names, &deployment(), 0, &[4], &given)
            .err()
    };
    assert_eq!(no(&[1, 1]), Some(FrameFault::Buffer(1)));
    assert_eq!(no(&[9]), Some(FrameFault::NoBuffer(9)));
    assert_eq!(no(&[0]), Some(FrameFault::NoName(0)), "the table is memory");
}
