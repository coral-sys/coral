//! The host slice contract has the shape the load plan reads, carries the launch digest it is
//! given, and its launch says which slice it cuts.
use super::{host_slice_contract, unit_of, HostSliceUnit, HOST_COPY_DIGEST, HOST_SLICE_DIGEST};
use crate::kernel::unit_ranges;
use crate::slice::{SliceRun, HostSlice};
use coral_plan_ir::data::{ArgData, ContractData, OperandData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::InvocationFrame;

/// Of each of `rows` rows of `columns` elements, the runs `(section, first, count)`.
fn slice(rows: usize, columns: usize, runs: &[(usize, usize, usize)], width: usize) -> HostSlice {
    let runs = runs
        .iter()
        .map(|&(section, first, count)| SliceRun {
            section,
            first,
            count,
        })
        .collect();
    HostSlice {
        rows,
        columns,
        runs,
        width,
    }
}

/// GPU 1's rows of `[q | k | v]`, 2,048, 2,048 and 4,096 rows of 2,048 numbers, as one row.
fn sections() -> HostSliceUnit {
    let h = 2048;
    let runs = [
        (2048 * h, 1024 * h, 1024 * h),
        (2048 * h, 1024 * h, 1024 * h),
        (4096 * h, 2048 * h, 2048 * h),
    ];
    HostSliceUnit {
        slice: slice(1, 8192 * h, &runs, 2),
        ..unit()
    }
}

/// The numbers of a contract's launch, after its two pointers.
fn words(c: &ContractData) -> Vec<i64> {
    let args = c.events[0].launches[0].args[2..].iter();
    args.map(|a| match a {
        ArgData::Scalar { value, width: 8 } => value.linear.constant,
        _ => -1,
    })
    .collect()
}

/// GPU 1's half of the columns of a 4096 x 4096 two-byte matrix, at byte 64 of buffer 3, into
/// buffer 9.
fn unit() -> HostSliceUnit {
    HostSliceUnit {
        slice: slice(4096, 4096, &[(4096, 2048, 2048)], 2),
        op: Some(5),
        kernel: 7,
        rank: 1,
        host: 0,
        codec: 2,
        out_codec: 2,
        digest: [7; 32],
        src: (BufferIx(3), 64),
        dst: (BufferIx(9), 0),
        more: vec![],
    }
}

#[test]
fn the_contract_reads_the_whole_weight_and_writes_the_part() {
    let c = host_slice_contract(&unit()).unwrap();
    assert_eq!(
        (
            c.events.len(),
            c.inputs.len(),
            c.body.len(),
            c.outputs.len()
        ),
        (1, 1, 1, 1)
    );
    let launch = &c.events[0].launches[0];
    assert_eq!(
        (launch.kernel, launch.rank, launch.device, launch.peer),
        (7, 1, 0, None)
    );
    assert_eq!(launch.digest, [7; 32].to_vec());
    assert!(matches!(
        launch.args[0],
        ArgData::Ptr {
            buffer: BufferIx(3),
            ..
        }
    ));
    assert!(matches!(
        launch.args[1],
        ArgData::Ptr {
            buffer: BufferIx(9),
            ..
        }
    ));
    // Two pointers, then the slice's five words: two slices never have the same launch.
    assert_eq!(words(&c), [4096, 4096, 2048, 2048, 2]);
    let (input, output) = (&c.inputs[0].view, &c.outputs[0].view);
    assert_eq!(input.bounds[2].constant, 4096 * 4096);
    assert_eq!(output.bounds[2].constant, 4096 * 2048);
    assert_eq!(
        (input.cells[0].offset.linear.constant, input.cells[0].width),
        (64, 2)
    );
    assert_eq!(output.cells[0].buffer, BufferIx(9));
    assert_eq!(
        (c.body[0].op, c.body[0].len.linear.constant),
        (5, 4096 * 2048)
    );
    assert!(matches!(c.body[0].args[..], [OperandData::Input(0)]));
    assert!(matches!(c.outputs[0].source, OperandData::Body(0)));
}

/// **A row of sections**: rows, columns, bytes an element, then the size, the first and the count
/// of each section. The part is as long as its runs.
#[test]
fn a_row_of_sections_says_a_run_of_each() {
    let c = host_slice_contract(&sections()).unwrap();
    let h = 2048;
    let of = [
        2048 * h,
        1024 * h,
        1024 * h,
        2048 * h,
        1024 * h,
        1024 * h,
        4096 * h,
        2048 * h,
        2048 * h,
    ];
    assert_eq!(words(&c), [&[1, 8192 * h, 2], &of[..]].concat());
    assert_eq!(
        (
            c.inputs[0].view.bounds[2].constant,
            c.outputs[0].view.bounds[2].constant
        ),
        (8192 * h, 4096 * h)
    );
    assert_eq!(c.body[0].len.linear.constant, 4096 * h);
    assert_eq!(
        bound(&sections()),
        Some([(10_064, 8192 * 2048 * 2), (50_000, 4096 * 2048 * 2)])
    );
}

#[test]
fn a_size_past_i64_is_refused() {
    let mut u = unit();
    u.slice = slice(usize::MAX, 2, &[(2, 0, 1)], 1);
    assert!(host_slice_contract(&u).is_none());
    let mut u = unit();
    u.src.1 = u64::MAX;
    assert!(host_slice_contract(&u).is_none());
}

#[test]
fn a_copy_has_no_body_and_stores_its_input() {
    let mut u = unit();
    u.op = None;
    u.slice = HostSlice::copy(300, 4);
    let c = host_slice_contract(&u).unwrap();
    assert!(c.body.is_empty());
    assert!(matches!(c.outputs[0].source, OperandData::Input(0)));
    assert_eq!(c.inputs[0].view.bounds[2].constant, 300);
    assert_eq!(c.outputs[0].view.bounds[2].constant, 300);
    // Every copy's arguments: source, destination, the byte count as an 8-byte scalar.
    let args = &c.events[0].launches[0].args;
    assert_eq!(args.len(), 3);
    assert!(matches!(
        args[0],
        ArgData::Ptr {
            buffer: BufferIx(3),
            ..
        }
    ));
    assert!(matches!(
        args[1],
        ArgData::Ptr {
            buffer: BufferIx(9),
            ..
        }
    ));
    assert!(
        matches!(&args[2], ArgData::Scalar { value, width: 8 } if value.linear.constant == 1200)
    );
}

#[test]
fn the_two_host_kernels_have_their_own_digests() {
    assert_ne!(HOST_SLICE_DIGEST, HOST_COPY_DIGEST);
    assert_eq!(&HOST_SLICE_DIGEST[..16], b"coral/host-slice");
    assert_eq!(&HOST_COPY_DIGEST[..15], b"coral/host-copy");
    assert!(HOST_SLICE_DIGEST[16..]
        .iter()
        .chain(&HOST_COPY_DIGEST[15..])
        .all(|b| *b == 0));
}

/// The fields `unit_of` reads back, in order: the slice, the op, kernel/rank/host/codec, the
/// digest, source, destination.
type Fields = (
    Vec<usize>,
    Option<u64>,
    [u64; 4],
    [u8; 32],
    (u64, u64),
    (u64, u64),
);

fn fields(u: &HostSliceUnit) -> Fields {
    let s = &u.slice;
    (
        [
            vec![s.rows, s.columns, s.width],
            s.runs
                .iter()
                .flat_map(|r| [r.section, r.first, r.count])
                .collect(),
        ]
        .concat(),
        u.op,
        [u.kernel, u.rank, u.host, u.codec],
        u.digest,
        (u.src.0 .0, u.src.1),
        (u.dst.0 .0, u.dst.1),
    )
}

#[test]
fn a_unit_reads_back_from_its_contract() {
    for u in [unit(), sections()] {
        let back = unit_of(&host_slice_contract(&u).unwrap()).unwrap();
        assert_eq!(fields(&back), fields(&u));
    }
    let mut c = unit();
    c.op = None;
    c.slice = HostSlice::copy(300, 4);
    let back = unit_of(&host_slice_contract(&c).unwrap()).unwrap();
    assert_eq!(fields(&back), fields(&c));
}

#[test]
fn a_contract_of_another_shape_names_no_unit() {
    let mut k = host_slice_contract(&unit()).unwrap();
    k.events[0].launches[0].args.pop();
    assert!(unit_of(&k).is_none());
    let mut k = host_slice_contract(&unit()).unwrap();
    k.events.clear();
    assert!(unit_of(&k).is_none());
}

/// The ranges `unit` runs at with buffer 3 at byte 10,000 and buffer 9 at byte 50,000 of host row
/// 0, as (first byte, bytes).
fn bound(unit: &HostSliceUnit) -> Option<[(u64, u64); 2]> {
    let frame = InvocationFrame {
        bases: vec![(3, 0, 10_000), (9, 0, 50_000)],
        params: vec![],
    };
    let (src, dst) = unit_ranges(unit, &frame)?;
    Some([&src, &dst].map(|r| (r.base_addr(), r.length())))
}

#[test]
fn a_slice_runs_from_the_whole_weight_into_its_part() {
    assert_eq!(
        bound(&unit()),
        Some([(10_064, 4096 * 4096 * 2), (50_000, 4096 * 2048 * 2)])
    );
}

#[test]
fn a_unit_that_does_not_fit_has_no_ranges() {
    // A column past the row, no column, sections that are not a row, a copy that keeps half a row,
    // a buffer without a base, a size past 64 bits.
    let changed = |edit: fn(&mut HostSlice)| {
        let mut u = sections();
        edit(&mut u.slice);
        bound(&u)
    };
    assert_eq!(changed(|s| s.runs[1].first += 1), None);
    assert_eq!(changed(|s| s.runs[2].count = 0), None);
    assert_eq!(changed(|s| s.runs[0].section += 1), None);
    assert_eq!(changed(|s| s.width = usize::MAX), None);
    let mut u = unit();
    u.op = None;
    assert_eq!(bound(&u), None);
    let mut u = unit();
    u.dst.0 = BufferIx(8);
    assert_eq!(bound(&u), None);
}
