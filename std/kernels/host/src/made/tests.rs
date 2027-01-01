//! The kernel that makes bytes: its contract says what it reads, writes and makes; it is read back
//! from the contract; a run gives the matrices of the part and no others; and an op row that says
//! another part, another shift or another order is not the unit's.
use super::{bounds_scales, is_made_row, makes_whole, Making};
use coral_collections::parts::{FillWhole, PartRunner};
use coral_collections::pieces::BytePieces;
use crate::contract::{
    host_slice_contract, made_unit_of, unit_of, HostSliceUnit, HOST_FP4_DIGEST, HOST_SLICE_DIGEST,
};
use crate::slice::{HostSlice, SliceRun};
use coral_op_quant::humming::tiled_bytes::{codes_into, scales_into};
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{ArgData, ContractData};
use coral_plan_ir::ids::BufferIx;

/// One part after another, but cut for eight.
struct CutForEight;

impl PartRunner for CutForEight {
    fn threads() -> u64 {
        8
    }
}

/// Matrices `from .. from + count` of `all`, of `one` bytes each, made as `made` says.
fn unit(one: usize, (all, from, count): (usize, usize, usize), made: &[u64]) -> HostSliceUnit {
    let run = SliceRun {
        section: all * one,
        first: from * one,
        count: count * one,
    };
    HostSliceUnit {
        slice: HostSlice {
            rows: 1,
            columns: all * one,
            runs: vec![run],
            width: 1,
        },
        op: Some(4),
        kernel: 6,
        rank: 1,
        host: 0,
        codec: 3,
        out_codec: 3,
        digest: HOST_FP4_DIGEST,
        src: (BufferIx(2), 0),
        dst: (BufferIx(5), 0),
        more: made.to_vec(),
    }
}

/// The second two of four matrices of 64 rows of 128 codes, and their scales, four a row, less
/// by 117.
fn tiles() -> HostSliceUnit {
    unit(64 * 128 / 2, (4, 2, 2), &[0, 64, 128])
}

fn scales() -> HostSliceUnit {
    unit(64 * 4, (4, 2, 2), &[1, 64, 4, 117])
}

fn row(id: &str, words: &[u64]) -> RegisteredSpec {
    RegisteredSpec {
        id: id.into(),
        attributes: words.to_vec(),
    }
}

fn bytes(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 37 + i / 251 * 11) as u8).collect()
}

fn words(c: &ContractData) -> Vec<i64> {
    let args = c.events[0].launches[0].args[2..].iter();
    args.map(|a| {
        if let ArgData::Scalar { value, width: 8 } = a {
            value.linear.constant
        } else {
            -1
        }
    })
    .collect()
}

/// The bytes that `unit` leaves in a buffer that held others.
fn made(unit: &HostSliceUnit, src: &[u8]) -> Vec<u8> {
    let mut out = vec![9; unit.slice.runs.iter().map(|r| r.count).sum()];
    let src = BytePieces::one(src);
    Making { unit, src }.make::<CutForEight>(&mut out);
    out
}

#[test]
fn a_run_makes_the_matrices_of_the_part() {
    let src = bytes(4 * 64 * 128 / 2);
    let (mut want, mut laid) = (vec![], vec![]);
    for one in src.chunks(64 * 128 / 2).skip(2) {
        codes_into(one, 64, 128, 1, &mut laid).expect("whole tiles");
        want.extend_from_slice(&laid);
    }
    assert_eq!(made(&tiles(), &src), want);

    let src = bytes(4 * 64 * 4);
    let mut want = vec![];
    for one in src.chunks(64 * 4).skip(2) {
        assert!(scales_into(one, 64, 4, 117, &mut want));
    }
    assert_eq!(made(&scales(), &src), want);
}

/// The launch says the run and how it is made, so two units that make other bytes never have one
/// contract.
#[test]
fn the_contract_says_how_the_bytes_are_made() {
    let c = host_slice_contract(&scales()).expect("a contract");
    assert_eq!(words(&c), [1, 1024, 512, 512, 1, 1, 64, 4, 117]);
    assert_eq!(
        (
            c.body.len(),
            c.body[0].op,
            c.outputs[0].view.bounds[2].constant
        ),
        (1, 4, 512)
    );
    let c = host_slice_contract(&tiles()).expect("a contract");
    assert_eq!(words(&c), [1, 16384, 8192, 8192, 1, 0, 64, 128]);
}

/// The unit comes back from its contract, and each kernel leaves the other's alone.
#[test]
fn the_unit_is_read_back() {
    for u in [tiles(), scales()] {
        let c = host_slice_contract(&u).expect("a contract");
        let back = made_unit_of(&c).expect("a unit");
        assert_eq!(
            (
                back.more.clone(),
                back.op,
                back.codec,
                back.out_codec,
                back.src,
                back.dst
            ),
            (u.more, u.op, u.codec, u.out_codec, u.src, u.dst)
        );
        assert_eq!(
            words(&host_slice_contract(&back).expect("a contract")),
            words(&c)
        );
        assert!(unit_of(&c).is_none(), "the slice leaves it alone");
    }
    let slice = HostSliceUnit {
        digest: HOST_SLICE_DIGEST,
        more: vec![],
        ..tiles()
    };
    let c = host_slice_contract(&slice).expect("a contract");
    assert!(made_unit_of(&c).is_none() && unit_of(&c).is_some());
}

#[test]
fn a_row_that_says_something_else_is_refused() {
    assert!(is_made_row(
        &tiles(),
        &row("coral/fp4-tiles", &[64, 128, 4, 2, 2])
    ));
    assert!(is_made_row(
        &scales(),
        &row("coral/fp4-scales", &[64, 4, 4, 2, 2, 117])
    ));
    for words in [
        [128, 64, 4, 2, 2],
        [64, 128, 5, 2, 2],
        [64, 128, 4, 1, 2],
        [64, 128, 4, 2, 1],
    ] {
        assert!(
            !is_made_row(&tiles(), &row("coral/fp4-tiles", &words)),
            "{words:?}"
        );
    }
    for words in [
        [64, 4, 4, 2, 2, 116],
        [64, 4, 4, 0, 2, 117],
        [128, 2, 4, 2, 2, 117],
    ] {
        assert!(
            !is_made_row(&scales(), &row("coral/fp4-scales", &words)),
            "{words:?}"
        );
    }
    assert!(!is_made_row(
        &tiles(),
        &row("coral/slice", &[1, 16384, 8192, 8192])
    ));
    assert!(!is_made_row(
        &scales(),
        &row("coral/fp4-tiles", &[64, 4, 4, 2, 2])
    ));
}

/// Words that name no whole matrices: rows of no whole 64s, a run that begins inside a matrix, an
/// unknown kind, a word too many.
#[test]
fn words_that_make_nothing_are_refused() {
    assert!(makes_whole(&tiles()) && makes_whole(&scales()));
    for made in [
        &[0, 32, 256][..],
        &[0, 64, 0],
        &[1, 32, 8, 117],
        &[1, 64, 0, 0],
        &[1, 64, 4, 254],
        &[2, 64, 128],
        &[0, 64, 128, 1],
        &[],
    ] {
        assert!(!makes_whole(&unit(4096, (4, 2, 2), made)), "{made:?}");
    }
    let mut inside = tiles();
    inside.slice.runs[0].first -= 64;
    assert!(!makes_whole(&inside));
}

/// **Stored scales may have a format of their own**, 1 to 12, where the file's has scales alone:
/// 118 to 129 for the shift 117. A file's format with one byte more, a stored one with one scale
/// less, and FP4 codes, which are no scales, are each refused.
#[test]
fn a_format_of_scales_is_taken_for_scales_alone() {
    let made = scales().more;
    assert_eq!(made, [1, 64, 4, 117]);
    for (of, to) in [((118, 129), (1, 12)), ((120, 121), (0, 255))] {
        assert!(bounds_scales(&made, of, to), "{of:?} {to:?}");
    }
    for (of, to) in [
        ((117, 129), (1, 12)),
        ((118, 130), (1, 12)),
        ((118, 129), (2, 12)),
        ((118, 129), (1, 11)),
        ((130, 118), (1, 12)),
    ] {
        assert!(!bounds_scales(&made, of, to), "{of:?} {to:?}");
    }
    assert!(!bounds_scales(&tiles().more, (118, 129), (1, 12)));
}
