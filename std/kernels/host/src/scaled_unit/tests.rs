//! The kernel that cuts codes and scales: a GPU's part of a weight cut by columns and of one cut by
//! lines reads, through the views of the contract, as the whole does; the contract's launch says
//! the cut and the blocks; the unit is read back from it; and a run of a part of a block is no
//! unit.
use coral_collections::pieces::BytePieces;
use super::cut_both;
use crate::contract::{made_unit_of, unit_of, HostSliceUnit, HOST_FP4_DIGEST, HOST_SCALED_DIGEST};
use crate::meets::scaled::data::{scaled_contract, scaled_parts, scaled_parts_of, ScaledParts};
use crate::scaled::ScaleBlocks;
use crate::slice::{HostSlice, SliceRun};
use coral_plan_ir::data::{
    AffineData, ArgData, ContractData, LinearData, OperandData, VarData, ViewData,
};
use coral_plan_ir::ids::BufferIx;

/// A row's sections, each with the run that is kept.
type Runs<'a> = &'a [[usize; 3]];

fn cut(rows: usize, runs: Runs<'_>) -> HostSliceUnit {
    let runs: Vec<_> = runs
        .iter()
        .map(|&[section, first, count]| SliceRun {
            section,
            first,
            count,
        })
        .collect();
    HostSliceUnit {
        slice: HostSlice {
            rows,
            columns: runs.iter().map(|r| r.section).sum(),
            runs,
            width: 1,
        },
        op: Some(4),
        kernel: 6,
        rank: 1,
        host: 0,
        codec: 3,
        out_codec: 3,
        digest: HOST_SCALED_DIGEST,
        src: (BufferIx(2), 0),
        dst: (BufferIx(5), 0),
        more: vec![],
    }
}

/// Blocks of 128 by 128, as the model's file has them.
fn blocks(line: usize) -> ScaleBlocks {
    ScaleBlocks {
        line,
        down: 128,
        along: 128,
    }
}

/// GPU `r` of 4 of a weight of 512 lines of 1,024 numbers, cut by columns (the output projection).
fn columns(r: usize) -> ScaledParts {
    scaled_parts(cut(512, &[[1024, 256 * r, 256]]), blocks(1024)).expect("whole blocks")
}

/// GPU `r` of 4 of a weight of 1,024 lines of 256 numbers, cut by lines (the queries).
fn lines(r: usize) -> ScaledParts {
    let all = 1024 * 256;
    scaled_parts(cut(1, &[[all, all / 4 * r, all / 4]]), blocks(256)).expect("whole blocks")
}

/// `codes` codes and a scale for each block, each scale another number.
fn weight(codes: usize) -> Vec<u8> {
    let scales = (0..codes / 128 / 128).flat_map(|n| (1.0 + n as f32).to_le_bytes());
    (0..codes)
        .map(|i| (i * 37 + i / 251 * 11) as u8)
        .chain(scales)
        .collect()
}

fn linear(l: &LinearData, pt: &[i64]) -> i64 {
    let of = |v: &VarData| {
        if let VarData::Dim(d) = v {
            pt[*d as usize]
        } else {
            panic!("a coordinate")
        }
    };
    l.constant + l.terms.iter().map(|(k, v)| k * of(v)).sum::<i64>()
}

/// Number `e` as `v` reads it in `bytes`: its code and its scale. The point is found as the core
/// finds it, by the guards alone.
fn read(v: &ViewData, bytes: &[u8], e: i64) -> (u8, f32) {
    let bound = |d: usize| linear(&v.bounds[d], &[]);
    let mut pt = vec![0, 0, e];
    assert!(e < bound(2));
    let holds = |g: &AffineData, pt: &[i64]| linear(&g.linear, pt) >= 0;
    for pair in v.guards.chunks(2) {
        let (p, i) = (pt.len(), pt.len() + 1);
        let found: Vec<_> = (0..bound(p))
            .filter_map(|q| {
                // What is left of `x` after `q` blocks, by the first guard at a rest of 0.
                let rest = linear(&pair[0].linear, &[&pt[..], &[q, 0]].concat());
                let at = [&pt[..], &[q, rest]].concat();
                ((0..bound(i)).contains(&rest) && pair.iter().all(|g| holds(g, &at))).then_some(at)
            })
            .collect();
        assert_eq!(found.len(), 1, "one place for number {e}");
        pt = found.into_iter().next().expect("one");
    }
    let at = |c: usize| linear(&v.cells[c].offset.linear, &pt) as usize;
    let scale = bytes[at(1)..at(1) + 4].try_into().expect("four bytes");
    (bytes[at(0)], f32::from_le_bytes(scale))
}

/// Every number of the part of `p`, read through the contract's two views, beside the number that
/// `of` says it is in the whole.
fn agrees(p: &ScaledParts, of: impl Fn(i64) -> i64) -> bool {
    let c = scaled_contract(p).expect("a contract");
    let (whole, part) = (&c.inputs[0].view, &c.outputs[0].view);
    let from = weight(linear(&whole.bounds[2], &[]) as usize);
    let slot = cut_both(p, &BytePieces::one(&from));
    let n = linear(&part.bounds[2], &[]);
    assert_eq!(slot.len() as i64, n + n / 128 / 128 * 4);
    // A step of 61 meets every block and every place in a line.
    (0..n)
        .step_by(61)
        .all(|e| read(part, &slot, e) == read(whole, &from, of(e)))
}

#[test]
fn a_part_reads_as_the_whole_does() {
    for r in 0..4i64 {
        assert!(
            agrees(&columns(r as usize), |e| e / 256 * 1024 + 256 * r + e % 256),
            "columns of GPU {r}"
        );
        assert!(
            agrees(&lines(r as usize), |e| 65536 * r + e),
            "lines of GPU {r}"
        );
    }
    // The control: the lines of the GPU before.
    assert!(!agrees(&lines(1), |e| e));
}

/// Two weights that the plan keeps as one, lines behind lines: a run of each.
#[test]
fn a_part_of_two_weights_reads_as_the_whole_does() {
    let band = 128 * 256;
    let p = scaled_parts(
        cut(1, &[[4 * band, 2 * band, 2 * band], [2 * band, band, band]]),
        blocks(256),
    )
    .expect("whole blocks");
    let two = 2 * band as i64;
    assert!(agrees(&p, |e| if e < two {
        two + e
    } else {
        5 * band as i64 + e - two
    }));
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

/// The launch is a slice's and the blocks; the event moves one block of bytes a side, the scales
/// with the codes.
#[test]
fn the_contract_says_the_cut_and_the_blocks() {
    let c = scaled_contract(&columns(3)).expect("a contract");
    assert_eq!(words(&c), [512, 1024, 768, 256, 1, 1024, 128, 128, 4]);
    let (e, constants) = (&c.events[0], |v: &ViewData| {
        v.bounds.iter().map(|b| b.constant).collect::<Vec<_>>()
    });
    assert_eq!(
        (constants(&e.reads[0]), constants(&e.writes[0])),
        (vec![524_288 + 4 * 32], vec![131_072 + 4 * 8])
    );
    assert_eq!(
        (e.reads[0].write_units.len(), e.writes[0].write_units.len()),
        (0, 1)
    );
    assert_eq!(
        constants(&c.inputs[0].view),
        [1, 1, 524_288, 512, 1024, 4, 128, 8, 128]
    );
    assert_eq!(
        constants(&c.outputs[0].view),
        [1, 1, 131_072, 512, 256, 4, 128, 2, 128]
    );
    assert!(matches!(c.outputs[0].source, OperandData::Body(0)));
    assert_eq!(
        (c.body.len(), c.body[0].op, c.body[0].len.linear.constant),
        (1, 4, 131_072)
    );
    assert_eq!(
        words(&scaled_contract(&lines(1)).expect("a contract")),
        [1, 262_144, 65536, 65536, 1, 256, 128, 128, 4]
    );
}

#[test]
fn the_unit_is_read_back() {
    for p in [columns(2), lines(3)] {
        let c = scaled_contract(&p).expect("a contract");
        let back = scaled_parts_of(&c).expect("a unit");
        assert_eq!(
            (back.cut.op, back.cut.src, back.cut.dst, back.cut.codec),
            (p.cut.op, p.cut.src, p.cut.dst, p.cut.codec)
        );
        assert_eq!(
            words(&scaled_contract(&back).expect("a contract")),
            words(&c)
        );
        assert!(
            unit_of(&c).is_none() && made_unit_of(&c).is_none(),
            "the other two leave it alone"
        );
        // Another kernel's launch, and scales of two bytes.
        let mut other = c.clone();
        other.events[0].launches[0].digest = HOST_FP4_DIGEST.to_vec();
        assert!(scaled_parts_of(&other).is_none());
        let mut narrow = c;
        let Some(ArgData::Scalar { value, .. }) = narrow.events[0].launches[0].args.last_mut()
        else {
            panic!("a word")
        };
        value.linear.constant = 2;
        assert!(scaled_parts_of(&narrow).is_none());
    }
}

/// Half a block of 128, as the first of a run, as its length and as a section's; lines that are no
/// whole blocks; a line that the cut does not have.
#[test]
fn a_part_of_a_block_is_refused() {
    let half = 64 * 256;
    let refused =
        |rows, runs: Runs<'_>, line| scaled_parts(cut(rows, runs), blocks(line)).is_none();
    assert!(refused(512, &[[1024, 64, 256]], 1024) && refused(512, &[[1024, 256, 64]], 1024));
    assert!(
        refused(1, &[[16 * half, half, 4 * half]], 256)
            && refused(1, &[[16 * half, 4 * half, half]], 256)
    );
    assert!(refused(
        1,
        &[[3 * half, 0, 2 * half], [5 * half, half, 2 * half]],
        256
    ));
    assert!(refused(64, &[[1024, 0, 256]], 1024) && refused(512, &[[1024, 0, 256]], 1000));
    let mut wide = cut(512, &[[1024, 0, 256]]);
    wide.slice.width = 2;
    assert!(scaled_parts(wide, blocks(1024)).is_none());
    assert!(!refused(512, &[[1024, 0, 256]], 1024));
}
