//! `find_block_splits`: a view whose pairs of coordinates split its element passes, and each view
//! that they do not split is refused by its own cause. A copy of codes with a scale for each block
//! and the loader's order of tiles ask it.
use coral_plan_analysis::blocks::{find_block_splits, BLOCK_LANE, BLOCK_SHAPE, BLOCK_SHORT};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;

/// The elements of a member, and those of a block.
const LEN: i64 = 48;
const SIZE: i64 = 16;

fn aff(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: LinearData {
            constant,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// Codes of one byte, `SIZE` of them with one scale of four.
fn view() -> ViewData {
    let split = |s: i64| {
        let terms = [(s, 2), (-s * SIZE, 3), (-s, 4)];
        aff(0, terms.map(|(c, d)| (c, VarData::Dim(d))).to_vec())
    };
    let cell = |buffer, stride, d, width| CellData {
        buffer: BufferIx(buffer),
        offset: aff(0, vec![(stride, VarData::Dim(d))]),
        width,
    };
    ViewData {
        rank: 5,
        bounds: [1, 1, LEN, LEN / SIZE, SIZE]
            .map(|n| aff(n, vec![]).linear)
            .to_vec(),
        guards: vec![split(1), split(-1)],
        cells: vec![cell(0, 1, 2, 1), cell(1, 4, 3, 4)],
        write_units: vec![],
        codec: 0,
        lane: aff(0, vec![]).linear,
    }
}

/// What is said of the view with one thing changed.
fn asked(edit: impl Fn(&mut ViewData)) -> Result<Vec<usize>, &'static str> {
    let mut v = view();
    edit(&mut v);
    let one = aff(1, vec![]);
    find_block_splits(&v, &one, &one, LEN as u64, &mut 0)
}

#[test]
fn a_pair_that_splits_the_element_passes() {
    assert_eq!(asked(|_| {}), Ok(vec![2]));
}

#[test]
fn a_view_that_no_pair_splits_is_refused() {
    assert_eq!(asked(|v| drop(v.guards.pop())), Err(BLOCK_SHAPE));
    // A guard for another size than the bounds say.
    assert_eq!(
        asked(|v| v.guards[0].linear.terms[1].0 = 1 - SIZE),
        Err(BLOCK_SHAPE)
    );
    // The item is split, and not the element.
    let item = |v: &mut ViewData| {
        for g in &mut v.guards {
            g.linear.terms[0].1 = VarData::Dim(0);
        }
    };
    assert_eq!(asked(item), Err(BLOCK_SHAPE));
}

#[test]
fn a_block_too_few_is_refused() {
    assert_eq!(asked(|v| v.bounds[3].constant -= 1), Err(BLOCK_SHORT));
}

#[test]
fn a_lane_of_a_byte_is_refused() {
    assert_eq!(asked(|v| v.lane.constant = 1), Err(BLOCK_LANE));
}
