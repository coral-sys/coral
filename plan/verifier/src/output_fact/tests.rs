//! Which offsets of packed rows the check takes: a parameter may stand in it only when its terms
//! add up to nothing.
use super::*;
use coral_plan_ir::ids::{BufferIx, ParamIx};

/// Rows of five 8-byte words of buffer 7, with `more` terms in the offset.
fn rows(more: &[(i64, VarData)]) -> ViewData {
    let lin = |constant, terms| LinearData {
        constant,
        terms,
        stride_terms: vec![],
    };
    let mut terms = vec![(40, VarData::Dim(0)), (8, VarData::Dim(2))];
    terms.extend_from_slice(more);
    let offset = AffineData {
        linear: lin(16, terms),
        words: vec![],
    };
    ViewData {
        rank: 3,
        bounds: vec![lin(0, vec![(1, param(0))]), lin(1, vec![]), lin(5, vec![])],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(7),
            offset,
            width: 8,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn param(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

fn dense(more: &[(i64, VarData)]) -> Option<(u64, u64, u64, u64)> {
    read_dense_rows(&rows(more), &mut 0)
}

#[test]
fn terms_of_a_parameter_that_add_up_to_nothing_pass() {
    let packed = Some((7, 16, 5, 8));
    assert_eq!(dense(&[]), packed);
    assert_eq!(dense(&[(256, param(3)), (-256, param(3))]), packed);
    assert_eq!(
        dense(&[
            (256, param(3)),
            (8, param(1)),
            (-128, param(3)),
            (-8, param(1)),
            (-128, param(3))
        ]),
        packed
    );
}

#[test]
fn a_parameter_that_moves_the_rows_is_refused() {
    assert_eq!(dense(&[(256, param(3))]), None);
    assert_eq!(dense(&[(256, param(3)), (-248, param(3))]), None);
    // Two parameters are not one.
    assert_eq!(dense(&[(256, param(3)), (-256, param(1))]), None);
    // Coefficients whose sum is nothing in 64 bits only.
    assert_eq!(dense(&[(i64::MIN, param(3)), (i64::MIN, param(3))]), None);
    // An item's part is no parameter.
    assert_eq!(
        dense(&[(8, VarData::ItemDiv(2)), (-8, VarData::ItemDiv(2))]),
        None
    );
}

#[test]
fn a_parameter_outside_the_frame_is_refused() {
    let frame = |n: usize| FrameData {
        params: vec![(0, 1); n],
        allocs: vec![],
        buffers: vec![],
    };
    let offset = rows(&[(256, param(3)), (-256, param(3))])
        .cells
        .remove(0)
        .offset
        .linear;
    assert!(check_offset_listed(&frame(4), &offset));
    assert!(!check_offset_listed(&frame(3), &offset));
}
