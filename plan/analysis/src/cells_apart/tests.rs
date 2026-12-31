//! Codes and scales in one buffer or in two: which places are taken, and which are refused.
use super::*;
use coral_plan_ir::ids::*;
use coral_spec::model::value::WordKindData;

fn dim(k: i64, d: u64) -> (i64, VarData) {
    (k, VarData::Dim(d))
}

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn cell(buffer: u64, offset: LinearData, width: u64) -> CellData {
    CellData {
        buffer: BufferIx(buffer),
        offset: AffineData {
            linear: offset,
            words: vec![],
        },
        width,
    }
}

/// Parameter 0 is the row count, 1 to 8. Buffers 0 and 1 have a tile each, buffer 2 has both.
fn frame() -> FrameData {
    let buf = |first, count| BufferData {
        alloc: 0,
        first,
        count,
    };
    FrameData {
        params: vec![(1, 8)],
        allocs: vec![AllocData {
            device: 0,
            tiles: vec![lin(512, vec![]), lin(512, vec![])],
        }],
        buffers: vec![buf(0, 1), buf(1, 1), buf(0, 2)],
    }
}

/// Up to 8 rows of 16 codes and a scale of 4 bytes for each half of a row: coordinates row, 1,
/// element, half, place in it.
fn coded(code: (u64, i64), scale: (u64, i64)) -> ViewData {
    let rows = lin(0, vec![(1, VarData::Param(ParamIx(0)))]);
    ViewData {
        rank: 5,
        bounds: vec![
            rows,
            lin(1, vec![]),
            lin(16, vec![]),
            lin(2, vec![]),
            lin(8, vec![]),
        ],
        guards: vec![],
        cells: vec![
            cell(code.0, lin(code.1, vec![dim(16, 0), dim(1, 2)]), 1),
            cell(scale.0, lin(scale.1, vec![dim(8, 0), dim(4, 3)]), 4),
        ],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn says(v: &ViewData) -> Result<(), (usize, usize)> {
    check_cells_apart(&frame(), v, &mut Answers::new(), &mut 0)
}

#[test]
fn scales_behind_or_before_the_codes_or_in_a_buffer_of_their_own_are_taken() {
    // 8 rows of 16 codes are 128 bytes, their scales 64.
    assert_eq!(says(&coded((0, 0), (0, 128))), Ok(()));
    assert_eq!(says(&coded((0, 64), (0, 0))), Ok(()));
    assert_eq!(says(&coded((0, 0), (1, 0))), Ok(()));
}

#[test]
fn a_scale_on_any_code_is_refused() {
    assert_eq!(says(&coded((0, 0), (0, 0))), Err((0, 1)));
    // One byte short, on either side; and after the codes of the fewest rows, not of the most.
    assert_eq!(says(&coded((0, 0), (0, 127))), Err((0, 1)));
    assert_eq!(says(&coded((0, 63), (0, 0))), Err((0, 1)));
    assert_eq!(says(&coded((0, 0), (0, 16))), Err((0, 1)));
    // Buffer 2 has the tile of buffer 0, so their places do not say that they are apart.
    assert_eq!(says(&coded((0, 0), (2, 512))), Err((0, 1)));
    assert_eq!(says(&coded((0, 0), (9, 0))), Err((0, 1)), "no such buffer");
}

/// At each place the element's own code and scale are apart; the scales lie on the codes of the
/// next rows.
#[test]
fn a_scale_on_the_code_of_another_element_is_refused() {
    let mut v = coded((0, 0), (0, 24));
    v.cells[0].offset.linear.terms[0].0 = 24;
    v.cells[1].offset.linear.terms[0].0 = 24;
    assert_eq!(says(&v), Err((0, 1)));
}

#[test]
fn what_a_word_tells_is_refused_and_one_cell_is_not_asked() {
    let word = || WordData {
        kind: WordKindData::I32,
        buffer: BufferIx(1),
        index: lin(0, vec![dim(1, 0)]),
    };
    let mut v = coded((0, 0), (0, 128));
    v.cells[1].offset.words.push((4, word()));
    assert_eq!(says(&v), Err((0, 1)));
    v.cells.remove(0);
    assert_eq!(says(&v), Ok(()));
    let mut v = coded((0, 0), (0, 128));
    v.bounds[3] = lin(0, vec![dim(1, 2)]);
    assert_eq!(says(&v), Ok(()), "as many scales as the element's number");
    v.cells[1].offset.linear.constant = 108;
    assert_eq!(says(&v), Err((0, 1)), "the same scales, 20 bytes earlier");
    let mut v = coded((0, 0), (0, 128));
    v.cells[1].offset.linear.terms[0].1 = VarData::Param(ParamIx(1));
    assert_eq!(says(&v), Err((0, 1)), "no such parameter");
}

/// The third cell against both others, and two views by all their cells.
#[test]
fn every_pair_of_cells_is_asked() {
    let mut v = coded((0, 0), (0, 128));
    v.cells.push(cell(0, lin(188, vec![]), 8));
    assert_eq!(says(&v), Err((1, 2)));
    v.cells[2].offset.linear.constant = 192;
    assert_eq!(says(&v), Ok(()));
    let two =
        |u: &ViewData, v: &ViewData| check_views_apart(&frame(), u, v, &mut Answers::new(), &mut 0);
    let first = coded((0, 0), (0, 128));
    assert_eq!(two(&first, &coded((0, 192), (0, 320))), Ok(()));
    assert_eq!(two(&first, &coded((0, 192), (0, 60))), Err((0, 1)));
    assert_eq!(two(&first, &coded((0, 190), (0, 320))), Err((1, 0)));
    assert_eq!(two(&first, &coded((1, 0), (1, 128))), Ok(()));
}

/// Part `k` of four of a row of 8,192 codes, over up to 1,024 rows: 2,048 codes, and behind all
/// codes 16 scales of each row for each part, the rows of one scale next to each other. `codes` and
/// `scales` are how far part `k` begins behind part 0. Coordinates row, 1, code, block, place in
/// it.
fn quarter(k: i64, codes: i64, scales: i64) -> ViewData {
    let rows = lin(0, vec![(1, VarData::Param(ParamIx(0)))]);
    ViewData {
        bounds: vec![
            rows,
            lin(1, vec![]),
            lin(2048, vec![]),
            lin(16, vec![]),
            lin(128, vec![]),
        ],
        cells: vec![
            cell(0, lin(codes * k, vec![dim(8192, 0), dim(1, 2)]), 1),
            cell(
                0,
                lin(8192 * 1024 + scales * k, vec![dim(4096, 3), dim(4, 0)]),
                4,
            ),
        ],
        ..coded((0, 0), (0, 0))
    }
}

/// **Four outputs that are each a run of the columns of one matrix of codes, with the scales of all
/// behind it, lie apart**, each pair of them: the codes of a part are no one run of bytes, for
/// between two of its rows stand those of the other parts. A part that begins one byte or one scale
/// early is refused.
#[test]
fn four_parts_of_a_row_with_their_scales_behind_all_are_apart() {
    let frame = FrameData {
        params: vec![(1, 1024)],
        ..frame()
    };
    let two =
        |u: &ViewData, v: &ViewData| check_views_apart(&frame, u, v, &mut Answers::new(), &mut 0);
    for k in 0..4 {
        let own = quarter(k, 2048, 65_536);
        assert_eq!(
            check_cells_apart(&frame, &own, &mut Answers::new(), &mut 0),
            Ok(()),
            "part {k}"
        );
        for j in 0..k {
            assert_eq!(two(&quarter(j, 2048, 65_536), &own), Ok(()), "{j} and {k}");
        }
    }
    let first = quarter(0, 2048, 65_536);
    assert_eq!(two(&first, &quarter(1, 2047, 65_536)), Err((0, 0)));
    assert_eq!(two(&first, &quarter(1, 2048, 65_532)), Err((1, 1)));
}
