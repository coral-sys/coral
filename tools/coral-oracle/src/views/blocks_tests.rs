//! A view in blocks, walked by the block, has the points and cells of the view as it was written,
//! in its order: compared point by point with the whole box under the guards. A view that is not in
//! whole blocks to the last pair is left as it is.
use super::*;
use coral_plan_ir::data::CellData;
use coral_plan_ir::ids::BufferIx;

fn lin(terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant: 0,
        terms: terms.iter().map(|&(c, d)| (c, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

fn aff(terms: &[(i64, u64)]) -> AffineData {
    AffineData {
        linear: lin(terms),
        words: vec![],
    }
}

/// `x == size * at + (at + 1)`, as the contract macro writes it.
fn split(x: u64, size: i64, at: u64) -> [AffineData; 2] {
    [1, -1].map(|s| aff(&[(s, x), (-s * size, at), (-s, at + 1)]))
}

fn view(
    bounds: &[i64],
    guards: Vec<AffineData>,
    cells: [(&[(i64, u64)], u64); 2],
) -> (ViewData, Vec<i64>) {
    let cell = |b: usize| CellData {
        buffer: BufferIx(b as u64),
        offset: aff(cells[b].0),
        width: cells[b].1,
    };
    let whole = |n: i64| LinearData {
        constant: n,
        terms: vec![],
        stride_terms: vec![],
    };
    let v = ViewData {
        rank: bounds.len() as u64,
        bounds: bounds.iter().map(|b| whole(*b)).collect(),
        guards,
        cells: vec![cell(0), cell(1)],
        write_units: vec![cell(0)],
        codec: 0,
        lane: whole(0),
    };
    (v, bounds.to_vec())
}

/// Three rows of 12 codes, a scale for each 4.
fn rows() -> (ViewData, Vec<i64>) {
    view(
        &[3, 1, 12, 3, 4],
        split(2, 4, 3).to_vec(),
        [(&[(12, 0), (1, 2)], 1), (&[(12, 0), (4, 3)], 4)],
    )
}

/// A matrix of 6 outputs by 8 inputs as one value, a scale for each 3 by 4: element, (output,
/// input), and each of them in blocks.
fn matrix() -> (ViewData, Vec<i64>) {
    let guards = [split(2, 8, 3), split(3, 3, 5), split(4, 4, 7)].concat();
    view(
        &[2, 1, 48, 6, 8, 2, 3, 2, 4],
        guards,
        [(&[(1, 2)], 1), (&[(8, 5), (4, 7)], 4)],
    )
}

fn at(l: &LinearData, x: &[i64]) -> i64 {
    let of = |v: &VarData| {
        if let VarData::Dim(d) = v {
            x[*d as usize]
        } else {
            panic!("no coordinate")
        }
    };
    l.constant + l.terms.iter().map(|(c, v)| c * of(v)).sum::<i64>()
}

/// Every point of the box where the guards hold, in order, with its cells' offsets.
fn walked(v: &ViewData) -> Vec<(Vec<i64>, Vec<i64>)> {
    let bounds: Vec<i64> = v.bounds.iter().map(|b| at(b, &[])).collect();
    let count: i64 = bounds.iter().product();
    let point = |mut i: i64| {
        let mut x = vec![0; bounds.len()];
        for d in (0..bounds.len()).rev() {
            (x[d], i) = (i % bounds[d], i / bounds[d]);
        }
        x
    };
    let holds = |x: &Vec<i64>| v.guards.iter().all(|g| at(&g.linear, x) >= 0);
    (0..count)
        .map(point)
        .filter(holds)
        .map(|x| {
            let c = v.cells.iter().map(|c| at(&c.offset.linear, &x)).collect();
            (x, c)
        })
        .collect()
}

#[test]
fn whole_blocks_have_the_points_of_the_view_in_its_order() {
    for ((v, bounds), points) in [(rows(), 36), (matrix(), 96)] {
        let whole = UnsplitView::of(&v, &bounds).expect("a view in whole blocks");
        assert!(whole.view.guards.is_empty(), "every guard was a split's");
        let by_block: Vec<_> = walked(&whole.view)
            .into_iter()
            .map(|(x, c)| (whole.point(&x), c))
            .collect();
        assert_eq!(by_block.len(), points);
        assert_eq!(by_block, walked(&v));
    }
}

/// A guard that is no split, such as the live rows', stays and is asked of the same points.
#[test]
fn another_guard_stays() {
    let (mut v, bounds) = rows();
    v.guards.insert(
        1,
        AffineData {
            linear: LinearData {
                constant: 1,
                ..lin(&[(-1, 0)])
            },
            words: vec![],
        },
    );
    let whole = UnsplitView::of(&v, &bounds).expect("a view in whole blocks");
    assert_eq!(whole.view.guards.len(), 1);
    let by_block: Vec<_> = walked(&whole.view)
        .into_iter()
        .map(|(x, c)| (whole.point(&x), c))
        .collect();
    assert_eq!((by_block.len(), by_block), (24, walked(&v)));
}

/// Planted, one at a time: each is walked as it stands.
#[test]
fn a_view_that_is_not_in_whole_blocks_is_left_as_it_is() {
    type Change = (&'static str, fn(&mut ViewData, &mut Vec<i64>));
    let changes: [Change; 8] = [
        ("one guard of a pair is missing", |v, _| {
            drop(v.guards.remove(0))
        }),
        ("the guards name another size", |v, _| {
            v.guards[..2].clone_from_slice(&split(2, 4, 3))
        }),
        ("a guard is one off", |v, _| v.guards[1].linear.constant = 1),
        ("the last block is cut", |_, b| b[2] = 47),
        ("a coordinate is split twice", |v, _| {
            v.guards.splice(4.., split(3, 4, 7)).for_each(drop)
        }),
        ("one cell alone", |v, _| drop(v.cells.pop())),
        ("a coordinate without a pair", |_, b| b.push(1)),
        ("no element", |_, b| b[0] = 0),
    ];
    for (what, change) in changes {
        let (mut v, mut bounds) = matrix();
        change(&mut v, &mut bounds);
        assert!(UnsplitView::of(&v, &bounds).is_none(), "{what}");
    }
}

/// A matrix of 6 rows by 8 as a launch reads it, by the row and not by an item: (row, 1, column),
/// then the row in blocks of 3 and the column in blocks of 4, a scale for each block.
fn by_rows() -> (ViewData, Vec<i64>) {
    let guards = [split(0, 3, 3), split(2, 4, 5)].concat();
    view(
        &[6, 1, 8, 2, 3, 2, 4],
        guards,
        [(&[(8, 0), (1, 2)], 1), (&[(8, 3), (4, 5)], 4)],
    )
}

/// **For its bytes alone a view's first coordinate is taken apart too**: the same points with the
/// same cells, whatever their order. As the points of items it is left as it is, and so is one
/// whose last block of rows is cut.
#[test]
fn the_bytes_of_a_matrix_read_by_its_rows_are_walked_by_the_block() {
    let (v, bounds) = by_rows();
    assert!(
        UnsplitView::of(&v, &bounds).is_none(),
        "the first coordinate says whose a point is"
    );
    for (v, bounds) in [by_rows(), rows(), matrix()] {
        let whole = UnsplitView::for_bytes(&v, &bounds).expect("a view in whole blocks");
        assert!(whole.view.guards.is_empty(), "every guard was a split's");
        let mut by_block: Vec<_> = walked(&whole.view)
            .into_iter()
            .map(|(x, c)| (whole.point(&x), c))
            .collect();
        by_block.sort_unstable();
        assert_eq!(by_block, walked(&v));
    }
    let (v, mut bounds) = by_rows();
    bounds[0] = 5;
    assert!(
        UnsplitView::for_bytes(&v, &bounds).is_none(),
        "a cut block of rows"
    );
    let (mut v, bounds) = by_rows();
    drop(v.guards.remove(1));
    assert!(
        UnsplitView::for_bytes(&v, &bounds).is_none(),
        "one guard of the rows' pair is missing"
    );
}
