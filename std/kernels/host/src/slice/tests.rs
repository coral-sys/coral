//! Two GPUs' parts of a matrix put back together are the matrix; a part read one row off or handed
//! the other GPU's part differs; a row of several sections is cut by a run of each; each refusal is
//! named.
use coral_collections::pieces::BytePieces;
use super::{slice_into, SliceRun, HostSlice, SliceErr};

/// A `rows x cols` matrix of one-byte elements, element `(r, c)` = `r * cols + c`.
fn matrix(rows: usize, cols: usize) -> Vec<u8> {
    (0..rows * cols).map(|x| x as u8).collect()
}

fn part(src: &[u8], s: &HostSlice) -> Result<Vec<u8>, SliceErr> {
    let mut dst = vec![0xAA; 3];
    slice_into(&BytePieces::one(src), s, &mut dst).map(|()| dst)
}

/// Columns `first .. first + count` of each row of a `rows x columns` one-byte matrix.
fn cut(rows: usize, columns: usize, first: usize, count: usize) -> HostSlice {
    HostSlice {
        rows,
        columns,
        runs: vec![SliceRun {
            section: columns,
            first,
            count,
        }],
        width: 1,
    }
}

/// Of each of `rows` rows, the runs `(section, first, count)`; the row is as long as `columns`
/// says.
fn runs(rows: usize, columns: usize, runs: &[(usize, usize, usize)], width: usize) -> HostSlice {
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

/// **Two GPUs' row parts and column parts of a 4 x 6 matrix put back together are the matrix**:
/// rows `0..2` and `2..4` (one row of 24 elements, halves) concatenate to it; columns `0..3` and
/// `3..6` of every row interleave to it.
#[test]
fn two_gpus_parts_reassemble_the_matrix() {
    let w = matrix(4, 6);
    let (r0, r1) = (
        part(&w, &cut(1, 24, 0, 12)).unwrap(),
        part(&w, &cut(1, 24, 12, 12)).unwrap(),
    );
    assert_eq!([r0, r1].concat(), w);
    let (c0, c1) = (
        part(&w, &cut(4, 6, 0, 3)).unwrap(),
        part(&w, &cut(4, 6, 3, 3)).unwrap(),
    );
    let back: Vec<u8> = (0..4)
        .flat_map(|r| [&c0[r * 3..r * 3 + 3], &c1[r * 3..r * 3 + 3]].concat())
        .collect();
    assert_eq!(back, w);
}

/// **Wider elements move whole**: two-byte elements, columns 1..3 of a 2 x 4 matrix.
#[test]
fn two_byte_elements_move_whole() {
    let w: Vec<u8> = (0..2 * 4 * 2).map(|x| x as u8).collect();
    let s = runs(2, 4, &[(4, 1, 2)], 2);
    assert_eq!(part(&w, &s).unwrap(), [2, 3, 4, 5, 10, 11, 12, 13]);
}

/// **Negative controls**: a column part read one row off (the next row's columns) and GPU 1 handed
/// GPU 0's part are not the right part.
#[test]
fn a_part_one_row_off_or_of_the_other_gpu_differs() {
    let w = matrix(4, 6);
    let right = part(&w, &cut(4, 6, 3, 3)).unwrap();
    let off: Vec<u8> = (0..3)
        .flat_map(|r| w[(r + 1) * 6 + 3..(r + 1) * 6 + 6].to_vec())
        .collect();
    assert_ne!(right[..9].to_vec(), off);
    assert_ne!(right, part(&w, &cut(4, 6, 0, 3)).unwrap());
}

/// **Each refusal by name**: a run past its section, an empty run, sections that are more or less
/// than a row or none, no row, an element of no byte, a size that overflows, a source of the wrong
/// length.
#[test]
fn each_refusal_by_name() {
    let w = matrix(4, 6);
    assert_eq!(part(&w, &cut(4, 6, 4, 3)), Err(SliceErr::PastSection(0)));
    assert_eq!(part(&w, &cut(4, 6, 0, 7)), Err(SliceErr::PastSection(0)));
    // In the row, but past its section.
    assert_eq!(
        part(&w, &runs(4, 6, &[(2, 0, 1), (2, 1, 2), (2, 0, 1)], 1)),
        Err(SliceErr::PastSection(1))
    );
    assert_eq!(
        part(&w, &runs(4, 6, &[(2, 0, 1), (2, 1, 0), (2, 0, 1)], 1)),
        Err(SliceErr::EmptyRun(1))
    );
    for sections in [&[(2, 0, 1), (2, 0, 1)][..], &[(2, 0, 1), (5, 0, 1)], &[]] {
        assert_eq!(
            part(&w, &runs(4, 6, sections, 1)),
            Err(SliceErr::Sections),
            "{sections:?}"
        );
    }
    assert_eq!(part(&[], &cut(0, 6, 0, 1)), Err(SliceErr::Nothing));
    assert_eq!(
        part(&[], &runs(4, 6, &[(6, 0, 1)], 0)),
        Err(SliceErr::Nothing)
    );
    assert_eq!(part(&w, &cut(usize::MAX, 6, 0, 1)), Err(SliceErr::Size));
    assert_eq!(part(&w, &cut(4, 5, 0, 1)), Err(SliceErr::Source));
}

/// **A run of each section, one after another, in each row**: two rows of sections 1, 3 and 2 wide.
#[test]
fn a_run_of_each_section_stands_behind_the_one_before() {
    let w = matrix(2, 6);
    assert_eq!(
        part(&w, &runs(2, 6, &[(1, 0, 1), (3, 1, 2), (2, 1, 1)], 1)).unwrap(),
        [0, 2, 3, 5, 6, 8, 9, 11]
    );
}

/// Numbers of two bytes: the rows of `[q | k | v]` in Qwen3.6's recurrent layer, 2,048 numbers
/// each.
const HIDDEN: usize = 2048;
/// The rows of q, k and v.
const QKV: [usize; 3] = [2048, 2048, 4096];

/// **What each of two GPUs gets of Qwen3.6's `[q | k | v]`**, as one row of 8,192 x 2,048 numbers
/// of two bytes, against rows picked by hand: half of q's, half of k's, half of v's. Neither half
/// of the whole is that.
#[test]
fn two_gpus_get_their_rows_of_q_k_and_v() {
    let rows: usize = QKV.iter().sum();
    // Each number tells its row and its place in it.
    let weight: Vec<u8> = (0..rows * HIDDEN)
        .flat_map(|x| ((x / HIDDEN * 7 + x % HIDDEN * 3) as u16).to_le_bytes())
        .collect();
    let row = |r: usize| &weight[r * HIDDEN * 2..(r + 1) * HIDDEN * 2];
    for gpu in [0, 1] {
        let of = QKV.map(|n| (n * HIDDEN, gpu * n / 2 * HIDDEN, n / 2 * HIDDEN));
        let got = part(&weight, &runs(1, rows * HIDDEN, &of, 2)).unwrap();
        let (q, k, v) = (gpu * 1024, 2048 + gpu * 1024, 4096 + gpu * 2048);
        let want: Vec<u8> = (q..q + 1024)
            .chain(k..k + 1024)
            .chain(v..v + 2048)
            .flat_map(row)
            .copied()
            .collect();
        assert!(got == want, "GPU {gpu}");
        assert!(
            got != weight[gpu * weight.len() / 2..(gpu + 1) * weight.len() / 2],
            "GPU {gpu}: one run of the whole"
        );
    }
}

/// **A copy is the whole array**, byte for byte.
#[test]
fn a_copy_is_the_whole_array() {
    let w = matrix(3, 5);
    assert_eq!(part(&w, &HostSlice::copy(15, 1)).unwrap(), w);
    let wide: Vec<u8> = (0..24).collect();
    assert_eq!(part(&wide, &HostSlice::copy(6, 4)).unwrap(), wide);
}

/// **Throughput on a 1 GiB weight** (run with `--ignored --release`): GPU 1's half of the columns
/// of an 8192 x 65536 matrix of two-byte elements, the strided case.
#[test]
#[ignore]
fn throughput_on_one_gib() {
    let (rows, columns, width) = (8192, 65536, 2);
    let w: Vec<u8> = (0..rows * columns * width).map(|x| x as u8).collect();
    let s = runs(rows, columns, &[(columns, columns / 2, columns / 2)], width);
    let mut dst = Vec::with_capacity(rows * columns / 2 * width);
    // The first pass touches the destination's pages; the second is the copy alone.
    slice_into(&BytePieces::one(&w), &s, &mut dst).unwrap();
    let start = std::time::Instant::now();
    slice_into(&BytePieces::one(&w), &s, &mut dst).unwrap();
    let secs = start.elapsed().as_secs_f64();
    println!(
        "slice_into: {} MiB in {:.3} s = {:.2} GB/s",
        dst.len() >> 20,
        secs,
        dst.len() as f64 / secs / 1e9
    );
    assert_eq!(dst[0], w[columns]);
}
