//! The bytes of a view with a guard word: item `i` of `n` live rows reads `f32` elements `x[i][e]`
//! where `keep[i] >= 1`. Allocation 0 holds `x` and `keep` in two tiles; allocation 1 holds `y`.
use super::*;
use coral_plan_ir::data::{AllocData, BufferData, WordData};
use coral_plan_ir::ids::ParamIx;
use coral_plan_analysis::args::DeviceAddr;
use coral_spec::model::value::WordKindData;

/// Parameters: rows in the launch, live rows.
const ROWS: u64 = 0;
const LIVE: u64 = 1;
const COLS: i64 = 3;

/// The arguments and the memory that a view is read at: each allocation in a region of its own, and
/// the words of `keep`.
struct Placed {
    args: RealArgs,
    bytes: ByteMemory,
}

impl Placed {
    fn of(f: &FrameData, ints: &[i64], keep: &[i32]) -> Placed {
        let spans = frame_sizes(f, ints).expect("sizes").spans;
        let at = |(b, (lo, _)): (&BufferData, &(i64, i64))| DeviceAddr {
            device: 0,
            offset: ((b.alloc + 1) << 44) + *lo as u64,
        };
        let base: Vec<DeviceAddr> = f.buffers.iter().zip(&spans).map(at).collect();
        let mut bytes = ByteMemory::empty();
        if !keep.is_empty() {
            bytes.replace(base[1], keep.iter().flat_map(|x| x.to_le_bytes()).collect());
        }
        Placed {
            args: RealArgs {
                ints: ints.to_vec(),
                base,
            },
            bytes,
        }
    }
}

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: Vec::new(),
    }
}

fn affine(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: Vec::new(),
    }
}

/// `[item, member, element]` over the live rows, one member, in buffer `b`.
fn view(b: u64, guards: Vec<AffineData>) -> ViewData {
    let at = || CellData {
        buffer: BufferIx(b),
        offset: affine(lin(
            0,
            vec![(4 * COLS, VarData::Dim(0)), (4, VarData::Dim(2))],
        )),
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![
            lin(0, vec![(1, VarData::Param(ParamIx(LIVE)))]),
            lin(1, vec![]),
            lin(COLS, vec![]),
        ],
        guards,
        cells: vec![at()],
        write_units: vec![at()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// `keep[item] >= 1`.
fn kept() -> AffineData {
    let w = WordData {
        buffer: BufferIx(1),
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear: lin(-1, vec![]),
        words: vec![(1, w)],
    }
}

fn frame() -> FrameData {
    let rows = |k| lin(0, vec![(k, VarData::Param(ParamIx(ROWS)))]);
    let buffer = |alloc, first| BufferData {
        alloc,
        first,
        count: 1,
    };
    FrameData {
        params: vec![(1, 64), (0, 64)],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![rows(4 * COLS), rows(4)],
            },
            AllocData {
                device: 0,
                tiles: vec![rows(4 * COLS)],
            },
        ],
        buffers: vec![buffer(0, 0), buffer(0, 1), buffer(1, 0)],
    }
}

/// **A port never has a member where its count is the number 0**, and not where a word, a parameter
/// or a coordinate may make it 0 at some step.
#[test]
fn a_port_that_never_has_a_member_says_so_by_a_number() {
    let port = |members| PortData {
        view: view(0, vec![]),
        members,
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let count = |constant, terms| affine(lin(constant, terms));
    assert!(never_has_a_member(&port(count(0, vec![]))));
    let flag = AffineData {
        words: kept().words,
        ..count(0, vec![])
    };
    let live = count(0, vec![(1, VarData::Param(ParamIx(LIVE)))]);
    for members in [
        flag,
        live,
        count(1, vec![]),
        count(0, vec![(1, VarData::Dim(0))]),
    ] {
        assert!(!never_has_a_member(&port(members)));
    }
}

/// **A port whose count has the row's own place in it grows with its rows**; one by a word, a
/// number or a parameter does not, and neither one that shrinks.
#[test]
fn a_port_that_grows_with_its_rows_says_so_by_the_rows_place() {
    let port = |members| PortData {
        view: view(0, vec![]),
        members,
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let count = |terms| affine(lin(1, terms));
    let last = AffineData {
        words: kept().words,
        ..count(vec![(1, VarData::Dim(0))])
    };
    assert!(
        grows_with_its_row(&port(count(vec![(1, VarData::Dim(0))])))
            && grows_with_its_row(&port(last))
    );
    let live = count(vec![(1, VarData::Param(ParamIx(LIVE)))]);
    let other = count(vec![(1, VarData::Dim(1))]);
    for members in [
        kept(),
        live,
        other,
        count(vec![]),
        count(vec![(-1, VarData::Dim(0))]),
    ] {
        assert!(!grows_with_its_row(&port(members)));
    }
}

#[test]
fn view_bytes_are_merged_runs_inside_the_buffers() {
    let f = frame();
    let p = Placed::of(&f, &[3, 2], &[0, 1]); // row 0 is dropped
    let of = |v: &ViewData, u| {
        view_bytes(&f, v, &p.args, &p.bytes, u).map(|r| {
            r.iter()
                .map(|r| (r.buffer.0, r.start, r.end))
                .collect::<Vec<_>>()
        })
    };
    let x = &view(0, vec![kept()]);
    assert_eq!(of(x, Units::Cells).unwrap(), [(0, 12, 24)]);
    assert_eq!(of(x, Units::Words).unwrap(), [(1, 0, 8)]); // also the word of the dropped row
                                                           // One run per kept row; the dropped row
                                                           // is absent. Two cells a point, or
                                                           // elements 8 bytes apart, are no run.
    let runs = |v: &ViewData, first| {
        let r = view_runs(&f, v, &p.args, &p.bytes, first).unwrap();
        r.iter()
            .map(|r| {
                (
                    r.at.x.clone(),
                    r.n,
                    r.cells.iter().map(|c| c.start).collect(),
                )
            })
            .collect::<Vec<_>>()
    };
    let one = |x: [i64; 3], n: usize, starts: &[u64]| (x.to_vec(), n, starts.to_vec());
    assert_eq!(runs(x, false), [one([1, 0, 0], 3, &[12])]);
    assert_eq!(runs(&view(0, vec![]), true), [one([0, 0, 0], 3, &[0])]);
    let mut two = view(0, vec![kept()]);
    two.cells.push(view(0, vec![]).cells.remove(0));
    assert_eq!(
        runs(&two, false),
        [0, 1, 2].map(|e| one([1, 0, e], 1, &[12 + 4 * e as u64; 2]))
    );
    let mut apart = view(0, vec![]);
    apart.cells[0].offset = affine(lin(0, vec![(8, VarData::Dim(2))]));
    assert_eq!(
        runs(&apart, true),
        [0, 1, 2].map(|e| one([0, 0, e], 1, &[8 * e as u64]))
    );
    // Elements 8 bytes apart are not one run; a run that ends past the buffer is refused.
    let step = |coef| {
        let mut v = view(2, vec![]);
        v.write_units[0].offset =
            affine(lin(0, vec![(0, VarData::Dim(0)), (coef, VarData::Dim(2))]));
        of(&v, Units::WriteUnits)
    };
    assert_eq!(step(8).unwrap(), [(2, 0, 4), (2, 8, 12), (2, 16, 20)]);
    assert!(step(17).unwrap_err().contains("leaves buffer 2"));
}

/// A last coordinate that a guard reads (as the KV write's row in a page, tied to the slot) moves
/// the run onto the element, which only the cell reads: the same bytes as walking every element,
/// one range a kept row.
#[test]
fn a_run_moves_along_the_element_when_a_guard_reads_the_last_coordinate() {
    let f = frame();
    let p = Placed::of(&f, &[3, 2], &[0, 1]); // row 0 is dropped
    let pinned = |step: i64| {
        let mut v = view(0, vec![kept(), affine(lin(0, vec![(-1, VarData::Dim(3))]))]);
        v.rank = 4;
        v.bounds.push(lin(4, vec![]));
        v.cells[0].offset = affine(lin(
            0,
            vec![(4 * COLS, VarData::Dim(0)), (step, VarData::Dim(2))],
        ));
        let found = view_bytes(&f, &v, &p.args, &p.bytes, Units::Cells).unwrap();
        found
            .iter()
            .map(|r| (r.buffer.0, r.start, r.end))
            .collect::<Vec<_>>()
    };
    assert_eq!(pinned(4), [(0, 12, 24)]);
    // Elements 4 bytes wide 8 apart: no single run; each element is its own range.
    assert_eq!(pinned(8), [(0, 12, 16), (0, 20, 24), (0, 28, 32)]);
}

#[test]
fn index_words_are_visited_once_per_value_they_can_take() {
    // 2^40 elements a row: walking them would not end. The guard word depends on the item alone.
    let f = frame();
    let p = Placed::of(&f, &[3, 2], &[1, 1]);
    let words = |guards| {
        let mut v = view(0, guards);
        v.bounds[2] = lin(1 << 40, vec![]);
        let found = view_bytes(&f, &v, &p.args, &p.bytes, Units::Words).unwrap();
        found
            .iter()
            .map(|r| (r.buffer.0, r.start, r.end))
            .collect::<Vec<_>>()
    };
    assert_eq!(words(vec![kept()]), [(1, 0, 8)]);
    assert_eq!(words(vec![]), []);
}

/// A view that keeps no point of `bounds` out, and whose guards read a word at each of `indices`.
fn words_at(bounds: Vec<i64>, indices: Vec<LinearData>) -> ViewData {
    let word = |index| WordData {
        buffer: BufferIx(1),
        index,
        kind: WordKindData::I32,
    };
    let guard = |index| AffineData {
        linear: lin(0, vec![]),
        words: vec![(1, word(index))],
    };
    ViewData {
        rank: bounds.len() as u64,
        bounds: bounds.into_iter().map(|b| lin(b, vec![])).collect(),
        guards: indices.into_iter().map(guard).collect(),
        cells: vec![],
        write_units: vec![],
        ..view(0, vec![])
    }
}

/// **The bytes of a view's words are those of a walk of its whole box**, at every point of which
/// each word is looked at: over random boxes, some of them empty, also in a coordinate that no word
/// reads, and words that read none, one or several of the coordinates. A word outside its buffer is
/// refused by both.
#[test]
fn a_views_words_are_those_of_a_walk_of_its_whole_box() {
    let f = frame();
    let p = Placed::of(&f, &[24, 24], &[]);
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut below = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n) as i64
    };
    let (mut found, mut refused, mut empty, mut unread) = (0, 0, 0, 0);
    for k in 0..2000 {
        let rank = 1 + below(3) as usize;
        let bounds: Vec<i64> = (0..rank).map(|_| below(6)).collect();
        let indices: Vec<LinearData> = (0..1 + below(3))
            .map(|_| {
                lin(
                    below(12),
                    (0..rank as u64)
                        .map(|d| (below(4), VarData::Dim(d)))
                        .collect(),
                )
            })
            .collect();
        let v = words_at(bounds.clone(), indices.clone());
        let mut want = Ok(BTreeSet::new());
        each_point(&bounds, &mut |pt| {
            for index in &indices {
                match (linear_at(&p.args, pt, index).expect("a value"), &mut want) {
                    (i @ 0..24, Ok(bytes)) => bytes.extend(4 * i as u64..4 * i as u64 + 4),
                    (0..24, Err(())) => {}
                    (_, want) => *want = Err(()),
                }
            }
            Ok(())
        })
        .expect("walks");
        let got = view_bytes(&f, &v, &p.args, &p.bytes, Units::Words);
        match &want {
            Err(()) => refused += 1,
            Ok(bytes) if bytes.is_empty() => {
                empty += 1;
                // The box is empty in a coordinate that no word reads.
                unread += usize::from(
                    (0..rank).any(|d| bounds[d] == 0 && !indices.iter().any(|i| reads(i, d))),
                );
            }
            Ok(_) => found += 1,
        }
        let got = got
            .map(|all| {
                all.iter()
                    .flat_map(|r| r.start..r.end)
                    .collect::<BTreeSet<u64>>()
            })
            .map_err(|_| ());
        assert_eq!(got, want, "view {k}, bounds {bounds:?}");
    }
    let seen = [found, refused, empty, unread];
    assert!(
        seen.iter()
            .zip([500, 50, 200, 50])
            .all(|(n, least)| *n > least),
        "words, refused, empty, unread: {seen:?}"
    );
}

/// A fact that compares two rows reads the word of each: over a million rows their pairs would not
/// end.
#[test]
fn the_words_of_two_rows_are_two_walks() {
    const N: i64 = 1 << 20;
    let f = frame();
    let p = Placed::of(&f, &[N, N], &[]);
    let v = words_at(
        vec![N, N],
        vec![
            lin(0, vec![(1, VarData::Dim(0))]),
            lin(0, vec![(1, VarData::Dim(1))]),
        ],
    );
    let found = view_bytes(&f, &v, &p.args, &p.bytes, Units::Words).unwrap();
    assert_eq!(
        found,
        [BufRange {
            buffer: BufferIx(1),
            start: 0,
            end: 4 * N as u64
        }]
    );
}

/// A pool of pages of `CELLS` rows, `WIDE` numbers of 4 bytes each, and the page words of one
/// request.
const CELLS: i64 = 64;
const WIDE: i64 = 2;

/// Item `r` of `rows` reads the kept rows `0 ..= before + r` of its request through the page words,
/// and with `gap` bytes left between two rows of a page.
fn paged(rows: i64, before: i64, gap: i64, words: &[i32]) -> (FrameData, Placed, ViewData) {
    let pages = words.len() as i64;
    let row = 4 * WIDE + gap;
    let one = |bytes: i64| AllocData {
        device: 0,
        tiles: vec![lin(bytes, vec![])],
    };
    let buffer = |alloc| BufferData {
        alloc,
        first: 0,
        count: 1,
    };
    let f = FrameData {
        params: vec![],
        allocs: vec![one(pages * CELLS * row), one(4 * pages)],
        buffers: vec![buffer(0), buffer(1)],
    };
    let placed = Placed::of(&f, &[], words);
    let dim = |by: i64, d: u64| (by, VarData::Dim(d));
    let page = WordData {
        buffer: BufferIx(1),
        index: lin(0, vec![dim(1, 3)]),
        kind: WordKindData::I32,
    };
    let offset = AffineData {
        linear: lin(0, vec![dim(row, 4), dim(4, 2)]),
        words: vec![(CELLS * row, page)],
    };
    let v = ViewData {
        rank: 5,
        bounds: [rows, CELLS * pages, WIDE, pages, CELLS]
            .map(|b| lin(b, vec![]))
            .to_vec(),
        guards: vec![
            affine(lin(before, vec![dim(1, 0), dim(-1, 1)])),
            affine(lin(0, vec![dim(CELLS, 3), dim(1, 4), dim(-1, 1)])),
            affine(lin(0, vec![dim(-CELLS, 3), dim(-1, 4), dim(1, 1)])),
        ],
        cells: vec![CellData {
            buffer: BufferIx(0),
            offset,
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    };
    (f, placed, v)
}

/// The bytes of rows `0 .. keys` of the request, each number by itself.
fn counted(keys: i64, gap: i64, words: &[i32]) -> Vec<BufRange> {
    let row = 4 * WIDE + gap;
    let mut out = Merged::default();
    let mut all: Vec<i64> = (0..keys)
        .map(|k| (i64::from(words[(k / CELLS) as usize]) * CELLS + k % CELLS) * row)
        .collect();
    all.sort_unstable();
    for at in all {
        (0..WIDE)
            .for_each(|e| out.add((BufferIx(0), (at + 4 * e) as u64, (at + 4 * e + 4) as u64)));
    }
    out.finish()
        .into_iter()
        .map(|(buffer, start, end)| BufRange { buffer, start, end })
        .collect()
}

/// Every number of the runs by itself, in their order: the point's item, and its bytes.
fn one_by_one<'r>(runs: impl Iterator<Item = &'r PointRun>) -> Vec<(i64, u64)> {
    runs.flat_map(|r| (0..r.n as u64).map(|k| (r.at.x[0], r.cells[0].start + 4 * k)))
        .collect()
}

/// **The bytes of a paged view are those of its points**, whether its pages stand in order or not
/// and its rows side by side or not; and its runs along the keys of a page give the numbers of
/// [`view_runs`], in its order.
#[test]
fn the_keys_of_a_page_are_one_run() {
    for words in [vec![0, 1, 2, 3], vec![2, 0, 3, 1], vec![3, 2, 1, 0]] {
        for (rows, before, gap) in [
            (1, 0, 0),
            (3, 62, 0),
            (5, 130, 0),
            (7, 190, 4),
            (70, 60, 0),
            (1, 255, 8),
        ] {
            let (f, p, v) = paged(rows, before, gap, &words);
            let what = format!("{words:?}, {rows} rows behind {before}, {gap} bytes between");
            assert_eq!(
                view_bytes(&f, &v, &p.args, &p.bytes, Units::Cells),
                Ok(counted(before + rows, gap, &words)),
                "{what}"
            );
            let points = view_runs(&f, &v, &p.args, &p.bytes, false).unwrap();
            let runs = view_stretches(&f, &v, &p.args, &p.bytes, &[0]).unwrap();
            assert_eq!(
                one_by_one(runs.iter().map(|r| &r.0)),
                one_by_one(points.iter()),
                "{what}"
            );
            assert!(
                gap > 0 || runs.len() < points.len() || points.len() <= 2,
                "{what}: {} runs of {} points",
                runs.len(),
                points.len()
            );
            // As strips, a page of keys is one, with a gap between them or without.
            let strips = view_strips(&f, &v, &p.args, &p.bytes, &[0]).unwrap();
            let each = strips.iter().flat_map(|s| {
                let (cell, by) = &s.cells[0];
                let run = move |t: i64| {
                    (0..s.n as u64)
                        .map(move |k| (s.at.x[0], cell.start.wrapping_add_signed(t * by) + 4 * k))
                };
                (0..s.times as i64).flat_map(run)
            });
            assert_eq!(
                each.collect::<Vec<_>>(),
                one_by_one(points.iter()),
                "{what}"
            );
            let pages: i64 = (0..rows).map(|r| (before + r + CELLS) / CELLS).sum();
            assert_eq!(
                strips.len() as i64,
                pages,
                "{what}: a strip for each page of each row"
            );
            // A run's last point is that of its last key.
            assert!(
                gap > 0
                    || runs
                        .iter()
                        .all(|(r, last)| (last.x[1] - r.at.x[1] + 1) * WIDE == r.n as i64),
                "{what}"
            );
        }
    }
}

/// The keys that rows read of their requests, as an attention names them: row `t` belongs to the
/// request `r` with `starts[r] <= t < starts[r + 1]`, and reads the positions `j` up to its own,
/// `lens[r] - starts[r + 1] + t`, or with a `window` the last so many of them. Position `j` lies in
/// place `j % CELLS` of the page `table[r * slots + j / CELLS]`. The words stand one behind the
/// other in buffer 1. Coordinates: `t`, `j`, `r`, the page, the place.
fn attended(
    starts: &[i32],
    lens: &[i32],
    slots: usize,
    window: Option<i64>,
) -> (FrameData, Placed, ViewData) {
    attended_on(CELLS, starts, lens, slots, window)
}

/// [`attended`] over pages of `cells` places.
fn attended_on(
    cells: i64,
    starts: &[i32],
    lens: &[i32],
    slots: usize,
    window: Option<i64>,
) -> (FrameData, Placed, ViewData) {
    let reqs = lens.len();
    assert_eq!(starts.len(), reqs + 1);
    let table: Vec<i32> = (0..reqs * slots)
        .map(|k| ((k * 7 + 3) % (reqs * slots)) as i32)
        .collect();
    let words = [starts, lens, &table[..]].concat();
    let one = |bytes: i64| AllocData {
        device: 0,
        tiles: vec![lin(bytes, vec![])],
    };
    let buffer = |alloc| BufferData {
        alloc,
        first: 0,
        count: 1,
    };
    let f = FrameData {
        params: vec![],
        allocs: vec![
            one(4 * cells * table.len() as i64),
            one(4 * words.len() as i64),
        ],
        buffers: vec![buffer(0), buffer(1)],
    };
    let placed = Placed::of(&f, &[], &words);
    let dim = |by: i64, d: u64| (by, VarData::Dim(d));
    let word = |from: usize, terms| WordData {
        buffer: BufferIx(1),
        index: lin(from as i64, terms),
        kind: WordKindData::I32,
    };
    let (lens_at, table_at) = (reqs + 1, 2 * reqs + 1);
    let last = |by: i64| {
        vec![
            (by, word(lens_at, vec![dim(1, 2)])),
            (-by, word(1, vec![dim(1, 2)])),
        ]
    };
    let mut guards = vec![
        AffineData {
            linear: lin(0, vec![dim(1, 0)]),
            words: vec![(-1, word(0, vec![dim(1, 2)]))],
        },
        AffineData {
            linear: lin(-1, vec![dim(-1, 0)]),
            words: vec![(1, word(1, vec![dim(1, 2)]))],
        },
        AffineData {
            linear: lin(0, vec![dim(1, 0), dim(-1, 1)]),
            words: last(1),
        },
        affine(lin(0, vec![dim(cells, 3), dim(1, 4), dim(-1, 1)])),
        affine(lin(0, vec![dim(-cells, 3), dim(-1, 4), dim(1, 1)])),
    ];
    guards.extend(window.map(|w| AffineData {
        linear: lin(w - 1, vec![dim(-1, 0), dim(1, 1)]),
        words: last(-1),
    }));
    let page = word(table_at, vec![dim(slots as i64, 2), dim(1, 3)]);
    let offset = AffineData {
        linear: lin(0, vec![dim(4, 4)]),
        words: vec![(4 * cells, page)],
    };
    let rows = i64::from(starts[reqs]);
    let v = ViewData {
        rank: 5,
        bounds: [rows, cells * slots as i64, reqs as i64, slots as i64, cells]
            .map(|b| lin(b, vec![]))
            .to_vec(),
        guards,
        cells: vec![CellData {
            buffer: BufferIx(0),
            offset,
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    };
    (f, placed, v)
}

/// **The furthest row of each request is walked for all of its rows, and the bytes are those of
/// every point by itself**, over requests of no row, one row and several, with a window and
/// without. A window begins later for a later row, so there no row covers another. **Planted**:
/// where an earlier row reaches further it is walked too, and where a cell reads the row each is.
#[test]
fn the_furthest_row_of_a_request_is_walked_for_all() {
    let bytes_by_point = |f: &FrameData, p: &Placed, v: &ViewData| {
        let sizes = frame_sizes(f, &p.args.ints).expect("sizes");
        let eval = Eval {
            sizes: &sizes,
            args: &p.args,
            mem: &p.bytes,
        };
        let bounds = eval.bounds(v).expect("bounds");
        let mut out = Merged::default();
        each_point(&bounds, &mut |pt| {
            if eval.holds(pt, &v.guards)? {
                out.add(eval.cell(pt, &v.cells[0])?);
            }
            Ok(())
        })
        .expect("each point has its place");
        let all = out
            .finish()
            .into_iter()
            .map(|(buffer, start, end)| BufRange { buffer, start, end });
        let left_out: Vec<i64> = covered::covered(&eval, &bounds, &v.guards, &v.cells)
            .into_iter()
            .collect();
        (all.collect::<Vec<_>>(), left_out)
    };
    let slots = 3;
    for (starts, lens, others) in [
        (vec![0, 4], vec![2 * CELLS as i32], vec![0, 1, 2]),
        (
            vec![0, 1, 1, 6],
            vec![1, 2, 3 * CELLS as i32 - 1],
            vec![1, 2, 3, 4],
        ),
        (
            vec![0, 3, 4, 6],
            vec![3, CELLS as i32 + 1, 2 * CELLS as i32],
            vec![0, 1, 4],
        ),
        (vec![0, 1], vec![5], vec![]),
    ] {
        for window in [None, Some(2)] {
            let (f, p, v) = attended(&starts, &lens, slots, window);
            let (all, left_out) = bytes_by_point(&f, &p, &v);
            assert!(!all.is_empty());
            assert_eq!(
                view_bytes(&f, &v, &p.args, &p.bytes, Units::Cells),
                Ok(all),
                "{starts:?} {lens:?} {window:?}"
            );
            assert_eq!(
                left_out,
                if window.is_none() {
                    others.clone()
                } else {
                    vec![]
                },
                "{starts:?}, {window:?}"
            );
        }
    }
    let (starts, lens) = ([0, 4], [2 * CELLS as i32]);
    // An earlier row reaches further: `t` counts the other way.
    let (f, p, mut v) = attended(&starts, &lens, slots, None);
    v.guards[2].linear = lin(-3, vec![(-1, VarData::Dim(0)), (-1, VarData::Dim(1))]);
    v.guards[2].words[1].0 = 1;
    let (all, left_out) = bytes_by_point(&f, &p, &v);
    assert_eq!(
        (
            view_bytes(&f, &v, &p.args, &p.bytes, Units::Cells),
            left_out
        ),
        (Ok(all), vec![])
    );
    // A cell of the row's own.
    let (f, p, mut v) = attended(&[0, 3], &lens, slots, None);
    v.cells[0]
        .offset
        .linear
        .terms
        .push((4 * CELLS, VarData::Dim(0)));
    v.cells[0].offset.words.clear();
    let (all, left_out) = bytes_by_point(&f, &p, &v);
    assert_eq!(
        (
            view_bytes(&f, &v, &p.args, &p.bytes, Units::Cells),
            left_out
        ),
        (Ok(all), vec![])
    );
}

/// **A row that is told by a later one of its request has the first points of that one, and as many
/// as its own walk finds**: over requests of no row, one row and several, whose keys lie side by
/// side in a page or apart, so that a run ends in the middle of a page or with each key.
/// **Planted**: a window, of which a later row has not all of an earlier one's, and rows that reach
/// the less far the later they come, are walked one by one; and so are rows of which a later one
/// has more in front, whose points are its last ones.
#[test]
fn a_nested_row_has_the_first_points_of_a_later_one() {
    let slots = 3;
    let texts = [
        (vec![0, 4], vec![2 * CELLS as i32]),
        (vec![0, 1, 1, 6], vec![1, 2, 3 * CELLS as i32 - 1]),
        (
            vec![0, 3, 4, 6],
            vec![3, CELLS as i32 + 1, 2 * CELLS as i32],
        ),
    ];
    // By item its bytes, in the order of its points.
    let by_item = |all: &[(PointRun, Coords)]| -> BTreeMap<i64, Vec<u64>> {
        let mut out: BTreeMap<i64, Vec<u64>> = BTreeMap::new();
        for (run, _) in all {
            let each = (run.cells[0].start..run.cells[0].end).step_by(4);
            out.entry(run.at.x[0]).or_default().extend(each);
        }
        out
    };
    let mut told = 0;
    for (starts, lens) in &texts {
        for (window, apart, reach) in [
            (None, false, "up to its own"),
            (None, true, "up to its own"),
            (Some(2), false, "up to its own"),
            (None, false, "fewer for a later row"),
            (None, false, "the last ones"),
        ] {
            let what = format!("{starts:?} {lens:?} {window:?}, apart {apart}, {reach}");
            let (f, p, mut v) = attended(starts, lens, slots, window);
            if apart {
                // A key of one byte every two.
                v.cells[0].offset.linear = lin(0, vec![(2, VarData::Dim(4))]);
                v.cells[0].width = 1;
            }
            let of_row = &mut v.guards[2];
            if reach == "fewer for a later row" {
                of_row.linear = lin(-3, vec![(-1, VarData::Dim(0)), (-1, VarData::Dim(1))]);
                of_row.words[1].0 = 1;
            } else if reach == "the last ones" {
                let last = -CELLS * slots as i64;
                of_row.linear = lin(last, vec![(1, VarData::Dim(0)), (1, VarData::Dim(1))]);
            }
            let all = view_stretches(&f, &v, &p.args, &p.bytes, &[0]).expect("each row");
            let (some, nested) =
                view_stretches_nested(&f, &v, &p.args, &p.bytes, &[0]).expect("some rows");
            let (all, mut some) = if apart {
                let bytes = |x: &[(PointRun, Coords)]| {
                    let mut out: BTreeMap<i64, Vec<u64>> = BTreeMap::new();
                    for (run, _) in x {
                        out.entry(run.at.x[0]).or_default().push(run.cells[0].start);
                    }
                    out
                };
                (bytes(&all), bytes(&some))
            } else {
                (by_item(&all), by_item(&some))
            };
            told += nested.len();
            for Nested { item, of, points } in &nested {
                assert!(!some.contains_key(item), "{what}: {item} is told twice");
                let first = some[of][..usize::try_from(*points).expect("small")].to_vec();
                assert!(some.insert(*item, first).is_none());
            }
            assert_eq!(some, all, "{what}");
            let several = starts.windows(2).any(|w| w[1] - w[0] > 1);
            assert_eq!(
                !nested.is_empty(),
                several && window.is_none() && reach == "up to its own",
                "{what}: {nested:?}"
            );
        }
    }
    assert!(told > 10, "{told}");
}

/// **Rows whose reach is a word of their own are compared as those that count from their request's
/// length**: `ends[t]` is one behind the last position that row `t` reads, the same for all rows of
/// a picture. That guard ties the row to the position by a plain term and to nothing else, and the
/// position is no coordinate to compare rows by: the 2,048 rows of a text of 131,056 tokens have
/// 268 million pairs with it.
#[test]
fn rows_that_end_by_a_word_of_their_own_are_told_by_the_furthest() {
    let grouped = |starts: &[i32], lens: &[i32], slots: usize, ends: &[i32]| {
        let (mut f, _, mut v) = attended(starts, lens, slots, None);
        let reqs = lens.len();
        let table = (0..reqs * slots).map(|k| ((k * 7 + 3) % (reqs * slots)) as i32);
        let mut words = [starts, lens].concat();
        words.extend(table);
        let at = words.len() as i64;
        words.extend(ends);
        f.allocs[1].tiles = vec![lin(4 * words.len() as i64, vec![])];
        let end = WordData {
            buffer: BufferIx(1),
            index: lin(at, vec![(1, VarData::Dim(0))]),
            kind: WordKindData::I32,
        };
        v.guards[2] = AffineData {
            linear: lin(-1, vec![(-1, VarData::Dim(1))]),
            words: vec![(1, end)],
        };
        let p = Placed::of(&f, &[], &words);
        (f, p, v)
    };
    // The second request's rows 3 to 5 are a picture that ends at its 70th position; the row before
    // stands alone, and the one behind too.
    let (starts, lens, ends) = ([0, 2, 7], [5, 71], [4, 5, 67, 70, 70, 70, 71]);
    let (f, p, v) = grouped(&starts, &lens, 3, &ends);
    let all = view_stretches(&f, &v, &p.args, &p.bytes, &[0]).expect("each row");
    let (some, nested) = view_stretches_nested(&f, &v, &p.args, &p.bytes, &[0]).expect("some rows");
    let told: Vec<(i64, i64, u64)> = nested.iter().map(|x| (x.item, x.of, x.points)).collect();
    let want = [(0, 1, 4), (2, 6, 67), (3, 6, 70), (4, 6, 70), (5, 6, 70)];
    assert_eq!(told, want);
    let keys = |all: &[(PointRun, Coords)], item: i64| {
        let runs = all.iter().filter(|x| x.0.at.x[0] == item);
        runs.map(|x| x.0.n).sum::<usize>()
    };
    for (item, _, points) in want {
        assert_eq!((keys(&all, item) as u64, keys(&some, item)), (points, 0));
    }
    let (rows, keys, slots) = (2_048i32, 131_056i32, 131_072 / CELLS as usize);
    let ends: Vec<i32> = (0..rows).map(|t| keys - rows + t + 1).collect();
    let (f, p, v) = grouped(&[0, rows], &[keys], slots, &ends);
    let sizes = frame_sizes(&f, &p.args.ints).expect("sizes");
    let eval = Eval {
        sizes: &sizes,
        args: &p.args,
        mem: &p.bytes,
    };
    let bounds = eval.bounds(&v).expect("bounds");
    let covered = covered::covered(&eval, &bounds, &v.guards, &v.cells);
    assert_eq!(covered.len(), 2_047);
}

/// [`attended`] with the two heads of a page apart: in a page of `4 * CELLS` bytes the numbers of
/// head `h` at place `p` are two bytes at `2 * (CELLS * h + p)`. Two coordinates more, the head and
/// the number.
fn heads_apart(starts: &[i32], lens: &[i32], slots: usize) -> (FrameData, Placed, ViewData) {
    heads_apart_on(CELLS, starts, lens, slots)
}

/// [`heads_apart`] over pages of `cells` places.
fn heads_apart_on(
    cells: i64,
    starts: &[i32],
    lens: &[i32],
    slots: usize,
) -> (FrameData, Placed, ViewData) {
    let (f, p, mut v) = attended_on(cells, starts, lens, slots, None);
    v.rank = 7;
    v.bounds.extend([lin(2, vec![]), lin(2, vec![])]);
    let of = [(2, 4), (2 * cells, 5), (1, 6)].map(|(by, d)| (by, VarData::Dim(d)));
    v.cells[0].offset.linear = lin(0, of.to_vec());
    v.cells[0].width = 1;
    (f, p, v)
}

/// **Of a page whose heads lie apart a row has each position's numbers head by head, in that order,
/// and one strip where the page is full**; a row that is told by a later one has as many of them as
/// its own walk finds, and the step of 512 rows over 131,056 positions, 537 million pieces one by
/// one, is told by one row.
#[test]
fn heads_that_lie_apart_are_walked_once() {
    let slots = 3;
    let (starts, lens) = ([0, 3, 4, 6], [3, CELLS as i32 + 1, 2 * CELLS as i32]);
    let (f, p, v) = heads_apart(&starts, &lens, slots);
    let bytes = |all: &[(PointRun, Coords)]| {
        let mut out: BTreeMap<i64, Vec<u64>> = BTreeMap::new();
        for (run, _) in all {
            let of = out.entry(run.at.x[0]).or_default();
            of.extend(run.cells[0].start..run.cells[0].end);
        }
        out
    };
    let all = bytes(&view_stretches(&f, &v, &p.args, &p.bytes, &[0]).expect("each row"));
    let (some, nested) = view_stretches_nested(&f, &v, &p.args, &p.bytes, &[0]).expect("some rows");
    let mut some = bytes(&some);
    let told: Vec<(i64, i64)> = nested.iter().map(|x| (x.item, x.of)).collect();
    assert_eq!(told, [(0, 2), (1, 2), (4, 5)]);
    for Nested { item, of, points } in nested {
        let first = some[&of][..usize::try_from(points).expect("small")].to_vec();
        some.insert(item, first);
    }
    assert_eq!(some, all);
    // The first request's page is the fourth of the table's order, and its second position stands
    // beside the first in each head.
    let page = all[&2][0];
    let heads = page + 2 * CELLS as u64;
    assert_eq!(
        all[&1],
        [
            page,
            page + 1,
            heads,
            heads + 1,
            page + 2,
            page + 3,
            heads + 2,
            heads + 3
        ]
    );
    let strips = view_strips(&f, &v, &p.args, &p.bytes, &[0]).expect("strips");
    let mut of_strips: BTreeMap<i64, Vec<u64>> = BTreeMap::new();
    for s in &strips {
        let (cell, by) = &s.cells[0];
        assert_eq!(cell.end - cell.start, s.n as u64);
        for k in 0..s.times as i64 {
            let from = cell.start.wrapping_add_signed(k * by);
            let of = of_strips.entry(s.at.x[0]).or_default();
            of.extend(from..from + s.n as u64);
        }
    }
    let sorted = |all: &BTreeMap<i64, Vec<u64>>| {
        let mut all = all.clone();
        all.values_mut().for_each(|x| x.sort_unstable());
        all
    };
    assert_eq!(sorted(&of_strips), sorted(&all));
    let of_last = strips.iter().filter(|s| s.at.x[0] == 5).count();
    assert_eq!(of_last, 2, "two full pages, a strip each");
    let (keys, slots) = (131_056, 131_072 / CELLS as usize);
    let (f, p, v) = heads_apart(&[0, 512], &[keys], slots);
    let (some, nested) = view_stretches_nested(&f, &v, &p.args, &p.bytes, &[0]).expect("one row");
    assert_eq!((some.len(), nested.len()), (2 * keys as usize, 511));
    assert!(nested
        .iter()
        .all(|x| x.points == 4 * (keys as u64 - 511 + x.item as u64)));
}

/// **A lone request's 1,024 rows of 131,056 positions take no more steps than one row of them**:
/// with a walk of each it would be 134 million.
#[test]
fn rows_of_one_long_request_are_as_quick_as_one() {
    let (keys, slots) = (131_056, 131_072 / CELLS as usize);
    let (f, p, v) = attended(&[0, 1024], &[keys], slots, None);
    let sizes = frame_sizes(&f, &p.args.ints).expect("sizes");
    let eval = Eval {
        sizes: &sizes,
        args: &p.args,
        mem: &p.bytes,
    };
    let bounds = eval.bounds(&v).expect("bounds");
    assert_eq!(
        covered::covered(&eval, &bounds, &v.guards, &v.cells).len(),
        1023
    );
    let bytes: u64 = view_bytes(&f, &v, &p.args, &p.bytes, Units::Cells)
        .expect("bytes")
        .iter()
        .map(|r| r.end - r.start)
        .sum();
    assert_eq!(bytes, 4 * keys as u64);
}

/// **Over the most points that a walk may visit**: 1,280 rows of a request that has 262,136, and
/// 4,096. What they read is counted by its keys.
#[test]
fn a_view_of_more_points_than_a_walk_may_visit_has_its_bytes() {
    let pages = 4096;
    let words: Vec<i32> = (0..pages).map(|p| (p * 1237 + 5) % pages).collect();
    for rows in [1280, 4096] {
        let before = 262_136 - rows;
        assert!((rows * before) as u64 > WALK_CAP);
        let (f, p, v) = paged(rows, before, 0, &words);
        assert_eq!(
            view_bytes(&f, &v, &p.args, &p.bytes, Units::Cells),
            Ok(counted(262_136, 0, &words)),
            "{rows} rows"
        );
    }
}

/// **A key is one piece, however many numbers it has**: a request of 163,840 keys of 2,048 numbers,
/// and beside each key others, so that no two keys lie side by side. Its numbers are more than a
/// walk may take, its keys are not.
#[test]
fn a_key_of_many_numbers_is_one_piece_of_a_walk() {
    let (keys, wide, beside) = (163_840i64, 2_048, 64);
    assert!((keys * wide) as u64 > WALK_CAP);
    let pages = keys / CELLS;
    let words: Vec<i32> = (0..pages)
        .map(|p| ((p * 1237 + 5) % pages) as i32)
        .collect();
    let (f, p, mut v) = paged(1, keys - 1, 4 * (wide - WIDE) + beside, &words);
    v.bounds[2] = lin(wide, vec![]);
    let runs = view_stretches(&f, &v, &p.args, &p.bytes, &[0, 3])
        .expect("fewer pieces than a walk may take");
    assert_eq!(runs.len() as i64, keys);
    for (k, (r, last)) in (0..).zip(&runs) {
        let at = (i64::from(words[(k / CELLS) as usize]) * CELLS + k % CELLS) * (4 * wide + beside);
        let told = (
            r.at.x[1],
            last.x[1],
            r.n as i64,
            r.cells[0].start as i64,
            r.cells[0].end as i64,
        );
        assert_eq!(told, (k, k, wide, at, at + 4 * wide), "key {k}");
    }
}

/// Random numbers of one seed: what a seed made is made again by it alone.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> i64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) % n) as i64
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len() as u64) as usize]
    }
}

/// The seeds that a random test goes through: `CORAL_RANDOM_SEEDS=FROM..TO` for others, so also for
/// one alone.
fn seeds(most: u64) -> std::ops::Range<u64> {
    let Ok(text) = std::env::var("CORAL_RANDOM_SEEDS") else {
        return 0..most;
    };
    let ends = text
        .split_once("..")
        .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
    let (from, to) = ends.expect("CORAL_RANDOM_SEEDS=FROM..TO");
    from..to
}

/// Two stores of `STORE` bytes, and two tables of `WORDS` words.
const STORE: i64 = 4096;
const WORDS: i64 = 64;
const TABLES: [u64; 2] = [2, 3];

/// The stores and the tables, a number of the step that a cell may take as its stride, and what
/// stands in the tables: pages, some of them twice, and here and there a -1.
fn stores(d: &mut Dice) -> (FrameData, Placed) {
    let one = |bytes: i64| AllocData {
        device: 0,
        tiles: vec![lin(bytes, vec![])],
    };
    let f = FrameData {
        params: vec![(0, 64)],
        allocs: [STORE, STORE, 4 * WORDS, 4 * WORDS].map(one).to_vec(),
        buffers: (0..4)
            .map(|alloc| BufferData {
                alloc,
                first: 0,
                count: 1,
            })
            .collect(),
    };
    let mut p = Placed::of(&f, &[d.of(&[0, 4, 8])], &[]);
    for b in TABLES {
        let words = (0..WORDS).map(|_| if d.one_in(40) { -1 } else { d.below(8) as i32 });
        p.bytes.replace(
            p.args.base[b as usize],
            words.flat_map(i32::to_le_bytes).collect(),
        );
    }
    (f, p)
}

fn dims(by: impl Iterator<Item = i64>) -> Vec<(i64, VarData)> {
    by.enumerate()
        .map(|(d, by)| (by, VarData::Dim(d as u64)))
        .collect()
}

/// A word of one of the tables, at a place that hangs on some of the coordinates.
fn a_word(d: &mut Dice, rank: usize) -> WordData {
    let index = lin(
        d.below(4),
        dims((0..rank).map(|_| d.of(&[0, 0, 0, 1, 1, 2]))),
    );
    WordData {
        buffer: BufferIx(d.of(&TABLES)),
        index,
        kind: WordKindData::I32,
    }
}

/// A cell whose offset goes up, down, not at all, or by less than its width; at times by a word, a
/// number of the step, or the item's division or remainder.
fn a_cell(d: &mut Dice, bounds: &[i64]) -> CellData {
    let by: Vec<i64> = bounds
        .iter()
        .map(|_| d.of(&[0, 0, 4, 4, 8, -4, 12, 2, -8, 16]))
        .collect();
    // From here on no offset is below 0, but for a page -1 and once in a while.
    let least: i64 = by
        .iter()
        .zip(bounds)
        .map(|(by, n)| (-by).max(0) * (n - 1).max(0))
        .sum();
    let mut linear = lin(
        least + 4 * d.below(4) - if d.one_in(60) { 16 } else { 0 },
        dims(by.into_iter()),
    );
    if d.one_in(6) {
        linear
            .stride_terms
            .push((d.below(bounds.len() as u64) as u64, 0));
    }
    if d.one_in(6) {
        let of = 1 + d.below(3) as u64;
        linear.terms.push((
            8,
            if d.one_in(2) {
                VarData::ItemDiv(of)
            } else {
                VarData::ItemMod(of)
            },
        ));
    }
    let mut words = vec![];
    if d.one_in(2) {
        words.push((d.of(&[16, 32, 64]), a_word(d, bounds.len())));
        linear.constant += d.of(&[0, 64]);
    }
    CellData {
        buffer: BufferIx(d.of(&[0, 0, 1])),
        offset: AffineData { linear, words },
        width: d.of(&[4, 4, 4, 8, 2]),
    }
}

/// `a >= 0` and `-a >= 0`.
fn both_ways(linear: LinearData) -> [AffineData; 2] {
    let back = lin(
        -linear.constant,
        linear.terms.iter().map(|t| (-t.0, t.1.clone())).collect(),
    );
    [affine(linear), affine(back)]
}

/// A view of any shape: up to 5 coordinates, some without a value or read by nothing, bounded, tied
/// to each other or shut by words.
fn any_view(d: &mut Dice) -> ViewData {
    let rank = 1 + d.below(5) as usize;
    let most = if rank == 5 {
        &[1, 2, 2, 3, 4][..]
    } else {
        &[1, 2, 2, 3, 4, 5, 6][..]
    };
    let bounds: Vec<i64> = (0..rank)
        .map(|_| if d.one_in(50) { 0 } else { d.of(most) })
        .collect();
    let mut guards = vec![];
    for _ in 0..d.below(4) {
        if rank > 1 && d.one_in(2) {
            // One coordinate is some times another one and a number more, and perhaps a third one.
            let (of, by) = (d.below(rank as u64), d.below(rank as u64));
            let mut terms = vec![(1, VarData::Dim(of as u64))];
            if of != by {
                terms.push((d.of(&[-1, 1, -2, -3]), VarData::Dim(by as u64)));
            }
            if d.one_in(3) {
                terms.push((d.of(&[-1, -4]), VarData::Dim(d.below(rank as u64) as u64)));
            }
            guards.extend(both_ways(lin(d.of(&[0, 0, 0, -1, -2, 1]), terms)));
            continue;
        }
        let mut g = affine(lin(
            d.below(7) - 1,
            dims((0..rank).map(|_| d.of(&[0, 0, 1, -1, 1, -1, 2, -2]))),
        ));
        if d.one_in(3) {
            g.words.push((d.of(&[1, -1]), a_word(d, rank)));
        }
        if d.one_in(8) {
            g.linear.terms.push((d.of(&[1, -1]), VarData::ItemDiv(2)));
        }
        guards.push(g);
    }
    let cells = |d: &mut Dice, n: i64| (0..n).map(|_| a_cell(d, &bounds)).collect::<Vec<_>>();
    let few = d.below(2);
    let many = if d.one_in(30) { 0 } else { d.of(&[1, 1, 2, 3]) };
    let (cells, write_units) = (cells(d, many), cells(d, few));
    let lane = if d.one_in(12) {
        lin(0, vec![(1, VarData::Dim(d.below(rank as u64) as u64))])
    } else {
        lin(0, vec![])
    };
    ViewData {
        rank: rank as u64,
        bounds: bounds.iter().map(|b| lin(*b, vec![])).collect(),
        guards,
        cells,
        write_units,
        codec: 0,
        lane,
    }
}

/// Rows of a request over its kept keys: pages of 4 keys by the words of one table, from a place
/// inside a page on, with a gap between two keys or without, at times a cell beside each page by
/// the other table, and a coordinate behind all that nothing reads.
fn a_paged_view(d: &mut Dice) -> ViewData {
    let (rows, pages) = (1 + d.below(5), 1 + d.below(4));
    let (before, from, wide) = (d.below(8), d.of(&[0, 0, 1, 3, 5]), d.of(&[1, 2, 3]));
    let key = 4 * wide + d.of(&[0, 0, 4]);
    let dim = |by: i64, d: u64| (by, VarData::Dim(d));
    let page = |b: u64, more| WordData {
        buffer: BufferIx(b),
        index: lin(more, vec![dim(1, 3)]),
        kind: WordKindData::I32,
    };
    let shift = d.below(9);
    let offset = AffineData {
        linear: lin(0, vec![dim(key, 4), dim(4, 2)]),
        words: vec![(4 * key, page(2, shift))],
    };
    let mut cells = vec![CellData {
        buffer: BufferIx(0),
        offset,
        width: 4,
    }];
    if d.one_in(3) {
        let offset = AffineData {
            linear: lin(16, vec![dim(d.of(&[0, 8]), 4)]),
            words: vec![(32, page(3, shift))],
        };
        cells.push(CellData {
            buffer: BufferIx(1),
            offset,
            width: 8,
        });
    }
    let mut guards = vec![
        affine(lin(before, vec![dim(1, 0), dim(-1, 1)])),
        affine(lin(-from, vec![dim(1, 1)])),
    ];
    guards.extend(both_ways(lin(0, vec![dim(4, 3), dim(1, 4), dim(-1, 1)])));
    let mut bounds = vec![rows, 4 * pages, wide, pages, 4];
    if d.one_in(4) {
        bounds.push(1 + d.below(4));
    }
    ViewData {
        rank: bounds.len() as u64,
        bounds: bounds.iter().map(|b| lin(*b, vec![])).collect(),
        guards,
        write_units: cells.clone(),
        cells,
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// A point, and the bytes of each cell there.
type Point = (Vec<i64>, Vec<Range>);

/// **Every point of the box, one by one, and those kept where the guards hold**: no walk is taken
/// for it.
fn plainly(eval: &Eval<'_>, v: &ViewData, cells: &[CellData]) -> Result<Vec<Point>, String> {
    let mut out = vec![];
    each_point(&eval.bounds(v)?, &mut |pt| {
        if eval.holds(pt, &v.guards)? {
            out.push((
                pt.to_vec(),
                cells
                    .iter()
                    .map(|c| eval.cell(pt, c))
                    .collect::<Result<_, _>>()?,
            ));
        }
        Ok(())
    })?;
    Ok(out)
}

/// `all` joined, by marking each byte.
fn marked(all: impl Iterator<Item = Range>) -> Vec<BufRange> {
    let mut there = vec![vec![false; STORE as usize + 1]; 4];
    all.for_each(|(b, start, end)| there[b.0 as usize][start as usize..end as usize].fill(true));
    let mut out = vec![];
    for (b, bytes) in there.iter().enumerate() {
        let mut from = None;
        for (at, is) in (0..).zip(bytes) {
            match (from, *is) {
                (None, true) => from = Some(at),
                (Some(start), false) => {
                    out.push(BufRange {
                        buffer: BufferIx(b as u64),
                        start,
                        end: at,
                    });
                    from = None;
                }
                _ => {}
            }
        }
    }
    out
}

/// Runs of `n` points from `at` on, `times` of them, with each cell's bytes in the first and how
/// far they are in the next.
struct Told {
    at: Vec<i64>,
    n: usize,
    times: usize,
    cells: Vec<(BufRange, i64)>,
}

impl Told {
    /// The bytes of each of its points, in their order.
    fn points(&self, width: u64) -> impl Iterator<Item = Vec<Range>> + '_ {
        let each = (0..self.times as i64).flat_map(|t| (0..self.n as u64).map(move |p| (t, p)));
        each.map(move |(time, point)| {
            let of = self.cells.iter().enumerate().map(|(c, (r, by))| {
                let first = r.start.wrapping_add_signed(time * by);
                match c {
                    0 => (r.buffer, first + point * width, first + (point + 1) * width),
                    _ => (r.buffer, first, first + (r.end - r.start)),
                }
            });
            of.collect()
        })
    }
}

/// Whether the strips `told` have the points `plain`, all of them and none twice, each with its
/// bytes and with the values that its strip has of the coordinates `hold`. They come in no order.
fn have_these(told: &[Told], plain: &[Point], width: u64, hold: &[usize]) -> Result<(), String> {
    let held = |pt: &[i64]| hold.iter().map(|d| pt[*d]).collect::<Vec<i64>>();
    let mut found: Vec<(Vec<i64>, Vec<Range>)> = told
        .iter()
        .flat_map(|t| t.points(width).map(|x| (held(&t.at), x)))
        .collect();
    let mut right: Vec<(Vec<i64>, Vec<Range>)> =
        plain.iter().map(|(pt, x)| (held(pt), x.clone())).collect();
    let key = |x: &(Vec<i64>, Vec<Range>)| {
        let bytes: Vec<(u64, u64, u64)> = x.1.iter().map(|r| (r.0 .0, r.1, r.2)).collect();
        (x.0.clone(), bytes)
    };
    found.sort_by_key(key);
    right.sort_by_key(key);
    if found == right {
        return Ok(());
    }
    let at = found.iter().zip(&right).position(|(a, b)| a != b);
    let at = at.unwrap_or(found.len().min(right.len()));
    Err(format!(
        "{} points of {}; the first other one is {:?}, and not {:?}",
        found.len(),
        right.len(),
        found.get(at),
        right.get(at)
    ))
}

/// Whether each item has the points of `plain`, in their order: those that were walked, and the
/// first ones of another's where `nested` says so.
fn are_each_items(
    told: &[Told],
    nested: &[Nested],
    plain: &[Point],
    width: u64,
) -> Result<(), String> {
    let mut right: BTreeMap<i64, Vec<Vec<Range>>> = BTreeMap::new();
    for (pt, x) in plain {
        right.entry(pt[0]).or_default().push(x.clone());
    }
    let mut found: BTreeMap<i64, Vec<Vec<Range>>> = BTreeMap::new();
    for t in told {
        found.entry(t.at[0]).or_default().extend(t.points(width));
    }
    for Nested { item, of, points } in nested {
        let n = usize::try_from(*points).map_err(|e| e.to_string())?;
        let first = found.get(of).map_or(&[][..], |x| &x[..]).get(..n);
        let first =
            first.ok_or_else(|| format!("{item} has {n} points of {of}, which has fewer"))?;
        let first = first.to_vec();
        if found.insert(*item, first).is_some() {
            return Err(format!("{item} was walked and is told by {of} too"));
        }
    }
    found.retain(|_, x| !x.is_empty());
    if found == right {
        Ok(())
    } else {
        Err(format!("by {nested:?}: {found:?}, and not {right:?}"))
    }
}

/// Whether `told` are the points `plain`, all of them and in their order, each with its bytes; and
/// whether each coordinate of `hold` has one value along each.
fn are_these(told: &[Told], plain: &[Point], width: u64, hold: &[usize]) -> Result<(), String> {
    let mut k = 0;
    for Told {
        at,
        n,
        times,
        cells,
    } in told
    {
        let all = plain.get(k..k + n * times).filter(|x| !x.is_empty());
        let all = all.ok_or_else(|| {
            format!(
                "{times} runs of {n} points at {at:?}, and {} are left",
                plain.len() - k
            )
        })?;
        if *at != all[0].0 {
            return Err(format!(
                "it begins at {at:?}, and the next point is {:?}",
                all[0].0
            ));
        }
        let long = cells.first().map_or(0, |c| c.0.end - c.0.start);
        if !cells.is_empty() && long != *n as u64 * width {
            return Err(format!(
                "a run of {n} points at {at:?} has {long} bytes, and each point {width}"
            ));
        }
        for (i, (pt, right)) in all.iter().enumerate() {
            let (time, point) = ((i / n) as i64, (i % n) as u64);
            let found = cells.iter().enumerate().map(|(c, (r, by))| {
                let first = r.start.wrapping_add_signed(time * by);
                match c {
                    0 => (r.buffer, first + point * width, first + (point + 1) * width),
                    _ => (r.buffer, first, first + (r.end - r.start)),
                }
            });
            let found: Vec<Range> = found.collect();
            if found != *right {
                return Err(format!("at {pt:?} {found:?}, and not {right:?}"));
            }
            if let Some(d) = hold.iter().find(|d| pt[**d] != at[**d]) {
                return Err(format!(
                    "coordinate {d} is to have one value from {at:?} on, and has another at {pt:?}"
                ));
            }
        }
        k += n * times;
    }
    if k == plain.len() {
        Ok(())
    } else {
        Err(format!("{k} points of {}", plain.len()))
    }
}

/// How many of the views had something that the walks may trip over.
#[derive(Debug, Default)]
struct Seen {
    refused: usize,
    empty: usize,
    /// Strips of several runs whose first cell goes back, stays, or goes on by less than its width.
    back: usize,
    stays: usize,
    over: usize,
    /// A strip with a gap between its runs.
    apart: usize,
    /// A coordinate of several values that nothing reads.
    unread: usize,
    /// Words from both tables.
    tables: usize,
    /// An item that is told by another one.
    nested: usize,
}

/// The keys that the rows of one to three requests read, on small pages with their heads side by
/// side or apart, with a window now and then: rows that are told by a later one of their request.
fn texts(d: &mut Dice) -> (FrameData, Placed, ViewData) {
    const PLACES: i64 = 4;
    let (requests, slots) = (1 + d.below(3), 3);
    let (mut starts, mut lens) = (vec![0i32], vec![]);
    for _ in 0..requests {
        let rows = d.below(4) as i32;
        starts.push(starts[starts.len() - 1] + rows);
        let room = PLACES as i32 * slots as i32;
        lens.push(rows + d.below((room - rows) as u64 + 1) as i32);
    }
    if d.one_in(2) {
        heads_apart_on(PLACES, &starts, &lens, slots)
    } else {
        let window = d.one_in(4).then_some(3);
        attended_on(PLACES, &starts, &lens, slots, window)
    }
}

/// What each walk of the view of `seed` has other than its points have: the walk, and the
/// difference.
fn of_seed(seed: u64, seen: &mut Seen) -> Vec<(&'static str, String)> {
    let d = &mut Dice(seed.wrapping_mul(0xA076_1D64_78BD_642F));
    let (f, p, v) = if d.one_in(12) {
        texts(d)
    } else {
        let (f, p) = stores(d);
        let v = if d.one_in(3) {
            a_paged_view(d)
        } else {
            any_view(d)
        };
        (f, p, v)
    };
    let sizes = frame_sizes(&f, &p.args.ints).expect("sizes");
    let eval = Eval {
        sizes: &sizes,
        args: &p.args,
        mem: &p.bytes,
    };
    let hold: Vec<usize> = (0..v.bounds.len()).filter(|_| d.one_in(3)).collect();
    let mut out = vec![];
    let mut differ = |what, said: Result<(), String>| out.extend(said.err().map(|why| (what, why)));

    let plain = plainly(&eval, &v, &v.cells);
    let width = v.cells.first().map_or(0, |c| c.width);
    // One that is walked by its blocks has runs over more than one coordinate, whatever is to be
    // held.
    let run = run_coordinate(&v);
    let held: Vec<usize> = hold.iter().copied().filter(|d| Some(*d) != run).collect();
    let held = if eval.find_unsplit_view(&v).expect("bounds").is_some() {
        vec![]
    } else {
        held
    };
    let told = |found: Result<Vec<Told>, String>, held: &[usize]| match (found, &plain) {
        (Ok(told), Ok(plain)) => are_these(&told, plain, width, held),
        (Err(_), Err(_)) => Ok(()),
        (Err(why), Ok(_)) => Err(format!("refused, and each point has its bytes: {why}")),
        (Ok(_), Err(why)) => Err(format!("not refused, though {why}")),
    };
    let one = |r: &PointRun| Told {
        at: r.at.x.clone(),
        n: r.n,
        times: 1,
        cells: r.cells.iter().map(|c| (*c, 0)).collect(),
    };
    let runs = view_runs(&f, &v, &p.args, &p.bytes, false);
    differ(
        "view_runs",
        told(runs.map(|x| x.iter().map(one).collect()), &[]),
    );
    let stretches = view_stretches(&f, &v, &p.args, &p.bytes, &hold);
    if let (Ok(all), Ok(plain), None) = (
        &stretches,
        &plain,
        eval.find_unsplit_view(&v).expect("bounds"),
    ) {
        let mut k = 0;
        for (r, last) in all {
            k += r.n;
            // Beside a run stands its last point, but for the coordinate that no guard reads.
            let right = plain.get(k - 1).map(|x| &x.0);
            let same = right.is_none_or(|x| {
                x.iter()
                    .zip(&last.x)
                    .enumerate()
                    .all(|(d, (a, b))| a == b || Some(d) == run)
            });
            if !same {
                differ(
                    "the last point of view_stretches",
                    Err(format!("{:?}, and not {right:?}", last.x)),
                );
                break;
            }
        }
    }
    differ(
        "view_stretches",
        told(
            stretches.map(|x| x.iter().map(|r| one(&r.0)).collect()),
            &held,
        ),
    );
    let strips = view_strips(&f, &v, &p.args, &p.bytes, &hold);
    for (by, long) in strips
        .iter()
        .flatten()
        .filter(|s| s.times > 1)
        .filter_map(|s| s.cells.first())
        .map(|(c, by)| (*by, c.end - c.start))
    {
        seen.back += usize::from(by < 0);
        seen.stays += usize::from(by == 0);
        seen.over += usize::from(by != 0 && by.unsigned_abs() < long);
        seen.apart += usize::from(by.unsigned_abs() > long);
    }
    let of_strip = |s: Strip| Told {
        at: s.at.x,
        n: s.n,
        times: s.times,
        cells: s.cells,
    };
    let strips = strips.map(|x| x.into_iter().map(of_strip).collect::<Vec<_>>());
    differ(
        "view_strips",
        match (&strips, &plain) {
            (Ok(told), Ok(plain)) => have_these(told, plain, width, &held),
            (Err(_), Err(_)) => Ok(()),
            (Err(why), Ok(_)) => Err(format!("refused, and each point has its bytes: {why}")),
            (Ok(_), Err(why)) => Err(format!("not refused, though {why}")),
        },
    );
    let by_item = [&[0][..], &hold].concat();
    let some = view_stretches_nested(&f, &v, &p.args, &p.bytes, &by_item);
    seen.nested += some.as_ref().map_or(0, |x| usize::from(!x.1.is_empty()));
    differ(
        "view_stretches_nested",
        match (&some, &plain) {
            (Ok((told, nested)), Ok(plain)) => {
                let told: Vec<Told> = told.iter().map(|r| one(&r.0)).collect();
                are_each_items(&told, nested, plain, width)
            }
            // An item that is told by another one is not walked, so what is wrong with its own
            // words alone is not seen.
            (Ok((_, nested)), Err(why)) if nested.is_empty() => {
                Err(format!("not refused, though {why}"))
            }
            (_, Err(_)) => Ok(()),
            (Err(why), Ok(_)) => Err(format!("refused, and each point has its bytes: {why}")),
        },
    );

    let bytes = |units, right: Result<Vec<Range>, String>| match (
        view_bytes(&f, &v, &p.args, &p.bytes, units),
        right,
    ) {
        (Ok(found), Ok(right)) => {
            let right = marked(right.into_iter());
            if found == right {
                Ok(())
            } else {
                Err(format!("{found:?}, and not {right:?}"))
            }
        }
        (Err(_), Err(_)) => Ok(()),
        (Err(why), Ok(_)) => Err(format!("refused, and each point has its bytes: {why}")),
        (Ok(_), Err(why)) => Err(format!("not refused, though {why}")),
    };
    let all =
        |of: Result<Vec<Point>, String>| of.map(|x| x.into_iter().flat_map(|x| x.1).collect());
    differ(
        "view_bytes, the cells",
        bytes(Units::Cells, all(plain.clone())),
    );
    differ(
        "view_bytes, the write units",
        bytes(Units::WriteUnits, all(plainly(&eval, &v, &v.write_units))),
    );
    let affine = v
        .guards
        .iter()
        .chain(v.cells.iter().chain(&v.write_units).map(|c| &c.offset));
    let words: Vec<&WordData> = affine.flat_map(|a| &a.words).map(|w| &w.1).collect();
    let mut right: Result<Vec<Range>, String> = Ok(vec![]);
    for w in &words {
        // A word is looked at for each value of the coordinates that it reads.
        let found = each_point(&eval.bounds(&v).expect("bounds"), &mut |pt| {
            let i = linear_at(&p.args, pt, &w.index).and_then(|i| i.checked_mul(4));
            let r = eval.range(pt, w.buffer, i, 4)?;
            right.as_mut().map(|all| all.push(r)).map_err(|e| e.clone())
        });
        if let Err(why) = found {
            right = Err(why);
        }
    }
    differ("view_bytes, the words", bytes(Units::Words, right));

    seen.refused += usize::from(plain.is_err());
    seen.empty += usize::from(plain.as_ref().is_ok_and(Vec::is_empty));
    let sizes = eval.bounds(&v).expect("bounds");
    let read = |d: usize| {
        let of = |a: &AffineData| reads(&a.linear, d) || index_word_reads(a, d);
        v.guards.iter().any(of) || v.cells.iter().any(|c| of(&c.offset))
    };
    seen.unread += usize::from((1..sizes.len()).any(|d| sizes[d] > 1 && !read(d)));
    seen.tables += usize::from(
        TABLES
            .iter()
            .all(|b| words.iter().any(|w| w.buffer.0 == *b)),
    );
    out
}

/// **The walks of a view by runs, by stretches and by strips, and its bytes, are those of its
/// points one by one**, over random views; a view that one of them refuses is refused by all. Each
/// walk is told by itself, with the first seed that it differs at and how many there are:
/// `CORAL_RANDOM_SEEDS=N..N+1` asks one seed again.
#[test]
fn the_walks_of_a_random_view_are_its_points_one_by_one() {
    let (mut red, mut seen) = (
        std::collections::BTreeMap::<&str, (usize, String)>::new(),
        Seen::default(),
    );
    let all = seeds(6000);
    for seed in all.clone() {
        let asked =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| of_seed(seed, &mut seen)));
        for (what, why) in asked.unwrap_or_else(|_| vec![("a panic", "see above".into())]) {
            red.entry(what)
                .or_insert_with(|| (0, format!("first at seed {seed}: {why}")))
                .0 += 1;
        }
    }
    let lines: Vec<String> = red
        .iter()
        .map(|(what, (n, first))| format!("{what}: {n} seeds, {first}"))
        .collect();
    assert!(red.is_empty(), "of the seeds {all:?}\n{}", lines.join("\n"));
    let Seen {
        refused,
        empty,
        back,
        stays,
        over,
        apart,
        unread,
        tables,
        nested,
    } = seen;
    println!("{nested} views have an item that is told by another one");
    let least = [
        refused, empty, back, stays, over, apart, unread, tables, nested,
    ]
    .into_iter()
    .min();
    assert!(
        all.end - all.start < 6000 || least >= Some(50),
        "too few of a kind: {seen:?}"
    );
}

/// **What is past 64 bits or more than a walk may take is refused or right, and soon**: a walk that
/// wraps gives a run of 2^62 points as one, and one that goes through the pieces of a strip one by
/// one does not end.
///
/// Soon is 10 seconds of work, that of a walk's own threads with it, and not of the clock, which
/// runs on while a busy host works for others: the walks run in a process of their own, which Linux
/// ends at that limit.
#[test]
fn a_view_of_too_many_points_has_an_answer_soon() {
    const ME: &str = "views::tests::a_view_of_too_many_points_has_an_answer_soon";
    const WALKS: &str = "CORAL_ORACLE_TEST_WALKS_HERE";
    /// One store, of 2^43 bytes.
    fn far() -> (FrameData, Placed) {
        let store = AllocData {
            device: 0,
            tiles: vec![lin(1 << 43, vec![])],
        };
        let buffers = vec![BufferData {
            alloc: 0,
            first: 0,
            count: 1,
        }];
        let f = FrameData {
            params: vec![],
            allocs: vec![store],
            buffers,
        };
        let p = Placed::of(&f, &[], &[]);
        (f, p)
    }
    if std::env::var_os(WALKS).is_none() {
        let limits = r#"ulimit -c 0 && ulimit -t 10 && exec "$0" "$@""#;
        let program = std::env::current_exe().expect("this test's program");
        let mut child = std::process::Command::new("sh");
        child
            .args(["-c", limits])
            .arg(program)
            .args([ME, "--exact", "--nocapture"])
            .env(WALKS, "1");
        let out = child.output().expect("a process");
        let said = [out.stdout, out.stderr].map(|x| String::from_utf8_lossy(&x).into_owned());
        let ran = said[0].contains("1 passed");
        assert!(
            out.status.success() && ran,
            "{} (at 10 s of work it is ended by a signal)\n{}",
            out.status,
            said.concat()
        );
        return;
    }
    let of = |n: i64, by: i64| {
        let offset = affine(lin(0, vec![(4, VarData::Dim(0)), (by, VarData::Dim(1))]));
        let cells = vec![CellData {
            buffer: BufferIx(0),
            offset,
            width: 4,
        }];
        ViewData {
            rank: 2,
            bounds: vec![lin(1, vec![]), lin(n, vec![])],
            cells,
            write_units: vec![],
            ..view(0, vec![])
        }
    };
    let mut red = vec![];
    let mut ask = |what: &str,
                   right: fn(&FrameData, &ViewData, &Placed) -> Result<(), String>,
                   v: ViewData| {
        eprintln!("{what}");
        let (f, p) = far();
        red.extend(right(&f, &v, &p).err().map(|why| format!("{what}: {why}")));
    };
    // 2^62 + 1 points on one number: 4 bytes for each are 4 bytes, where the product wraps.
    ask(
        "view_stretches of 2^62 + 1 points in one place",
        |f, v, p| match view_stretches(f, v, &p.args, &p.bytes, &[]) {
            Err(_) => Ok(()),
            Ok(x) => Err(format!(
                "{} runs, the first of {:?} points",
                x.len(),
                x.first().map(|r| r.0.n)
            )),
        },
        of((1 << 62) + 1, 0),
    );
    ask(
        "view_strips of 2^62 + 1 points in one place",
        |f, v, p| match view_strips(f, v, &p.args, &p.bytes, &[]) {
            Err(_) => Ok(()),
            Ok(x) => Err(format!(
                "{} strips, the first of {:?} points",
                x.len(),
                x.first().map(|r| r.n)
            )),
        },
        of((1 << 62) + 1, 0),
    );
    // 2^20 numbers, each at 2^10 points: told one by one they are 2^30.
    let mut shared = of(1 << 20, 8);
    (shared.rank, shared.bounds) = (3, [&shared.bounds[..], &[lin(1 << 10, vec![])]].concat());
    ask(
        "view_stretches of 2^20 numbers at 2^10 points each",
        |f, v, p| match view_stretches(f, v, &p.args, &p.bytes, &[]) {
            Err(why) if why.contains("one by one") => Ok(()),
            Err(why) => Err(why),
            Ok(x) => Err(format!("{} runs", x.len())),
        },
        shared,
    );
    // Each number begins inside the one before: 2^40 pieces, which are one range.
    ask(
        "view_bytes of 2^40 pieces over each other",
        |f, v, p| match view_bytes(f, v, &p.args, &p.bytes, Units::Cells) {
            Err(_) => Ok(()),
            Ok(x)
                if x == [BufRange {
                    buffer: BufferIx(0),
                    start: 0,
                    end: 2 * (1 << 40) + 2,
                }] =>
            {
                Ok(())
            }
            Ok(x) => Err(format!("{x:?}")),
        },
        of(1 << 40, 2),
    );
    assert!(red.is_empty(), "{}", red.join("\n"));
}
