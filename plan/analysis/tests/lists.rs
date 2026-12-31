//! `lists::event_lists` lists a plain event's tiles, and refuses (`None`) an event that names
//! something out of bounds: a view cell past its buffer, a cell of a buffer the frame does not
//! have, and an integer fact whose word lies past its table.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::lists::*;
use coral_plan_analysis::tiles::*;
use coral_spec::model::value::WordKindData;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(l: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear: l, words }
}

/// One allocation of one 64-byte tile; buffer 0 is that tile.
fn frame() -> FrameData {
    FrameData {
        params: vec![],
        allocs: vec![AllocData {
            device: 0,
            tiles: vec![lin(64, vec![])],
        }],
        buffers: vec![BufferData {
            alloc: 0,
            first: 0,
            count: 1,
        }],
    }
}

/// `n` four-byte elements of buffer `b`, from byte 0.
fn view(b: u64, n: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: aff(lin(0, vec![(4, VarData::Dim(0))]), vec![]),
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(n, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// An event that reads and writes `v`, with integer postconditions `post`.
fn event(v: ViewData, w: ViewData, post: Vec<AssertData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![v],
        writes: vec![w],
        int_pre: vec![],
        int_post: post,
    }
}

fn lists(e: &EventData) -> Option<(Vec<usize>, Vec<usize>)> {
    let f = frame();
    let bases = tile_bases(&f);
    assert!(bases.is_some(), "the frame's tiles fit");
    let (bases, nt) = bases.unwrap_or_default();
    let t = Tiles { bases, nt };
    event_lists(&f, &t, e, &mut 0).map(|a| (a.reads, a.writes))
}

#[test]
fn a_plain_event_is_listed() {
    // Sixteen bytes of the one tile, read and written: tile 0 in both lists.
    assert_eq!(
        lists(&event(view(0, 4), view(0, 4), vec![])),
        Some((vec![0], vec![0]))
    );
}

#[test]
fn a_cell_past_its_buffer_is_refused() {
    // 32 elements of 4 bytes is 128 bytes, past the 64-byte buffer.
    assert_eq!(lists(&event(view(0, 32), view(0, 4), vec![])), None);
    assert_eq!(lists(&event(view(0, 4), view(0, 32), vec![])), None);
}

#[test]
fn a_cell_of_a_missing_buffer_is_refused() {
    assert_eq!(lists(&event(view(5, 4), view(0, 4), vec![])), None);
}

#[test]
fn an_integer_fact_past_its_table_is_refused() {
    // `PT[100] >= 0`: the word lies at byte 400 of a 64-byte table.
    let word = WordData {
        buffer: BufferIx(0),
        index: lin(100, vec![]),
        kind: WordKindData::U32,
    };
    let fact = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(lin(0, vec![]), vec![(1, word)]),
    };
    assert_eq!(lists(&event(view(0, 4), view(0, 4), vec![fact])), None);
}

/// A buffer's run of tiles that stands on the list is not put there again. A shorter run from the
/// same tile does not hide a longer one, nor two tiles that follow in the list but not in number.
#[test]
fn a_run_is_listed_once() {
    let mut f = frame();
    f.allocs[0].tiles = (0..8).map(|_| lin(64, vec![])).collect();
    let runs = [(2, 3), (2, 6), (0, 2), (1, 2)];
    f.buffers = runs
        .map(|(first, count)| BufferData {
            alloc: 0,
            first,
            count,
        })
        .into();
    let (bases, nt) = tile_bases(&f).unwrap_or_default();
    let list = |of: &[usize]| {
        let mut ts = vec![];
        for b in of {
            list_run(&f, &bases, nt, *b, &mut ts, &mut 0);
        }
        ts
    };
    assert_eq!(list(&[0, 0, 0]), [2, 3, 4]);
    assert_eq!(list(&[0, 1, 0, 1, 1]), [2, 3, 4, 2, 3, 4, 5, 6, 7]);
    assert_eq!(list(&[1, 0]), [2, 3, 4, 5, 6, 7]);
    assert_eq!(list(&[2, 1, 3]), [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(list(&[1, 2, 3]), [2, 3, 4, 5, 6, 7, 0, 1, 1, 2]);
}
