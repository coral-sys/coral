//! A unit never writes a word that one of its views loads (`words::check_view_kept`): a write on
//! the tile of such a word is refused, and so is one that may leave its buffer, whichever of the
//! view's words comes first; and that the unit's writes fit is asked once for a view, not for each
//! of its words.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_units::words::{check_view_kept, WritesSeen};
use coral_spec::model::value::WordKindData;

/// Buffers of 64 bytes, each a tile of its own: the words that the view loads, those that name the
/// places of the writes, what is written, and further words.
const LOADED: u64 = 0;
const PLACES: u64 = 1;
const WRITTEN: u64 = 2;
const MORE: u64 = 3;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn frame() -> FrameData {
    let tile = || AllocData {
        device: 0,
        tiles: vec![lin(64, vec![])],
    };
    FrameData {
        params: vec![],
        allocs: (0..4).map(|_| tile()).collect(),
        buffers: (0..4)
            .map(|alloc| BufferData {
                alloc,
                first: 0,
                count: 1,
            })
            .collect(),
    }
}

/// Word 0 of buffer `b`, or the one that the first coordinate names.
fn word(b: u64, terms: Vec<(i64, VarData)>) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index: lin(0, terms),
        kind: WordKindData::U32,
    }
}

fn view(rows: i64) -> ViewData {
    ViewData {
        rank: 1,
        bounds: vec![lin(rows, vec![])],
        guards: vec![],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The view that loads word 0 of each buffer of `words`.
fn loads(words: &[u64]) -> ViewData {
    let guard = |b: &u64| AffineData {
        linear: lin(0, vec![]),
        words: vec![(1, word(*b, vec![]))],
    };
    ViewData {
        guards: words.iter().map(guard).collect(),
        ..view(4)
    }
}

/// Word 0 of [`PLACES`] is at most `most`.
fn at_most(most: i64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(1, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(most, vec![]),
            words: vec![(-1, word(PLACES, vec![(1, VarData::Dim(0))]))],
        },
    }
}

/// Twenty writes of 4 floats of buffer `b`, each in the one of its four parts that a word names.
/// The fact that bounds the word at `most` is the last of a hundred.
fn unit(b: u64, most: i64) -> Vec<EventData> {
    let part = CellData {
        buffer: BufferIx(b),
        offset: AffineData {
            linear: lin(0, vec![(4, VarData::Dim(0))]),
            words: vec![(16, word(PLACES, vec![]))],
        },
        width: 4,
    };
    let write = ViewData {
        write_units: vec![part],
        ..view(4)
    };
    vec![EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![write; 20],
        int_pre: (0..99)
            .map(|i| at_most(1_000 + i))
            .chain([at_most(most)])
            .collect(),
        int_post: vec![],
    }]
}

fn kept(unit: &Vec<EventData>, words: &[u64]) -> (bool, u64) {
    let mut steps = 0;
    let said = check_view_kept(
        &frame(),
        unit,
        &loads(words),
        &mut WritesSeen::new(),
        &mut steps,
    );
    (said, steps)
}

#[test]
fn words_that_the_unit_does_not_write_are_kept() {
    assert!(kept(&unit(WRITTEN, 3), &[LOADED, MORE, PLACES]).0);
}

#[test]
fn a_word_that_the_unit_writes_is_refused_wherever_it_stands() {
    for words in [[WRITTEN, LOADED, MORE], [LOADED, MORE, WRITTEN]] {
        assert!(!kept(&unit(WRITTEN, 3), &words).0, "{words:?}");
    }
}

#[test]
fn a_write_that_may_leave_its_buffer_is_refused() {
    assert!(!kept(&unit(WRITTEN, 4), &[LOADED]).0);
    assert!(kept(&unit(WRITTEN, 4), &[]).0, "a view that loads no word");
}

#[test]
fn whether_the_writes_fit_is_asked_once_for_a_view() {
    let unit = unit(WRITTEN, 3);
    let (one, twelve) = (kept(&unit, &[LOADED]), kept(&unit, &[LOADED; 12]));
    assert!(one.0 && twelve.0);
    assert!(
        twelve.1 < 2 * one.1,
        "steps {} for one word, {} for twelve",
        one.1,
        twelve.1
    );
}
