//! The cache write's `Apart` fact is recognized by its shape, and each way to change the shape is
//! not.
use coral_plan_ir::data::{AffineData, AssertData, FamilyData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_units::paged_read::TableAt;

use super::apart_kv::read_kv_ids;

fn linear(constant: i64, terms: Vec<(i64, u64)>) -> LinearData {
    LinearData {
        constant,
        terms: terms
            .into_iter()
            .map(|(c, d)| (c, VarData::Dim(d)))
            .collect(),
        stride_terms: Vec::new(),
    }
}

fn param(p: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(p)))],
        stride_terms: Vec::new(),
    }
}

fn word(buffer: u64, index: LinearData, kind: WordKindData) -> WordData {
    WordData {
        buffer: BufferIx(buffer),
        index,
        kind,
    }
}

/// `kv_write::apart` as the kernel writes it, the lengths at word 64 and the starts at word 128 of
/// buffer 5 (as real plans place them), with `starts_next` the constant of `T[s+1]`'s index (129 in
/// the real fact).
fn apart(starts_next: i64, value_coef: i64) -> AssertData {
    apart_from(starts_next, value_coef, None)
}

/// The same fact with the word that counts from a batched request's first listed page, as
/// `kv_store_slid` writes it: its coefficient, and where the first pages lie in buffer 5.
fn apart_from(starts_next: i64, value_coef: i64, first: Option<(i64, i64)>) -> AssertData {
    let slot = word(3, linear(0, vec![(1, 0)]), WordKindData::I64);
    let live = AffineData {
        linear: linear(0, vec![]),
        words: vec![(1, slot)],
    };
    let len = word(5, linear(64, vec![(1, 0)]), WordKindData::I32);
    let t_next = word(5, linear(starts_next, vec![(1, 0)]), WordKindData::I32);
    let t_s = word(5, linear(128, vec![(1, 0)]), WordKindData::I32);
    let bt = word(4, linear(0, vec![(8192, 0), (1, 1)]), WordKindData::I32);
    let first = first.map(|(by, at)| (by, word(5, linear(at, vec![(1, 0)]), WordKindData::I32)));
    let left = FamilyData {
        rank: 1,
        bounds: vec![param(1)],
        guards: vec![live.clone()],
        value: live,
    };
    let right = FamilyData {
        rank: 3,
        bounds: vec![param(2), linear(8192, vec![]), linear(16, vec![])],
        guards: vec![AffineData {
            linear: linear(-1, vec![(-16, 1), (-1, 2)]),
            words: [(1, len), (-1, t_next), (1, t_s)]
                .into_iter()
                .chain(first)
                .collect(),
        }],
        value: AffineData {
            linear: linear(0, vec![(1, 2)]),
            words: vec![(value_coef, bt)],
        },
    };
    AssertData::Apart { left, right }
}

#[test]
fn the_cache_writes_fact_is_recognized_with_its_ids() {
    let ids = read_kv_ids(&apart(129, 16)).expect("the cache write's fact");
    assert_eq!(
        (ids.slots, ids.block),
        (TableAt { buf: 3, at: 0 }, BufferIx(4))
    );
    assert_eq!(
        (ids.lens, ids.starts),
        (TableAt { buf: 5, at: 64 }, TableAt { buf: 5, at: 128 })
    );
    assert_eq!(
        (ids.token_count_param, ids.reqs, ids.width, ids.cells),
        (ParamIx(1), ParamIx(2), 8192, 16)
    );
    assert_eq!(ids.first, None);
}

#[test]
fn a_write_that_counts_from_a_rows_first_page_is_recognized() {
    let ids = read_kv_ids(&apart_from(129, 16, Some((-16, 192)))).expect("the cache write's fact");
    assert_eq!(ids.first, Some(TableAt { buf: 5, at: 192 }));
    // The word is added instead of subtracted; and it counts a page as one cell.
    assert!(read_kv_ids(&apart_from(129, 16, Some((16, 192)))).is_none());
    assert!(read_kv_ids(&apart_from(129, 16, Some((-1, 192)))).is_none());
}

/// The slots of a second store lie after those of the first, in one buffer.
#[test]
fn a_second_slot_table_is_recognized_at_its_place() {
    let second_table = |guard: i64, value: i64| {
        let mut fact = apart(129, 16);
        let AssertData::Apart { left, .. } = &mut fact else {
            panic!("an Apart fact")
        };
        left.guards[0].words[0].1.index.constant = guard;
        left.value.words[0].1.index.constant = value;
        read_kv_ids(&fact).map(|ids| ids.slots)
    };
    assert_eq!(second_table(256, 256), Some(TableAt { buf: 3, at: 256 }));
    // The word that says whether a batch token is live belongs to another batch token.
    assert_eq!(second_table(0, 256), None);
}

#[test]
fn a_shifted_start_word_is_not_the_cache_writes_fact() {
    assert!(read_kv_ids(&apart(128, 16)).is_none());
}

#[test]
fn a_value_with_another_page_size_is_not_the_cache_writes_fact() {
    assert!(read_kv_ids(&apart(129, 8)).is_none());
}

#[test]
fn another_kind_of_fact_is_not_the_cache_writes_fact() {
    let fact = AssertData::Distinct {
        rank: 1,
        bounds: vec![param(1)],
        guards: vec![],
        value: AffineData {
            linear: linear(0, vec![]),
            words: vec![],
        },
    };
    assert!(read_kv_ids(&fact).is_none());
}
