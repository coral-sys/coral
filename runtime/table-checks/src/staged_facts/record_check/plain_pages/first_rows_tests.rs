//! Tests of the first positions in a pass's block against the session's numbers: right ones are
//! accepted, and each wrong one is refused by its table and batched request.
use super::super::super::super::record_uploads::BlockUpload;
use super::super::super::InboxPart;
use super::super::{PassPositions, PassFault};
use super::super::super::super::apart_kv::KvIds;
use super::{check_ends, check_first};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData;
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::first_positions::FirstTable;

/// The GPU's copy of the block. Its part of the block starts after 8 bytes of another part.
const BLOCK: BufferIx = BufferIx(6);
const FROM: usize = 8;
/// The words of a table: two for the batched requests of the tests, and two after them.
const REQUESTS: i64 = 4;

/// The lengths that end the reads. `check_first` does not look at them.
const LENS: TableAt = TableAt { buf: 6, at: 13 };

/// The tables of three stages, at the words 1, 5 and 9 of the copy.
fn tables() -> Vec<FirstTable> {
    let at = |at| FirstTable {
        at: TableAt { buf: BLOCK.0, at },
        rows: REQUESTS,
        pages: BufferIx(0),
        width: 3,
        ends: LENS,
        stored: LENS,
    };
    vec![at(1), at(5), at(9)]
}

/// A block whose three tables hold these words. The word before them and the 8 bytes of the other
/// part are 7.
fn block(words: [[i32; 4]; 3]) -> Vec<u8> {
    [7; 3]
        .into_iter()
        .chain(words.into_iter().flatten())
        .flat_map(i32::to_le_bytes)
        .collect()
}

fn check(first: &[u32], bytes: &[u8]) -> Result<(), (usize, PassFault)> {
    let part = InboxPart {
        buffer: BufferIx(8),
        start: FROM,
        end: bytes.len(),
    };
    let u = BlockUpload {
        unit: 3,
        contract: 0,
        part,
        slot: BufferIx(9),
        dev: BLOCK,
        from: vec![],
        like: None,
    };
    let passes = vec![PassPositions { old: 9, count: 1 }; 2];
    check_first(bytes, first, &tables(), &[u], &[&passes, &passes, &passes])
}

/// The refusal of table `table` at batched request `row`.
fn at(table: usize, batch_index: usize) -> Result<(), (usize, PassFault)> {
    Err((0, PassFault::First { table, batch_index }))
}

/// A new chat, one that begins with a text that another wrote, and one whose later pages came back.
/// A number may be 0, a position inside a page, or all that is there.
#[test]
fn the_sessions_numbers_are_accepted() {
    for first in [[0i32, 0], [0, 6], [9, 3]] {
        let words = [first[0], first[1], 0, 0];
        assert_eq!(
            check(&first.map(|x| x as u32), &block([words; 3])),
            Ok(()),
            "{first:?}"
        );
    }
}

/// **Planted fault 4**: the first row of batched request 1 stands at batched request 0.
#[test]
fn the_number_of_the_next_row_is_refused() {
    assert_eq!(check(&[5, 2], &block([[2, 5, 0, 0]; 3])), at(0, 0));
    assert_eq!(check(&[5, 2], &block([[5, 5, 0, 0]; 3])), at(0, 1));
}

/// **Planted fault 5**: the word is the caller's own, such as 0 for each: every row of the request
/// would be read. One less than the session's number, or more, is another number too.
#[test]
fn a_number_of_the_callers_is_refused() {
    assert_eq!(check(&[5, 2], &block([[0; 4]; 3])), at(0, 0));
    for other in [4, 6, -1] {
        assert_eq!(
            check(&[5, 2], &block([[other, 2, 0, 0]; 3])),
            at(0, 0),
            "{other}"
        );
    }
}

/// Each stage has a table of its own, and each is checked.
#[test]
fn one_stage_of_three_with_another_number_is_refused() {
    for k in 0..3 {
        let mut words = [[5, 2, 0, 0]; 3];
        words[k][1] = 0;
        assert_eq!(check(&[5, 2], &block(words)), at(k, 1));
    }
}

/// After the last batched request the table says 0.
#[test]
fn a_number_behind_the_last_row_is_refused() {
    assert_eq!(check(&[5, 2], &block([[5, 2, 0, 1]; 3])), at(0, 3));
}

/// A list with another number of entries than the passes have batched requests is refused, and so
/// is a table that the block does not hold whole.
#[test]
fn a_list_of_another_length_is_refused() {
    let bytes = block([[5, 2, 0, 0]; 3]);
    assert_eq!(check(&[5], &bytes), Err((0, PassFault::Count)));
    assert_eq!(check(&[5, 2, 0], &bytes), Err((0, PassFault::Count)));
    assert_eq!(check(&[5, 2], &bytes[..bytes.len() - 4]), at(2, 3));
}

/// A plan with such a table is refused without a pass, and one without a table asks for nothing.
#[test]
fn without_a_pass_there_are_no_first_rows() {
    let bytes = block([[0; 4]; 3]);
    assert_eq!(
        check_first(&bytes, &[], &tables(), &[], &[]),
        Err((0, PassFault::None))
    );
    assert_eq!(check_first(&bytes, &[], &[], &[], &[]), Ok(()));
}

/// Where the reads end: at 9 for batched request 0, which had 6 positions and got 3, at 4 for
/// batched request 1, and at 0 after them.
#[test]
fn reads_end_where_the_rows_of_their_pass_do() {
    let at = |at| TableAt { buf: BLOCK.0, at };
    let ids = |lens| KvIds {
        slots: at(20),
        slot_kind: WordKindData::I64,
        token_count_param: ParamIx(0),
        reqs: ParamIx(1),
        lens,
        starts: at(30),
        block: BufferIx(0),
        kind: WordKindData::I32,
        width: 3,
        cells: 4,
        first: None,
    };
    let requests = [
        PassPositions { old: 6, count: 3 },
        PassPositions { old: 4, count: 0 },
    ];
    let asked = |lens: [i32; 4], of| {
        let bytes: Vec<u8> = [7; 15]
            .into_iter()
            .chain(lens)
            .flat_map(i32::to_le_bytes)
            .collect();
        let part = InboxPart {
            buffer: BufferIx(8),
            start: FROM,
            end: bytes.len(),
        };
        let u = BlockUpload {
            unit: 3,
            contract: 0,
            part,
            slot: BufferIx(9),
            dev: BLOCK,
            from: vec![],
            like: None,
        };
        check_ends(&bytes, &requests, &ids(of), &tables(), &u)
    };
    assert_eq!(asked([9, 4, 0, 0], LENS), Ok(()));
    // Planted: one row too many, or too few; and the length of an older record behind the last
    // batched request.
    for (lens, batch_index) in [
        ([10, 4, 0, 0], 0),
        ([8, 4, 0, 0], 0),
        ([9, 5, 0, 0], 1),
        ([9, 4, 0, 12], 3),
    ] {
        assert_eq!(
            asked(lens, LENS),
            Err(PassFault::End {
                table: 0,
                batch_index
            }),
            "{lens:?}"
        );
    }
    // No read of these tables ends by the lengths of another pass.
    assert_eq!(asked([1; 4], at(5)), Ok(()));
}

/// A pass that keeps nothing reads by lengths of its own, the words from 13 on. The pass that
/// stored in front of it has the lengths at another place: 9 for batched request 0, and 4 for
/// batched request 1. **Planted, as a lying server would write them**: a read past those, by the
/// numbers of the other request, below 0, and after the last batched request.
#[test]
fn a_pass_that_keeps_nothing_reads_what_the_one_in_front_of_it_left() {
    let stored = TableAt {
        buf: BLOCK.0,
        at: 40,
    };
    let reads: Vec<_> = tables()
        .into_iter()
        .map(|t| FirstTable { stored, ..t })
        .collect();
    let ids = KvIds {
        slots: TableAt { buf: 6, at: 20 },
        slot_kind: WordKindData::I64,
        token_count_param: ParamIx(0),
        reqs: ParamIx(1),
        lens: stored,
        starts: TableAt { buf: 6, at: 30 },
        block: BufferIx(0),
        kind: WordKindData::I32,
        width: 3,
        cells: 4,
        first: None,
    };
    let requests = [
        PassPositions { old: 6, count: 3 },
        PassPositions { old: 4, count: 0 },
    ];
    let asked = |lens: [i32; 4]| {
        let bytes: Vec<u8> = [7; 15]
            .into_iter()
            .chain(lens)
            .flat_map(i32::to_le_bytes)
            .collect();
        let part = InboxPart {
            buffer: BufferIx(8),
            start: FROM,
            end: bytes.len(),
        };
        let u = BlockUpload {
            unit: 3,
            contract: 0,
            part,
            slot: BufferIx(9),
            dev: BLOCK,
            from: vec![],
            like: None,
        };
        check_ends(&bytes, &requests, &ids, &reads, &u)
    };
    // At the end of what was stored, and before it, as after a draft token that was rejected.
    for lens in [[9, 4, 0, 0], [7, 4, 0, 0], [0; 4]] {
        assert_eq!(asked(lens), Ok(()), "{lens:?}");
    }
    for (lens, batch_index) in [
        ([10, 4, 0, 0], 0),
        ([4, 9, 0, 0], 1),
        ([-1, 4, 0, 0], 0),
        ([9, 4, 1, 0], 2),
    ] {
        assert_eq!(
            asked(lens),
            Err(PassFault::End {
                table: 0,
                batch_index
            }),
            "{lens:?}"
        );
    }
}
