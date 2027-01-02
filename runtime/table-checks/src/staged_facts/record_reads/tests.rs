//! Compares the walk's answer about one read with the read's own bytes, checked one by one: every
//! read of a small set of places and sizes, over a block with a table and with rows that have bytes
//! between them.
use super::{push_state, Filled, InboxReadWalk, MOST_VALUES_IN_TURN};
use crate::staged_facts::kept_block::tables::tables_of;
use crate::staged_facts::record_check::InboxPart;
use crate::staged_facts::record_write_runs::RunsWritePlan;
use crate::staged_facts::record_write_states::StateWritePlan;
use crate::staged_facts::record_writer::{PlanBlockWriter, WriterFault};
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData;

const INBOX: BufferIx = BufferIx(7);
/// The part's first byte in the block.
const START: usize = 3;

fn number(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The bytes that `spans` fill, row by row, in a block of `n` bytes.
fn bytes_of(spans: &[Filled], n: usize) -> Vec<bool> {
    let mut out = vec![false; n];
    for s in spans {
        for at in (s.from..s.to).step_by(s.step) {
            out[at..(at + s.len).min(s.to)].fill(true);
        }
    }
    out
}

/// Two blocks. One has two tables and then rows of 2 bytes, each 5 bytes after the one before. The
/// other has only rows of 4 bytes, each 8 bytes after the one before.
fn blocks() -> [(Vec<Filled>, usize); 2] {
    let table = |from: usize, len: usize| Filled {
        from,
        to: from + len,
        step: len,
        len,
    };
    [
        (
            vec![
                table(START, 4),
                table(START + 6, 3),
                Filled {
                    from: START + 10,
                    to: START + 10 + 3 * 5 + 2,
                    step: 5,
                    len: 2,
                },
            ],
            START + 30,
        ),
        (
            vec![Filled {
                from: START + 4,
                to: START + 4 + 2 * 8 + 4,
                step: 8,
                len: 4,
            }],
            START + 24,
        ),
    ]
}

fn walk(spans: Vec<Filled>, parts: &[InboxPart]) -> InboxReadWalk<'_> {
    InboxReadWalk {
        parts,
        params: &[],
        spans,
        plugin: &[],
        windows: vec![],
        consts: vec![],
        same: vec![(INBOX, 0)],
        loose: vec![],
        groups: vec![],
        lens_before: vec![],
        unfilled: vec![],
    }
}

#[test]
fn a_read_passes_only_if_each_of_its_bytes_is_filled() {
    let (mut one, mut two) = ([0, 0], [0, 0]);
    for (spans, end) in blocks() {
        let filled = bytes_of(&spans, end);
        let parts = [InboxPart {
            buffer: INBOX,
            start: START,
            end,
        }];
        let reads = walk(spans, &parts);
        let has = |b: i64| filled.get(START + b as usize).copied().unwrap_or(false);
        for (from, width) in (0..16).flat_map(|f| [1, 2, 4].map(|w| (f, w))) {
            for (items, step) in (1..5).flat_map(|n| [0, 1, 2, 4, 5, 8].map(|s| (n, s))) {
                for (cols, next) in [(1, 0), (2, 1), (2, 2), (3, 1), (2, 5), (3, 8)] {
                    let terms = vec![(next, VarData::Dim(1)), (step, VarData::Dim(0))];
                    let l = LinearData {
                        constant: from,
                        terms,
                        stride_terms: vec![],
                    };
                    let got = reads.reach(
                        INBOX,
                        &l,
                        &[number(items), number(cols)],
                        1,
                        width as u64,
                        false,
                    );
                    let places =
                        (0..items).flat_map(|r| (0..cols).map(move |c| from + r * step + c * next));
                    let read: Vec<i64> = places.flat_map(|p| p..p + width).collect();
                    let right = read.iter().all(|b| has(*b));
                    let case = format!(
                        "{width} bytes from {from}, {items} by {step}, {cols} by {next}: {got:?}"
                    );
                    assert!(right || got.is_err(), "{case}");
                    if cols == 1 {
                        // With one coordinate the answer is exact, and the byte that a refusal
                        // names is read and not filled.
                        assert_eq!(got.is_ok(), right, "{case}");
                        if let Err(WriterFault::Unwritten { at, .. }) = got {
                            assert!(read.contains(&(at as i64)) && !has(at as i64), "{case}");
                        }
                        one[usize::from(right)] += 1;
                    } else if right {
                        two[usize::from(got.is_ok())] += 1;
                    }
                }
            }
        }
    }
    // Both answers came up, and only a few of the right reads with two coordinates are refused.
    assert!(one.iter().all(|n| *n > 100), "{one:?}");
    assert!(two[1] > 100 && two[0] * 10 < two[1], "{two:?}");
}

#[test]
fn a_read_of_too_many_rows_with_bytes_between_them_is_refused_by_name() {
    let items = MOST_VALUES_IN_TURN + 1;
    let end = START + items as usize * 8;
    let parts = [InboxPart {
        buffer: INBOX,
        start: START,
        end,
    }];
    let reads = walk(
        vec![Filled {
            from: START + 4,
            to: end,
            step: 8,
            len: 4,
        }],
        &parts,
    );
    let second = |n: i64| {
        let l = LinearData {
            constant: 1,
            terms: vec![(2, VarData::Dim(0))],
            stride_terms: vec![],
        };
        reads.reach(INBOX, &l, &[number(n)], 4, 4, false)
    };
    assert_eq!(
        second(items),
        Err(WriterFault::Rows {
            buffer: INBOX,
            rows: items
        })
    );
    assert_eq!(second(MOST_VALUES_IN_TURN), Ok(()));
}

/// **The bytes that the walk counts as a store's are exactly those of its columns in the kept
/// block**: with one unit for each request and with several, with and without a table of cells, and
/// with and without starts. A plan whose requests write four units each reads four words for each
/// request.
#[test]
fn a_stores_filled_bytes_are_those_that_its_writer_writes() {
    const REQUESTS: usize = 3;
    let kind = WordKindData::I32;
    for keeps in [1, 2, 4] {
        for (cells, starts) in [(false, false), (true, false), (false, true), (true, true)] {
            // The tables lie in this order, with 4 bytes between one and the next.
            let mut end = START;
            let mut table = |words: usize| {
                let at = end;
                end += 4 * words + 4;
                at
            };
            let (from_at, to_at) = (table(REQUESTS), table(REQUESTS * keeps));
            let (cell_at, has_at) = (cells.then(|| table(REQUESTS)), table(REQUESTS));
            let starts_at = starts.then(|| (table(REQUESTS + 1), kind));
            let (requests, keeps) = (REQUESTS as u32, keeps as u32);
            let store = StateWritePlan {
                store: 0,
                from_at,
                to_at,
                cell_at,
                kind,
                has_at,
                has_kind: kind,
                starts_at,
                cut_at: None,
                requests,
                keeps,
            };
            let mut spans = vec![];
            assert!(push_state(&mut spans, &store));
            let w = PlanBlockWriter {
                block_len: end,
                part_starts: vec![],
                cells_plans: vec![],
                picks_plan: None,
                feed_plan: None,
                aux_inputs_plan: None,
                states_plan: vec![store],
                runs_plan: RunsWritePlan {
                    lists: vec![],
                    tables: vec![],
                },
                beside_plan: vec![],
                leaves_plan: vec![],
                windows_plan: vec![],
                groups_plan: vec![],
                lens_before_plan: vec![],
                consts_plan: vec![],
            };
            let mut written = vec![false; end];
            for t in tables_of(&w).expect("a column for each table") {
                (0..t.at.n).for_each(|k| written[t.at.at + k * t.at.step..][..4].fill(true));
            }
            assert_eq!(
                bytes_of(&spans, end),
                written,
                "{keeps} units a row, cells {cells}, starts {starts}"
            );
        }
    }
}

/// The fact that word `r` of a table is at least (`sign` 1) or at most (`sign` -1) `by * r + from`,
/// for `n` rows, in the plan's form `n + c * w >= 0`. If `n` is `None` it is about one word alone.
fn bound(n: Option<i64>, sign: i64, [by, from]: [i64; 2], first: i64) -> AssertData {
    let by_item = |c: i64| {
        if n.is_some() && c != 0 {
            vec![(c, VarData::Dim(0))]
        } else {
            vec![]
        }
    };
    let line = |constant, c| LinearData {
        constant,
        terms: by_item(c),
        stride_terms: vec![],
    };
    AssertData::AllHold {
        rank: u64::from(n.is_some()),
        bounds: n.into_iter().map(number).collect(),
        guards: vec![],
        conclusion: AffineData {
            linear: line(-sign * from, -sign * by),
            words: vec![(
                sign,
                WordData {
                    buffer: INBOX,
                    index: line(first, 1),
                    kind: WordKindData::I64,
                },
            )],
        },
    }
}

/// **A table that two facts pin is written in every record**: "word `r` is `r`" gives each of its
/// words its number, and the bytes count as filled for a kernel's read. Controls: with only the
/// bound from below, or with two bounds that leave a choice, nothing fills it; and where another
/// table lies in one of its words, it takes no constants.
#[test]
fn a_table_that_its_facts_pin_takes_constants() {
    const N: i64 = 5;
    let part = [InboxPart {
        buffer: INBOX,
        start: START,
        end: START + 8 * N as usize,
    }];
    let of = |facts: &[AssertData], spans| {
        let mut reads = walk(spans, &part);
        let said = reads.add_consts(facts);
        (said, reads)
    };
    let (below, above) = (bound(Some(N), 1, [1, 0], 0), bound(Some(N), -1, [1, 0], 0));
    let (said, reads) = of(&[below.clone(), above.clone()], vec![]);
    assert_eq!(said, Ok(()));
    let got: Vec<_> = reads.consts.iter().map(|c| (c.at, c.value)).collect();
    assert_eq!(
        got,
        (0..N)
            .map(|r| (START + 8 * r as usize, r))
            .collect::<Vec<_>>()
    );
    assert!(reads.bounds_const(&below) && reads.bounds_const(&above));
    let whole = |reads: &InboxReadWalk<'_>, consts| {
        reads.run(INBOX, &number(0), &[], 1, 8 * N as u64, consts)
    };
    assert_eq!(whole(&reads, true), Ok(()));
    assert!(
        whole(&reads, false).is_err(),
        "a value of the plan may not lie in constants"
    );
    let table = Filled {
        from: START + 16,
        to: START + 24,
        step: 8,
        len: 8,
    };
    for (facts, spans) in [
        (vec![below.clone()], vec![]),
        (vec![below.clone(), bound(Some(N), -1, [1, 1], 0)], vec![]),
        (vec![below, above], vec![table]),
    ] {
        let (said, reads) = of(&facts, spans);
        assert_eq!((said, reads.consts.len()), (Ok(()), 0));
        assert!(whole(&reads, true).is_err());
    }
}

/// **A word that another fact forbids refuses the plan at its startup**, since the fact does not
/// hold of the constant. So do a number that the word cannot hold, a table longer than the walk
/// checks, and two tables that share a byte.
#[test]
fn a_forbidden_constant_is_no_constant() {
    let part = [InboxPart {
        buffer: INBOX,
        start: START,
        end: START + 64,
    }];
    let pinned = |by, first| [bound(Some(5), 1, by, first), bound(Some(5), -1, by, first)];
    let mut reads = walk(vec![], &part);
    assert_eq!(reads.add_consts(&pinned([1, 0], 0)), Ok(()));
    assert!(
        reads.bounds_const(&bound(None, -1, [0, 3], 3)),
        "word 3 is 3 at the most"
    );
    assert!(
        !reads.bounds_const(&bound(None, -1, [0, 2], 3)),
        "word 3 is 2 at the most"
    );
    assert!(
        !reads.bounds_const(&bound(Some(5), -1, [0, 3], 0)),
        "each word is 3 at the most"
    );
    assert!(
        !reads.bounds_const(&bound(Some(6), -1, [0, 9], 0)),
        "word 5 has no number"
    );
    let refused = |word| {
        Err(WriterFault::Constant {
            buffer: INBOX,
            word,
        })
    };
    let second = pinned([1, 0], 1);
    assert_eq!(reads.add_consts(&second), Ok(()));
    assert!(
        reads.bounds_const(&second[0]) && !reads.bounds_const(&second[1]),
        "of two tables over the same words the larger numbers stand"
    );
    let long = [
        bound(Some(MOST_VALUES_IN_TURN + 1), 1, [1, 0], 0),
        bound(Some(MOST_VALUES_IN_TURN + 1), -1, [1, 0], 0),
    ];
    assert_eq!(walk(vec![], &part).add_consts(&long), refused(0));
}
