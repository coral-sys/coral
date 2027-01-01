use super::{all_entry_rows, all_entry_rows_of_128, all_index_entry_rows};
use crate::pools::v4::{ENTRY_PAGES, REQUESTS, WINDOW_PAGES};
use coral_plan_contract_builders::WhyNot;
use coral_plan_schema::contract_data::{AssertWire, ViewWire};
use coral_plan_schema::declared::DeclaredWire;

/// The array of a view, the first byte of a row that it names, and the byte behind its last.
fn span(d: &DeclaredWire, v: &ViewWire) -> (&'static str, i64, i64) {
    let c = &v.cells[0];
    let from = c.offset.linear.constant;
    let name = d.buffers[c.buffer.0 as usize].name;
    (name, from, from + v.bounds[2].constant * c.width as i64)
}

/// **An entry is made and stored by one launch**: on each chip its three values go into the chip's
/// own arrays, as a window's row does, with what fills the row beside them, which is no value; it
/// is made of the chip's own values and gates, 8 rows for a block of 4 and 128 for one of 128.
#[test]
fn an_entry_is_stored_by_the_launch_that_makes_it() {
    type Said = fn(u64, &[i64]) -> Result<DeclaredWire, WhyNot>;
    let both: [(Said, i64, i64); 2] = [
        (all_entry_rows::said, 128, 8),
        (all_entry_rows_of_128::said, 64, 128),
    ];
    for (said, width, window) in both {
        for rows in [32, 1024] {
            let sizes = [
                rows,
                REQUESTS as i64,
                WINDOW_PAGES as i64,
                ENTRY_PAGES as i64,
            ];
            let d = said(0, &sizes).unwrap_or_else(|e| panic!("{width}: {e:?}"));
            assert_eq!(
                (d.contract.events.len(), d.contract.outputs.len()),
                (1, 8 * 3)
            );
            for chip in 0..8 {
                let of = |all: Vec<&ViewWire>, name: &str| -> Vec<(i64, i64)> {
                    let own = format!("{name}{chip}");
                    let spans = all.into_iter().map(|v| span(&d, v));
                    let mut own: Vec<_> =
                        spans.filter(|s| s.0 == own).map(|s| (s.1, s.2)).collect();
                    own.sort_unstable();
                    own
                };
                let outputs = || {
                    d.contract
                        .outputs
                        .iter()
                        .map(|o| &o.view)
                        .collect::<Vec<_>>()
                };
                let writes = || d.contract.events[0].writes.iter().collect::<Vec<_>>();
                let ports = || {
                    d.contract
                        .inputs
                        .iter()
                        .map(|p| &p.view)
                        .collect::<Vec<_>>()
                };
                assert_eq!(of(outputs(), "coded"), [(0, 448), (448, 455)]);
                assert_eq!(of(outputs(), "turned"), [(0, 128)]);
                assert_eq!(of(writes(), "coded"), [(0, 448), (448, 455), (455, 512)]);
                assert_eq!(of(writes(), "turned"), [(0, 128)]);
                let bytes = 4 * width;
                assert_eq!(of(ports(), "raw"), [(0, bytes), (bytes, 2 * bytes)]);
                let raw = ports()
                    .into_iter()
                    .filter(|v| span(&d, v).0 == format!("raw{chip}"));
                assert!(raw.clone().all(|v| v.bounds[1].constant == window));
            }
        }
    }
}

/// **The index's entry is made of its own compressor's part of a line and stored by one launch**,
/// 128 codes in one array and a scale in 32 bits in another, on each chip its own.
#[test]
fn an_entry_of_the_index_is_codes_and_a_scale() {
    for rows in [32, 1_024] {
        let sizes = [
            rows,
            REQUESTS as i64,
            WINDOW_PAGES as i64,
            ENTRY_PAGES as i64,
        ];
        let d = all_index_entry_rows::said(0, &sizes).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!((d.contract.events.len(), d.contract.outputs.len()), (1, 16));
        for chip in 0..8 {
            let own = |v: &ViewWire| {
                let (name, from, to) = span(&d, v);
                Some((name.strip_suffix(&chip.to_string()[..])?, from, to))
            };
            let stored = d.contract.outputs.iter().filter_map(|o| own(&o.view));
            let kept = [("index", 0, 128), ("index_scales", 0, 4)];
            assert_eq!(stored.collect::<Vec<_>>(), kept);
            let written = d.contract.events[0].writes.iter().filter_map(own);
            assert_eq!(written.collect::<Vec<_>>(), kept);
            let raw = d.contract.inputs.iter().filter_map(|p| own(&p.view));
            let raw: Vec<_> = raw.filter(|v| v.0 == "raw").collect();
            assert_eq!(raw, [("raw", 1_024, 1_152), ("raw", 1_152, 1_280)]);
        }
    }
}

/// How many operators `name` with these words the contract computes, and how many operators `name`.
fn computed(d: &DeclaredWire, name: &str, words: &[u64]) -> (usize, usize) {
    let of = d.contract.body.iter().map(|b| &d.ops[b.op as usize]);
    let of: Vec<_> = of.filter(|o| o.0 == name).collect();
    let words: Vec<_> = words.iter().map(|w| Some(*w)).collect();
    (of.iter().filter(|o| o.1 == words).count(), of.len())
}

/// **Each chip makes an eighth of an entry's numbers and one join gives all of them to every
/// chip**: eight operators of an eighth, 64 numbers and 16 of the index, over the one block or the
/// two that the entry is made of, and eight norms of the whole. Planted: a chip that makes the
/// whole entry.
#[test]
fn an_entry_is_made_in_eighths() {
    let sizes = [32, REQUESTS as i64, WINDOW_PAGES as i64, ENTRY_PAGES as i64];
    for (made, [block, before, part]) in [
        (all_entry_rows::said(0, &sizes), [4, 1, 64]),
        (all_entry_rows_of_128::said(0, &sizes), [128, 0, 64]),
        (all_index_entry_rows::said(0, &sizes), [4, 1, 16]),
    ] {
        let mut d = made.unwrap_or_else(|e| panic!("{e:?}"));
        let eighths = [block, before, part, 0];
        assert_eq!(computed(&d, "coral/block-entry", &eighths), (8, 8));
        let whole = [&[1][..], &[part; 8]].concat();
        assert_eq!(computed(&d, "coral/concat", &whole).0, 1);
        assert_eq!(
            computed(&d, "coral/rms-norm", &[1, 8 * part, 1, 1_000_000, 0]),
            (8, 8)
        );
        let node = d
            .contract
            .body
            .iter()
            .position(|b| d.ops[b.op as usize].0 == "coral/block-entry");
        let op = d.contract.body[node.expect("an eighth")].op as usize;
        d.ops[op].1[2] = Some(8 * part);
        assert_ne!(computed(&d, "coral/block-entry", &eighths), (8, 8));
    }
}

/// **The slot that an entry's place goes by is asked of every live row without a condition**: the
/// plan verifier takes a pinned place only by such a fact. That a slot from 0 on lies in the store
/// is not enough. It asks as well that the launch declares the read of these slots.
#[test]
fn the_slot_of_an_entry_is_asked_without_a_condition() {
    let sizes = [32, REQUESTS as i64, WINDOW_PAGES as i64, ENTRY_PAGES as i64];
    for made in [
        all_entry_rows::said(0, &sizes),
        all_entry_rows_of_128::said(0, &sizes),
        all_index_entry_rows::said(0, &sizes),
    ] {
        let d = made.unwrap_or_else(|e| panic!("{e:?}"));
        let asked = |f: &&AssertWire| match f {
            AssertWire::AllHold {
                guards, conclusion, ..
            } if guards.is_empty() && conclusion.linear.constant == 1 => {
                let [(1, word)] = &conclusion.words[..] else {
                    return false;
                };
                d.buffers[word.buffer.0 as usize].name == "slots_2"
            }
            _ => false,
        };
        assert_eq!(d.contract.events[0].int_pre.iter().filter(asked).count(), 1);
        // And the launch says that it reads the slot of every live row, and no more: a read whose
        // rows are the step's own number and not its size.
        let of_slots = |v: &&ViewWire| d.buffers[v.cells[0].buffer.0 as usize].name == "slots_2";
        let live = |v: &&ViewWire| v.bounds.iter().any(|b| !b.terms.is_empty());
        let reads = d.contract.events[0].reads.iter().filter(of_slots);
        assert_eq!(reads.filter(live).count(), 1);
    }
}

/// **A count of closed blocks has one name for each length of a block**, so the host has one table
/// for it: in every contract of V4 that asks it, `closed_4` or `closed_128`, and no `closed` alone.
#[test]
fn a_count_of_closed_blocks_says_its_block() {
    use crate::contracts::ranks::{v4_attention::*, v4_search::all_choices_of_entries};
    let two = [32, REQUESTS as i64, WINDOW_PAGES as i64, ENTRY_PAGES as i64];
    let one = [32, REQUESTS as i64, ENTRY_PAGES as i64];
    for (made, due) in [
        (all_entry_rows::said(0, &two), &["closed_4"][..]),
        (all_entry_rows_of_128::said(0, &two), &["closed_128"]),
        (all_index_entry_rows::said(0, &two), &["closed_4"]),
        (
            all_choices_of_entries::said(0, &one),
            &["before_4", "closed_4"],
        ),
        (
            all_attend_entries::said(0, &two),
            &["before_128", "closed_128"],
        ),
        (
            all_attend_taken_entries::said(0, &two),
            &["before_4", "closed_4"],
        ),
    ] {
        let d = made.unwrap_or_else(|e| panic!("{due:?}: {e:?}"));
        let counts = |d: &DeclaredWire| -> Vec<&'static str> {
            let all = d.buffers.iter().map(|b| b.name);
            let mut all: Vec<_> = all
                .filter(|n| n.starts_with("closed") || n.starts_with("before"))
                .collect();
            all.sort_unstable();
            all
        };
        assert_eq!(counts(&d), due);
    }
}
