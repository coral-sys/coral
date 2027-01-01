use super::{
    all_attend_entries, all_attend_entries_groups, all_attend_taken_entries,
    all_attend_taken_entries_groups, all_attend_window, all_attend_window_groups,
};
use crate::pools::v4::{ENTRY_PAGES, REQUESTS, WINDOW_PAGES};
use coral_plan_schema::contract_data::{AssertWire, ViewWire};
use coral_plan_schema::declared::DeclaredWire;

fn both() -> [(i64, DeclaredWire); 2] {
    let sizes = |rows| [rows, REQUESTS as i64, WINDOW_PAGES as i64];
    let alone = all_attend_window::said(0, &sizes(32)).unwrap_or_else(|e| panic!("{e:?}"));
    let groups =
        all_attend_window_groups::said(0, &sizes(1_024)).unwrap_or_else(|e| panic!("{e:?}"));
    [(32, alone), (1_024, groups)]
}

/// The array of a view, the first byte of a row that it names, and the byte behind its last.
fn span(d: &DeclaredWire, v: &ViewWire) -> (&'static str, i64, i64) {
    let c = &v.cells[0];
    let from = c.offset.linear.constant;
    let name = d.buffers[c.buffer.0 as usize].name;
    (name, from, from + v.bounds[2].constant * c.width as i64)
}

/// **Each rank reads its own arrays alone and all that a kept row has**: 448 codes, 7 scales, 64
/// turned numbers, of 128 positions. What fills a row behind its scales is not read. A long step
/// says the same of its values as a short one: its groups are only where the rows are computed.
#[test]
fn an_attention_reads_the_three_parts_of_each_row_of_the_window() {
    for (rows, d) in both() {
        assert_eq!(
            (d.contract.events.len(), d.contract.outputs.len()),
            (1, 8),
            "{rows}"
        );
        for chip in 0..8 {
            let own = |all: Vec<&ViewWire>, name: &str| -> Vec<(i64, i64)> {
                let name = format!("{name}{chip}");
                let spans = all.into_iter().map(|v| span(&d, v));
                let mut own: Vec<_> = spans.filter(|s| s.0 == name).map(|s| (s.1, s.2)).collect();
                own.sort_unstable();
                own
            };
            let ports: Vec<_> = d.contract.inputs.iter().map(|p| &p.view).collect();
            let reads: Vec<_> = d.contract.events[0].reads.iter().collect();
            assert_eq!(own(ports.clone(), "coded"), [(0, 448), (448, 455)]);
            assert_eq!(own(ports.clone(), "turned"), [(0, 128)]);
            assert_eq!(
                own(reads.clone(), "coded"),
                [(0, 455)],
                "its codes and scales"
            );
            assert_eq!(own(reads, "turned"), [(0, 128)]);
            let kept = ports.into_iter().filter(|v| {
                let name = span(&d, v).0;
                name == format!("coded{chip}") || name == format!("turned{chip}")
            });
            assert!(kept.clone().count() == 3 && kept.clone().all(|v| v.bounds[1].constant == 128));
        }
    }
}

/// **Over entries each rank also reads all of a request's**, 320 of blocks of 128 or 10,240 of
/// blocks of 4, whatever is taken: codes, scales and turned numbers of its own arrays, as many as
/// `closed` says. Only the attention over blocks of 4 has the truths for its last operand.
#[test]
fn an_attention_over_entries_names_all_closed_ones() {
    let sizes = |rows| {
        [
            rows,
            REQUESTS as i64,
            WINDOW_PAGES as i64,
            ENTRY_PAGES as i64,
        ]
    };
    let (short, long) = (sizes(32), sizes(1_024));
    for (made, entries, taken) in [
        (all_attend_entries::said(0, &short), 320, false),
        (all_attend_entries_groups::said(0, &long), 320, false),
        (all_attend_taken_entries::said(0, &short), 10_240, true),
        (
            all_attend_taken_entries_groups::said(0, &long),
            10_240,
            true,
        ),
    ] {
        let d = made.unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!((d.contract.events.len(), d.contract.outputs.len()), (1, 8));
        for chip in 0..8 {
            let own = |v: &ViewWire| {
                let own = span(&d, v).0.strip_suffix(&chip.to_string()[..])?;
                (own.starts_with("entr") || own == "taken").then_some((own, v.bounds[1].constant))
            };
            let ports = d.contract.inputs.iter().filter_map(|p| own(&p.view));
            let mut want = vec![("entries", entries); 2];
            want.push(("entry_turned", entries));
            // The truths are one operand of a row, not one an entry.
            want.extend(taken.then_some(("taken", 1)));
            assert_eq!(ports.collect::<Vec<_>>(), want, "chip {chip}");
            let reads = d.contract.events[0].reads.iter().filter_map(own);
            let read: Vec<_> = reads.collect();
            for of in [("entries", entries), ("entry_turned", entries)] {
                assert!(read.contains(&of), "chip {chip} reads {read:?}");
            }
            // Of an entry its codes and scales, and nothing of what fills the row behind them.
            let past = |d: &DeclaredWire| {
                let spans = d.contract.events[0].reads.iter().map(|v| span(d, v));
                let own = spans.filter(|s| s.0 == format!("entries{chip}"));
                own.filter(|s| (s.1, s.2) != (0, 455)).count()
            };
            assert_eq!(past(&d), 0, "chip {chip}");
            let mut wide = d.clone();
            let entries = |v: &&mut ViewWire| span(&d, v).0 == format!("entries{chip}");
            let mut reads = wide.contract.events[0].reads.iter_mut();
            reads.find(entries).expect("the entries").bounds[2].constant += 1;
            assert_eq!(past(&wide), 1, "chip {chip}: a filling byte is read");
        }
    }
}

/// The conclusions of the facts of `d` that name the table `of`, each as its words in their order
/// and its constant.
fn words_with(d: &DeclaredWire, of: &str) -> Vec<String> {
    let mut all = vec![];
    for fact in &d.contract.events[0].int_pre {
        let AssertWire::AllHold { conclusion, .. } = fact else {
            continue;
        };
        let word = |(times, w): &(i64, coral_plan_schema::contract_data::WordWire)| {
            let name = d.buffers[w.buffer.0 as usize].name;
            let next = if w.index.constant == 1 { "'" } else { "" };
            format!("{times} {name}{next}")
        };
        let words: Vec<_> = conclusion.words.iter().map(word).collect();
        if words.iter().any(|w| w.ends_with(of)) {
            all.push(format!(
                "{}; {}",
                words.join(", "),
                conclusion.linear.constant
            ));
        }
    }
    all
}

/// **How many rows and entries were there before the step stands in the facts in the order in which
/// the join of a store with its reader finds the count.** It compares a fact whole, so the same
/// fact in another order is another one: with `before` behind the lengths nobody would find it.
#[test]
fn the_counts_from_before_the_step_stand_in_the_order_of_the_join() {
    let sizes = [32, REQUESTS as i64, WINDOW_PAGES as i64, ENTRY_PAGES as i64];
    for (made, block) in [
        (all_attend_entries::said(0, &sizes), 128),
        (all_attend_taken_entries::said(0, &sizes), 4),
    ] {
        let d = made.unwrap_or_else(|e| panic!("{e:?}"));
        let had = [
            "1 had; 0",
            "1 had, -1 lens, 1 starts', -1 starts, 1 low; 0",
            "1 lens, -1 starts', 1 starts, -1 low, -1 had; 0",
        ];
        assert_eq!(words_with(&d, "had"), had);
        let before = [
            format!("1 before_{block}; 0"),
            format!(
                "{block} before_{block}, -1 lens, 1 starts', -1 starts; {}",
                block - 1
            ),
            format!("1 lens, -1 starts', 1 starts, -{block} before_{block}; 0"),
        ];
        assert_eq!(words_with(&d, &format!("before_{block}")), before);
    }
}
