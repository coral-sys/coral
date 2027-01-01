use super::{all_raw_rows, all_raw_rows_of_two, all_window_rows};
use crate::pools::v4::{REQUESTS, WINDOW_PAGES};
use coral_plan_schema::contract_data::ViewWire;
use coral_plan_schema::declared::DeclaredWire;
use std::collections::BTreeSet;

fn made(rows: i64) -> DeclaredWire {
    let sizes = [rows, REQUESTS as i64, WINDOW_PAGES as i64];
    all_window_rows::said(0, &sizes).unwrap_or_else(|e| panic!("{rows} rows: {e:?}"))
}

/// The array of a view, the first byte of a row that it names, and the byte behind its last.
fn span(d: &DeclaredWire, v: &ViewWire) -> (&'static str, i64, i64) {
    let c = &v.cells[0];
    let from = c.offset.linear.constant;
    let name = d.buffers[c.buffer.0 as usize].name;
    (name, from, from + v.bounds[2].constant * c.width as i64)
}

/// The runs of a row that a chip stores as values, and those that its launch writes.
fn runs(d: &DeclaredWire, chip: usize) -> [BTreeSet<(i64, i64)>; 4] {
    let [coded, turned] = ["coded", "turned"].map(|n| format!("{n}{chip}"));
    let outputs: Vec<_> = d.contract.outputs.iter().map(|o| &o.view).collect();
    let written: Vec<_> = d.contract.events[0].writes.iter().collect();
    let of = |all: &[&ViewWire], name: &str| {
        let spans = all.iter().map(|v| span(d, v));
        spans.filter(|s| s.0 == name).map(|s| (s.1, s.2)).collect()
    };
    [
        of(&outputs, &coded),
        of(&outputs, &turned),
        of(&written, &coded),
        of(&written, &turned),
    ]
}

/// **A row has 512 bytes of codes, and a text writes them all**: 448 codes, 7 scales, and what
/// fills the row behind them, which is written and is no value; and 128 bytes of turned numbers. So
/// on each chip, in arrays of its own.
#[test]
fn a_window_row_is_three_values_and_what_fills_it() {
    for rows in [32, 1024] {
        let d = made(rows);
        assert_eq!(d.contract.outputs.len(), 8 * 3);
        for chip in 0..8 {
            assert_eq!(
                runs(&d, chip),
                [
                    BTreeSet::from([(0, 448), (448, 455)]),
                    BTreeSet::from([(0, 128)]),
                    BTreeSet::from([(0, 448), (448, 455), (455, 512)]),
                    BTreeSet::from([(0, 128)]),
                ],
                "chip {chip}"
            );
        }
        // Planted: a filling byte as a value; the codes of two chips exchanged.
        let mut filled = d.clone();
        let filling = |v: &&ViewWire| span(&d, v) == ("coded3", 455, 512);
        let view = d.contract.events[0].writes.iter().find(filling);
        filled.contract.outputs[0].view = view.expect("what fills the row").clone();
        assert_ne!(runs(&filled, 3)[0], runs(&d, 3)[0]);
        let mut turned = d.clone();
        let at = |n: &str| d.buffers.iter().position(|b| b.name == n).expect(n) as u64;
        for o in &mut turned.contract.outputs {
            let b = &mut o.view.cells[0].buffer.0;
            if *b == at("coded2") {
                *b = at("turned2");
            }
        }
        assert_ne!(runs(&turned, 2), runs(&d, 2));
    }
}

/// **A position's values and gates are stored by one launch, in one row of one array**, on
/// each chip an array of its own. Those of blocks of 4 have the index's behind the attention's, and
/// behind these what fills the row up, which is written and is no value.
#[test]
fn a_raw_row_is_its_values_and_its_gates() {
    for rows in [32, 1024] {
        let sizes = [rows, REQUESTS as i64, WINDOW_PAGES as i64];
        let alone = all_raw_rows::said(0, &sizes).unwrap_or_else(|e| panic!("{e:?}"));
        let both = all_raw_rows_of_two::said(0, &sizes).unwrap_or_else(|e| panic!("{e:?}"));
        let runs = [(0, 256), (256, 512)];
        let runs_of_two = [(0, 512), (512, 1_024), (1_024, 1_152), (1_152, 1_280)];
        for (d, runs, filled) in [
            (alone, &runs[..], &[][..]),
            (both, &runs_of_two[..], &[(1_280, 1_536)][..]),
        ] {
            let outputs: Vec<_> = d.contract.outputs.iter().map(|o| &o.view).collect();
            let writes: Vec<_> = d.contract.events[0].writes.iter().collect();
            assert_eq!(d.contract.events.len(), 1);
            assert_eq!(
                (outputs.len(), writes.len()),
                (8 * runs.len(), 8 * (runs.len() + filled.len()))
            );
            for chip in 0..8 {
                let of = |all: &[&ViewWire]| -> BTreeSet<(i64, i64)> {
                    let own = format!("raw{chip}");
                    let spans = all.iter().map(|v| span(&d, v));
                    spans.filter(|s| s.0 == own).map(|s| (s.1, s.2)).collect()
                };
                let mut runs: BTreeSet<_> = runs.iter().copied().collect();
                assert_eq!(of(&outputs), runs);
                runs.extend(filled);
                assert_eq!(of(&writes), runs);
            }
        }
    }
}
