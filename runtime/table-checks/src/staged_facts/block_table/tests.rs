//! Tests of the block table as the engine keeps it.
use super::*;

const WIDTH: usize = 4;

fn listed<'a>(rows: &[&'a [u32]]) -> BatchPages<'a> {
    let mut r = LentLists::new();
    rows.iter().for_each(|x| r.push_list(x));
    BatchPages::whole(r)
}

/// The same, with the number of each row's list.
fn marked<'a>(rows: &[(&'a [u32], u64)]) -> BatchPages<'a> {
    let lists: Vec<&[u32]> = rows.iter().map(|r| r.0).collect();
    BatchPages {
        marks: rows.iter().map(|r| r.1).collect(),
        ..listed(&lists)
    }
}

/// Prepares the update for the pages `p`, submits it, and returns the rows that it sends.
fn went(t: &mut BlockTable, p: BatchPages<'_>) -> Vec<usize> {
    let n = t.plan_change(0, &p).unwrap_or_else(|s| panic!("row {s}"));
    t.submitted(
        &n.changes,
        (n.used, n.own, n.gone, &n.marks),
        n.voucher,
        Ghost::assume_new(),
    );
    n.runs_to_send
        .iter()
        .flat_map(|w| w.row()..w.row() + w.rows())
        .collect()
}

/// The runs of a prepared update: the first row of each, and the words that go out.
fn runs(n: &TableNext) -> Vec<(usize, Vec<i32>)> {
    let word = |b: &[u8]| i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    assert!(
        n.runs_to_send
            .iter()
            .all(|w| w.bytes().len() == 4 * WIDTH * w.rows() && w.rows() > 0),
        "no run is empty"
    );
    n.runs_to_send
        .iter()
        .map(|w| (w.row(), w.bytes().chunks(4).map(word).collect()))
        .collect()
}

/// Prepares an update, submits it, and returns its runs.
fn step(t: &mut BlockTable, rows: &[&[u32]]) -> Vec<(usize, Vec<i32>)> {
    let n = t
        .plan_change(0, &listed(rows))
        .unwrap_or_else(|s| panic!("row {s}"));
    let sent = runs(&n);
    t.submitted(
        &n.changes,
        (n.used, n.own, n.gone, &n.marks),
        n.voucher,
        Ghost::assume_new(),
    );
    sent
}

#[test]
fn the_first_look_sends_every_word_and_the_next_what_changed() {
    let mut t = BlockTable::open(100, 5, WIDTH).unwrap_or_else(|| panic!("a table"));
    let first = step(&mut t, &[&[7, 8], &[], &[9]]);
    assert_eq!(
        first,
        [(
            0,
            vec![7, 8, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        )]
    );
    assert_eq!(
        step(&mut t, &[&[7, 8], &[], &[9]]),
        [],
        "nothing changed, nothing is sent"
    );
    assert_eq!(
        step(&mut t, &[&[7, 8, 5], &[], &[9]]),
        [(0, vec![7, 8, 5, 0])],
        "one more page sends its row"
    );
    // Rows 0 and 2 changed: two runs. A row without pages keeps its words.
    assert_eq!(
        step(&mut t, &[&[1], &[], &[2]]),
        [(0, vec![1, 8, 5, 0]), (2, vec![2, 0, 0, 0])]
    );
    assert_eq!(step(&mut t, &[&[], &[], &[2, 3]]), [(2, vec![2, 3, 0, 0])]);
    assert_eq!(
        step(&mut t, &[&[1, 4], &[6], &[2]]),
        [(0, vec![1, 4, 5, 0, 6, 0, 0, 0])],
        "neighbours are one run"
    );
}

/// **The table keeps the number of pages that had left each request when its step was made**, also
/// where no word changes, and for each step anew. A look that is dropped changes nothing.
#[test]
fn a_step_notes_how_many_pages_had_left() {
    let from = |rows: &[&'static [u32]], first: &[u32]| BatchPages {
        first: first.to_vec(),
        ..listed(rows)
    };
    let mut t = BlockTable::open(100, 5, WIDTH).unwrap_or_else(|| panic!("a table"));
    assert_eq!(t.gone_of(0), 0, "before the first step");
    went(&mut t, from(&[&[7, 8], &[9, 3], &[4]], &[2, 0]));
    let gone = |t: &BlockTable| [0, 1, 2, 3].map(|s| t.gone_of(s));
    assert_eq!(
        gone(&t),
        [2, 0, 0, 0],
        "a row past the end lists all its pages"
    );
    let dropped = t.plan_change(0, &from(&[&[8]], &[3])).is_ok();
    assert_eq!((dropped, gone(&t)), (true, [2, 0, 0, 0]));
    // The same pages in the same row, now of a request that gave back five in front of them.
    went(&mut t, from(&[&[7, 8]], &[5]));
    assert_eq!((gone(&t), t.used_of(0)), ([5, 0, 0, 0], 2));
    assert_eq!((t.entry(0, 0), t.entry(0, 1)), (Some(7), Some(8)));
}

/// Preparing an update leaves the table as it was: if the update is dropped, the next one has
/// the same change and the new one.
#[test]
fn a_dropped_look_loses_nothing() {
    let mut t = BlockTable::open(100, 4, WIDTH).unwrap_or_else(|| panic!("a table"));
    step(&mut t, &[&[1], &[2]]);
    let dropped = t
        .plan_change(0, &listed(&[&[1, 3], &[2]]))
        .unwrap_or_else(|s| panic!("row {s}"));
    assert_eq!(runs(&dropped), [(0, vec![1, 3, 0, 0])]);
    assert_eq!(
        step(&mut t, &[&[1, 3], &[2], &[], &[4]]),
        [(0, vec![1, 3, 0, 0]), (3, vec![4, 0, 0, 0])]
    );
}

/// **A row whose list still has its old number is not looked at**, whatever the list says: a
/// caller that gives no new number to a list that moved gets no run for it. This shows that the
/// fast path is taken. With another number, or none, the change goes out.
#[test]
fn a_row_with_its_old_number_is_not_looked_at() {
    let long: Vec<u32> = (0..70).collect();
    let mut other = long.clone();
    other[69] = 95;
    let after = |was: (u64, u64), now: (u64, u64)| {
        let mut t = BlockTable::open(100, 2, 80).expect("a table");
        assert_eq!(
            went(&mut t, marked(&[(&long, was.0), (&[90], was.1)])),
            [0, 1]
        );
        went(&mut t, marked(&[(&other, now.0), (&[91], now.1)]))
    };
    assert_eq!(after((4, 7), (4, 7)), []);
    assert_eq!(after((4, 7), (4, 8)), [1]);
    assert_eq!(after((4, 7), (5, 7)), [0]);
    assert_eq!(after((4, 7), (7, 4)), [0, 1], "the rows changed places");
    assert_eq!(after((4, 7), (0, 0)), [0, 1], "no number");
    assert_eq!(after((0, 0), (0, 0)), [0, 1], "and none before either");
    let mut t = BlockTable::open(100, 2, 80).expect("a table");
    went(&mut t, marked(&[(&long, 4)]));
    assert_eq!(
        went(&mut t, listed(&[&other])),
        [0],
        "a list without numbers"
    );
}

/// **If a row has the number of the list which stands there, only what comes after the end of
/// that list is looked at.** Here the list has other pages at the front than those that stand
/// there, and none of them goes out, since none is compared. What lies after them does, and
/// nothing if the list did not grow. Under another number the front is compared, and goes out.
#[test]
fn a_list_that_grew_is_checked_after_its_old_end() {
    let had: Vec<u32> = (0..70).collect();
    let grown: Vec<u32> = (200..270).chain([90, 91]).collect();
    let look = |number: u64, list: &[u32]| {
        let mut t = BlockTable::open(1000, 2, 80).expect("a table");
        assert_eq!(went(&mut t, marked(&[(&[5], 3), (&had, 4)])), [0, 1]);
        t.plan_change(0, &marked(&[(&[5], 3), (list, number)]))
            .unwrap_or_else(|s| panic!("row {s}"))
            .changes
    };
    assert_eq!(look(4, &grown), [(80 + 70, 90), (80 + 71, 91)]);
    assert_eq!(look(4, &grown[..70]), []);
    assert_eq!(
        look(4, &grown[..9]),
        [],
        "a record that was made before the list grew: its pages stand there too"
    );
    assert_eq!(
        (look(5, &grown).len(), look(0, &grown).len()),
        (72, 72),
        "another list, and one without a number"
    );
}

/// **The end from which a row is looked at is that of the list which was SENT**: a longer list
/// that was prepared but never submitted does not move it, and a shorter one that was submitted
/// moves it back.
#[test]
fn the_end_of_a_list_is_that_of_the_one_that_went() {
    let list = [4u32, 7, 9, 11];
    let mut t = BlockTable::open(100, 1, WIDTH).expect("a table");
    let look = |t: &BlockTable, n: usize| {
        t.plan_change(0, &marked(&[(&list[..n], 1)]))
            .unwrap_or_else(|s| panic!("row {s}"))
    };
    assert_eq!(went(&mut t, marked(&[(&list[..2], 1)])), [0]);
    drop(look(&t, 3));
    assert_eq!(
        look(&t, 4).changes,
        [(2, 9), (3, 11)],
        "the third page was made ready once, and never went"
    );
    assert_eq!(
        went(&mut t, marked(&[(&list[..1], 1)])),
        [],
        "a shorter record of the same list"
    );
    assert_eq!(t.marks, [(1, 1)]);
    assert_eq!(runs(&look(&t, 4)), [(0, vec![4, 7, 9, 11])]);
}

/// **A row that a step left out is compared when it comes back with another list**, in three
/// steps: a request in row 1 gets a page, runs alone in row 0, and goes back to row 1, where
/// the table still has its old pages.
#[test]
fn a_row_that_sat_out_is_looked_at() {
    let mut t = BlockTable::open(100, 2, WIDTH).expect("a table");
    assert_eq!(went(&mut t, marked(&[(&[1], 1), (&[2], 2)])), [0, 1]);
    assert_eq!(went(&mut t, marked(&[(&[2, 3], 3)])), [0]);
    assert_eq!(went(&mut t, marked(&[(&[5], 4), (&[2, 3], 3)])), [0, 1]);
}

/// **Rows that a step does not have keep their numbers**: 32 rows, then one, then the 32 again.
/// 31 of them come back with their old numbers and are not looked at: lists with other pages
/// under these numbers get no run, so none of their pages was compared. The row that ran alone
/// has another list by then, and goes out.
#[test]
fn rows_that_rested_are_not_looked_at() {
    let lists: Vec<Vec<u32>> = (0..32)
        .map(|r| (0..70).map(|k| 100 * r + k).collect())
        .collect();
    let others: Vec<Vec<u32>> = lists
        .iter()
        .map(|l| l.iter().map(|p| p + 7).collect())
        .collect();
    let all = |of: &'static [Vec<u32>]| -> Vec<(&'static [u32], u64)> {
        (1..).zip(of).map(|(n, l)| (l.as_slice(), n)).collect()
    };
    let (lists, others) = (all(lists.leak()), all(others.leak()));
    let narrows: [&[(&[u32], u64)]; 3] = [
        &[(&[9, 8], 40)],
        &[(&[], 0), (&[9, 8], 40)],
        &[(&[9, 8], 0)],
    ];
    for narrow in narrows {
        let at = narrow.len() - 1;
        let mut t = BlockTable::open(4000, 32, 80).expect("a table");
        assert_eq!(went(&mut t, marked(&lists)).len(), 32);
        assert_eq!(
            went(&mut t, marked(narrow)),
            [at],
            "one row has pages, and it alone goes"
        );
        assert_eq!(
            went(&mut t, marked(&others)),
            [at],
            "the others are not looked at"
        );
        assert_eq!(went(&mut t, marked(&others)), []);
    }
}

/// **A row that is overwritten loses its number**, even if the new list has none: the old list
/// comes back under its old number, and is looked at.
#[test]
fn a_row_that_was_written_over_forgets_its_number() {
    let (old, new) = ([1u32, 2, 3], [4u32, 5, 6]);
    for number in [0, 9] {
        let mut t = BlockTable::open(100, 2, WIDTH).expect("a table");
        assert_eq!(went(&mut t, marked(&[(&old, 5), (&[7], 6)])), [0, 1]);
        assert_eq!(went(&mut t, marked(&[(&new, number)])), [0]);
        assert_eq!(went(&mut t, marked(&[(&old, 5), (&[7], 6)])), [0]);
        assert_eq!(went(&mut t, marked(&[(&old, 5), (&[7], 6)])), []);
    }
}

/// **A step in which nothing moved hands over nothing**: no word, no run and no number, for
/// rows with a number and for those without one.
#[test]
fn a_quiet_step_hands_over_nothing() {
    let mut t = BlockTable::open(100, 3, WIDTH).expect("a table");
    let rows: [(&[u32], u64); 3] = [(&[1, 2], 5), (&[3], 0), (&[], 0)];
    let first = t
        .plan_change(0, &marked(&rows))
        .unwrap_or_else(|s| panic!("row {s}"));
    assert_eq!(
        first.marks,
        [(0, (5, 2)), (1, (0, 1))],
        "a row without pages has nothing to hand over"
    );
    t.submitted(
        &first.changes,
        (first.used, first.own, first.gone, &first.marks),
        first.voucher,
        Ghost::assume_new(),
    );
    let quiet = t
        .plan_change(0, &marked(&rows))
        .unwrap_or_else(|s| panic!("row {s}"));
    assert!(quiet.changes.is_empty() && quiet.runs_to_send.is_empty() && quiet.marks.is_empty());
    let more = t
        .plan_change(0, &marked(&[(&[1, 2, 4], 5), (&[3], 0)]))
        .unwrap_or_else(|s| panic!("row {s}"));
    assert_eq!(more.marks, [(0, (5, 3))], "the row that grew alone");
}

/// **A run that covers a row which the step does not have leaves its list and its number
/// right**: rows 0 to 2 change in a step that does not have row 3, and their run covers four
/// rows. Afterwards the GPU's row 3 has its old pages, and the step that has it again does not
/// look at it.
#[test]
fn a_run_over_a_resting_row_leaves_it_right() {
    let mut t = BlockTable::open(100, 8, WIDTH).expect("a table");
    let mut gpu = [-1; 8 * WIDTH];
    let mut step = |rows: &[(&[u32], u64)]| {
        let n = t
            .plan_change(0, &marked(rows))
            .unwrap_or_else(|s| panic!("row {s}"));
        let sent = runs(&n);
        sent.iter()
            .for_each(|(row, words)| gpu[row * WIDTH..][..words.len()].copy_from_slice(words));
        let numbers = n.marks.len();
        t.submitted(
            &n.changes,
            (n.used, n.own, n.gone, &n.marks),
            n.voucher,
            Ghost::assume_new(),
        );
        (
            sent.iter()
                .map(|(row, words)| (*row, words.len() / WIDTH))
                .collect::<Vec<_>>(),
            gpu[3 * WIDTH..][..2].to_vec(),
            numbers,
        )
    };
    let rest: (&[u32], u64) = (&[7, 8], 4);
    step(&[(&[1], 1), (&[2], 2), (&[3], 3), rest]);
    assert_eq!(
        step(&[(&[4], 5), (&[5], 6), (&[6], 7)]),
        (vec![(0, 4)], vec![7, 8], 3)
    );
    assert_eq!(
        step(&[(&[4], 5), (&[5], 6), (&[6], 7), rest]),
        (vec![], vec![7, 8], 0),
        "row 3 has its number still"
    );
    assert_eq!(
        step(&[(&[4], 5), (&[5], 6), (&[6], 7), (&[9, 8], 8)]),
        (vec![(3, 1)], vec![9, 8], 1),
        "another list there"
    );
}

/// An update that is not submitted leaves the numbers of all rows, both those that it had and
/// those that it had not.
#[test]
fn a_dropped_look_leaves_the_numbers() {
    let (old, new) = ([1u32, 2, 3], [4u32, 5, 6]);
    let mut t = BlockTable::open(100, 2, WIDTH).expect("a table");
    assert_eq!(went(&mut t, marked(&[(&old, 5), (&[7], 6)])), [0, 1]);
    drop(
        t.plan_change(0, &marked(&[(&new, 9)]))
            .unwrap_or_else(|s| panic!("row {s}")),
    );
    assert_eq!(
        went(&mut t, marked(&[(&new, 9), (&[8], 6)])),
        [0],
        "the new list goes, and row 1 is not looked at"
    );
}

/// What the table costs a step of 32 rows, by the pages that each row has and by the entries
/// that a row has room for: preparing the update, and noting it once it was submitted. Three
/// cases: nothing moved, one row got a page, and one row goes alone between two steps of all.
/// Each also prints the runs' bytes and the changed words.
#[test]
#[ignore = "a measurement, not a check"]
fn cost_of_a_quiet_look() {
    const ROWS: usize = 32;
    const STEPS: u64 = 200;
    let middle = |mut us: Vec<f64>| {
        us.sort_by(f64::total_cmp);
        us[us.len() / 2]
    };
    for (history, width) in [
        (16, 1_920),
        (16, 7_680),
        (1_875, 1_920),
        (1_875, 7_680),
        (7_500, 7_680),
    ] {
        // Each row has room for the pages that it gets here.
        let lists: Vec<Vec<u32>> = (0..ROWS as u32)
            .map(|r| (0..width as u32).map(|k| 7_680 * r + k).collect())
            .collect();
        for case in ["nothing moved", "one page more", "32, one, 32"] {
            let mut t = BlockTable::open(1 << 20, ROWS, width).expect("a table");
            let (mut len, mut last) = (vec![history; ROWS], ROWS as u64);
            let mut marks: Vec<u64> = (1..=last).collect();
            let (mut looks, mut takes, mut bytes, mut words, mut turns) = (vec![], vec![], 0, 0, 0);
            for step in 0..=STEPS {
                let narrow = case == "32, one, 32" && step % 2 == 1;
                if case == "one page more" && step > 0 {
                    // Row 5 gets its pages one by one, and begins anew where it has no room.
                    if len[5] < width {
                        len[5] += 1;
                    } else {
                        (len[5], last, marks[5]) = (history, last + 1, last + 1);
                    }
                }
                // The batched request that goes alone is that of request slot 31, in the first
                // row of the table.
                let on: Vec<usize> = if narrow {
                    vec![ROWS - 1]
                } else {
                    (0..ROWS).collect()
                };
                let mut units = LentLists::with_capacity(on.len());
                on.iter()
                    .for_each(|q| units.push_list(&lists[*q][..len[*q]]));
                let p = BatchPages {
                    marks: on.iter().map(|q| marks[*q]).collect(),
                    ..BatchPages::whole(units)
                };
                let start = std::time::Instant::now();
                let n = std::hint::black_box(t.plan_change(0, &p))
                    .unwrap_or_else(|s| panic!("row {s}"));
                let look = start.elapsed().as_secs_f64() * 1e6;
                let (sent, changed) = (
                    n.runs_to_send
                        .iter()
                        .map(|w| w.bytes().len())
                        .sum::<usize>(),
                    n.changes.len(),
                );
                let start = std::time::Instant::now();
                t.submitted(
                    &n.changes,
                    (n.used, n.own, n.gone, &n.marks),
                    n.voucher,
                    Ghost::assume_new(),
                );
                let take = start.elapsed().as_secs_f64() * 1e6;
                if step > 0 && !narrow {
                    looks.push(look);
                    takes.push(take);
                    (bytes, words, turns) = (bytes + sent, words + changed, turns + 1);
                }
            }
            println!(
                "TABLE {history:5} pages a row, room for {width:5}, {case:13}: look {:8.3} us, taken over {:6.3} us, {} bytes in runs, {} words changed",
                middle(looks),
                middle(takes),
                bytes / turns,
                words / turns
            );
        }
    }
}

/// Rows longer than one stretch: a change is found wherever it is, and nothing else is
/// reported.
#[test]
fn a_long_row_changes_only_where_its_pages_do() {
    let width = 2 * STRETCH + 9;
    let mut t = BlockTable::open(1000, 2, width).unwrap_or_else(|| panic!("a table"));
    let first: Vec<u32> = (1..=width as u32).collect();
    let look = |t: &BlockTable, row: &[u32]| t.plan_change(0, &listed(&[&first, row]));
    let n = look(&t, &first).unwrap_or_else(|s| panic!("row {s}"));
    t.submitted(
        &n.changes,
        (n.used, n.own, n.gone, &n.marks),
        n.voucher,
        Ghost::assume_new(),
    );
    for at in [
        0,
        1,
        STRETCH - 1,
        STRETCH,
        2 * STRETCH - 1,
        2 * STRETCH,
        width - 1,
    ] {
        let mut row = first.clone();
        row[at] = 999;
        let n = look(&t, &row).unwrap_or_else(|s| panic!("row {s}"));
        assert_eq!(n.changes, [(width + at, 999)], "page {at}");
        row[at] = 1000;
        assert_eq!(
            look(&t, &row).err(),
            Some(1),
            "page {at} is none of the pool"
        );
    }
    for len in [0, 1, STRETCH, STRETCH + 1, width] {
        let n = look(&t, &first[..len]).unwrap_or_else(|s| panic!("row {s}"));
        assert!(
            n.changes.is_empty() && n.runs_to_send.is_empty(),
            "{len} pages of the same"
        );
    }
}

#[test]
fn pages_that_do_not_fit_are_refused_by_their_row() {
    let t = BlockTable::open(100, 2, WIDTH).unwrap_or_else(|| panic!("a table"));
    let row = |rows: &[&[u32]]| t.plan_change(0, &listed(rows)).err();
    assert_eq!(
        row(&[&[1], &[1, 2, 3, 4, 5]]),
        Some(1),
        "more pages than a row has room for"
    );
    assert_eq!(row(&[&[1], &[99, 100]]), Some(1), "no page of the pool");
    assert_eq!(row(&[&[1], &[2], &[3]]), Some(2), "a row past the last");
    assert_eq!(row(&[&[1], &[1, 2, 3, 99]]), None);
    for (pool, rows, width) in [
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (0x8000_0001, 1, 1),
        (1, usize::MAX, 2),
    ] {
        assert!(BlockTable::open(pool, rows, width).is_none());
    }
}
