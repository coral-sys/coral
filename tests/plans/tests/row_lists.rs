//! **The batcher counts a step's groups of rows as the session does.** The session refuses a step
//! with more entries than its plan's lists have places, by a count of its own that is proved
//! (`count_entries`), and the batcher may use no checked crate, so it has one line of its own
//! (`groups_needed`). If the two ever parted, steps would be refused late and one by one. Here they
//! are held against each other for every number of rows that a request can have in a step.
use coral_runtime_requests::RowListsWire;
use coral_runtime_table_checks::staged_facts::kept_block::entries::{count_entries, EntryList};
use coral_server_scheduling_policy::active_requests::groups_needed;

/// The most rows of a step.
const ROWS: u32 = 1_024;

/// The first request, as its steps before and its rows in the step, for which `count` says another
/// number of groups than the session, or a request that stands in both lists of `l` or in none.
fn parts(l: &RowListsWire, count: fn(&RowListsWire, u32) -> u32) -> Option<(usize, u32)> {
    let olds = [0, 1, 127, 128, 255, 256, 257, 40_000];
    let all = olds
        .iter()
        .flat_map(|old| (0..=ROWS).map(move |rows| (*old, rows)));
    all.into_iter().find(|(old, rows)| {
        let of = |list| count_entries(list, *old, *rows as usize);
        let groups = of(EntryList::Groups(l.rows, l.small));
        let small = of(EntryList::Small(l.small));
        let one_list = (groups > 0) != (small > 0) || *rows == 0;
        groups != count(l, *rows) as usize || !one_list
    })
}

fn lists(rows: u32, small: u32) -> RowListsWire {
    RowListsWire {
        groups: 6,
        rows,
        small,
        small_requests: 32,
    }
}

#[test]
fn the_batcher_repeats_count_entries() {
    for l in [
        lists(256, 1),
        lists(256, 8),
        lists(128, 1),
        lists(1, 1),
        lists(3, 7),
    ] {
        assert_eq!(parts(&l, groups_needed), None, "{l:?}");
    }
}

/// Planted: a batcher whose line is one off, in each way in which it could be.
#[test]
fn a_line_that_is_one_off_is_seen() {
    let l = lists(256, 1);
    let down = |l: &RowListsWire, rows: u32| if rows <= l.small { 0 } else { rows / l.rows };
    let late = |l: &RowListsWire, rows: u32| {
        if rows <= l.small + 1 {
            0
        } else {
            rows.div_ceil(l.rows)
        }
    };
    let soon = |l: &RowListsWire, rows: u32| {
        if rows < l.small {
            0
        } else {
            rows.div_ceil(l.rows)
        }
    };
    let next = |l: &RowListsWire, rows: u32| {
        if rows <= l.small {
            0
        } else {
            rows / l.rows + 1
        }
    };
    assert_eq!(parts(&l, down), Some((0, 2)));
    assert_eq!(parts(&l, late), Some((0, 2)));
    assert_eq!(parts(&l, soon), Some((0, 1)));
    assert_eq!(parts(&l, next), Some((0, 256)));
}
