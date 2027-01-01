//! **A step that searches and attends over what it chose, with one table of closed blocks for
//! both**, as V4's second form has it. Planted: the table is one too high for one row. That row
//! then reads an entry whose block is not closed for it, and its numbers are others.
use super::by_hand::Hand;
use super::kept_read::{attended, seen, Entries, Pools, Reads, H, LIMIT, SEAT, SINGLE, START, WIDTH};
use super::search::{scores, Given, CHOICE, LISTED, RUN};
use super::numbers;
use super::window::{words, LISTED as KEPT, ROWS, STARTS, TABLE};
use crate::ir::Element::F32;

/// The numbers of one row.
const LINE: usize = H * WIDTH;

/// The step with so many entries closed at each row, and what its rows have to get.
struct Step {
    given: Given,
    entries: Entries,
    kept: Pools,
    q: Vec<f64>,
    sink: Vec<f64>,
}

impl Step {
    fn new(closed: [usize; ROWS]) -> Self {
        let given = Given::new(closed);
        let mut entries = Entries::new(RUN, LISTED, closed);
        // The search and the attention read the same pages of a request.
        assert_eq!(given.table, entries.table);
        entries.taken = Some(std::array::from_fn(|t| given.best(t)));
        Step {
            given,
            entries,
            kept: Pools::new(),
            q: numbers(ROWS * LINE, 16).iter().map(|x| x / 8.0).collect(),
            sink: vec![0.5, -1.25],
        }
    }

    /// What each row gets of its window and of the entries that it takes.
    fn out(&self) -> Vec<f64> {
        attended(&self.q, &self.sink, |t| {
            let near = seen(t, Reads::Right);
            let near = near.iter().map(|l| self.kept.row(*l, Reads::Right));
            let far = self.entries.read(t);
            let far = (far.iter()).map(|l| self.entries.pools.row(*l, Reads::Right));
            near.chain(far).collect()
        })
    }

    /// The step's text beside these numbers. An entry that no row may take has a mark and no
    /// numbers.
    fn case(&self, name: &str) {
        for grouped in [false, true] {
            let (mut h, tables) = self.entries.beside_the_window(grouped, false);
            let lists = |h: &mut Hand| scores(h, tables, F32, |_, _, _| ());
            self.entries.choose(&mut h, CHOICE, lists);
            let module = h.on(CHOICE[0] as u64).expect("one text");
            let [coded, turned] = self.kept.given();
            let mut all = vec![words(&TABLE), words(&KEPT), words(&STARTS)];
            all.extend([self.q.clone(), self.sink.clone(), coded, turned, self.out()]);
            if grouped {
                all.extend([START.to_vec(), SINGLE.to_vec(), SEAT.to_vec()]);
            }
            let read: Vec<usize> = (0..ROWS).flat_map(|t| self.entries.read(t)).collect();
            all.extend(self.entries.pools.but_for(&read));
            all.extend([words(&self.entries.table), words(&self.given.closed)]);
            all.extend(self.given.of_the_chips(F32));
            all.extend(vec![self.out(); CHOICE[0] - 1]);
            let form = if grouped { "-grouped" } else { "" };
            let name = format!("one-closed-table-{name}{form}");
            super::ranks::case(&name, &module, &all, LIMIT);
        }
    }
}

/// How far the numbers of each row are apart.
fn apart(a: &[f64], b: &[f64]) -> Vec<f64> {
    let most =
        |x: &[f64], y: &[f64]| (x.iter().zip(y)).fold(0f64, |m, (x, y)| m.max((x - y).abs()));
    (a.chunks(LINE).zip(b.chunks(LINE)))
        .map(|(x, y)| most(x, y))
        .collect()
}

/// Rows 0 to 2 are of one request and row 1 closes a block: it and row 2 may read that entry, row 0
/// may not. Row 3 is of another request, with more entries than it takes.
fn closed(few: usize, many: usize) -> [usize; ROWS] {
    [few, few + 1, few + 1, many]
}

#[test]
fn one_entry_too_many_for_one_row_changes_its_numbers_alone() {
    let planted = |mut all: [usize; ROWS], row: usize| {
        all[row] += 1;
        all
    };
    // Row 0 takes all that it may read, and row 3 takes the best, of which the one behind its last
    // is one.
    let is_seen = |all: [usize; ROWS], row: usize| {
        let (right, wrong) = (Step::new(all).out(), Step::new(planted(all, row)).out());
        apart(&right, &wrong)[row] > 5.0 * LIMIT
    };
    let few = (4..CHOICE[1]).find(|few| is_seen(closed(*few, 64), 0));
    let few = few.expect("an entry that row 0 may not read and that counts");
    let many = (2 * RUN..LISTED * RUN).find(|many| is_seen(closed(few, *many), 3));
    let many = many.expect("an entry that row 3 may not read and that counts");
    let all = closed(few, many);
    let right = Step::new(all);
    right.case("right");
    for (row, name) in [(0, "one-too-many-of-few"), (3, "one-too-many-of-many")] {
        let wrong = Step::new(planted(all, row));
        let apart = apart(&right.out(), &wrong.out());
        for (t, by) in apart.iter().enumerate() {
            assert_eq!(*by > 0.0, t == row, "{name}: {apart:?}");
        }
        wrong.case(name);
    }
}
