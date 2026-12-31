//! **How much of a row stands on the GPUs already** ([`BlockTable::front`]). A request's list of
//! pages only grows as long as it keeps its number (`request_cells::numbers`). So a row that comes
//! with the number of the list which stands there has the old pages at the front, and what is new
//! lies after them. No page is compared for that.
//!
//! It speaks of the row of the TABLE, as a submitted record left it, not of what the request slot
//! had a moment ago. A record that was prepared and dropped does not count, and a chat that moved
//! to another row finds that row's list, with another number. A list that was cut, or whose window
//! moved, has a new number, and its row is compared from its first page.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::record_cells::one_front;

verus! {

impl BlockTable {
    /// How many of row `s`'s first pages stand in its row of the table, by the numbers alone. 0:
    /// another list stands there, or one without a number.
    pub(super) fn front(&self, given: &BatchPages<'_>, s: usize) -> (n: usize)
        requires
            self.stands() && self.same_there(*given) && s < given.units@.len() && s < self.rows(),
        ensures
            n <= given.units@[s as int].len(),
            forall|j: int|
                0 <= j < n ==> self.words()[self.width() * s + j]
                    == #[trigger] given.units@[s as int][j],
    {
        if !self.held || s >= given.marks.len() {
            return 0;
        }
        let ((was, had), now) = (self.marks[s], given.marks[s]);
        if now == 0 || was != now {
            return 0;
        }
        let has = given.units.list(s).len();
        proof {
            reveal(marks_agree);
            reveal(one_front);
            reveal(list_stands);
            assert(given.marked(s as int) == Some(self.marks@[s as int].0));
            let (stood, row) = (self.standing_lists@.get(s as int), given.units@[s as int]);
            assert(one_front(stood, row) && list_stands(
                self.words@,
                self.width as int,
                s as int,
                stood,
            ));
            assert forall|j: int| 0 <= j < had && j < has implies self.words()[self.width() * s + j]
                == #[trigger] row[j] by {
                assert(stood[j] == row[j]);
            }
        }
        // A record that was made before the list grew may come after one that has more of it. Then
        // the whole shorter list is there.
        if had < has {
            had
        } else {
            has
        }
    }

    /// A row that comes with the number of the list which stands there, and with the same length,
    /// is right as it is, whatever changes in the rows before it.
    pub(super) proof fn lemma_row_rests(self, given: BatchPages, s: int, c: Seq<(usize, u32)>)
        requires
            self.wf() && self.stands() && self.same_there(given) && 0 <= s < self.rows() && s
                < given.units@.len(),
            given.marked(s) == Some(self.marks@[s].0) && self.marks@[s].1 == given.units@[s].len(),
            0 <= self.width() * s && self.width() * s + self.width() <= self.words().len()
                && pages_in_table_below(patched(self.words(), c), self.width(), given.units, s),
            forall|k: int| 0 <= k < c.len() ==> (#[trigger] c[k]).0 < self.width() * s,
        ensures
            pages_in_table_below(patched(self.words(), c), self.width(), given.units, s + 1),
    {
        reveal(BlockTable::wf);
        reveal(marks_agree);
        reveal(one_front);
        reveal(list_stands);
        let (w, now, stood, row) = (
            self.width(),
            patched(self.words(), c),
            self.standing_lists@.get(s),
            given.units@[s],
        );
        assert(one_front(stood, row) && list_stands(self.words(), w, s, stood));
        lemma_patched(self.words(), c, 0);
        assert forall|j: int| 0 <= j < row.len() implies now[w * s + j] == #[trigger] row[j] by {
            assert(stood[j] == row[j]);
            lemma_patched(self.words(), c, w * s + j);
        }
        lemma_row_put(now, w, given.units, s);
    }
}

} // verus!
