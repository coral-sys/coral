//! **The pages of the sliding-window store in the host's memory** ([`Windows`]), for
//! [`LastStateOrder`]: which of them are copied there with their text, and which gives up its place
//! next. All of it is advice, as in the order itself.
//!
//! A text needs only its last pages of such a store, its window, so only those are copied. In the
//! host's memory, the pages that their text has moved past go first, unless another may start
//! there, then those whose text left the GPU or was asked for longest ago.
use super::{LaterReader, MarkLocations, Table, NONE};
use vstd::prelude::*;

verus! {

/// The only line of the table that is used here.
const LINE: usize = 0;

/// A text counts as asked for again after this many lookups. The lookups of all waiting requests
/// count, some of them twice.
const LOOKS: u64 = 64;

/// The most pages that one copy hands out.
const MAX_PAGES_PER_COPY: usize = 32;

/// The number of pages after a mark whose text goes on. It is more than any window has. Even with
/// the pages before it added, it stays below `usize::MAX`, which a caller that wants every page
/// passes.
const FAR: usize = usize::MAX / 2;

/// The pages of the sliding-window store that are in the host's memory, and their order.
pub(super) struct Windows {
    /// The marks whose page of the sliding-window store is in the host's memory: the first one
    /// gives up its place first.
    line: Table,
    notes: Vec<MarkEntry>,
}

/// What is remembered of a mark for the sliding-window store.
#[derive(Clone, Copy)]
struct MarkEntry {
    /// How many pages of its text came after it when it was handed out for copying. A text is
    /// copied from its end.
    after: usize,
    /// The lookup at which a request last asked for the text that ends there, or 0.
    asked: u64,
    /// Its text has moved past it, so it keeps its place in the line whatever happens to its page.
    passed: bool,
}

impl Windows {
    /// For the numbers below `marks`.
    pub(super) fn new(marks: usize) -> (w: Windows) {
        Windows {
            line: Table::new(marks),
            notes: vec![MarkEntry { after: 0, asked: 0, passed: false }; marks],
        }
    }

    /// Forgets what is known of number `n`: a new mark has it, or none has it any more.
    pub(super) fn forgets(&mut self, n: u32) {
        self.line.leaves(n);
        if (n as usize) < self.notes.len() {
            self.notes[n as usize] = MarkEntry { after: 0, asked: 0, passed: false };
        }
    }

    /// The page of mark `n` is no longer in the host's memory.
    pub(super) fn leaves(&mut self, n: u32) {
        self.line.leaves(n);
    }

    /// Mark `n` was handed out for copying, so the mark before it has one more page after it.
    pub(super) fn goes_out(&mut self, n: u32, before: u32) {
        if (n as usize) < self.notes.len() && (before as usize) < self.notes.len() {
            let after = self.notes[n as usize].after.saturating_add(1);
            self.notes[before as usize].after = after;
        }
    }

    /// A copy begins at mark `n`, where a prompt ends and its text goes on. So none of the pages up
    /// to there is one of the text's last ones, however few were handed out after it. The pages
    /// before the prompt's end are copied by a call of their own.
    pub(super) fn passed_by(&mut self, n: u32) {
        if (n as usize) < self.notes.len() {
            let x = self.notes[n as usize];
            self.notes[n as usize] = MarkEntry { after: FAR, ..x };
        }
    }

    /// The text of mark `n` ends there after all.
    pub(super) fn ends(&mut self, n: u32) {
        if (n as usize) < self.notes.len() {
            let x = self.notes[n as usize];
            self.notes[n as usize] = MarkEntry { after: 0, ..x };
        }
    }

    /// Whether the page of mark `n` is copied: a client that sends its text back goes on after the
    /// end, and reads the last `back` pages before that.
    pub(super) fn goes(&self, n: u32, back: usize) -> (b: bool) {
        (n as usize) < self.notes.len() && self.notes[n as usize].after < back
    }

    /// Whether the page of mark `n` is in the host's memory.
    pub(super) fn has(&self, n: u32) -> (b: bool) {
        self.line.is_in(LINE, n)
    }

    /// The page of mark `n` is in the host's memory now: all others go before it.
    pub(super) fn lies(&mut self, n: u32) {
        self.line.put_last(LINE, n);
        self.is_passed(n, false);
    }

    /// Records whether the text of mark `n` has moved past it.
    fn is_passed(&mut self, n: u32, passed: bool) {
        if (n as usize) < self.notes.len() {
            let x = self.notes[n as usize];
            self.notes[n as usize] = MarkEntry { passed, ..x };
        }
    }

    /// **The page of mark `n` left the GPU just now**, so its copy goes behind all that left
    /// before, as the copy of its page in the first store does. The copy may have been made long
    /// ago: that of a prompt's end is made when the answer begins. A mark that its text has moved
    /// past stays where it is: in front, or, if others begin there, in the place that its age gives
    /// it. Otherwise each question of a conversation would keep a window for good.
    pub(super) fn left_card(&mut self, n: u32) {
        if self.line.is_in(LINE, n) && (n as usize) < self.notes.len()
            && !self.notes[n as usize].passed {
            self.line.put_last(LINE, n);
        }
    }

    /// Returns the next mark whose page gives up its place, and removes it from the line, so each
    /// is named once. **A mark for which `held` is true, because its answer is being written, is
    /// passed over.** Its prompt's end was copied when the answer began, and nobody asks for it
    /// meanwhile, but that conversation is the one that comes back. If all are passed over, the
    /// first one is returned, so that nobody has to wait.
    pub(super) fn gives<F: Fn(u32) -> bool>(&mut self, held: &F) -> (n: Option<u32>)
        requires
            forall|n: u32| #[trigger] held.requires((n,)),
    {
        let mut left = self.line.count(LINE);
        while left > 0
            invariant
                forall|n: u32| #[trigger] held.requires((n,)),
            decreases left,
        {
            left -= 1;
            let n = self.line.first(LINE);
            if n == NONE || !held(n) {
                break;
            }
            self.line.put_last(LINE, n);
        }
        let n = self.line.first(LINE);
        if n == NONE {
            return None;
        }
        self.line.leaves(n);
        Some(n)
    }

    /// A text is in the host cache with mark `n` in it, from which its next copy begins. Of the
    /// marks that are `back` pages or more before it, as many as a window or a copy has are looked
    /// at. Those that have a page there go first, except one where others begin: that one keeps its
    /// place, also when the text leaves the GPU ([`Self::left_card`]).
    ///
    /// **Those before the end of the text's own last prompt go behind all others**: the next
    /// question begins there or at the end of the answer, and both count as used now, however long
    /// ago the prompt's end was copied.
    ///
    /// A longer turn is copied in several pieces from its end, with one such call for each.
    /// Together they reach everything of the turn before that is there and that the text's end no
    /// longer needs, even if marks without a copy lie between.
    pub(super) fn passed<L: MarkLocations, F: Fn(u32) -> LaterReader>(
        &mut self,
        at: &L,
        n: u32,
        back: usize,
        begins: &F,
    )
        requires
            forall|n: u32| #[trigger] begins.requires((n,)),
    {
        let (mut n, mut i, most) = (
            n,
            0usize,
            back.saturating_add(
                if back < MAX_PAGES_PER_COPY {
                    MAX_PAGES_PER_COPY
                } else {
                    back
                },
            ),
        );
        while i < most
            invariant
                forall|n: u32| #[trigger] begins.requires((n,)),
            decreases most - i,
        {
            if self.line.is_in(LINE, n) {
                match begins(n) {
                    LaterReader::SameConversation => {
                        self.line.put_last(LINE, n);
                        self.is_passed(n, false);
                    },
                    _ if i < back => {},
                    LaterReader::OtherSequence => self.is_passed(n, true),
                    LaterReader::Nobody => {
                        self.line.put_first(LINE, n);
                        self.is_passed(n, true);
                    },
                }
            }
            let Some(x) = at.mark_location(n) else {
                return;
            };
            n = x.before;
            i += 1;
        }
    }

    /// A request asks for the first `pages` marks of `way`, at lookup `now`. The last `back` of
    /// them, which it reads, go behind all others. Returns whether this is the first question for
    /// that text in a while.
    pub(super) fn asked(&mut self, way: &[u32], pages: usize, back: usize, now: u64) -> (anew:
        bool) {
        if pages == 0 || pages > way.len() {
            return false;
        }
        let mut i = pages.saturating_sub(back);
        while i < pages
            invariant
                pages <= way@.len(),
            decreases pages - i,
        {
            if self.line.is_in(LINE, way[i]) {
                self.line.put_last(LINE, way[i]);
                self.is_passed(way[i], false);
            }
            i += 1;
        }
        let last = way[pages - 1] as usize;
        if last >= self.notes.len() {
            return false;
        }
        let x = self.notes[last];
        if x.asked != 0 && now < x.asked.saturating_add(LOOKS) {
            return false;
        }
        self.notes[last] = MarkEntry {
            asked: if now == 0 {
                1
            } else {
                now
            },
            ..x
        };
        true
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::{LastStateOrder, HOST_LINE};
    use coral_runtime_execution::session::control::marks::order::{
        HostWindowOrder, LaterReader, MarkLocation, MarkLocations, PageOrder, NO_MARK,
    };

    /// One text, or several that diverge: for each number the mark before it, whether its page is
    /// on the GPU, and whether it is in the host's memory.
    struct Texts(Vec<(u32, bool, bool)>);
    impl MarkLocations for Texts {
        fn marks(&self) -> usize {
            self.0.len()
        }
        fn one_way(&self, _: u32) -> bool {
            true
        }
        fn mark_location(&self, n: u32) -> Option<MarkLocation> {
            let (before, near, far) = *self.0.get(n as usize)?;
            let device_child_count =
                u32::try_from(self.0.iter().filter(|x| x.0 == n && x.1).count()).ok()?;
            Some(MarkLocation {
                on_device: near,
                in_host_cache: far,
                recurrent_state: false,
                state_in_host_cache: false,
                sent: false,
                step: 0,
                before,
                device_child_count,
                place: 0,
            })
        }
    }

    /// A text of `pages` pages, whose marks have the numbers from 0 on.
    fn text(pages: u32) -> Texts {
        Texts(
            (0..pages)
                .map(|n| (n.checked_sub(1).unwrap_or(NO_MARK), true, false))
                .collect(),
        )
    }

    fn all_that_give(o: &mut LastStateOrder, at: &Texts) -> Vec<u32> {
        std::iter::from_fn(|| o.next_window_gives(at, &|_| false)).collect()
    }

    #[test]
    fn the_last_pages_before_a_texts_end_go_and_no_others() {
        let (mut o, at) = (LastStateOrder::new(8, 0), text(6));
        for n in (0..6).rev() {
            o.offload_started(&at, n, false);
        }
        let go: Vec<u32> = (0..6)
            .filter(|n| o.should_offload_window_page(&at, *n, 2))
            .collect();
        assert_eq!(go, [4, 5]);
        o.gone(&at, 5, 4);
        assert!(
            o.should_offload_window_page(&at, 5, 1),
            "the number is a new mark's: nothing of the old one is told of it"
        );
    }

    #[test]
    fn who_was_asked_for_longest_ago_gives_first_and_each_is_named_once() {
        let (mut o, at) = (LastStateOrder::new(8, 0), text(6));
        for n in 0..6 {
            o.window_lies(&at, n);
        }
        o.asked(&at, &[0, 1, 2], 3, 2, 1);
        o.gave(&at, 4, false);
        assert_eq!(
            all_that_give(&mut o, &at),
            [0, 3, 5, 1, 2],
            "4 lies there no more"
        );
    }

    #[test]
    fn what_a_text_left_behind_its_window_gives_first_but_where_others_begin() {
        let (mut o, at) = (LastStateOrder::new(16, 0), text(8));
        for n in (0..8).filter(|n| *n != 1) {
            o.window_lies(&at, n);
        }
        // The two before the end stay, and so does the one where others begin. The others go first,
        // from the text's front, although one of them has no copy.
        o.window_passed(&at, 7, 2, &|n| {
            if n == 5 {
                LaterReader::OtherSequence
            } else {
                LaterReader::Nobody
            }
        });
        assert_eq!(all_that_give(&mut o, &at), [0, 2, 3, 4, 5, 6, 7]);
    }

    /// **What a conversation had in the host cache goes first once a longer turn comes after it.**
    /// Marks 0 to 4 were in the host cache, 3 and 4 with their pages of the sliding-window store.
    /// The conversation was restored from them and has three more pages. They are copied in two
    /// pieces from the end, and after the second one nothing of the turn before is read. Mark 8 is
    /// another conversation's: it has been in the host cache longer and was not asked for, and its
    /// page still goes after those. Control: with only one more page, mark 4 is still read.
    #[test]
    fn a_longer_turn_leaves_the_places_of_the_one_before() {
        for (last, gives) in [(7, [3, 4, 8, 6, 7]), (5, [3, 8, 4, 6, 7])] {
            let (mut o, mut at) = (LastStateOrder::new(16, 0), text(8));
            at.0.push((NO_MARK, true, false));
            for n in [3, 4, 8] {
                o.window_lies(&at, n);
            }
            o.asked(&at, &[0, 1, 2, 3, 4], 5, 2, 1);
            // Each piece has two marks.
            for from in (5..=last).rev().step_by(2) {
                (from.max(6) - 1..=from)
                    .rev()
                    .for_each(|n| o.offload_started(&at, n, false));
                o.window_passed(&at, from, 2, &|_| LaterReader::Nobody);
            }
            [6, 7].into_iter().for_each(|n| o.window_lies(&at, n));
            assert_eq!(
                all_that_give(&mut o, &at),
                gives,
                "the turn ends with mark {last}"
            );
        }
    }

    /// **When a text leaves the GPU, the copies of its last pages go behind all others, but those
    /// that it has moved past do not**: they are in front, or, where others may begin, keep the
    /// place that their age gives them. Pages 3 and 4 were the last ones before a prompt's end, and
    /// 6 and 7 are the text's last ones. Page 8 is another text's and was copied first of all. If
    /// the text's own next question goes on after 3 and 4, they count as being as recent as its
    /// end.
    #[test]
    fn a_text_that_leaves_the_card_is_the_last_to_give_but_for_what_it_passed() {
        let of = [
            (LaterReader::Nobody, [3, 4, 8, 7, 6]),
            (LaterReader::OtherSequence, [8, 3, 4, 7, 6]),
            (LaterReader::SameConversation, [8, 7, 6, 4, 3]),
        ];
        for (who, gives) in of {
            let (mut o, mut at) = (LastStateOrder::new(16, 0), text(8));
            at.0.push((NO_MARK, true, false));
            for n in [8, 3, 4, 6, 7] {
                o.window_lies(&at, n);
            }
            o.window_passed(&at, 7, 2, &|_| who);
            for n in (0..8).rev() {
                at.0[n as usize] = (at.0[n as usize].0, false, true);
                o.left_card(&at, n);
            }
            assert_eq!(all_that_give(&mut o, &at), gives, "{who:?}");
        }
    }

    /// **Once an answer is over, its prompt's end counts as used now**, although it was copied when
    /// the answer began: marks 3 and 4 are before it, 6 and 7 are the answer's own end, and mark 8
    /// was copied while the answer was written. Control: if nobody says that the conversation goes
    /// on there, they keep the place that their age gives them.
    #[test]
    fn a_long_answers_prompt_is_as_young_as_the_answers_end() {
        for (who, gives) in [
            (LaterReader::SameConversation, [8, 4, 3, 6, 7]),
            (LaterReader::OtherSequence, [3, 4, 8, 6, 7]),
        ] {
            let (mut o, mut at) = (LastStateOrder::new(16, 0), text(8));
            at.0.push((NO_MARK, true, false));
            for n in [3, 4, 8] {
                o.window_lies(&at, n);
            }
            o.window_passed(&at, 7, 2, &|_| who);
            for n in [6, 7] {
                o.window_lies(&at, n);
            }
            assert_eq!(all_that_give(&mut o, &at), gives, "{who:?}");
        }
    }

    /// Without this, a text would give up its places while its request waits for a request slot.
    #[test]
    fn a_text_that_is_waited_for_leaves_the_hosts_memory_behind_all_others() {
        let mut at = text(2);
        at.0.push((NO_MARK, true, false));
        let mut o = LastStateOrder::new(8, 0);
        for n in 0..3 {
            o.insert_mark(&at, n, false);
        }
        for n in [1, 0, 2] {
            at.0[n as usize] = (at.0[n as usize].0, false, true);
            o.left_card(&at, n);
        }
        o.asked(&at, &[0, 1], 2, 1, 1);
        assert_eq!(o.host.first(HOST_LINE), 2);
        o.host.put_last(HOST_LINE, 2);
        o.asked(&at, &[0, 1], 2, 1, 60);
        assert_eq!(
            o.host.first(HOST_LINE),
            1,
            "he asks at each look: that is one question"
        );
        o.asked(&at, &[0, 1], 2, 1, 65);
        assert_eq!(o.host.first(HOST_LINE), 2, "and behind 64 looks one more");
    }
}
