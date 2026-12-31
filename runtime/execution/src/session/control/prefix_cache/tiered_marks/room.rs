//! **How many pages can be evicted from the GPU without a loss** ([`EvictablePageCount`]): those
//! with a copy in the host's memory, if no page after them on the GPU lacks its copy. Pages are
//! evicted from the end of a token sequence. So an old copied page gives no room while a new page
//! after it has no copy. A chat that was restored and grew has many such old pages, and none of
//! them can be evicted.
//!
//! The count is advice: it lets offloads begin in time, and no statement depends on it.
use super::*;

verus! {

/// How this count classifies a mark's page.
#[derive(Clone, Copy)]
enum PageEvictability {
    /// The page is not on the GPU.
    Off,
    /// The page is on the GPU and must stay: it has no copy, or a page right after it must stay.
    Stays,
    /// The page is on the GPU and can be evicted once the pages after it were.
    CanLeave,
}

/// What this count keeps for a mark.
#[derive(Clone, Copy)]
struct Counted {
    evictability: PageEvictability,
    /// How many of the pages right after it must stay.
    kept_child_count: u32,
}

/// The count, by the marks' numbers; see the module.
pub(super) struct EvictablePageCount {
    marks: Vec<Counted>,
    can_leave: usize,
}

impl EvictablePageCount {
    /// A count for the numbers below `marks`, none of which is in use yet.
    pub(super) fn new(marks: usize) -> (r: Self) {
        let mut all: Vec<Counted> = Vec::with_capacity(marks);
        while all.len() < marks
            decreases marks - all@.len(),
        {
            all.push(Counted { evictability: PageEvictability::Off, kept_child_count: 0 });
        }
        EvictablePageCount { marks: all, can_leave: 0 }
    }

    /// How many pages can be evicted without a loss.
    pub(super) fn count(&self) -> (n: usize) {
        self.can_leave
    }

    /// Classifies mark `n` again after it was added or removed, or gained or lost a copy, and then
    /// its predecessors as far as that changes them. For a removed mark, call it before the number
    /// is freed, since its entry still names the predecessor.
    pub(super) fn update_evictability(&mut self, at: &[MarkTableEntry], n: u32) {
        let (mut n, mut most) = (n, at.len());
        while most > 0 && (n as usize) < at.len() && (n as usize) < self.marks.len()
            decreases most,
        {
            most -= 1;
            let (x, was) = (at[n as usize], self.marks[n as usize]);
            let stands = if !x.used || x.device_page == NONE {
                PageEvictability::Off
            } else if x.host_page != NONE && was.kept_child_count == 0 {
                PageEvictability::CanLeave
            } else {
                PageEvictability::Stays
            };
            if matches!(
                (stands, was.evictability),
                (PageEvictability::Off, PageEvictability::Off) | (PageEvictability::Stays, PageEvictability::Stays) | (PageEvictability::CanLeave, PageEvictability::CanLeave)
            ) {
                return;
            }
            self.marks.set(n as usize, Counted { evictability: stands, ..was });
            if matches!(stands, PageEvictability::CanLeave) {
                self.can_leave = self.can_leave.saturating_add(1);
            } else if matches!(was.evictability, PageEvictability::CanLeave) {
                self.can_leave = self.can_leave.saturating_sub(1);
            }
            let (stays, stayed) = (
                matches!(stands, PageEvictability::Stays),
                matches!(was.evictability, PageEvictability::Stays),
            );
            n = x.before;
            if stays == stayed || n as usize >= self.marks.len() {
                return;
            }
            let b = self.marks[n as usize];
            let kept_child_count = if stays {
                b.kept_child_count.saturating_add(1)
            } else {
                b.kept_child_count.saturating_sub(1)
            };
            self.marks.set(n as usize, Counted { kept_child_count, ..b });
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// Adds mark `n` after `before`, on the GPU, with or without a copy.
    fn puts(
        at: &mut Vec<MarkTableEntry>,
        room: &mut EvictablePageCount,
        before: u32,
        host_page: u32,
    ) {
        let n = u32::try_from(at.len()).unwrap();
        at.push(MarkTableEntry {
            used: true,
            device_page: n,
            before,
            host_page,
            ..nobody()
        });
        room.update_evictability(at, n);
    }

    #[test]
    fn a_copied_page_is_room_only_if_no_later_page_lacks_its_copy() {
        let (mut at, mut room) = (Vec::new(), EvictablePageCount::new(8));
        puts(&mut at, &mut room, NONE, NONE);
        puts(&mut at, &mut room, 0, 11);
        puts(&mut at, &mut room, 1, 12);
        assert_eq!(
            room.count(),
            2,
            "the first page has no copy, those behind it have"
        );
        at[0].host_page = 10;
        room.update_evictability(&at, 0);
        assert_eq!(room.count(), 3, "all are copied");
        puts(&mut at, &mut room, 2, NONE);
        assert_eq!(
            room.count(),
            0,
            "the chat grew: none of its old pages can leave before the new one"
        );
        at[3].host_page = 13;
        room.update_evictability(&at, 3);
        assert_eq!(room.count(), 4, "the new page's copy is over");
        puts(&mut at, &mut room, 0, NONE);
        assert_eq!(
            room.count(),
            3,
            "another text without a copy goes on from the first page, and holds that one alone"
        );
        puts(&mut at, &mut room, 0, NONE);
        at[4].device_page = NONE;
        room.update_evictability(&at, 4);
        assert_eq!(room.count(), 3, "a second one holds it still");
        at[5].device_page = NONE;
        room.update_evictability(&at, 5);
        assert_eq!(room.count(), 4, "both have left");
        at[3].device_page = NONE;
        room.update_evictability(&at, 3);
        assert_eq!(room.count(), 3, "one that has left is no room any more");
        at[2].host_page = NONE;
        room.update_evictability(&at, 2);
        assert_eq!(
            room.count(),
            0,
            "a copy that gave its place holds all before it"
        );
    }
}
