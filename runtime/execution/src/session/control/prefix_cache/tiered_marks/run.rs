//! **The longest run of consecutive pages of one token sequence, counted from its end**
//! ([`TieredMarks::run_of`]): how many of the marks that a copy is to take, from the first one on,
//! are each the predecessor of the one before. The record that copies them is about one request,
//! and the next mark in the list may belong to another sequence.
//!
//! The run stops at a mark of another sequence, at a mark that was evicted or whose number was
//! reused, and at a page that is not where the copy says.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::marks::lemma_way_to;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;

verus! {

/// Mark `of` is mark number `p`, counted from 0, on the way to the mark `last` on the device, and
/// its page is `device_page`.
// verus-lint: allow(no-new-open-spec): one mark at one place
pub open spec fn stands_at<C: PrefixMarks>(
    c: TieredMarks<C>,
    last: int,
    p: int,
    of: MarkId,
    device_page: u32,
) -> bool {
    let way = way_to(c.marks_by_page(), last);
    &&& 0 <= p < way.len() && way[p] == device_page && c.marks_by_page().contains_key(
        device_page as int,
    )
    &&& c.marks_by_page()[device_page as int].fact == c.fact_of(of)
        && c.marks_by_page()[device_page as int].fact.step == Some(StepId(of.step as nat))
}

impl<C: PrefixMarks> TieredMarks<C> {
    /// A mark on the way to `last` on the device is mark number `p` there.
    proof fn lemma_stands(&self, last: int, p: int, of: MarkId, device_page: u32)
        requires
            self.has_host_cache && self.tables() && self.is_mark(of) && self.device_page(
                of.mark as int,
            ) == Some(device_page as int),
            0 <= p < way_to(self.marks_by_page(), last).len() && way_to(
                self.marks_by_page(),
                last,
            )[p] == device_page,
        ensures
            stands_at(*self, last, p, of, device_page),
    {
        self.lemma_device_page_shown(of.mark as int);
        self.lemma_there(of.mark as int);
    }

    /// The mark before mark number `k` of a way is number `k - 1`. This is separate from the loop
    /// because the definition of a way names the mark before each mark, and so on without end,
    /// which costs the solver.
    proof fn lemma_one_back(&self, way: Seq<int>, k: int, at: int)
        requires
            self.has_host_cache && self.tables() && is_way(self.marks_by_page(), way) && 0 <= k
                < way.len() && self.device_page(at) == Some(way[k]) && self.before(at) is Some
                && self.device_page(self.before(at)->0) is Some,
        ensures
            k > 0 && self.device_page(self.before(at)->0) == Some(way[k - 1]),
    {
        self.lemma_device_page_shown(at);
        assert(self.marks_by_page()[way[k]].before == (if k == 0 {
            None
        } else {
            Some(way[k - 1])
        })) by {
            reveal(is_way);
        }
    }

    /// **How many of the marks `of`, from the first one on, are consecutive on one way**, each with
    /// its page at the place that `device_pages` gives; and how many pages precede the first one,
    /// at which the way ends. `None`: the first one is not on the device, or lies elsewhere.
    pub fn run_of(&self, of: &[MarkId], device_pages: &[u32]) -> (r: Option<(usize, usize)>)
        requires
            self.inv() && self.has_host_cache() && of@.len() == device_pages@.len(),
        ensures
            r matches Some((n, place)) ==> {
                &&& 0 < n <= of@.len() && n <= place + 1 && self.marks_by_page().contains_key(
                    device_pages@[0] as int,
                ) && way_to(self.marks_by_page(), device_pages@[0] as int).len() == place + 1
                &&& forall|i: int|
                    0 <= i < n ==> stands_at(
                        *self,
                        device_pages@[0] as int,
                        place - i,
                        #[trigger] of@[i],
                        device_pages@[i],
                    )
            },
    {
        if of.is_empty() {
            return None;
        }
        let first = self.find_current_mark(of[0])?;
        if device_pages[0] == NONE || self.entries[first].device_page != device_pages[0] {
            return None;
        }
        let place = self.entries[first].place;
        let ghost (last, way) = (
            device_pages@[0] as int,
            way_to(self.marks_by_page(), device_pages@[0] as int),
        );
        proof {
            self.lemma_device_page_shown(first as int);
            self.lemma_there(first as int);
            self.lemma_page();
            lemma_way_to(*self, last);
            // The way has as many marks as its tokens fill pages.
            let p = self.page_token_bytes() as int;
            lemma_fundamental_div_mod_converse(way.len() * p, p, way.len() as int, 0);
            lemma_fundamental_div_mod_converse(way.len() * p, p, place + 1, 0);
            self.lemma_stands(last, place as int, of@[0], device_pages@[0]);
        }
        let mut at = first;
        let mut n: usize = 1;
        while n < of.len()
            invariant
                self.has_host_cache && self.tables() && of@.len() == device_pages@.len() && way
                    == way_to(self.marks_by_page(), last) && last == device_pages@[0] && is_way(
                    self.marks_by_page(),
                    way,
                ),
                1 <= n <= of@.len() && n <= place + 1 && way.len() == place + 1 && self.used(
                    at as int,
                ) && self.device_page(at as int) == Some(device_pages@[n - 1] as int) && way[place
                    + 1 - n] == device_pages@[n - 1],
                forall|i: int|
                    0 <= i < n ==> stands_at(
                        *self,
                        last,
                        place - i,
                        #[trigger] of@[i],
                        device_pages@[i],
                    ),
            decreases of@.len() - n,
        {
            let before = self.entries[at].before;
            proof {
                self.lemma_there(at as int);
            }
            if before == NONE || before != of[n].mark || device_pages[n] == NONE {
                break;
            }
            let b = &self.entries[before as usize];
            if b.step != of[n].step || b.device_page != device_pages[n] {
                break;
            }
            proof {
                self.lemma_one_back(way, place + 1 - n, at as int);
                self.lemma_stands(last, place - n, of@[n as int], device_pages@[n as int]);
            }
            at = before as usize;
            n += 1;
        }
        proof {
            assert(stands_at(*self, last, place - 0, of@[0], device_pages@[0]));
        }
        Some((n, place))
    }
}

} // verus!
