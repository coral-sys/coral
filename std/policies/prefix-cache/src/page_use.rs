//! **Which mark is evicted first** ([`PageUseOrder`]) among the pages of a windowed store
//! ([`WindowedPageOrder`]). The tree
//! keeps its own times and knows nothing about these. The order is only a hint: whoever takes a
//! mark from it checks with the table and the pools whether its pages are there and can be freed.
//! So the only thing proved is that no index leaves the lists.
use coral_runtime_execution::session::control::marks::order::{LaterReader, WindowedPageOrder};
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// **How old the pages before a prompt's end count while its answer is written.** The next question
/// of that token sequence reads them. A target's [`RadixCache`](crate::RadixCache) names one.
pub trait PromptEndAge {
    /// Whether they count as used again with each page of the answer.
    fn stays_young() -> bool;
}

/// As old as the prompt: they were used when the prompt was read.
pub struct AgedByPrompt;

impl PromptEndAge for AgedByPrompt {
    fn stays_young() -> bool {
        false
    }
}

/// As young as the last page of the answer.
pub struct AgedByAnswer;

impl PromptEndAge for AgedByAnswer {
    fn stays_young() -> bool {
        true
    }
}

/// Two rings through the marks, each with one extra entry for its ends: the entry after it is the
/// first mark, the one before it the last. One ring has the marks whose pages were used or written;
/// the other has those that their token sequence left behind its window. Marks of the second ring
/// are evicted first.
///
/// **A page is evicted early once the next step of its token sequence does not read it, unless
/// another token sequence can still start after it.** Two such places are known: a fork, where
/// token sequences already diverge, as after a long system prompt; and the end of a prompt, since a
/// client may not send our answer back word for word. So an answer leaves the last marks before the
/// end of its prompt in place, and marks before a fork are not moved. This is the same for every
/// store that frees pages: how many marks count as the last ones is what that store's steps read.
///
/// **With `prompt_ends_offloaded`**, the pages before the end of a token sequence's last prompt are
/// copied to the host's memory, as are those before the end of the token sequence itself
/// ([`PageUseOrder::is_before_last_prompt_end`]). Once a later prompt ends, the pages before the
/// end of the earlier one count as left behind on the GPU. Their copies in the host's memory keep
/// their age, since a client may ask an earlier prompt again ([`PageUseOrder::later_reader`]).
pub struct PageUseOrder<A> {
    /// One entry for each mark, and then the two ends.
    entries: Vec<Stands>,
    /// The pages before the end of a token sequence's last prompt are copied to the host's memory,
    /// and those before the ends of its earlier prompts are given up first on the GPU.
    prompt_ends_offloaded: bool,
    /// No value of `A` is ever made.
    age: PhantomData<A>,
}

/// The position of a mark in its ring, and what is known about its page.
#[derive(Clone, Copy)]
struct Stands {
    next: u32,
    before: u32,
    /// The first mark that followed it and still exists, or the mark itself.
    after: u32,
    /// The mark before it in its token sequence, or the mark itself.
    front: u32,
    /// The request to which its page belonged when it was added.
    by: u64,
    /// The client of that request supplied all of the page's tokens.
    given: bool,
    /// Two token sequences diverge directly after it.
    diverges: bool,
    /// It is one of the last marks before a fork.
    before_fork: bool,
    /// It is one of the last marks before the end of a prompt.
    asks: bool,
    /// It is in the ring of those that are evicted first, or was there last.
    left: bool,
}

impl<A: PromptEndAge> PageUseOrder<A> {
    /// The number of entries.
    pub closed spec fn places(&self) -> nat {
        self.entries@.len()
    }

    /// Sets the successor of entry `i` to `next`.
    fn leads(&mut self, i: u32, next: u32)
        requires
            old(self).inv() && i < old(self).places() && next < old(self).places(),
        ensures
            final(self).inv() && final(self).places() == old(self).places(),
    {
        let x = self.entries[i as usize];
        self.entries.set(i as usize, Stands { next, ..x });
    }

    /// Sets the predecessor of entry `i` to `before`.
    fn follows(&mut self, i: u32, before: u32)
        requires
            old(self).inv() && i < old(self).places() && before < old(self).places(),
        ensures
            final(self).inv() && final(self).places() == old(self).places(),
    {
        let x = self.entries[i as usize];
        self.entries.set(i as usize, Stands { before, ..x });
    }

    /// **Page `k` of an answer went in: the pages before the end of its prompt count as used
    /// again**, as far as they are there. The next question of this token sequence reads them, and
    /// it comes after the end of the answer. With the age from when the prompt was read they would
    /// be the oldest after a long answer, and would be evicted just before that question.
    fn end_stays_young(&mut self, list: &[u32], k: usize, back: usize)
        requires
            old(self).inv() && k <= list@.len(),
        ensures
            final(self).inv(),
    {
        let marks = self.entries.len() - 2;
        let mut i = k;
        // The answer's own pages come after them. If a later prompt over the same pages has ended
        // meanwhile, none of them is noted before the last prompt's end any more, and nothing
        // moves.
        while i > 0 && !((list[i - 1] as usize) < marks && (self.entries[list[i - 1] as usize].asks
            || self.entries[list[i - 1] as usize].given))
            invariant
                self.inv() && i <= k <= list@.len() && marks == self.places() - 2,
            decreases i,
        {
            i -= 1;
        }
        let mut j = i.saturating_sub(back);
        while j < i
            invariant
                self.inv() && i <= k <= list@.len() && marks == self.places() - 2,
            decreases i - j,
        {
            let p = list[j];
            if (p as usize) < marks && self.entries[p as usize].next != p
                && self.entries[p as usize].asks {
                self.note_mark_used(p);
            }
            j += 1;
        }
    }

    /// Mark `n` is a new page of request `by`, after mark `q` in its token sequence, or its first
    /// page (`q == n`). Returns whether two token sequences diverge between the two for the first
    /// time, and whether a prompt ends there.
    fn joins(&mut self, n: u32, q: u32, by: u64, given: bool) -> (r: (bool, bool))
        requires
            old(self).inv() && n < old(self).places() && q < old(self).places(),
        ensures
            final(self).inv() && final(self).places() == old(self).places(),
    {
        let x = self.entries[n as usize];
        self.entries.set(
            n as usize,
            Stands {
                after: n,
                front: q,
                by,
                given,
                diverges: false,
                before_fork: false,
                asks: false,
                ..x
            },
        );
        if q == n {
            return (false, false);
        }
        let x = self.entries[q as usize];
        // If it is not linked, the cache already had this part of the token sequence on another
        // page and did not take this one. What is stored here is from an earlier use of its number.
        let there = x.next != q;
        let parts = there && x.after != q && x.after != n && !x.diverges;
        if there {
            let after = if x.after == q {
                n
            } else {
                x.after
            };
            self.entries.set(q as usize, Stands { after, diverges: x.diverges || parts, ..x });
        }
        // The first page of an answer: the page before it belongs to the prompt, or to the token
        // sequence after which this request started.

        (parts, !given && (!there || x.given || x.by != by))
    }

    /// Others may start before page `k` of this token sequence, because two token sequences diverge
    /// there (`before_fork`), a prompt ends there (`asks`), or both. So the last `back` pages
    /// before it are kept for them, as far as they are there, and are not evicted early.
    ///
    /// **The end of a prompt is noted for each of these pages, whether it is there or not.** A page
    /// may have a copy only in the host's memory, if it was restored for a short turn and then
    /// evicted from the GPU again. That copy serves this end too ([`Self::is_before_an_end`]).
    fn keep_pages_before_start(
        &mut self,
        list: &[u32],
        k: usize,
        back: usize,
        fork: bool,
        asks: bool,
    )
        requires
            old(self).inv() && k <= list@.len(),
        ensures
            final(self).inv() && final(self).places() == old(self).places(),
    {
        let marks = self.entries.len() - 2;
        let mut i = k.saturating_sub(back);
        while i < k
            invariant
                self.inv() && self.places() == old(self).places() && k <= list@.len() && marks
                    == self.places() - 2,
            decreases k - i,
        {
            let p = list[i];
            if (p as usize) < marks {
                let x = self.entries[p as usize];
                let there = x.next != p;
                self.entries.set(
                    p as usize,
                    Stands {
                        before_fork: x.before_fork || (fork && there),
                        asks: x.asks || asks,
                        ..x
                    },
                );
                if there {
                    self.note_mark_used(p);
                }
            }
            i += 1;
        }
    }

    /// A later prompt of this token sequence ends here, so its next prompt does not continue after
    /// the end of the one before. The pages before that end count as left behind on the GPU, as far
    /// as they are before page `k` and not before a fork; a client that asks the earlier prompt
    /// again finds their copies in the host's memory ([`Self::later_reader`]). They are the only
    /// ones still noted before the end of a prompt, since those of earlier prompts were given up in
    /// the same way.
    fn earlier_end(&mut self, list: &[u32], k: usize, back: usize)
        requires
            old(self).inv() && k <= list@.len(),
        ensures
            final(self).inv(),
    {
        let marks = self.entries.len() - 2;
        let end = self.entries.len() - 1;
        let (mut i, mut met) = (k, 0usize);
        while i > 0 && met < back
            invariant
                self.inv() && i <= k <= list@.len() && marks == self.places() - 2 && end
                    == self.places() - 1,
            decreases i,
        {
            i -= 1;
            let p = list[i];
            if (p as usize) < marks && self.entries[p as usize].asks {
                met += 1;
                let x = self.entries[p as usize];
                self.entries.set(p as usize, Stands { asks: false, ..x });
                if x.next != p && !x.before_fork {
                    self.comes_last(p, end as u32);
                }
            }
        }
    }

    /// The token sequence of mark `n` left it behind its window, by adding a page of its prompt
    /// (`given`) or of an answer. The mark is evicted early if its page is there and nobody else
    /// can start after it. An answer does not change marks before the end of its prompt. Once the
    /// client sends that answer back, the token sequence continues from the end of the answer.
    fn passed(&mut self, n: u32, given: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    {
        if (n as usize) < self.entries.len() - 2 {
            let x = self.entries[n as usize];
            if x.next != n && !x.before_fork && (given || !x.asks) {
                let end = self.entries.len() - 1;
                self.comes_last(n, end as u32);
            }
        }
    }

    /// Makes mark `n` the last one of the ring with this end.
    fn comes_last(&mut self, n: u32, end: u32)
        requires
            old(self).inv() && end < old(self).places(),
        ensures
            final(self).inv() && final(self).places() == old(self).places(),
    {
        if (n as usize) < self.entries.len() - 2 {
            self.evict(n);
            let last = self.entries[end as usize].before;
            self.leads(last, n);
            self.follows(end, n);
            self.follows(n, last);
            self.leads(n, end);
            let x = self.entries[n as usize];
            self.entries.set(
                n as usize,
                Stands { left: end as usize == self.entries.len() - 1, ..x },
            );
        }
    }

    /// Token sequences diverge after mark `n` or shortly after it, so others may start there.
    pub fn is_fork(&self, n: u32) -> (b: bool) {
        (n as usize) < self.entries.len() && self.entries[n as usize].before_fork
    }
}

impl<A: PromptEndAge> WindowedPageOrder for PageUseOrder<A> {
    closed spec fn inv(&self) -> bool {
        &&& 2 <= self.entries@.len() <= u32::MAX
        &&& forall|n: int|
            0 <= n < self.entries@.len() ==> (#[trigger] self.entries@[n]).next
                < self.entries@.len() && self.entries@[n].before < self.entries@.len()
    }

    fn new(marks: usize, prompt_ends_offloaded: bool) -> (r: Option<Self>)
        ensures
            r matches Some(o) ==> o.places() == marks + 2,
    {
        if marks >= u32::MAX as usize - 1 {
            return None;
        }
        // The last entry, which is the end of the ring of marks that were left behind.

        let ends = marks as u32 + 1;
        let mut at: Vec<Stands> = Vec::with_capacity(marks + 2);
        let mut n: u32 = 0;
        while n <= ends
            invariant
                n <= ends + 1 && ends == marks + 1 && ends < u32::MAX && at@.len() == n,
                forall|i: int| 0 <= i < n ==> (#[trigger] at@[i]).next == i && at@[i].before == i,
            decreases ends + 1 - n,
        {
            at.push(
                Stands {
                    next: n,
                    before: n,
                    after: n,
                    front: n,
                    by: 0,
                    given: false,
                    diverges: false,
                    before_fork: false,
                    asks: false,
                    left: false,
                },
            );
            n += 1;
        }
        Some(PageUseOrder { entries: at, prompt_ends_offloaded, age: PhantomData })
    }

    fn evict(&mut self, n: u32)
        ensures
            final(self).places() == old(self).places(),
    {
        if (n as usize) < self.entries.len() - 2 {
            let x = self.entries[n as usize];
            self.leads(x.before, x.next);
            self.follows(x.next, x.before);
            self.leads(n, n);
            self.follows(n, n);
        }
    }

    fn gone(&mut self, n: u32)
        ensures
            final(self).places() == old(self).places(),
    {
        if (n as usize) < self.entries.len() - 2 {
            let q = self.entries[n as usize].front;
            if (q as usize) < self.entries.len() - 2 {
                let x = self.entries[q as usize];
                if x.after == n {
                    self.entries.set(q as usize, Stands { after: q, ..x });
                }
            }
            self.evict(n);
        }
    }

    fn note_mark_used(&mut self, n: u32)
        ensures
            final(self).places() == old(self).places(),
    {
        let end = self.entries.len() - 2;
        self.comes_last(n, end as u32);
    }

    fn passes(&mut self, n: u32)
        ensures
            final(self).places() == old(self).places(),
    {
        if (n as usize) < self.entries.len() - 2 {
            let x = self.entries[n as usize];
            if x.before_fork && x.next != n {
                self.note_mark_used(n);
            }
        }
    }

    fn insert(&mut self, list: &[u32], k: usize, back: usize, by: u64, given: bool, others: bool) {
        let marks = self.entries.len() - 2;
        if k >= list.len() || list[k] as usize >= marks {
            return;
        }
        let n = list[k];
        let q = if k > 0 && (list[k - 1] as usize) < marks {
            list[k - 1]
        } else {
            n
        };
        let (parts, asks) = self.joins(n, q, by, given);
        if parts || asks {
            self.keep_pages_before_start(list, k, back, parts, asks);
        }
        if asks && self.prompt_ends_offloaded {
            self.earlier_end(list, k.saturating_sub(back), back);
        }
        if !given && A::stays_young() {
            self.end_stays_young(list, k, back);
        }
        self.note_mark_used(n);
        if others {
            self.keep_pages_before_start(list, k + 1, back, true, false);
        }
        if k >= back {
            self.passed(list[k - back], given);
        }
    }

    fn ends_a_prompt(&self, list: &[u32], k: usize) -> (b: bool) {
        if !self.prompt_ends_offloaded || k == 0 || k >= list.len() || list[k] as usize
            >= self.entries.len() || list[k - 1] as usize >= self.entries.len() {
            return false;
        }
        let (x, q) = (self.entries[list[k] as usize], self.entries[list[k - 1] as usize]);
        !x.given && (q.given || q.by != x.by)
    }

    fn is_before_last_prompt_end(&self, n: u32) -> (b: bool) {
        self.prompt_ends_offloaded && (n as usize) < self.entries.len() && self.is_wanted(n)
            && self.entries[n as usize].asks
    }

    fn is_before_an_end(&self, n: u32) -> (b: bool) {
        self.prompt_ends_offloaded && (n as usize) < self.entries.len()
            && self.entries[n as usize].asks
    }

    fn is_left(&self, n: u32) -> (b: bool) {
        (n as usize) < self.entries.len() && self.entries[n as usize].left
    }

    fn is_wanted(&self, n: u32) -> (b: bool) {
        (n as usize) < self.entries.len() && self.entries[n as usize].next != n
            && !self.entries[n as usize].left
    }

    fn later_reader(&self, n: u32) -> (b: LaterReader) {
        if self.is_before_an_end(n) {
            LaterReader::SameConversation
        } else if self.prompt_ends_offloaded || self.is_fork(n) {
            LaterReader::OtherSequence
        } else {
            LaterReader::Nobody
        }
    }

    fn next_in_order(&self, n: u32) -> (m: Option<u32>) {
        if n as usize >= self.entries.len() {
            return None;
        }
        let (asked, left) = (self.entries.len() - 2, self.entries.len() - 1);
        let m = self.entries[n as usize].next;
        let m = if m as usize == left {
            self.entries[asked].next
        } else {
            m
        };
        if m as usize == asked {
            None
        } else {
            Some(m)
        }
    }

    fn oldest(&self) -> (n: Option<u32>) {
        let (asked, left) = (self.entries.len() - 2, self.entries.len() - 1);
        let n = self.entries[left].next;
        if n as usize != left {
            return Some(n);
        }
        let n = self.entries[asked].next;
        if n as usize != asked {
            Some(n)
        } else {
            None
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{
        AgedByAnswer, AgedByPrompt, LaterReader, PageUseOrder, PromptEndAge, WindowedPageOrder,
    };

    type ByPrompt = PageUseOrder<AgedByPrompt>;

    /// `others` in these tests: no other token sequence is known to start there.
    const HERE: bool = false;
    /// `prompt_ends_offloaded` in these tests: off and on.
    const STAY: bool = false;
    const COPIED: bool = true;

    /// Removes all marks, and returns them in the order of eviction.
    fn all(o: &mut impl WindowedPageOrder) -> Vec<u32> {
        let mut out = Vec::new();
        while let Some(n) = o.oldest() {
            o.evict(n);
            out.push(n);
        }
        out
    }

    #[test]
    fn the_mark_used_longest_ago_comes_first_and_each_comes_once() {
        let mut o = ByPrompt::new(5, STAY).unwrap();
        assert_eq!(all(&mut o), []);
        for n in [3, 0, 4, 1, 0, 3, 3] {
            o.note_mark_used(n);
        }
        // A mark that is not in a ring, and one past the marks.
        o.evict(2);
        o.note_mark_used(5);
        o.note_mark_used(99);
        o.evict(1);
        assert_eq!(all(&mut o), [4, 0, 3]);
        o.note_mark_used(2);
        assert_eq!(all(&mut o), [2]);
    }

    /// Adds the pages of a prompt of request `by`, from page `from` on. A step reads two pages
    /// back.
    fn runs(o: &mut impl WindowedPageOrder, by: u64, list: &[u32], from: usize) {
        (from..list.len()).for_each(|k| o.insert(list, k, 2, by, true, HERE));
    }

    /// Adds the pages of its answer.
    fn says(o: &mut impl WindowedPageOrder, by: u64, list: &[u32], from: usize) {
        (from..list.len()).for_each(|k| o.insert(list, k, 2, by, false, HERE));
    }

    /// Mark `n` was evicted from the cache.
    fn gone(o: &mut impl WindowedPageOrder, n: u32) {
        o.gone(n);
    }

    #[test]
    fn the_pages_that_a_text_no_longer_needs_go_before_its_end() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        runs(&mut o, 1, &[4, 1, 5, 0], 0);
        runs(&mut o, 1, &[2, 7, 3], 0);
        // A page that is used again becomes the last of the used ones.
        o.note_mark_used(1);
        // Past the marks, and past the list.
        o.insert(&[9], 0, 2, 1, true, HERE);
        o.insert(&[8], 1, 2, 1, true, HERE);
        assert_eq!(all(&mut o), [4, 2, 5, 0, 7, 3, 1]);
        assert_eq!(all(&mut o), []);
    }

    /// Pages 0 to 3 are a prompt, all others its answer. The answer also leaves the last two pages
    /// of the prompt behind, but they stay. Its own pages are evicted first.
    #[test]
    fn the_pages_before_a_prompts_end_keep_their_place() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0, 1, 2, 3], 0);
        says(&mut o, 1, &[0, 1, 2, 3, 4, 5, 6, 7], 4);
        assert_eq!(all(&mut o), [0, 1, 4, 5, 2, 3, 6, 7]);
    }

    /// **The last pages that a step reads never count as left behind**, whatever is noted about the
    /// ends of prompts. A request that gives up its slot while it runs continues after its last
    /// page, and reads the two before that.
    #[test]
    fn the_last_pages_of_a_text_are_never_left() {
        for how in [STAY, COPIED] {
            let (mut o, list) = (ByPrompt::new(16, how).unwrap(), Vec::from_iter(0..12));
            for k in 0..12 {
                o.insert(&list, k, 2, 1 + (k / 8) as u64, k % 8 < 3, HERE);
                assert!(
                    (k.saturating_sub(1)..=k).all(|n| o.is_wanted(n as u32)),
                    "copied {how}: page {k}"
                );
            }
        }
    }

    /// The last two pages of the first prompt are to be copied while it is the last prompt. The end
    /// of the second prompt changes that: they are evicted first, and its own last two pages are to
    /// be copied.
    #[test]
    fn with_copies_the_last_prompts_end_alone_is_kept() {
        let mut o = ByPrompt::new(16, COPIED).unwrap();
        let list = Vec::from_iter(0..14);
        let asked =
            |o: &ByPrompt| Vec::from_iter((0..14).filter(|n| o.is_before_last_prompt_end(*n)));
        runs(&mut o, 1, &list[..4], 0);
        says(&mut o, 1, &list[..8], 4);
        assert_eq!(asked(&o), [2, 3]);
        runs(&mut o, 2, &list[..10], 8);
        assert_eq!(asked(&o), [2, 3], "the prompt has no end yet");
        says(&mut o, 2, &list, 10);
        assert_eq!(asked(&o), [8, 9]);
        assert_eq!(all(&mut o), [0, 1, 4, 5, 6, 7, 3, 2, 10, 11, 8, 9, 12, 13]);
        // All of them were evicted from the GPU. No copy is asked for any more, and those before
        // the last end keep their places in the host's memory.
        assert_eq!(asked(&o), []);
        assert_eq!(
            [2, 3, 8, 9].map(|n| o.is_before_an_end(n)),
            [false, false, true, true]
        );
        // With the option off, no copy is asked for.
        let mut o = ByPrompt::new(16, STAY).unwrap();
        runs(&mut o, 1, &list[..4], 0);
        says(&mut o, 1, &list[..8], 4);
        assert_eq!(asked(&o), []);
    }

    /// **A page that was evicted from the GPU while the prompt was read still counts as one before
    /// the end of that prompt**, so its copy in the host's memory keeps its place like the others.
    /// It does not return to a ring for that. Once a later prompt ends, it no longer counts.
    #[test]
    fn with_copies_a_page_that_the_card_gave_away_is_before_its_prompts_end() {
        let mut o = ByPrompt::new(16, COPIED).unwrap();
        // Pages 0 to 3 were restored from the host's memory, and a turn of one page is read after
        // them.
        let list = Vec::from_iter(0..12);
        runs(&mut o, 1, &list[..4], 0);
        o.evict(3);
        runs(&mut o, 1, &list[..5], 4);
        says(&mut o, 1, &list[..8], 5);
        let before = |o: &ByPrompt| Vec::from_iter((0..12).filter(|n| o.is_before_an_end(*n)));
        assert_eq!(
            (before(&o), o.is_wanted(3), o.is_before_last_prompt_end(3)),
            (vec![3, 4], false, false)
        );
        runs(&mut o, 2, &list[..10], 8);
        says(&mut o, 2, &list, 10);
        assert_eq!(before(&o), [8, 9]);
    }

    /// A prompt that ends inside a longer one of another token sequence: two token sequences
    /// diverge there, and a prompt ends there. Its last two pages are to be copied like those of
    /// any prompt.
    #[test]
    fn with_copies_a_prompts_end_where_texts_part_is_kept_too() {
        let mut o = ByPrompt::new(16, COPIED).unwrap();
        runs(&mut o, 1, &[0, 1, 2, 3, 4, 5, 6], 0);
        [2, 3].iter().for_each(|n| o.note_mark_used(*n));
        says(&mut o, 2, &[0, 1, 2, 3, 8, 9, 10], 4);
        assert_eq!(
            [2, 3].map(|n| (o.is_fork(n), o.is_before_last_prompt_end(n))),
            [(true, true); 2]
        );
        assert_eq!(
            [1, 4, 8].map(|n| o.is_before_last_prompt_end(n)),
            [false; 3]
        );
    }

    #[test]
    fn the_pages_before_a_fork_keep_their_place() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0, 1, 2, 3], 0);
        // Another token sequence starts after the first three pages, reads the last two of them,
        // and continues past them.
        [1, 2].iter().for_each(|n| o.note_mark_used(*n));
        runs(&mut o, 2, &[0, 1, 2, 4, 5, 6], 3);
        assert_eq!(all(&mut o), [0, 4, 3, 1, 2, 5, 6]);
        // A reused number is a new page with nothing after it. It is not before a fork, and is
        // evicted before a page used earlier.
        o.note_mark_used(0);
        runs(&mut o, 3, &[2, 1, 7, 8], 0);
        assert_eq!(all(&mut o), [2, 1, 0, 7, 8]);
    }

    /// How many of eleven paused conversations still have their last 64 pages in a store of 3,264
    /// after a prompt of 4,500 pages, 72,000 tokens, went through it. `comes` reports each added
    /// page to the order.
    fn stay_beside_a_long_prompt(comes: impl Fn(&mut ByPrompt, &[u32], usize)) -> usize {
        let (store, back) = (3_264, 64);
        let mut o = ByPrompt::new(8_000, STAY).unwrap();
        let (mut held, mut new) = (std::collections::BTreeSet::new(), 0..);
        let mut text = |o: &mut ByPrompt, pages: usize| {
            let list: Vec<u32> = new.by_ref().take(pages).collect();
            for k in 0..pages {
                if held.len() == store {
                    let n = o.oldest().unwrap();
                    o.evict(n);
                    assert!(held.remove(&n), "a page that is not there");
                }
                held.insert(list[k]);
                comes(o, &list, k);
            }
            list
        };
        let chats: Vec<Vec<u32>> = (0..11).map(|_| text(&mut o, 200)).collect();
        text(&mut o, 4_500);
        chats
            .iter()
            .filter(|c| c[c.len() - back..].iter().all(|n| held.contains(n)))
            .count()
    }

    /// **A long prompt spares the ends of the paused conversations.** Control: if the least
    /// recently used page were evicted first, the prompt would push out every one of them.
    #[test]
    fn a_long_prompt_leaves_the_chats_that_pause() {
        assert_eq!(
            stay_beside_a_long_prompt(|o, list, k| o.insert(
                list,
                k,
                64,
                list[0].into(),
                true,
                HERE
            )),
            11
        );
        assert_eq!(
            stay_beside_a_long_prompt(|o, list, k| o.note_mark_used(list[k])),
            0
        );
    }

    /// Two conversations share three pages and run in turn. The first leaves page 2 behind before
    /// the second diverges there, so the page moves back out of the ring that is evicted first.
    #[test]
    fn a_fork_found_late_takes_its_pages_back() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0, 1, 2, 3], 0);
        [1, 2].iter().for_each(|n| o.note_mark_used(*n));
        runs(&mut o, 1, &[0, 1, 2, 3, 4, 5], 4);
        runs(&mut o, 2, &[0, 1, 2, 6, 7, 8], 3);
        assert_eq!(all(&mut o), [0, 3, 6, 4, 5, 1, 2, 7, 8]);
    }

    /// A third request diverges from the first two, one page before they diverge from each other.
    #[test]
    fn a_fork_before_another_keeps_its_own_pages() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0, 1, 2, 3], 0);
        [1, 2].iter().for_each(|n| o.note_mark_used(*n));
        runs(&mut o, 2, &[0, 1, 2, 4, 5], 3);
        [0, 1].iter().for_each(|n| o.note_mark_used(*n));
        runs(&mut o, 3, &[0, 1, 6, 7], 2);
        assert_eq!(all(&mut o), [3, 2, 4, 5, 0, 1, 6, 7]);
    }

    /// **Who may continue after a page**: the next prompt of the same conversation, only after the
    /// end of its last prompt; a client that sends an earlier prompt again, after every other page,
    /// also one that is not on the GPU. Without the copies of prompts' ends nobody does, but where
    /// token sequences diverge.
    #[test]
    fn who_goes_on_behind_each_page_of_a_chat() {
        use LaterReader::{OtherSequence, SameConversation, Nobody};
        for (offloaded, first, then) in [
            (
                true,
                [SameConversation, OtherSequence, OtherSequence],
                [
                    OtherSequence,
                    OtherSequence,
                    SameConversation,
                    SameConversation,
                    OtherSequence,
                    OtherSequence,
                ],
            ),
            (
                false,
                [Nobody, Nobody, Nobody],
                [OtherSequence, Nobody, Nobody, Nobody, Nobody, Nobody],
            ),
        ] {
            let mut o = ByPrompt::new(16, offloaded).unwrap();
            runs(&mut o, 1, &[0, 1, 2], 0);
            says(&mut o, 1, &[0, 1, 2, 3], 3);
            assert_eq!([2, 3, u32::MAX].map(|n| o.later_reader(n)), first);
            // The next prompt diverges from the answer, and is answered.
            runs(&mut o, 2, &[0, 1, 2, 4, 5, 6], 3);
            says(&mut o, 2, &[0, 1, 2, 4, 5, 6, 7], 6);
            assert_eq!([2, 4, 5, 6, 7, u32::MAX].map(|n| o.later_reader(n)), then);
        }
    }

    /// **Aged by its answer, the end of a prompt stays as young as the answer's last page.** A
    /// prompt of another chat comes meanwhile, pages 5 to 7. Its pages are evicted before 1 and 2,
    /// which the next question of the first chat reads. Aged by its prompt, 1 and 2 are evicted
    /// before them.
    #[test]
    fn a_prompts_end_is_as_young_as_its_answers_last_page() {
        fn order<A: PromptEndAge>() -> Vec<u32> {
            let mut o = PageUseOrder::<A>::new(16, STAY).unwrap();
            runs(&mut o, 1, &[0, 1, 2], 0);
            says(&mut o, 1, &[0, 1, 2, 3], 3);
            runs(&mut o, 2, &[5, 6, 7], 0);
            says(&mut o, 1, &[0, 1, 2, 3, 4], 4);
            all(&mut o)
        }
        assert_eq!(order::<AgedByAnswer>(), [0, 5, 3, 6, 7, 1, 2, 4]);
        assert_eq!(order::<AgedByPrompt>(), [0, 5, 1, 2, 3, 6, 7, 4]);
    }

    /// **DeepSeek-V4's numbers: a window of one page, and 64 pages for idle chats.** One chat gets
    /// an answer of 16 pages while 40 other chats each read a prompt of three pages and get an
    /// answer of one. Aged by its answer, the page before the end of its prompt is still there for
    /// its next question. Control: aged by its prompt, it was evicted.
    #[test]
    fn a_long_answer_beside_many_chats_leaves_its_prompts_end_in_a_store_of_64_pages() {
        fn stays<A: PromptEndAge>() -> bool {
            let mut o = PageUseOrder::<A>::new(512, STAY).unwrap();
            let mut held = std::collections::BTreeSet::new();
            let mut comes =
                |o: &mut PageUseOrder<A>, by: u64, list: &[u32], k: usize, given: bool| {
                    if held.len() == 64 {
                        let n = o.oldest().unwrap();
                        o.evict(n);
                        assert!(held.remove(&n), "a page that is not there");
                    }
                    held.insert(list[k]);
                    o.insert(list, k, 1, by, given, HERE);
                };
            let long: Vec<u32> = (0..19).collect();
            (0..3).for_each(|k| comes(&mut o, 1, &long, k, true));
            for chat in 0..40 {
                if chat % 5 < 2 {
                    let k = 3 + (chat / 5 * 2 + chat % 5) as usize;
                    comes(&mut o, 1, &long, k, false);
                }
                let list: Vec<u32> = (0..4).map(|k| 100 + 4 * chat + k).collect();
                (0..4).for_each(|k| comes(&mut o, 2 + u64::from(chat), &list, k, k < 3));
            }
            held.contains(&2)
        }
        assert!(stays::<AgedByAnswer>());
        assert!(!stays::<AgedByPrompt>());
    }

    /// The answers of the tests around this one, aged by the answer: only the pages before the end
    /// of the last prompt move, to right before the answer's last page.
    #[test]
    fn aged_by_the_answer_a_prompts_end_is_evicted_right_before_its_last_page() {
        type Young = AgedByAnswer;
        let mut o = PageUseOrder::<Young>::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0, 1, 2, 3], 0);
        says(&mut o, 1, &[0, 1, 2, 3, 4, 5, 6, 7], 4);
        assert_eq!(all(&mut o), [0, 1, 4, 5, 6, 2, 3, 7]);

        let mut o = PageUseOrder::<Young>::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0], 0);
        says(&mut o, 1, &[0, 1, 2, 3], 1);
        assert_eq!(all(&mut o), [1, 2, 0, 3]);

        let (mut o, list) = (
            PageUseOrder::<Young>::new(16, COPIED).unwrap(),
            Vec::from_iter(0..14),
        );
        runs(&mut o, 1, &list[..4], 0);
        says(&mut o, 1, &list[..8], 4);
        runs(&mut o, 2, &list[..10], 8);
        says(&mut o, 2, &list, 10);
        assert_eq!(all(&mut o), [0, 1, 4, 5, 6, 7, 3, 2, 10, 11, 12, 8, 9, 13]);

        let mut o = PageUseOrder::<Young>::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0, 1], 0);
        says(&mut o, 1, &[0, 1, 2, 3], 2);
        [2, 3].iter().for_each(|n| o.note_mark_used(*n));
        says(&mut o, 2, &[0, 1, 2, 3, 4, 5, 6], 4);
        assert_eq!(all(&mut o), [4, 0, 1, 5, 2, 3, 6]);

        let mut o = PageUseOrder::<Young>::new(9, STAY).unwrap();
        runs(&mut o, 1, &[5, 8], 0);
        gone(&mut o, 5);
        gone(&mut o, 8);
        [0, 1].iter().for_each(|n| o.note_mark_used(*n));
        runs(&mut o, 2, &[0, 1, 5, 6], 3);
        assert_eq!(all(&mut o), [1, 0, 6]);
        [0, 1].iter().for_each(|n| o.note_mark_used(*n));
        says(&mut o, 0, &[0, 1, 7, 6, 4], 3);
        assert_eq!(all(&mut o), [0, 6, 1, 4]);
    }

    #[test]
    fn a_prompt_of_one_page_ends_there() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0], 0);
        says(&mut o, 1, &[0, 1, 2, 3], 1);
        assert_eq!(all(&mut o), [1, 0, 2, 3]);
    }

    /// The next prompt adds less than a page to a token sequence that is kept, so it ends after
    /// pages of an answer. A client that sends it again starts there.
    #[test]
    fn a_question_shorter_than_a_page_ends_after_the_answer_before_it() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0, 1], 0);
        says(&mut o, 1, &[0, 1, 2, 3], 2);
        [2, 3].iter().for_each(|n| o.note_mark_used(*n));
        says(&mut o, 2, &[0, 1, 2, 3, 4, 5, 6], 4);
        assert_eq!(all(&mut o), [4, 0, 1, 2, 3, 5, 6]);
    }

    /// A page that was removed is not added again when its token sequence continues.
    #[test]
    fn a_page_that_is_gone_stays_out() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        runs(&mut o, 1, &[0, 1], 0);
        o.evict(0);
        runs(&mut o, 1, &[0, 1, 2, 3], 2);
        assert_eq!(all(&mut o), [1, 2, 3]);
    }

    /// The cache has two pages of a token sequence and already has the next one, so the request
    /// slot's own copy of that page, page 5, belongs to no mark. What was noted about its number
    /// before is not about this token sequence.
    #[test]
    fn a_page_that_the_cache_did_not_take_says_nothing() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        runs(&mut o, 1, &[5, 8], 0);
        gone(&mut o, 5);
        gone(&mut o, 8);
        [0, 1].iter().for_each(|n| o.note_mark_used(*n));
        // No two token sequences diverge after page 5: the prompt leaves page 1 behind.
        runs(&mut o, 2, &[0, 1, 5, 6], 3);
        assert_eq!(all(&mut o), [1, 0, 6]);
        // The first page of an answer is recognized, even for request 0.
        [0, 1].iter().for_each(|n| o.note_mark_used(*n));
        says(&mut o, 0, &[0, 1, 7, 6, 4], 3);
        assert_eq!(all(&mut o), [0, 1, 6, 4]);
    }

    /// No token sequence diverges from one whose next page was evicted from the cache.
    #[test]
    fn a_text_that_is_gone_parts_from_nobody() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        o.note_mark_used(8);
        runs(&mut o, 1, &[0, 1, 2, 3], 0);
        gone(&mut o, 3);
        [1, 2].iter().for_each(|n| o.note_mark_used(*n));
        runs(&mut o, 2, &[0, 1, 2, 4, 5], 3);
        assert_eq!(all(&mut o), [0, 1, 2, 8, 4, 5]);
    }

    /// A number is reused for the page after the same one. That is one token sequence, and the next
    /// one that differs diverges from it.
    #[test]
    fn a_number_that_comes_again_after_the_same_page_hides_no_fork() {
        let mut o = ByPrompt::new(9, STAY).unwrap();
        o.note_mark_used(8);
        runs(&mut o, 1, &[0, 1, 2, 3], 0);
        gone(&mut o, 3);
        runs(&mut o, 2, &[0, 1, 2, 3], 3);
        [1, 2].iter().for_each(|n| o.note_mark_used(*n));
        runs(&mut o, 3, &[0, 1, 2, 4, 5], 3);
        assert_eq!(all(&mut o), [0, 8, 3, 1, 2, 4, 5]);
    }

    /// Request 2 was told that others start after its first three pages. The last two of them stay
    /// although it continues past them, and count as used whenever a token sequence after them is
    /// requested.
    #[test]
    fn where_others_begin_stays_young() {
        let mut o = ByPrompt::new(12, STAY).unwrap();
        (0..6).for_each(|k| o.insert(&[0, 1, 2, 3, 4, 5], k, 2, 2, true, k == 2));
        // Another token sequence, and then a request for one that passes marks 0 to 5: 1 and 2
        // count as used, 0 and 3 do not.
        runs(&mut o, 3, &[6, 7, 8], 0);
        (0..6).for_each(|n| o.passes(n));
        // A mark that was removed is not added again.
        o.evict(2);
        o.passes(2);
        assert_eq!(all(&mut o), [0, 3, 6, 4, 5, 7, 8, 1]);
    }
}
