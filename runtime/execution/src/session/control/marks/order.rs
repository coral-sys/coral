//! **Which page is moved or freed next** ([`PageOrder`]). The prefix cache asks this order which
//! page to offload, which page to evict from the GPU, and which places in the host cache to free.
//!
//! **The answers are only advice.** The table knows where each page is and who reads it. It gives
//! this information with the question ([`MarkLocations`]), checks each answer, and ignores a mark
//! that does not fit. So a bad order costs time, and never a wrong token. What must not be lost is
//! decided elsewhere: a token sequence on the GPU frees only copies whose original is on the GPU.
use vstd::prelude::*;

verus! {

/// No mark.
pub const NO_MARK: u32 = u32::MAX;

/// What the table knows about a mark.
#[derive(Clone, Copy)]
pub struct MarkLocation {
    /// Its page is on the GPU.
    pub on_device: bool,
    /// Its page is in the host's memory.
    pub in_host_cache: bool,
    /// The recurrent state after it was kept with its page.
    pub recurrent_state: bool,
    /// That state is in the host's memory.
    pub state_in_host_cache: bool,
    /// It was handed out to be copied, and that copy is still in flight, or came to nothing.
    pub sent: bool,
    /// The step at the end of its page.
    pub step: u64,
    /// The mark of the page before it, or [`NO_MARK`].
    pub before: u32,
    /// How many of the marks directly after it are on the GPU.
    pub device_child_count: u32,
    /// How many pages precede it in its token sequence.
    pub place: usize,
}

/// The table, as the order may query it during one call.
pub trait MarkLocations {
    /// An upper bound on the marks' numbers: each is less than this.
    fn marks(&self) -> (n: usize);

    /// Whether everything directly after mark `n`, wherever it is, continues with the same tokens
    /// ([`super::PrefixMarks::no_divergence_after`]). Then no token sequences diverge there, even
    /// if several marks follow it. It is computed at each call.
    fn one_way(&self, n: u32) -> (b: bool);

    /// What the table knows about mark `n`. `None`: no mark has this number.
    fn mark_location(&self, n: u32) -> (x: Option<MarkLocation>);
}

/// Whether a page's recurrent state is offloaded together with the page.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StateOffload {
    /// The state is not offloaded.
    NotOffloaded,
    /// Only if a place is free.
    IfFree,
    /// Yes, and other states are evicted if it needs room.
    MakesRoom,
}

/// Who may still continue after a page that a token sequence has left behind its window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LaterReader {
    /// Nobody.
    Nobody,
    /// Another token sequence, or a client that sends an earlier prompt again: token sequences have
    /// diverged there, or a prompt may have ended there.
    OtherSequence,
    /// The next prompt of the same conversation: the page is before the end of its last prompt.
    SameConversation,
}

/// The order in which pages are offloaded, evicted and freed. A mark is identified by its number,
/// which is reused after the mark is gone.
pub trait PageOrder: Sized {
    /// An order for the mark numbers below `marks`. A token sequence keeps one intermediate
    /// checkpoint in each interval of `checkpoint_interval_pages` pages; 0: only its last one.
    fn new(marks: usize, checkpoint_interval_pages: usize) -> (o: Self);

    /// Mark `n` is new, and its page is on the GPU. `parts`: a request stopped there and left its
    /// state for all requests that begin with the same tokens.
    fn insert_mark<L: MarkLocations>(&mut self, at: &L, n: u32, parts: bool);

    /// The page of mark `n` was restored to the GPU.
    fn device_page_restored<L: MarkLocations>(&mut self, at: &L, n: u32);

    /// The page of mark `n` was evicted from the GPU.
    fn left_card<L: MarkLocations>(&mut self, at: &L, n: u32);

    /// Mark `n` is gone. It stood after `before`.
    fn gone<L: MarkLocations>(&mut self, at: &L, n: u32, before: u32);

    /// The offload of mark `n` starts. `recurrent_state`: together with its state.
    fn offload_started<L: MarkLocations>(&mut self, at: &L, n: u32, recurrent_state: bool);

    /// The offload of mark `n` was cancelled, or failed.
    fn offload_cancelled<L: MarkLocations>(&mut self, at: &L, n: u32);

    /// The offload of mark `n` is over: its page is in the host's memory, and so is its state if
    /// one was sent. Returns a mark whose state there has no more use, since this one replaces it.
    fn offload_finished<L: MarkLocations>(&mut self, at: &L, n: u32) -> (b: Option<u32>);

    /// A request will continue from mark `n` once it is restored. `comes`: the request has a
    /// request slot, and the restore starts at once. Otherwise the request is queued, and nobody
    /// should wait for the mark's places.
    fn wanted<L: MarkLocations>(&mut self, at: &L, n: u32, comes: bool);

    /// **The next page to offload**, and what happens to its state. `may`: nobody reads the page of
    /// that mark, and it is on the GPU.
    fn next_out<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, at: &L, may: &F) -> (g: Option<
        (u32, StateOffload),
    >)
        requires
            forall|n: u32| #[trigger] may.requires((n,)),
    ;

    /// **An offload may begin at mark `n`, even while a request still reads or writes the token
    /// sequence after it** ([`PageOrder::next_begun`]): a prompt ends there.
    fn grows<L: MarkLocations>(&mut self, _at: &L, _n: u32) {
    }

    /// The next page to offload among those that may be copied while a request reads them: from a
    /// mark reported by [`PageOrder::grows`], or from where a copy stopped. `may`: no record in
    /// flight writes the page, and it is on the GPU.
    fn next_begun<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, _at: &L, may: &F) -> (n: Option<
        u32,
    >)
        requires
            forall|n: u32| #[trigger] may.requires((n,)),
    {
        let _ = may;
        None
    }

    /// **The next page to evict from the GPU**, one with no page on the GPU after it. `copied`:
    /// among those that are in the host's memory too; otherwise among those that are not.
    fn next_off<L: MarkLocations, F: Fn(u32) -> bool>(
        &mut self,
        at: &L,
        may: &F,
        copied: bool,
    ) -> (n: Option<u32>)
        requires
            forall|n: u32| #[trigger] may.requires((n,)),
    ;

    /// **The next mark whose places in the host's memory are freed.** `stays` tells for a step
    /// whether the GPU has the state after it.
    fn next_gives<L: MarkLocations, F: Fn(u64) -> bool>(&mut self, at: &L, stays: &F) -> (n: Option<
        u32,
    >)
        requires
            forall|s: u64| #[trigger] stays.requires((s,)),
    ;

    /// An upper bound on how many marks `next_gives` can name.
    fn max_evictable_marks(&self) -> (n: usize);

    /// Whether a request waits for the mark that `next_gives` would name next.
    fn next_eviction_is_awaited(&self) -> (b: bool);

    /// The copy of mark `n`, whose page is on the GPU, was freed. `kept`: it was kept, since it has
    /// the only copy of the state.
    fn gave<L: MarkLocations>(&mut self, at: &L, n: u32, kept: bool);

    /// Whether mark `n`, which precedes the mark whose copy was just freed, should free its copy
    /// too.
    fn gives_too<L: MarkLocations>(&self, at: &L, n: u32) -> (b: bool);

    /// All those copies were freed; mark `n` was the last page of them.
    fn gave_all<L: MarkLocations>(&mut self, at: &L, n: u32);

    /// The first of the pages that have no use without mark `n`, which is evicted from the host's
    /// memory and is only there.
    fn first_dependent_page<L: MarkLocations>(&self, at: &L, n: u32) -> (first: u32);

    /// **A mark whose state in the host's memory should be freed before any mark is**, to make room
    /// for another state. Its page stays there.
    fn next_state_gives<L: MarkLocations>(&mut self, at: &L) -> (n: Option<u32>);
}

/// A page order for a model with a store that steps read through a window of `back` pages. A token
/// sequence needs only its last pages of that store, and those have few places in the host's
/// memory, of a kind of their own. The defaults suit an order for other models.
pub trait HostWindowOrder: PageOrder {
    /// Whether the windowed page of mark `n` is offloaded together with its page, which was just
    /// handed out.
    fn should_offload_window_page<L: MarkLocations>(&self, _at: &L, _n: u32, _back: usize) -> (b:
        bool) {
        false
    }

    /// The windowed page of mark `n` is in the host's memory.
    fn window_lies<L: MarkLocations>(&mut self, _at: &L, _n: u32) {
    }

    /// **The next mark whose windowed page in the host's memory is freed.** The mark stays, and so
    /// does its page. Each is named once. `held`: the page of that mark is on the GPU, before the
    /// end of the last prompt of its token sequence.
    fn next_window_gives<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, _at: &L, held: &F) -> (n:
        Option<u32>)
        requires
            forall|n: u32| #[trigger] held.requires((n,)),
    {
        let _ = held;
        None
    }

    /// A token sequence that contains mark `n` is idle: the windowed pages `back` marks before `n`
    /// and earlier no longer serve its end. `begins`: who may continue after that mark.
    fn window_passed<L: MarkLocations, F: Fn(u32) -> LaterReader>(
        &mut self,
        _at: &L,
        _n: u32,
        _back: usize,
        begins: &F,
    )
        requires
            forall|n: u32| #[trigger] begins.requires((n,)),
    {
        let _ = begins;
    }

    /// **A request looks up the first `pages` marks of `way` at time `now`**, and would read the
    /// last `back` of them through the window. A request that waits for a request slot looks them
    /// up again and again.
    fn asked<L: MarkLocations>(
        &mut self,
        _at: &L,
        _way: &[u32],
        _pages: usize,
        _back: usize,
        _now: u64,
    ) {
    }
}

/// **Which mark's windowed page is evicted from the GPU first.** Mark `n` is the one whose page of
/// the first store is `n`. The order is advice: whoever takes a mark from it looks up whether its
/// pages are there and can be freed. A number that is no mark's changes nothing.
pub trait WindowedPageOrder: Sized {
    /// What holds between any two calls.
    spec fn inv(&self) -> bool;

    /// An empty order for the marks below `marks`. `None`: there are more than a `u32` can number.
    /// `prompt_ends_offloaded`:
    /// the pages before the end of a prompt are copied to the host's memory.
    fn new(marks: usize, prompt_ends_offloaded: bool) -> (r: Option<Self>)
        ensures
            r matches Some(o) ==> o.inv(),
    ;

    /// The windowed page of mark `n` is no longer on the GPU.
    fn evict(&mut self, n: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    ;

    /// Mark `n` was evicted from the cache. No token sequence continues through it, so none
    /// diverges there.
    fn gone(&mut self, n: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    ;

    /// Mark `n` was used just now.
    fn note_mark_used(&mut self, n: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    ;

    /// A token sequence that continues through mark `n` was requested. If others start there too,
    /// its page counts as recently used as the latest of them, since all of them lose their token
    /// sequence if the page is gone.
    fn passes(&mut self, n: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    ;

    /// **Page `k` of a token sequence was added.** `list`: the marks of its pages. A request that
    /// continues after a page reads the last `back` pages, so the page before those has now left
    /// this token sequence's window. `by`: the request that ran it. `given`: its client supplied
    /// all tokens up to the end of the page, so the page belongs to the prompt. `others`: other
    /// token sequences start at its end, as the lookup told its request.
    fn insert(&mut self, list: &[u32], k: usize, back: usize, by: u64, given: bool, others: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    ;

    /// Page `k`, which was just added, is the first page of an answer, and the windowed pages
    /// before it, up to the end of the prompt, are copied together with their pages.
    fn ends_a_prompt(&self, list: &[u32], k: usize) -> (b: bool);

    /// The page of mark `n` is one of the last before the end of its token sequence's last prompt,
    /// and should be offloaded with its token sequence.
    fn is_before_last_prompt_end(&self, n: u32) -> (b: bool);

    /// Mark `n` is one of the last before the end of its token sequence's last prompt, whether its
    /// page is on the GPU or not. A copy of it in the host's memory keeps its place there.
    fn is_before_an_end(&self, n: u32) -> (b: bool);

    /// The token sequence of mark `n` left it behind its window, and nobody is known to start after
    /// it.
    fn is_left(&self, n: u32) -> (b: bool);

    /// A token sequence reads the page of mark `n` when it continues, from its end or from the end
    /// of a prompt. An answer's pages are included, since a client that sends the answer back
    /// continues after it.
    fn is_wanted(&self, n: u32) -> (b: bool);

    /// Who may continue after mark `n`, whether its page is on the GPU or not. `u32::MAX`: a page
    /// that is not on the GPU, of which nothing is known here.
    ///
    /// **With `prompt_ends_offloaded` a client may ask an earlier prompt again after each of
    /// them.** The windowed pages in the host's memory are those before the end of a prompt or of a
    /// token sequence, and no others are copied. That a prompt ended there is noted by the page's
    /// place on the GPU. It is forgotten once the token sequence leaves the GPU, also if it comes
    /// back.
    fn later_reader(&self, n: u32) -> (b: LaterReader);

    /// The mark that is evicted after `n`; `None` at the end. A caller that starts at
    /// [`WindowedPageOrder::oldest`] meets each mark once, if it removes only marks that it has
    /// met.
    fn next_in_order(&self, n: u32) -> (m: Option<u32>)
        requires
            self.inv(),
    ;

    /// The mark that is evicted first: of those left behind a window, the one left longest ago; if
    /// there is none, the one used longest ago.
    fn oldest(&self) -> (n: Option<u32>)
        requires
            self.inv(),
    ;
}

} // verus!
