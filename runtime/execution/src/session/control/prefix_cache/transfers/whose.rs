//! **What an offload takes, and whose it is** (`offload_list_valid`): pages of one request and the
//! state after the last of them. This is all that the session, which submits the records, needs
//! from the call that chose them: the steps are a request's in the run, the cells of its pages on
//! the GPU hold them, each offloaded page is the stated page of the token sequence in the stated
//! store, and the state's unit holds what the stated step left.
//!
//! It mentions only the run and the pages of the request slots, so it holds as long as these are
//! unchanged: while the records of one transfer are submitted one after another, nothing here
//! changes.
//!
//! **Each store has its own way.** The token sequence is the same, but a windowed store has only
//! some of its last pages. So nothing is said about how many a store has.
//!
//! Refused are: a page that a step in flight writes; a page of another request; a page of the token
//! sequence given as another of its pages; a page of one store given as another store's; and a
//! state of another step than the stated one.
#[cfg(verus_keep_ghost)]
use super::super::super::apart_rows::chain_true;
#[cfg(verus_keep_ghost)]
use super::super::windowed_cells::page_holds_chain_end;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cell_log::{cell_of, has_cells},
    lineage::Lineage,
    origins::{StoreCell, CellContents},
};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_basic_div, lemma_fundamental_div_mod_converse, lemma_small_mod},
    mul::{lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative},
};
use vstd::prelude::*;

verus! {

/// The request whose pages are offloaded: its steps up to the end of the token sequence, and where
/// its pages are on the GPU.
pub ghost struct RequestTextPages {
    /// The steps.
    pub chain: Seq<StepId>,
    /// `way(k, p)`: the page of store `k` that has page `p` of the token sequence. `None`: that
    /// store does not have it, as a windowed one lacks the older ones. It may lack any of them,
    /// since the store's policy chooses which pages it frees.
    pub way: spec_fn(int, int) -> Option<u32>,
}

impl RequestTextPages {
    /// **Each page on the way holds exactly the steps of its place in the token sequence**, where
    /// the cells hold `held` and a page of store `k` has `sizes[k]` of them.
    #[verifier::opaque]
    pub open spec fn pages_held(self, held: CellContents, sizes: Seq<nat>) -> bool {
        forall|k: int, p: int|
            (#[trigger] (self.way)(k, p)) matches Some(device_place) ==> {
                &&& 0 <= k < sizes.len() && 0 <= p && (p + 1) * sizes[k] <= self.chain.len()
                &&& page_holds_chain_end(
                    held,
                    k,
                    sizes[k] as int,
                    device_place,
                    self.chain.take((p + 1) * sizes[k]),
                )
            }
    }

    /// **The steps are a request's in the run, and the cells of the pages hold them**, in each
    /// store those of its own pages.
    #[verifier::opaque]
    pub open spec fn right(self, line: Lineage, x: RequestSlotPages) -> bool {
        &&& chain_true(line.step_graph(), line.schema(), self.chain) && 0 < self.chain.last().0
        &&& self.pages_held(x.log().held, x.sizes())
    }

    /// Page `p` of the token sequence is in store `k` at `device_place`, and `step` is its last
    /// step.
    // verus-lint: allow(no-new-open-spec): one page by its numbers
    pub open spec fn page_at(
        self,
        x: RequestSlotPages,
        k: int,
        p: int,
        device_place: u32,
        step: u64,
    ) -> bool {
        &&& 0 <= k < x.stores().count() && (self.way)(k, p) == Some(device_place) && device_place
            < x.stores().store(k).pool().pages()
        &&& self.chain[(p + 1) * x.sizes()[k] - 1] == StepId(step as nat)
    }

    /// Unit `device_place` holds the state after the step at position `at`, which is `step`.
    // verus-lint: allow(no-new-open-spec): one state by its numbers
    pub open spec fn state_at(
        self,
        x: RequestSlotPages,
        at: int,
        device_place: u32,
        step: u64,
    ) -> bool {
        &&& 0 <= at < self.chain.len() && self.chain[at] == StepId(step as nat)
        &&& x.stores().units() is Some && device_place < (x.stores().units()->0).units() && (
        x.stores().units()->0).state_in(device_place as int) == Some(step as nat)
    }

    /// The same holds if the cells hold the same steps and no store changed its size.
    pub(super) proof fn lemma_stays(self, line: Lineage, x: RequestSlotPages, y: RequestSlotPages)
        requires
            self.right(line, x) && y.log().held == x.log().held && y.same_sizes(x),
        ensures
            self.right(line, y),
            forall|k: int, p: int, device_place: u32, step: u64| #[trigger]
                self.page_at(x, k, p, device_place, step) ==> self.page_at(
                    y,
                    k,
                    p,
                    device_place,
                    step,
                ),
    {
        reveal(RequestTextPages::right);
        reveal(RequestSlotPages::same_pages);
        assert forall|k: int, p: int, device_place: u32, step: u64| #[trigger]
            self.page_at(x, k, p, device_place, step) implies self.page_at(
            y,
            k,
            p,
            device_place,
            step,
        ) by {
            assert(y.stores().store(k).pool().pages() == x.stores().store(k).pool().pages());
        }
    }

    /// Page `p` of the token sequence, in store `k`, holds step `p * size + c` of the sequence in
    /// its cell `c`.
    pub proof fn lemma_cell(self, held: CellContents, sizes: Seq<nat>, k: int, p: int, c: int)
        requires
            self.pages_held(held, sizes) && (self.way)(k, p) is Some && 0 <= c < sizes[k],
        ensures
            0 <= k < sizes.len() && 0 <= p && 0 <= p * sizes[k] + c < (p + 1) * sizes[k]
                <= self.chain.len(),
            held(StoreCell { store: k, unit: (self.way)(k, p)->0 as int, cell: c }) == Some(
                self.chain[p * sizes[k] + c].0 as u64,
            ),
            self.chain[p * sizes[k] + c].0 <= u64::MAX,
    {
        reveal(RequestTextPages::pages_held);
        reveal(page_holds_chain_end);
        reveal(has_cells);
        let (size, device_place) = (sizes[k] as int, (self.way)(k, p)->0);
        let till = self.chain.take((p + 1) * size);
        lemma_mul_is_distributive_add_other_way(size, p, 1);
        lemma_mul_nonnegative(p, size);
        lemma_small_mod(c as nat, size as nat);
        lemma_basic_div(c, size);
        assert(cell_of(k, seq![device_place], c, size) == StoreCell {
            store: k,
            unit: device_place as int,
            cell: c,
        });
        assert(held(cell_of(k, seq![device_place], c, size)) == Some(
            till.skip(till.len() - size)[c].0 as u64,
        ));
    }

    /// If a page of a store is on the way, the pages of that store have at least one step.
    pub(super) proof fn lemma_has_steps(self, line: Lineage, x: RequestSlotPages, k: int, p: int)
        requires
            self.right(line, x) && (self.way)(k, p) is Some,
        ensures
            0 < x.sizes()[k],
    {
        reveal(RequestTextPages::right);
        reveal(RequestTextPages::pages_held);
        reveal(page_holds_chain_end);
    }

    /// **A place that is offloaded as page `p` of store `k` has that page's last step in its last
    /// cell**, whoever holds it.
    proof fn lemma_page_ends(
        self,
        line: Lineage,
        x: RequestSlotPages,
        k: int,
        p: int,
        device_place: u32,
        step: u64,
    )
        requires
            self.right(line, x) && self.page_at(x, k, p, device_place, step),
        ensures
            (x.log().held)(
                StoreCell { store: k, unit: device_place as int, cell: x.sizes()[k] - 1 },
            ) == Some(step),
    {
        self.lemma_has_steps(line, x, k, p);
        reveal(RequestTextPages::right);
        self.lemma_cell(x.log().held, x.sizes(), k, p, x.sizes()[k] - 1);
        lemma_mul_is_distributive_add_other_way(x.sizes()[k] as int, p, 1);
    }
}

/// **A list of pages that holds a token sequence from its first page on is such a way**: for a
/// caller that knows a store by `has_cells`.
pub proof fn lemma_list_held(
    held: CellContents,
    k: int,
    size: int,
    list: Seq<u32>,
    chain: Seq<StepId>,
    p: int,
)
    requires
        has_cells(held, k, size, list, chain, list.len() * size) && 0 <= p < list.len(),
    ensures
        (p + 1) * size <= chain.len() && page_holds_chain_end(
            held,
            k,
            size,
            list[p],
            chain.take((p + 1) * size),
        ),
{
    reveal(has_cells);
    reveal(page_holds_chain_end);
    let (till, one) = (chain.take((p + 1) * size), seq![list[p]]);
    lemma_mul_inequality(p + 1, list.len() as int, size);
    lemma_mul_is_distributive_add_other_way(size, p, 1);
    lemma_mul_nonnegative(p, size);
    let last = till.skip(till.len() - size);
    assert forall|c: int| 0 <= c < size implies #[trigger] held(cell_of(k, one, c, size)) == Some(
        last[c].0 as u64,
    ) && last[c].0 <= u64::MAX by {
        let at = p * size + c;
        lemma_fundamental_div_mod_converse(at, size, p, c);
        lemma_small_mod(c as nat, size as nat);
        lemma_basic_div(c, size);
        assert(cell_of(k, list, at, size) == cell_of(k, one, c, size));
        assert(held(cell_of(k, list, at, size)) == Some(chain[at].0 as u64));
    }
    assert(one.len() * size == size);
}

/// One offloaded item: a page, or a state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OffloadItem {
    /// Its kind, on the GPU and in the host's memory: the index of its store of pages, or, for a
    /// state, the number of stores.
    pub kind: usize,
    /// The index of the page in the token sequence; for a state, the position of its step.
    pub text_position: u32,
    /// Its place on the GPU: the page, or the unit.
    pub device_place: u32,
    /// The free place in the host's memory that receives it.
    pub host_place: u32,
    /// The number of the page's last step, or of the state's.
    pub step: u64,
}

/// **What one offload takes**: pages of one token sequence, of one store or of several, and the
/// state after the last of them, if it is offloaded too.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost field"))]
pub struct OffloadList {
    /// The pages, store by store.
    pub pages: Vec<OffloadItem>,
    /// The state.
    pub recurrent_state: Option<OffloadItem>,
    /// How many steps the request has up to the end of the token sequence.
    pub steps: usize,
    /// Whose they are.
    pub whose: Ghost<RequestTextPages>,
}

/// **Everything that is offloaded belongs to one request, and is where it says.**
#[verifier::opaque]
pub open spec fn offload_list_valid(line: Lineage, x: RequestSlotPages, g: OffloadList) -> bool {
    &&& g.whose@.right(line, x) && g.steps == g.whose@.chain.len()
    &&& forall|i: int|
        0 <= i < g.pages@.len() ==> g.whose@.page_at(
            x,
            (#[trigger] g.pages@[i]).kind as int,
            g.pages@[i].text_position as int,
            g.pages@[i].device_place,
            g.pages@[i].step,
        )
    // No step writes them any more, each in its own store, so a copy may read them on a queue of
    // its own.
    &&& forall|i: int|
        0 <= i < g.pages@.len() ==> x.settled(
            (#[trigger] g.pages@[i]).kind as int,
            g.pages@[i].device_place as int,
        )
    &&& g.recurrent_state matches Some(s) ==> s.kind == x.stores().count() && g.whose@.state_at(
        x,
        s.text_position as int,
        s.device_place,
        s.step,
    ) && x.settled_unit(s.device_place as int)
}

// ---------------------------------------------------------------- What it takes, and what it
// refuses
/// A token sequence of `pages` pages of 16 steps each. Its steps are numbered from 1.
spec fn text_of(pages: int) -> Seq<StepId> {
    Seq::new((pages * 16) as nat, |i: int| StepId((i + 1) as nat))
}

/// Two stores of pages on the GPU: in store 0 page `p` of the token sequence is at `p`, in store 1
/// at `1000 - p`.
spec fn test_held_steps() -> CellContents {
    |at: StoreCell|
        if at.store == 0 && 0 <= at.unit < 300 && 0 <= at.cell < 16 {
            Some((at.unit * 16 + at.cell + 1) as u64)
        } else if at.store == 1 && 700 < at.unit <= 1000 && 0 <= at.cell < 16 {
            Some(((1000 - at.unit) * 16 + at.cell + 1) as u64)
        } else {
            None
        }
}

/// The way if store 0 has all pages of a token sequence and store 1 those for which `behind` holds.
spec fn two_stores(pages: int, behind: spec_fn(int) -> bool) -> RequestTextPages {
    RequestTextPages {
        chain: text_of(pages),
        way: |k: int, p: int|
            if k == 0 && 0 <= p < pages {
                Some(p as u32)
            } else if k == 1 && 0 <= p < pages && behind(p) {
                Some((1000 - p) as u32)
            } else {
                None
            },
    }
}

/// **An honest case: any choice of pages that the windowed store still has.**
proof fn lemma_honest_taken(pages: int, behind: spec_fn(int) -> bool)
    requires
        0 < pages <= 300,
    ensures
        two_stores(pages, behind).pages_held(test_held_steps(), seq![16, 16]),
{
    let (w, sizes) = (two_stores(pages, behind), seq![16nat, 16nat]);
    reveal(RequestTextPages::pages_held);
    assert forall|k: int, p: int| (#[trigger] (w.way)(k, p)) is Some implies 0 <= k < sizes.len()
        && 0 <= p && (p + 1) * sizes[k] <= w.chain.len() && page_holds_chain_end(
        test_held_steps(),
        k,
        sizes[k] as int,
        (w.way)(k, p)->0,
        w.chain.take((p + 1) * sizes[k]),
    ) by {
        reveal(page_holds_chain_end);
        reveal(has_cells);
        let (device_place, till) = ((w.way)(k, p)->0, w.chain.take((p + 1) * 16));
        assert forall|c: int| 0 <= c < 16 implies #[trigger] test_held_steps()(
            cell_of(k, seq![device_place], c, 16),
        ) == Some(till.skip(till.len() - 16)[c].0 as u64) by {
            assert(c / 16 == 0 && c % 16 == c);
        }
    }
}

/// Honest cases: 300 pages with the last 64 in the windowed store; 10 pages with all of them there;
/// and 300 pages of whose last 64 one was freed alone, because token sequences that diverge before
/// it made it the oldest.
proof fn lemma_honest_runs()
    ensures
        two_stores(300, |p: int| 236 <= p).pages_held(test_held_steps(), seq![16, 16]),
        two_stores(10, |p: int| 0 <= p).pages_held(test_held_steps(), seq![16, 16]),
        two_stores(300, |p: int| 236 <= p && p != 270).pages_held(test_held_steps(), seq![16, 16]),
{
    lemma_honest_taken(300, |p: int| 236 <= p);
    lemma_honest_taken(10, |p: int| 0 <= p);
    lemma_honest_taken(300, |p: int| 236 <= p && p != 270);
}

/// **Refused: a windowed page given as another page of its token sequence.** Page 251 is at 749 of
/// store 1.
proof fn lemma_other_page_refused(w: RequestTextPages)
    requires
        w.chain == text_of(300) && (w.way)(1, 250) == Some(749u32),
    ensures
        !w.pages_held(test_held_steps(), seq![16, 16]),
{
    if w.pages_held(test_held_steps(), seq![16, 16]) {
        w.lemma_cell(test_held_steps(), seq![16, 16], 1, 250, 0);
    }
}

/// **Refused: a page of store 1 given as store 0's**, with its right place in the token sequence:
/// 750 is page 250 in store 1, and in store 0 it is no page of this sequence.
proof fn lemma_other_store_refused(w: RequestTextPages)
    requires
        w.chain == text_of(300) && (w.way)(0, 250) == Some(750u32),
    ensures
        !w.pages_held(test_held_steps(), seq![16, 16]),
{
    if w.pages_held(test_held_steps(), seq![16, 16]) {
        w.lemma_cell(test_held_steps(), seq![16, 16], 0, 250, 0);
    }
}

} // verus!
