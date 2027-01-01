//! **A step in which one request writes a page that another lists is no step of a launch**: the
//! rule `written_pages_exclusive` on two steps written out, and against what
//! `RequestSlotPages::launch` asks of its caller. Controls of the rule; nothing uses them.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::{
    writes_page, BatchedRequestPages, BatchedRequestWithPages,
};

verus! {

/// A batched request with `old` steps before the record and one new one, and the pages `list`.
spec fn one(old: nat, list: Seq<u32>) -> BatchedRequestWithPages {
    BatchedRequestWithPages {
        chain: Seq::new(old + 1, |i: int| StepId(i as nat)),
        old,
        stores: seq![BatchedRequestPages { list, first: 0, back: None }],
    }
}

/// Request 0 writes position 3 into page 5. Request 1 lists page `theirs` and writes its own.
spec fn step(theirs: u32) -> Seq<BatchedRequestWithPages> {
    seq![one(3, seq![5u32]), one(256, seq![theirs, 7u32])]
}

/// **The rule refuses the overlap, and takes the same step without it.**
proof fn lemma_overlap_is_refused_and_the_step_without_it_is_taken()
    ensures
        !written_pages_exclusive(step(5), seq![256nat]),
        written_pages_exclusive(step(6), seq![256nat]),
{
    reveal(written_pages_exclusive);
    reveal(writes_page);
    let (bad, good, sizes) = (step(5), step(6), seq![256nat]);
    assert(bad[0].stores[0].list[3int / 256 - bad[0].stores[0].first] == 5);
    assert(writes_page(bad[0], 0, sizes[0] as int, 5));
    assert(bad[1].stores[0].list[0] == 5);
    assert(bad[1].stores[0].list.contains(5));
    assert forall|s: int, r: int, g: int, u: u32|
        0 <= s < good.len() && 0 <= r < good.len() && s != r && 0 <= g < sizes.len() && 0 < sizes[g]
            && #[trigger] writes_page(good[s], g, sizes[g] as int, u) implies !(
    #[trigger] good[r].stores[g].list).contains(u) by {
        let x = choose|x: int|
            good[s].old <= x < good[s].chain.len() && #[trigger] good[s].stores[g].list[x / 256
                - good[s].stores[g].first] == u;
        if s == 0 {
            assert(x == 3 && u == 5);
        } else {
            assert(x == 256 && u == 7);
        }
    }
}

impl RequestSlotPages {
    /// **No launch has the overlap**: what `launch` asks of its caller, and batched request `a`
    /// writes page `u` that batched request `b` lists, cannot both be. `under_way`: whether an
    /// earlier record is still under way; the rule holds for each launch by itself.
    proof fn lemma_no_launch_with_an_overlap(
        self,
        requests: Seq<RequestSlotSteps>,
        (a, b): (int, int),
        g: int,
        u: u32,
        under_way: bool,
    )
        requires
            self.inv() && Self::distinct_request_slots(requests),
            forall|s: int| 0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
            under_way == (self.stores().last_invocations().1 < self.stores().last_invocations().0),
            0 <= a < requests.len() && 0 <= b < requests.len() && a != b,
            0 <= g < self.sizes().len() && 0 < self.sizes()[g],
            writes_page(self.all_with_pages(requests)[a], g, self.sizes()[g] as int, u),
            self.all_with_pages(requests)[b].stores[g].list.contains(u),
        ensures
            false,
    {
        self.lemma_apart(requests);
        reveal(written_pages_exclusive);
    }
}

} // verus!
