//! **A run over the two example stores**, as a hybrid model's server would make it, in three
//! phases that the engine (`launch`) does not see into:
//! - `launch_prompt`: launch 1 leaves a prompt piece (positions 0 to 2) in page 0.
//! - `next_steps_across_pages`: launch 2, while launch 1 may still run, reads them and adds
//!   positions 3 to 5, across the boundary from page 0 into page 1.
//! - `share_prefix_and_take_page`: page 0 becomes a prefix that request slot 1 shares through its
//!   own share; request slot 1 takes page 3 from the free list.
//! - `both_read_the_prefix`: launch 3 runs both request slots in one batch, each reading page 0
//!   and adding a token with a proposed token; the proposed token of request slot 1 is rejected.
use crate::batch::Grow;
use crate::launch::{HybridSession, LaunchQueue, SendError};
#[cfg(verus_keep_ghost)]
use crate::launch::{lemma_other_kept, record_of, RecordPlan};
use crate::paged::PagedCacheStore;
#[cfg(verus_keep_ghost)]
use crate::plan::{
    key, paged_batch, paged_plan_store, paged_store, paged_tables, recurrent_batch,
    recurrent_plan_store, recurrent_store, recurrent_tables,
};
use crate::recurrent::RecurrentStore;
use coral_collections::nested_lists::NestedLists;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_state::{CellSteps, StepOwnership, StepStateBinding};
#[cfg(verus_keep_ghost)]
use coral_slot_ownership::{LeaseKey, SlotRegion, RegionValue};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, Args, DeviceId, ItemKey, Names};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// The example's step `k`.
pub open spec fn st(k: int) -> StepId {
    StepId(k as nat)
}

/// The names of launches 1 and 2: position `i` of request 0 means step `i`.
pub open spec fn names_first() -> Names {
    IMap::new(|k: ItemKey| true, |k: ItemKey| st(k.index))
}

/// The names of launch 3: request 1's added positions 4 and 5 mean steps 8 and 9.
pub open spec fn names_third() -> Names {
    IMap::new(
        |k: ItemKey| true,
        |k: ItemKey|
            if k.group == 1 && k.index >= 4 {
                st(k.index + 4)
            } else {
                st(k.index)
            },
    )
}

/// The launch's arguments: the two batch sizes, and where each store's tables lie.
pub open spec fn args_for(paged: int, recurrent: int) -> Args {
    Args {
        ints: IMap::empty().insert(paged_batch(), paged).insert(recurrent_batch(), recurrent),
        base: IMap::empty().insert(paged_tables(), Addr { device: DeviceId(0), offset: 0 }).insert(
            recurrent_tables(),
            Addr { device: DeviceId(0), offset: 4096 },
        ),
    }
}

/// What the engine knows of the paged store's record.
pub open spec fn paged_plan(args: Args, names: Names) -> RecordPlan {
    RecordPlan { store: paged_plan_store(), plan: 0, args, names }
}

/// What the engine knows of the recurrent store's record.
pub open spec fn recurrent_plan(args: Args, names: Names) -> RecordPlan {
    RecordPlan { store: recurrent_plan_store(), plan: 0, args, names }
}

/// After launch 3: request slot 1 holds six positions, the last in a page it is writing.
pub open spec fn after_launch_three(s: HybridExample) -> bool {
    &&& s.inv() && !s.broken
    &&& s.first.lists@.len() == 2 && s.first.lists@[1].len() == 2 && s.first.len_of(1) == 6
    &&& s.first.keys@[1][1] is Writing
    &&& s.owner@.launched() == 3 && s.owner@.completed() == 0
}

/// The example session.
pub type HybridExample = HybridSession<PagedCacheStore, RecurrentStore>;

/// After launch 2: request slot 0 holds steps 0 to 5 in pages 0 and 1, request slot 1 lists no
/// page, page 3 is in the free list, and the recurrent state holds step 5. Nothing completed.
pub open spec fn after_two_launches(s: HybridExample) -> bool {
    &&& s.inv() && !s.broken
    &&& s.first.lists@ == seq![seq![0u32, 1u32, 2u32], Seq::<u32>::empty()]
    &&& s.first.lens@ == seq![6u32, 0u32]
    &&& forall|i: int| 0 <= i < 6 ==> #[trigger] s.first.holds_at(0, i, st(i))
    &&& s.first.keys@[0][1] is Writing
    &&& s.first.leases@@.contains_key(LeaseKey::Free(SlotRegion::device(paged_store(), 3)))
    &&& s.first.leases@@[LeaseKey::Free(SlotRegion::device(paged_store(), 3))].since() == 0
    &&& s.second.units@ == seq![0u32] && s.second.lens@ == seq![6u32]
    &&& s.second.state_holds(0, st(5))
    &&& s.owner@.launched() == 2 && s.owner@.completed() == 0
}

/// After the prefix is shared: request slot 1 lists page 0 (shared) and page 3 (its own), and
/// holds steps 0 to 3.
pub open spec fn after_sharing(s: HybridExample) -> bool {
    &&& s.inv() && !s.broken
    &&& s.first.lists@ == seq![seq![0u32, 1u32, 2u32], seq![0u32, 3u32]]
    &&& s.first.lens@ == seq![6u32, 4u32]
    &&& forall|i: int| 0 <= i < 6 ==> #[trigger] s.first.holds_at(0, i, st(i))
    &&& forall|i: int| 0 <= i < 4 ==> #[trigger] s.first.holds_at(1, i, st(i))
    &&& s.first.keys@[0][1] is Writing && s.first.keys@[1][1] is Writing
    &&& s.second.units@ == seq![0u32] && s.second.lens@ == seq![6u32]
    &&& s.second.state_holds(0, st(5))
    &&& s.owner@.launched() == 2 && s.owner@.completed() == 0
}

/// A session with two request slots in the paged store, the first listing pages 0, 1 and 2 (each
/// being written, holding nothing), the second none, and page 3 in the free list; one request slot
/// in the recurrent store, whose state is unit 0. No launch yet.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the lists are built by push")]
pub fn new_example() -> (s: HybridExample)
    ensures
        s.inv() && !s.broken,
        s.first.lists@ == seq![seq![0u32, 1u32, 2u32], Seq::<u32>::empty()],
        s.first.lens@ == seq![0u32, 0u32],
        s.first.keys@[0][0] is Writing && s.first.keys@[0][1] is Writing,
        s.first.leases@@.contains_key(LeaseKey::Free(SlotRegion::device(paged_store(), 3))),
        s.first.leases@@[LeaseKey::Free(SlotRegion::device(paged_store(), 3))].since() == 0,
        s.second.units@ == seq![0u32] && s.second.lens@ == seq![0u32],
        s.owner@.launched() == 0 && s.owner@.completed() == 0,
{
    let tracked (mut owner, mut pages) = StepOwnership::new();
    let tracked mut states = owner.empty_leases();
    let ghost page = |u: int| SlotRegion::device(paged_store(), u);
    proof {
        assert forall|u: int, v: int| #[trigger] page(u) == #[trigger] page(v) implies u == v by {
            SlotRegion::lemma_apart(paged_store(), u, paged_store(), v);
        }
        SlotRegion::lemma_apart(paged_store(), 0, recurrent_store(), 0);
        SlotRegion::lemma_apart(paged_store(), 1, recurrent_store(), 0);
        SlotRegion::lemma_apart(paged_store(), 2, recurrent_store(), 0);
        SlotRegion::lemma_apart(paged_store(), 3, recurrent_store(), 0);
        owner.add_region(&mut pages, page(0));
        owner.add_region(&mut pages, page(1));
        owner.add_region(&mut pages, page(2));
        owner.add_region(&mut pages, page(3));
        owner.add_region(&mut states, SlotRegion::device(recurrent_store(), 0));
        owner.acquire(&mut pages, page(0));
        owner.acquire(&mut pages, page(1));
        owner.acquire(&mut pages, page(2));
        owner.acquire(&mut states, SlotRegion::device(recurrent_store(), 0));
    }
    let ghost keys = seq![
        seq![LeaseKey::Writing(page(0)), LeaseKey::Writing(page(1)), LeaseKey::Writing(page(2))],
        Seq::<LeaseKey>::empty(),
    ];
    let mut list: Vec<u32> = Vec::new();
    list.push(0);
    list.push(1);
    list.push(2);
    assert(list@ =~= seq![0u32, 1u32, 2u32]);
    let mut lists = NestedLists::with_lists(2);
    lists.put_list(0, list);
    assert(lists@[1] =~= Seq::<u32>::empty());
    assert(lists@ =~= seq![seq![0u32, 1u32, 2u32], Seq::<u32>::empty()]);
    let mut lens: Vec<u32> = Vec::new();
    lens.push(0);
    lens.push(0);
    assert(lens@ =~= seq![0u32, 0u32]);
    let mut units: Vec<u32> = Vec::new();
    units.push(0);
    let mut state_lens: Vec<u32> = Vec::new();
    state_lens.push(0);
    assert(units@ =~= seq![0u32] && state_lens@ =~= seq![0u32]);
    let first = PagedCacheStore { lists, lens, keys: Ghost(keys), leases: Tracked(pages) };
    let second = RecurrentStore { units, lens: state_lens, leases: Tracked(states) };
    proof {
        let p = first;
        assert forall|q: int, i: int|
            0 <= q < p.lists@.len() && 0 <= i < p.lists@[q].len() implies #[trigger] p.page_right(
            q,
            i,
        ) by {
            assert(q == 0);
            assert(p.lists@[0][i] == i as u32);
            assert(page(i) != page(3));
        }
        assert forall|q: int, i: int, r: int, j: int|
            0 <= q < p.lists@.len() && 0 <= i < p.lists@[q].len() && 0 <= r < p.lists@.len() && 0
                <= j < p.lists@[r].len() && (q != r || i != j) implies #[trigger] p.keys@[q][i]
            != #[trigger] p.keys@[r][j] by {
            assert(q == 0 && r == 0);
            assert(page(i) != page(j));
        }
        assert(p.shape());
        assert(second.state_right(0));
    }
    HybridSession { first, second, owner: Tracked(owner), launched: 0, broken: false }
}

/// A batch of one request.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the batch is built by push")]
fn batch_of(a: Grow) -> (b: Vec<Grow>)
    ensures
        b@ == seq![a],
{
    let mut b: Vec<Grow> = Vec::new();
    b.push(a);
    assert(b@ =~= seq![a]);
    b
}

/// A batch of two requests.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the batch is built by push")]
fn batch_of_two(a: Grow, c: Grow) -> (b: Vec<Grow>)
    ensures
        b@ == seq![a, c],
{
    let mut b: Vec<Grow> = Vec::new();
    b.push(a);
    b.push(c);
    assert(b@ =~= seq![a, c]);
    b
}

/// After launch 1: request slot 0 holds steps 0 to 2 in page 0, and the recurrent state holds step
/// 2. Nothing completed.
pub open spec fn after_one_launch(s: HybridExample) -> bool {
    &&& s.inv() && !s.broken
    &&& s.first.lists@ == seq![seq![0u32, 1u32, 2u32], Seq::<u32>::empty()]
    &&& s.first.lens@ == seq![3u32, 0u32]
    &&& forall|i: int| 0 <= i < 3 ==> #[trigger] s.first.holds_at(0, i, st(i))
    &&& s.first.keys@[0][0] is Writing && s.first.keys@[0][1] is Writing
    &&& s.first.leases@@.contains_key(LeaseKey::Free(SlotRegion::device(paged_store(), 3)))
    &&& s.first.leases@@[LeaseKey::Free(SlotRegion::device(paged_store(), 3))].since() == 0
    &&& s.second.units@ == seq![0u32] && s.second.lens@ == seq![3u32]
    &&& s.second.state_holds(0, st(2))
    &&& s.owner@.launched() == 1 && s.owner@.completed() == 0
}

/// **Launch 1 leaves a prompt piece**: positions 0 to 2 of request slot 0, in page 0.
pub fn launch_prompt<Q: LaunchQueue>(queue: &mut Q) -> (e: Result<HybridExample, SendError>)
    ensures
        e matches Ok(s) ==> after_one_launch(s),
{
    let mut s = new_example();
    let a = Grow { slot: 0, new: 3 };
    let x = batch_of(a);
    let y = batch_of(a);
    let ghost args = args_for(1, 1);
    let ghost (px, py) = (paged_plan(args, names_first()), recurrent_plan(args, names_first()));
    proof {
        assert(x@[0] == a);
        assert forall|j: int|
            0 <= j < 3 && #[trigger] s.first.touched(
                a,
                j,
            ) implies s.first.keys@[0][j] is Writing by {}
    }
    match s.launch(&x, &y, 0, Ghost(px), Ghost(py), queue) {
        Ok(()) => {},
        Err(e) => return Err(e),
    }
    proof {
        assert(s.first.lens@ =~= seq![3u32, 0u32]);
        assert(s.second.lens@ =~= seq![3u32]);
        assert forall|i: int| 0 <= i < 3 implies #[trigger] s.first.holds_at(0, i, st(i)) by {
            assert(names_first()[key(0, i)] == st(i));
        }
        assert(names_first()[key(0, 2)] == st(2));
    }
    Ok(s)
}

/// **Launch 2 reads the prompt piece and adds three positions across a page boundary while launch
/// 1 may still run** (nothing completed): positions 3 to 5, from page 0 into page 1.
pub fn next_steps_across_pages<Q: LaunchQueue>(s: &mut HybridExample, queue: &mut Q) -> (e: Result<
    (),
    SendError,
>)
    requires
        after_one_launch(*old(s)),
    ensures
        e is Ok ==> after_two_launches(*final(s)),
{
    let a = Grow { slot: 0, new: 3 };
    let x = batch_of(a);
    let y = batch_of(a);
    let ghost args = args_for(1, 1);
    let ghost (px, py) = (paged_plan(args, names_first()), recurrent_plan(args, names_first()));
    assert(s.owner@.completed() == 0);
    proof {
        assert(x@[0] == a);
        assert forall|i: int| 0 <= i < 3 implies #[trigger] s.first.holds_at(
            0,
            i,
            names_first()[key(0, i)],
        ) by {
            assert(names_first()[key(0, i)] == st(i));
        }
        assert forall|j: int|
            0 <= j < 3 && #[trigger] s.first.touched(
                a,
                j,
            ) implies s.first.keys@[0][j] is Writing by {}
        assert(names_first()[key(0, 2)] == st(2));
    }
    match s.launch(&x, &y, 0, Ghost(px), Ghost(py), queue) {
        Ok(()) => {},
        Err(e) => return Err(e),
    }
    proof {
        assert(s.first.lens@ =~= seq![6u32, 0u32]);
        assert(s.second.lens@ =~= seq![6u32]);
        assert forall|i: int| 0 <= i < 6 implies #[trigger] s.first.holds_at(0, i, st(i)) by {
            assert(names_first()[key(0, i)] == st(i));
        }
        assert(names_first()[key(0, 5)] == st(5));
    }
    Ok(())
}

/// **Page 0 becomes a prefix that request slot 1 shares; it takes page 3 for its own steps.**
pub fn share_prefix_and_take_page(s: &mut HybridExample)
    requires
        after_two_launches(*old(s)),
    ensures
        after_sharing(*final(s)),
{
    let ghost was = s.first;
    let ghost o0 = s.owner@;
    s.first.share_prefix(0, 1, Tracked(s.owner.borrow_mut()));
    proof {
        lemma_other_kept(s.second, s.first.store_place(), o0, s.owner@);
    }
    let ghost mid = s.first;
    proof {
        assert forall|i: int| 0 <= i < 6 implies #[trigger] mid.holds_at(0, i, st(i)) by {
            assert(was.holds_at(0, i, st(i)));
            if i / 4 != 0 {
                assert(mid.lease(0, i / 4) == was.lease(0, i / 4));
            }
        }
        assert forall|i: int| 0 <= i < 4 implies #[trigger] mid.holds_at(1, i, st(i)) by {
            assert(was.holds_at(0, i, st(i)));
        }
        assert(mid.keys@[0][1] == was.keys@[0][1]);
    }
    let ghost o1 = s.owner@;
    s.first.take_free_page(1, 3, Tracked(s.owner.borrow_mut()));
    proof {
        lemma_other_kept(s.second, s.first.store_place(), o1, s.owner@);
    }
    proof {
        let now = s.first;
        assert forall|i: int| 0 <= i < 6 implies #[trigger] now.holds_at(0, i, st(i)) by {
            assert(mid.holds_at(0, i, st(i)));
            assert(now.lease(0, i / 4) == mid.lease(0, i / 4));
        }
        assert forall|i: int| 0 <= i < 4 implies #[trigger] now.holds_at(1, i, st(i)) by {
            assert(mid.holds_at(1, i, st(i)));
            assert(now.lease(1, i / 4) == mid.lease(1, i / 4));
        }
        assert(now.lists@[1] =~= seq![0u32, 3u32]);
        assert(now.lists@ =~= seq![seq![0u32, 1u32, 2u32], seq![0u32, 3u32]]);
        assert(now.lens@ =~= seq![6u32, 4u32]);
    }
}

/// **Launch 3: both request slots read page 0, each through its share, and each adds a token with
/// a proposed token in its own page.** Then the proposed token of request slot 1 is rejected.
pub fn both_read_the_prefix<Q: LaunchQueue>(s: &mut HybridExample, queue: &mut Q) -> (e: Result<
    (),
    SendError,
>)
    requires
        after_sharing(*old(s)),
    ensures
        e is Ok ==> after_launch_three(*final(s)),
{
    let (a, c) = (Grow { slot: 0, new: 2 }, Grow { slot: 1, new: 2 });
    let x = batch_of_two(a, c);
    let y = batch_of(a);
    assert(x@.no_duplicates());
    let ghost (px, py) = (
        paged_plan(args_for(2, 1), names_third()),
        recurrent_plan(args_for(2, 1), names_third()),
    );
    proof {
        assert(x@[0] == a && x@[1] == c && y@[0] == a);
        assert forall|i: int| 0 <= i < 6 implies #[trigger] s.first.holds_at(
            0,
            i,
            names_third()[key(0, i)],
        ) by {
            assert(names_third()[key(0, i)] == st(i));
        }
        assert forall|i: int| 0 <= i < 4 implies #[trigger] s.first.holds_at(
            1,
            i,
            names_third()[key(1, i)],
        ) by {
            assert(names_third()[key(1, i)] == st(i));
        }
        assert forall|j: int|
            0 <= j < 3 && #[trigger] s.first.touched(
                a,
                j,
            ) implies s.first.keys@[0][j] is Writing by {}
        assert forall|j: int|
            0 <= j < 2 && #[trigger] s.first.touched(
                c,
                j,
            ) implies s.first.keys@[1][j] is Writing by {}
        assert(names_third()[key(0, 5)] == st(5));
    }
    match s.launch(&x, &y, 0, Ghost(px), Ghost(py), queue) {
        Ok(()) => {},
        Err(e) => return Err(e),
    }
    proof {
        assert(x@[1].slot == 1 && x@[0].slot == 0);
        assert(s.first.len_of(x@[1].slot as int) == 6);
    }
    Ok(())
}

/// **The proposed token of request slot 1 is rejected**, and the device is seen to finish the
/// three launches.
pub fn reject_and_complete(s: &mut HybridExample)
    requires
        after_launch_three(*old(s)),
{
    // The proposed token of request slot 1 (its position 5, cell 1 of page 3) is rejected.
    let ghost o2 = s.owner@;
    s.first.reject_draft(1, Tracked(s.owner.borrow_mut()));
    proof {
        lemma_other_kept(s.second, s.first.store_place(), o2, s.owner@);
    }
    s.mark_complete(Ghost(3));
}

/// **The user**: the three phases, one after the other.
pub fn example_run<Q: LaunchQueue>(queue: &mut Q) -> (e: Result<(), SendError>) {
    let mut s = match launch_prompt(queue) {
        Ok(s) => s,
        Err(e) => return Err(e),
    };
    match next_steps_across_pages(&mut s, queue) {
        Ok(()) => {},
        Err(e) => return Err(e),
    }
    share_prefix_and_take_page(&mut s);
    match both_read_the_prefix(&mut s, queue) {
        Ok(()) => {},
        Err(e) => return Err(e),
    }
    reject_and_complete(&mut s);
    Ok(())
}

} // verus!
