//! **The paged store's own calls**, as its methods: a request slot
//! goes on after another's first page (a shared prefix: the page is frozen and each holds a share),
//! a request slot takes a page from the free list, and a verdict on a proposed step forgets it. The
//! engine is told none of them, and none can invent a value: each only moves leases.
use crate::paged::PagedCacheStore;
#[cfg(verus_keep_ghost)]
use crate::plan::{list_pages, paged_store, paged_units};
use coral_runtime_plugin::plugin::step_state::StepOwnership;
#[cfg(verus_keep_ghost)]
use crate::launch::call_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_state::{store_owns, CellSteps, StepStateBinding};
#[cfg(verus_keep_ghost)]
use crate::paged::leases_written_before;
#[cfg(verus_keep_ghost)]
use coral_slot_ownership::{LeaseKey, SlotRegion};
use vstd::prelude::*;

verus! {

/// `share_prefix` may be called on store `s`.
pub open spec fn share_prefix_ok(
    s: PagedCacheStore,
    owner: StepOwnership,
    from: usize,
    to: usize,
) -> bool {
    &&& from < s.lists@.len() && to < s.lists@.len() && from != to
    &&& s.lists@[from as int].len() > 0 && s.lists@[to as int].len() == 0
    &&& s.lens@[from as int] >= 4
}

/// What `share_prefix` did, from store `was` to store `now`.
pub open spec fn share_prefix_effect(
    was: PagedCacheStore,
    now: PagedCacheStore,
    from: usize,
    to: usize,
) -> bool {
    let (f, t) = (from as int, to as int);
    &&& now.lists@ == was.lists@.update(t, seq![was.lists@[f][0]])
    &&& now.lens@ == was.lens@.update(t, 4)
    &&& now.keys@[t].len() == 1 && now.keys@[t][0] is ReadShare && now.keys@[f][0] is ReadShare
    &&& now.lease(t, 0) == was.lease(f, 0) && now.lease(f, 0) == was.lease(f, 0)
    &&& forall|k: LeaseKey| #[trigger]
        was.leases@@.contains_key(k) && k is Free ==> now.leases@@.contains_key(k)
            && now.leases@@[k] == was.leases@@[k]
    &&& forall|q: int, i: int|
        0 <= q < was.lists@.len() && q != t && 0 <= i < was.lists@[q].len() && (q != f || i != 0)
            ==> #[trigger] now.keys@[q][i] == was.keys@[q][i] && now.lease(q, i) == was.lease(q, i)
}

/// `take_free_page` may be called on store `s`.
pub open spec fn take_free_page_ok(
    s: PagedCacheStore,
    owner: StepOwnership,
    row: usize,
    unit: u32,
) -> bool {
    let k = LeaseKey::Free(SlotRegion::device(paged_store(), unit as int));
    &&& row < s.lists@.len() && s.leases@@.contains_key(k)
    &&& s.lists@[row as int].len() < list_pages() && (unit as int) < paged_units()
    &&& s.leases@@[k].since() <= owner.completed()
}

/// What `take_free_page` did, from store `was` to store `now`.
pub open spec fn take_free_page_effect(
    was: PagedCacheStore,
    now: PagedCacheStore,
    row: usize,
    unit: u32,
) -> bool {
    let (q, g) = (row as int, SlotRegion::device(paged_store(), unit as int));
    &&& now.lists@ == was.lists@.update(q, was.lists@[q].push(unit))
    &&& now.lens@ == was.lens@
    &&& now.keys@ == was.keys@.update(q, was.keys@[q].push(LeaseKey::Writing(g)))
    &&& now.lease(q, was.lists@[q].len() as int).value() == CellSteps::empty()
    &&& forall|r: int, i: int|
        0 <= r < was.lists@.len() && 0 <= i < was.lists@[r].len() ==> #[trigger] now.lease(r, i)
            == was.lease(r, i)
}

/// `reject_draft` may be called on store `s`.
pub open spec fn reject_draft_ok(s: PagedCacheStore, owner: StepOwnership, row: usize) -> bool {
    let q = row as int;
    &&& row < s.lists@.len() && s.lens@[q] > 0
    &&& last_page(s, q) < s.lists@[q].len()
    &&& s.keys@[q][last_page(s, q)] is Writing
}

/// What `reject_draft` did, from store `was` to store `now`.
pub open spec fn reject_draft_effect(
    was: PagedCacheStore,
    now: PagedCacheStore,
    row: usize,
) -> bool {
    let (q, p) = (row as int, last_page(was, row as int));
    &&& now.lists@ == was.lists@ && now.keys@ == was.keys@
    &&& now.lens@ == was.lens@.update(q, (was.lens@[q] - 1) as u32)
    &&& now.lease(q, p).value() == was.lease(q, p).value().remove((was.lens@[q] - 1) % 4)
    &&& forall|r: int, i: int|
        0 <= r < was.lists@.len() && 0 <= i < was.lists@[r].len() && (r != q || i != p)
            ==> #[trigger] now.lease(r, i) == was.lease(r, i)
}

impl PagedCacheStore {
    /// Request slot `to`, which lists no page, goes on after the first page of request slot `from`:
    /// a prefix that the two share. The page is frozen, and each request slot holds a share of it.
    #[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the list is built by push")]
    pub fn share_prefix(
        &mut self,
        from: usize,
        to: usize,
        Tracked(owner): Tracked<&mut StepOwnership>,
    )
        requires
            old(owner).inv() && old(self).inv(*old(owner)) && share_prefix_ok(
                *old(self),
                *old(owner),
                from,
                to,
            ),
        ensures
            call_kept(old(self).store_place(), *old(owner), *final(owner)),
            final(self).inv(*final(owner)),
            share_prefix_effect(*old(self), *final(self), from, to),
    {
        let ghost was = *self;
        let ghost (f, t) = (from as int, to as int);
        let ghost mut nid_g: nat = 0;
        let ghost mut mid_g: PagedCacheStore = was;
        proof {
            assert(was.page_right(f, 0));
            assert(was.keys@[f].len() == was.lists@[f].len());
            let k = was.keys@[f][0];
            if k is Writing {
                let id = owner.freeze(self.leases.borrow_mut(), k->Writing_0);
                self.keys@ = self.keys@.update(f, self.keys@[f].update(0, LeaseKey::ReadShare(id)));
            }
            let mid = *self;
            let id0 = self.keys@[f][0]->ReadShare_0;
            assert(self.keys@[f][0] == LeaseKey::ReadShare(id0));
            let nid = owner.add_share(self.leases.borrow_mut(), id0);
            self.keys@ = self.keys@.update(t, seq![LeaseKey::ReadShare(nid)]);
            lemma_share_kept(was, mid, f);
            nid_g = nid;
            mid_g = mid;
        }
        let p = *self.lists.get(from, 0).unwrap();
        let mut l: Vec<u32> = Vec::new();
        l.push(p);
        self.lists.put_list(to, l);
        self.lens.set(to, 4);
        proof {
            lemma_shared_prefix(was, mid_g, *self, f, t, nid_g);
            let l1 = old(owner).launched() + 1;
            let mk = mid_g.keys@[f][0];
            lemma_page_owned(was.page_num(f, 0));
            assert(was.page_right(f, 0) && mid_g.page_right(f, 0));
            assert forall|k: LeaseKey| #[trigger]
                mid_g.leases@@.contains_key(k) && !(
                k is Free) implies mid_g.leases@@[k].written_at() < l1 && (k is Writing
                ==> mid_g.leases@@[k].lent_at() < l1) by {
                if !was.leases@@.contains_key(k) {
                    assert(was.leases@@.contains_key(was.keys@[f][0]));
                }
            }
            assert(leases_written_before(self.leases@@, (old(owner).launched() + 1) as nat)) by {
                assert(mid_g.leases@@.contains_key(mk));
            }
            assert forall|h: SlotRegion|
                !store_owns(self.store_place(), h) implies owner.share_count(h) == old(
                owner,
            ).share_count(h) by {
                assert(h != was.page(f, 0));
            }
        }
        proof {
            assert(owner.log().take(old(owner).log().len() as int) =~= old(owner).log());
        }
    }

    /// The request slot of list `row` takes page number `unit` from the free list: its `Free`
    /// lease, whose last use completed, becomes the page's `Writing` lease, holding nothing.
    pub fn take_free_page(
        &mut self,
        row: usize,
        unit: u32,
        Tracked(owner): Tracked<&mut StepOwnership>,
    )
        requires
            old(owner).inv() && old(self).inv(*old(owner)) && take_free_page_ok(
                *old(self),
                *old(owner),
                row,
                unit,
            ),
        ensures
            call_kept(old(self).store_place(), *old(owner), *final(owner)),
            final(self).inv(*final(owner)),
            take_free_page_effect(*old(self), *final(self), row, unit),
    {
        let ghost was = *self;
        let ghost (q, g) = (row as int, SlotRegion::device(paged_store(), unit as int));
        proof {
            owner.acquire(self.leases.borrow_mut(), g);
            self.keys@ = was.keys@.update(q, was.keys@[q].push(LeaseKey::Writing(g)));
        }
        let pushed = self.lists.push(row, unit);
        assert(pushed is Ok);
        proof {
            lemma_took_page(was, *self, q, g);
            assert(leases_written_before(self.leases@@, (old(owner).launched() + 1) as nat));
        }
        proof {
            assert(owner.log().take(old(owner).log().len() as int) =~= old(owner).log());
        }
    }

    /// **The verdict on a proposed step**: it was rejected, so the request slot of list `row`
    /// forgets its last position, whose page it is writing. It cannot invent a value in its place.
    pub fn reject_draft(&mut self, row: usize, Tracked(owner): Tracked<&mut StepOwnership>)
        requires
            old(owner).inv() && old(self).inv(*old(owner)) && reject_draft_ok(
                *old(self),
                *old(owner),
                row,
            ),
        ensures
            call_kept(old(self).store_place(), *old(owner), *final(owner)),
            final(self).inv(*final(owner)),
            reject_draft_effect(*old(self), *final(self), row),
    {
        let ghost was = *self;
        let l = self.lens[row];
        self.lens.set(row, l - 1);
        proof {
            let (q, p) = (row as int, last_page(was, row as int));
            assert(was.page_right(q, p));
            assert(was.keys@[q].len() == was.lists@[q].len());
            let g = was.keys@[q][p]->Writing_0;
            let v = was.lease(q, p).value();
            let kept = v.remove((was.lens@[q] - 1) % 4);
            assert(kept <= v);
            owner.forget(self.leases.borrow_mut(), g, kept);
            assert forall|r: int, i: int|
                0 <= r < self.lists@.len() && 0 <= i
                    < self.lists@[r].len() implies #[trigger] self.page_right(r, i) && ((r != q || i
                != p) ==> self.lease(r, i) == was.lease(r, i)) by {
                assert(was.page_right(r, i));
                assert(was.keys@[r].len() == was.lists@[r].len());
                if r != q || i != p {
                    assert(was.keys@[r][i] != was.keys@[q][p]);
                }
            }
        }
        proof {
            let (q, p) = (row as int, last_page(was, row as int));
            let g = was.keys@[q][p]->Writing_0;
            assert(leases_written_before(self.leases@@, (old(owner).launched() + 1) as nat)) by {
                assert(was.leases@@.contains_key(LeaseKey::Writing(g)));
            }
        }
        proof {
            assert(owner.log().take(old(owner).log().len() as int) =~= old(owner).log());
        }
    }
}

/// After `freeze` (if the first page was being written), the pages of `mid` are as `was`'s, with
/// the first page of `f` held by a share of the same lease.
proof fn lemma_share_kept(was: PagedCacheStore, mid: PagedCacheStore, f: int)
    requires
        was.shape() && 0 <= f < was.lists@.len() && was.lists@[f].len() > 0,
        forall|q: int, i: int|
            0 <= q < was.lists@.len() && 0 <= i < was.lists@[q].len() ==> #[trigger] was.page_right(
                q,
                i,
            ),
        mid.lists@ == was.lists@ && mid.lens@ == was.lens@ && mid.leases@.owner()
            == was.leases@.owner(),
        mid.keys@[f][0] is ReadShare,
        // either nothing changed, or freeze moved the first page's lease under a new share name
        mid.keys@ == was.keys@ && mid.leases@@ == was.leases@@ || (was.keys@[f][0] is Writing
            && mid.keys@ == was.keys@.update(f, was.keys@[f].update(0, mid.keys@[f][0]))
            && !was.leases@@.contains_key(mid.keys@[f][0]) && mid.leases@@ == was.leases@@.remove(
            was.keys@[f][0],
        ).insert(mid.keys@[f][0], was.leases@@[was.keys@[f][0]])),
    ensures
        mid.shape(),
        forall|q: int, i: int|
            0 <= q < mid.lists@.len() && 0 <= i < mid.lists@[q].len() ==> #[trigger] mid.page_right(
                q,
                i,
            ) && mid.lease(q, i) == was.lease(q, i),
        forall|q: int, i: int|
            0 <= q < was.lists@.len() && 0 <= i < was.lists@[q].len() && (q != f || i != 0)
                ==> #[trigger] mid.keys@[q][i] == was.keys@[q][i],
        forall|k: LeaseKey| #[trigger]
            was.leases@@.contains_key(k) && k is Free ==> mid.leases@@.contains_key(k)
                && mid.leases@@[k] == was.leases@@[k],
{
    assert forall|q: int| 0 <= q < mid.lists@.len() implies (#[trigger] mid.keys@[q]).len()
        == mid.lists@[q].len() by {
        assert(was.keys@[q].len() == was.lists@[q].len());
    }
    assert forall|q: int, i: int|
        0 <= q < mid.lists@.len() && 0 <= i < mid.lists@[q].len() implies #[trigger] mid.page_right(
        q,
        i,
    ) && mid.lease(q, i) == was.lease(q, i) by {
        assert(was.page_right(q, i));
        assert(was.keys@[q].len() == was.lists@[q].len());
        if q != f || i != 0 {
            assert(was.keys@[q][i] != was.keys@[f][0]);
            assert(was.page_right(f, 0));
            assert(mid.keys@[q][i] == was.keys@[q][i]);
            assert(was.leases@@.contains_key(was.keys@[q][i]));
        }
    }
    assert forall|q: int, i: int, r: int, j: int|
        0 <= q < mid.lists@.len() && 0 <= i < mid.lists@[q].len() && 0 <= r < mid.lists@.len() && 0
            <= j < mid.lists@[r].len() && (q != r || i != j) implies #[trigger] mid.keys@[q][i]
        != #[trigger] mid.keys@[r][j] by {
        assert(was.page_right(q, i));
        assert(was.page_right(r, j));
        assert(was.keys@[q].len() == was.lists@[q].len());
        assert(was.keys@[r].len() == was.lists@[r].len());
    }
}

/// The pages of `now` are right after request slot `t` took share `nid` of request slot `f`'s
/// first page.
proof fn lemma_shared_prefix(
    was: PagedCacheStore,
    mid: PagedCacheStore,
    now: PagedCacheStore,
    f: int,
    t: int,
    nid: nat,
)
    requires
        was.shape() && 0 <= f < was.lists@.len() && 0 <= t < was.lists@.len() && f != t,
        f <= usize::MAX && t <= usize::MAX,
        was.lists@[f].len() > 0 && was.lists@[t].len() == 0,
        mid.shape() && mid.lists@ == was.lists@,
        forall|q: int, i: int|
            0 <= q < mid.lists@.len() && 0 <= i < mid.lists@[q].len() ==> #[trigger] mid.page_right(
                q,
                i,
            ) && mid.lease(q, i) == was.lease(q, i),
        forall|q: int, i: int|
            0 <= q < was.lists@.len() && 0 <= i < was.lists@[q].len() && (q != f || i != 0)
                ==> #[trigger] mid.keys@[q][i] == was.keys@[q][i],
        mid.keys@[f][0] is ReadShare,
        forall|k: LeaseKey| #[trigger]
            was.leases@@.contains_key(k) && k is Free ==> mid.leases@@.contains_key(k)
                && mid.leases@@[k] == was.leases@@[k],
        !mid.leases@@.contains_key(LeaseKey::ReadShare(nid)),
        now.leases@.owner() == mid.leases@.owner(),
        now.leases@@ == mid.leases@@.insert(
            LeaseKey::ReadShare(nid),
            mid.leases@@[mid.keys@[f][0]],
        ),
        now.lists@ == was.lists@.update(t, seq![was.lists@[f][0]]),
        now.lens@ == was.lens@.update(t, 4) && mid.lens@ == was.lens@,
        now.keys@ == mid.keys@.update(t, seq![LeaseKey::ReadShare(nid)]),
    ensures
        now.right(),
        share_prefix_effect(was, now, f as usize, t as usize),
{
    let k = LeaseKey::ReadShare(nid);
    assert(mid.page_right(f, 0));
    assert(mid.keys@[t].len() == 0);
    // The new share's name is not listed: every listed name is a lease of `mid`.
    assert forall|q: int, i: int|
        0 <= q < mid.lists@.len() && 0 <= i < mid.lists@[q].len() implies #[trigger] mid.keys@[q][i]
        != k by {
        assert(mid.page_right(q, i));
    }
    assert forall|q: int| 0 <= q < now.lists@.len() implies (#[trigger] now.keys@[q]).len()
        == now.lists@[q].len() by {
        assert(mid.keys@[q].len() == mid.lists@[q].len());
    }
    assert forall|q: int, i: int|
        0 <= q < now.lists@.len() && 0 <= i < now.lists@[q].len() implies #[trigger] now.page_right(
        q,
        i,
    ) && (q != t ==> now.lease(q, i) == mid.lease(q, i)) by {
        if q == t {
            assert(now.page(t, 0) == mid.page(f, 0));
        } else {
            assert(mid.page_right(q, i));
            assert(mid.keys@[q][i] != k);
        }
    }
    assert forall|a: int, i: int, b: int, j: int|
        0 <= a < now.lists@.len() && 0 <= i < now.lists@[a].len() && 0 <= b < now.lists@.len() && 0
            <= j < now.lists@[b].len() && (a != b || i != j) implies #[trigger] now.keys@[a][i]
        != #[trigger] now.keys@[b][j] by {
        assert(mid.keys@[a].len() == mid.lists@[a].len());
        assert(mid.keys@[b].len() == mid.lists@[b].len());
    }
    assert(now.shape());
    assert(now.keys@[f][0] == mid.keys@[f][0]);
    assert forall|k: LeaseKey| #[trigger]
        was.leases@@.contains_key(k) && k is Free implies now.leases@@.contains_key(k)
        && now.leases@@[k] == was.leases@@[k] by {
        assert(mid.leases@@.contains_key(k));
    }
    assert(now.lease(f, 0) == was.lease(f, 0));
    assert(now.lease(t, 0) == was.lease(f, 0));
    assert forall|q: int, i: int|
        0 <= q < was.lists@.len() && q != t && 0 <= i < was.lists@[q].len() && (q != f || i
            != 0) implies #[trigger] now.keys@[q][i] == was.keys@[q][i] && now.lease(q, i)
        == was.lease(q, i) by {
        assert(now.page_right(q, i));
        assert(mid.page_right(q, i));
        assert(mid.keys@[q][i] == was.keys@[q][i]);
        assert(now.keys@[q] == mid.keys@[q]);
    }
}

/// The pages of `now` are right after request slot `q` took page `g` from the free list.
proof fn lemma_took_page(was: PagedCacheStore, now: PagedCacheStore, q: int, g: SlotRegion)
    requires
        was.shape() && 0 <= q < was.lists@.len(),
        forall|r: int, i: int|
            0 <= r < was.lists@.len() && 0 <= i < was.lists@[r].len() ==> #[trigger] was.page_right(
                r,
                i,
            ),
        was.leases@@.contains_key(LeaseKey::Free(g)),
        now.leases@.owner() == was.leases@.owner(),
        now.leases@@ == was.leases@@.remove(LeaseKey::Free(g)).insert(
            LeaseKey::Writing(g),
            now.leases@@[LeaseKey::Writing(g)],
        ),
        now.leases@@[LeaseKey::Writing(g)].region() == g,
        exists|u: u32|
            g == SlotRegion::device(paged_store(), u as int) && (u as int) < paged_units()
                && now.lists@ == was.lists@.update(q, was.lists@[q].push(u)),
        was.lists@[q].len() < list_pages() && now.lens@ == was.lens@,
        now.keys@ == was.keys@.update(q, was.keys@[q].push(LeaseKey::Writing(g))),
    ensures
        now.shape(),
        forall|r: int, i: int|
            0 <= r < now.lists@.len() && 0 <= i < now.lists@[r].len() ==> #[trigger] now.page_right(
                r,
                i,
            ),
        forall|r: int, i: int|
            0 <= r < was.lists@.len() && 0 <= i < was.lists@[r].len() ==> #[trigger] now.lease(r, i)
                == was.lease(r, i),
{
    let u = choose|u: u32|
        g == SlotRegion::device(paged_store(), u as int) && (u as int) < paged_units() && now.lists@
            == was.lists@.update(q, was.lists@[q].push(u));
    let n = was.lists@[q].len() as int;
    // No listed page is `g`: its `Free` lease was in the free list.
    assert forall|r: int, i: int|
        0 <= r < was.lists@.len() && 0 <= i < was.lists@[r].len() implies was.page(r, i) != g
        && #[trigger] was.keys@[r][i] != LeaseKey::Writing(g) by {
        assert(was.page_right(r, i));
    }
    assert forall|r: int| 0 <= r < now.lists@.len() implies (#[trigger] now.keys@[r]).len()
        == now.lists@[r].len() by {
        assert(was.keys@[r].len() == was.lists@[r].len());
    }
    assert forall|r: int, i: int|
        0 <= r < was.lists@.len() && 0 <= i < was.lists@[r].len() implies #[trigger] now.lease(r, i)
        == was.lease(r, i) by {
        assert(was.page_right(r, i));
        assert(was.keys@[r].len() == was.lists@[r].len());
        assert(now.keys@[r][i] == was.keys@[r][i]);
        assert(was.keys@[r][i] != LeaseKey::Writing(g));
    }
    assert forall|r: int, i: int|
        0 <= r < now.lists@.len() && 0 <= i < now.lists@[r].len() implies #[trigger] now.page_right(
        r,
        i,
    ) by {
        assert(was.keys@[r].len() == was.lists@[r].len());
        if r == q && i == n {
            assert(now.page(r, i) == g);
        } else {
            assert(was.page_right(r, i));
            assert(now.keys@[r][i] == was.keys@[r][i]);
            assert(now.page(r, i) == was.page(r, i));
            assert(was.page(r, i) != g);
        }
    }
    assert forall|a: int, i: int, b: int, j: int|
        0 <= a < now.lists@.len() && 0 <= i < now.lists@[a].len() && 0 <= b < now.lists@.len() && 0
            <= j < now.lists@[b].len() && (a != b || i != j) implies #[trigger] now.keys@[a][i]
        != #[trigger] now.keys@[b][j] by {
        assert(was.keys@[a].len() == was.lists@[a].len());
        assert(was.keys@[b].len() == was.lists@[b].len());
    }
}

/// The page of the last position of request slot `q`, by its place in the list.
pub open spec fn last_page(s: PagedCacheStore, q: int) -> int {
    (s.lens@[q] - 1) / 4
}

/// A page is a region of the paged store.
proof fn lemma_page_owned(u: int)
    ensures
        store_owns((false, paged_store()), SlotRegion::device(paged_store(), u)),
{
    reveal(store_owns);
    let place = (false, paged_store());
    let g = SlotRegion::device(paged_store(), u);
    assert(g == if place.0 {
        SlotRegion::host(place.1, u)
    } else {
        SlotRegion::device(place.1, u)
    });
}

} // verus!
