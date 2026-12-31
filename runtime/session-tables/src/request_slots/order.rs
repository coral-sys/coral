//! **Which batch index a request slot has.** The indices are `0..live`, without a hole: a plan is
//! chosen by how many requests it has room for, and batch index `p` of the record is row `p` of the
//! GPU's page table. A new request gets the next index. When one leaves, the last batched request
//! moves into the hole and no other moves. The request slot itself never moves.
use vstd::prelude::*;

verus! {

/// What the order reads of a request slot: whether somebody has it, and which row.
// verus-lint: allow(no-new-open-spec): the request slots' own list says it of each of its entries
pub ghost struct RequestSlotPlacement {
    /// Somebody has it.
    pub live: bool,
    /// The row of the record.
    pub place: int,
}

/// **Rows and request slots name each other**, and the free list has each request slot that nobody
/// has at most once.
#[verifier::opaque]
pub open spec fn placed(
    request_slots: Seq<RequestSlotPlacement>,
    order: Seq<u16>,
    free: Seq<u16>,
) -> bool {
    &&& forall|p: int|
        0 <= p < order.len() ==> (#[trigger] order[p]) < request_slots.len()
            && request_slots[order[p] as int].live && request_slots[order[p] as int].place == p
    &&& forall|s: int|
        0 <= s < request_slots.len() && (#[trigger] request_slots[s]).live ==> 0
            <= request_slots[s].place < order.len() && order[request_slots[s].place] == s
    &&& forall|i: int|
        0 <= i < free.len() ==> (#[trigger] free[i]) < request_slots.len()
            && !request_slots[free[i] as int].live
    &&& free.no_duplicates()
}

/// What it says of one live request slot and of one row.
pub proof fn lemma_placed(request_slots: Seq<RequestSlotPlacement>, order: Seq<u16>, free: Seq<u16>)
    requires
        placed(request_slots, order, free),
    ensures
        forall|p: int|
            0 <= p < order.len() ==> (#[trigger] order[p]) < request_slots.len()
                && request_slots[order[p] as int].live && request_slots[order[p] as int].place == p,
        forall|s: int|
            0 <= s < request_slots.len() && (#[trigger] request_slots[s]).live ==> 0
                <= request_slots[s].place < order.len() && order[request_slots[s].place] == s,
{
    reveal(placed);
}

/// Two rows are two request slots.
pub proof fn lemma_two_rows(
    request_slots: Seq<RequestSlotPlacement>,
    order: Seq<u16>,
    free: Seq<u16>,
    p: int,
    q: int,
)
    requires
        placed(request_slots, order, free),
        0 <= p < order.len() && 0 <= q < order.len() && p != q,
    ensures
        order[p] != order[q],
{
    reveal(placed);
}

/// No more rows than request slots, and while a request slot is free, fewer.
pub proof fn lemma_fewer_rows(
    request_slots: Seq<RequestSlotPlacement>,
    order: Seq<u16>,
    free: Seq<u16>,
)
    requires
        placed(request_slots, order, free),
    ensures
        order.len() <= request_slots.len() && free.len() <= request_slots.len(),
        free.len() > 0 ==> order.len() < request_slots.len(),
{
    reveal(placed);
    let rows = order.map_values(|s: u16| s as int);
    assert(rows.no_duplicates()) by {
        assert forall|p: int, q: int|
            0 <= p < rows.len() && 0 <= q < rows.len() && p != q implies rows[p] != rows[q] by {
            assert(request_slots[order[p] as int].place == p && request_slots[order[q] as int].place
                == q);
        }
    }
    rows.unique_seq_to_set();
    vstd::set_lib::lemma_int_range(0, request_slots.len() as int);
    let live = rows.to_set();
    let some = if free.len() > 0 {
        vstd::set_lib::set_int_range(0, request_slots.len() as int).remove(free[0] as int)
    } else {
        vstd::set_lib::set_int_range(0, request_slots.len() as int)
    };
    assert(live.subset_of(some)) by {
        assert forall|x: int| live.contains(x) implies some.contains(x) by {
            let p = rows.index_of(x);
            assert(order[p] == x && request_slots[x].live);
            if free.len() > 0 {
                assert(!request_slots[free[0] as int].live);
            }
        }
    }
    vstd::set_lib::lemma_len_subset(live, some);
    let f = free.map_values(|s: u16| s as int);
    assert(f.no_duplicates());
    f.unique_seq_to_set();
    assert(f.to_set().subset_of(vstd::set_lib::set_int_range(0, request_slots.len() as int))) by {
        assert forall|x: int| f.to_set().contains(x) implies vstd::set_lib::set_int_range(
            0,
            request_slots.len() as int,
        ).contains(x) by {
            let i = f.index_of(x);
            assert(free[i] == x);
        }
    }
    vstd::set_lib::lemma_len_subset(
        f.to_set(),
        vstd::set_lib::set_int_range(0, request_slots.len() as int),
    );
}

/// Nobody has a request slot yet.
pub proof fn lemma_none(request_slots: Seq<RequestSlotPlacement>, free: Seq<u16>)
    requires
        forall|s: int| 0 <= s < request_slots.len() ==> !(#[trigger] request_slots[s]).live,
        forall|i: int| 0 <= i < free.len() ==> (#[trigger] free[i]) < request_slots.len(),
        free.no_duplicates(),
    ensures
        placed(request_slots, Seq::empty(), free),
{
    reveal(placed);
}

/// **A request comes**: the last request slot of the free list gets the next row, and the others
/// keep theirs.
pub proof fn lemma_comes(request_slots: Seq<RequestSlotPlacement>, order: Seq<u16>, free: Seq<u16>)
    requires
        placed(request_slots, order, free),
        free.len() > 0,
    ensures
        free.last() < request_slots.len() && !request_slots[free.last() as int].live,
        placed(
            request_slots.update(
                free.last() as int,
                RequestSlotPlacement { live: true, place: order.len() as int },
            ),
            order.push(free.last()),
            free.drop_last(),
        ),
{
    reveal(placed);
    let s = free.last() as int;
    let (a, o, f) = (
        request_slots.update(s, RequestSlotPlacement { live: true, place: order.len() as int }),
        order.push(free.last()),
        free.drop_last(),
    );
    assert(free[free.len() - 1] == s);
    assert forall|p: int| 0 <= p < o.len() implies (#[trigger] o[p]) < a.len()
        && a[o[p] as int].live && a[o[p] as int].place == p by {
        if p < order.len() {
            assert(o[p] == order[p]);
        }
    }
    assert forall|i: int| 0 <= i < f.len() implies (#[trigger] f[i]) < a.len()
        && !a[f[i] as int].live by {
        assert(f[i] == free[i] && free[i] != free[free.len() - 1]);
    }
    assert forall|x: int| 0 <= x < a.len() && (#[trigger] a[x]).live implies 0 <= a[x].place
        < o.len() && o[a[x].place] == x by {
        if x != s {
            assert(a[x] == request_slots[x]);
        }
    }
}

/// The rows when row `gone` has left: the last one is in its place.
// verus-lint: allow(no-new-open-spec): what `swap_remove` leaves
pub open spec fn closed_up(order: Seq<u16>, gone: int) -> Seq<u16> {
    order.update(gone, order.last()).drop_last()
}

/// The request slots then: `s` is nobody's, and whoever had the last row has row `gone`.
// verus-lint: allow(no-new-open-spec): the two request slots that change
pub open spec fn request_slots_closed_up(
    request_slots: Seq<RequestSlotPlacement>,
    order: Seq<u16>,
    s: int,
) -> Seq<RequestSlotPlacement> {
    let moved = order.last() as int;
    request_slots.update(
        moved,
        RequestSlotPlacement { live: true, place: request_slots[s].place },
    ).update(s, RequestSlotPlacement { live: false, place: request_slots[s].place })
}

/// **A request leaves the record**: the last row moves into its hole, and the others keep theirs.
/// Its request slot is nobody's row, and not free yet: its last record may still run.
pub proof fn lemma_leaves(
    request_slots: Seq<RequestSlotPlacement>,
    order: Seq<u16>,
    free: Seq<u16>,
    s: u16,
)
    requires
        placed(request_slots, order, free),
        s < request_slots.len() && request_slots[s as int].live,
    ensures
        0 <= request_slots[s as int].place < order.len(),
        placed(
            request_slots_closed_up(request_slots, order, s as int),
            closed_up(order, request_slots[s as int].place),
            free,
        ),
        !free.contains(s),
{
    reveal(placed);
    let gone = request_slots[s as int].place;
    let (a, o) = (request_slots_closed_up(request_slots, order, s as int), closed_up(order, gone));
    let last = order.len() - 1;
    let moved = order.last() as int;
    assert(order[last] == moved && request_slots[moved].place == last && order[gone] == s);
    assert forall|p: int| 0 <= p < o.len() implies (#[trigger] o[p]) < a.len()
        && a[o[p] as int].live && a[o[p] as int].place == p by {
        if p == gone {
            assert(o[p] == moved && moved != s);
        } else {
            assert(o[p] == order[p]);
            assert(request_slots[order[p] as int].place == p);
        }
    }
    assert forall|x: int| 0 <= x < a.len() && (#[trigger] a[x]).live implies 0 <= a[x].place
        < o.len() && o[a[x].place] == x by {
        assert(x != s);
        if x == moved {
            assert(a[x].place == gone);
        } else {
            assert(a[x] == request_slots[x]);
            assert(order[request_slots[x].place] == x);
        }
    }
    assert forall|i: int| 0 <= i < free.len() implies (#[trigger] free[i]) < a.len()
        && !a[free[i] as int].live by {
        assert(!request_slots[free[i] as int].live && free[i] != moved);
    }
}

/// The rows when rows `p` and `q` have changed places.
// verus-lint: allow(no-new-open-spec): what `swap` leaves
pub open spec fn swapped(order: Seq<u16>, p: int, q: int) -> Seq<u16> {
    order.update(p, order[q]).update(q, order[p])
}

/// The request slots then: each of the two has the other's row.
// verus-lint: allow(no-new-open-spec): the two request slots that change
pub open spec fn request_slots_swapped(
    request_slots: Seq<RequestSlotPlacement>,
    order: Seq<u16>,
    p: int,
    q: int,
) -> Seq<RequestSlotPlacement> {
    request_slots.update(order[p] as int, RequestSlotPlacement { live: true, place: q }).update(
        order[q] as int,
        RequestSlotPlacement { live: true, place: p },
    )
}

/// **Two rows change places**, as when a record leaves some rows out and wants those that it takes
/// to stand first. The others keep theirs.
pub proof fn lemma_swapped(
    request_slots: Seq<RequestSlotPlacement>,
    order: Seq<u16>,
    free: Seq<u16>,
    p: int,
    q: int,
)
    requires
        placed(request_slots, order, free),
        0 <= p < order.len() && 0 <= q < order.len(),
    ensures
        placed(request_slots_swapped(request_slots, order, p, q), swapped(order, p, q), free),
{
    reveal(placed);
    let (a, o) = (request_slots_swapped(request_slots, order, p, q), swapped(order, p, q));
    let (s, t) = (order[p] as int, order[q] as int);
    assert(request_slots[s].place == p && request_slots[t].place == q);
    assert forall|x: int| 0 <= x < o.len() implies (#[trigger] o[x]) < a.len()
        && a[o[x] as int].live && a[o[x] as int].place == x by {
        assert(request_slots[order[x] as int].place == x);
    }
    assert forall|x: int| 0 <= x < a.len() && (#[trigger] a[x]).live implies 0 <= a[x].place
        < o.len() && o[a[x].place] == x by {
        if x != s && x != t {
            assert(a[x] == request_slots[x]);
            assert(order[request_slots[x].place] == x);
        }
    }
    assert forall|i: int| 0 <= i < free.len() implies (#[trigger] free[i]) < a.len()
        && !a[free[i] as int].live by {
        assert(!request_slots[free[i] as int].live && free[i] != s && free[i] != t);
    }
}

/// **A request slot is free**: nobody has it, and nothing of its last request runs any more.
pub proof fn lemma_freed(
    request_slots: Seq<RequestSlotPlacement>,
    order: Seq<u16>,
    free: Seq<u16>,
    s: u16,
)
    requires
        placed(request_slots, order, free),
        s < request_slots.len() && !request_slots[s as int].live && !free.contains(s),
    ensures
        placed(request_slots, order, free.push(s)),
{
    reveal(placed);
    let f = free.push(s);
    assert forall|i: int| 0 <= i < f.len() implies (#[trigger] f[i]) < request_slots.len()
        && !request_slots[f[i] as int].live by {
        if i < free.len() {
            assert(f[i] == free[i]);
        }
    }
    assert forall|i: int, j: int| 0 <= i < f.len() && 0 <= j < f.len() && i != j implies f[i]
        != f[j] by {
        if i < free.len() && j < free.len() {
            assert(free[i] != free[j]);
        }
    }
}

} // verus!
