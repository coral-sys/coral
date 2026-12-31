//! **A captured plan's list, each GPU's launches together.** On two GPUs `events_of` lists each
//! launch event once for each GPU, so the two GPUs' entries alternate. A captured run is submitted
//! as one replay, so its events must be a stretch of the list. `by_gpu` moves launches past
//! launches of another GPU, and nothing else. Every other entry keeps its index, so what a fill
//! feeds, what an upload is fed by and what a read waits for keep their numbers. The list is still
//! the plan's (`events_match`), with each GPU's own order unchanged.
//!
//! The plan's own list is kept beside this one. A record that replays every run is submitted in
//! this order. A record that launches call by call keeps the plan's own: in this order one GPU's
//! collectives would all be queued before the other GPU's first, and nobody has shown that to be
//! safe with the vendor's library.
use super::*;

verus! {

/// Entry `e` is a launch on a device.
pub closed spec fn device_launch(e: PlanEvent) -> bool {
    e.owner is Device && e.doing is Launch
}

/// Whether two neighbours change places: they are launches on two GPUs, the higher GPU first.
fn out_of_place(a: &PlanEvent, b: &PlanEvent) -> (r: bool)
    ensures
        r ==> device_launch(*a) && device_launch(*b) && owner_device_id(a.owner) != owner_device_id(
            b.owner,
        ),
{
    match (a.owner, b.owner) {
        (PlanOwner::Device(x), PlanOwner::Device(y)) => {
            matches!(a.doing, Doing::Launch { .. }) && matches!(b.doing, Doing::Launch { .. }) && x
                > y
        },
        _ => false,
    }
}

/// `b` is `a` with entries `k` and `k + 1` in each other's place.
spec fn swapped(a: Seq<PlanEvent>, b: Seq<PlanEvent>, k: int) -> bool {
    &&& 0 <= k && k + 1 < a.len()
    &&& b == a.update(k, a[k + 1]).update(k + 1, a[k])
}

/// The list is right, whatever moved: it has the plan's events, its fills and uploads are paired,
/// and all fills are on one host.
spec fn list_right(d: DeploymentData, q: int, xs: Seq<PlanRead>, out: Seq<PlanEvent>) -> bool {
    events_match(d, q, xs, out) && pairs_ok(out) && one_fill_owner(out)
}

/// Where the entry at index `i` was before the swap.
spec fn was(k: int, i: int) -> int {
    if i == k {
        k + 1
    } else if i == k + 1 {
        k
    } else {
        i
    }
}

/// Two launches of two GPUs that change places keep the order on every device and host.
proof fn lemma_swap_ordered(a: Seq<PlanEvent>, b: Seq<PlanEvent>, k: int)
    requires
        swapped(a, b, k),
        entries_ordered(a),
        device_launch(a[k]) && device_launch(a[k + 1]) && owner_device_id(a[k].owner)
            != owner_device_id(a[k + 1].owner),
    ensures
        entries_ordered(b),
{
    assert forall|k1: int, k2: int|
        #![trigger b[k1], b[k2]]
        0 <= k1 < k2 < b.len() implies may_precede(b[k1], b[k2]) by {
        let (i1, i2) = (was(k, k1), was(k, k2));
        assert(b[k1] == a[i1] && b[k2] == a[i2]);
        if k1 == k && k2 == k + 1 {
        } else {
            assert(i1 < i2);
            assert(may_precede(a[i1], a[i2]));
        }
    }
}

/// Two launches that change places keep every launch covered.
proof fn lemma_swap_covers(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    a: Seq<PlanEvent>,
    b: Seq<PlanEvent>,
    k: int,
    u: int,
)
    requires
        swapped(a, b, k),
        covers_upto(d, q, xs, a, u, 0),
    ensures
        covers_upto(d, q, xs, b, u, 0),
{
    assert forall|u2: int, j2: int, l: int|
        #![trigger event_data(d, q, u2, j2).launches@[l]]
        0 <= u2 < d.plans@[q].units@.len() && (u2 < u || (u2 == u && j2 < 0)) && !read_unit(xs, u2)
            && 0 <= j2 < unit_events(d, q, u2) && 0 <= l < event_data(
            d,
            q,
            u2,
            j2,
        ).launches@.len() implies covered(
        b,
        u2,
        j2,
        event_data(d, q, u2, j2).launches@[l].device,
    ) by {
        let x = event_data(d, q, u2, j2).launches@[l].device;
        assert(covered(a, u2, j2, x));
        let i = choose|i: int|
            0 <= i < a.len() && #[trigger] a[i].unit == u2 && a[i].local == j2 && owner_device_id(
                a[i].owner,
            ) == x;
        assert(b[was(k, i)] == a[i]);
    }
}

/// Two launches that change places leave every pair as it was: no entry of a pair is a launch.
proof fn lemma_swap_pairs(a: Seq<PlanEvent>, b: Seq<PlanEvent>, k: int)
    requires
        swapped(a, b, k),
        device_launch(a[k]) && device_launch(a[k + 1]),
        pairs_ok(a),
        one_fill_owner(a),
    ensures
        pairs_ok(b),
        one_fill_owner(b),
{
    assert forall|i: int| 0 <= i < b.len() && !((#[trigger] b[i]).doing is Launch) implies b[i]
        == a[i] && i != k && i != k + 1 by {}
    assert forall|i: int| 0 <= i < b.len() implies ((#[trigger] b[i]).doing matches Doing::Host {
        buffer,
        feeds,
    } ==> i < feeds < b.len() && upload_fed(b, feeds as int, buffer as int, i)) by {
        if b[i].doing is Host {
            assert(a[i] == b[i]);
            let y = b[i].doing->Host_feeds as int;
            assert(upload_fed(a, y, b[i].doing->Host_buffer as int, i));
            assert(b[y] == a[y]);
        }
    }
    assert forall|i: int| 0 <= i < b.len() implies ((#[trigger] b[i]).doing matches Doing::Upload {
        buffer,
        from,
    } ==> match from {
        UploadFrom::Unit { event } => event < i && fill_feeds(b, event as int, buffer as int, i),
        UploadFrom::Nothing => false,
    }) by {
        if b[i].doing is Upload {
            assert(a[i] == b[i]);
            if let UploadFrom::Unit { event } = b[i].doing->Upload_from {
                assert(fill_feeds(a, event as int, b[i].doing->Upload_buffer as int, i));
                assert(b[event as int] == a[event as int]);
            }
        }
    }
    assert forall|k1: int, k2: int|
        #![trigger b[k1], b[k2]]
        0 <= k1 < b.len() && 0 <= k2 < b.len() && b[k1].doing is Host
            && b[k2].doing is Host implies b[k1].owner == b[k2].owner by {
        assert(b[k1] == a[k1] && b[k2] == a[k2]);
    }
}

/// The list stays right when two launches of two GPUs change places.
proof fn lemma_swap_right(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    a: Seq<PlanEvent>,
    b: Seq<PlanEvent>,
    k: int,
)
    requires
        swapped(a, b, k),
        list_right(d, q, xs, a),
        device_launch(a[k]) && device_launch(a[k + 1]) && owner_device_id(a[k].owner)
            != owner_device_id(a[k + 1].owner),
    ensures
        list_right(d, q, xs, b),
{
    lemma_swap_ordered(a, b, k);
    lemma_swap_covers(d, q, xs, a, b, k, d.plans@[q].units@.len() as int);
    lemma_swap_pairs(a, b, k);
    assert forall|i: int| 0 <= i < b.len() implies entry_ok(d, q, #[trigger] b[i]) && !read_unit(
        xs,
        b[i].unit as int,
    ) by {
        assert(b[i] == a[was(k, i)]);
    }
}

/// Only launches moved: every other entry is where it was.
pub closed spec fn rest_kept(a: Seq<PlanEvent>, b: Seq<PlanEvent>) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int|
        0 <= i < a.len() ==> #[trigger] b[i] == a[i] || (device_launch(a[i]) && device_launch(b[i]))
}

/// What `rest_kept` says to a reader of the two lists: they have one length, a launch stands where
/// a launch stood, and every other entry is the same.
pub proof fn lemma_rest_kept(a: Seq<PlanEvent>, b: Seq<PlanEvent>)
    requires
        rest_kept(a, b),
    ensures
        b.len() == a.len(),
        forall|i: int|
            #![trigger a[i]]
            #![trigger b[i]]
            0 <= i < a.len() ==> ((a[i].doing is Launch) == (b[i].doing is Launch)) && (
            a[i].doing is Launch || b[i] == a[i]),
{
}

/// **The list with each GPU's launches together**, wherever nothing but launches lies between them;
/// each GPU's launches in their own order, every other entry in its place. `reads` name readbacks,
/// which do not move.
pub fn by_gpu(d: &DeploymentData, q: usize, xs: Ghost<Seq<PlanRead>>, pe: PlanEvents) -> (r:
    PlanEvents)
    requires
        q < d.plans@.len(),
        events_match(*d, q as int, xs@, pe.events@) && pairs_ok(pe.events@) && one_fill_owner(
            pe.events@,
        ),
    ensures
        events_match(*d, q as int, xs@, r.events@) && pairs_ok(r.events@) && one_fill_owner(
            r.events@,
        ),
        rest_kept(pe.events@, r.events@),
        r.reads == pe.reads,
{
    let mut events = pe.events;
    let reads = pe.reads;
    let ghost e0 = events@;
    let mut i: usize = 1;
    while i < events.len()
        invariant
            events@.len() == e0.len(),
            1 <= i,
            list_right(*d, q as int, xs@, events@),
            rest_kept(e0, events@),
        decreases events@.len() - i,
    {
        let mut j = i;
        while j > 0 && out_of_place(&events[j - 1], &events[j])
            invariant
                j <= i < events@.len(),
                events@.len() == e0.len(),
                list_right(*d, q as int, xs@, events@),
                rest_kept(e0, events@),
            decreases j,
        {
            let ghost before = events@;
            let (a, b) = (events[j - 1], events[j]);
            events.set(j - 1, b);
            events.set(j, a);
            proof {
                assert(swapped(before, events@, j - 1));
                lemma_swap_right(*d, q as int, xs@, before, events@, j - 1);
                assert(rest_kept(e0, events@)) by {
                    assert forall|m: int| 0 <= m < e0.len() implies #[trigger] events@[m] == e0[m]
                        || (device_launch(e0[m]) && device_launch(events@[m])) by {
                        assert(before[m] == e0[m] || (device_launch(e0[m]) && device_launch(
                            before[m],
                        )));
                    }
                }
            }
            j -= 1;
        }
        i += 1;
    }
    PlanEvents { events, reads }
}

} // verus!
