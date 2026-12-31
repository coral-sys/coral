//! **What a wait and a read return, for proofs outside the path**: what the session's `observe`
//! needs from `wait_gives` and `read_gives`, in open terms, and that `path_later` is transitive.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::host_read::{listed_read, row_grew},
    crate::session::path::each_table::lemma_tables_trans,
    crate::session::path::groups::{lemma_state, out_in_order, slots_right},
    crate::session::readouts::collect::read_here,
    coral_runtime_runner::runner::record::between::lemma_grew_trans,
};
use vstd::prelude::*;

verus! {

/// `is_prefix_of` is transitive.
pub proof fn lemma_prefix_trans<T>(a: Seq<T>, b: Seq<T>, c: Seq<T>)
    requires
        a.is_prefix_of(b),
        b.is_prefix_of(c),
    ensures
        a.is_prefix_of(c),
{
    assert(a =~= c.subrange(0, a.len() as int)) by {
        assert forall|i: int| 0 <= i < a.len() implies a[i] == c[i] by {
            assert(a[i] == b.subrange(0, a.len() as int)[i]);
            assert(b[i] == c.subrange(0, b.len() as int)[i]);
        }
    }
}

/// **`path_later` is transitive.**
pub proof fn lemma_later_trans<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    p2: PathView<B, K>,
)
    requires
        path_later(p0, p1),
        path_later(p1, p2),
    ensures
        path_later(p0, p2),
{
    reveal(path_later);
    crate::session::path::ends::lemma_handed_trans(
        p0.finished_at_submission,
        p1.finished_at_submission,
        p2.finished_at_submission,
        (p0.finished_records, p1.finished_records),
    );
    lemma_grew_trans(p0.sides, p1.sides, p2.sides);
    lemma_later_hosts(p0, p1, p2);
    lemma_prefix_trans(p0.lists.0, p1.lists.0, p2.lists.0);
    lemma_prefix_trans(p0.lists.1, p1.lists.1, p2.lists.1);
    lemma_prefix_trans(p0.lists.2, p1.lists.2, p2.lists.2);
    lemma_prefix_trans(p0.homes.log(), p1.homes.log(), p2.homes.log());
    lemma_prefix_trans(p0.names.names(), p1.names.names(), p2.names.names());
    lemma_tables_trans(p0.tables, p1.tables, p2.tables);
    assert forall|k: int| 0 <= k < p0.lists.0.len() implies #[trigger] (p2.placed.invocation_homes)(
        k,
    ) == (p0.placed.invocation_homes)(k) by {
        assert((p1.placed.invocation_homes)(k) == (p0.placed.invocation_homes)(k));
    }
}

/// What each host did in the first path is a prefix of what it did in the last.
proof fn lemma_later_hosts<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    p2: PathView<B, K>,
)
    requires
        path_later(p0, p1),
        path_later(p1, p2),
    ensures
        forall|j: int|
            0 <= j < p0.sides.hosts().len() ==> (#[trigger] p0.sides.hosts()[j]).ran().is_prefix_of(
                p2.sides.hosts()[j].ran(),
            ),
{
    given::lemma_hosts_later(p0, p1);
    reveal(path_later);
    assert forall|j: int| 0 <= j < p0.sides.hosts().len() implies (
    #[trigger] p0.sides.hosts()[j]).ran().is_prefix_of(p2.sides.hosts()[j].ran()) by {
        assert(p1.sides.hosts()[j].ran().is_prefix_of(p2.sides.hosts()[j].ran()));
        lemma_prefix_trans(
            p0.sides.hosts()[j].ran(),
            p1.sides.hosts()[j].ran(),
            p2.sides.hosts()[j].ran(),
        );
    }
}

/// **What a wait returns.** `Ok(Some(k))`: the oldest submission, whose last record is `k`, is off
/// the list, and only its outboxes wait to be read. If it has none, every record up to `k` was seen
/// finished. `Ok(None)`: the lists, the outboxes and `seen` are unchanged.
pub proof fn lemma_waited<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    wait: bool,
    r: Result<Option<u64>, PathFault>,
)
    requires
        wait_gives(p, tables, wait, r),
    ensures
        path_later(p.0, p.1) && p.1.lists == p.0.lists && p.1.next == p.0.next && p.1.tables
            == p.0.tables,
        tables_stay(tables.0, tables.1),
        p.1.sides.live() == (r is Ok) && (r is Ok ==> p.0.landed.len() == 0) && (r is Err
            ==> p.1.finished_records == p.0.finished_records),
        r matches Ok(Some(k)) ==> {
            &&& p.0.in_flight.len() > 0 && k == lasts_of(p.0.in_flight)[0] && p.1.in_flight
                == p.0.in_flight.drop_first()
            &&& p.1.finished_records == if p.1.landed.len() == 0 {
                (k + 1) as nat
            } else {
                p.0.finished_records
            }
            &&& forall|i: int| 0 <= i < p.1.landed.len() ==> (#[trigger] p.1.landed[i]).0.0 == k
        },
        r matches Ok(None) ==> p.1.in_flight == p.0.in_flight && p.1.landed == p.0.landed
            && p.1.finished_records == p.0.finished_records && (wait ==> p.0.in_flight.len() == 0),
{
    reveal(wait_gives);
    reveal(reads_landed);
}

/// **What a read returns**: the first outbox is off the list, the read is listed, and `b` are the
/// bytes that its host keeps of it. After the last outbox, every record up to the outbox's
/// own was seen finished.
pub proof fn lemma_read_given<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    j: int,
    call: (EventRef, Seq<u8>),
    r: Result<HostReadBytes, PathFault>,
    d: Deployment,
)
    requires
        read_gives(p, tables, j, call, r),
        path_state(p.0, d),
        0 <= j < p.0.sides.hosts().len(),
    ensures
        path_later(p.0, p.1) && p.1.next == p.0.next && p.1.in_flight == p.0.in_flight && p.1.tables
            == p.0.tables,
        tables_stay(tables.0, tables.1),
        p.1.lists.0 == p.0.lists.0 && p.1.lists.2 == p.0.lists.2,
        p.1.sides.live() == (r is Ok) && (r is Err ==> p.1.finished_records
            == p.0.finished_records),
        r matches Ok(b) ==> {
            let x = p.1.lists.1.last();
            &&& p.0.landed.len() > 0 && p.1.landed == p.0.landed.drop_first() && p.1.lists.1
                == p.0.lists.1.push(x)
            &&& x.j == j && x.at == call.0 && b.of().at == call.0 && read_here(p.1.sides, x, b)
            &&& p.1.finished_records == if p.1.landed.len() == 0 {
                p.0.landed[0].0.0 + 1
            } else {
                p.0.finished_records
            }
        },
{
    reveal(read_gives);
    if let Ok(b) = r {
        let x = p.1.lists.1.last();
        lemma_state(p.0, d);
        p.0.sides.lemma_owner_ran_len(j);
        given::lemma_hosts_later(p.0, p.1);
        assert(row_grew(p.0.sides, p.1.sides, j));
        assert(read_here(p.1.sides, x, b)) by {
            reveal(read_here);
        }
    }
}

/// **The oldest submission in flight was not seen finished**: `seen` is at most its last record's
/// number.
pub proof fn lemma_oldest_unseen<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
        p.sides.live() && p.landed.len() == 0 && p.in_flight.len() > 0,
    ensures
        p.finished_records <= lasts_of(p.in_flight)[0],
{
    lemma_state(p, d);
    assert(out_in_order(p.in_flight, p.next)) by {
        reveal(path_state);
        reveal(slots_right);
    }
    reveal(out_in_order);
}

/// **With nothing in flight and no outbox to read, every submitted record was seen finished.**
pub proof fn lemma_all_seen<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
        p.sides.live() && p.landed.len() == 0 && p.in_flight.len() == 0,
    ensures
        p.finished_records == p.next,
{
    lemma_state(p, d);
}

} // verus!
