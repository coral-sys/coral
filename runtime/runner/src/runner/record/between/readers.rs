//! **The hosts that only read**: hosts that are no device's home, so no fill runs there. A record's
//! outputs are read on one of them, and each read comes after the last (`readers_before`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;

verus! {

/// Host `j` is no device's home host: no fill runs there.
pub closed spec fn host_only_reads<B: Backend>(s: Sides<B>, j: int) -> bool {
    0 <= j < s.hosts().len() && forall|d: int|
        0 <= d < s.devices().len() ==> s.hosts()[j].host() != (
        #[trigger] s.devices()[d]).view().host
}

/// A host that only reads is one of the session's.
pub proof fn lemma_only_reads<B: Backend>(s: Sides<B>, j: int)
    requires
        host_only_reads(s, j),
    ensures
        0 <= j < s.hosts().len(),
{
}

/// A host only reads if it is no device's home, for a prover outside this module.
pub proof fn lemma_only_reads_are<B: Backend>(s: Sides<B>, j: int)
    requires
        0 <= j < s.hosts().len(),
        forall|d: int|
            0 <= d < s.devices().len() ==> s.hosts()[j].host() != (
            #[trigger] s.devices()[d]).view().host,
    ensures
        host_only_reads(s, j),
{
}

/// The same hosts only read as the logs grow.
pub proof fn lemma_only_reads_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, j: int)
    requires
        grew(s0, s1),
    ensures
        host_only_reads(s0, j) == host_only_reads(s1, j),
{
    lemma_grew_facts(s0, s1);
    reveal(same_handle);
    if host_only_reads(s0, j) {
        assert forall|d: int| 0 <= d < s1.devices().len() implies s1.hosts()[j].host() != (
        #[trigger] s1.devices()[d]).view().host by {
            assert(s0.devices()[d].view().host == s1.devices()[d].view().host);
        }
    }
    if host_only_reads(s1, j) {
        assert forall|d: int| 0 <= d < s0.devices().len() implies s0.hosts()[j].host() != (
        #[trigger] s0.devices()[d]).view().host by {
            assert(s1.devices()[d].view().host == s0.devices()[d].view().host);
        }
    }
}

/// Every host that only reads holds no entry at or after `e`.
#[verifier::opaque]
pub closed spec fn readers_before<B: Backend>(s: Sides<B>, e: EventRef) -> bool {
    forall|j: int| #[trigger] host_only_reads(s, j) ==> s.next_on_host(j, e)
}

/// In a new session every host that only reads has an empty log (`readers_before`).
pub proof fn lemma_readers_open<B: Backend>(s: Sides<B>, e: EventRef)
    requires
        forall|j: int| 0 <= j < s.hosts().len() ==> (#[trigger] s.hosts()[j]).log().len() == 0,
    ensures
        readers_before(s, e),
{
    reveal(readers_before);
    assert forall|j: int| #[trigger] host_only_reads(s, j) implies s.next_on_host(j, e) by {
        lemma_before_empty(s.hosts()[j].log(), e);
    }
}

/// **One step**: what the logs grew by keeps the entries of each host that only reads before `e2`.
pub proof fn lemma_readers_step<B: Backend>(s0: Sides<B>, s1: Sides<B>, e: EventRef, e2: EventRef)
    requires
        readers_before(s0, e),
        grew(s0, s1),
        forall|j: int| #[trigger]
            host_only_reads(s0, j) && s0.next_on_host(j, e) ==> s1.next_on_host(j, e2),
    ensures
        readers_before(s1, e2),
{
    reveal(readers_before);
    assert forall|j: int| #[trigger] host_only_reads(s1, j) implies s1.next_on_host(j, e2) by {
        lemma_only_reads_grew(s0, s1, j);
        assert(host_only_reads(s0, j));
    }
}

/// `readers_before` stays while the log of no host that only reads moves, and holds of every later
/// occurrence.
pub proof fn lemma_readers_later<B: Backend>(s0: Sides<B>, s1: Sides<B>, e: EventRef, e2: EventRef)
    requires
        readers_before(s0, e),
        grew(s0, s1),
        forall|j: int| #[trigger]
            host_only_reads(s0, j) ==> s1.hosts()[j].log() == s0.hosts()[j].log(),
        e == e2 || ref_lt(e, e2),
    ensures
        readers_before(s1, e2),
{
    lemma_grew_facts(s0, s1);
    assert forall|j: int| #[trigger]
        host_only_reads(s0, j) && s0.next_on_host(j, e) implies s1.next_on_host(j, e2) by {
        lemma_before_later(s0.hosts()[j].log(), e, e2);
    }
    lemma_readers_step(s0, s1, e, e2);
}

/// A call that moved no log keeps `readers_before`.
pub proof fn lemma_readers_quiet<B: Backend>(s0: Sides<B>, s1: Sides<B>, e: EventRef)
    requires
        readers_before(s0, e),
        grew(s0, s1) && same_logs(s0, s1),
    ensures
        readers_before(s1, e),
{
    assert forall|j: int| #[trigger] host_only_reads(s0, j) implies s1.hosts()[j].log()
        == s0.hosts()[j].log() by {}
    lemma_readers_later(s0, s1, e, e);
}

/// A log that none of the first `n` events went to gained no entry from them. So it is with a host
/// that only reads.
proof fn lemma_none_placed(placed: Seq<(LogOwner, nat)>, owner: LogOwner, n: int)
    requires
        0 <= n <= placed.len(),
        forall|i: int| 0 <= i < n ==> (#[trigger] placed[i]).0 != owner,
    ensures
        entries_started_on(placed, owner, n) == 0,
    decreases n,
{
    if n > 0 {
        lemma_none_placed(placed, owner, n - 1);
    }
}

/// A record's submission leaves the hosts that only read as they were.
pub proof fn lemma_readers_placed<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
    units: nat,
    e: EventRef,
)
    requires
        readers_before(s.0, e),
        grew(s.0, s.1),
        works_fit(ws, units, s.0),
        placed_ok((s.0, s.1), k, ws, placed, n),
    ensures
        readers_before(s.1, e),
{
    let (s0, s1) = s;
    s0.lemma_counts();
    assert forall|j: int| #[trigger] host_only_reads(s0, j) implies s1.hosts()[j].log()
        == s0.hosts()[j].log() by {
        let owner = LogOwner::Host(j as usize);
        assert(grew_by((s0, s1), owner, placed, n));
        assert forall|i: int| 0 <= i < n implies (#[trigger] placed[i]).0 != owner by {
            if placed[i].0 == owner {
                assert(ws[i].owner == owner);
                assert(ws[i].work is Host);
            }
        }
        lemma_none_placed(placed, owner, n);
        let (l0, l1) = (s0.hosts()[j].log(), s1.hosts()[j].log());
        assert(l1.subrange(0, l0.len() as int) =~= l1);
    }
    lemma_readers_later(s0, s1, e, e);
}

/// After the host's read `e` of record `r` on host `j`, only later reads come: those of the next
/// records.
pub proof fn lemma_readers_read<B: Backend>(s0: Sides<B>, s1: Sides<B>, j: int, e: EventRef, r: nat)
    requires
        readers_before(s0, record_start(r)),
        grew(s0, s1),
        e.step == r,
        forall|i: int|
            0 <= i < s0.hosts().len() && i != j ==> #[trigger] s1.hosts()[i] == s0.hosts()[i],
        forall|b: EventRef| ref_lt(e, b) ==> #[trigger] s1.next_on_host(j, b),
    ensures
        readers_before(s1, record_start(r + 1)),
{
    lemma_grew_facts(s0, s1);
    lemma_start(r + 1, e);
    lemma_start(r + 1, record_start(r));
    assert forall|i: int| #[trigger]
        host_only_reads(s0, i) && s0.next_on_host(i, record_start(r)) implies s1.next_on_host(
        i,
        record_start(r + 1),
    ) by {
        if i != j {
            lemma_before_later(s0.hosts()[i].log(), record_start(r), record_start(r + 1));
        } else {
            assert(s1.next_on_host(j, record_start(r + 1)));
        }
    }
    lemma_readers_step(s0, s1, record_start(r), record_start(r + 1));
}

/// The host's read of record `r` may come next on a host that only reads.
pub proof fn lemma_reader_free<B: Backend>(s: Sides<B>, j: int, r: nat, e: EventRef)
    requires
        readers_before(s, record_start(r)),
        host_only_reads(s, j),
        e.step == r,
    ensures
        s.next_on_host(j, e),
{
    reveal(readers_before);
    lemma_start(r, e);
    assert(s.next_on_host(j, record_start(r)));
    lemma_before_later(s.hosts()[j].log(), record_start(r), e);
}

} // verus!
