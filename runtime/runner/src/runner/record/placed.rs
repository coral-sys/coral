//! Where a record's events went: the map from each event to the log and position of its entry
//! (`placed_ok`), built one event at a time from each event's `stepped`.
use super::*;

verus! {

/// No event yet: nothing placed, every log as it was.
pub proof fn lemma_placed_empty<B: Backend>(s0: Sides<B>, k: nat, ws: Seq<EventWork>)
    ensures
        placed_ok((s0, s0), k, ws, Seq::empty(), 0),
{
    let e = Seq::<(LogOwner, nat)>::empty();
    assert forall|d: int| 0 <= d < s0.devices().len() implies #[trigger] grew_by(
        (s0, s0),
        LogOwner::Device(d as usize),
        e,
        0,
    ) by {
        let l = log_of(s0, LogOwner::Device(d as usize));
        assert(l.subrange(0, l.len() as int) =~= l);
    }
    assert forall|j: int| 0 <= j < s0.hosts().len() implies #[trigger] grew_by(
        (s0, s0),
        LogOwner::Host(j as usize),
        e,
        0,
    ) by {
        let l = log_of(s0, LogOwner::Host(j as usize));
        assert(l.subrange(0, l.len() as int) =~= l);
    }
}

/// The last earlier place on a log: below `n`, on the log, with none on it between.
pub(super) proof fn lemma_prev_on(placed: Seq<(LogOwner, nat)>, owner: LogOwner, n: int)
    requires
        0 <= n <= placed.len(),
    ensures
        -1 <= prev_on(placed, owner, n) < n || n == 0,
        prev_on(placed, owner, n) >= 0 ==> placed[prev_on(placed, owner, n)].0 == owner,
        forall|m: int| prev_on(placed, owner, n) < m < n ==> (#[trigger] placed[m]).0 != owner,
    decreases n,
{
    if n > 0 && placed[n - 1].0 != owner {
        lemma_prev_on(placed, owner, n - 1);
    }
}

/// `prev_on` reads only the first `n` places.
pub(super) proof fn lemma_prev_same(
    a: Seq<(LogOwner, nat)>,
    b: Seq<(LogOwner, nat)>,
    owner: LogOwner,
    n: int,
)
    requires
        0 <= n <= a.len() <= b.len(),
        forall|i: int| 0 <= i < n ==> #[trigger] b[i] == a[i],
    ensures
        prev_on(b, owner, n) == prev_on(a, owner, n),
    decreases n,
{
    if n > 0 {
        assert(b[n - 1] == a[n - 1]);
        lemma_prev_same(a, b, owner, n - 1);
    }
}

/// Whether place `i` starts an entry does not change with places added after it.
pub(super) proof fn lemma_starts_same(a: Seq<(LogOwner, nat)>, b: Seq<(LogOwner, nat)>, i: int)
    requires
        0 <= i < a.len() <= b.len(),
        forall|m: int| 0 <= m <= i ==> #[trigger] b[m] == a[m],
    ensures
        starts_entry(b, i) == starts_entry(a, i),
{
    reveal(starts_entry);
    assert(b[i] == a[i]);
    lemma_prev_same(a, b, a[i].0, i);
    lemma_prev_on(a, a[i].0, i);
    let j = prev_on(a, a[i].0, i);
    if j >= 0 {
        assert(b[j] == a[j]);
    }
}

/// The count of entries started on a log among the first `n` places reads only them.
pub(super) proof fn lemma_on_log_same(
    a: Seq<(LogOwner, nat)>,
    b: Seq<(LogOwner, nat)>,
    owner: LogOwner,
    n: int,
)
    requires
        0 <= n <= a.len() <= b.len(),
        forall|i: int| 0 <= i < n ==> #[trigger] b[i] == a[i],
    ensures
        entries_started_on(b, owner, n) == entries_started_on(a, owner, n),
    decreases n,
{
    if n > 0 {
        lemma_on_log_same(a, b, owner, n - 1);
        assert(b[n - 1] == a[n - 1]);
        lemma_starts_same(a, b, n - 1);
    }
}

/// The logs after a step: the stepped owner's log is one entry longer, an `Op` at `at`; every other
/// owner's log is as it was.
proof fn lemma_step_logs<B: Backend>(s1: Sides<B>, s2: Sides<B>, at: EventRef, owner: LogOwner)
    requires
        stepped(s1, s2, at, owner),
    ensures
        owner_in(s1, owner),
        log_of(s2, owner) == log_of(s1, owner).push(log_of(s2, owner).last()),
        log_of(s2, owner).last() is Op && log_of(s2, owner).last()->Op_at == at,
        s2.devices().len() == s1.devices().len() && s2.hosts().len() == s1.hosts().len(),
        forall|r: LogOwner|
            owner_in(s1, r) && r != owner ==> #[trigger] log_of(s2, r) == log_of(s1, r),
{
    assert forall|r: LogOwner| owner_in(s1, r) && r != owner implies #[trigger] log_of(s2, r)
        == log_of(s1, r) by {
        match r {
            LogOwner::Device(d) => {
                assert(run_log(s2.devices()[d as int].view()) == run_log(
                    s1.devices()[d as int].view(),
                ));
            },
            LogOwner::Host(j) => {
                assert(s2.hosts()[j as int].log() == s1.hosts()[j as int].log());
            },
        }
    }
}

/// One log after the step: it grew by its entries among the first `i + 1` places.
proof fn lemma_grew_step<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    r: LogOwner,
    placed: Seq<(LogOwner, nat)>,
    x: (LogOwner, nat),
    i: int,
)
    requires
        grew_by((s.0, s.1), r, placed, i),
        0 <= i == placed.len(),
        owner_in(s.1, r),
        starts_entry(placed.push(x), i),
        r == x.0 ==> log_of(s.2, r) == log_of(s.1, r).push(log_of(s.2, r).last()),
        r != x.0 ==> log_of(s.2, r) == log_of(s.1, r),
    ensures
        grew_by((s.0, s.2), r, placed.push(x), i + 1),
{
    let p2 = placed.push(x);
    lemma_on_log_same(placed, placed.push(x), r, i);
    assert(p2[i] == x);
    let (l0, l1, l2) = (log_of(s.0, r), log_of(s.1, r), log_of(s.2, r));
    assert(l2.subrange(0, l0.len() as int) =~= l1.subrange(0, l0.len() as int));
}

/// An earlier place after more places `p2`: the same facts, on the grown logs.
pub(super) proof fn lemma_old_place<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    p2: Seq<(LogOwner, nat)>,
    j: int,
)
    requires
        0 <= j < placed.len() <= p2.len(),
        forall|m: int| 0 <= m < placed.len() ==> #[trigger] p2[m] == placed[m],
        placed[j].0 == ws[j].owner && owner_in(s.0, placed[j].0),
        starts_entry(placed, j) ==> placed[j].1 == log_of(s.0, placed[j].0).len()
            + entries_started_on(placed, placed[j].0, j),
        placed[j].1 < log_of(s.1, placed[j].0).len(),
        entry_has(log_of(s.1, placed[j].0)[placed[j].1 as int], occurrence(k, ws[j])),
        log_of(s.1, placed[j].0).is_prefix_of(log_of(s.2, placed[j].0)),
    ensures
        p2[j].0 == ws[j].owner && owner_in(s.0, p2[j].0),
        starts_entry(p2, j) ==> p2[j].1 == log_of(s.0, p2[j].0).len() + entries_started_on(
            p2,
            p2[j].0,
            j,
        ),
        p2[j].1 < log_of(s.2, p2[j].0).len(),
        entry_has(log_of(s.2, p2[j].0)[p2[j].1 as int], occurrence(k, ws[j])),
{
    assert(p2[j] == placed[j]);
    lemma_starts_same(placed, p2, j);
    lemma_on_log_same(placed, p2, placed[j].0, j);
    assert(log_of(s.2, placed[j].0)[placed[j].1 as int] == log_of(
        s.1,
        placed[j].0,
    )[placed[j].1 as int]);
}

/// What `placed_ok` gives at an owner: the owner's log grew by its entries.
pub(super) proof fn lemma_placed_grew<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
    r: LogOwner,
)
    requires
        placed_ok(s, k, ws, placed, n),
        owner_in(s.0, r),
    ensures
        grew_by(s, r, placed, n),
{
    match r {
        LogOwner::Device(d) => {
            assert(grew_by(s, LogOwner::Device(d as usize), placed, n));
        },
        LogOwner::Host(h) => {
            assert(grew_by(s, LogOwner::Host(h as usize), placed, n));
        },
    }
}

/// What `placed_ok` gives at a place `j`.
pub(super) proof fn lemma_placed_at<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
    j: int,
)
    requires
        placed_ok(s, k, ws, placed, n),
        0 <= j < n,
    ensures
        placed[j].0 == ws[j].owner && owner_in(s.0, placed[j].0),
        starts_entry(placed, j) ==> placed[j].1 == log_of(s.0, placed[j].0).len()
            + entries_started_on(placed, placed[j].0, j),
        placed[j].1 < log_of(s.1, placed[j].0).len(),
        entry_has(log_of(s.1, placed[j].0)[placed[j].1 as int], occurrence(k, ws[j])),
{
}

/// `placed_ok` from its parts.
pub(super) proof fn lemma_placed_intro<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
)
    requires
        0 <= n <= ws.len() && placed.len() == n,
        s.1.devices().len() == s.0.devices().len() && s.1.hosts().len() == s.0.hosts().len(),
        forall|r: LogOwner| owner_in(s.0, r) ==> #[trigger] grew_by(s, r, placed, n),
        forall|j: int|
            0 <= j < n ==> {
                &&& (#[trigger] placed[j]).0 == ws[j].owner && owner_in(s.0, placed[j].0)
                &&& starts_entry(placed, j) ==> placed[j].1 == log_of(s.0, placed[j].0).len()
                    + entries_started_on(placed, placed[j].0, j)
                &&& placed[j].1 < log_of(s.1, placed[j].0).len()
                &&& entry_has(log_of(s.1, placed[j].0)[placed[j].1 as int], occurrence(k, ws[j]))
            },
    ensures
        placed_ok(s, k, ws, placed, n),
{
    assert forall|d: int| 0 <= d < s.0.devices().len() implies #[trigger] grew_by(
        s,
        LogOwner::Device(d as usize),
        placed,
        n,
    ) by {
        assert(owner_in(s.0, LogOwner::Device(d as usize)));
    }
    assert forall|h: int| 0 <= h < s.0.hosts().len() implies #[trigger] grew_by(
        s,
        LogOwner::Host(h as usize),
        placed,
        n,
    ) by {
        assert(owner_in(s.0, LogOwner::Host(h as usize)));
    }
}

/// **One more event placed**: after event `i` stepped from `sa` to `sb`, its entry is the last of
/// the log its owner names, at that log's length before it; the earlier places still hold.
pub proof fn lemma_placed_step<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    requires
        placed_ok((s.0, s.1), k, ws, placed, i),
        0 <= i < ws.len(),
        stepped(s.1, s.2, occurrence(k, ws[i]), ws[i].owner),
    ensures
        placed_ok(
            (s.0, s.2),
            k,
            ws,
            placed.push((ws[i].owner, log_of(s.1, ws[i].owner).len())),
            i + 1,
        ),
{
    let (s0, s1, s2) = s;
    let owner = ws[i].owner;
    let x = (owner, log_of(s1, owner).len());
    let p2 = placed.push(x);
    reveal_placed_len(s, k, ws, placed, i);
    lemma_step_logs(s1, s2, occurrence(k, ws[i]), owner);
    assert(p2[i] == x);
    // The new place starts an entry: the place before it on the same log lies below that log's old
    // length.
    assert(starts_entry(p2, i)) by {
        reveal(starts_entry);
        lemma_prev_same(placed, placed.push(x), owner, i);
        lemma_prev_on(placed, owner, i);
        let j = prev_on(placed, owner, i);
        if j >= 0 {
            lemma_placed_at((s0, s1), k, ws, placed, i, j);
            assert(p2[j] == placed[j]);
        }
    }
    assert forall|r: LogOwner| owner_in(s0, r) implies #[trigger] grew_by(
        (s0, s2),
        r,
        p2,
        i + 1,
    ) by {
        lemma_placed_grew((s0, s1), k, ws, placed, i, r);
        if r != owner {
            assert(log_of(s2, r) == log_of(s1, r));
        }
        lemma_grew_step(s, r, placed, x, i);
    }
    assert forall|j: int| 0 <= j < i + 1 implies {
        &&& (#[trigger] p2[j]).0 == ws[j].owner && owner_in(s0, p2[j].0)
        &&& starts_entry(p2, j) ==> p2[j].1 == log_of(s0, p2[j].0).len() + entries_started_on(
            p2,
            p2[j].0,
            j,
        )
        &&& p2[j].1 < log_of(s2, p2[j].0).len()
        &&& entry_has(log_of(s2, p2[j].0)[p2[j].1 as int], occurrence(k, ws[j]))
    } by {
        if j < i {
            lemma_placed_at((s0, s1), k, ws, placed, i, j);
            let r = placed[j].0;
            if r == owner {
                assert(log_of(s1, r).is_prefix_of(log_of(s2, r)));
            } else {
                assert(log_of(s2, r) == log_of(s1, r));
            }
            lemma_old_place(s, k, ws, placed, p2, j);
        } else {
            lemma_placed_at_owner((s0, s1), k, ws, placed, i);
            lemma_placed_grew((s0, s1), k, ws, placed, i, owner);
            lemma_new_place(s, k, ws, placed, i);
        }
    }
    lemma_placed_intro((s0, s2), k, ws, p2, i + 1);
}

/// The lengths `placed_ok` gives.
pub(super) proof fn reveal_placed_len<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    requires
        placed_ok((s.0, s.1), k, ws, placed, i),
    ensures
        0 <= i <= ws.len() && placed.len() == i,
        s.1.devices().len() == s.0.devices().len() && s.1.hosts().len() == s.0.hosts().len(),
{
}

/// Event `i`'s owner is an owner of the first state (it is one of the second, whose owners
/// `placed_ok` equates).
proof fn lemma_placed_at_owner<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    requires
        placed_ok(s, k, ws, placed, i),
        0 <= i < ws.len(),
        owner_in(s.1, ws[i].owner),
    ensures
        owner_in(s.0, ws[i].owner),
{
}

/// The new place after the step: event `i`'s entry is the stepped `Op`, at its log's old length.
proof fn lemma_new_place<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    requires
        0 <= i < ws.len() && placed.len() == i,
        owner_in(s.0, ws[i].owner),
        grew_by((s.0, s.1), ws[i].owner, placed, i),
        log_of(s.2, ws[i].owner) == log_of(s.1, ws[i].owner).push(log_of(s.2, ws[i].owner).last()),
        log_of(s.2, ws[i].owner).last() is Op && log_of(s.2, ws[i].owner).last()->Op_at
            == occurrence(k, ws[i]),
    ensures
        ({
            let x = (ws[i].owner, log_of(s.1, ws[i].owner).len());
            let p2 = placed.push(x);
            &&& p2[i].0 == ws[i].owner && owner_in(s.0, p2[i].0)
            &&& starts_entry(p2, i) ==> p2[i].1 == log_of(s.0, p2[i].0).len() + entries_started_on(
                p2,
                p2[i].0,
                i,
            )
            &&& p2[i].1 < log_of(s.2, p2[i].0).len()
            &&& entry_has(log_of(s.2, p2[i].0)[p2[i].1 as int], occurrence(k, ws[i]))
        }),
{
    let owner = ws[i].owner;
    let x = (owner, log_of(s.1, owner).len());
    let p2 = placed.push(x);
    assert(p2[i] == x);
    lemma_on_log_same(placed, placed.push(x), owner, i);
    let l2 = log_of(s.2, owner);
    assert(l2[x.1 as int] == l2.last());
    reveal(entry_has);
}

} // verus!
