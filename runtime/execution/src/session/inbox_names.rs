//! **The homes that have names.** An inbox of a record is a home whose addresses are only a name
//! (`HostAddresses`): there is no memory at them, and no earlier inbox has the same ones. This file
//! states what a new name does to the list of homes ([`rename`]).
//!
//! The names, in the order given, form a log (`names_log_ok`). A home at or above the start address
//! is an entry of the log, so two entries are two different names. A record's frame adds an entry
//! for every inbox of its plan (`named_between`), which `SessionAllocations::record_frame`
//! guarantees and `inbox_log.rs` uses over a whole run.
use crate::session::homes::AllocationRange;
#[cfg(verus_keep_ghost)]
use crate::session::homes::{
    allocation_bytes, allocation_ranges_disjoint, allocation_ranges_ok, ranges_apart,
    allocation_fits_range,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::FrameData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host_sources::NAME_ALIGN;
use vstd::prelude::*;

verus! {

/// Every home of `hs` ends at or below `n`.
#[verifier::opaque]
pub open spec fn allocation_ranges_below(hs: Seq<AllocationRange>, n: int) -> bool {
    forall|i: int| 0 <= i < hs.len() ==> (#[trigger] hs[i]).first + hs[i].size <= n
}

/// Decides `allocation_ranges_below`.
pub fn all_below(hs: &[AllocationRange], n: u64) -> (r: bool)
    ensures
        r ==> allocation_ranges_below(hs@, n as int),
{
    let mut i: usize = 0;
    while i < hs.len()
        invariant
            i <= hs@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] hs@[k]).first + hs@[k].size <= n,
        decreases hs@.len() - i,
    {
        match hs[i].first.checked_add(hs[i].size) {
            Some(end) if end <= n => {},
            _ => return false,
        }
        i += 1;
    }
    proof {
        reveal(allocation_ranges_below);
    }
    true
}

/// **Gives home `i` the name at `first`**: the same device and size, at addresses that no home has.
/// Every home ended at or below `n.0`, and ends at or below `n.1` afterwards.
pub fn rename(hs: &mut Vec<AllocationRange>, i: usize, first: u64, n: Ghost<(int, int)>)
    requires
        i < old(hs)@.len(),
        ranges_apart(old(hs)@),
        allocation_ranges_below(old(hs)@, n@.0),
        n@.0 <= first && first + old(hs)@[i as int].size <= n@.1 <= u64::MAX,
    ensures
        ranges_apart(final(hs)@),
        allocation_ranges_below(final(hs)@, n@.1),
        renamed(old(hs)@, final(hs)@, i as int) && final(hs)@[i as int].first == first,
{
    let h = hs[i];
    let x = AllocationRange { first, ..h };
    let ghost s = hs@;
    hs.set(i, x);
    proof {
        lemma_renamed(s, i as int, x, n@.0, n@.1);
    }
}

// ---------------------------------------------------------------- The log of names
/// How many addresses stay free between a name and the next one. `HostAddresses` leaves one, so
/// that names of zero bytes differ too.
// verus-lint: allow(no-new-open-spec): one number, named for its planted control
pub open spec fn name_gap() -> int {
    1
}

/// Each name ends below the start of every later one, with at least one unused address between
/// them.
#[verifier::opaque]
pub open spec fn names_in_order(names: Seq<AllocationRange>) -> bool {
    forall|c: int, c2: int|
        0 <= c < c2 < names.len() ==> (#[trigger] names[c]).first + names[c].size < (
        #[trigger] names[c2]).first
}

/// Each name starts at a multiple of `NAME_ALIGN`, as `HostAddresses` gives them. Together with the
/// first name's start and the next one's, this bounds the number of names.
#[verifier::opaque]
pub open spec fn names_aligned(names: Seq<AllocationRange>) -> bool {
    forall|c: int|
        0 <= c < names.len() ==> (#[trigger] names[c]).first as int % NAME_ALIGN as int == 0
}

/// Every home of `hs` at or above `start` is an entry of `names`.
#[verifier::opaque]
pub open spec fn ranges_logged(
    hs: Seq<AllocationRange>,
    names: Seq<AllocationRange>,
    start: int,
) -> bool {
    forall|i: int|
        0 <= i < hs.len() && start <= (#[trigger] hs[i]).first ==> exists|c: int|
            0 <= c < names.len() && hs[i] == #[trigger] names[c]
}

/// **`names` is the log of the names given so far**, in the order given: it holds every home at or
/// above `start`, and the next name starts at `next` or above, with an unused address before it.
// verus-lint: allow(no-new-open-spec): four named facts of one list
pub open spec fn names_log_ok(
    hs: Seq<AllocationRange>,
    names: Seq<AllocationRange>,
    start: int,
    next: int,
) -> bool {
    ranges_logged(hs, names, start) && names_in_order(names) && names_aligned(names)
        && allocation_ranges_below(names, next - name_gap())
}

/// **Every home in `at` that starts at or above `start` is one of the entries `lo..hi` of
/// `names`.** If `at` are the homes of a plan's allocations and `lo..hi` are the names given for
/// one of its records, then the record has no earlier record's name.
#[verifier::opaque]
pub open spec fn named_between(
    names: Seq<AllocationRange>,
    lo: int,
    hi: int,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    start: int,
) -> bool {
    forall|a: int|
        0 <= a < at.len() && start <= (#[trigger] hs[at[a] as int]).first ==> exists|c: int|
            own_entry(lo, c) && c < hi && 0 <= c < names.len() && hs[at[a] as int]
                == #[trigger] names[c]
}

/// Entry `c` was given after the log had `lo` entries.
// verus-lint: allow(no-new-open-spec): one comparison, named for its planted control
pub open spec fn own_entry(lo: int, c: int) -> bool {
    let ok = lo <= c;
    ok
}

/// A list that ends below `n` ends below every larger number.
pub proof fn lemma_below_more(hs: Seq<AllocationRange>, n: int, n2: int)
    requires
        allocation_ranges_below(hs, n),
        n <= n2,
    ensures
        allocation_ranges_below(hs, n2),
{
    reveal(allocation_ranges_below);
}

/// At startup no home is a name yet, so the log is empty.
pub proof fn lemma_log_empty(hs: Seq<AllocationRange>, start: int)
    requires
        allocation_ranges_below(hs, start - 1),
    ensures
        names_log_ok(hs, Seq::empty(), start, start),
{
    reveal(ranges_logged);
    reveal(allocation_ranges_below);
    reveal(names_in_order);
    reveal(names_aligned);
}

/// Control: refused if a name in the log does not start at a multiple of `NAME_ALIGN`.
proof fn lemma_unaligned_name_refused(
    hs: Seq<AllocationRange>,
    names: Seq<AllocationRange>,
    c: int,
    start: int,
    next: int,
)
    requires
        0 <= c < names.len() && names[c].first as int % NAME_ALIGN as int != 0,
    ensures
        !names_log_ok(hs, names, start, next),
{
    reveal(names_aligned);
}

/// **Naming a home adds one entry to the log.**
pub proof fn lemma_log_named(
    s: Seq<AllocationRange>,
    t: Seq<AllocationRange>,
    names: Seq<AllocationRange>,
    i: int,
    start: int,
    n: int,
    n2: int,
)
    requires
        names_log_ok(s, names, start, n),
        0 <= i < s.len(),
        renamed(s, t, i),
        n <= t[i].first && t[i].first + t[i].size <= n2 - name_gap() && t[i].first as int
            % NAME_ALIGN as int == 0,
    ensures
        names_log_ok(t, names.push(t[i]), start, n2),
{
    let more = names.push(t[i]);
    reveal(allocation_ranges_below);
    assert forall|c: int| 0 <= c < more.len() implies (#[trigger] more[c]).first + more[c].size
        <= n2 - name_gap() by {
        if c < names.len() {
            assert(names[c].first + names[c].size <= n - name_gap());
        }
    }
    assert(names_in_order(more)) by {
        reveal(names_in_order);
        assert forall|c: int, c2: int| 0 <= c < c2 < more.len() implies (#[trigger] more[c]).first
            + more[c].size < (#[trigger] more[c2]).first by {
            assert(names[c].first + names[c].size <= n - name_gap());
            if c2 < names.len() {
                assert(names[c].first + names[c].size < names[c2].first);
            }
        }
    }
    assert(names_aligned(more)) by {
        reveal(names_aligned);
    }
    reveal(ranges_logged);
    assert forall|j: int| 0 <= j < t.len() && start <= (#[trigger] t[j]).first implies exists|
        c: int,
    |
        0 <= c < more.len() && t[j] == #[trigger] more[c] by {
        if j == i {
            assert(more[names.len() as int] == t[i]);
        } else {
            assert(t[j] == s[j]);
            let c = choose|c: int| 0 <= c < names.len() && s[j] == #[trigger] names[c];
            assert(more[c] == names[c]);
        }
    }
}

/// `named_between` extends to one more home if that home has no name, or if its name is the log's
/// last entry and was given at `lo` or later.
pub proof fn lemma_named_one(
    names: Seq<AllocationRange>,
    lo: int,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    a: int,
    start: int,
)
    requires
        0 <= a < at.len(),
        named_between(names, lo, names.len() as int, hs, at.take(a), start),
        hs[at[a] as int].first < start || (0 <= lo < names.len() && names.last()
            == hs[at[a] as int]),
    ensures
        named_between(names, lo, names.len() as int, hs, at.take(a + 1), start),
{
    reveal(named_between);
    let (x, y) = (at.take(a), at.take(a + 1));
    assert forall|b: int|
        0 <= b < y.len() && start <= (#[trigger] hs[y[b] as int]).first implies exists|c: int|
        own_entry(lo, c) && 0 <= c < names.len() && hs[y[b] as int] == #[trigger] names[c] by {
        if b < a {
            assert(x[b] == y[b]);
            assert(start <= hs[x[b] as int].first);
        } else {
            assert(names[names.len() - 1] == hs[y[b] as int]);
        }
    }
}

/// Naming a home that is not among `at` leaves `named_between` as it was.
pub proof fn lemma_named_kept(
    names: Seq<AllocationRange>,
    lo: int,
    s: Seq<AllocationRange>,
    t: Seq<AllocationRange>,
    i: int,
    at: Seq<usize>,
    start: int,
)
    requires
        named_between(names, lo, names.len() as int, s, at, start),
        0 <= i < s.len(),
        renamed(s, t, i),
        forall|a: int| 0 <= a < at.len() ==> (#[trigger] at[a]) < s.len() && at[a] != i,
    ensures
        named_between(names.push(t[i]), lo, names.len() as int + 1, t, at, start),
{
    reveal(named_between);
    let more = names.push(t[i]);
    assert forall|a: int|
        0 <= a < at.len() && start <= (#[trigger] t[at[a] as int]).first implies exists|c: int|
        own_entry(lo, c) && 0 <= c < more.len() && t[at[a] as int] == #[trigger] more[c] by {
        assert(at[a] < s.len() && at[a] != i);
        assert(t[at[a] as int] == s[at[a] as int]);
        let c = choose|c: int|
            own_entry(lo, c) && 0 <= c < names.len() && s[at[a] as int] == #[trigger] names[c];
        assert(more[c] == names[c]);
    }
}

/// `t` is `s` with another start address for home `i`.
// verus-lint: allow(no-new-open-spec): one updated entry
pub open spec fn renamed(s: Seq<AllocationRange>, t: Seq<AllocationRange>, i: int) -> bool {
    &&& t == s.update(i, t[i])
    &&& t[i].device == s[i].device && t[i].size == s[i].size && t[i].kind == s[i].kind
}

/// A home above all the others overlaps none of them.
proof fn lemma_renamed(s: Seq<AllocationRange>, i: int, x: AllocationRange, n: int, n2: int)
    requires
        0 <= i < s.len(),
        ranges_apart(s),
        allocation_ranges_below(s, n),
        n <= x.first && x.first + x.size <= n2 <= u64::MAX,
    ensures
        ranges_apart(s.update(i, x)),
        allocation_ranges_below(s.update(i, x), n2),
{
    reveal(ranges_apart);
    reveal(allocation_ranges_below);
    let t = s.update(i, x);
    assert forall|a: int| 0 <= a < t.len() implies (#[trigger] t[a]).first + t[a].size <= n2 by {
        assert(s[a].first + s[a].size <= n);
    }
    assert forall|a: int, b: int| 0 <= a < b < t.len() implies allocation_ranges_disjoint(
        #[trigger] t[a],
        #[trigger] t[b],
    ) by {
        assert(s[a].first + s[a].size <= n && s[b].first + s[b].size <= n);
        if a != i && b != i {
            assert(allocation_ranges_disjoint(s[a], s[b]));
        }
    }
}

/// **The homes still fit every plan** after one of them is renamed.
pub proof fn lemma_renamed_fits(
    f: FrameData,
    s: Seq<AllocationRange>,
    t: Seq<AllocationRange>,
    at: Seq<usize>,
    i: int,
)
    requires
        allocation_ranges_ok(f, s, at),
        ranges_apart(t),
        0 <= i < s.len(),
        renamed(s, t, i),
    ensures
        allocation_ranges_ok(f, t, at),
{
    reveal(allocation_ranges_ok);
    reveal(ranges_apart);
    assert forall|a: int| 0 <= a < at.len() implies #[trigger] allocation_fits_range(
        f,
        t,
        at,
        a,
    ) by {
        assert(allocation_fits_range(f, s, at, a));
        assert(t[at[a] as int].first + t[at[a] as int].size <= u64::MAX);
    }
}

} // verus!
