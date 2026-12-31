//! **Each record of the session was submitted after every end that it has to wait for**
//! (`pages_seen`): of two records of which one copies, and which name one page that one of them
//! writes, the older one was seen to end before the other was submitted. It is
//! `concurrent_copies::seen_before_shared` of what the session keeps (`pages_named`), stated record
//! by record.
//!
//! **One record at a time.** A call only adds records (`copies_go_on`), and what an older one names
//! is read off its own numbers, its own batched requests and its own entry of each store's history,
//! so it stays (`lemma_named_stay`). So the statement holds again once it is shown of the new
//! record alone (`lemma_pages_seen_on`): of a copy out, of a copy back, and of a step. A record
//! that a call lists beside that one, the update of a table, names no page and waits for nothing
//! (`lemma_names_no_page`).
//!
//! What this rules out: a record that shares a page with one that still runs, whatever the session
//! says of the other records.
#[cfg(verus_keep_ghost)]
use {
    super::{
        restored_by_record::{left_there, took},
        copies_written::{copies_go_on, said_of, CopiesKept},
        pages_named::{
            restores_page, is_copying, named_by, own_unit, pages_named, row_lies, said_from,
            takes_out, named_to_read, written_by,
        },
        states_held::no_unit,
    },
    coral_runtime_execution::session::concurrent_copies::{seen_before_shared, PageAt, PagesNamed},
    coral_runtime_table_checks::store_driver::SaidWords,
    coral_spec::execution::memory::{Addr, Args, DeviceId},
};
use vstd::prelude::*;

verus! {

/// Records `j` and `k` name one page, and one of the two writes it. `own`: a unit of the library's
/// own stores (`own_store`); otherwise a page of the pools.
pub(crate) open spec fn share_page(z: CopiesKept, j: int, k: int, own: bool) -> bool {
    exists|u: PageAt|
        (u.0 < 0) == own && #[trigger] named_by(z, j).contains(u) && named_by(z, k).contains(u) && (
        written_by(z, j).contains(u) || written_by(z, k).contains(u))
}

/// **Every end that record `k` has to wait for was seen**: each older record that it shares a page
/// with, where one of the two copies, is one of the first `seen`. `own`: for the units of the
/// library's own stores; otherwise for the pages of the pools. The pools speak of one half and the
/// units of the other, so each is shown by itself.
#[verifier::opaque]
pub(crate) open spec fn shared_records_seen(z: CopiesKept, k: int, seen: nat, own: bool) -> bool {
    forall|j: int|
        0 <= j < k && is_copying(z, j) != is_copying(z, k) && #[trigger] share_page(z, j, k, own)
            ==> j < seen
}

/// **The same of every listed record.** `s[k]`: how many records had been seen to finish when
/// record `k` was submitted.
#[verifier::opaque]
pub(crate) open spec fn pages_seen(z: CopiesKept, s: Seq<nat>, own: bool) -> bool {
    s.len() == z.kinds.len() && forall|k: int|
        0 <= k < s.len() ==> shared_records_seen(z, k, #[trigger] s[k], own)
}

/// Both halves together give `seen_before_shared` of the pages that the session's records name.
pub(crate) proof fn lemma_seen_before_shared(
    z: CopiesKept,
    s: Seq<nat>,
    args: Args,
    own: spec_fn(DeviceId, PageAt) -> ISet<Addr>,
)
    requires
        pages_seen(z, s, false) && pages_seen(z, s, true),
    ensures
        seen_before_shared(pages_named(z, args, own), s),
{
    reveal(pages_seen);
    reveal(shared_records_seen);
    reveal(seen_before_shared);
    reveal(PagesNamed::share_written_page);
    let w = pages_named(z, args, own);
    assert forall|j: int, k: int|
        0 <= j < k < s.len() && w.copies.contains(j) != w.copies.contains(k)
            && #[trigger] w.share_written_page(j, k) implies j < s[k] by {
        assert(w.pages[j] == named_by(z, j) && w.pages[k] == named_by(z, k) && w.written[j]
            == written_by(z, j) && w.written[k] == written_by(z, k));
        let u = choose|u: PageAt| #[trigger]
            w.pages[j].contains(u) && w.pages[k].contains(u) && (w.written[j].contains(u)
                || w.written[k].contains(u));
        assert(named_by(z, j).contains(u));
        assert(share_page(z, j, k, u.0 < 0));
        assert(shared_records_seen(z, k, s[k], u.0 < 0));
    }
}

/// **What a listed record names stays**, whatever records come after it.
pub(crate) proof fn lemma_named_stay(a: CopiesKept, b: CopiesKept, k: int)
    requires
        copies_go_on(a, b) && 0 <= k < a.kinds.len(),
    ensures
        named_by(b, k) == named_by(a, k) && written_by(b, k) == written_by(a, k) && is_copying(b, k)
            == is_copying(a, k),
{
    reveal(copies_go_on);
    assert(b.kinds[k] == a.kinds[k] && b.records[k] == a.records[k]);
    assert(said_of(b.records[k]) == said_of(a.records[k]));
    assert(took(b, k) == took(a, k) || took(b, k).requests.len() == 0 && took(a, k).requests.len()
        == 0);
    assert forall|g: int| 0 <= g < a.histories.len() implies #[trigger] left_there(b, k, g)
        == left_there(a, k, g) by {
        assert(a.histories[g].records.len() > k && b.histories[g].records[k]
            == a.histories[g].records[k]);
    }
    reveal(SaidWords::grows);
    assert forall|g: int| #[trigger] b.words.get(k, g) == a.words.get(k, g) by {}
    assert forall|u: PageAt, new: bool| #[trigger]
        row_lies(b, k, u, new) == row_lies(a, k, u, new) by {}
    assert forall|u: PageAt, left: bool| #[trigger]
        own_unit(b, k, u, left) == own_unit(a, k, u, left) by {
        if own_unit(a, k, u, left) {
            lemma_own_stays(a, b, k, u, left);
        }
        if own_unit(b, k, u, left) {
            lemma_own_stays(b, a, k, u, left);
        }
    }
    assert forall|u: PageAt| #[trigger]
        takes_out(b, k, u) == takes_out(a, k, u) && restores_page(b, k, u) == restores_page(
            a,
            k,
            u,
        ) by {}
    assert(named_by(b, k) =~= named_by(a, k));
    assert(written_by(b, k) =~= written_by(a, k));
}

/// The units of the library's own stores that a record names are those of its own entry in each.
proof fn lemma_own_stays(a: CopiesKept, b: CopiesKept, k: int, u: PageAt, left: bool)
    requires
        a.histories.len() == b.histories.len() && forall|g: int|
            0 <= g < a.histories.len() ==> #[trigger] left_there(b, k, g) == left_there(a, k, g),
        a.words.len() > k && b.words.len() > k && is_copying(b, k) == is_copying(a, k) && forall|
            g: int,
        | #[trigger]
            b.words.get(k, g) == a.words.get(k, g),
        own_unit(a, k, u, left),
    ensures
        own_unit(b, k, u, left),
{
    if !left && named_to_read(a, k, u) {
        let (g, i) = choose|g: int, i: int|
            0 <= g && u.0 == super::pages_named::own_store(g) && #[trigger] said_from(
                a.words,
                k,
                g,
                i,
            ) == Some(u.1);
        assert(b.words.get(k, g) == a.words.get(k, g));
        assert(said_from(b.words, k, g, i) == Some(u.1));
        assert(named_to_read(b, k, u));
        return;
    }
    let (g, p) = choose|g: int, p: coral_runtime_session_tables::cells::CellStep|
        0 <= g < a.histories.len() && u == (super::pages_named::own_store(g), p.0.unit) && (
        #[trigger] left_there(a, k, g).leaves(p) || !left && left_there(a, k, g).reads(p));
    assert(left_there(b, k, g) == left_there(a, k, g));
    assert(left_there(b, k, g).leaves(p) || !left && left_there(b, k, g).reads(p));
}

/// So an older record has to wait for the same ends as before, and no more.
proof fn lemma_shared_records_seen_stays(a: CopiesKept, b: CopiesKept, k: int, seen: nat, own: bool)
    requires
        copies_go_on(a, b) && 0 <= k < a.kinds.len() && shared_records_seen(a, k, seen, own),
    ensures
        shared_records_seen(b, k, seen, own),
{
    reveal(shared_records_seen);
    lemma_named_stay(a, b, k);
    assert forall|j: int|
        0 <= j < k && is_copying(b, j) != is_copying(b, k) && #[trigger] share_page(
            b,
            j,
            k,
            own,
        ) implies j < seen by {
        lemma_named_stay(a, b, j);
        let u = choose|u: PageAt|
            (u.0 < 0) == own && #[trigger] named_by(b, j).contains(u) && named_by(b, k).contains(u)
                && (written_by(b, j).contains(u) || written_by(b, k).contains(u));
        assert(named_by(a, j).contains(u));
        assert(share_page(a, j, k, own));
    }
}

/// **The statement still holds after a call**, once it is shown of the records that the call
/// listed.
pub(crate) proof fn lemma_pages_seen_on(
    a: CopiesKept,
    b: CopiesKept,
    s: Seq<nat>,
    t: Seq<nat>,
    own: bool,
)
    requires
        pages_seen(a, s, own) && copies_go_on(a, b) && s.is_prefix_of(t) && t.len()
            == b.kinds.len(),
        forall|k: int|
            a.kinds.len() <= k < b.kinds.len() ==> shared_records_seen(b, k, #[trigger] t[k], own),
    ensures
        pages_seen(b, t, own),
{
    reveal(pages_seen);
    assert forall|k: int| 0 <= k < t.len() implies shared_records_seen(
        b,
        k,
        #[trigger] t[k],
        own,
    ) by {
        if k < s.len() {
            assert(t[k] == s[k]);
            lemma_shared_records_seen_stays(a, b, k, s[k], own);
        }
    }
}

/// **A record that is no copy and took no page waits for nothing among the pages**: the load, the
/// update of a table, a record that computes a value, a pass that proposes.
pub(crate) proof fn lemma_names_no_page(z: CopiesKept, k: int, seen: nat)
    requires
        !is_copying(z, k) && took(z, k).requests.len() == 0,
    ensures
        shared_records_seen(z, k, seen, false),
{
    reveal(shared_records_seen);
    assert forall|u: PageAt| u.0 >= 0 implies !#[trigger] named_by(z, k).contains(u) by {
        assert(!row_lies(z, k, u, false));
        assert(!own_unit(z, k, u, false));
    }
}

/// **A record that is no copy and did nothing in the library's own stores waits for nothing among
/// the states.**
pub(crate) proof fn lemma_names_no_unit(z: CopiesKept, k: int, seen: nat)
    requires
        !is_copying(z, k) && no_unit(z, k),
    ensures
        shared_records_seen(z, k, seen, true),
{
    reveal(shared_records_seen);
    reveal(no_unit);
    assert forall|u: PageAt| u.0 < 0 implies !#[trigger] named_by(z, k).contains(u) by {
        assert(!row_lies(z, k, u, false));
        assert(!own_unit(z, k, u, false));
    }
}

/// **The statement stays true when more ends were seen.**
pub(crate) proof fn lemma_more_shared_records_seen(
    z: CopiesKept,
    k: int,
    seen: nat,
    more: nat,
    own: bool,
)
    requires
        shared_records_seen(z, k, seen, own) && seen <= more,
    ensures
        shared_records_seen(z, k, more, own),
{
    reveal(shared_records_seen);
}

/// **Control: no list of a session has a step that shares its page with a copy that still runs.**
proof fn control_running_copy(z: CopiesKept, s: Seq<nat>, j: int, k: int)
    requires
        0 <= j < k < s.len() && is_copying(z, j) && !is_copying(z, k) && share_page(z, j, k, false)
            && s[k] <= j,
    ensures
        !pages_seen(z, s, false),
{
    reveal(pages_seen);
    reveal(shared_records_seen);
    if pages_seen(z, s, false) {
        assert(shared_records_seen(z, k, s[k], false));
    }
}

} // verus!
