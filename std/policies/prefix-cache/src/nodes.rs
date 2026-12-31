//! **The marks of the prefix cache, one for each page** ([`Nodes`]). A mark is named by its page's
//! number in the first store and is found in the table under that number. It knows the mark one
//! page before it and those one page after it, and has its own page's tokens. Two marks may have
//! the same tokens: each is on the path of one request, and neither replaces the other.
//!
//! Tokens find marks but do not name them. [`Nodes::look`] follows all paths that have the tokens
//! asked for and takes the one after which a request can continue the farthest.
#[cfg(verus_keep_ghost)]
use crate::bytes::hash_of;
use crate::bytes::hash_bytes;
use crate::numbered::{Mark, Numbered};
use coral_collections::same::same_bytes;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::set_int_range;
use vstd::slice::{slice_subrange, slice_to_vec};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_is_ordered, lemma_fundamental_div_mod};

verus! {

/// A mark that comes right after another one: the hash of its page's tokens, and its number. The
/// hash only orders such marks.
pub(crate) struct Kid {
    pub(crate) hash: u64,
    pub(crate) page: usize,
}

/// A mark and its place in the tree.
pub(crate) struct Node<M> {
    pub(crate) mark: M,
    /// The tokens of its page, as bytes.
    pub(crate) tokens: Vec<u8>,
    /// The number of the mark one page before it. `None`: its page is the first of its token
    /// sequence.
    pub(crate) up: Option<usize>,
    /// The marks right after it, ordered by their hashes.
    pub(crate) kids: Vec<Kid>,
    /// When it was last used. Advice.
    pub(crate) used: u64,
    /// The marks with the same tokens form a ring: the number of the next one, and that of the one
    /// before. A mark with no equal has its own number in both. Advice.
    pub(crate) equal: (usize, usize),
    /// All tokens up to the mark, as bytes.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
    pub(crate) text: Ghost<Seq<u8>>,
}

/// The table's entry under a number, as the proofs see it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs use it"))]
pub(crate) ghost struct Entry<M> {
    pub(crate) mark: M,
    /// All tokens up to the mark, as bytes.
    pub(crate) tokens: Seq<u8>,
    /// The number of the mark one page before it.
    pub(crate) before: Option<int>,
}

/// The table: under each number its mark, or none.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs use it"))]
pub(crate) type Table<M> = Seq<Option<Node<M>>>;

pub(crate) open spec fn live<M>(t: Table<M>, n: int) -> bool {
    0 <= n < t.len() && t[n] is Some
}

/// The marks right after the mark `up`, or the first marks of all token sequences if `up` is
/// `None`.
pub(crate) open spec fn children_of<M>(t: Table<M>, first: Seq<Kid>, up: Option<usize>) -> Seq<
    Kid,
> {
    match up {
        None => first,
        Some(b) => t[b as int]->0.kids@,
    }
}

pub(crate) open spec fn listed(ks: Seq<Kid>, n: int) -> bool {
    exists|i: int| 0 <= i < ks.len() && (#[trigger] ks[i]).page == n
}

/// The mark under `n` is in its right place: its tokens are the last page of its text, its text
/// without that page is the text of the mark before it, and it is listed there.
pub(crate) open spec fn node_is<M: Numbered>(
    t: Table<M>,
    first: Seq<Kid>,
    page: int,
    sid: M::Session,
    n: int,
) -> bool {
    let (x, w) = (t[n]->0, t[n]->0.text@);
    &&& x.tokens@.len() == page && page <= w.len() && w.len() as int % page == 0 && x.tokens@
        == w.subrange(w.len() - page, w.len() as int)
    &&& x.mark.stands_for(sid, w) && x.mark.numbered() == n
    &&& match x.up {
        None => w.len() == page,
        Some(b) => live(t, b as int) && t[b as int]->0.text@ == w.subrange(0, w.len() - page),
    }
    &&& listed(children_of(t, first, x.up), n)
}

/// [`node_is`], made opaque. [`lemma_open`] opens it for one mark at a time, because each mark
/// refers to the one before it.
#[verifier::opaque]
pub(crate) open spec fn node_ok<M: Numbered>(
    t: Table<M>,
    first: Seq<Kid>,
    page: int,
    sid: M::Session,
    n: int,
) -> bool {
    node_is(t, first, page, sid, n)
}

/// Each mark in `ks` exists, comes right after `up`, and is listed once.
pub(crate) open spec fn kids_are<M>(t: Table<M>, ks: Seq<Kid>, up: Option<usize>) -> bool {
    &&& forall|i: int|
        0 <= i < ks.len() ==> live(t, (#[trigger] ks[i]).page as int) && t[ks[i].page as int]->0.up
            == up
    &&& forall|i: int, j: int|
        0 <= i < j < ks.len() ==> (#[trigger] ks[i]).page != (#[trigger] ks[j]).page
}

/// [`kids_are`], made opaque.
#[verifier::opaque]
pub(crate) open spec fn kids_ok<M>(t: Table<M>, ks: Seq<Kid>, up: Option<usize>) -> bool {
    kids_are(t, ks, up)
}

/// What a well-formed table says of the mark under `n`.
proof fn lemma_open<M: Numbered>(t: Table<M>, first: Seq<Kid>, page: int, sid: M::Session, n: int)
    requires
        table_ok(t, first, page, sid) && live(t, n),
    ensures
        node_is(t, first, page, sid, n),
        kids_are(t, t[n]->0.kids@, Some(n as usize)),
{
    assert(node_ok(t, first, page, sid, n) && kids_ok(t, t[n]->0.kids@, Some(n as usize)));
    lemma_one_open(t, first, page, sid, n);
    lemma_kids_open(t, t[n]->0.kids@, Some(n as usize));
}

proof fn lemma_one_open<M: Numbered>(
    t: Table<M>,
    first: Seq<Kid>,
    page: int,
    sid: M::Session,
    n: int,
)
    ensures
        node_ok(t, first, page, sid, n) == node_is(t, first, page, sid, n),
{
    reveal(node_ok);
}

proof fn lemma_kids_open<M>(t: Table<M>, ks: Seq<Kid>, up: Option<usize>)
    ensures
        kids_ok(t, ks, up) == kids_are(t, ks, up),
{
    reveal(kids_ok);
}

pub(crate) open spec fn table_ok<M: Numbered>(
    t: Table<M>,
    first: Seq<Kid>,
    page: int,
    sid: M::Session,
) -> bool {
    &&& page > 0
    &&& forall|n: int| #[trigger] live(t, n) ==> node_ok(t, first, page, sid, n)
    &&& kids_ok(t, first, None)
    &&& forall|n: int| #[trigger] live(t, n) ==> kids_ok(t, t[n]->0.kids@, Some(n as usize))
}

/// The marks of a table, by their numbers.
#[verifier::opaque]
pub(crate) open spec fn marks_of<M>(t: Table<M>) -> Map<int, Entry<M>> {
    Map::new(set_int_range(0, t.len() as int).filter(|n: int| live(t, n)), |n: int| stood(t, n))
}

/// The entry that the table has under `n`.
pub(crate) open spec fn stood<M>(t: Table<M>, n: int) -> Entry<M> {
    let x = t[n]->0;
    Entry { mark: x.mark, tokens: x.text@, before: number(x.up) }
}

/// [`marks_of`] has an entry for exactly the numbers with a mark, and it is that of [`stood`].
proof fn lemma_marks<M>(t: Table<M>)
    ensures
        forall|n: int| #[trigger] marks_of(t).contains_key(n) <==> live(t, n),
        forall|n: int| #[trigger] marks_of(t).contains_key(n) ==> marks_of(t)[n] == stood(t, n),
{
    reveal(marks_of);
    assert forall|n: int| #[trigger] marks_of(t).contains_key(n) <==> live(t, n) by {
        vstd::set_lib::lemma_int_range(0, t.len() as int);
        assert(set_int_range(0, t.len() as int).contains(n) <==> 0 <= n < t.len());
    }
}

/// An optional number as a mathematical integer.
pub(crate) open spec fn number(n: Option<usize>) -> Option<int> {
    match n {
        Some(n) => Some(n as int),
        None => None,
    }
}

/// `b` is `a`, except for the marks after it, the time of its last use and its ring of equals.
pub(crate) open spec fn as_was<M>(a: Node<M>, b: Node<M>) -> bool {
    a.mark == b.mark && a.tokens@ == b.tokens@ && a.up == b.up && a.text@ == b.text@
}

/// The two tables differ only in times of last use and rings of equals.
pub(crate) open spec fn alike<M>(t: Table<M>, u: Table<M>) -> bool {
    &&& forall|n: int| #[trigger] live(u, n) <==> live(t, n)
    &&& forall|n: int| #[trigger]
        live(u, n) ==> as_was(t[n]->0, u[n]->0) && t[n]->0.kids@ == u[n]->0.kids@
}

/// Then the marks are the same, and a well-formed table stays well formed.
proof fn lemma_alike<M: Numbered>(
    t: Table<M>,
    u: Table<M>,
    first: Seq<Kid>,
    page: int,
    sid: M::Session,
)
    requires
        alike(t, u),
    ensures
        marks_of(u) == marks_of(t),
        table_ok(t, first, page, sid) ==> table_ok(u, first, page, sid),
{
    lemma_marks(t);
    lemma_marks(u);
    assert forall|n: int| marks_of(u).contains_key(n) == marks_of(t).contains_key(n) by {
        assert(live(u, n) == live(t, n));
    }
    assert(marks_of(u) =~= marks_of(t));
    if table_ok(t, first, page, sid) {
        assert forall|n: int| #[trigger] live(u, n) implies node_ok(u, first, page, sid, n)
            && kids_ok(u, u[n]->0.kids@, Some(n as usize)) by {
            assert(live(t, n));
            lemma_open(t, first, page, sid, n);
            if let Some(b) = t[n]->0.up {
                assert(live(u, b as int) == live(t, b as int));
            }
            lemma_one_open(u, first, page, sid, n);
            lemma_kids_alike(t, u, t[n]->0.kids@, Some(n as usize));
        }
        lemma_kids_alike(t, u, first, None);
    }
}

proof fn lemma_kids_alike<M>(t: Table<M>, u: Table<M>, ks: Seq<Kid>, of: Option<usize>)
    requires
        alike(t, u) && kids_ok(t, ks, of),
    ensures
        kids_ok(u, ks, of),
{
    reveal(kids_ok);
    assert forall|i: int| 0 <= i < ks.len() implies live(u, (#[trigger] ks[i]).page as int)
        && u[ks[i].page as int]->0.up == of by {
        assert(live(u, ks[i].page as int) == live(t, ks[i].page as int));
    }
}

/// What a change at number `n` leaves as it was: all other marks, and the marks listed after them,
/// except those listed after `up`.
pub(crate) open spec fn others_stay<M>(
    t: Table<M>,
    u: Table<M>,
    n: int,
    up: Option<usize>,
) -> bool {
    &&& forall|k: int| k != n ==> (#[trigger] live(u, k) <==> live(t, k))
    &&& forall|k: int|
        k != n && #[trigger] live(u, k) ==> as_was(t[k]->0, u[k]->0) && (number(up) != Some(k)
            ==> t[k]->0.kids@ == u[k]->0.kids@)
}

/// The list `new` is `old` with `kid` inserted at index `i`: every mark listed in `old` is still
/// listed, and `kid` is too.
proof fn lemma_listed_more(old: Seq<Kid>, new: Seq<Kid>, i: int, kid: Kid)
    requires
        0 <= i <= old.len() && new == old.insert(i, kid),
    ensures
        listed(new, kid.page as int),
        forall|k: int| #[trigger] listed(old, k) ==> listed(new, k),
{
    assert(new[i] == kid);
    assert forall|k: int| #[trigger] listed(old, k) implies listed(new, k) by {
        let j = choose|j: int| 0 <= j < old.len() && (#[trigger] old[j]).page == k;
        if j < i {
            assert(new[j] == old[j]);
        } else {
            assert(new[j + 1] == old[j]);
        }
    }
}

/// The marks of the longer list are in their right places too, if the new one is.
proof fn lemma_kids_more<M>(
    t: Table<M>,
    u: Table<M>,
    old: Seq<Kid>,
    i: int,
    kid: Kid,
    up: Option<usize>,
)
    requires
        kids_ok(t, old, up) && others_stay(t, u, kid.page as int, up) && 0 <= i <= old.len(),
        !live(t, kid.page as int) && live(u, kid.page as int) && u[kid.page as int]->0.up == up,
    ensures
        kids_ok(u, old.insert(i, kid), up),
{
    reveal(kids_ok);
    let new = old.insert(i, kid);
    assert forall|j: int| 0 <= j < new.len() implies live(u, (#[trigger] new[j]).page as int)
        && u[new[j].page as int]->0.up == up && (j != i ==> new[j].page != kid.page) by {
        if j != i {
            let l = if j < i {
                j
            } else {
                j - 1
            };
            assert(new[j] == old[l]);
            assert(live(t, old[l].page as int));
            assert(old[l].page != kid.page);
            assert(live(u, old[l].page as int));
        } else {
            assert(new[j] == kid);
        }
    }
    assert forall|j: int, l: int| 0 <= j < l < new.len() implies (#[trigger] new[j]).page != (
    #[trigger] new[l]).page by {
        if j != i && l != i {
            let (p, q) = (
                if j < i {
                    j
                } else {
                    j - 1
                },
                if l < i {
                    l
                } else {
                    l - 1
                },
            );
            assert(new[j] == old[p] && new[l] == old[q]);
        }
    }
}

/// **One more mark**, listed at index `i` after the mark before it, keeps the table well formed.
proof fn lemma_put<M: Numbered>(
    was: (Table<M>, Seq<Kid>),
    now: (Table<M>, Seq<Kid>),
    page: int,
    sid: M::Session,
    n: int,
    i: int,
    kid: Kid,
)
    requires
        table_ok(was.0, was.1, page, sid),
        !live(was.0, n) && live(now.0, n) && kid.page == n,
        others_stay(was.0, now.0, n, now.0[n]->0.up),
        ({
            let (x, w, up) = (now.0[n]->0, now.0[n]->0.text@, now.0[n]->0.up);
            &&& x.kids@.len() == 0 && x.tokens@.len() == page && page <= w.len() && x.tokens@
                == w.subrange(w.len() - page, w.len() as int)
            &&& x.mark.stands_for(sid, w) && x.mark.numbered() == n
            &&& match up {
                None => w.len() == page,
                Some(c) => live(was.0, c as int) && was.0[c as int]->0.text@ == w.subrange(
                    0,
                    w.len() - page,
                ),
            }
            &&& up is Some ==> now.1 == was.1
            &&& 0 <= i <= children_of(was.0, was.1, up).len() && children_of(now.0, now.1, up)
                == children_of(was.0, was.1, up).insert(i, kid)
        }),
    ensures
        table_ok(now.0, now.1, page, sid),
        marks_of(now.0) == marks_of(was.0).insert(n, stood(now.0, n)),
{
    let ((t, a), (u, b)) = (was, now);
    let up = u[n]->0.up;
    let (old, new) = (children_of(t, a, up), children_of(u, b, up));
    lemma_marks(t);
    lemma_marks(u);
    assert forall|k: int| #[trigger]
        marks_of(u).contains_key(k) == marks_of(t).insert(n, stood(u, n)).contains_key(k) by {
        if k != n {
            assert(live(u, k) == live(t, k));
        }
    }
    assert(marks_of(u) =~= marks_of(t).insert(n, stood(u, n)));
    assert(u[n]->0.text@.len() as int % page == 0) by {
        if let Some(c) = up {
            lemma_open(t, a, page, sid, c as int);
            vstd::arithmetic::div_mod::lemma_mod_add_multiples_vanish(
                t[c as int]->0.text@.len() as int,
                page,
            );
        } else {
            vstd::arithmetic::div_mod::lemma_mod_self_0(page);
        }
    }
    if let Some(c) = up {
        assert(c != n);
        assert(live(u, c as int));
        assert(kids_ok(t, old, up));
    }
    lemma_listed_more(old, new, i, kid);
    lemma_kids_more(t, u, old, i, kid, up);
    lemma_one_open(u, b, page, sid, n);
    lemma_kids_open(u, u[n]->0.kids@, Some(n as usize));
    assert forall|k: int| #[trigger] live(u, k) implies node_ok(u, b, page, sid, k) && kids_ok(
        u,
        u[k]->0.kids@,
        Some(k as usize),
    ) by {
        if k != n {
            assert(live(t, k));
            lemma_open(t, a, page, sid, k);
            if let Some(c) = t[k]->0.up {
                assert(c != n);
                assert(live(u, c as int));
            }
            assert(listed(children_of(t, a, t[k]->0.up), k));
            assert(listed(children_of(u, b, u[k]->0.up), k));
            lemma_one_open(u, b, page, sid, k);
            if number(up) != Some(k) {
                assert(kids_ok(t, t[k]->0.kids@, Some(k as usize)));
                lemma_kids_stay(t, u, t[k]->0.kids@, Some(k as usize), n, up);
            }
        }
    }
    if up is Some {
        lemma_kids_stay(t, u, a, None, n, up);
    }
}

/// The marks listed after a mark stay in their right places, if the one that changed is not among
/// them.
proof fn lemma_kids_stay<M>(
    t: Table<M>,
    u: Table<M>,
    ks: Seq<Kid>,
    of: Option<usize>,
    n: int,
    up: Option<usize>,
)
    requires
        kids_ok(t, ks, of) && others_stay(t, u, n, up),
        !live(t, n) || t[n]->0.up != of,
    ensures
        kids_ok(u, ks, of),
{
    reveal(kids_ok);
    assert forall|i: int| 0 <= i < ks.len() implies live(u, (#[trigger] ks[i]).page as int)
        && u[ks[i].page as int]->0.up == of by {
        assert(live(t, ks[i].page as int) && ks[i].page != n);
        assert(live(u, ks[i].page as int));
    }
}

/// One mark leaves the list: all others are still listed and in their right places.
proof fn lemma_kids_less<M>(t: Table<M>, u: Table<M>, old: Seq<Kid>, i: int, up: Option<usize>)
    requires
        0 <= i < old.len() && kids_ok(t, old, up) && others_stay(t, u, old[i].page as int, up),
    ensures
        kids_ok(u, old.remove(i), up),
        forall|k: int| k != old[i].page && #[trigger] listed(old, k) ==> listed(old.remove(i), k),
{
    reveal(kids_ok);
    let (new, n) = (old.remove(i), old[i].page as int);
    assert forall|k: int| k != n && #[trigger] listed(old, k) implies listed(new, k) by {
        let j = choose|j: int| 0 <= j < old.len() && (#[trigger] old[j]).page == k;
        if j < i {
            assert(new[j] == old[j]);
        } else {
            assert(new[j - 1] == old[j]);
        }
    }
    assert forall|j: int| 0 <= j < new.len() implies live(u, (#[trigger] new[j]).page as int)
        && u[new[j].page as int]->0.up == up by {
        let l = if j < i {
            j
        } else {
            j + 1
        };
        assert(new[j] == old[l]);
        assert(live(t, old[l].page as int));
        if l < i {
            assert(old[l].page != old[i].page);
        } else {
            assert(old[i].page != old[l].page);
        }
        assert(live(u, old[l].page as int));
    }
    assert forall|j: int, l: int| 0 <= j < l < new.len() implies (#[trigger] new[j]).page != (
    #[trigger] new[l]).page by {
        let (p, q) = (
            if j < i {
                j
            } else {
                j + 1
            },
            if l < i {
                l
            } else {
                l + 1
            },
        );
        assert(new[j] == old[p] && new[l] == old[q]);
    }
}

/// **Removing a mark that has none after it**, and that was listed at index `i` after the one
/// before it, keeps the table well formed.
proof fn lemma_take<M: Numbered>(
    was: (Table<M>, Seq<Kid>),
    now: (Table<M>, Seq<Kid>),
    page: int,
    sid: M::Session,
    n: int,
    i: int,
)
    requires
        table_ok(was.0, was.1, page, sid),
        live(was.0, n) && !live(now.0, n) && was.0[n]->0.kids@.len() == 0,
        others_stay(was.0, now.0, n, was.0[n]->0.up),
        was.0[n]->0.up is Some ==> now.1 == was.1,
        ({
            let ks = children_of(was.0, was.1, was.0[n]->0.up);
            0 <= i < ks.len() && ks[i].page == n && children_of(now.0, now.1, was.0[n]->0.up)
                == ks.remove(i)
        }),
    ensures
        table_ok(now.0, now.1, page, sid),
        marks_of(now.0) == marks_of(was.0).remove(n),
{
    let ((t, a), (u, b)) = (was, now);
    let up = t[n]->0.up;
    let (old, new) = (children_of(t, a, up), children_of(u, b, up));
    lemma_marks(t);
    lemma_marks(u);
    assert forall|k: int| #[trigger]
        marks_of(u).contains_key(k) == marks_of(t).remove(n).contains_key(k) by {
        if k != n {
            assert(live(u, k) == live(t, k));
        }
    }
    assert(marks_of(u) =~= marks_of(t).remove(n));
    lemma_open(t, a, page, sid, n);
    if let Some(c) = up {
        assert(c != n);
        assert(live(u, c as int));
        assert(kids_ok(t, old, up));
    }
    lemma_kids_less(t, u, old, i, up);
    assert forall|k: int| #[trigger] live(u, k) implies node_ok(u, b, page, sid, k) && kids_ok(
        u,
        u[k]->0.kids@,
        Some(k as usize),
    ) by {
        assert(k != n && live(t, k));
        lemma_open(t, a, page, sid, k);
        if let Some(c) = t[k]->0.up {
            if c == n {
                assert(listed(t[n]->0.kids@, k));
            }
            assert(live(u, c as int));
        }
        assert(listed(children_of(t, a, t[k]->0.up), k));
        assert(listed(children_of(u, b, u[k]->0.up), k));
        lemma_one_open(u, b, page, sid, k);
        if number(up) != Some(k) {
            assert(kids_ok(t, t[k]->0.kids@, Some(k as usize)));
            lemma_kids_stay(t, u, t[k]->0.kids@, Some(k as usize), n, up);
        }
    }
    if up is Some {
        lemma_kids_stay(t, u, a, None, n, up);
    }
}

/// A bound `most` on the length of every mark's text.
proof fn lemma_longest<M>(t: Table<M>) -> (most: nat)
    ensures
        forall|n: int| #[trigger] live(t, n) ==> t[n]->0.text@.len() <= most,
    decreases t.len(),
{
    if t.len() == 0 {
        0
    } else {
        let few = t.drop_last();
        let most = lemma_longest(few);
        let last = if t.last() is Some {
            t.last()->0.text@.len()
        } else {
            0
        };
        assert forall|n: int| #[trigger] live(t, n) implies t[n]->0.text@.len() <= most + last by {
            if n < few.len() {
                assert(few[n] == t[n] && live(few, n));
            }
        }
        most + last
    }
}

/// Mark `k` is mark `n`, or comes after it by at most `far` pages.
pub(crate) open spec fn is_in_subtree<M>(m: Map<int, Entry<M>>, k: int, n: int, far: nat) -> bool
    decreases far,
{
    k == n || far > 0 && m.contains_key(k) && (m[k].before matches Some(b) && is_in_subtree(
        m,
        b,
        n,
        (far - 1) as nat,
    ))
}

/// This still holds after the removal of a mark that comes before none of the marks.
proof fn lemma_still_in_subtree<M>(m: Map<int, Entry<M>>, e: int, k: int, n: int, far: nat)
    requires
        is_in_subtree(m, k, n, far) && k != e,
        forall|j: int| #[trigger] m.contains_key(j) ==> m[j].before != Some(e),
    ensures
        is_in_subtree(m.remove(e), k, n, far),
    decreases far,
{
    if k != n {
        lemma_still_in_subtree(m, e, m[k].before->0, n, (far - 1) as nat);
    }
}

/// **The marks `gone` were removed from `a`, each once, and `b` is what is left**, each entry
/// unchanged.
#[verifier::opaque]
pub(crate) open spec fn went<M: Numbered>(
    a: Map<int, Entry<M>>,
    b: Map<int, Entry<M>>,
    gone: Seq<M>,
) -> bool {
    &&& b.submap_of(a)
    &&& forall|i: int|
        0 <= i < gone.len() ==> !b.contains_key((#[trigger] gone[i]).numbered() as int)
            && a.contains_key(gone[i].numbered() as int) && a[gone[i].numbered() as int].mark
            == gone[i]
    &&& forall|n: int| #[trigger]
        a.contains_key(n) && !b.contains_key(n) ==> exists|i: int|
            0 <= i < gone.len() && (#[trigger] gone[i]).numbered() == n
    &&& forall|i: int, j: int|
        0 <= i < j < gone.len() ==> (#[trigger] gone[i]).numbered() != (
        #[trigger] gone[j]).numbered()
}

/// Nothing has been removed yet.
pub(crate) proof fn lemma_none_went<M: Numbered>(a: Map<int, Entry<M>>)
    ensures
        went(a, a, Seq::<M>::empty()),
{
    reveal(went);
}

/// One more mark is removed.
pub(crate) proof fn lemma_one_went<M: Numbered>(
    a: Map<int, Entry<M>>,
    b: Map<int, Entry<M>>,
    gone: Seq<M>,
    m: M,
)
    requires
        went(a, b, gone) && b.contains_key(m.numbered() as int) && b[m.numbered() as int].mark == m,
    ensures
        went(a, b.remove(m.numbered() as int), gone.push(m)),
{
    reveal(went);
    let (n, c, more) = (m.numbered() as int, b.remove(m.numbered() as int), gone.push(m));
    assert(a.contains_key(n) && a[n] == b[n]);
    assert forall|k: int| #[trigger] a.contains_key(k) && !c.contains_key(k) implies exists|i: int|
        0 <= i < more.len() && (#[trigger] more[i]).numbered() == k by {
        if k == n {
            assert(more[gone.len() as int].numbered() == k);
        } else {
            let i = choose|i: int| 0 <= i < gone.len() && (#[trigger] gone[i]).numbered() == k;
            assert(more[i].numbered() == k);
        }
    }
    assert forall|i: int| 0 <= i < more.len() implies !c.contains_key(
        (#[trigger] more[i]).numbered() as int,
    ) && a.contains_key(more[i].numbered() as int) && a[more[i].numbered() as int].mark
        == more[i] by {
        if i < gone.len() {
            assert(more[i] == gone[i]);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < more.len() implies (#[trigger] more[i]).numbered()
        != (#[trigger] more[j]).numbered() by {
        assert(more[i] == gone[i]);
        if j < gone.len() {
            assert(more[j] == gone[j]);
        }
    }
}

/// The result of a lookup.
pub(crate) struct Way {
    /// The mark at the end of the path that is taken. `None`: no mark has the text's first page.
    pub(crate) last: Option<usize>,
    /// How many pages of the text that path has.
    pub(crate) pages: usize,
    /// How many pages of the text the longest path has. Advice: this is where token sequences
    /// diverge.
    pub(crate) known: usize,
    /// Other tokens follow at that point. Advice.
    pub(crate) parts: bool,
}

/// How good a path is: the bytes up to the farthest mark after which a request can continue, when
/// that mark was last used, and the bytes of the whole path.
#[derive(Clone, Copy)]
struct Worth {
    good: usize,
    used: u64,
    len: usize,
}

impl Worth {
    fn beats(self, o: Worth) -> bool {
        self.good > o.good || self.good == o.good && (self.used > o.used || self.used == o.used
            && self.len > o.len)
    }
}

/// A path that a lookup still has to follow: the mark it has reached, how many marks in a row up to
/// that one `can` has accepted, and how good the path is so far.
struct Step {
    at: usize,
    row: usize,
    worth: Worth,
}

/// The index of the first of `ks` whose hash is not below `h`. Advice: the list is in the order of
/// the hashes.
fn lower(ks: &[Kid], h: u64) -> (i: usize)
    ensures
        i <= ks@.len(),
{
    let (mut a, mut b) = (0usize, ks.len());
    while a < b
        invariant
            a <= b <= ks@.len(),
        decreases b - a,
    {
        let m = a + (b - a) / 2;
        if ks[m].hash < h {
            a = m + 1;
        } else {
            b = m;
        }
    }
    a
}

/// The index at which mark `n` is listed.
fn place_in(ks: &[Kid], n: usize) -> (i: usize)
    requires
        listed(ks@, n as int),
    ensures
        i < ks@.len() && ks@[i as int].page == n,
{
    let mut i: usize = 0;
    while i < ks.len()
        invariant
            listed(ks@, n as int) && i <= ks@.len() && forall|j: int|
                0 <= j < i ==> (#[trigger] ks@[j]).page != n,
        decreases ks@.len() - i,
    {
        if ks[i].page == n {
            return i;
        }
        i += 1;
    }
    vstd::pervasive::unreached()
}

/// The marks and their tree, as the module's documentation describes them.
pub(crate) struct Nodes<M: Mark> {
    table: Vec<Option<Node<M>>>,
    /// The marks of the first pages of all token sequences.
    first: Vec<Kid>,
    page: usize,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the invariant reads it"))]
    sid: Ghost<M::Session>,
}

impl<M: Numbered> Nodes<M> {
    /// The session whose steps the marks hold.
    pub(crate) closed spec fn sid(&self) -> M::Session {
        self.sid@
    }

    /// The bytes of one page.
    pub(crate) closed spec fn page(&self) -> nat {
        self.page as nat
    }

    pub(crate) closed spec fn inv(&self) -> bool {
        table_ok(self.table@, self.first@, self.page as int, self.sid@)
    }

    /// **The marks that stand, by their numbers.**
    pub(crate) closed spec fn marks(&self) -> Map<int, Entry<M>> {
        marks_of(self.table@)
    }

    /// The table is well formed, and its marks, page size and session are those of `was`. Times of
    /// last use and rings of equals may differ.
    pub(crate) open spec fn same(&self, was: &Self) -> bool {
        self.inv() && self.marks() == was.marks() && self.page() == was.page() && self.sid()
            == was.sid()
    }

    /// **What a mark is.** It stands for its tokens, which are whole pages, and has its own number.
    /// The mark before it exists and has all of these tokens but the last page.
    pub(crate) proof fn lemma_stood(&self, n: int)
        requires
            self.inv(),
            self.marks().contains_key(n),
        ensures
            0 <= n <= usize::MAX && ({
                let x = self.marks()[n];
                &&& x.mark.stands_for(self.sid(), x.tokens) && x.mark.numbered() == n
                &&& 0 < self.page() <= x.tokens.len() && x.tokens.len() % self.page() == 0
                &&& match x.before {
                    None => x.tokens.len() == self.page(),
                    Some(b) => self.marks().contains_key(b) && self.marks()[b].tokens
                        == x.tokens.subrange(0, x.tokens.len() - self.page()),
                }
            }),
    {
        let t = self.table@;
        lemma_marks(t);
        assert(marks_of(t).contains_key(n));
        lemma_open(t, self.first@, self.page as int, self.sid@, n);
        if let Some(b) = t[n]->0.up {
            assert(marks_of(t).contains_key(b as int));
        }
    }

    /// An empty tree. `page`: the bytes of one page.
    pub(crate) fn new(page: usize, sid: Ghost<M::Session>) -> (t: Self)
        requires
            page > 0,
        ensures
            t.inv() && t.page() == page && t.sid() == sid@ && t.marks() == Map::<
                int,
                Entry<M>,
            >::empty(),
    {
        let t = Nodes { table: Vec::new(), first: Vec::new(), page, sid };
        proof {
            lemma_marks(t.table@);
            assert(t.marks() =~= Map::<int, Entry<M>>::empty());
            lemma_kids_open(t.table@, t.first@, None);
        }
        t
    }

    /// The bytes of one page.
    pub(crate) fn page_bytes(&self) -> (n: usize)
        ensures
            n == self.page(),
    {
        self.page
    }

    /// The mark under `n`.
    pub(crate) fn mark(&self, n: usize) -> (m: Option<&M>)
        ensures
            m is Some <==> self.marks().contains_key(n as int),
            m matches Some(m) ==> *m == self.marks()[n as int].mark,
    {
        proof {
            lemma_marks(self.table@);
            assert(marks_of(self.table@).contains_key(n as int) <==> live(self.table@, n as int));
        }
        match self.at(n) {
            Some(x) => Some(&x.mark),
            None => None,
        }
    }

    /// The mark before the one under `n`.
    pub(crate) fn before(&self, n: usize) -> (b: Option<usize>)
        ensures
            b matches Some(b) ==> self.marks().contains_key(n as int)
                && self.marks()[n as int].before == Some(b as int),
            b is None && self.marks().contains_key(n as int)
                ==> self.marks()[n as int].before is None,
    {
        proof {
            lemma_marks(self.table@);
            assert(marks_of(self.table@).contains_key(n as int) <==> live(self.table@, n as int));
        }
        self.at(n)?.up
    }

    fn at(&self, n: usize) -> (x: Option<&Node<M>>)
        ensures
            x is Some <==> live(self.table@, n as int),
            x matches Some(x) ==> *x == self.table@[n as int]->0,
    {
        if n < self.table.len() {
            self.table[n].as_ref()
        } else {
            None
        }
    }

    /// When the mark under `n` was last used, if no mark comes after it.
    pub(crate) fn end_used(&self, n: usize) -> (used: Option<u64>)
        ensures
            used is Some ==> self.marks().contains_key(n as int),
    {
        proof {
            lemma_marks(self.table@);
            assert(marks_of(self.table@).contains_key(n as int) <==> live(self.table@, n as int));
        }
        let x = self.at(n)?;
        if x.kids.is_empty() {
            Some(x.used)
        } else {
            None
        }
    }

    /// A number greater than that of every mark: one more than the greatest number that a mark ever
    /// had.
    pub(crate) fn numbers(&self) -> (n: usize)
        ensures
            forall|k: int| #[trigger] self.marks().contains_key(k) ==> 0 <= k < n,
    {
        proof {
            lemma_marks(self.table@);
        }
        self.table.len()
    }

    /// Whether all marks right after the one under `n` have the same tokens, judged by their
    /// hashes. If so, no token sequences diverge there. Advice.
    pub(crate) fn no_divergence_after(&self, n: usize) -> bool {
        match self.at(n) {
            Some(x) => match (x.kids.first(), x.kids.last()) {
                (Some(a), Some(b)) => a.hash == b.hash,
                _ => true,
            },
            None => false,
        }
    }

    /// **Inserts `mark` after the mark under `up`**, or as the first of its token sequence. `text`:
    /// all tokens up to the mark; `tokens`: those of its page. Marks with the same tokens may be
    /// there already, which is not checked.
    pub(crate) fn put(
        &mut self,
        mark: M,
        up: Option<usize>,
        tokens: &[u8],
        text: Ghost<Seq<u8>>,
        now: u64,
    )
        requires
            old(self).inv(),
            !old(self).marks().contains_key(mark.numbered() as int) && mark.numbered() < usize::MAX,
            mark.stands_for(old(self).sid(), text@),
            old(self).page() <= text@.len() && tokens@ == text@.subrange(
                text@.len() - old(self).page(),
                text@.len() as int,
            ),
            match up {
                None => text@.len() == old(self).page(),
                Some(b) => old(self).marks().contains_key(b as int) && old(
                    self,
                ).marks()[b as int].tokens == text@.subrange(0, text@.len() - old(self).page()),
            },
        ensures
            final(self).inv() && final(self).page() == old(self).page() && final(self).sid() == old(
                self,
            ).sid(),
            final(self).marks() == old(self).marks().insert(
                mark.numbered() as int,
                Entry { mark, tokens: text@, before: number(up) },
            ),
    {
        let n = mark.number();
        let ghost (page, sid) = (self.page as int, self.sid@);
        while self.table.len() <= n
            invariant
                self.inv() && self.marks() == old(self).marks() && self.first == old(self).first
                    && self.page == old(self).page && self.sid == old(self).sid && n < usize::MAX,
                page == self.page && sid == self.sid@,
            decreases n + 1 - self.table@.len(),
        {
            let ghost t = self.table@;
            self.table.push(None);
            proof {
                let u = self.table@;
                assert(u == t.push(None));
                assert forall|k: int| #[trigger] live(u, k) <==> live(t, k) by {
                    if 0 <= k < t.len() {
                        assert(u[k] == t[k]);
                    }
                }
                assert forall|k: int| #[trigger] live(u, k) implies as_was(t[k]->0, u[k]->0)
                    && t[k]->0.kids@ == u[k]->0.kids@ by {
                    assert(live(t, k) && u[k] == t[k]);
                }
                lemma_alike(t, self.table@, self.first@, page, sid);
            }
        }
        let hash = hash_bytes(tokens, 0, tokens.len());
        let equal = self.equal_of(up, tokens, hash);
        let kid = Kid { hash, page: n };
        let ghost (t, a) = (self.table@, self.first@);
        proof {
            lemma_marks(t);
            assert(!live(t, n as int)) by {
                assert(!marks_of(t).contains_key(n as int));
            }
            if let Some(b) = up {
                assert(marks_of(t).contains_key(b as int));
            }
        }
        let i: usize;
        match up {
            None => {
                i = lower(self.first.as_slice(), hash);
                self.first.insert(i, kid);
            },
            Some(b) => {
                let mut x = self.lift(b);
                i = lower(x.kids.as_slice(), hash);
                x.kids.insert(i, kid);
                self.table[b] = Some(x);
            },
        }
        let node = Node {
            mark,
            tokens: slice_to_vec(tokens),
            up,
            kids: Vec::new(),
            used: now,
            equal: (n, n),
            text,
        };
        self.table[n] = Some(node);
        proof {
            lemma_put((t, a), (self.table@, self.first@), page, sid, n as int, i as int, kid);
            assert(stood(self.table@, n as int) == Entry {
                mark,
                tokens: text@,
                before: number(up),
            });
        }
        self.joins(n, equal);
    }

    /// Takes the mark under `n` out of the table, to be changed and put back.
    fn lift(&mut self, n: usize) -> (x: Node<M>)
        requires
            live(old(self).table@, n as int),
        ensures
            x == old(self).table@[n as int]->0,
            final(self).table@ == old(self).table@.update(n as int, None),
            final(self).first == old(self).first && final(self).page == old(self).page
                && final(self).sid == old(self).sid,
    {
        match self.table[n].take() {
            Some(x) => x,
            None => vstd::pervasive::unreached(),
        }
    }

    /// Records `now` as the time of last use of the mark under `n` and of all marks before it.
    pub(crate) fn touch(&mut self, n: usize, now: u64)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
    {
        let mut at = Some(n);
        let mut left = self.table.len();
        while left > 0
            invariant
                self.same(old(self)),
            decreases left,
        {
            left -= 1;
            let Some(k) = at else {
                break;
            };
            if self.at(k).is_none() {
                break;
            }
            let ghost t = self.table@;
            let mut x = self.lift(k);
            x.used = now;
            at = x.up;
            self.table[k] = Some(x);
            proof {
                lemma_alike(t, self.table@, self.first@, self.page as int, self.sid@);
            }
        }
    }

    /// **Removes the mark under `n`, if none comes after it.** `None`: there is no such mark, or
    /// one comes after it, and nothing changed.
    pub(crate) fn take_end(&mut self, n: usize) -> (m: Option<M>)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).page() == old(self).page() && final(self).sid() == old(
                self,
            ).sid(),
            match m {
                Some(m) => {
                    &&& old(self).marks().contains_key(n as int) && old(self).marks()[n as int].mark
                        == m
                    &&& final(self).marks() == old(self).marks().remove(n as int)
                },
                None => *final(self) == *old(self),
            },
    {
        self.goes(n)
    }

    /// [`Nodes::take_end`], which also says why nothing was removed.
    fn goes(&mut self, n: usize) -> (m: Option<M>)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).page() == old(self).page() && final(self).sid() == old(
                self,
            ).sid(),
            match m {
                Some(m) => {
                    &&& old(self).marks().contains_key(n as int) && old(self).marks()[n as int].mark
                        == m
                    &&& final(self).marks() == old(self).marks().remove(n as int)
                },
                None => *final(self) == *old(self) && !(live(old(self).table@, n as int) && old(
                    self,
                ).table@[n as int]->0.kids@.len() == 0),
            },
    {
        let x = self.at(n)?;
        if !x.kids.is_empty() {
            return None;
        }
        let (up, equal) = (x.up, x.equal);
        let ghost (was, a, page, sid) = (self.table@, self.first@, self.page as int, self.sid@);
        // Close the ring of its equals without it.
        self.linked(equal.1, equal.0);
        let ghost t = self.table@;
        proof {
            lemma_marks(was);
            assert(marks_of(was).contains_key(n as int));
            assert(marks_of(was)[n as int] == stood(was, n as int));
            lemma_alike(was, t, a, page, sid);
            assert(live(t, n as int));
            lemma_open(t, a, page, sid, n as int);
            if let Some(b) = up {
                assert(live(t, b as int) && b != n);
            }
        }
        let x = self.lift(n);
        let i: usize;
        match up {
            None => {
                i = place_in(self.first.as_slice(), n);
                let _kid = self.first.remove(i);
            },
            Some(b) => {
                let mut o = self.lift(b);
                i = place_in(o.kids.as_slice(), n);
                let _kid = o.kids.remove(i);
                self.table[b] = Some(o);
            },
        }
        proof {
            lemma_take((t, a), (self.table@, self.first@), page, sid, n as int, i as int);
        }
        Some(x.mark)
    }

    /// **Removes the mark under `n` and all marks after it**, page by page from the ends, and
    /// appends them to `gone`. If there is no such mark, nothing is removed.
    pub(crate) fn take_subtree(&mut self, n: usize, gone: &mut Vec<M>)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).page() == old(self).page() && final(self).sid() == old(
                self,
            ).sid(),
            !final(self).marks().contains_key(n as int),
            final(gone)@.len() >= old(gone)@.len() && final(gone)@.subrange(
                0,
                old(gone)@.len() as int,
            ) == old(gone)@,
            went(
                old(self).marks(),
                final(self).marks(),
                final(gone)@.subrange(old(gone)@.len() as int, final(gone)@.len() as int),
            ),
    {
        let ghost (was, had) = (self.marks(), gone@);
        let ghost most = lemma_longest(self.table@);
        proof {
            lemma_none_went(was);
            lemma_marks(self.table@);
            assert(gone@.subrange(had.len() as int, gone@.len() as int) =~= Seq::<M>::empty());
        }
        if self.at(n).is_none() {
            assert(marks_of(self.table@).contains_key(n as int) <==> live(self.table@, n as int));
            return;
        }
        let mut at = n;
        let ghost mut far: nat = 0;
        loop
            invariant_except_break
                live(self.table@, at as int) && live(self.table@, n as int) && is_in_subtree(
                    self.marks(),
                    at as int,
                    n as int,
                    far,
                ),
            invariant
                self.inv() && self.page() == old(self).page() && self.sid() == old(self).sid(),
                forall|k: int| #[trigger]
                    live(self.table@, k) ==> self.table@[k]->0.text@.len() <= most,
                gone@.len() >= had.len() && gone@.subrange(0, had.len() as int) == had,
                went(was, self.marks(), gone@.subrange(had.len() as int, gone@.len() as int)),
            ensures
                self.inv() && self.page() == old(self).page() && self.sid() == old(self).sid(),
                !live(self.table@, n as int),
                gone@.len() >= had.len() && gone@.subrange(0, had.len() as int) == had,
                went(was, self.marks(), gone@.subrange(had.len() as int, gone@.len() as int)),
            decreases self.marks().dom().len(), most - self.table@[at as int]->0.text@.len(),
        {
            let ghost t = self.table@;
            proof {
                lemma_marks(t);
                lemma_open(t, self.first@, self.page as int, self.sid@, at as int);
            }
            let (up, next) = match self.at(at) {
                Some(x) => (
                    x.up,
                    x.kids.last().map(
                        |k: &Kid| -> (p: usize)
                            ensures
                                p == k.page,
                            { k.page },
                    ),
                ),
                None => vstd::pervasive::unreached(),
            };
            // First down to an end, and from there back.
            if let Some(k) = next {
                proof {
                    let ks = t[at as int]->0.kids@;
                    assert(ks[ks.len() - 1].page == k);
                    assert(live(t, k as int) && t[k as int]->0.up == Some(at));
                    lemma_open(t, self.first@, self.page as int, self.sid@, k as int);
                    assert(marks_of(t).contains_key(k as int));
                    assert(stood(t, k as int).before == Some(at as int));
                    far = far + 1;
                    assert(is_in_subtree(self.marks(), k as int, n as int, far));
                }
                at = k;
                continue;
            }
            let ghost (m0, g0) = (self.marks(), gone@);
            let taken = self.goes(at);
            let Some(m) = taken else { vstd::pervasive::unreached() };
            gone.push(m);
            proof {
                assert(m0.contains_key(at as int));
                let g = g0.subrange(had.len() as int, g0.len() as int);
                assert(m.numbered() == at);
                lemma_one_went(was, m0, g, m);
                assert(gone@.subrange(had.len() as int, gone@.len() as int) =~= g.push(m));
                assert(gone@.subrange(0, had.len() as int) =~= had);
                assert(self.marks() == m0.remove(at as int));
                lemma_marks(self.table@);
                assert forall|k: int| #[trigger]
                    live(self.table@, k) implies self.table@[k]->0.text@.len() <= most by {
                    assert(self.marks().contains_key(k));
                    assert(m0.contains_key(k) && m0[k] == self.marks()[k]);
                    assert(live(t, k));
                }
                assert(!self.marks().contains_key(at as int));
            }
            if at == n {
                break;
            }
            let Some(b) = up else {
                proof {
                    assert(m0[at as int].before is None);
                }
                vstd::pervasive::unreached()
            };
            proof {
                far = (far - 1) as nat;
                assert(m0[at as int].before == Some(b as int));
                assert(is_in_subtree(m0, b as int, n as int, far));
                assert forall|j: int| #[trigger] m0.contains_key(j) implies m0[j].before != Some(
                    at as int,
                ) by {
                    if j != at {
                        assert(self.marks().contains_key(j) && self.marks()[j] == m0[j]);
                        self.lemma_stood(j);
                    }
                }
                lemma_still_in_subtree(m0, at as int, b as int, n as int, far);
                assert(m0.contains_key(b as int));
                assert(self.marks().contains_key(b as int));
                assert forall|j: int| #[trigger] self.marks().contains_key(j) implies (
                self.marks()[j].before matches Some(c) ==> self.marks().contains_key(c)) by {
                    self.lemma_stood(j);
                }
                Self::lemma_top(self.marks(), b as int, n as int, far);
                assert(self.marks().contains_key(n as int));
            }
            at = b;
        }
        proof {
            lemma_marks(self.table@);
            assert(marks_of(self.table@).contains_key(n as int) <==> live(self.table@, n as int));
        }
    }

    /// If a mark is in the tree, so is every mark that it comes after.
    proof fn lemma_top(m: Map<int, Entry<M>>, k: int, n: int, far: nat)
        requires
            is_in_subtree(m, k, n, far) && m.contains_key(k),
            forall|j: int| #[trigger]
                m.contains_key(j) ==> (m[j].before matches Some(b) ==> m.contains_key(b)),
        ensures
            m.contains_key(n),
        decreases far,
    {
        if k != n {
            Self::lemma_top(m, m[k].before->0, n, (far - 1) as nat);
        }
    }

    /// **A path with the tokens of `text`**, within its first `upto` bytes: the mark at which it
    /// ends, and how many pages it has.
    ///
    /// Which path is taken is advice. `can` says of a mark whether its state, or its pages in the
    /// sliding-window stores, can be had. A request can continue after a mark if `can` accepts it
    /// and the `back - 1` marks before it, or all marks of its text if there are fewer. With `back`
    /// 0 it can continue after any mark. The path taken is the one whose farthest such mark is the
    /// farthest of all; of equally far marks, the one used last; and of the paths through that
    /// mark, the longest.
    pub(crate) fn look<F: Fn(&M) -> bool>(
        &self,
        text: &[u8],
        upto: usize,
        back: usize,
        can: F,
    ) -> (r: Way)
        requires
            self.inv() && upto <= text@.len(),
            forall|m: &M| #[trigger] can.requires((m,)),
        ensures
            r.pages <= r.known && r.known * self.page() <= upto,
            match r.last {
                None => r.pages == 0,
                Some(n) => self.marks().contains_key(n as int) && 0 < r.pages
                    && self.marks()[n as int].tokens == text@.subrange(0, r.pages * self.page()),
            },
    {
        let page = self.page;
        let ghost (t, w) = (self.table@, text@);
        proof {
            lemma_marks(t);
        }
        let mut ways: Vec<Step> = Vec::new();
        let mut like: Vec<usize> = Vec::new();
        self.alike(self.first.as_slice(), text, 0, upto, &mut like);
        assert(like@.len() > 0 ==> page <= upto) by {
            if like@.len() > 0 {
                assert(listed(self.first@, like@[0] as int));
            }
        }
        self.follow(
            Ghost((text@, upto)),
            None,
            like.as_slice(),
            0,
            Step { at: 0, row: 0, worth: Worth { good: 0, used: 0, len: page } },
            &mut ways,
        );
        let (mut known, mut parts): (usize, bool) = (0, !self.first.is_empty());
        let mut best: Option<(usize, Worth)> = None;
        // Each mark is visited at most once.
        let mut left = self.table.len();
        while left > 0
            invariant
                self.inv() && t == self.table@ && w == text@ && page == self.page && upto
                    <= w.len(),
                forall|m: &M| #[trigger] can.requires((m,)),
                forall|i: int|
                    0 <= i < ways@.len() ==> self.on_way(
                        (#[trigger] ways@[i]).at,
                        ways@[i].worth.len,
                        w,
                        upto,
                    ),
                known <= upto,
                best matches Some((n, b)) ==> self.on_way(n, b.len, w, upto) && b.len <= known,
            decreases left,
        {
            let Some(first) = ways.pop() else {
                break;
            };
            let mut s = first;
            let ghost had = left;
            loop
                invariant_except_break
                    0 < left,
                invariant
                    left <= had,
                    self.inv() && t == self.table@ && w == text@ && page == self.page && upto
                        <= w.len(),
                    forall|m: &M| #[trigger] can.requires((m,)),
                    forall|i: int|
                        0 <= i < ways@.len() ==> self.on_way(
                            (#[trigger] ways@[i]).at,
                            ways@[i].worth.len,
                            w,
                            upto,
                        ),
                    self.on_way(s.at, s.worth.len, w, upto),
                    known <= upto,
                    best matches Some((n, b)) ==> self.on_way(n, b.len, w, upto) && b.len <= known,
                ensures
                    self.on_way(s.at, s.worth.len, w, upto) && s.worth.len <= known,
                    forall|i: int|
                        0 <= i < ways@.len() ==> self.on_way(
                            (#[trigger] ways@[i]).at,
                            ways@[i].worth.len,
                            w,
                            upto,
                        ),
                    known <= upto,
                    best matches Some((n, b)) ==> self.on_way(n, b.len, w, upto) && b.len <= known,
                    left < had,
                decreases left,
            {
                left -= 1;
                let Some(x) = self.at(s.at) else { vstd::pervasive::unreached() };
                let len = s.worth.len;
                if len > known {
                    known = len;
                    parts = false;
                }
                s.row = if can(&x.mark) {
                    s.row.saturating_add(1)
                } else {
                    0
                };
                if s.row >= back || s.row == len / page {
                    s.worth = Worth { good: len, used: x.used, len };
                }
                like.clear();
                self.alike(x.kids.as_slice(), text, len, upto, &mut like);
                if like.is_empty() || left == 0 {
                    parts = parts || len == known && !x.kids.is_empty();
                    break;
                }
                let next = like[0];
                let worth = Worth { len: len + page, good: s.worth.good, used: s.worth.used };
                self.follow(
                    Ghost((text@, upto)),
                    Some(s.at),
                    like.as_slice(),
                    1,
                    Step { at: next, row: s.row, worth },
                    &mut ways,
                );
                proof {
                    self.lemma_next(Some(s.at), next, (len + page) as usize, w, upto);
                }
                s = Step { at: next, row: s.row, worth };
            }
            let better = match &best {
                Some((_, b)) => s.worth.beats(*b),
                None => true,
            };
            if better {
                best = Some((s.at, s.worth));
            }
        }
        let k = known / page;
        proof {
            lemma_fundamental_div_mod(known as int, page as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(page as int, k as int);
        }
        match best {
            Some((n, b)) => {
                proof {
                    assert(marks_of(t).contains_key(n as int));
                    lemma_fundamental_div_mod(b.len as int, page as int);
                    vstd::arithmetic::mul::lemma_mul_is_commutative(
                        page as int,
                        b.len as int / page as int,
                    );
                    lemma_div_is_ordered(b.len as int, known as int, page as int);
                    vstd::arithmetic::div_mod::lemma_div_non_zero(b.len as int, page as int);
                }
                Way { last: Some(n), pages: b.len / page, known: k, parts }
            },
            None => Way { last: None, pages: 0, known: k, parts },
        }
    }

    /// The mark under `n` is reached by the first `len` bytes of `w`.
    spec fn on_way(&self, n: usize, len: usize, w: Seq<u8>, upto: usize) -> bool {
        &&& live(self.table@, n as int) && self.table@[n as int]->0.text@ == w.subrange(
            0,
            len as int,
        )
        &&& self.page <= len <= upto && len as int % self.page as int == 0
    }

    /// So is the mark after it that has the next page's tokens.
    proof fn lemma_next(&self, up: Option<usize>, n: usize, len: usize, w: Seq<u8>, upto: usize)
        requires
            self.inv() && upto <= w.len() && self.page <= len <= upto,
            match up {
                None => len == self.page,
                Some(b) => self.on_way(b, (len - self.page) as usize, w, upto),
            },
            listed(children_of(self.table@, self.first@, up), n as int),
            live(self.table@, n as int) && self.table@[n as int]->0.tokens@ == w.subrange(
                len - self.page,
                len as int,
            ),
        ensures
            self.on_way(n, len, w, upto),
    {
        let (t, page) = (self.table@, self.page as int);
        let x = t[n as int]->0;
        lemma_open(t, self.first@, page, self.sid@, n as int);
        let ks = children_of(t, self.first@, up);
        if let Some(b) = up {
            lemma_open(t, self.first@, page, self.sid@, b as int);
        } else {
            lemma_kids_open(t, ks, up);
        }
        assert(kids_are(t, ks, up));
        let i = choose|i: int| 0 <= i < ks.len() && (#[trigger] ks[i]).page == n;
        assert(ks[i].page == n && x.up == up);
        assert(x.text@.len() == len);
        assert(x.text@ =~= w.subrange(0, len as int)) by {
            assert forall|k: int| 0 <= k < len implies x.text@[k] == w[k] by {
                if k < len - page {
                    assert(x.text@.subrange(0, len - page)[k] == w.subrange(0, len - page)[k]);
                } else {
                    assert(x.tokens@[k - (len - page)] == w.subrange(len - page, len as int)[k - (
                    len - page)]);
                }
            }
        }
    }

    /// Adds the marks of `like` from index `from` on to the paths still to follow, each with the
    /// values of `s`. `of`: the text, and how much of it the lookup covers.
    fn follow(
        &self,
        of: Ghost<(Seq<u8>, usize)>,
        up: Option<usize>,
        like: &[usize],
        from: usize,
        s: Step,
        ways: &mut Vec<Step>,
    )
        requires
            self.inv() && of@.1 <= of@.0.len() && from <= like@.len(),
            like@.len() > 0 ==> self.page <= s.worth.len <= of@.1,
            0 < self.page,
            match up {
                None => s.worth.len == self.page,
                Some(b) => like@.len() > 0 ==> self.on_way(
                    b,
                    (s.worth.len - self.page) as usize,
                    of@.0,
                    of@.1,
                ),
            },
            forall|i: int|
                0 <= i < like@.len() ==> listed(
                    children_of(self.table@, self.first@, up),
                    (#[trigger] like@[i]) as int,
                ) && live(self.table@, like@[i] as int) && self.table@[like@[i] as int]->0.tokens@
                    == of@.0.subrange(s.worth.len - self.page, s.worth.len as int),
            forall|i: int|
                0 <= i < old(ways)@.len() ==> self.on_way(
                    (#[trigger] old(ways)@[i]).at,
                    old(ways)@[i].worth.len,
                    of@.0,
                    of@.1,
                ),
        ensures
            forall|i: int|
                0 <= i < final(ways)@.len() ==> self.on_way(
                    (#[trigger] final(ways)@[i]).at,
                    final(ways)@[i].worth.len,
                    of@.0,
                    of@.1,
                ),
    {
        let mut i = from;
        while i < like.len()
            invariant
                self.inv() && of@.1 <= of@.0.len() && i <= like@.len(),
                like@.len() > 0 ==> self.page <= s.worth.len <= of@.1,
                match up {
                    None => s.worth.len == self.page,
                    Some(b) => like@.len() > 0 ==> self.on_way(
                        b,
                        (s.worth.len - self.page) as usize,
                        of@.0,
                        of@.1,
                    ),
                },
                forall|i: int|
                    0 <= i < like@.len() ==> listed(
                        children_of(self.table@, self.first@, up),
                        (#[trigger] like@[i]) as int,
                    ) && live(self.table@, like@[i] as int)
                        && self.table@[like@[i] as int]->0.tokens@ == of@.0.subrange(
                        s.worth.len - self.page,
                        s.worth.len as int,
                    ),
                forall|i: int|
                    0 <= i < ways@.len() ==> self.on_way(
                        (#[trigger] ways@[i]).at,
                        ways@[i].worth.len,
                        of@.0,
                        of@.1,
                    ),
            decreases like@.len() - i,
        {
            proof {
                self.lemma_next(up, like@[i as int], s.worth.len, of@.0, of@.1);
            }
            ways.push(Step { at: like[i], row: s.row, worth: s.worth });
            i += 1;
        }
    }

    /// The next mark with the same tokens as the one under `n`. Following it repeatedly visits
    /// every such mark and returns to `n`. `None`: there is no other. Advice.
    pub(crate) fn next_equal(&self, n: usize) -> (e: Option<usize>) {
        let (next, _) = self.at(n)?.equal;
        if next == n {
            None
        } else {
            Some(next)
        }
    }

    /// A mark with the page `tokens` after the same text as that of the mark under `up`: either
    /// right after `up`, where a new mark with these tokens is to be inserted, or after an equal of
    /// `up`. `None`: none was found.
    fn equal_of(&self, up: Option<usize>, tokens: &[u8], hash: u64) -> (e: Option<usize>) {
        let Some(b) = up else {
            return self.same_page(self.first.as_slice(), tokens, hash);
        };
        let mut at = b;
        let mut left = self.table.len();
        while left > 0
            decreases left,
        {
            left -= 1;
            let x = self.at(at)?;
            if let Some(e) = self.same_page(x.kids.as_slice(), tokens, hash) {
                return Some(e);
            }
            at = x.equal.0;
            if at == b {
                break;
            }
        }
        None
    }

    /// One of `ks` whose page has the tokens `tokens`.
    fn same_page(&self, ks: &[Kid], tokens: &[u8], hash: u64) -> (e: Option<usize>) {
        let mut i = lower(ks, hash);
        while i < ks.len() && ks[i].hash == hash
            decreases ks@.len() - i,
        {
            if let Some(x) = self.at(ks[i].page) {
                if same_bytes(x.tokens.as_slice(), tokens) {
                    return Some(ks[i].page);
                }
            }
            i += 1;
        }
        None
    }

    /// Puts the mark under `n` into the ring after the one under `e`. Without `e` it stays alone.
    fn joins(&mut self, n: usize, e: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
    {
        let Some(e) = e else {
            return;
        };
        let next = match self.at(e) {
            Some(x) => x.equal.0,
            None => {
                return;
            },
        };
        let ghost (t, a, page, sid) = (self.table@, self.first@, self.page as int, self.sid@);
        self.linked(e, n);
        let ghost u = self.table@;
        self.linked(n, next);
        proof {
            lemma_alike(t, u, a, page, sid);
            lemma_alike(u, self.table@, a, page, sid);
        }
    }

    /// Makes `b` the one right after `a` in the ring.
    fn linked(&mut self, a: usize, b: usize)
        ensures
            alike(old(self).table@, final(self).table@) && final(self).first == old(self).first
                && final(self).page == old(self).page && final(self).sid == old(self).sid,
    {
        if self.at(a).is_some() {
            let mut x = self.lift(a);
            x.equal = (b, x.equal.1);
            self.table[a] = Some(x);
        }
        if self.at(b).is_some() {
            let mut x = self.lift(b);
            x.equal = (x.equal.0, a);
            self.table[b] = Some(x);
        }
    }

    /// Appends to `out` those of `ks` whose page has the tokens of `text` at `at`, if a whole page
    /// from `at` on lies within `upto`.
    fn alike(&self, ks: &[Kid], text: &[u8], at: usize, upto: usize, out: &mut Vec<usize>)
        requires
            self.inv() && at <= upto <= text@.len(),
        ensures
            final(out)@.len() >= old(out)@.len() && final(out)@.subrange(0, old(out)@.len() as int)
                == old(out)@,
            final(out)@.len() > old(out)@.len() ==> at + self.page <= upto,
            forall|i: int|
                old(out)@.len() <= i < final(out)@.len() ==> listed(
                    ks@,
                    (#[trigger] final(out)@[i]) as int,
                ) && live(self.table@, final(out)@[i] as int)
                    && self.table@[final(out)@[i] as int]->0.tokens@ == text@.subrange(
                    at as int,
                    at + self.page,
                ),
    {
        if upto - at < self.page || ks.is_empty() {
            assert(out@.subrange(0, old(out)@.len() as int) =~= old(out)@);
            return;
        }
        let want = slice_subrange(text, at, at + self.page);
        // Nearly every page of an answer has a single mark after it. Comparing its tokens directly
        // is then faster than hashing them.
        let (mut i, h) = if ks.len() == 1 {
            (0, ks[0].hash)
        } else {
            let h = hash_bytes(want, 0, want.len());
            (lower(ks, h), h)
        };
        let ghost had = out@;
        proof {
            assert(out@.subrange(0, had.len() as int) =~= had);
        }
        while i < ks.len() && ks[i].hash == h
            invariant
                want@ == text@.subrange(at as int, at + self.page) && at + self.page <= upto,
                out@.len() >= had.len() && out@.subrange(0, had.len() as int) == had,
                forall|j: int|
                    had.len() <= j < out@.len() ==> listed(ks@, (#[trigger] out@[j]) as int)
                        && live(self.table@, out@[j] as int)
                        && self.table@[out@[j] as int]->0.tokens@ == want@,
            decreases ks@.len() - i,
        {
            if let Some(x) = self.at(ks[i].page) {
                if same_bytes(x.tokens.as_slice(), want) {
                    proof {
                        assert(ks@[i as int].page == ks[i as int].page);
                        assert(listed(ks@, ks@[i as int].page as int));
                    }
                    out.push(ks[i].page);
                    assert(out@.subrange(0, had.len() as int) =~= had);
                }
            }
            i += 1;
        }
    }
}

} // verus!
#[cfg(test)]
#[path = "nodes_tests.rs"]
mod tests;
