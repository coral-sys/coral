//! **Lists of request slots**: that none is in one twice, and what stays of that when one goes or
//! comes.
use super::*;

verus! {

/// The place of `s` in `l`, if it is one of them.
pub(super) proof fn lemma_where(l: Seq<u16>, s: int) -> (i: int)
    requires
        among(l, s),
    ensures
        0 <= i < l.len() && l[i] == s,
{
    choose|i: int| 0 <= i < l.len() && #[trigger] l[i] == s
}

/// What the list has without its last entry, the whole list has.
pub(super) proof fn lemma_in_front(l: Seq<u16>, x: u16)
    requires
        l.len() > 0 && l.drop_last().contains(x),
    ensures
        l.contains(x),
{
    let k = choose|k: int| 0 <= k < l.drop_last().len() && l.drop_last()[k] == x;
    assert(l[k] == x);
}

/// A list without repeats has no more entries than there are request slots.
pub(super) proof fn lemma_no_more(l: Seq<u16>, n: nat)
    requires
        each_once(l, n),
    ensures
        l.len() <= n,
    decreases n,
{
    if n > 0 && among(l, n - 1) {
        let p = choose|p: int| 0 <= p < l.len() && #[trigger] l[p] == n - 1;
        let k = l.remove(p);
        assert forall|i: int| 0 <= i < k.len() implies #[trigger] k[i] == l[if i < p {
            i
        } else {
            i + 1
        }] by {}
        assert(each_once(k, (n - 1) as nat)) by {
            assert forall|i: int| 0 <= i < k.len() implies (#[trigger] k[i]) < n - 1 by {
                let x = if i < p {
                    i
                } else {
                    i + 1
                };
                assert(l[x] != l[p]);
            }
        }
        lemma_no_more(k, (n - 1) as nat);
    } else if n > 0 {
        assert forall|i: int| 0 <= i < l.len() implies (#[trigger] l[i]) < n - 1 by {
            assert(l[i] == n - 1 ==> among(l, n - 1));
        }
        lemma_no_more(l, (n - 1) as nat);
    } else if l.len() > 0 {
        assert(l[0] < n);
    }
}

/// Removing the entry at `p` by moving the last one into its place keeps the list without repeats;
/// the others stay where they were.
pub(super) proof fn lemma_one_out(l: Seq<u16>, p: int, n: nat)
    requires
        each_once(l, n) && 0 <= p < l.len(),
    ensures
        ({
            let k = l.update(p, l.last()).drop_last();
            each_once(k, n) && !among(k, l[p] as int) && (forall|s: int|
                s != l[p] ==> #[trigger] among(k, s) == among(l, s))
        }),
{
    let k = l.update(p, l.last()).drop_last();
    let m = l.len() - 1;
    assert forall|i: int| 0 <= i < k.len() implies #[trigger] k[i] == l[if i == p {
        m
    } else {
        i
    }] by {}
    assert forall|s: int| s != l[p] implies #[trigger] among(k, s) == among(l, s) by {
        if among(k, s) {
            let i = choose|i: int| 0 <= i < k.len() && #[trigger] k[i] == s;
            assert(l[if i == p {
                m
            } else {
                i
            }] == s);
        }
        if among(l, s) {
            let i = choose|i: int| 0 <= i < l.len() && #[trigger] l[i] == s;
            assert(k[if i == m {
                p
            } else {
                i
            }] == s);
        }
    }
    if among(k, l[p] as int) {
        let i = choose|i: int| 0 <= i < k.len() && #[trigger] k[i] == l[p];
        assert(l[if i == p {
            m
        } else {
            i
        }] == l[p]);
    }
}

/// Appending an entry that is not in the list keeps the list without repeats.
pub(super) proof fn lemma_one_in(l: Seq<u16>, s: u16, n: nat)
    requires
        each_once(l, n) && s < n && !among(l, s as int),
    ensures
        each_once(l.push(s), n),
        forall|x: int| #[trigger] among(l.push(s), x) == (among(l, x) || x == s),
{
    let k = l.push(s);
    assert(k[l.len() as int] == s);
    assert forall|x: int| #[trigger] among(k, x) == (among(l, x) || x == s) by {
        if among(l, x) {
            let i = choose|i: int| 0 <= i < l.len() && #[trigger] l[i] == x;
            assert(k[i] == x);
        }
        if among(k, x) && x != s {
            let i = choose|i: int| 0 <= i < k.len() && #[trigger] k[i] == x;
            assert(l[i] == x);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < k.len() implies (#[trigger] k[i]) != (
    #[trigger] k[j]) by {
        if j == l.len() {
            assert(l[i] != s) by {
                if l[i] == s {
                    assert(among(l, s as int));
                }
            }
        }
    }
}

/// `none_live_or_free` still holds after a request leaves request slot `s`
/// (`RequestSlotTable::leave`), if `s` is not in the list.
pub(super) proof fn lemma_left_on(
    l: Seq<u16>,
    was: RequestSlotTable<()>,
    now: RequestSlotTable<()>,
    s: u16,
)
    requires
        each_once(l, was.request_slots()) && none_live_or_free(l, was) && was.row(s as int).live,
        !now.row(s as int).live && !now.free().contains(s) && now.free() == was.free(),
        forall|x: int|
            0 <= x < was.request_slots() && x != s ==> (#[trigger] now.row(x)).live == was.row(
                x,
            ).live,
    ensures
        forall|i: int| 0 <= i < l.len() ==> #[trigger] l[i] != s,
        none_live_or_free(l, now),
{
}

/// `none_live_or_free` still holds after a request slot `s` that is not in the list becomes free
/// (`RequestSlotTable::freed`).
pub(super) proof fn lemma_left_freed(
    l: Seq<u16>,
    was: RequestSlotTable<()>,
    now: RequestSlotTable<()>,
    s: u16,
)
    requires
        each_once(l, was.request_slots()) && none_live_or_free(l, was) && now.free()
            == was.free().push(s),
        forall|i: int| 0 <= i < l.len() ==> #[trigger] l[i] != s,
        forall|x: int| 0 <= x < was.request_slots() ==> #[trigger] now.row(x) == was.row(x),
    ensures
        none_live_or_free(l, now),
{
    assert forall|i: int| 0 <= i < l.len() implies !now.row((#[trigger] l[i]) as int).live
        && !now.free().contains(l[i]) by {
        let f = now.free();
        if f.contains(l[i]) {
            let k = choose|k: int| 0 <= k < f.len() && f[k] == l[i];
            assert(k < was.free().len() && was.free()[k] == l[i]);
        }
    }
}

} // verus!
