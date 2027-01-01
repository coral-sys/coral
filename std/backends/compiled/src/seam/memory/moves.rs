//! **How the memory moves, for proofs**: each change that a launch, an upload or a read makes to
//! the map, the list and the table, one by one, and why the invariant holds after it.
//!
//! The owner of the values moves in between. So each move says which values it may change: those
//! that the entry names which it takes away or replaces.
#[cfg(verus_keep_ghost)]
use super::view::*;
#[cfg(verus_keep_ghost)]
use super::{Laid, LaidArray};
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- which values are named
/// Entry `n` of the table names the value `x`.
#[verifier::opaque]
pub(super) open spec fn names_at(laid: Map<u64, Laid>, n: u64, x: DeviceValue) -> bool {
    exists|p: ValuePlace| p.id == n && #[trigger] value_at(laid, p) == Some(x)
}

/// **The two owners have the same for every value but those that entry `n` names.** The one may
/// have fewer values or other bytes for these.
#[verifier::opaque]
pub(super) open spec fn same_but_at(
    o: OwnerView,
    o2: OwnerView,
    laid: Map<u64, Laid>,
    n: u64,
) -> bool {
    &&& o2.chips == o.chips
    &&& forall|x: DeviceValue| #[trigger]
        o.values.contains_key(x) && !names_at(laid, n, x) ==> o2.values.contains_key(x)
            && o2.values[x] == o.values[x]
}

/// What stands at a place is said by its entry alone.
proof fn lemma_place_alone(laid: Map<u64, Laid>, laid2: Map<u64, Laid>, p: ValuePlace)
    requires
        laid.contains_key(p.id) <==> laid2.contains_key(p.id),
        laid.contains_key(p.id) ==> laid[p.id] == laid2[p.id],
    ensures
        value_at(laid, p) == value_at(laid2, p),
{
    reveal(value_at);
}

/// A place that names a value is one of the table.
proof fn lemma_place_there(laid: Map<u64, Laid>, p: ValuePlace)
    ensures
        value_at(laid, p) is Some ==> laid.contains_key(p.id),
{
    reveal(value_at);
}

/// A smaller table names no value twice either.
pub(super) proof fn lemma_once_fewer(laid: Map<u64, Laid>, laid2: Map<u64, Laid>)
    requires
        values_once(laid),
        laid2.submap_of(laid),
    ensures
        values_once(laid2),
        forall|x: DeviceValue| #[trigger] names_value(laid2, x) ==> names_value(laid, x),
{
    assert forall|p: ValuePlace| (#[trigger] value_at(laid2, p)) is Some implies value_at(laid, p)
        == value_at(laid2, p) by {
        lemma_place_there(laid2, p);
        assert(laid2.dom().contains(p.id));
        lemma_place_alone(laid, laid2, p);
    }
    assert(values_once(laid2)) by {
        reveal(values_once);
        assert forall|p: ValuePlace, q: ValuePlace|
            (#[trigger] value_at(laid2, p)) is Some && value_at(laid2, p) == #[trigger] value_at(
                laid2,
                q,
            ) implies p == q by {
            assert(value_at(laid, p) == value_at(laid2, p));
            assert(value_at(laid, q) == value_at(laid2, q));
        }
    }
    reveal(names_value);
}

/// **An entry whose values the table does not name yet** may come into it.
pub(super) proof fn lemma_once_more(laid: Map<u64, Laid>, n: u64, it: Laid)
    requires
        values_once(laid),
        !laid.contains_key(n),
        values_once(Map::empty().insert(n, it)),
        forall|x: DeviceValue| #[trigger]
            names_value(Map::empty().insert(n, it), x) ==> !names_value(laid, x),
    ensures
        values_once(laid.insert(n, it)),
{
    let (one, all) = (Map::<u64, Laid>::empty().insert(n, it), laid.insert(n, it));
    assert forall|p: ValuePlace| (#[trigger] value_at(all, p)) is Some implies value_at(all, p) == (
    if p.id == n {
        value_at(one, p)
    } else {
        value_at(laid, p)
    }) by {
        lemma_place_there(all, p);
        if p.id == n {
            lemma_place_alone(all, one, p);
        } else {
            lemma_place_alone(all, laid, p);
        }
    }
    reveal(values_once);
    assert forall|p: ValuePlace, q: ValuePlace|
        (#[trigger] value_at(all, p)) is Some && value_at(all, p) == #[trigger] value_at(
            all,
            q,
        ) implies p == q by {
        let x = value_at(all, p)->0;
        if p.id == n && q.id != n {
            assert(names_value(one, x) && names_value(laid, x)) by {
                reveal(names_value);
                assert(value_at(one, p) == Some(x));
                assert(value_at(laid, q) == Some(x));
            }
        } else if p.id != n && q.id == n {
            assert(names_value(one, x) && names_value(laid, x)) by {
                reveal(names_value);
                assert(value_at(one, q) == Some(x));
                assert(value_at(laid, p) == Some(x));
            }
        }
    }
}

// ---------------------------------------------------------------- an entry goes
/// **An entry leaves the table and its values are given up**: every other entry holds what it held,
/// since no value stands at two places.
pub(super) proof fn lemma_entry_goes(
    o: OwnerView,
    o2: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    n: u64,
)
    requires
        tells(t) && list_right(t),
        entries_hold(o, t, laid),
        values_once(laid),
        laid.contains_key(n),
        same_but_at(o, o2, laid, n),
    ensures
        entries_hold(o2, t, laid.remove(n)),
        values_once(laid.remove(n)),
{
    let less = laid.remove(n);
    lemma_once_fewer(laid, less);
    reveal(entries_hold);
    assert forall|i: int| #![trigger t.ids[i]] 0 <= i < t.ids.len() implies entry_holds(
        o2,
        t,
        less,
        i,
    ) by {
        if t.ids[i] is Some && less.contains_key((t.ids[i]->0).0) {
            let m = (t.ids[i]->0).0;
            assert(holds_all(o, laid[m], t.laid[i]));
            lemma_others_stay(o, o2, laid, n, m, t.laid[i]);
        }
    }
}

/// Entry `m` holds what it held when the values of entry `n` alone change.
proof fn lemma_others_stay(
    o: OwnerView,
    o2: OwnerView,
    laid: Map<u64, Laid>,
    n: u64,
    m: u64,
    a: LaidBytes,
)
    requires
        values_once(laid),
        laid.contains_key(m),
        m != n,
        holds_all(o, laid[m], a),
        same_but_at(o, o2, laid, n),
    ensures
        holds_all(o2, laid[m], a),
{
    reveal(same_but_at);
    assert forall|p: ValuePlace|
        p.id == m && (#[trigger] value_at(laid, p)) is Some implies o2.values.contains_key(
        value_at(laid, p)->0,
    ) && o2.values[value_at(laid, p)->0] == o.values[value_at(laid, p)->0] by {
        let x = value_at(laid, p)->0;
        assert(!names_at(laid, n, x)) by {
            reveal(names_at);
            reveal(values_once);
        }
        lemma_entry_owned(o, laid, m, a, p);
    }
    lemma_entry_stays(o, o2, laid, m, a);
}

/// The values that an entry names are the owner's.
pub(super) proof fn lemma_entry_owned(
    o: OwnerView,
    laid: Map<u64, Laid>,
    n: u64,
    a: LaidBytes,
    p: ValuePlace,
)
    requires
        laid.contains_key(n),
        holds_all(o, laid[n], a),
        p.id == n,
        value_at(laid, p) is Some,
    ensures
        o.values.contains_key(value_at(laid, p)->0),
{
    reveal(value_at);
    reveal(holds_all);
    reveal(values_hold);
    match laid[n] {
        Laid::Array(LaidArray { values, .. }) => {
            assert(o.values.contains_key(values@[p.at].1));
        },
        Laid::Host { cuts, .. } => {
            reveal(cut_holds);
            let c = cuts@[p.cut->0];
            assert(cut_holds(o, c, a));
            assert(o.values.contains_key(c.values@[p.at].1));
        },
    }
}

// ---------------------------------------------------------------- something is laid
/// **One thing is laid over the others.** The list has one array more, and the table an entry for
/// it. The numbers without a byte are still in the table: `lemma_entry_goes` takes them out one by
/// one.
pub(super) proof fn lemma_laid_over(
    o: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    of: Owned,
    a: LaidBytes,
    it: Laid,
)
    requires
        memory_right(o, t, laid),
        t.map.is_new(of.id),
        a.at == range_of(t.dev, of),
        laid_whole(a),
        holds_all(o, it, a),
        values_once(Map::empty().insert(of.id.0, it)),
        forall|x: DeviceValue| #[trigger]
            names_value(Map::empty().insert(of.id.0, it), x) ==> !names_value(laid, x),
    ensures
        !laid.contains_key(of.id.0),
        tells(t.with(view_laid(t.map, of), a, Some(of.id))),
        list_right(t.with(view_laid(t.map, of), a, Some(of.id))),
        entries_hold(o, t.with(view_laid(t.map, of), a, Some(of.id)), laid.insert(of.id.0, it)),
        values_once(laid.insert(of.id.0, it)),
{
    let t2 = t.with(view_laid(t.map, of), a, Some(of.id));
    reveal(memory_right);
    lemma_new_not_there(t, laid, of.id);
    lemma_lay_told(t, a, of);
    lemma_list_longer(t, view_laid(t.map, of), a, of.id);
    lemma_once_more(laid, of.id.0, it);
    reveal(entries_hold);
    reveal(list_right);
    let all = laid.insert(of.id.0, it);
    assert forall|i: int| #![trigger t2.ids[i]] 0 <= i < t2.ids.len() implies entry_holds(
        o,
        t2,
        all,
        i,
    ) by {
        if i < t.ids.len() {
            assert(t2.ids[i] == t.ids[i] && t2.laid[i] == t.laid[i]);
            if t.ids[i] is Some {
                lemma_old_number(t, i, of.id);
            }
        }
    }
}

/// A new number is not in the table.
pub(super) proof fn lemma_new_not_there(t: ToldRanges, laid: Map<u64, Laid>, id: LaidId)
    requires
        tells(t) && list_right(t),
        numbers_right(t, laid),
        t.map.is_new(id),
    ensures
        !laid.contains_key(id.0),
{
    if laid.contains_key(id.0) {
        assert(lives(t.map.of, LaidId(id.0))) by {
            reveal(numbers_right);
        }
        let i = lemma_place_of(t, LaidId(id.0));
        assert(t.laid.len() == t.ids.len()) by {
            reveal(list_right);
        }
        lemma_old_number(t, i, id);
    }
}

/// A new number is none of the list's.
proof fn lemma_old_number(t: ToldRanges, i: int, id: LaidId)
    requires
        tells(t) && list_right(t),
        0 <= i < t.ids.len(),
        t.ids[i] is Some,
        t.map.is_new(id),
    ensures
        (t.ids[i]->0).0 != id.0,
{
    reveal(tells);
    reveal(ids_rise);
    assert(!t.map.is_new(t.ids[i]->0));
}

/// The list stays right with one array more that has a number.
proof fn lemma_list_longer(t: ToldRanges, v2: RangeView, a: LaidBytes, id: LaidId)
    requires
        list_right(t),
        laid_whole(a),
    ensures
        list_right(t.with(v2, a, Some(id))),
{
    reveal(list_right);
    let t2 = t.with(v2, a, Some(id));
    assert forall|i: int| 0 <= i < t2.ids.len() implies ((#[trigger] t2.ids[i]) is None <==> i
        == 0) by {
        if i < t.ids.len() {
            assert(t2.ids[i] == t.ids[i]);
        }
    }
    assert forall|i: int| 0 <= i < t2.laid.len() implies laid_whole(#[trigger] t2.laid[i]) by {
        if i < t.laid.len() {
            assert(t2.laid[i] == t.laid[i]);
        }
    }
}

} // verus!
