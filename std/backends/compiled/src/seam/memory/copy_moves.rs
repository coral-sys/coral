//! **How a copy of the host's moves, for proofs**: arrays are cut out of it and given up again, and
//! an upload writes into it. And which numbers are in the table once something was laid.
#[cfg(verus_keep_ghost)]
use super::moves::*;
#[cfg(verus_keep_ghost)]
use super::view::*;
#[cfg(verus_keep_ghost)]
use super::{CutArray, Laid};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// **The table after something was laid**, once the numbers `gone` are out of it: an entry for each
/// number that has a byte.
pub(super) proof fn lemma_numbers_laid(
    t: ToldRanges,
    laid: Map<u64, Laid>,
    laid2: Map<u64, Laid>,
    of: Owned,
    gone: Seq<LaidId>,
)
    requires
        numbers_right(t, laid),
        of.len > 0,
        forall|id: LaidId| #[trigger]
            gone.contains(id) <==> lives(t.map.of, id) && !lives(view_laid(t.map, of).of, id),
        forall|n: u64| #[trigger]
            laid2.contains_key(n) <==> (n == of.id.0 || laid.contains_key(n)) && !gone.contains(
                LaidId(n),
            ),
    ensures
        forall|t2: ToldRanges|
            t2.map == view_laid(t.map, of) ==> #[trigger] numbers_right(t2, laid2),
{
    let v2 = view_laid(t.map, of);
    reveal(numbers_right);
    assert(lives(v2.of, of.id)) by {
        reveal(lives);
        assert(v2.of.contains_key(of.at as int) && v2.of[of.at as int] == of);
    }
    assert forall|n: u64| #[trigger] laid2.contains_key(n) <==> lives(v2.of, LaidId(n)) by {
        let id = LaidId(n);
        if n != of.id.0 && lives(v2.of, id) {
            assert(lives(t.map.of, id)) by {
                reveal(lives);
                let y = choose|y: int| #[trigger] v2.of.contains_key(y) && v2.of[y].id == id;
                assert(t.map.of.contains_key(y) && t.map.of[y] == v2.of[y]);
            }
        }
        assert(laid.contains_key(n) <==> lives(t.map.of, id));
    }
}

/// **A copy with other cuts of the same bytes** is as right as before, if each cut holds its part
/// and none of their values stands twice.
pub(super) proof fn lemma_other_cuts(
    o: OwnerView,
    o2: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    n: u64,
    it: Laid,
)
    requires
        memory_right(o, t, laid),
        laid.contains_key(n),
        laid[n] matches Laid::Host { bytes: had, .. } && it matches Laid::Host { bytes: has, .. }
            && has@ == had@,
        forall|i: int|
            0 <= i < t.ids.len() && #[trigger] t.ids[i] == Some(LaidId(n)) ==> holds_all(
                o2,
                it,
                t.laid[i],
            ),
        same_but_at(o, o2, laid, n),
        values_once(laid.insert(n, it)),
    ensures
        memory_right(o2, t, laid.insert(n, it)),
{
    let all = laid.insert(n, it);
    reveal(memory_right);
    lemma_entry_goes(o, o2, t, laid, n);
    assert(numbers_right(t, all)) by {
        reveal(numbers_right);
    }
    assert(entries_hold(o2, t, all)) by {
        reveal(entries_hold);
        assert forall|i: int| #![trigger t.ids[i]] 0 <= i < t.ids.len() implies entry_holds(
            o2,
            t,
            all,
            i,
        ) by {
            if t.ids[i] is Some && (t.ids[i]->0).0 == n {
                assert(t.ids[i] == Some(LaidId(n)));
            }
        }
    }
}

/// The place that a value had before cut `c` of copy `n` went: the cuts behind it moved up by one.
spec fn before_it_went(n: u64, c: int, p: ValuePlace) -> ValuePlace {
    if p.id == n && p.cut is Some && p.cut->0 >= c {
        ValuePlace { cut: Some(p.cut->0 + 1), ..p }
    } else {
        p
    }
}

/// What stands at a place once cut `c` went stood before at another, which was not in that cut.
proof fn lemma_place_before(
    laid: Map<u64, Laid>,
    n: u64,
    bytes: Vec<u8>,
    cuts: Vec<CutArray>,
    fewer: Vec<CutArray>,
    c: int,
    p: ValuePlace,
)
    requires
        laid.contains_key(n) && laid[n] == (Laid::Host { bytes, cuts }),
        0 <= c < cuts@.len(),
        fewer@ == cuts@.remove(c),
        value_at(laid.insert(n, Laid::Host { bytes, cuts: fewer }), p) is Some,
    ensures
        value_at(laid, before_it_went(n, c, p)) == value_at(
            laid.insert(n, Laid::Host { bytes, cuts: fewer }),
            p,
        ),
        p.id == n ==> before_it_went(n, c, p).cut != Some(c),
{
    reveal(value_at);
    if p.id == n {
        let k = p.cut->0;
        assert(p.cut is Some && 0 <= k < fewer@.len());
        assert(fewer@[k] == cuts@[if k < c {
            k
        } else {
            k + 1
        }]);
    }
}

/// One cut less: no value stands twice, and what is left is not named by the cut that went.
pub(super) proof fn lemma_once_cut_less(
    laid: Map<u64, Laid>,
    n: u64,
    bytes: Vec<u8>,
    cuts: Vec<CutArray>,
    fewer: Vec<CutArray>,
    c: int,
)
    requires
        values_once(laid),
        laid.contains_key(n) && laid[n] == (Laid::Host { bytes, cuts }),
        0 <= c < cuts@.len(),
        fewer@ == cuts@.remove(c),
    ensures
        values_once(laid.insert(n, Laid::Host { bytes, cuts: fewer })),
        forall|k: int|
            0 <= k < cuts@[c].values@.len() ==> !names_value(
                laid.insert(n, Laid::Host { bytes, cuts: fewer }),
                (#[trigger] cuts@[c].values@[k]).1,
            ),
{
    let all = laid.insert(n, Laid::Host { bytes, cuts: fewer });
    assert(values_once(all)) by {
        reveal(values_once);
        assert forall|p: ValuePlace, q: ValuePlace|
            (#[trigger] value_at(all, p)) is Some && value_at(all, p) == #[trigger] value_at(
                all,
                q,
            ) implies p == q by {
            lemma_place_before(laid, n, bytes, cuts, fewer, c, p);
            lemma_place_before(laid, n, bytes, cuts, fewer, c, q);
            assert(before_it_went(n, c, p) == before_it_went(n, c, q));
        }
    }
    assert forall|k: int| 0 <= k < cuts@[c].values@.len() implies !names_value(
        all,
        (#[trigger] cuts@[c].values@[k]).1,
    ) by {
        let x = cuts@[c].values@[k].1;
        let own = ValuePlace { id: n, cut: Some(c), at: k };
        assert(value_at(laid, own) == Some(x)) by {
            reveal(value_at);
        }
        if names_value(all, x) {
            reveal(names_value);
            let p = choose|p: ValuePlace| #[trigger] value_at(all, p) == Some(x);
            lemma_place_before(laid, n, bytes, cuts, fewer, c, p);
            reveal(values_once);
            assert(before_it_went(n, c, p) == own);
        }
    }
}

/// The array `a` with the bytes `new` written over it from byte `from` on.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn written(a: LaidBytes, from: int, new: Seq<u8>) -> LaidBytes {
    LaidBytes {
        bytes: Seq::new(
            a.bytes.len(),
            |k: int|
                if from <= k < from + new.len() {
                    new[k - from]
                } else {
                    a.bytes[k]
                },
        ),
        ..a
    }
}

/// Which array is the newest is said by the ranges alone.
pub(super) proof fn lemma_newest_by_ranges(laid: Seq<LaidBytes>, laid2: Seq<LaidBytes>, x: Addr)
    requires
        laid.len() == laid2.len(),
        forall|i: int| 0 <= i < laid.len() ==> (#[trigger] laid[i]).at == laid2[i].at,
    ensures
        newest(laid, x) == newest(laid2, x),
{
    lemma_newest(laid, x);
    match newest(laid, x) {
        Some(i) => {
            assert(laid[i].at == laid2[i].at);
            assert forall|j: int| i < j < laid2.len() implies !covers(#[trigger] laid2[j], x) by {
                assert(laid[j].at == laid2[j].at);
            }
            lemma_newest_is(laid2, x, i);
        },
        None => {
            lemma_newest(laid2, x);
            if let Some(i) = newest(laid2, x) {
                assert(laid[i].at == laid2[i].at);
            }
        },
    }
}

/// **To write into an array over bytes of which it is the newest is to lay them over it**: the
/// memory is the same either way.
pub(super) proof fn lemma_written_is_laid(laid: Seq<LaidBytes>, i: int, from: int, new: LaidBytes)
    requires
        0 <= i < laid.len(),
        laid_whole(laid[i]) && laid_whole(new),
        0 <= from && from + new.at.len <= laid[i].at.len,
        new.at.device == laid[i].at.device && new.at.base == laid[i].at.base + from,
        forall|x: Addr| #[trigger] covers(new, x) ==> newest(laid, x) == Some(i),
    ensures
        mem_of(laid.update(i, written(laid[i], from, new.bytes))) == mem_of(laid.push(new)),
{
    let to = laid.update(i, written(laid[i], from, new.bytes));
    let (m, m2) = (mem_of(to), mem_of(laid.push(new)));
    lemma_lay(laid, new);
    assert forall|x: Addr|
        (#[trigger] m.bytes.contains_key(x) <==> m2.bytes.contains_key(x)) && (m.bytes.contains_key(
            x,
        ) ==> m.bytes[x] == m2.bytes[x]) by {
        lemma_newest_by_ranges(laid, to, x);
        lemma_newest(laid, x);
        if covers(new, x) {
            assert(newest(laid, x) == Some(i));
            assert(m2.bytes[x] == byte_at(new, x));
        } else {
            assert(new.at.addrs().complement().contains(x));
            assert(m2.bytes.contains_key(x) <==> mem_of(laid).bytes.contains_key(x));
        }
    }
    assert(m.bytes =~= m2.bytes);
}

/// **A cut that shares no byte with what is written holds its part still.**
pub(super) proof fn lemma_cut_beside(
    o: OwnerView,
    c: CutArray,
    a: LaidBytes,
    from: int,
    new: Seq<u8>,
)
    requires
        cut_holds(o, c, a),
        laid_whole(a),
        0 <= from && from + new.len() <= a.at.len,
        c.from + size_of(kind_of(c.wire)) <= from || from + new.len() <= c.from,
    ensures
        cut_holds(o, c, written(a, from, new)),
{
    reveal(cut_holds);
    let len = size_of(kind_of(c.wire));
    assert(a.bytes.subrange(c.from as int, c.from + len) =~= written(a, from, new).bytes.subrange(
        c.from as int,
        c.from + len,
    ));
}

/// The number of array `i` of the list, which has one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn number_at(t: ToldRanges, i: int) -> u64 {
    (t.ids[i]->0).0
}

/// **An upload writes into a copy of the host's.** The list has the new bytes in the copy's own
/// array, no cut that is left has one of them, and the memory is what it would be with the bytes
/// laid over it.
pub(super) proof fn lemma_copy_written(
    o: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    i: int,
    from: int,
    new: Seq<u8>,
    it: Laid,
)
    requires
        memory_right(o, t, laid),
        0 <= i < t.laid.len() && t.ids[i] is Some,
        laid.contains_key(number_at(t, i)),
        0 <= from && from + new.len() <= t.laid[i].at.len,
        laid[number_at(t, i)] matches Laid::Host { cuts, .. } && it matches Laid::Host {
            bytes: has,
            cuts: same,
        } && same == cuts && has@ == written(t.laid[i], from, new).bytes && forall|c: int|
            0 <= c < cuts@.len() ==> (#[trigger] cuts@[c]).from + size_of(kind_of(cuts@[c].wire))
                <= from || from + new.len() <= cuts@[c].from,
    ensures
        memory_right(
            o,
            ToldRanges { laid: t.laid.update(i, written(t.laid[i], from, new)), ..t },
            laid.insert(number_at(t, i), it),
        ),
{
    let n = number_at(t, i);
    assert(t.ids[i] == Some(LaidId(n)));
    let a = written(t.laid[i], from, new);
    let t2 = ToldRanges { laid: t.laid.update(i, a), ..t };
    let all = laid.insert(n, it);
    reveal(memory_right);
    assert(0 < i && laid_whole(t.laid[i])) by {
        reveal(list_right);
        assert(t.ids[i] is Some);
    }
    assert(tells(t2)) by {
        reveal(tells);
        assert forall|x: int|
            newest(t2.laid, #[trigger] on(t.dev, x)) == newest(t.laid, on(t.dev, x)) by {
            lemma_newest_by_ranges(t.laid, t2.laid, on(t.dev, x));
        }
        assert forall|x: int| #[trigger] t2.map.of.contains_key(x) implies is_owner(
            t2,
            newest(t2.laid, on(t2.dev, x)),
            t2.map.of[x],
        ) by {
            lemma_newest(t.laid, on(t.dev, x));
        }
    }
    assert(list_right(t2)) by {
        reveal(list_right);
        assert forall|j: int| 0 <= j < t2.laid.len() implies laid_whole(#[trigger] t2.laid[j]) by {
            if j != i {
                assert(t2.laid[j] == t.laid[j]);
            }
        }
    }
    assert(numbers_right(t2, all)) by {
        reveal(numbers_right);
    }
    assert(entries_hold(o, t2, all)) by {
        reveal(entries_hold);
        assert forall|j: int| #![trigger t2.ids[j]] 0 <= j < t2.ids.len() implies entry_holds(
            o,
            t2,
            all,
            j,
        ) by {
            if t.ids[j] == Some(LaidId(n)) {
                assert(j == i) by {
                    reveal(tells);
                    reveal(ids_rise);
                }
                assert(holds_all(o, laid[n], t.laid[i]));
                reveal(holds_all);
                let cuts = laid[n]->cuts;
                assert forall|c: int| 0 <= c < cuts@.len() implies cut_holds(
                    o,
                    #[trigger] cuts@[c],
                    a,
                ) by {
                    lemma_cut_beside(o, cuts@[c], t.laid[i], from, new);
                }
            } else if j != i {
                assert(t2.laid[j] == t.laid[j]);
            }
        }
    }
    assert(values_once(all)) by {
        assert forall|p: ValuePlace| #[trigger] value_at(all, p) == value_at(laid, p) by {
            reveal(value_at);
        }
        reveal(values_once);
    }
}

} // verus!
