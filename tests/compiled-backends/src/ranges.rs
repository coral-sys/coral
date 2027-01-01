//! **A short array over the front of a long one**, by the calls of the real map of ranges, each
//! beside what the memory has. The long one keeps its tail, and its front is not the memory's any
//! more: a map that goes on giving the whole range to it is refused.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ranges::*;
use coral_backend_compiled_ranges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, DeviceId, MemRange};
use vstd::prelude::*;

verus! {

/// The device of the cases.
pub open spec fn chip() -> DeviceId {
    DeviceId(1)
}

/// The `len` bytes from byte `at` of the device on.
pub open spec fn bytes_from(at: int, len: nat) -> MemRange {
    MemRange { device: chip(), base: at as nat, len }
}

/// Zeros over the whole range, as the session's ranges have at the start.
pub open spec fn zeros(at: int) -> Laid {
    Laid { at: bytes_from(at, 8), bytes: seq![0u8, 0, 0, 0, 0, 0, 0, 0] }
}

/// The long array.
pub open spec fn long(at: int) -> Laid {
    Laid { at: bytes_from(at, 8), bytes: seq![10u8, 11, 12, 13, 14, 15, 16, 17] }
}

/// The short one.
pub open spec fn short(at: int) -> Laid {
    Laid { at: bytes_from(at, 2), bytes: seq![92u8, 93] }
}

/// What the memory has once the short one lies over the front of the long one.
pub open spec fn both(at: int) -> Laid {
    Laid { at: bytes_from(at, 8), bytes: seq![92u8, 93, 12, 13, 14, 15, 16, 17] }
}

/// No array yet, under the map `v`.
pub open spec fn nothing(v: RangeView) -> ToldRanges {
    ToldRanges { map: v, dev: chip(), laid: Seq::empty(), ids: Seq::empty() }
}

/// The zeros, the long array as number 1, and the short one over its front as number 2. The map
/// says `v`.
pub open spec fn covered(v: RangeView, at: int) -> ToldRanges {
    ToldRanges {
        laid: seq![zeros(at), long(at), short(at)],
        ids: seq![None, Some(LaidId(1)), Some(LaidId(2))],
        ..nothing(v)
    }
}

/// **A session of calls**: a range of 8 bytes, a long array over it, a short one over its front,
/// and one more over all. After each the map tells what the memory has. It gives what the last call
/// named as gone.
pub fn short_over_long() -> (r: Result<Vec<LaidId>, RangeRefusal>) {
    let mut map = RangeMap::new();
    let ghost none = map@;
    let at = map.alloc(8)?;
    let ghost a = at as int;
    let ghost t0 = nothing(map@).with(map@, zeros(a), None);
    proof {
        lemma_tells_nothing(none, chip());
        lemma_alloc(nothing(none), map@);
        lemma_lay_untold(nothing(map@), zeros(a));
        lemma_zeros_begin(t0, 0, zeros(a).at);
    }

    // The long array: one array, and a launch may take it.
    let _ = map.lay(at, 8, LaidId(1))?;
    let ghost t1 = t0.with(map@, long(a), Some(LaidId(1)));
    proof {
        lemma_lay_told(t0, long(a), Owned { id: LaidId(1), at, len: 8 });
        lemma_zeros_stay(t0, zeros(a).at, map@, long(a), Some(LaidId(1)));
    }
    if let LaidOver::One(id) = map.whole(at, 8) {
        proof {
            lemma_whole(t1, a, 8, id);
            assert(id == LaidId(1));
            assert(t1.laid[1] == long(a));
            assert(mem_has(mem_of(t1.laid), long(a)));
        }
    }
    // The short one over its front: the tail is still cut out of the long one, and the range is put
    // together out of both.

    let _ = map.lay(at, 2, LaidId(2))?;
    let ghost t2 = t1.with(map@, short(a), Some(LaidId(2)));
    proof {
        lemma_lay_told(t1, short(a), Owned { id: LaidId(2), at, len: 2 });
        lemma_zeros_stay(t1, zeros(a).at, map@, short(a), Some(LaidId(2)));
        assert(t2.laid[0] == zeros(a) && t2.laid[1] == long(a) && t2.laid[2] == short(a));
    }
    let from = at + 2;
    if let Some(over) = map.inside_one(from, 6) {
        proof {
            assert(t2.map == map@);
            assert forall|x: int| from <= x < from + 6 implies #[trigger] t2.map.of.contains_key(x)
                && t2.map.of[x].id == over.id && t2.map.of[x].at + over.offset == from
                && over.offset + 6 <= t2.map.of[x].len by {
                assert(map@.of.contains_key(x));
            }
            let i = lemma_inside(t2, from, 6, over);
            assert(laid_whole(t2.laid[i]));
            assert(mem_has(mem_of(t2.laid), cut(t2.laid[i], over.offset as int, 6)));
            assert(i != 2);
            assert(i == 1);
        }
    }
    let parts = map.pieces(at, 8);
    proof {
        assert forall|i: int| 0 <= i < t2.laid.len() implies laid_whole(#[trigger] t2.laid[i]) by {}
        assert(t2.laid =~= covered(t2.map, a).laid);
        assert(t2.ids =~= covered(t2.map, a).ids);
        lemma_put_together(t2, a, parts@);
        lemma_gathered(t2, parts@, both(a));
        assert(mem_has(mem_of(t2.laid), both(a)));
    }

    // One more over all: nothing is left of those before.
    let gone = map.lay(at, 8, LaidId(3))?;
    let ghost t3 = t2.with(map@, both(a), Some(LaidId(3)));
    proof {
        lemma_lay_told(t2, both(a), Owned { id: LaidId(3), at, len: 8 });
        assert forall|k: int| 0 <= k < gone@.len() implies exists|i: int|
            0 <= i < t2.laid.len() && t2.ids[i] == Some(#[trigger] gone@[k]) && unseen(
                t3.laid,
                i,
            ) by {
            assert(gone@.contains(gone@[k]));
            let i = lemma_gone(t2, map@, both(a), LaidId(3), gone@[k]);
        }
    }
    Ok(gone)
}

/// On a part that the map says is of array `i`, `both` has that array's bytes.
proof fn lemma_part_of_both(t: ToldRanges, at: int, part: PieceOver, i: int)
    requires
        tells(t),
        t.laid == covered(t.map, at).laid,
        t.ids == covered(t.map, at).ids,
        t.dev == chip(),
        0 <= at,
        part_of(t.map.of, at, at + 8, part),
        0 <= i < t.laid.len(),
        t.ids[i] == Some(part.over.id),
    ensures
        has_part(both(at), part, t.laid[i]),
{
    let j = lemma_piece(t, at, at + 8, part);
    assert(i == j);
    let to = part.at - at;
    assert(0 <= to && to + part.len <= 8) by {
        reveal(part_of);
    }
    let (has, had) = (
        both(at).bytes.subrange(to, to + part.len),
        t.laid[i].bytes.subrange(part.over.offset as int, part.over.offset + part.len),
    );
    assert forall|n: int| 0 <= n < part.len implies #[trigger] has[n] == had[n] by {
        let x = on(chip(), part.at + n);
        assert(newest(t.laid, x) == Some(i)) by {
            reveal(part_of);
            assert(t.map.of.contains_key(part.at + n));
            lemma_told_at(t, i, part.at + n);
        }
        lemma_newest(t.laid, x);
        // The long one is the newest only behind the short one.
        assert(i == 1 ==> !covers(t.laid[2], x));
        assert(has[n] == both(at).bytes[to + n]);
        assert(had[n] == t.laid[i].bytes[part.over.offset + n]);
    }
    assert(has =~= had);
}

/// What the map says of the covered range puts `both` together.
proof fn lemma_put_together(t: ToldRanges, at: int, parts: Seq<PieceOver>)
    requires
        tells(t),
        t.laid == covered(t.map, at).laid,
        t.ids == covered(t.map, at).ids,
        t.dev == chip(),
        0 <= at,
        forall|k: int| 0 <= k < parts.len() ==> part_of(t.map.of, at, at + 8, #[trigger] parts[k]),
        forall|a: int| #[trigger]
            t.map.of.contains_key(a) && at <= a < at + 8 ==> in_parts(parts, a),
    ensures
        put_together(t, parts, both(at)),
{
    reveal(put_together);
    assert forall|k: int, i: int|
        #![trigger parts[k], t.ids[i]]
        0 <= k < parts.len() && 0 <= i < t.laid.len() && t.ids[i] == Some(
            parts[k].over.id,
        ) implies has_part(both(at), parts[k], t.laid[i]) by {
        lemma_part_of_both(t, at, parts[k], i);
    }
    assert forall|x: Addr| #[trigger]
        covers(both(at), x) && !in_parts(parts, x.offset) implies byte_at(both(at), x) == 0 by {
        reveal(tells);
        assert(x == on(chip(), x.offset));
        assert(covers(t.laid[1], x));
        lemma_newest(t.laid, x);
        assert(t.map.of.contains_key(x.offset));
    }
}

/// A map of one range of 8 bytes from address 0 on, with no array.
pub open spec fn empty_map() -> RangeView {
    RangeView { allocations: seq![(0int, 8int)], of: IMap::empty(), newest: None }
}

/// The map that was told of the long array alone.
pub open spec fn long_alone() -> RangeView {
    view_laid(empty_map(), Owned { id: LaidId(1), at: 0, len: 8 })
}

/// The map that was told of both.
pub open spec fn told_of_both() -> RangeView {
    view_laid(long_alone(), Owned { id: LaidId(2), at: 0, len: 2 })
}

/// **The long one's front is not the memory's**, so no launch may take the long one; and **a map
/// that still gives it the whole range** is refused by `tells`, though it has the number 2 as its
/// newest. The map that was told of the short one is taken.
pub proof fn the_long_ones_front_is_refused()
    ensures
        !mem_has(mem_of(covered(told_of_both(), 0).laid), long(0)),
        !tells(covered(RangeView { newest: Some(LaidId(2)), ..long_alone() }, 0)),
        tells(covered(told_of_both(), 0)),
{
    let t = covered(told_of_both(), 0);
    let x = on(chip(), 0);
    assert(covers(t.laid[2], x));
    lemma_newest_is(t.laid, x, 2);
    assert(!mem_has(mem_of(t.laid), long(0))) by {
        reveal(mem_has);
        assert(covers(long(0), x));
        assert(byte_at(long(0), x) == 10 && byte_at(short(0), x) == 92);
    }
    let wrong = covered(RangeView { newest: Some(LaidId(2)), ..long_alone() }, 0);
    assert(!tells(wrong)) by {
        reveal(tells);
        assert(wrong.map.of.contains_key(0));
        assert(wrong.map.of[0].id == LaidId(1));
        assert(newest(wrong.laid, on(chip(), 0)) == Some(2int));
    }
    lemma_tells_nothing(empty_map(), chip());
    lemma_lay_untold(nothing(empty_map()), zeros(0));
    let t0 = nothing(empty_map()).with(empty_map(), zeros(0), None);
    lemma_lay_told(t0, long(0), Owned { id: LaidId(1), at: 0, len: 8 });
    let t1 = t0.with(long_alone(), long(0), Some(LaidId(1)));
    lemma_lay_told(t1, short(0), Owned { id: LaidId(2), at: 0, len: 2 });
    let t2 = t1.with(told_of_both(), short(0), Some(LaidId(2)));
    assert(t2.laid =~= t.laid);
    assert(t2.ids =~= t.ids);
}

} // verus!
#[cfg(test)]
mod tests {
    use coral_backend_compiled_ranges::LaidId;

    /// The map takes every call of the session, so the proof beside them is not of a call that is
    /// refused.
    #[test]
    fn the_map_takes_every_call() {
        assert_eq!(
            super::short_over_long(),
            Ok(vec![LaidId(2), LaidId(1)]),
            "all that lay there before the last array is gone"
        );
    }
}
