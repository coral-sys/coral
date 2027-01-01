//! **How cuts leave a copy of the host's, for proofs**: those that share a byte with what is about
//! to change are given up, and one that is all of a long copy takes the copy's place.
#[cfg(verus_keep_ghost)]
use super::copy_moves::*;
#[cfg(verus_keep_ghost)]
use super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::moves::*;
#[cfg(verus_keep_ghost)]
use super::view::*;
#[cfg(verus_keep_ghost)]
use super::{Laid, LaidArray, Span};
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
use super::CutArray;
use coral_backend_compiled_ranges::LaidId;
use vstd::prelude::*;

verus! {

/// No cut of copy `n`, whose first byte lies at `begins`, shares a byte with `span`.
#[verifier::opaque]
pub(super) open spec fn copy_beside(laid: Map<u64, Laid>, n: u64, begins: int, span: Span) -> bool {
    laid.contains_key(n) && laid[n] is Host ==> forall|c: int|
        0 <= c < laid[n]->cuts@.len() ==> is_beside(#[trigger] laid[n]->cuts@[c], begins, span)
}

/// Every table has its own cuts.
pub(super) proof fn lemma_same_cuts(laid: Map<u64, Laid>)
    ensures
        fewer_cuts(laid, laid),
{
    reveal(fewer_cuts);
    reveal(are_among);
    assert forall|n: u64| laid.contains_key(n) && laid[n] is Host implies are_among(
        laid[n]->cuts@,
        #[trigger] laid[n]->cuts@,
    ) by {
        assert forall|k: int| 0 <= k < laid[n]->cuts@.len() implies is_among(
            #[trigger] laid[n]->cuts@[k],
            laid[n]->cuts@,
        ) by {
            reveal(is_among);
        }
    }
}

/// Fewer cuts in two steps.
pub(super) proof fn lemma_fewer_twice(
    laid: Map<u64, Laid>,
    laid1: Map<u64, Laid>,
    laid2: Map<u64, Laid>,
)
    requires
        fewer_cuts(laid, laid1),
        fewer_cuts(laid1, laid2),
    ensures
        fewer_cuts(laid, laid2),
        named(laid1).subset_of(named(laid)),
{
    reveal(fewer_cuts);
    assert forall|n: u64| #[trigger] laid2.contains_key(n) <==> laid.contains_key(n) by {
        assert(laid1.contains_key(n) <==> laid.contains_key(n));
    }
    assert forall|n: u64| #[trigger] laid.contains_key(n) implies match laid[n] {
        Laid::Array(_) => laid2[n] == laid[n],
        Laid::Host { bytes, .. } => laid2[n] is Host && laid2[n]->Host_bytes@ == bytes@,
    } by {
        assert(laid1.contains_key(n));
    }
    assert forall|n: u64| laid.contains_key(n) && laid[n] is Host implies are_among(
        #[trigger] laid2[n]->cuts@,
        laid[n]->cuts@,
    ) by {
        assert(laid1.contains_key(n) && laid1[n] is Host);
        lemma_among_twice(laid2[n]->cuts@, laid1[n]->cuts@, laid[n]->cuts@);
    }
}

proof fn lemma_among_twice(a: Seq<CutArray>, b: Seq<CutArray>, c: Seq<CutArray>)
    requires
        are_among(a, b),
        are_among(b, c),
    ensures
        are_among(a, c),
{
    reveal(are_among);
    reveal(is_among);
    assert forall|k: int| 0 <= k < a.len() implies is_among(#[trigger] a[k], c) by {
        assert(is_among(a[k], b));
        let j = choose|j: int| 0 <= j < b.len() && #[trigger] b[j] == a[k];
        assert(is_among(b[j], c));
    }
}

/// With fewer cuts a copy is still beside the range.
pub(super) proof fn lemma_beside_still(
    laid: Map<u64, Laid>,
    laid2: Map<u64, Laid>,
    n: u64,
    begins: int,
    span: Span,
)
    requires
        fewer_cuts(laid, laid2),
        copy_beside(laid, n, begins, span),
    ensures
        copy_beside(laid2, n, begins, span),
{
    reveal(fewer_cuts);
    reveal(copy_beside);
    if laid2.contains_key(n) && laid2[n] is Host {
        assert(laid.contains_key(n) && laid[n] is Host);
        let (now, had) = (laid2[n]->cuts@, laid[n]->cuts@);
        assert(are_among(now, had));
        assert forall|c: int| 0 <= c < now.len() implies is_beside(
            #[trigger] now[c],
            begins,
            span,
        ) by {
            reveal(are_among);
            reveal(is_among);
            assert(is_among(now[c], had));
            let j = choose|j: int| 0 <= j < had.len() && #[trigger] had[j] == now[c];
            assert(is_beside(had[j], begins, span));
        }
    }
}

/// The first byte of a piece belongs to the array that the piece names, which begins as far before
/// it as the piece says.
pub(super) proof fn lemma_piece_owner(m: IMap<int, Owned>, from: int, to: int, piece: PieceOver)
    requires
        part_of(m, from, to, piece),
    ensures
        m.contains_key(piece.at as int),
        m[piece.at as int].id == piece.over.id,
        m[piece.at as int].at + piece.over.offset == piece.at,
        from <= piece.at < to,
{
    reveal(part_of);
    let first = piece.at as int;
    assert(piece.at <= first < piece.at + piece.len);
    assert(m.contains_key(first));
}

/// Each piece's copy is beside the range, and each byte of the range that belongs to an array is in
/// a piece: so no copy with a byte there has a cut that shares one.
pub(super) proof fn lemma_all_beside(
    v: RangeView,
    laid: Map<u64, Laid>,
    pieces: Seq<PieceOver>,
    span: Span,
)
    requires
        forall|k: int|
            0 <= k < pieces.len() ==> part_of(
                v.of,
                span.at as int,
                span.at + span.len,
                #[trigger] pieces[k],
            ),
        forall|a: int| #[trigger]
            v.of.contains_key(a) && span.at <= a < span.at + span.len ==> in_parts(pieces, a),
        forall|k: int|
            0 <= k < pieces.len() ==> copy_beside(
                laid,
                (#[trigger] pieces[k]).over.id.0,
                pieces[k].at - pieces[k].over.offset,
                span,
            ),
    ensures
        cuts_beside(v, laid, span),
{
    reveal(cuts_beside);
    assert forall|x: int, c: int|
        #![trigger v.of[x], laid[v.of[x].id.0]->cuts@[c]]
        span.at <= x < span.at + span.len && v.of.contains_key(x) && laid.contains_key(v.of[x].id.0)
            && laid[v.of[x].id.0] is Host && 0 <= c
            < laid[v.of[x].id.0]->cuts@.len() implies is_beside(
        laid[v.of[x].id.0]->cuts@[c],
        v.of[x].at as int,
        span,
    ) by {
        reveal(in_parts);
        let k = choose|k: int| #[trigger] in_part(pieces, k, x);
        assert(part_of(v.of, span.at as int, span.at + span.len, pieces[k]));
        reveal(part_of);
        assert(copy_beside(laid, pieces[k].over.id.0, pieces[k].at - pieces[k].over.offset, span));
        reveal(copy_beside);
    }
}

/// A cut lies inside its copy.
pub(super) proof fn lemma_cut_inside(
    o: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    id: LaidId,
    place: int,
    c: int,
)
    requires
        memory_right(o, t, laid),
        laid.contains_key(id.0) && laid[id.0] is Host,
        0 <= place < t.laid.len() && t.ids[place] == Some(id),
        0 <= c < laid[id.0]->cuts@.len(),
    ensures
        cut_holds(o, laid[id.0]->cuts@[c], t.laid[place]),
        laid[id.0]->cuts@[c].from + size_of(kind_of(laid[id.0]->cuts@[c].wire))
            <= t.laid[place].at.len,
{
    reveal(memory_right);
    reveal(list_right);
    reveal(entries_hold);
    assert(entry_holds(o, t, laid, place));
    reveal(holds_all);
    assert(cut_holds(o, laid[id.0]->cuts@[c], t.laid[place]));
    reveal(cut_holds);
}

/// The values of a cut that went are none that the table names any more.
proof fn lemma_cut_not_named(
    laid: Map<u64, Laid>,
    n: u64,
    bytes: Vec<u8>,
    had: Vec<CutArray>,
    now: Vec<CutArray>,
    c: int,
)
    requires
        values_once(laid),
        laid.contains_key(n) && laid[n] == (Laid::Host { bytes, cuts: had }),
        0 <= c < had@.len(),
        now@ == had@.remove(c),
    ensures
        values_once(laid.insert(n, Laid::Host { bytes, cuts: now })),
        listed(had@[c].values@).disjoint(named(laid.insert(n, Laid::Host { bytes, cuts: now }))),
        listed(had@[c].values@).subset_of(entry_lists(laid[n])),
{
    lemma_once_cut_less(laid, n, bytes, had, now, c);
    let next = laid.insert(n, Laid::Host { bytes, cuts: now });
    assert(values_once(next));
    assert forall|x: DeviceValue| listed(had@[c].values@).contains(x) implies !named(next).contains(
        x,
    ) by {
        reveal(listed);
        let own = had@[c].values@;
        let k = choose|k: int| 0 <= k < own.len() && (#[trigger] own[k]).1 == x;
        assert(!names_value(next, own[k].1));
        reveal(named);
    }
    reveal(cuts_listed);
}

/// The table with one cut less has fewer cuts.
proof fn lemma_one_cut_fewer(
    laid: Map<u64, Laid>,
    n: u64,
    bytes: Vec<u8>,
    had: Vec<CutArray>,
    now: Vec<CutArray>,
    c: int,
)
    requires
        laid.contains_key(n) && laid[n] == (Laid::Host { bytes, cuts: had }),
        0 <= c < had@.len(),
        now@ == had@.remove(c),
    ensures
        fewer_cuts(laid, laid.insert(n, Laid::Host { bytes, cuts: now })),
{
    let next = laid.insert(n, Laid::Host { bytes, cuts: now });
    lemma_same_cuts(laid);
    reveal(fewer_cuts);
    assert(are_among(now@, had@)) by {
        reveal(are_among);
        reveal(is_among);
        assert forall|k: int| 0 <= k < now@.len() implies is_among(#[trigger] now@[k], had@) by {
            assert(had@[if k < c {
                k
            } else {
                k + 1
            }] == now@[k]);
        }
    }
    assert forall|x: DeviceValue| named(next).contains(x) implies named(laid).contains(x) by {
        let m = lemma_entry_of(next, x);
        if m == n {
            reveal(cuts_listed);
            let k = choose|k: int|
                0 <= k < now@.len() && listed((#[trigger] now@[k]).values@).contains(x);
            assert(listed(
                had@[if k < c {
                    k
                } else {
                    k + 1
                }].values@,
            ).contains(x));
            assert(entry_lists(laid[n]).contains(x));
        }
        lemma_named_by_entry(laid, m, x);
    }
}

/// A cut that was taken out of a copy.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
pub(super) ghost struct CutOut {
    /// The copy.
    pub id: LaidId,
    /// Its bytes.
    pub bytes: Vec<u8>,
    /// Its cuts before.
    pub had: Vec<CutArray>,
    /// Its cuts without this one.
    pub now: Vec<CutArray>,
    /// The place of this one among those before.
    pub at: int,
}

/// **One cut goes and its values are given up, or are kept for the copy's place**: all that is left
/// holds what it held.
pub(super) proof fn lemma_cut_goes(
    o: OwnerView,
    o2: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    out: CutOut,
)
    requires
        memory_right(o, t, laid),
        laid.contains_key(out.id.0) && laid[out.id.0] == (Laid::Host {
            bytes: out.bytes,
            cuts: out.had,
        }),
        0 <= out.at < out.had@.len(),
        out.now@ == out.had@.remove(out.at),
        gave_up(o, o2, listed(out.had@[out.at].values@)),
    ensures
        memory_right(o2, t, laid.insert(out.id.0, Laid::Host { bytes: out.bytes, cuts: out.now })),
        fewer_cuts(laid, laid.insert(out.id.0, Laid::Host { bytes: out.bytes, cuts: out.now })),
        listed(out.had@[out.at].values@).subset_of(named(laid)),
{
    let CutOut { id, bytes, had, now, at: c } = out;
    let n = id.0;
    let it = Laid::Host { bytes, cuts: now };
    let next = laid.insert(n, it);
    let gone = listed(had@[c].values@);
    assert(values_once(laid) && list_right(t) && entries_hold(o, t, laid)) by {
        reveal(memory_right);
    }
    lemma_cut_not_named(laid, n, bytes, had, now, c);
    lemma_one_cut_fewer(laid, n, bytes, had, now, c);
    lemma_gave_none(o, entry_lists(laid[n]));
    lemma_gave_more(o, o, o2, entry_lists(laid[n]), gone);
    lemma_gave_entry(o, o2, laid, n);
    assert forall|x: DeviceValue| gone.contains(x) implies named(laid).contains(x) by {
        lemma_named_by_entry(laid, n, x);
    }
    assert forall|i: int|
        0 <= i < t.ids.len() && #[trigger] t.ids[i] == Some(LaidId(n)) implies holds_all(
        o2,
        it,
        t.laid[i],
    ) by {
        reveal(entries_hold);
        assert(entry_holds(o, t, laid, i));
        let a = t.laid[i];
        assert(holds_all(o, it, a)) by {
            reveal(holds_all);
            assert forall|k: int| 0 <= k < now@.len() implies cut_holds(
                o,
                #[trigger] now@[k],
                a,
            ) by {
                assert(cut_holds(
                    o,
                    had@[if k < c {
                        k
                    } else {
                        k + 1
                    }],
                    a,
                ));
            }
        }
        assert forall|p: ValuePlace|
            p.id == n && (#[trigger] value_at(next, p)) is Some implies o2.values.contains_key(
            value_at(next, p)->0,
        ) && o2.values[value_at(next, p)->0] == o.values[value_at(next, p)->0] by {
            let x = value_at(next, p)->0;
            lemma_entry_owned(o, next, n, a, p);
            assert(named(next).contains(x)) by {
                reveal(named);
                reveal(names_value);
            }
            assert(!gone.contains(x));
            reveal(gave_up);
            assert(o2.values.contains_key(x));
        }
        assert(o2.chips == o.chips) by {
            reveal(gave_up);
        }
        lemma_entry_stays(o, o2, next, n, a);
    }
    lemma_other_cuts(o, o2, t, laid, n, it);
}

/// **The cut that is all of a copy may be laid in the copy's place**: it holds the bytes that the
/// memory has there, and its values are named by nothing else.
pub(super) proof fn lemma_copy_may_lie(
    o: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    span: Span,
    place: int,
    out: CutOut,
    array: LaidArray,
)
    requires
        memory_right(o, t, laid),
        laid.contains_key(out.id.0) && laid[out.id.0] == (Laid::Host {
            bytes: out.bytes,
            cuts: out.had,
        }),
        0 <= out.at < out.had@.len(),
        out.now@ == out.had@.remove(out.at),
        0 <= place < t.laid.len() && t.ids[place] == Some(out.id),
        t.map.is_whole(span.at as int, span.len as int, out.id),
        span.len > 0,
        ({
            let cut = out.had@[out.at];
            &&& cut.from == 0 && size_of(kind_of(cut.wire)) == span.len && cut.values@.len() > 0
            &&& array.wire == cut.wire && array.values == cut.values
        }),
    ensures
        may_lie(
            o,
            laid.insert(out.id.0, Laid::Host { bytes: out.bytes, cuts: out.now }),
            t.dev,
            span,
            Laid::Array(array),
        ),
        over_span(o, t.dev, span, Laid::Array(array)) == t.laid[place],
        mem_has(mem_of(t.laid), t.laid[place]),
{
    let CutOut { id, bytes, had, now, at: c } = out;
    let (cut, a, it) = (had@[c], t.laid[place], Laid::Array(array));
    lemma_cut_inside(o, t, laid, id, place, c);
    assert(tells(t) && list_right(t) && values_once(laid)) by {
        reveal(memory_right);
    }
    lemma_whole(t, span.at as int, span.len as int, id);
    assert(laid_whole(a)) by {
        reveal(list_right);
    }
    assert(values_hold(o, cut.wire, cut.values@, a.bytes)) by {
        reveal(cut_holds);
        assert(a.bytes.subrange(0, span.len as int) =~= a.bytes);
    }
    assert(bytes_of(o, it) == a.bytes) by {
        reveal(values_hold);
        assert(o.values[cut.values@[0].1].bytes == Some(a.bytes));
    }
    assert(over_span(o, t.dev, span, it) == a);
    lemma_cut_not_named(laid, id.0, bytes, had, now, c);
    reveal(may_lie);
    assert(holds_all(o, it, a)) by {
        reveal(holds_all);
    }
    assert forall|n: u64| values_once(#[trigger] alone(n, it)) by {
        lemma_cut_alone(laid, id.0, c, n, array);
    }
}

/// The values of one cut stand once among themselves.
proof fn lemma_cut_alone(laid: Map<u64, Laid>, id: u64, c: int, n: u64, array: LaidArray)
    requires
        values_once(laid),
        laid.contains_key(id) && laid[id] is Host,
        0 <= c < laid[id]->cuts@.len(),
        array.values == laid[id]->cuts@[c].values,
    ensures
        values_once(alone(n, Laid::Array(array))),
{
    let one = alone(n, Laid::Array(array));
    assert forall|p: ValuePlace| (#[trigger] value_at(one, p)) is Some implies p.id == n
        && p.cut is None && value_at(one, p) == value_at(
        laid,
        ValuePlace { id, cut: Some(c), at: p.at },
    ) by {
        reveal(value_at);
    }
    reveal(values_once);
    assert forall|p: ValuePlace, q: ValuePlace|
        (#[trigger] value_at(one, p)) is Some && value_at(one, p) == #[trigger] value_at(
            one,
            q,
        ) implies p == q by {
        let (p2, q2) = (
            ValuePlace { id, cut: Some(c), at: p.at },
            ValuePlace { id, cut: Some(c), at: q.at },
        );
        assert(value_at(laid, p2) == value_at(laid, q2));
        assert(p2 == q2);
    }
}

/// What the memory has already may be laid once more.
pub(super) proof fn lemma_had_already(laid: Seq<LaidBytes>, a: LaidBytes)
    requires
        mem_has(mem_of(laid), a),
    ensures
        mem_of(laid.push(a)) == mem_of(laid),
{
    reveal(mem_has);
    lemma_lay_same(laid, a);
}

} // verus!
