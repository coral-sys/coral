//! **The map of a device's ranges tells its memory** (`tells`). The backend keeps a `RangeMap`:
//! whose each byte is, by numbers. The claim speaks of `mem_of` the arrays that were laid, in their
//! order. Here the two are one: what the map answers about a range is a fact about the memory on
//! it.
//!
//! An array has a number (`Some`) if the map was told of it. It has none if not: an array of the
//! host or of another device, and the zeros that lie on the session's ranges from the start. So the
//! map has a byte just where the newest array has a number.
//!
//! | The backend calls | What it gets here |
//! | --- | --- |
//! | `RangeMap::new`, `alloc` | `lemma_tells_nothing`, `lemma_alloc` |
//! | `lay`, and the arrays `gone` | `lemma_lay_told`, `lemma_gone`, `lemma_drop_told` |
//! | `whole` that says `One` | `lemma_whole`: the memory has the array, as an argument needs |
//! | `inside_one`, `pieces` | `lemma_inside`, `lemma_piece`: the memory has the bytes that are cut out of the array |
//! | bytes put together out of pieces and zeros | `lemma_gathered`, then `story::lemma_lay_all_same` |
use coral_backend_compiled_ranges::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::calls::*;
use crate::laid::*;
use vstd::prelude::*;

verus! {

/// **What a map of ranges is held against**: the arrays of a session in the order in which they
/// were laid, each with its number if the map was told of it.
pub ghost struct ToldRanges {
    /// What the map says.
    pub map: RangeView,
    /// The device whose ranges it has.
    pub dev: DeviceId,
    /// The arrays, the last one laid last.
    pub laid: Seq<Laid>,
    /// The number of each. `None`: the map does not know it.
    pub ids: Seq<Option<LaidId>>,
}

impl ToldRanges {
    /// Once `a` was laid under the number `id`, and the map says `map`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn with(self, map: RangeView, a: Laid, id: Option<LaidId>) -> ToldRanges {
        ToldRanges { map, laid: self.laid.push(a), ids: self.ids.push(id), ..self }
    }

    /// Once array `i` was dropped.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn without(self, i: int) -> ToldRanges {
        ToldRanges { laid: self.laid.remove(i), ids: self.ids.remove(i), ..self }
    }
}

/// Byte `a` of device `dev`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn on(dev: DeviceId, a: int) -> Addr {
    Addr { device: dev, offset: a }
}

/// The range on `t.dev` that the map says of an array.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn range_of(dev: DeviceId, of: Owned) -> MemRange {
    MemRange { device: dev, base: of.at as nat, len: of.len as nat }
}

/// `of`, which the map has at an address, is array `newest` of the list: by its number and by its
/// range.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_owner(t: ToldRanges, newest: Option<int>, of: Owned) -> bool {
    newest matches Some(i) && t.ids[i] == Some(of.id) && t.laid[i].at == range_of(t.dev, of)
}

/// Every number of the list is one that the map had, and they rise in the order in which the arrays
/// were laid. So no two arrays have one number.
#[verifier::opaque]
pub open spec fn ids_rise(v: RangeView, ids: Seq<Option<LaidId>>) -> bool {
    &&& forall|i: int| 0 <= i < ids.len() && (#[trigger] ids[i]) is Some ==> !v.is_new(ids[i]->0)
    &&& forall|i: int, j: int|
        0 <= i < j < ids.len() && (#[trigger] ids[i]) is Some && (#[trigger] ids[j]) is Some ==> (
        ids[i]->0).0 < (ids[j]->0).0
}

/// **The map tells what lies on its device.** A byte of the device is in the map just when the
/// newest array over it has a number, and then the map has that array: its number and its range.
#[verifier::opaque]
pub open spec fn tells(t: ToldRanges) -> bool {
    &&& t.ids.len() == t.laid.len()
    &&& ids_rise(t.map, t.ids)
    &&& forall|a: int| #[trigger]
        t.map.of.contains_key(a) ==> is_owner(t, newest(t.laid, on(t.dev, a)), t.map.of[a])
    &&& forall|a: int|
        !#[trigger] t.map.of.contains_key(a) ==> (newest(t.laid, on(t.dev, a)) matches Some(i)
            ==> t.ids[i] is None)
}

/// Two arrays of one number are one array.
proof fn lemma_one_id(v: RangeView, ids: Seq<Option<LaidId>>, i: int, j: int)
    requires
        ids_rise(v, ids),
        0 <= i < ids.len(),
        0 <= j < ids.len(),
        ids[i] is Some,
        ids[i] == ids[j],
    ensures
        i == j,
{
    reveal(ids_rise);
}

/// **An array with a number is the newest over a byte just when the map has it there.**
pub proof fn lemma_told_at(t: ToldRanges, i: int, a: int)
    requires
        tells(t),
        0 <= i < t.laid.len(),
        t.ids[i] is Some,
    ensures
        newest(t.laid, on(t.dev, a)) == Some(i) <==> t.map.of.contains_key(a) && t.ids[i] == Some(
            t.map.of[a].id,
        ),
        newest(t.laid, on(t.dev, a)) == Some(i) ==> t.laid[i].at == range_of(t.dev, t.map.of[a]),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    reveal(tells);
    lemma_newest(laid, on(dev, a));
    if v.of.contains_key(a) && ids[i] == Some(v.of[a].id) {
        assert(is_owner(t, newest(laid, on(dev, a)), v.of[a]));
        lemma_one_id(v, ids, i, newest(laid, on(dev, a))->0);
    }
}

// ---------------------------------------------------------------- the calls that change the map
/// No array yet, and an empty map.
pub proof fn lemma_tells_nothing(v: RangeView, dev: DeviceId)
    requires
        v.of == IMap::<int, Owned>::empty(),
    ensures
        tells(ToldRanges { map: v, dev, laid: Seq::empty(), ids: Seq::empty() }),
{
    reveal(tells);
    reveal(ids_rise);
}

/// An allocation lays nothing.
pub proof fn lemma_alloc(t: ToldRanges, v2: RangeView)
    requires
        tells(t),
        v2.of == t.map.of,
        v2.newest == t.map.newest,
    ensures
        tells(ToldRanges { map: v2, ..t }),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    reveal(tells);
    reveal(ids_rise);
}

/// **An array that the map is not told of** may be laid where the map has no byte: on the host, on
/// another device, or zeros on a range that is given to the session.
pub proof fn lemma_lay_untold(t: ToldRanges, a: Laid)
    requires
        tells(t),
        forall|x: int| #[trigger] t.map.of.contains_key(x) ==> !covers(a, on(t.dev, x)),
    ensures
        tells(t.with(t.map, a, None)),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    let next = t.with(v, a, None);
    let (all, nums) = (next.laid, next.ids);
    reveal(tells);
    assert(ids_rise(v, nums)) by {
        reveal(ids_rise);
    }
    assert forall|x: int| #[trigger] v.of.contains_key(x) implies is_owner(
        next,
        newest(all, on(dev, x)),
        v.of[x],
    ) by {
        lemma_newest_push(laid, a, on(dev, x));
        lemma_newest(laid, on(dev, x));
    }
    assert forall|x: int| !#[trigger] v.of.contains_key(x) implies (newest(
        all,
        on(dev, x),
    ) matches Some(i) ==> nums[i] is None) by {
        lemma_newest_push(laid, a, on(dev, x));
        lemma_newest(laid, on(dev, x));
    }
}

/// The map after an array was laid: what `RangeMap::lay` promises of its view.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn view_laid(v: RangeView, of: Owned) -> RangeView {
    RangeView {
        of: v.of.union_prefer_right(span(of.at as int, of.at + of.len, of)),
        newest: Some(of.id),
        ..v
    }
}

/// **`RangeMap::lay` keeps the relation**: the map tells what lies there once the array was laid,
/// under its number.
pub proof fn lemma_lay_told(t: ToldRanges, a: Laid, of: Owned)
    requires
        tells(t),
        t.map.is_new(of.id),
        a.at == range_of(t.dev, of),
    ensures
        tells(t.with(view_laid(t.map, of), a, Some(of.id))),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    let v2 = view_laid(v, of);
    let next = t.with(v2, a, Some(of.id));
    let (all, nums) = (next.laid, next.ids);
    reveal(tells);
    assert(ids_rise(v2, nums)) by {
        reveal(ids_rise);
        assert forall|i: int, j: int|
            0 <= i < j < nums.len() && (#[trigger] nums[i]) is Some && (
            #[trigger] nums[j]) is Some implies (nums[i]->0).0 < (nums[j]->0).0 by {
            assert(nums[i] == ids[i]);
            if j < ids.len() {
                assert(nums[j] == ids[j]);
            }
        }
        assert forall|i: int|
            0 <= i < nums.len() && (#[trigger] nums[i]) is Some implies !v2.is_new(nums[i]->0) by {
            if i < ids.len() {
                assert(nums[i] == ids[i]);
            }
        }
    }
    assert forall|x: int| #[trigger] v2.of.contains_key(x) implies is_owner(
        next,
        newest(all, on(dev, x)),
        v2.of[x],
    ) by {
        lemma_newest_push(laid, a, on(dev, x));
        if !covers(a, on(dev, x)) {
            assert(v.of.contains_key(x) && v2.of[x] == v.of[x]);
            lemma_newest(laid, on(dev, x));
        }
    }
    assert forall|x: int| !#[trigger] v2.of.contains_key(x) implies (newest(
        all,
        on(dev, x),
    ) matches Some(i) ==> nums[i] is None) by {
        lemma_newest_push(laid, a, on(dev, x));
        assert(!v.of.contains_key(x) && !covers(a, on(dev, x)));
        lemma_newest(laid, on(dev, x));
    }
}

// ---------------------------------------------------------------- arrays that nothing is left of
/// **An array has a visible byte just when its number lives in the map.**
pub proof fn lemma_seen_lives(t: ToldRanges, i: int)
    requires
        tells(t),
        0 <= i < t.laid.len(),
        t.ids[i] is Some,
        t.laid[i].at.device == t.dev,
    ensures
        unseen(t.laid, i) <==> !lives(t.map.of, t.ids[i]->0),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    reveal(unseen);
    reveal(lives);
    let id = ids[i]->0;
    if lives(v.of, id) {
        let a = choose|a: int| #[trigger] v.of.contains_key(a) && v.of[a].id == id;
        lemma_told_at(t, i, a);
        assert(newest(laid, on(dev, a)) == Some(i));
    } else {
        assert forall|x: Addr| #[trigger] newest(laid, x) != Some(i) by {
            lemma_newest(laid, x);
            if newest(laid, x) == Some(i) {
                assert(x == on(dev, x.offset));
                lemma_told_at(t, i, x.offset);
                assert(v.of.contains_key(x.offset));
            }
        }
    }
}

/// A number that lives in the map is that of an array of the list, which lies on the device.
pub proof fn lemma_place_of(t: ToldRanges, id: LaidId) -> (i: int)
    requires
        tells(t),
        lives(t.map.of, id),
    ensures
        0 <= i < t.laid.len(),
        t.ids[i] == Some(id),
        t.laid[i].at.device == t.dev,
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    reveal(tells);
    reveal(lives);
    let a = choose|a: int| #[trigger] v.of.contains_key(a) && v.of[a].id == id;
    lemma_newest(laid, on(dev, a));
    assert(is_owner(t, newest(laid, on(dev, a)), v.of[a]));
    newest(laid, on(dev, a))->0
}

/// **What `RangeMap::lay` gives as `gone` may go**: such a number lived before the call and does
/// not after it, so it is that of an array of which no byte is visible once the new one was laid.
pub proof fn lemma_gone(t: ToldRanges, v2: RangeView, a: Laid, new: LaidId, id: LaidId) -> (i: int)
    requires
        tells(t),
        tells(t.with(v2, a, Some(new))),
        lives(t.map.of, id) && !lives(v2.of, id),
    ensures
        0 <= i < t.laid.len(),
        t.ids[i] == Some(id),
        unseen(t.laid.push(a), i),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    let i = lemma_place_of(t, id);
    assert(ids.len() == laid.len()) by {
        reveal(tells);
    }
    assert(laid.push(a)[i] == laid[i] && ids.push(Some(new))[i] == ids[i]);
    lemma_seen_lives(t.with(v2, a, Some(new)), i);
    i
}

/// **An array of which no byte is visible can be dropped**: the map tells of the shorter list, and
/// the memory is the same.
pub proof fn lemma_drop_told(t: ToldRanges, i: int)
    requires
        tells(t),
        0 <= i < t.laid.len(),
        unseen(t.laid, i),
    ensures
        tells(t.without(i)),
        mem_of(t.laid.remove(i)) == mem_of(t.laid),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    let next = t.without(i);
    let (less, nums) = (next.laid, next.ids);
    lemma_drop_unseen(laid, i);
    reveal(tells);
    assert(ids_rise(v, nums)) by {
        reveal(ids_rise);
        assert forall|j: int| 0 <= j < nums.len() implies #[trigger] nums[j] == ids[if j < i {
            j
        } else {
            j + 1
        }] by {}
    }
    assert forall|x: int| #[trigger] v.of.contains_key(x) implies is_owner(
        next,
        newest(less, on(dev, x)),
        v.of[x],
    ) by {
        lemma_newest_dropped(laid, i, on(dev, x));
    }
    assert forall|x: int| !#[trigger] v.of.contains_key(x) implies (newest(
        less,
        on(dev, x),
    ) matches Some(j) ==> nums[j] is None) by {
        lemma_newest_dropped(laid, i, on(dev, x));
    }
}

/// The newest array once one was laid.
proof fn lemma_newest_push(laid: Seq<Laid>, a: Laid, x: Addr)
    ensures
        newest(laid.push(a), x) == if covers(a, x) {
            Some(laid.len() as int)
        } else {
            newest(laid, x)
        },
{
    assert(laid.push(a).drop_last() =~= laid);
}

/// Where the newest array stands once array `i`, of which no byte is visible, was dropped.
proof fn lemma_newest_dropped(laid: Seq<Laid>, i: int, x: Addr)
    requires
        0 <= i < laid.len(),
        unseen(laid, i),
    ensures
        newest(laid, x) matches Some(j) ==> 0 <= j < laid.len() && j != i,
        newest(laid.remove(i), x) == match newest(laid, x) {
            Some(j) => Some(
                if j > i {
                    j - 1
                } else {
                    j
                },
            ),
            None => None,
        },
{
    reveal(unseen);
    let (front, back) = (laid.take(i), laid.skip(i + 1));
    assert(front.push(laid[i]) + back =~= laid);
    assert(front + back =~= laid.remove(i));
    assert(newest(laid, x) != Some(i));
    lemma_newest(laid, x);
    lemma_newest_append(front.push(laid[i]), back, x);
    lemma_newest_append(front, back, x);
    lemma_newest_push(front, laid[i], x);
    lemma_newest(front, x);
    lemma_newest(back, x);
}

// ---------------------------------------------------------------- an argument that is one array
/// The array over a range that `RangeMap::whole` calls one.
proof fn lemma_whole_at(t: ToldRanges, at: int, len: int, id: LaidId) -> (i: int)
    requires
        tells(t),
        0 <= at,
        t.map.is_whole(at, len, id),
    ensures
        0 <= i < t.laid.len(),
        t.ids[i] == Some(id),
        t.laid[i].at == (MemRange { device: t.dev, base: at as nat, len: len as nat }),
        all_seen(t.laid, i),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    reveal(RangeView::is_whole);
    assert(v.of.contains_key(at));
    assert(lives(v.of, id)) by {
        reveal(lives);
    }
    let i = lemma_place_of(t, id);
    lemma_told_at(t, i, at);
    reveal(all_seen);
    assert forall|x: Addr| covers(laid[i], x) implies #[trigger] newest(laid, x) == Some(i) by {
        assert(x == on(dev, x.offset));
        assert(v.of.contains_key(x.offset));
        lemma_told_at(t, i, x.offset);
    }
    i
}

/// **An array of which all bytes are visible is what the memory has on its range**: a launch may
/// take it as an argument.
pub proof fn lemma_seen_has(laid: Seq<Laid>, i: int)
    requires
        0 <= i < laid.len(),
        all_seen(laid, i),
    ensures
        mem_has(mem_of(laid), laid[i]),
{
    reveal(all_seen);
    reveal(mem_has);
}

/// **`RangeMap::whole` says `One(id)` just when the array of that number has just that range and
/// all of it is visible.** The memory has the array then.
pub proof fn lemma_whole(t: ToldRanges, at: int, len: int, id: LaidId)
    requires
        tells(t),
        0 <= at && 0 < len,
    ensures
        t.map.is_whole(at, len, id) <==> exists|i: int|
            #![trigger t.laid[i]]
            0 <= i < t.laid.len() && t.ids[i] == Some(id) && t.laid[i].at == (MemRange {
                device: t.dev,
                base: at as nat,
                len: len as nat,
            }) && all_seen(t.laid, i),
        forall|i: int|
            0 <= i < t.laid.len() && t.ids[i] == Some(id) && t.map.is_whole(at, len, id)
                ==> mem_has(mem_of(t.laid), #[trigger] t.laid[i]) && t.laid[i].at == (MemRange {
                device: t.dev,
                base: at as nat,
                len: len as nat,
            }),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    let r = MemRange { device: dev, base: at as nat, len: len as nat };
    if v.is_whole(at, len, id) {
        let i = lemma_whole_at(t, at, len, id);
        lemma_seen_has(laid, i);
        assert forall|j: int| 0 <= j < laid.len() && ids[j] == Some(id) implies #[trigger] laid[j]
            == laid[i] by {
            reveal(tells);
            lemma_one_id(v, ids, i, j);
        }
    }
    if exists|i: int|
        #![trigger laid[i]]
        0 <= i < laid.len() && ids[i] == Some(id) && laid[i].at == r && all_seen(laid, i) {
        let i = choose|i: int|
            #![trigger laid[i]]
            0 <= i < laid.len() && ids[i] == Some(id) && laid[i].at == r && all_seen(laid, i);
        reveal(RangeView::is_whole);
        reveal(all_seen);
        assert forall|a: int| at <= a < at + len implies #[trigger] v.of.contains_key(a)
            && v.of[a].id == id && v.of[a].at == at && v.of[a].len == len by {
            assert(covers(laid[i], on(dev, a)));
            assert(newest(laid, on(dev, a)) == Some(i));
            lemma_told_at(t, i, a);
        }
    }
}

// ---------------------------------------------------------------- parts of arrays
/// The `len` bytes from byte `offset` of array `a` on, as an array of their own over their own
/// range.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn cut(a: Laid, offset: int, len: int) -> Laid {
    Laid {
        at: MemRange { device: a.at.device, base: (a.at.base + offset) as nat, len: len as nat },
        bytes: a.bytes.subrange(offset, offset + len),
    }
}

/// A part of which array `i` is the newest at every byte is what the memory has there.
proof fn lemma_cut_seen(laid: Seq<Laid>, i: int, offset: int, len: int)
    requires
        0 <= i < laid.len(),
        laid_whole(laid[i]),
        0 <= offset && 0 <= len && offset + len <= laid[i].at.len,
        forall|x: Addr| #[trigger]
            covers(cut(laid[i], offset, len), x) ==> newest(laid, x) == Some(i),
    ensures
        mem_has(mem_of(laid), cut(laid[i], offset, len)),
{
    reveal(mem_has);
}

/// **A part of which `RangeMap::pieces` says whose it is lies inside that array, and the memory has
/// there the bytes that are cut out of the array.** They may go to a chip as an array of their own.
pub proof fn lemma_piece(t: ToldRanges, from: int, to: int, part: PieceOver) -> (i: int)
    requires
        tells(t),
        part_of(t.map.of, from, to, part),
    ensures
        0 <= i < t.laid.len(),
        t.ids[i] == Some(part.over.id),
        t.laid[i].at.device == t.dev,
        t.laid[i].at.base + part.over.offset == part.at,
        part.over.offset + part.len <= t.laid[i].at.len,
        laid_whole(t.laid[i]) ==> mem_has(
            mem_of(t.laid),
            cut(t.laid[i], part.over.offset as int, part.len as int),
        ),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    reveal(part_of);
    let (first, last) = (part.at as int, part.at + part.len - 1);
    assert(v.of.contains_key(first));
    assert(v.of.contains_key(last));
    assert(lives(v.of, part.over.id)) by {
        reveal(lives);
    }
    let i = lemma_place_of(t, part.over.id);
    lemma_told_at(t, i, first);
    lemma_told_at(t, i, last);
    lemma_newest(laid, on(dev, last));
    let c = cut(laid[i], part.over.offset as int, part.len as int);
    assert forall|x: Addr| #[trigger] covers(c, x) implies newest(laid, x) == Some(i) by {
        assert(x == on(dev, x.offset));
        assert(v.of.contains_key(x.offset));
        lemma_told_at(t, i, x.offset);
    }
    if laid_whole(laid[i]) {
        lemma_cut_seen(laid, i, part.over.offset as int, part.len as int);
    }
    i
}

/// **What `RangeMap::inside_one` answers is such a part**: the array that it names has the range
/// inside it from byte `over.offset` on, and the memory has those bytes there.
pub proof fn lemma_inside(t: ToldRanges, at: u64, len: u64, over: Inside) -> (i: int)
    requires
        tells(t),
        len > 0,
        forall|a: int|
            at <= a < at + len ==> #[trigger] t.map.of.contains_key(a) && t.map.of[a].id == over.id
                && t.map.of[a].at + over.offset == at && over.offset + len <= t.map.of[a].len,
    ensures
        0 <= i < t.laid.len(),
        t.ids[i] == Some(over.id),
        t.laid[i].at.device == t.dev,
        t.laid[i].at.base + over.offset == at,
        over.offset + len <= t.laid[i].at.len,
        laid_whole(t.laid[i]) ==> mem_has(
            mem_of(t.laid),
            cut(t.laid[i], over.offset as int, len as int),
        ),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    let part = PieceOver { at, len, over };
    assert(part_of(v.of, at as int, at + len, part)) by {
        reveal(part_of);
    }
    lemma_piece(t, at as int, at + len, part)
}

/// **A range of which `is_part` holds lies inside the array of that number**, and the memory has
/// there the bytes that are cut out of it.
pub proof fn lemma_part(t: ToldRanges, at: int, len: int, id: LaidId) -> (i: int)
    requires
        tells(t),
        t.map.is_part(at, len, id),
    ensures
        0 <= i < t.laid.len(),
        t.ids[i] == Some(id),
        t.laid[i].at.device == t.dev,
        t.laid[i].at.base <= at,
        at + len <= t.laid[i].at.base + t.laid[i].at.len,
        laid_whole(t.laid[i]) ==> mem_has(
            mem_of(t.laid),
            cut(t.laid[i], at - t.laid[i].at.base, len),
        ),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    reveal(RangeView::is_part);
    assert(v.of.contains_key(at));
    assert(v.of.contains_key(at + len - 1));
    assert(lives(v.of, id)) by {
        reveal(lives);
    }
    let i = lemma_place_of(t, id);
    lemma_told_at(t, i, at);
    lemma_told_at(t, i, at + len - 1);
    lemma_newest(laid, on(dev, at));
    lemma_newest(laid, on(dev, at + len - 1));
    let c = cut(laid[i], at - laid[i].at.base, len);
    assert forall|x: Addr| #[trigger] covers(c, x) implies newest(laid, x) == Some(i) by {
        assert(x == on(dev, x.offset));
        assert(v.of.contains_key(x.offset));
        lemma_told_at(t, i, x.offset);
    }
    if laid_whole(laid[i]) {
        lemma_cut_seen(laid, i, at - laid[i].at.base, len);
    }
    i
}

// ---------------------------------------------------------------- bytes put together out of parts
/// **Every byte of range `r` that no array with a number has is a zero of the memory.** The zeros
/// that lie on the session's ranges from the start give it.
#[verifier::opaque]
pub open spec fn else_zeros(t: ToldRanges, r: MemRange) -> bool {
    forall|x: Addr| #[trigger]
        r.addrs().contains(x) ==> (newest(t.laid, x) matches Some(i) && (t.ids[i] is None
            ==> byte_at(t.laid[i], x) == 0))
}

/// **Zeros over every address that a device can have.** They lie at the bottom of its memory from
/// the start, so a byte that nothing was laid over is zero, whichever ranges the session is given
/// later.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn all_zeros(dev: DeviceId) -> Laid {
    let len = 0x1_0000_0000_0000_0000nat;
    Laid { at: MemRange { device: dev, base: 0, len }, bytes: Seq::new(len, |k: int| 0u8) }
}

/// Where these zeros lie at the bottom and every other array has a number, each byte that no array
/// with a number has is zero, on every range of the device.
pub proof fn lemma_all_zeros(t: ToldRanges, r: MemRange)
    requires
        t.laid.len() > 0 && t.laid[0] == all_zeros(t.dev),
        forall|i: int| 0 < i < t.laid.len() ==> (#[trigger] t.ids[i]) is Some,
        r.device == t.dev,
        r.base + r.len <= u64::MAX + 1,
    ensures
        else_zeros(t, r),
{
    reveal(else_zeros);
    assert forall|x: Addr| #[trigger] r.addrs().contains(x) implies (newest(t.laid, x) matches Some(
        i,
    ) && (t.ids[i] is None ==> byte_at(t.laid[i], x) == 0)) by {
        assert(covers(t.laid[0], x));
        lemma_newest(t.laid, x);
    }
}

/// Zeros laid over a range at the start, which no other array covers yet, are zeros on each part
/// `r` of it.
pub proof fn lemma_zeros_begin(t: ToldRanges, k: int, r: MemRange)
    requires
        0 <= k < t.laid.len(),
        r.addrs().subset_of(t.laid[k].at.addrs()),
        forall|x: Addr| #[trigger] covers(t.laid[k], x) ==> byte_at(t.laid[k], x) == 0,
        forall|j: int| k < j < t.laid.len() ==> apart(t.laid[k], #[trigger] t.laid[j]),
    ensures
        else_zeros(t, r),
{
    reveal(else_zeros);
    assert forall|x: Addr| #[trigger] r.addrs().contains(x) implies newest(t.laid, x) == Some(k)
        && byte_at(t.laid[k], x) == 0 by {
        assert(covers(t.laid[k], x));
        assert forall|j: int| k < j < t.laid.len() implies !covers(#[trigger] t.laid[j], x) by {
            assert(apart(t.laid[k], t.laid[j]));
        }
        lemma_newest_is(t.laid, x, k);
    }
}

/// The zeros stay when an array with a number is laid, and when one without is laid elsewhere.
pub proof fn lemma_zeros_stay(
    t: ToldRanges,
    r: MemRange,
    v2: RangeView,
    a: Laid,
    id: Option<LaidId>,
)
    requires
        else_zeros(t, r),
        t.ids.len() == t.laid.len(),
        id is Some || r.addrs().disjoint(a.at.addrs()),
    ensures
        else_zeros(t.with(v2, a, id), r),
{
    reveal(else_zeros);
    assert forall|x: Addr| #[trigger] r.addrs().contains(x) implies (newest(
        t.laid.push(a),
        x,
    ) matches Some(i) && (t.ids.push(id)[i] is None ==> byte_at(t.laid.push(a)[i], x) == 0)) by {
        lemma_newest_push(t.laid, a, x);
        lemma_newest(t.laid, x);
    }
}

/// The zeros stay when an array of which no byte is visible is dropped.
pub proof fn lemma_zeros_drop(t: ToldRanges, r: MemRange, i: int)
    requires
        else_zeros(t, r),
        t.ids.len() == t.laid.len(),
        0 <= i < t.laid.len(),
        unseen(t.laid, i),
    ensures
        else_zeros(t.without(i), r),
{
    reveal(else_zeros);
    assert forall|x: Addr| #[trigger] r.addrs().contains(x) implies (newest(
        t.laid.remove(i),
        x,
    ) matches Some(j) && (t.ids.remove(i)[j] is None ==> byte_at(t.laid.remove(i)[j], x) == 0)) by {
        lemma_newest_dropped(t.laid, i, x);
    }
}

/// The bytes of `all` on part `part` are those that array `a` has from byte `part.over.offset` on:
/// what a copy of that part leaves.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn has_part(all: Laid, part: PieceOver, a: Laid) -> bool {
    let to = part.at - all.at.base;
    all.bytes.subrange(to, to + part.len) == a.bytes.subrange(
        part.over.offset as int,
        part.over.offset + part.len,
    )
}

/// **`all` is put together out of the parts `parts` of its range**: on each it has the bytes of the
/// array that the map names there, and it is zero elsewhere.
#[verifier::opaque]
pub open spec fn put_together(t: ToldRanges, parts: Seq<PieceOver>, all: Laid) -> bool {
    &&& forall|k: int, i: int|
        #![trigger parts[k], t.ids[i]]
        0 <= k < parts.len() && 0 <= i < t.laid.len() && t.ids[i] == Some(parts[k].over.id)
            ==> has_part(all, parts[k], t.laid[i])
    &&& forall|x: Addr| #[trigger]
        covers(all, x) && !in_parts(parts, x.offset) ==> byte_at(all, x) == 0
}

/// **The memory has the bytes that the backend puts together** out of what `RangeMap::pieces` gives
/// for a range, and out of zeros where it gives nothing. So they may go to a chip as one argument,
/// and be laid there without a change (`story::lemma_lay_all_same`). Where the parts leave no byte
/// out, `else_zeros` holds by itself (`lemma_no_gap`).
pub proof fn lemma_gathered(t: ToldRanges, parts: Seq<PieceOver>, all: Laid)
    requires
        tells(t),
        all.at.device == t.dev && laid_whole(all),
        forall|i: int| 0 <= i < t.laid.len() ==> laid_whole(#[trigger] t.laid[i]),
        forall|k: int|
            0 <= k < parts.len() ==> part_of(
                t.map.of,
                all.at.base as int,
                (all.at.base + all.at.len) as int,
                #[trigger] parts[k],
            ),
        forall|a: int| #[trigger]
            t.map.of.contains_key(a) && all.at.base <= a < all.at.base + all.at.len ==> in_parts(
                parts,
                a,
            ),
        put_together(t, parts, all),
        else_zeros(t, all.at),
    ensures
        mem_has(mem_of(t.laid), all),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    reveal(mem_has);
    let m = mem_of(laid);
    assert forall|x: Addr| #[trigger] covers(all, x) implies m.bytes.contains_key(x) && m.bytes[x]
        == byte_at(all, x) by {
        assert(x == on(dev, x.offset));
        assert(all.at.addrs().contains(x));
        if in_parts(parts, x.offset) {
            reveal(in_parts);
            let k = choose|k: int| #[trigger] in_part(parts, k, x.offset);
            lemma_byte_of_part(t, parts, all, k, x.offset);
        } else {
            reveal(put_together);
            reveal(else_zeros);
            assert(!v.of.contains_key(x.offset));
            reveal(tells);
        }
    }
}

/// A byte of part `k` is the memory's.
proof fn lemma_byte_of_part(t: ToldRanges, parts: Seq<PieceOver>, all: Laid, k: int, a: int)
    requires
        tells(t),
        laid_whole(all),
        forall|i: int| 0 <= i < t.laid.len() ==> laid_whole(#[trigger] t.laid[i]),
        in_part(parts, k, a),
        part_of(t.map.of, all.at.base as int, (all.at.base + all.at.len) as int, parts[k]),
        put_together(t, parts, all),
    ensures
        mem_of(t.laid).bytes.contains_key(on(t.dev, a)),
        mem_of(t.laid).bytes[on(t.dev, a)] == byte_at(all, on(t.dev, a)),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    let (part, x) = (parts[k], on(dev, a));
    let i = lemma_piece(t, all.at.base as int, (all.at.base + all.at.len) as int, part);
    let c = cut(laid[i], part.over.offset as int, part.len as int);
    assert(has_part(all, part, laid[i])) by {
        reveal(put_together);
        assert(ids[i] == Some(parts[k].over.id));
    }
    assert(part.at >= all.at.base && part.at + part.len <= all.at.base + all.at.len) by {
        reveal(part_of);
    }
    assert(covers(c, x));
    assert(laid_whole(laid[i]));
    reveal(mem_has);
    let to = part.at - all.at.base;
    let n = a - part.at;
    assert(all.bytes.subrange(to, to + part.len)[n] == all.bytes[to + n]);
    assert(c.bytes[n] == byte_at(c, x));
}

/// A range of which the map has every byte needs no zeros.
pub proof fn lemma_no_gap(t: ToldRanges, r: MemRange)
    requires
        tells(t),
        r.device == t.dev,
        forall|a: int| r.base <= a < r.base + r.len ==> #[trigger] t.map.of.contains_key(a),
    ensures
        else_zeros(t, r),
{
    let ToldRanges { map: v, dev, laid, ids } = t;
    reveal(else_zeros);
    reveal(tells);
    assert forall|x: Addr| #[trigger] r.addrs().contains(x) implies newest(laid, x) is Some
        && ids[newest(laid, x)->0] is Some by {
        assert(x == on(dev, x.offset));
        assert(v.of.contains_key(x.offset));
        assert(is_owner(t, newest(laid, on(dev, x.offset)), v.of[x.offset]));
    }
}

} // verus!
