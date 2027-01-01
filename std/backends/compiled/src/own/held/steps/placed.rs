//! **Where the results of a step come to lie**, one after another in the order of the request: chip
//! by chip, and result by result. For proofs alone.
#[cfg(verus_keep_ghost)]
use super::super::super::calls::given::*;
#[cfg(verus_keep_ghost)]
use super::super::super::decide::may::*;
#[cfg(verus_keep_ghost)]
use super::super::super::view::{got_result, goes_to, is_donated, new_before, step_done, OwnerView};
#[cfg(verus_keep_ghost)]
use super::super::super::words::ResultGoes;
#[cfg(verus_keep_ghost)]
use super::emptied::*;
use super::super::super::ids::DeviceValue;
use super::super::super::view::ValueView;
use super::super::super::words::StepRequest;
use coral_backend_compiled_model::calls::{ArrayKind, ChipLists};
use vstd::prelude::*;

verus! {

/// Result `i2` of chip `c2` is one of the request's, and stands before result `i` of chip `c`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(crate) open spec fn before(r: StepRequest, c2: int, i2: int, c: int, i: int) -> bool {
    0 <= c2 < r.chips@.len() && 0 <= i2 < r.chips@[c2].gives@.len() && (c2 < c || (c2 == c && i2
        < i))
}

/// Value `x` is named for a result before result `i` of chip `c`.
#[verifier::opaque]
pub(crate) open spec fn named_before(r: StepRequest, x: DeviceValue, c: int, i: int) -> bool {
    exists|c2: int, i2: int|
        before(r, c2, i2, c, i) && #[trigger] r.chips@[c2].gives@[i2] == ResultGoes::Into(x)
}

/// The value that has result `i` of chip `c`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(crate) open spec fn result_at(
    kinds: Seq<ArrayKind>,
    gave: Seq<ChipLists>,
    c: int,
    i: int,
) -> ValueView {
    ValueView { chip: c, kind: kinds[i], bytes: Some(gave[c].arrays[i].bytes) }
}

/// A step whose results take their places.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
pub(crate) ghost struct Placing {
    /// The values before the first of them did, when what is taken for good had left.
    pub mid: IMap<DeviceValue, ValueView>,
    /// The request.
    pub r: StepRequest,
    /// Of which kinds the results are on each chip.
    pub kinds: Seq<ArrayKind>,
    /// What they hold.
    pub gave: Seq<ChipLists>,
}

/// **The results before result `i` of chip `c` are in their places**: `now` are the values `mid`
/// with these, `made` are the new ones so far.
#[verifier::opaque]
pub(crate) open spec fn placed_to(
    p: Placing,
    now: IMap<DeviceValue, ValueView>,
    made: Seq<DeviceValue>,
    c: int,
    i: int,
) -> bool {
    &&& made.len() == new_before(p.r, c, i)
    &&& made.no_duplicates()
    &&& forall|k: int| 0 <= k < made.len() ==> !p.mid.contains_key(#[trigger] made[k])
    &&& forall|x: DeviceValue| #[trigger]
        now.contains_key(x) <==> p.mid.contains_key(x) || made.contains(x)
    &&& forall|c2: int, i2: int|
        before(p.r, c2, i2, c, i) ==> (#[trigger] goes_to(p.r, made, c2, i2) matches Some(x)
            ==> now.contains_key(x) && now[x] == result_at(p.kinds, p.gave, c2, i2))
    &&& forall|x: DeviceValue| #[trigger]
        p.mid.contains_key(x) && !named_before(p.r, x, c, i) ==> now[x] == p.mid[x]
}

/// Later in the request there are no fewer new values.
pub(crate) proof fn lemma_new_grows(r: StepRequest, c: int, i: int, c2: int, i2: int)
    requires
        0 <= c <= c2,
        0 <= i,
        0 <= i2,
        c == c2 ==> i <= i2,
        c < c2 ==> i <= r.chips@[c].gives@.len(),
    ensures
        0 <= new_before(r, c, i) <= new_before(r, c2, i2),
    decreases c2, i2,
{
    if i2 > 0 {
        if c == c2 && i == i2 {
            lemma_new_grows(r, c, i - 1, c2, i2 - 1);
        } else {
            lemma_new_grows(r, c, i, c2, i2 - 1);
        }
    } else if c2 > 0 {
        let n = r.chips@[c2 - 1].gives@.len() as int;
        if c == c2 {
            lemma_new_grows(r, c2 - 1, n, c2 - 1, n);
        } else {
            lemma_new_grows(r, c, i, c2 - 1, n);
        }
    }
}

/// A result before (`c`, `i`) that makes a new value has a number below that of (`c`, `i`).
proof fn lemma_new_below(r: StepRequest, c2: int, i2: int, c: int, i: int)
    requires
        before(r, c2, i2, c, i),
        0 <= i,
        r.chips@[c2].gives@[i2] is New,
    ensures
        0 <= new_before(r, c2, i2) < new_before(r, c, i),
{
    lemma_new_grows(r, c2, i2, c2, i2);
    lemma_new_grows(r, c2, i2 + 1, c, i);
}

/// Nothing is placed yet.
pub(crate) proof fn lemma_none_placed(p: Placing)
    ensures
        placed_to(p, p.mid, Seq::empty(), 0, 0),
{
    let r = p.r;
    let mid = p.mid;
    reveal(placed_to);
}

/// The next result goes to nobody.
pub(crate) proof fn lemma_placed_nowhere(
    p: Placing,
    now: IMap<DeviceValue, ValueView>,
    made: Seq<DeviceValue>,
    c: int,
    i: int,
)
    requires
        placed_to(p, now, made, c, i),
        before(p.r, c, i, c, i + 1),
        p.r.chips@[c].gives@[i] is Nowhere,
    ensures
        placed_to(p, now, made, c, i + 1),
{
    let r = p.r;
    let mid = p.mid;
    reveal(placed_to);
    reveal(named_before);
    assert forall|x: DeviceValue| #[trigger]
        mid.contains_key(x) && !named_before(r, x, c, i + 1) implies now[x] == mid[x] by {
        lemma_named_stays(r, x, c, i);
    }
}

/// Who is named before a result is named before the next one too.
proof fn lemma_named_stays(r: StepRequest, x: DeviceValue, c: int, i: int)
    ensures
        named_before(r, x, c, i) ==> named_before(r, x, c, i + 1),
{
    reveal(named_before);
    if named_before(r, x, c, i) {
        let (c2, i2) = choose|c2: int, i2: int|
            before(r, c2, i2, c, i) && #[trigger] r.chips@[c2].gives@[i2] == ResultGoes::Into(x);
        assert(before(r, c2, i2, c, i + 1));
    }
}

/// **Until its result comes, the value that the next result goes into is as it was**, of the
/// result's chip and kind.
pub(crate) proof fn lemma_into_waits(
    v: OwnerView,
    p: Placing,
    now: IMap<DeviceValue, ValueView>,
    made: Seq<DeviceValue>,
    c: int,
    i: int,
)
    requires
        may_send(v, p.r),
        p.kinds == asked_of(v, p.r).gives,
        emptied(v.values, p.mid, all_for_good(p.r, asked_of(v, p.r).donated)),
        placed_to(p, now, made, c, i),
        has_result(p.r, c, i),
        p.r.chips@[c].gives@[i] is Into,
    ensures
        ({
            let x = p.r.chips@[c].gives@[i]->Into_0;
            p.mid.contains_key(x) && now.contains_key(x) && now[x].chip == c && now[x].kind
                == p.kinds[i]
        }),
{
    let r = p.r;
    let x = r.chips@[c].gives@[i]->Into_0;
    lemma_result(v, r, c, i);
    assert(p.mid.contains_key(x) && p.mid[x].chip == c && p.mid[x].kind == p.kinds[i]) by {
        reveal(emptied);
    }
    assert(!named_before(r, x, c, i)) by {
        reveal(named_before);
        if named_before(r, x, c, i) {
            let (c2, i2) = choose|c2: int, i2: int|
                before(r, c2, i2, c, i) && #[trigger] r.chips@[c2].gives@[i2] == ResultGoes::Into(
                    x,
                );
            lemma_given_once(v, r, (c, i), (c2, i2));
        }
    }
    reveal(placed_to);
}

/// The next result goes into the value that the request names.
pub(crate) proof fn lemma_placed_into(
    v: OwnerView,
    p: Placing,
    now: IMap<DeviceValue, ValueView>,
    made: Seq<DeviceValue>,
    c: int,
    i: int,
)
    requires
        may_send(v, p.r),
        placed_to(p, now, made, c, i),
        before(p.r, c, i, c, i + 1),
        p.r.chips@[c].gives@[i] is Into,
        p.mid.contains_key(p.r.chips@[c].gives@[i]->Into_0),
    ensures
        placed_to(
            p,
            now.insert(p.r.chips@[c].gives@[i]->Into_0, result_at(p.kinds, p.gave, c, i)),
            made,
            c,
            i + 1,
        ),
{
    let r = p.r;
    let mid = p.mid;
    reveal(placed_to);
    let y = r.chips@[c].gives@[i]->Into_0;
    let then = now.insert(y, result_at(p.kinds, p.gave, c, i));
    assert forall|c2: int, i2: int| before(r, c2, i2, c, i + 1) implies (#[trigger] goes_to(
        r,
        made,
        c2,
        i2,
    ) matches Some(x) ==> then.contains_key(x) && then[x] == result_at(
        p.kinds,
        p.gave,
        c2,
        i2,
    )) by {
        if !(c2 == c && i2 == i) {
            assert(before(r, c2, i2, c, i));
            if r.chips@[c2].gives@[i2] is New {
                lemma_new_below(r, c2, i2, c, i);
                assert(!mid.contains_key(made[new_before(r, c2, i2)]));
            }
            assert(goes_to(r, made, c2, i2) != Some(y)) by {
                if r.chips@[c2].gives@[i2] == r.chips@[c].gives@[i] {
                    lemma_given_once(v, r, (c, i), (c2, i2));
                }
            }
        }
    }
    assert forall|x: DeviceValue| #[trigger]
        mid.contains_key(x) && !named_before(r, x, c, i + 1) implies then[x] == mid[x] by {
        lemma_named_stays(r, x, c, i);
        reveal(named_before);
        assert(r.chips@[c].gives@[i] == ResultGoes::Into(y));
        assert(named_before(r, y, c, i + 1));
    }
}

/// The next result goes into a new value.
pub(crate) proof fn lemma_placed_new(
    p: Placing,
    now: IMap<DeviceValue, ValueView>,
    made: Seq<DeviceValue>,
    c: int,
    i: int,
    y: DeviceValue,
)
    requires
        placed_to(p, now, made, c, i),
        before(p.r, c, i, c, i + 1),
        p.r.chips@[c].gives@[i] is New,
        !now.contains_key(y),
    ensures
        placed_to(p, now.insert(y, result_at(p.kinds, p.gave, c, i)), made.push(y), c, i + 1),
{
    let r = p.r;
    let mid = p.mid;
    reveal(placed_to);
    let then = now.insert(y, result_at(p.kinds, p.gave, c, i));
    let more = made.push(y);
    assert(more[made.len() as int] == y);
    assert(!made.contains(y));
    assert forall|x: DeviceValue| #[trigger] more.contains(x) <==> made.contains(x) || x == y by {
        if made.contains(x) {
            assert(more[made.index_of(x)] == x);
        }
        if more.contains(x) && x != y {
            assert(made[more.index_of(x)] == x);
        }
    }
    assert forall|c2: int, i2: int| before(r, c2, i2, c, i + 1) implies (#[trigger] goes_to(
        r,
        more,
        c2,
        i2,
    ) matches Some(x) ==> then.contains_key(x) && then[x] == result_at(
        p.kinds,
        p.gave,
        c2,
        i2,
    )) by {
        if !(c2 == c && i2 == i) {
            assert(before(r, c2, i2, c, i));
            if r.chips@[c2].gives@[i2] is New {
                lemma_new_below(r, c2, i2, c, i);
            }
            assert(goes_to(r, more, c2, i2) == goes_to(r, made, c2, i2));
        }
    }
    assert forall|x: DeviceValue| #[trigger]
        mid.contains_key(x) && !named_before(r, x, c, i + 1) implies then[x] == mid[x] by {
        lemma_named_stays(r, x, c, i);
        assert(now.contains_key(x));
    }
}

/// Behind the last result of a chip stands the first of the next.
pub(crate) proof fn lemma_placed_chip(
    p: Placing,
    now: IMap<DeviceValue, ValueView>,
    made: Seq<DeviceValue>,
    c: int,
)
    requires
        0 <= c < p.r.chips@.len(),
        placed_to(p, now, made, c, p.r.chips@[c].gives@.len() as int),
    ensures
        placed_to(p, now, made, c + 1, 0),
{
    let r = p.r;
    let mid = p.mid;
    reveal(placed_to);
    let n = r.chips@[c].gives@.len() as int;
    assert forall|c2: int, i2: int| before(r, c2, i2, c + 1, 0) implies before(
        r,
        c2,
        i2,
        c,
        n,
    ) by {}
    assert forall|x: DeviceValue| #[trigger]
        mid.contains_key(x) && !named_before(r, x, c + 1, 0) implies now[x] == mid[x] by {
        reveal(named_before);
        if named_before(r, x, c, n) {
            let (c2, i2) = choose|c2: int, i2: int|
                before(r, c2, i2, c, n) && #[trigger] r.chips@[c2].gives@[i2] == ResultGoes::Into(
                    x,
                );
            assert(before(r, c2, i2, c + 1, 0));
        }
    }
}

/// A value that no result was named for so far is as it was.
proof fn lemma_unnamed_stays(
    p: Placing,
    now: IMap<DeviceValue, ValueView>,
    made: Seq<DeviceValue>,
    c: int,
    i: int,
    x: DeviceValue,
)
    requires
        placed_to(p, now, made, c, i),
        p.mid.contains_key(x),
        !named_before(p.r, x, c, i),
    ensures
        now[x] == p.mid[x],
{
    reveal(placed_to);
}

/// **With all results in their places the step is done.**
pub(crate) proof fn lemma_all_placed(
    v: OwnerView,
    v2: OwnerView,
    p: Placing,
    made: Seq<DeviceValue>,
)
    requires
        emptied(v.values, p.mid, all_for_good(p.r, asked_of(v, p.r).donated)),
        p.kinds == asked_of(v, p.r).gives,
        placed_to(p, v2.values, made, p.r.chips@.len() as int, 0),
    ensures
        step_done(v, v2, p.r, made, p.gave),
{
    let r = p.r;
    let mid = p.mid;
    let gave = p.gave;
    reveal(emptied);
    reveal(placed_to);
    reveal(step_done);
    let n = r.chips@.len() as int;
    assert forall|x: DeviceValue| #[trigger]
        v.values.contains_key(x) && !got_result(r, made, x) implies v2.values[x] == if is_donated(
        v,
        r,
        x,
    ) {
        ValueView { bytes: None, ..v.values[x] }
    } else {
        v.values[x]
    } by {
        lemma_all_donated(v, r);
        assert(all_for_good(r, asked_of(v, r).donated).contains(x) <==> is_donated(v, r, x));
        assert(mid.contains_key(x));
        assert(!named_before(r, x, n, 0)) by {
            reveal(named_before);
            reveal(got_result);
            if named_before(r, x, n, 0) {
                let (c2, i2) = choose|c2: int, i2: int|
                    before(r, c2, i2, n, 0) && #[trigger] r.chips@[c2].gives@[i2]
                        == ResultGoes::Into(x);
                assert(goes_to(r, made, c2, i2) == Some(x));
            }
        }
        lemma_unnamed_stays(p, v2.values, made, n, 0, x);
        if is_donated(v, r, x) {
            assert(mid[x] == ValueView { bytes: None, ..v.values[x] });
        } else {
            assert(mid[x] == v.values[x]);
        }
    }
    assert forall|c: int, i: int|
        0 <= c < r.chips@.len() && 0 <= i < r.chips@[c].gives@.len() implies (#[trigger] goes_to(
        r,
        made,
        c,
        i,
    ) matches Some(x) ==> v2.values.contains_key(x) && v2.values[x] == (ValueView {
        chip: c,
        kind: asked_of(v, r).gives[i],
        bytes: Some(gave[c].arrays[i].bytes),
    })) by {
        assert(before(r, c, i, n, 0));
    }
}

} // verus!
