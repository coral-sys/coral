//! **Values that are given up, for proofs**: what a list names, what the owner is once it gave
//! those up, and that what may be laid still may.
#[cfg(verus_keep_ghost)]
use super::moves::*;
#[cfg(verus_keep_ghost)]
use super::view::*;
#[cfg(verus_keep_ghost)]
use super::{CutArray, Laid, Span};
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
use coral_spec::execution::memory::{DeviceId, MemRange};
use vstd::prelude::*;

verus! {

/// The values of a list.
#[verifier::opaque]
pub(super) open spec fn listed(values: Seq<(usize, DeviceValue)>) -> ISet<DeviceValue> {
    ISet::new(
        |x: DeviceValue| exists|k: int| 0 <= k < values.len() && (#[trigger] values[k]).1 == x,
    )
}

/// The values of all the cuts.
#[verifier::opaque]
pub(super) open spec fn cuts_listed(cuts: Seq<CutArray>) -> ISet<DeviceValue> {
    ISet::new(
        |x: DeviceValue|
            exists|c: int| 0 <= c < cuts.len() && listed((#[trigger] cuts[c]).values@).contains(x),
    )
}

/// The values that the table names.
#[verifier::opaque]
pub(super) open spec fn named(laid: Map<u64, Laid>) -> ISet<DeviceValue> {
    ISet::new(|x: DeviceValue| names_value(laid, x))
}

/// **The owner gave up values of `gone` alone**, and all else of it is as it was.
#[verifier::opaque]
pub(super) open spec fn gave_up(o: OwnerView, o2: OwnerView, gone: ISet<DeviceValue>) -> bool {
    &&& o2 == (OwnerView { values: o2.values, ..o })
    &&& forall|x: DeviceValue| #[trigger]
        o2.values.contains_key(x) ==> o.values.contains_key(x) && o2.values[x] == o.values[x]
    &&& forall|x: DeviceValue| #[trigger]
        o.values.contains_key(x) && !gone.contains(x) ==> o2.values.contains_key(x)
}

/// None of `gone` is the owner's.
#[verifier::opaque]
pub(super) open spec fn none_left(o: OwnerView, gone: ISet<DeviceValue>) -> bool {
    forall|x: DeviceValue| #[trigger] gone.contains(x) ==> !o.values.contains_key(x)
}

/// Nothing was given up yet.
pub(super) proof fn lemma_gave_none(o: OwnerView, gone: ISet<DeviceValue>)
    ensures
        gave_up(o, o, gone),
        o.calls.is_prefix_of(o.calls),
{
    reveal(gave_up);
}

/// Giving up in two steps.
pub(super) proof fn lemma_gave_more(
    o: OwnerView,
    o1: OwnerView,
    o2: OwnerView,
    gone: ISet<DeviceValue>,
    more: ISet<DeviceValue>,
)
    requires
        gave_up(o, o1, gone),
        gave_up(o1, o2, more),
        more.subset_of(gone),
    ensures
        gave_up(o, o2, gone),
        o2.calls == o.calls,
{
    reveal(gave_up);
    assert forall|x: DeviceValue| #[trigger]
        o.values.contains_key(x) && !gone.contains(x) implies o2.values.contains_key(x) by {
        assert(!more.contains(x));
        assert(o1.values.contains_key(x));
    }
}

/// The values of an entry of the table.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn entry_lists(it: Laid) -> ISet<DeviceValue> {
    match it {
        Laid::Array(array) => listed(array.values@),
        Laid::Host { cuts, .. } => cuts_listed(cuts@),
    }
}

/// What an entry lists, the table names at its number.
pub(super) proof fn lemma_lists_at(laid: Map<u64, Laid>, n: u64, x: DeviceValue)
    requires
        laid.contains_key(n),
    ensures
        entry_lists(laid[n]).contains(x) <==> names_at(laid, n, x),
{
    reveal(listed);
    reveal(cuts_listed);
    reveal(names_at);
    reveal(value_at);
    if entry_lists(laid[n]).contains(x) {
        match laid[n] {
            Laid::Array(array) => {
                let k = choose|k: int|
                    0 <= k < array.values@.len() && (#[trigger] array.values@[k]).1 == x;
                assert(value_at(laid, ValuePlace { id: n, cut: None, at: k }) == Some(x));
            },
            Laid::Host { cuts, .. } => {
                let c = choose|c: int|
                    0 <= c < cuts@.len() && listed((#[trigger] cuts@[c]).values@).contains(x);
                let own = cuts@[c].values@;
                let k = choose|k: int| 0 <= k < own.len() && (#[trigger] own[k]).1 == x;
                assert(value_at(laid, ValuePlace { id: n, cut: Some(c), at: k }) == Some(x));
            },
        }
    }
    if names_at(laid, n, x) {
        let p = choose|p: ValuePlace| p.id == n && #[trigger] value_at(laid, p) == Some(x);
        match laid[n] {
            Laid::Array(array) => {
                assert(array.values@[p.at].1 == x);
            },
            Laid::Host { cuts, .. } => {
                let own = cuts@[p.cut->0];
                assert(own.values@[p.at].1 == x);
                assert(listed(own.values@).contains(x));
            },
        }
    }
}

/// The table names a value just where one of its entries lists it.
pub(super) proof fn lemma_named_by_entry(laid: Map<u64, Laid>, n: u64, x: DeviceValue)
    ensures
        laid.contains_key(n) && entry_lists(laid[n]).contains(x) ==> named(laid).contains(x),
{
    reveal(named);
    reveal(names_value);
    if laid.contains_key(n) && entry_lists(laid[n]).contains(x) {
        lemma_lists_at(laid, n, x);
        reveal(names_at);
    }
}

/// A named value is listed by an entry.
pub(super) proof fn lemma_entry_of(laid: Map<u64, Laid>, x: DeviceValue) -> (n: u64)
    requires
        named(laid).contains(x),
    ensures
        laid.contains_key(n),
        entry_lists(laid[n]).contains(x),
{
    reveal(named);
    reveal(names_value);
    let p = choose|p: ValuePlace| #[trigger] value_at(laid, p) == Some(x);
    assert(laid.contains_key(p.id)) by {
        reveal(value_at);
    }
    assert(names_at(laid, p.id, x)) by {
        reveal(names_at);
    }
    lemma_lists_at(laid, p.id, x);
    p.id
}

/// **The values of entry `n` were given up**: for every other entry the owner is as it was.
pub(super) proof fn lemma_gave_entry(o: OwnerView, o2: OwnerView, laid: Map<u64, Laid>, n: u64)
    requires
        laid.contains_key(n),
        gave_up(o, o2, entry_lists(laid[n])),
    ensures
        same_but_at(o, o2, laid, n),
{
    reveal(gave_up);
    reveal(same_but_at);
    assert forall|x: DeviceValue| #[trigger]
        o.values.contains_key(x) && !names_at(laid, n, x) implies o2.values.contains_key(x)
        && o2.values[x] == o.values[x] by {
        lemma_lists_at(laid, n, x);
    }
}

// ---------------------------------------------------------------- what may be laid
/// The bytes that `it` holds, if it holds any (`holds_all`): the copy's own, or those of its first
/// value. An array that no chip has holds none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn bytes_of(o: OwnerView, it: Laid) -> Seq<u8> {
    match it {
        Laid::Host { bytes, .. } => bytes@,
        Laid::Array(array) => if array.values@.len() > 0 {
            o.values[array.values@[0].1].bytes->0
        } else {
            Seq::empty()
        },
    }
}

/// `it` as an array over the range `span` of the device.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn over_span(o: OwnerView, dev: DeviceId, span: Span, it: Laid) -> LaidBytes {
    LaidBytes {
        at: MemRange { device: dev, base: span.at as nat, len: span.len as nat },
        bytes: bytes_of(o, it),
    }
}

/// The table with `it` alone.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn alone(n: u64, it: Laid) -> Map<u64, Laid> {
    Map::empty().insert(n, it)
}

/// **`it` may be laid over `span`**: it holds bytes, one for each address, and each value that it
/// lists is listed once and none that the table names.
#[verifier::opaque]
pub(super) open spec fn may_lie(
    o: OwnerView,
    laid: Map<u64, Laid>,
    dev: DeviceId,
    span: Span,
    it: Laid,
) -> bool {
    &&& laid_whole(over_span(o, dev, span, it)) && holds_all(o, it, over_span(o, dev, span, it))
    &&& forall|n: u64| values_once(#[trigger] alone(n, it))
    &&& entry_lists(it).disjoint(named(laid))
}

/// **Bytes of the host may always be laid**, one for each address.
pub(super) proof fn lemma_bytes_may_lie(
    o: OwnerView,
    laid: Map<u64, Laid>,
    dev: DeviceId,
    span: Span,
    bytes: Vec<u8>,
    cuts: Vec<CutArray>,
)
    requires
        bytes@.len() == span.len,
        cuts@.len() == 0,
    ensures
        may_lie(o, laid, dev, span, Laid::Host { bytes, cuts }),
{
    reveal(may_lie);
    reveal(holds_all);
    reveal(cuts_listed);
    reveal(values_once);
    reveal(value_at);
}

/// What may be laid still may once the owner gave up values that the table named, and the table
/// names no more than before. Its bytes are the same.
pub(super) proof fn lemma_may_lie_still(
    o: OwnerView,
    o2: OwnerView,
    laid: Map<u64, Laid>,
    laid2: Map<u64, Laid>,
    dev: DeviceId,
    span: Span,
    it: Laid,
)
    requires
        may_lie(o, laid, dev, span, it),
        gave_up(o, o2, named(laid)),
        named(laid2).subset_of(named(laid)),
        span.len > 0,
    ensures
        may_lie(o2, laid2, dev, span, it),
        over_span(o2, dev, span, it) == over_span(o, dev, span, it),
{
    reveal(may_lie);
    let one = alone(0, it);
    let a = over_span(o, dev, span, it);
    assert(one.contains_key(0) && one[0] == it);
    assert forall|p: ValuePlace|
        p.id == 0 && (#[trigger] value_at(one, p)) is Some implies o2.values.contains_key(
        value_at(one, p)->0,
    ) && o2.values[value_at(one, p)->0] == o.values[value_at(one, p)->0] by {
        let x = value_at(one, p)->0;
        lemma_entry_owned(o, one, 0, a, p);
        assert(names_at(one, 0, x)) by {
            reveal(names_at);
        }
        lemma_lists_at(one, 0, x);
        assert(!named(laid).contains(x));
        reveal(gave_up);
        assert(o2.values.contains_key(x));
    }
    assert(o2.chips == o.chips) by {
        reveal(gave_up);
    }
    lemma_entry_stays(o, o2, one, 0, a);
    if let Laid::Array(array) = it {
        if array.values@.len() > 0 {
            let p = ValuePlace { id: 0, cut: None, at: 0 };
            assert(value_at(one, p) == Some(array.values@[0].1)) by {
                reveal(value_at);
            }
            assert(o2.values[array.values@[0].1] == o.values[array.values@[0].1]);
        }
    }
}

/// **What may be laid is laid**: `lemma_laid_over` for it.
pub(super) proof fn lemma_may_be_laid(
    o: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    dev: DeviceId,
    span: Span,
    it: Laid,
    of: Owned,
)
    requires
        memory_right(o, t, laid),
        t.dev == dev,
        t.map.is_new(of.id),
        of.at == span.at && of.len == span.len,
        may_lie(o, laid, dev, span, it),
    ensures
        !laid.contains_key(of.id.0),
        numbers_right(t, laid),
        tells(t.with(view_laid(t.map, of), over_span(o, dev, span, it), Some(of.id))),
        list_right(t.with(view_laid(t.map, of), over_span(o, dev, span, it), Some(of.id))),
        entries_hold(
            o,
            t.with(view_laid(t.map, of), over_span(o, dev, span, it), Some(of.id)),
            laid.insert(of.id.0, it),
        ),
        values_once(laid.insert(of.id.0, it)),
{
    reveal(may_lie);
    let one = alone(of.id.0, it);
    assert forall|x: DeviceValue| #[trigger] names_value(one, x) implies !names_value(laid, x) by {
        assert(named(one).contains(x)) by {
            reveal(named);
        }
        let n = lemma_entry_of(one, x);
        assert(!named(laid).contains(x));
        reveal(named);
    }
    lemma_laid_over(o, t, laid, of, over_span(o, dev, span, it), it);
    reveal(memory_right);
}

/// A number that is gone is in the table still, and was not taken out before its turn.
pub(super) proof fn lemma_gone_is_there(
    t: ToldRanges,
    laid: Map<u64, Laid>,
    gone: Seq<LaidId>,
    i: int,
)
    requires
        numbers_right(t, laid),
        0 <= i < gone.len(),
        gone.no_duplicates(),
        lives(t.map.of, gone[i]),
    ensures
        laid.contains_key(gone[i].0),
        !gone.take(i).contains(gone[i]),
        LaidId(gone[i].0) == gone[i],
{
    reveal(numbers_right);
    assert(lives(t.map.of, LaidId(gone[i].0)));
}

/// One more of the numbers is gone.
pub(super) proof fn lemma_one_more_gone(gone: Seq<LaidId>, i: int, x: LaidId)
    requires
        0 <= i < gone.len(),
    ensures
        gone.take(i + 1).contains(x) <==> gone.take(i).contains(x) || x == gone[i],
{
    assert(gone.take(i + 1) =~= gone.take(i).push(gone[i]));
    if gone.take(i).contains(x) {
        let k = choose|k: int| 0 <= k < i && gone.take(i)[k] == x;
        assert(gone.take(i + 1)[k] == x);
    }
    if x == gone[i] {
        assert(gone.take(i + 1)[i] == x);
    }
}

/// What the table names after something was laid, it named before, or the new entry lists it.
pub(super) proof fn lemma_named_after(
    laid: Map<u64, Laid>,
    laid2: Map<u64, Laid>,
    id: u64,
    it: Laid,
)
    requires
        forall|n: u64| #[trigger]
            laid2.contains_key(n) ==> (n == id || laid.contains_key(n)) && laid2[n] == laid.insert(
                id,
                it,
            )[n],
    ensures
        named(laid2).subset_of(named(laid).union(entry_lists(it))),
{
    assert forall|x: DeviceValue| named(laid2).contains(x) implies named(laid).union(
        entry_lists(it),
    ).contains(x) by {
        let n = lemma_entry_of(laid2, x);
        if n != id {
            lemma_named_by_entry(laid, n, x);
        }
    }
}

// ---------------------------------------------------------------- cuts and a range
/// The cut shares no byte with `span`, where the copy's first byte lies at `begins`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn is_beside(c: CutArray, begins: int, span: Span) -> bool {
    let from = begins + c.from;
    from + size_of(kind_of(c.wire)) <= span.at || span.at + span.len <= from
}

/// **No cut of a copy that has a byte in `span` shares one with it.** Of a copy with no byte of its
/// own there nothing is said.
#[verifier::opaque]
pub(super) open spec fn cuts_beside(v: RangeView, laid: Map<u64, Laid>, span: Span) -> bool {
    forall|x: int, c: int|
        #![trigger v.of[x], laid[v.of[x].id.0]->cuts@[c]]
        span.at <= x < span.at + span.len && v.of.contains_key(x) && laid.contains_key(v.of[x].id.0)
            && laid[v.of[x].id.0] is Host && 0 <= c < laid[v.of[x].id.0]->cuts@.len() ==> is_beside(
            laid[v.of[x].id.0]->cuts@[c],
            v.of[x].at as int,
            span,
        )
}

/// The cut is one of these.
#[verifier::opaque]
pub(super) open spec fn is_among(c: CutArray, cuts: Seq<CutArray>) -> bool {
    exists|j: int| 0 <= j < cuts.len() && #[trigger] cuts[j] == c
}

/// Each of the cuts is one of those.
#[verifier::opaque]
pub(super) open spec fn are_among(cuts: Seq<CutArray>, of: Seq<CutArray>) -> bool {
    forall|k: int| 0 <= k < cuts.len() ==> is_among(#[trigger] cuts[k], of)
}

/// **The table has what it had, but for cuts that went**: the same numbers, the same arrays, and
/// the same bytes in each copy.
#[verifier::opaque]
pub(super) open spec fn fewer_cuts(laid: Map<u64, Laid>, laid2: Map<u64, Laid>) -> bool {
    &&& forall|n: u64| #[trigger] laid2.contains_key(n) <==> laid.contains_key(n)
    &&& forall|n: u64| #[trigger]
        laid.contains_key(n) ==> match laid[n] {
            Laid::Array(_) => laid2[n] == laid[n],
            Laid::Host { bytes, .. } => laid2[n] is Host && laid2[n]->Host_bytes@ == bytes@,
        }
    &&& forall|n: u64|
        laid.contains_key(n) && laid[n] is Host ==> are_among(
            #[trigger] laid2[n]->cuts@,
            laid[n]->cuts@,
        )
    &&& named(laid2).subset_of(named(laid))
}

} // verus!
