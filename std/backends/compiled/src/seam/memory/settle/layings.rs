//! **The arrays that are still to be laid, for proofs** ([`Laying`]): zeros that the program took
//! for good, and new results. Each holds its bytes for the owner, and no value of one is another's
//! or the memory's ([`all_ready`]). So they stay ready while the ones before them are laid or given
//! up (`lemma_ready_on`).
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::kept::{each_once, lemma_held_owned};
#[cfg(verus_keep_ghost)]
use super::super::launch::spans::on_device;
#[cfg(verus_keep_ghost)]
use super::super::launch::whole::lemma_same_mem_lay;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
pub(super) use super::after::Laying;
#[cfg(verus_keep_ghost)]
use super::super::{Laid, LaidArray, Span};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramArrayWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::own::view::OwnerView;
use crate::own::DeviceValue;
use vstd::prelude::*;

verus! {

/// The values hold the bytes of the array, one for each address of its range.
#[verifier::opaque]
pub(super) open spec fn is_ready(o: OwnerView, dev: DeviceId, y: Laying) -> bool {
    &&& y.over.at == on_device(dev, y.span) && laid_whole(y.over)
    &&& 0 < y.span.len && y.span.at + y.span.len <= u64::MAX
    &&& size_of(kind_of(y.wire)) == y.span.len && y.values.len() > 0
    &&& values_hold(o, y.wire, y.values, y.over.bytes) && each_once(y.values)
}

/// **All arrays from place `k` on may be laid, one after the other**: each is ready, and no value
/// of one is another's or the memory's.
#[verifier::opaque]
pub(super) open spec fn all_ready(
    o: OwnerView,
    dev: DeviceId,
    names: ISet<DeviceValue>,
    s: Seq<Laying>,
    k: int,
) -> bool {
    &&& forall|j: int| k <= j < s.len() && (#[trigger] s[j]).lies ==> is_ready(o, dev, s[j])
    &&& forall|j: int| k <= j < s.len() ==> listed((#[trigger] s[j]).values).disjoint(names)
    &&& forall|i: int, j: int|
        k <= i < j < s.len() ==> listed((#[trigger] s[i]).values).disjoint(
            listed((#[trigger] s[j]).values),
        )
}

/// The first `n` of them that are laid, as the memory gets them.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn laid_of(s: Seq<Laying>, n: int) -> Seq<LaidBytes>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else if s[n - 1].lies {
        laid_of(s, n - 1).push(s[n - 1].over)
    } else {
        laid_of(s, n - 1)
    }
}

/// `a` is one of the first `n` arrays of the list, and it lies.
#[verifier::opaque]
pub(super) open spec fn is_one_of(s: Seq<Laying>, n: int, a: LaidBytes) -> bool {
    exists|k: int| 0 <= k < n && (#[trigger] s[k]).lies && s[k].over == a
}

/// These are just the arrays of the list that lie.
pub(super) proof fn lemma_laid_of(s: Seq<Laying>, n: int)
    requires
        0 <= n <= s.len(),
    ensures
        forall|m: int|
            0 <= m < laid_of(s, n).len() ==> is_one_of(s, n, #[trigger] laid_of(s, n)[m]),
        forall|k: int| 0 <= k < n && (#[trigger] s[k]).lies ==> laid_of(s, n).contains(s[k].over),
    decreases n,
{
    if n > 0 {
        lemma_laid_of(s, n - 1);
        let (had, now) = (laid_of(s, n - 1), laid_of(s, n));
        assert forall|m: int| 0 <= m < now.len() implies is_one_of(s, n, #[trigger] now[m]) by {
            reveal(is_one_of);
            if m < had.len() {
                assert(now[m] == had[m]);
                assert(is_one_of(s, n - 1, had[m]));
            } else {
                assert(s[n - 1].lies && s[n - 1].over == now[m]);
            }
        }
        assert forall|k: int| 0 <= k < n && (#[trigger] s[k]).lies implies now.contains(
            s[k].over,
        ) by {
            if k < n - 1 {
                assert(had.contains(s[k].over));
                let m = choose|m: int| 0 <= m < had.len() && had[m] == s[k].over;
                assert(now[m] == s[k].over);
            } else {
                assert(now[now.len() - 1] == s[k].over);
            }
        }
    }
}

/// An array stays ready while the owner gives up values that are not its own.
proof fn lemma_one_ready_on(
    o: OwnerView,
    o2: OwnerView,
    dev: DeviceId,
    y: Laying,
    gone: ISet<DeviceValue>,
)
    requires
        is_ready(o, dev, y),
        gave_up(o, o2, gone),
        listed(y.values).disjoint(gone),
    ensures
        is_ready(o2, dev, y),
{
    reveal(is_ready);
    lemma_held_owned(o, y.wire, y.values, y.over.bytes);
    reveal(gave_up);
    assert forall|k: int| 0 <= k < y.values.len() implies o2.values.contains_key(
        (#[trigger] y.values[k]).1,
    ) && o2.values[y.values[k].1] == o.values[y.values[k].1] by {
        let x = y.values[k].1;
        assert(listed(y.values).contains(x)) by {
            reveal(listed);
        }
        assert(o.values.contains_key(x) && !gone.contains(x));
    }
    lemma_values_stay(o, o2, y.wire, y.values, y.over.bytes);
}

/// **What comes later stays ready**: the owner gave up only values of the memory or of the arrays
/// before, and the memory names only what it named and the values of these.
pub(super) proof fn lemma_ready_on(
    o: OwnerView,
    o2: OwnerView,
    dev: DeviceId,
    names: ISet<DeviceValue>,
    names2: ISet<DeviceValue>,
    s: Seq<Laying>,
    k: int,
)
    requires
        0 <= k < s.len(),
        all_ready(o, dev, names, s, k),
        gave_up(o, o2, names.union(listed(s[k].values))),
        names2.subset_of(names.union(listed(s[k].values))),
    ensures
        all_ready(o2, dev, names2, s, k + 1),
{
    let gone = names.union(listed(s[k].values));
    reveal(all_ready);
    assert forall|j: int| k + 1 <= j < s.len() implies listed((#[trigger] s[j]).values).disjoint(
        gone,
    ) by {
        assert(listed(s[k].values).disjoint(listed(s[j].values)));
        assert(listed(s[j].values).disjoint(names));
    }
    assert forall|j: int| k + 1 <= j < s.len() && (#[trigger] s[j]).lies implies is_ready(
        o2,
        dev,
        s[j],
    ) by {
        lemma_one_ready_on(o, o2, dev, s[j], gone);
    }
    assert forall|j: int| k + 1 <= j < s.len() implies listed((#[trigger] s[j]).values).disjoint(
        names2,
    ) by {
        assert(listed(s[j].values).disjoint(gone));
    }
}

/// The owner, and what the memory names, at one moment.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
pub(super) ghost struct AtOnce {
    /// The owner of the values.
    pub owner: OwnerView,
    /// The values that the memory names.
    pub names: ISet<DeviceValue>,
}

/// **The next array was laid**: the ones behind it stay ready, and the memory has one more of the
/// list.
pub(super) proof fn lemma_laid_next(
    a: AtOnce,
    b: AtOnce,
    dev: DeviceId,
    s: Seq<Laying>,
    k: int,
    base: Seq<LaidBytes>,
    was: Seq<LaidBytes>,
)
    requires
        0 <= k < s.len(),
        s[k].lies,
        all_ready(a.owner, dev, a.names, s, k),
        gave_up(a.owner, b.owner, a.names),
        b.names.subset_of(a.names.union(listed(s[k].values))),
        mem_of(was) == mem_of(base + laid_of(s, k)),
    ensures
        all_ready(b.owner, dev, b.names, s, k + 1),
        mem_of(was.push(s[k].over)) == mem_of(base + laid_of(s, k + 1)),
        b.owner == (OwnerView { values: b.owner.values, ..a.owner }),
{
    let gone = a.names.union(listed(s[k].values));
    lemma_gave_none(a.owner, gone);
    lemma_gave_more(a.owner, a.owner, b.owner, gone, a.names);
    lemma_ready_on(a.owner, b.owner, dev, a.names, b.names, s, k);
    assert(b.owner == (OwnerView { values: b.owner.values, ..a.owner })) by {
        reveal(gave_up);
    }
    let one = seq![s[k].over];
    lemma_same_mem_lay(was, base + laid_of(s, k), one);
    assert(was + one =~= was.push(s[k].over));
    assert(base + laid_of(s, k) + one =~= base + laid_of(s, k + 1));
}

/// **The next array may be laid**: `array` has its values, and is its kind of array on the same
/// chips.
pub(super) proof fn lemma_next_may_lie(
    o: OwnerView,
    dev: DeviceId,
    laid: Map<u64, Laid>,
    s: Seq<Laying>,
    k: int,
    array: LaidArray,
)
    requires
        0 <= k < s.len(),
        s[k].lies,
        all_ready(o, dev, named(laid), s, k),
        kind_of(array.wire) == kind_of(s[k].wire) && array.wire.place == s[k].wire.place,
        array.values@ == s[k].values,
    ensures
        may_lie(o, laid, dev, s[k].span, Laid::Array(array)),
        over_span(o, dev, s[k].span, Laid::Array(array)) == s[k].over,
        s[k].span.len > 0 && s[k].span.at + s[k].span.len <= u64::MAX,
        entry_lists(Laid::Array(array)) == listed(s[k].values),
{
    let (y, it) = (s[k], Laid::Array(array));
    assert(is_ready(o, dev, y) && listed(y.values).disjoint(named(laid))) by {
        reveal(all_ready);
    }
    reveal(is_ready);
    assert(values_hold(o, array.wire, array.values@, y.over.bytes)) by {
        reveal(values_hold);
    }
    assert(bytes_of(o, it) == y.over.bytes) by {
        reveal(values_hold);
        assert(o.values[array.values@[0].1].bytes == Some(y.over.bytes));
    }
    assert(over_span(o, dev, y.span, it) == y.over);
    assert(holds_all(o, it, y.over)) by {
        reveal(holds_all);
    }
    assert forall|n: u64| values_once(#[trigger] alone(n, it)) by {
        lemma_alone_once(n, array);
    }
    reveal(may_lie);
}

/// **An array whose values hold `bytes` may be laid**, one for each address of its range, if the
/// table names none of them.
pub(in crate::seam::memory) proof fn lemma_array_may_lie(
    o: OwnerView,
    dev: DeviceId,
    laid: Map<u64, Laid>,
    span: Span,
    array: LaidArray,
    bytes: Seq<u8>,
)
    requires
        values_hold(o, array.wire, array.values@, bytes),
        array.values@.len() > 0 && bytes.len() == span.len,
        size_of(kind_of(array.wire)) == span.len,
        each_once(array.values@),
        listed(array.values@).disjoint(named(laid)),
    ensures
        may_lie(o, laid, dev, span, Laid::Array(array)),
        over_span(o, dev, span, Laid::Array(array)).bytes == bytes,
{
    let it = Laid::Array(array);
    assert(bytes_of(o, it) == bytes) by {
        reveal(values_hold);
        assert(o.values[array.values@[0].1].bytes == Some(bytes));
    }
    assert(holds_all(o, it, over_span(o, dev, span, it))) by {
        reveal(holds_all);
    }
    assert forall|n: u64| values_once(#[trigger] alone(n, it)) by {
        lemma_alone_once(n, array);
    }
    reveal(may_lie);
}

/// A list that has each value once stands in a table of its own.
proof fn lemma_alone_once(n: u64, array: LaidArray)
    requires
        each_once(array.values@),
    ensures
        values_once(alone(n, Laid::Array(array))),
{
    let one = alone(n, Laid::Array(array));
    assert forall|p: ValuePlace| (#[trigger] value_at(one, p)) is Some implies p.id == n
        && p.cut is None && 0 <= p.at < array.values@.len() && value_at(one, p) == Some(
        array.values@[p.at].1,
    ) by {
        reveal(value_at);
    }
    reveal(values_once);
    assert forall|p: ValuePlace, q: ValuePlace|
        (#[trigger] value_at(one, p)) is Some && value_at(one, p) == #[trigger] value_at(
            one,
            q,
        ) implies p == q by {
        reveal(each_once);
        assert(array.values@[p.at].1 == array.values@[q.at].1);
    }
}

// ---------------------------------------------------------------- the memory
/// **The memory of two lists is one**: `base` is `had` with some of the arrays `all` in place of
/// what they cover, and `more` has the others. No two of `all` share a byte.
pub(super) proof fn lemma_one_memory(
    base: Seq<LaidBytes>,
    had: Seq<LaidBytes>,
    more: Seq<LaidBytes>,
    all: Seq<LaidBytes>,
)
    requires
        forall|m: int| 0 <= m < more.len() ==> all.contains(#[trigger] more[m]),
        forall|g: int, g2: int|
            0 <= g < g2 < all.len() ==> (#[trigger] all[g]).at.addrs().disjoint(
                (#[trigger] all[g2]).at.addrs(),
            ),
        forall|x: Addr|
            (#[trigger] newest(all, x)) is Some && newest(more, x) is None ==> newest(
                base,
                x,
            ) is Some && base[newest(base, x)->0] == all[newest(all, x)->0],
        forall|x: Addr|
            (#[trigger] newest(all, x)) is None ==> newest(base, x) == newest(had, x) && (newest(
                had,
                x,
            ) matches Some(j) ==> base[j] == had[j]),
    ensures
        mem_of(base + more) == mem_of(had + all),
{
    let (l, r) = (base + more, had + all);
    assert forall|x: Addr|
        (#[trigger] newest(l, x)) is Some == newest(r, x) is Some && (newest(l, x) is Some
            ==> l[newest(l, x)->0] == r[newest(r, x)->0]) by {
        lemma_newest_append(base, more, x);
        lemma_newest_append(had, all, x);
        lemma_newest(base, x);
        lemma_newest(had, x);
        lemma_newest(more, x);
        lemma_newest(all, x);
        match newest(more, x) {
            Some(m) => {
                assert(all.contains(more[m]));
                let g = choose|g: int| 0 <= g < all.len() && all[g] == more[m];
                assert(covers(all[g], x));
                assert(newest(all, x) is Some);
                let g2 = newest(all, x)->0;
                assert(g == g2) by {
                    if g < g2 {
                        assert(all[g].at.addrs().disjoint(all[g2].at.addrs()));
                    } else if g2 < g {
                        assert(all[g2].at.addrs().disjoint(all[g].at.addrs()));
                    }
                }
                assert(l[base.len() + m] == more[m]);
                assert(r[had.len() + g] == all[g]);
            },
            None => {
                match newest(all, x) {
                    Some(g) => {
                        let j = newest(base, x)->0;
                        assert(l[j] == base[j]);
                        assert(r[had.len() + g] == all[g]);
                    },
                    None => {
                        if let Some(j) = newest(had, x) {
                            assert(l[j] == base[j]);
                            assert(r[j] == had[j]);
                        }
                    },
                }
            },
        }
    }
    assert(mem_of(l).bytes =~= mem_of(r).bytes) by {
        assert forall|x: Addr|
            (#[trigger] mem_of(l).bytes.contains_key(x) <==> mem_of(r).bytes.contains_key(x)) && (
            mem_of(l).bytes.contains_key(x) ==> mem_of(l).bytes[x] == mem_of(r).bytes[x]) by {
            let _ = newest(l, x);
        }
    }
}

} // verus!
