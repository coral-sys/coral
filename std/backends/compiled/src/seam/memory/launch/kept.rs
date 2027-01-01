//! **What stays while a launch is prepared**, as lemmas: an array that is cut out of a copy of the
//! host's joins the copy (`lemma_cut_joins`), what one argument found is there for the launch still
//! (`lemma_source_stays`), and the zeros that were made are nobody else's ([`made_apart`]).
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
use super::super::{Laid, RangeContents, Span};
#[cfg(verus_keep_ghost)]
use super::super::CutArray;
#[cfg(verus_keep_ghost)]
use super::grown::*;
#[cfg(verus_keep_ghost)]
use super::request::*;
#[cfg(verus_keep_ghost)]
use super::sources::*;
#[cfg(verus_keep_ghost)]
use super::spans::*;
#[cfg(verus_keep_ghost)]
use super::{Made, Source};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramArrayWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::own::view::OwnerView;
use coral_spec::execution::memory::{DeviceId, Mem};
use vstd::prelude::*;

verus! {

/// Copy `n` of the table has one more array cut out of it, and no other entry is another.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn has_cut_more(
    laid: Map<u64, Laid>,
    laid2: Map<u64, Laid>,
    n: u64,
    cut: CutArray,
) -> bool {
    &&& laid.contains_key(n) && laid2 == laid.insert(n, laid2[n])
    &&& laid[n] matches Laid::Host { bytes, cuts } && (laid2[n] matches Laid::Host {
        bytes: b2,
        cuts: c2,
    } && b2 == bytes && c2@ == cuts@.push(cut))
}

/// No value stands twice in the list.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn each_once(values: Seq<(usize, DeviceValue)>) -> bool {
    forall|j: int, k: int|
        0 <= j < k < values.len() ==> (#[trigger] values[j]).1 != (#[trigger] values[k]).1
}

/// Where a value stands once a cut has joined: in the new cut, or where it stood.
proof fn lemma_place_after(
    laid: Map<u64, Laid>,
    laid2: Map<u64, Laid>,
    n: u64,
    cut: CutArray,
    p: ValuePlace,
)
    requires
        has_cut_more(laid, laid2, n, cut),
    ensures
        p.id == n && p.cut == Some(laid[n]->cuts@.len() as int) ==> (value_at(
            laid2,
            p,
        ) matches Some(x) ==> 0 <= p.at < cut.values@.len() && x == cut.values@[p.at].1),
        !(p.id == n && p.cut == Some(laid[n]->cuts@.len() as int)) ==> value_at(laid2, p)
            == value_at(laid, p),
{
    reveal(value_at);
}

/// **No value stands at two places after it**, if those of the cut stood nowhere.
proof fn lemma_once_with_cut(laid: Map<u64, Laid>, laid2: Map<u64, Laid>, n: u64, cut: CutArray)
    requires
        values_once(laid),
        has_cut_more(laid, laid2, n, cut),
        each_once(cut.values@),
        listed(cut.values@).disjoint(named(laid)),
    ensures
        values_once(laid2),
        named(laid2).subset_of(named(laid).union(listed(cut.values@))),
{
    let new = Some(laid[n]->cuts@.len() as int);
    assert forall|p: ValuePlace|
        p.id == n && p.cut == new && (#[trigger] value_at(laid2, p)) is Some implies listed(
        cut.values@,
    ).contains(value_at(laid2, p)->0) by {
        lemma_place_after(laid, laid2, n, cut, p);
        reveal(listed);
    }
    assert forall|p: ValuePlace|
        !(p.id == n && p.cut == new) && (#[trigger] value_at(laid2, p)) is Some implies named(
        laid,
    ).contains(value_at(laid2, p)->0) by {
        lemma_place_after(laid, laid2, n, cut, p);
        reveal(named);
        reveal(names_value);
        assert(value_at(laid, p) == Some(value_at(laid2, p)->0));
    }
    assert forall|x: DeviceValue| #[trigger] named(laid2).contains(x) implies named(laid).union(
        listed(cut.values@),
    ).contains(x) by {
        reveal(named);
        reveal(names_value);
        let p = choose|p: ValuePlace| #[trigger] value_at(laid2, p) == Some(x);
        assert(value_at(laid2, p) == Some(x));
    }
    assert forall|p: ValuePlace, q: ValuePlace|
        (#[trigger] value_at(laid2, p)) is Some && value_at(laid2, p) == #[trigger] value_at(
            laid2,
            q,
        ) implies p == q by {
        let x = value_at(laid2, p)->0;
        assert(value_at(laid2, p) == Some(x) && value_at(laid2, q) == Some(x));
        lemma_place_after(laid, laid2, n, cut, p);
        lemma_place_after(laid, laid2, n, cut, q);
        if p.id == n && p.cut == new && q.id == n && q.cut == new {
            reveal(each_once);
            assert(cut.values@[p.at].1 == cut.values@[q.at].1);
        } else if !(p.id == n && p.cut == new) && !(q.id == n && q.cut == new) {
            reveal(values_once);
        } else {
            assert(listed(cut.values@).contains(x) && named(laid).contains(x));
        }
    }
    reveal(values_once);
}

impl RangeContents {
    /// **A cut joins its copy, and the memory is as right as before.** The cut holds the bytes of
    /// its part, and the memory did not name its values.
    pub(in crate::seam::memory) proof fn lemma_cut_joins(
        &self,
        m2: &RangeContents,
        o: OwnerView,
        dev: DeviceId,
        id: LaidId,
        cut: CutArray,
    )
        requires
            self.wf(o, dev),
            m2.same_but_table(self),
            has_cut_more(self.laid@, m2.laid@, id.0, cut),
            forall|i: int|
                0 <= i < self.told().ids.len() && #[trigger] self.told().ids[i] == Some(id)
                    ==> cut_holds(o, cut, self.told().laid[i]),
            each_once(cut.values@),
            listed(cut.values@).disjoint(named(self.laid@)),
        ensures
            m2.wf(o, dev),
            named(m2.laid@).subset_of(named(self.laid@).union(listed(cut.values@))),
    {
        let t = self.told();
        self.lemma_parts(o, dev);
        lemma_once_with_cut(self.laid@, m2.laid@, id.0, cut);
        assert(numbers_right(t, m2.laid@)) by {
            reveal(numbers_right);
        }
        assert(entries_hold(o, t, m2.laid@)) by {
            reveal(entries_hold);
            assert forall|i: int| #![trigger t.ids[i]] 0 <= i < t.ids.len() implies entry_holds(
                o,
                t,
                m2.laid@,
                i,
            ) by {
                assert(entry_holds(o, t, self.laid@, i));
                if t.ids[i] == Some(id) {
                    reveal(holds_all);
                }
            }
        }
        reveal(memory_right);
        reveal(RangeContents::wf);
    }
}

// ---------------------------------------------------------------- what an argument found
/// **Source `s` has arrays that hold what memory `m` has on `span`**, as the value `w`.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn source_right(
    o: OwnerView,
    laid: Map<u64, Laid>,
    made: Seq<Made>,
    w: ProgramArrayWire,
    want: LaidBytesAt,
    s: Source,
) -> bool {
    arrays_from(laid, made, s) matches Some(values) && values_hold(o, w, values, want.bytes())
}

/// The bytes that a memory has on a range of its device.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, read by proofs only"))]
pub(in crate::seam::memory) ghost struct LaidBytesAt {
    /// The memory.
    pub m: Mem,
    /// Its device.
    pub dev: DeviceId,
    /// The range.
    pub span: Span,
}

impl LaidBytesAt {
    /// These bytes.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(in crate::seam::memory) open spec fn bytes(self) -> Seq<u8> {
        mem_laid(self.m, on_device(self.dev, self.span)).bytes
    }
}

/// Every source has the arrays that it had.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn sources_stay(
    laid: Map<u64, Laid>,
    made: Seq<Made>,
    laid2: Map<u64, Laid>,
    made2: Seq<Made>,
) -> bool {
    forall|s: Source|
        (#[trigger] arrays_from(laid, made, s)) is Some ==> arrays_from(laid2, made2, s)
            == arrays_from(laid, made, s)
}

/// The owner has each value as before, and may have more.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn values_stay(o: OwnerView, o2: OwnerView) -> bool {
    &&& o2.chips == o.chips
    &&& forall|x: DeviceValue| #[trigger]
        o.values.contains_key(x) ==> o2.values.contains_key(x) && o2.values[x] == o.values[x]
}

/// What was added took nothing away.
pub(in crate::seam::memory) proof fn lemma_added_stay(
    o: OwnerView,
    o2: OwnerView,
    values: Seq<(usize, DeviceValue)>,
)
    requires
        added(o, o2, values),
    ensures
        values_stay(o, o2),
{
    reveal(added);
    reveal(values_stay);
}

/// A cut that joins a copy leaves every source, and so do zeros that are made.
pub(in crate::seam::memory) proof fn lemma_sources_stay(
    laid: Map<u64, Laid>,
    made: Seq<Made>,
    laid2: Map<u64, Laid>,
    made2: Seq<Made>,
    n: u64,
    cut: CutArray,
)
    requires
        laid2 == laid || has_cut_more(laid, laid2, n, cut),
        made.is_prefix_of(made2),
    ensures
        sources_stay(laid, made, laid2, made2),
{
    reveal(sources_stay);
    assert forall|s: Source| (#[trigger] arrays_from(laid, made, s)) is Some implies arrays_from(
        laid2,
        made2,
        s,
    ) == arrays_from(laid, made, s) by {
        match s {
            Source::Zeros(at) => {
                assert(made2[at as int] == made[at as int]);
            },
            _ => {},
        }
    }
}

/// Values that hold bytes hold them still.
pub(in crate::seam::memory) proof fn lemma_held_stay(
    o: OwnerView,
    o2: OwnerView,
    w: ProgramArrayWire,
    values: Seq<(usize, DeviceValue)>,
    all: Seq<u8>,
)
    requires
        values_hold(o, w, values, all),
        values_stay(o, o2),
    ensures
        values_hold(o2, w, values, all),
{
    reveal(values_stay);
    assert forall|k: int| 0 <= k < values.len() implies o2.values.contains_key(
        (#[trigger] values[k]).1,
    ) && o2.values[values[k].1] == o.values[values[k].1] by {
        reveal(values_hold);
    }
    lemma_values_stay(o, o2, w, values, all);
}

/// **What an argument found is there still.**
pub(in crate::seam::memory) proof fn lemma_source_stays(
    o: OwnerView,
    o2: OwnerView,
    laid: Map<u64, Laid>,
    made: Seq<Made>,
    laid2: Map<u64, Laid>,
    made2: Seq<Made>,
)
    requires
        values_stay(o, o2),
        sources_stay(laid, made, laid2, made2),
    ensures
        forall|w: ProgramArrayWire, want: LaidBytesAt, s: Source| #[trigger]
            source_right(o, laid, made, w, want, s) ==> source_right(o2, laid2, made2, w, want, s),
{
    assert forall|w: ProgramArrayWire, want: LaidBytesAt, s: Source| #[trigger]
        source_right(o, laid, made, w, want, s) implies source_right(
        o2,
        laid2,
        made2,
        w,
        want,
        s,
    ) by {
        reveal(source_right);
        reveal(sources_stay);
        lemma_held_stay(o, o2, w, arrays_from(laid, made, s)->0, want.bytes());
    }
}

// ---------------------------------------------------------------- the zeros that were made
/// **The zeros that a launch made are nobody else's**: each hold what memory `m` has on their
/// range, the memory names none of their values, and no two have one.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn made_apart(
    o: OwnerView,
    laid: Map<u64, Laid>,
    m: Mem,
    dev: DeviceId,
    made: Seq<Made>,
) -> bool {
    &&& forall|k: int|
        0 <= k < made.len() ==> made_right(
            o,
            LaidBytesAt { m, dev, span: made[k].span },
            #[trigger] made[k],
        )
    &&& forall|k: int|
        0 <= k < made.len() ==> listed((#[trigger] made[k]).array.values@).disjoint(named(laid))
    &&& forall|j: int, k: int|
        0 <= j < k < made.len() ==> listed((#[trigger] made[j]).array.values@).disjoint(
            listed((#[trigger] made[k]).array.values@),
        )
}

/// One array of zeros holds what the memory has on its range, and lists each value once.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn made_right(
    o: OwnerView,
    want: LaidBytesAt,
    one: Made,
) -> bool {
    &&& size_of(kind_of(one.array.wire)) == one.span.len
    &&& values_hold(o, one.array.wire, one.array.values@, want.bytes())
    &&& each_once(one.array.values@)
}

/// Values that hold bytes are the owner's.
pub(in crate::seam::memory) proof fn lemma_held_owned(
    o: OwnerView,
    w: ProgramArrayWire,
    values: Seq<(usize, DeviceValue)>,
    all: Seq<u8>,
)
    requires
        values_hold(o, w, values, all),
    ensures
        forall|x: DeviceValue| #[trigger] listed(values).contains(x) ==> o.values.contains_key(x),
{
    reveal(values_hold);
    reveal(listed);
}

/// The owner of the values, and the table that names some of them, at one moment.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, read by proofs only"))]
pub(in crate::seam::memory) ghost struct Named {
    /// The owner.
    pub owner: OwnerView,
    /// The table.
    pub laid: Map<u64, Laid>,
}

/// **They stay so while values are added that the owner did not have**, whether the memory names
/// these now or not.
pub(in crate::seam::memory) proof fn lemma_made_stay(
    before: Named,
    after: Named,
    m: Mem,
    dev: DeviceId,
    made: Seq<Made>,
    new: ISet<DeviceValue>,
)
    requires
        made_apart(before.owner, before.laid, m, dev, made),
        values_stay(before.owner, after.owner),
        forall|x: DeviceValue| #[trigger] new.contains(x) ==> !before.owner.values.contains_key(x),
        named(after.laid).subset_of(named(before.laid).union(new)),
    ensures
        made_apart(after.owner, after.laid, m, dev, made),
{
    let (o, o2, laid, laid2) = (before.owner, after.owner, before.laid, after.laid);
    reveal(made_apart);
    assert forall|k: int| 0 <= k < made.len() implies made_right(
        o2,
        LaidBytesAt { m, dev, span: made[k].span },
        #[trigger] made[k],
    ) && listed(made[k].array.values@).disjoint(named(laid2)) by {
        let (one, want) = (made[k], LaidBytesAt { m, dev, span: made[k].span });
        assert(made_right(o, want, one));
        reveal(made_right);
        lemma_held_stay(o, o2, one.array.wire, one.array.values@, want.bytes());
        lemma_held_owned(o, one.array.wire, one.array.values@, want.bytes());
        assert forall|x: DeviceValue| #[trigger]
            listed(one.array.values@).contains(x) implies !named(laid2).contains(x) by {
            assert(o.values.contains_key(x));
            if named(laid2).contains(x) {
                assert(named(laid).union(new).contains(x));
            }
        }
    }
}

/// **Zeros that were just made join them.**
pub(in crate::seam::memory) proof fn lemma_made_joins(
    o: OwnerView,
    o2: OwnerView,
    laid: Map<u64, Laid>,
    m: Mem,
    dev: DeviceId,
    made: Seq<Made>,
    one: Made,
)
    requires
        made_apart(o, laid, m, dev, made),
        added(o, o2, one.array.values@),
        made_right(o2, LaidBytesAt { m, dev, span: one.span }, one),
        forall|x: DeviceValue| #[trigger] named(laid).contains(x) ==> o.values.contains_key(x),
    ensures
        made_apart(o2, laid, m, dev, made.push(one)),
{
    let new = listed(one.array.values@);
    lemma_added_stay(o, o2, one.array.values@);
    assert forall|x: DeviceValue| #[trigger] new.contains(x) implies !o.values.contains_key(x) by {
        reveal(added);
        reveal(listed);
    }
    lemma_made_stay(Named { owner: o, laid }, Named { owner: o2, laid }, m, dev, made, new);
    let all = made.push(one);
    assert forall|k: int| 0 <= k < made.len() implies listed(
        (#[trigger] made[k]).array.values@,
    ).disjoint(new) by {
        reveal(made_apart);
        let want = LaidBytesAt { m, dev, span: made[k].span };
        assert(made_right(o, want, made[k]));
        reveal(made_right);
        lemma_held_owned(o, made[k].array.wire, made[k].array.values@, want.bytes());
    }
    reveal(made_apart);
    assert forall|j: int, k: int| 0 <= j < k < all.len() implies listed(
        (#[trigger] all[j]).array.values@,
    ).disjoint(listed((#[trigger] all[k]).array.values@)) by {
        assert(all[j] == made[j]);
        if k < made.len() {
            assert(all[k] == made[k]);
        }
    }
}

} // verus!
