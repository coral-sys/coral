//! **What the memory of a device is, for proofs** ([`RangeContents::told`]), and its one invariant
//! ([`RangeContents::wf`]). The files above the memory name them and never open them.
//!
//! `told` is a list of arrays, the last one laid last, whose memory is that of all that were ever
//! laid. It need not grow by one for each: an upload may write into the bytes of an array that is
//! there. So a file above rests on the memory (`mem`), never on the length of the list. At its
//! bottom lie zeros over every address of the device, so a byte that nothing was laid over is zero.
//! What the host's copies and the owner's values hold is held against that list.
#[cfg(verus_keep_ghost)]
use super::{CutArray, Laid, LaidArray};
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
use coral_plan_schema::program::ProgramArrayWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use super::RangeContents;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- a value on the chips
/// **The values hold the bytes `all`** as the value `w`: each chip that has it is in the list once,
/// by the chips, with a value of the owner that has all of its bytes. No value here is cut over the
/// chips: a start refuses a program that has one.
#[verifier::opaque]
pub(super) open spec fn values_hold(
    o: OwnerView,
    w: ProgramArrayWire,
    values: Seq<(usize, DeviceValue)>,
    all: Seq<u8>,
) -> bool {
    &&& is_whole(w.place)
    &&& forall|k: int|
        0 <= k < values.len() ==> (#[trigger] values[k]).0 < o.chips && chips_of(
            w.place,
            o.chips,
        ).contains(values[k].0 as int) && o.values.contains_key(values[k].1)
            && o.values[values[k].1] == (ValueView {
            chip: values[k].0 as int,
            kind: kind_of(w),
            bytes: Some(all),
        })
    &&& forall|j: int, k: int|
        0 <= j < k < values.len() ==> (#[trigger] values[j]).0 < (#[trigger] values[k]).0
    &&& forall|chip: int|
        0 <= chip < o.chips && #[trigger] chips_of(w.place, o.chips).contains(chip) ==> has_chip(
            values,
            chip,
        )
}

/// The list has an array for chip `chip`.
#[verifier::opaque]
pub(super) open spec fn has_chip(values: Seq<(usize, DeviceValue)>, chip: int) -> bool {
    exists|k: int| 0 <= k < values.len() && (#[trigger] values[k]).0 == chip
}

// ---------------------------------------------------------------- what lies there
/// Arrays that were cut out of a copy of the host's hold the bytes of their part of `a`.
#[verifier::opaque]
pub(super) open spec fn cut_holds(o: OwnerView, c: CutArray, a: LaidBytes) -> bool {
    let len = size_of(kind_of(c.wire));
    &&& c.from + len <= a.at.len
    &&& values_hold(o, c.wire, c.values@, a.bytes.subrange(c.from as int, c.from + len))
}

/// **What the memory keeps of an array has the array's bytes**: a copy of the host's is these, and
/// each cut of it holds its part; an array of the chips is one whose values hold them.
#[verifier::opaque]
pub(super) open spec fn holds_all(o: OwnerView, it: Laid, a: LaidBytes) -> bool {
    match it {
        Laid::Host { bytes, cuts } => bytes@ == a.bytes && forall|c: int|
            0 <= c < cuts@.len() ==> cut_holds(o, #[trigger] cuts@[c], a),
        Laid::Array(LaidArray { wire, values, .. }) => size_of(kind_of(wire)) == a.at.len
            && values_hold(o, wire, values@, a.bytes),
    }
}

/// A place where the memory names a value: entry `at` of an array's list, or of the list of cut
/// `cut` of a copy.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
pub(super) ghost struct ValuePlace {
    /// The number of what lies there.
    pub id: u64,
    /// The cut, of a copy of the host's.
    pub cut: Option<int>,
    /// The entry.
    pub at: int,
}

/// The lists of values that stand at a place, if it is one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn values_at(laid: Map<u64, Laid>, p: ValuePlace) -> Option<
    Seq<(usize, DeviceValue)>,
> {
    if !laid.contains_key(p.id) {
        None
    } else {
        match (laid[p.id], p.cut) {
            (Laid::Array(array), None) => Some(array.values@),
            (Laid::Host { cuts, .. }, Some(c)) => if 0 <= c < cuts@.len() {
                Some(cuts@[c].values@)
            } else {
                None
            },
            _ => None,
        }
    }
}

/// The value at a place.
#[verifier::opaque]
pub(super) open spec fn value_at(laid: Map<u64, Laid>, p: ValuePlace) -> Option<DeviceValue> {
    match values_at(laid, p) {
        Some(values) => if 0 <= p.at < values.len() {
            Some(values[p.at].1)
        } else {
            None
        },
        None => None,
    }
}

/// The memory names the value `x`.
#[verifier::opaque]
pub(super) open spec fn names_value(laid: Map<u64, Laid>, x: DeviceValue) -> bool {
    exists|p: ValuePlace| #[trigger] value_at(laid, p) == Some(x)
}

/// **No value stands at two places.** So when one array is given up, no other loses a byte.
#[verifier::opaque]
pub(super) open spec fn values_once(laid: Map<u64, Laid>) -> bool {
    forall|p: ValuePlace, q: ValuePlace|
        (#[trigger] value_at(laid, p)) is Some && value_at(laid, p) == #[trigger] value_at(laid, q)
            ==> p == q
}

/// The list of arrays: zeros at its bottom, which alone have no number, and each array with a byte
/// for each address of its range.
#[verifier::opaque]
pub(super) open spec fn list_right(t: ToldRanges) -> bool {
    &&& t.laid.len() > 0 && t.laid.len() == t.ids.len()
    &&& t.laid[0] == all_zeros(t.dev)
    &&& forall|i: int| 0 <= i < t.ids.len() ==> ((#[trigger] t.ids[i]) is None <==> i == 0)
    &&& forall|i: int| 0 <= i < t.laid.len() ==> laid_whole(#[trigger] t.laid[i])
}

/// The table has an entry for each number that has a byte in the map, and no other.
#[verifier::opaque]
pub(super) open spec fn numbers_right(t: ToldRanges, laid: Map<u64, Laid>) -> bool {
    forall|n: u64| #[trigger] laid.contains_key(n) <==> lives(t.map.of, LaidId(n))
}

/// Array `i` of the list has its bytes in the table, if there is an entry for its number.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn entry_holds(
    o: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    i: int,
) -> bool {
    match t.ids[i] {
        Some(id) => laid.contains_key(id.0) ==> holds_all(o, laid[id.0], t.laid[i]),
        None => true,
    }
}

/// Each entry of the table holds the bytes of its array.
#[verifier::opaque]
pub(super) open spec fn entries_hold(o: OwnerView, t: ToldRanges, laid: Map<u64, Laid>) -> bool {
    forall|i: int| #![trigger t.ids[i]] 0 <= i < t.ids.len() ==> entry_holds(o, t, laid, i)
}

/// **The invariant, over its parts**: the map tells the newest array of each byte; what the table
/// has at a number holds that array's bytes; no value stands at two places.
#[verifier::opaque]
pub(super) open spec fn memory_right(o: OwnerView, t: ToldRanges, laid: Map<u64, Laid>) -> bool {
    &&& tells(t) && list_right(t)
    &&& numbers_right(t, laid) && entries_hold(o, t, laid)
    &&& values_once(laid)
}

/// A device over which nothing was laid: the zeros alone, under an empty map.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam) open spec fn begun(dev: DeviceId) -> ToldRanges {
    ToldRanges {
        map: RangeView { allocations: Seq::empty(), of: IMap::empty(), newest: None },
        dev,
        laid: Seq::empty().push(all_zeros(dev)),
        ids: Seq::empty().push(None),
    }
}

impl RangeContents {
    /// The map, and a list of arrays with the memory of all that were laid.
    pub(in crate::seam) open(super) spec fn told(&self) -> ToldRanges {
        ToldRanges { map: self.map@, ..self.told@ }
    }

    /// **The memory of the device**: each byte of the newest array over it, and zero where nothing
    /// was laid.
    pub(in crate::seam) open(super) spec fn mem(&self) -> Mem {
        mem_of(self.told().laid)
    }

    /// The memory names the value `x`: no one else may give it up or write into it.
    pub(in crate::seam) open(super) spec fn names(&self, x: DeviceValue) -> bool {
        names_value(self.laid@, x)
    }

    /// **The invariant**, for the owner `o` of the values and the device `dev`.
    #[verifier::opaque]
    pub(in crate::seam) open(super) spec fn wf(&self, o: OwnerView, dev: DeviceId) -> bool {
        &&& self.told().dev == dev
        &&& self.map@.newest matches Some(id) ==> id.0 <= self.next
        &&& memory_right(o, self.told(), self.laid@)
    }

    /// The invariant holds of a memory over which nothing was laid, whoever owns the values.
    pub(super) proof fn lemma_begun(&self, o: OwnerView)
        requires
            self.told() == begun(self.told().dev),
            self.laid@ == Map::<u64, Laid>::empty(),
        ensures
            self.wf(o, self.told().dev),
    {
        let t = self.told();
        let dev = t.dev;
        lemma_tells_nothing(t.map, dev);
        lemma_lay_untold(
            ToldRanges { map: t.map, dev, laid: Seq::empty(), ids: Seq::empty() },
            all_zeros(dev),
        );
        reveal(RangeContents::wf);
        reveal(memory_right);
        reveal(list_right);
        reveal(numbers_right);
        reveal(lives);
        reveal(entries_hold);
        reveal(values_once);
        reveal(value_at);
    }

    /// An allocation changes nothing that the invariant speaks of.
    pub(super) proof fn lemma_allocated(&self, m2: &RangeContents, o: OwnerView, dev: DeviceId)
        requires
            self.wf(o, dev),
            m2.map@.of == self.map@.of && m2.map@.newest == self.map@.newest,
            m2.told@ == self.told@ && m2.laid == self.laid && m2.next == self.next,
        ensures
            m2.wf(o, dev),
    {
        reveal(RangeContents::wf);
        reveal(memory_right);
        lemma_alloc(self.told(), m2.map@);
        reveal(list_right);
        reveal(numbers_right);
        reveal(entries_hold);
    }

    /// The invariant's parts.
    pub(super) proof fn lemma_parts(&self, o: OwnerView, dev: DeviceId)
        requires
            self.wf(o, dev),
        ensures
            self.told().dev == dev,
            tells(self.told()),
            list_right(self.told()),
            numbers_right(self.told(), self.laid@),
            entries_hold(o, self.told(), self.laid@),
            values_once(self.laid@),
    {
        reveal(RangeContents::wf);
        reveal(memory_right);
    }

    /// The list is that of the device `dev`.
    pub(in crate::seam) proof fn lemma_on_dev(&self, o: OwnerView, dev: DeviceId)
        requires
            self.wf(o, dev),
        ensures
            self.told().dev == dev,
    {
        self.lemma_parts(o, dev);
    }

    /// The memory is that of all that was laid, for those who see only the names of the two.
    pub(in crate::seam) proof fn lemma_mem(&self)
        ensures
            self.mem() == mem_of(self.told().laid),
    {
    }

    /// **A value that the memory names is one of the owner's.** So a new value of the owner is none
    /// of the memory's.
    pub(in crate::seam) proof fn lemma_named(&self, o: OwnerView, dev: DeviceId, x: DeviceValue)
        requires
            self.wf(o, dev),
            self.names(x),
        ensures
            o.values.contains_key(x),
    {
        self.lemma_parts(o, dev);
        lemma_named_value(o, self.told(), self.laid@, x);
    }

    /// **The owner may change what the memory does not name**: calls that ran nothing, new values,
    /// and what a launch made and gave up again.
    pub(in crate::seam) proof fn lemma_owner_went_on(
        &self,
        o: OwnerView,
        o2: OwnerView,
        dev: DeviceId,
    )
        requires
            self.wf(o, dev),
            o2.chips == o.chips,
            forall|x: DeviceValue| #[trigger]
                self.names(x) ==> o2.values.contains_key(x) && o2.values[x] == o.values[x],
        ensures
            self.wf(o2, dev),
    {
        reveal(RangeContents::wf);
        reveal(memory_right);
        assert forall|x: DeviceValue| #[trigger]
            names_value(self.laid@, x) implies o2.values.contains_key(x) && o2.values[x]
            == o.values[x] by {
            assert(self.names(x));
        }
        lemma_entries_stay(o, o2, self.told(), self.laid@);
    }

    /// **What lies at a number** of the table: array `i` of the list, on this device, whose bytes
    /// the entry holds.
    pub(super) proof fn lemma_at_number(&self, o: OwnerView, dev: DeviceId, id: LaidId) -> (i: int)
        requires
            self.wf(o, dev),
            self.laid@.contains_key(id.0),
        ensures
            0 < i < self.told().laid.len(),
            self.told().ids[i] == Some(id),
            self.told().laid[i].at.device == dev,
            laid_whole(self.told().laid[i]),
            holds_all(o, self.laid@[id.0], self.told().laid[i]),
    {
        self.lemma_parts(o, dev);
        lemma_entry(o, self.told(), self.laid@, id)
    }

    /// A number that the map has at a byte is in the table.
    pub(super) proof fn lemma_in_table(&self, o: OwnerView, dev: DeviceId, a: int)
        requires
            self.wf(o, dev),
            self.map@.of.contains_key(a),
        ensures
            self.laid@.contains_key(self.map@.of[a].id.0),
    {
        self.lemma_parts(o, dev);
        reveal(numbers_right);
        reveal(lives);
        assert(lives(self.told().map.of, LaidId(self.map@.of[a].id.0)));
    }

    /// **A cut of a copy holds the bytes of its part**, which lies inside the copy.
    pub(super) proof fn lemma_cut(&self, o: OwnerView, dev: DeviceId, id: LaidId, c: int) -> (i:
        int)
        requires
            self.wf(o, dev),
            self.laid@.contains_key(id.0),
            self.laid@[id.0] matches Laid::Host { cuts, .. } && 0 <= c < cuts@.len(),
        ensures
            0 < i < self.told().laid.len(),
            self.told().ids[i] == Some(id),
            self.told().laid[i].at.device == dev,
            self.laid@[id.0]->Host_bytes@ == self.told().laid[i].bytes,
            cut_holds(o, self.laid@[id.0]->cuts@[c], self.told().laid[i]),
    {
        let i = self.lemma_at_number(o, dev, id);
        reveal(holds_all);
        i
    }

    /// **Where nothing was laid the memory is zero**, on every range of the device.
    pub(in crate::seam) proof fn lemma_else_zeros(&self, o: OwnerView, dev: DeviceId, r: MemRange)
        requires
            self.wf(o, dev),
            r.device == dev,
            r.base + r.len <= u64::MAX + 1,
        ensures
            else_zeros(self.told(), r),
    {
        self.lemma_parts(o, dev);
        lemma_zeros_under(self.told(), r);
    }
}

// ---------------------------------------------------------------- the parts, one by one
/// The place in the list of what lies at a number, and what the entry holds.
pub(super) proof fn lemma_entry(
    o: OwnerView,
    t: ToldRanges,
    laid: Map<u64, Laid>,
    id: LaidId,
) -> (i: int)
    requires
        tells(t),
        list_right(t),
        numbers_right(t, laid),
        entries_hold(o, t, laid),
        laid.contains_key(id.0),
    ensures
        0 < i < t.laid.len(),
        t.ids[i] == Some(id),
        t.laid[i].at.device == t.dev,
        laid_whole(t.laid[i]),
        holds_all(o, laid[id.0], t.laid[i]),
{
    reveal(numbers_right);
    reveal(list_right);
    reveal(entries_hold);
    assert(LaidId(id.0) == id);
    let i = lemma_place_of(t, id);
    assert(t.ids[i] is Some);
    i
}

/// A list that holds bytes has values of the owner alone.
proof fn lemma_values_owned(
    o: OwnerView,
    w: ProgramArrayWire,
    values: Seq<(usize, DeviceValue)>,
    all: Seq<u8>,
)
    requires
        values_hold(o, w, values, all),
    ensures
        forall|k: int| 0 <= k < values.len() ==> o.values.contains_key((#[trigger] values[k]).1),
{
    reveal(values_hold);
}

/// A named value is one of the owner's.
proof fn lemma_named_value(o: OwnerView, t: ToldRanges, laid: Map<u64, Laid>, x: DeviceValue)
    requires
        tells(t),
        list_right(t),
        numbers_right(t, laid),
        entries_hold(o, t, laid),
        names_value(laid, x),
    ensures
        o.values.contains_key(x),
{
    reveal(names_value);
    reveal(value_at);
    let p = choose|p: ValuePlace| #[trigger] value_at(laid, p) == Some(x);
    let i = lemma_entry(o, t, laid, LaidId(p.id));
    reveal(holds_all);
    match laid[p.id] {
        Laid::Array(LaidArray { wire, values, .. }) => {
            lemma_values_owned(o, wire, values@, t.laid[i].bytes);
            assert(values@[p.at].1 == x);
        },
        Laid::Host { bytes, cuts } => {
            reveal(cut_holds);
            let c = cuts@[p.cut->0];
            assert(cut_holds(o, c, t.laid[i]));
            let len = size_of(kind_of(c.wire));
            lemma_values_owned(
                o,
                c.wire,
                c.values@,
                t.laid[i].bytes.subrange(c.from as int, c.from + len),
            );
            assert(c.values@[p.at].1 == x);
        },
    }
}

/// A list holds the same bytes under an owner that has the same for its values.
pub(super) proof fn lemma_values_stay(
    o: OwnerView,
    o2: OwnerView,
    w: ProgramArrayWire,
    values: Seq<(usize, DeviceValue)>,
    all: Seq<u8>,
)
    requires
        values_hold(o, w, values, all),
        o2.chips == o.chips,
        forall|k: int|
            0 <= k < values.len() ==> o2.values.contains_key((#[trigger] values[k]).1)
                && o2.values[values[k].1] == o.values[values[k].1],
    ensures
        values_hold(o2, w, values, all),
{
    reveal(values_hold);
}

/// An entry holds the same under an owner that has the same for the values that it names.
pub(super) proof fn lemma_entry_stays(
    o: OwnerView,
    o2: OwnerView,
    laid: Map<u64, Laid>,
    n: u64,
    a: LaidBytes,
)
    requires
        laid.contains_key(n),
        holds_all(o, laid[n], a),
        o2.chips == o.chips,
        forall|p: ValuePlace|
            p.id == n && (#[trigger] value_at(laid, p)) is Some ==> o2.values.contains_key(
                value_at(laid, p)->0,
            ) && o2.values[value_at(laid, p)->0] == o.values[value_at(laid, p)->0],
    ensures
        holds_all(o2, laid[n], a),
{
    reveal(holds_all);
    reveal(value_at);
    match laid[n] {
        Laid::Array(LaidArray { wire, values, .. }) => {
            assert forall|k: int| 0 <= k < values@.len() implies o2.values.contains_key(
                (#[trigger] values@[k]).1,
            ) && o2.values[values@[k].1] == o.values[values@[k].1] by {
                assert(value_at(laid, ValuePlace { id: n, cut: None, at: k }) == Some(
                    values@[k].1,
                ));
            }
            lemma_values_stay(o, o2, wire, values@, a.bytes);
        },
        Laid::Host { bytes, cuts } => {
            assert forall|c: int| 0 <= c < cuts@.len() implies cut_holds(
                o2,
                #[trigger] cuts@[c],
                a,
            ) by {
                reveal(cut_holds);
                let own = cuts@[c];
                let len = size_of(kind_of(own.wire));
                assert forall|k: int| 0 <= k < own.values@.len() implies o2.values.contains_key(
                    (#[trigger] own.values@[k]).1,
                ) && o2.values[own.values@[k].1] == o.values[own.values@[k].1] by {
                    assert(value_at(laid, ValuePlace { id: n, cut: Some(c), at: k }) == Some(
                        own.values@[k].1,
                    ));
                }
                lemma_values_stay(
                    o,
                    o2,
                    own.wire,
                    own.values@,
                    a.bytes.subrange(own.from as int, own.from + len),
                );
            }
        },
    }
}

/// All entries hold the same under an owner that has the same for every value that is named.
proof fn lemma_entries_stay(o: OwnerView, o2: OwnerView, t: ToldRanges, laid: Map<u64, Laid>)
    requires
        entries_hold(o, t, laid),
        o2.chips == o.chips,
        forall|x: DeviceValue| #[trigger]
            names_value(laid, x) ==> o2.values.contains_key(x) && o2.values[x] == o.values[x],
    ensures
        entries_hold(o2, t, laid),
{
    reveal(entries_hold);
    assert forall|i: int| #![trigger t.ids[i]] 0 <= i < t.ids.len() implies entry_holds(
        o2,
        t,
        laid,
        i,
    ) by {
        if t.ids[i] is Some && laid.contains_key((t.ids[i]->0).0) {
            let n = (t.ids[i]->0).0;
            assert forall|p: ValuePlace|
                p.id == n && (#[trigger] value_at(laid, p)) is Some implies o2.values.contains_key(
                value_at(laid, p)->0,
            ) && o2.values[value_at(laid, p)->0] == o.values[value_at(laid, p)->0] by {
                assert(names_value(laid, value_at(laid, p)->0)) by {
                    reveal(names_value);
                }
            }
            lemma_entry_stays(o, o2, laid, n, t.laid[i]);
        }
    }
}

/// The zeros at the bottom are what the memory has where no array with a number lies.
pub(super) proof fn lemma_zeros_under(t: ToldRanges, r: MemRange)
    requires
        list_right(t),
        r.device == t.dev,
        r.base + r.len <= u64::MAX + 1,
    ensures
        else_zeros(t, r),
{
    reveal(list_right);
    lemma_all_zeros(t, r);
}

} // verus!
