//! **Each source of an argument holds the memory's bytes of its range** ([`mem_laid`]): an array
//! that lies over just that range, a part of a copy of the host's, and zeros where nothing was
//! laid.
//!
//! The argument is the memory's bytes by definition. So nothing here asks how the array came about.
#[cfg(verus_keep_ghost)]
use super::super::view::*;
use super::super::{Flat, RangeContents, Span};
use super::Source;
#[cfg(verus_keep_ghost)]
use super::kept::{source_right, LaidBytesAt};
#[cfg(verus_keep_ghost)]
use super::taking::{lemma_as_one_array, wanted};
#[cfg(verus_keep_ghost)]
use super::Made;
use coral_plan_schema::program::ProgramTakesWire;
use crate::own::view::OwnerView;
use coral_backend_compiled_ranges::{Owned, RangeView};
#[cfg(verus_keep_ghost)]
use super::super::{Laid, LaidArray};
#[cfg(verus_keep_ghost)]
use super::ranges::{is_of, lemma_is_of};
#[cfg(verus_keep_ghost)]
use super::spans::*;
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
use coral_backend_compiled_model::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// **What the memory has on a range, as an array over it.** It is what a launch hands over for an
/// argument.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam) open spec fn mem_laid(m: Mem, at: MemRange) -> LaidBytes {
    LaidBytes {
        at,
        bytes: Seq::new(at.len, |k: int| m.bytes[Addr { device: at.device, offset: at.base + k }]),
    }
}

/// An array whose bytes the memory has is what the memory has there.
pub(in crate::seam) proof fn lemma_is_mem(m: Mem, a: LaidBytes)
    requires
        laid_whole(a),
        mem_has(m, a),
    ensures
        a == mem_laid(m, a.at),
{
    reveal(mem_has);
    assert forall|k: int| 0 <= k < a.at.len implies a.bytes[k] == #[trigger] mem_laid(
        m,
        a.at,
    ).bytes[k] by {
        let x = Addr { device: a.at.device, offset: a.at.base + k };
        assert(covers(a, x));
    }
    assert(a.bytes =~= mem_laid(m, a.at).bytes);
}

impl RangeContents {
    /// The memory has a byte at each address of its device, so it has what it has.
    pub(in crate::seam) proof fn lemma_mem_there(&self, o: OwnerView, dev: DeviceId, r: MemRange)
        requires
            self.wf(o, dev),
            r.device == dev,
            r.base + r.len <= u64::MAX + 1,
        ensures
            mem_has(self.mem(), mem_laid(self.mem(), r)),
            laid_whole(mem_laid(self.mem(), r)),
    {
        self.lemma_else_zeros(o, dev, r);
        reveal(mem_has);
        reveal(else_zeros);
        let a = mem_laid(self.mem(), r);
        assert forall|x: Addr| #[trigger] covers(a, x) implies self.mem().bytes.contains_key(x)
            && self.mem().bytes[x] == byte_at(a, x) by {
            assert(r.addrs().contains(x));
            assert(x == Addr { device: r.device, offset: r.base + (x.offset - r.base) });
        }
    }

    /// **An array that lies over just the range**: its values hold the memory's bytes.
    pub(in crate::seam::memory) proof fn lemma_from_array(
        &self,
        o: OwnerView,
        dev: DeviceId,
        span: Span,
        id: LaidId,
    )
        requires
            self.wf(o, dev),
            span.len > 0,
            self.told().map.is_whole(span.at as int, span.len as int, id),
            self.laid@.contains_key(id.0),
            self.laid@[id.0] is Array,
        ensures
            ({
                let array = self.laid@[id.0]->Array_0;
                values_hold(
                    o,
                    array.wire,
                    array.values@,
                    mem_laid(self.mem(), on_device(dev, span)).bytes,
                )
            }),
    {
        self.lemma_parts(o, dev);
        let i = self.lemma_at_number(o, dev, id);
        let t = self.told();
        lemma_whole(t, span.at as int, span.len as int, id);
        assert(mem_has(mem_of(t.laid), t.laid[i]) && t.laid[i].at == on_device(dev, span));
        lemma_is_mem(self.mem(), t.laid[i]);
        reveal(holds_all);
    }

    /// The part of the array with number `inside.id` that a range is: the memory's bytes of the
    /// range.
    pub(in crate::seam::memory) proof fn lemma_part_is_mem(
        &self,
        o: OwnerView,
        dev: DeviceId,
        span: Span,
        inside: Inside,
        i: int,
    )
        requires
            self.wf(o, dev),
            span.len > 0,
            is_inside(self.told().map, span, inside),
            0 <= i < self.told().laid.len(),
            self.told().ids[i] == Some(inside.id),
            laid_whole(self.told().laid[i]),
        ensures
            inside.offset + span.len <= self.told().laid[i].bytes.len(),
            self.told().laid[i].bytes.subrange(inside.offset as int, inside.offset + span.len)
                == mem_laid(self.mem(), on_device(dev, span)).bytes,
    {
        let t = self.told();
        self.lemma_parts(o, dev);
        reveal(is_inside);
        let j = lemma_inside(t, span.at, span.len, inside);
        assert(j == i) by {
            reveal(tells);
            reveal(ids_rise);
        }
        lemma_is_mem(self.mem(), cut(t.laid[i], inside.offset as int, span.len as int));
    }

    /// **An array that was cut out of a copy of the host's from the range's first byte on, as long
    /// as the range**: its values hold the memory's bytes.
    pub(in crate::seam::memory) proof fn lemma_from_cut(
        &self,
        o: OwnerView,
        dev: DeviceId,
        span: Span,
        inside: Inside,
        c: int,
    )
        requires
            self.wf(o, dev),
            span.len > 0,
            is_inside(self.told().map, span, inside),
            self.laid@.contains_key(inside.id.0),
            self.laid@[inside.id.0] matches Laid::Host { cuts, .. } && 0 <= c < cuts@.len()
                && cuts@[c].from == inside.offset && size_of(kind_of(cuts@[c].wire)) == span.len,
        ensures
            ({
                let cut = self.laid@[inside.id.0]->cuts@[c];
                values_hold(
                    o,
                    cut.wire,
                    cut.values@,
                    mem_laid(self.mem(), on_device(dev, span)).bytes,
                )
            }),
    {
        self.lemma_parts(o, dev);
        let i = self.lemma_cut(o, dev, inside.id, c);
        let same = self.lemma_at_number(o, dev, inside.id);
        assert(same == i) by {
            reveal(tells);
            reveal(ids_rise);
        }
        self.lemma_part_is_mem(o, dev, span, inside, i);
        reveal(cut_holds);
    }

    /// **The bytes of a copy of the host's under the range** are the memory's.
    pub(in crate::seam::memory) proof fn lemma_from_host(
        &self,
        o: OwnerView,
        dev: DeviceId,
        span: Span,
        inside: Inside,
    )
        requires
            self.wf(o, dev),
            span.len > 0,
            is_inside(self.told().map, span, inside),
            self.laid@.contains_key(inside.id.0),
            self.laid@[inside.id.0] is Host,
        ensures
            ({
                let bytes = self.laid@[inside.id.0]->Host_bytes@;
                &&& inside.offset + span.len <= bytes.len()
                &&& bytes.subrange(inside.offset as int, inside.offset + span.len) == mem_laid(
                    self.mem(),
                    on_device(dev, span),
                ).bytes
            }),
    {
        let i = self.lemma_at_number(o, dev, inside.id);
        self.lemma_part_is_mem(o, dev, span, inside, i);
        reveal(holds_all);
    }

    /// **Where nothing was laid the memory has zeros.**
    pub(in crate::seam::memory) proof fn lemma_from_nothing(
        &self,
        o: OwnerView,
        dev: DeviceId,
        span: Span,
    )
        requires
            self.wf(o, dev),
            span.at + span.len <= u64::MAX,
            forall|a: int|
                span.at <= a < span.at + span.len ==> !#[trigger] self.told().map.of.contains_key(
                    a,
                ),
        ensures
            mem_laid(self.mem(), on_device(dev, span)).bytes == Seq::new(
                span.len as nat,
                |k: int| 0u8,
            ),
    {
        let t = self.told();
        let r = on_device(dev, span);
        self.lemma_parts(o, dev);
        self.lemma_else_zeros(o, dev, r);
        assert forall|k: int| 0 <= k < span.len implies #[trigger] mem_laid(self.mem(), r).bytes[k]
            == 0u8 by {
            let x = on(dev, span.at + k);
            assert(r.addrs().contains(x));
            assert(!t.map.of.contains_key(span.at + k));
            reveal(tells);
            reveal(else_zeros);
        }
        assert(mem_laid(self.mem(), r).bytes =~= Seq::new(span.len as nat, |k: int| 0u8));
    }
}

/// What a yes of `RangeMap::inside_one` says of a range: all of it lies in the array of that
/// number, from byte `offset` of it on.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn is_inside(map: RangeView, span: Span, i: Inside) -> bool {
    forall|a: int|
        span.at <= a < span.at + span.len ==> #[trigger] map.of.contains_key(a) && map.of[a].id
            == i.id && map.of[a].at + i.offset == span.at && i.offset + span.len <= map.of[a].len
}

/// The answer to whose a range is: the array that has all of it, or that no array has.
// verus-lint: allow(no-new-open-spec): what a look-up answers, which its caller has to see
pub(in crate::seam::memory) open spec fn is_whose(
    map: RangeView,
    span: Span,
    of: Option<Owned>,
) -> bool {
    match of {
        Some(of) => is_of(map, span, of),
        None => forall|id: LaidId| !#[trigger] map.is_part(span.at as int, span.len as int, id),
    }
}

/// Where in its array the range begins.
pub(in crate::seam::memory) proof fn lemma_of_inside(map: RangeView, span: Span, of: Owned)
    requires
        is_of(map, span, of),
    ensures
        is_inside(map, span, Inside { id: of.id, offset: (span.at - of.at) as u64 }),
        of.at <= span.at,
{
    reveal(is_of);
    reveal(is_inside);
}

/// The first byte of the range is one of the array that it belongs to.
proof fn lemma_first_byte(map: RangeView, span: Span, of: Owned)
    requires
        is_of(map, span, of),
    ensures
        map.of.contains_key(span.at as int),
        map.of[span.at as int] == of,
{
    reveal(is_of);
    let a = span.at as int;
    assert(map.of.contains_key(a));
}

/// The range is a part of the array that it belongs to, and all of it if both begin and end at the
/// same bytes.
pub(in crate::seam::memory) proof fn lemma_of_part(map: RangeView, span: Span, of: Owned)
    requires
        is_of(map, span, of),
    ensures
        map.is_part(span.at as int, span.len as int, of.id),
        of.at == span.at && of.len == span.len ==> map.is_whole(
            span.at as int,
            span.len as int,
            of.id,
        ),
{
    reveal(is_of);
    reveal(RangeView::is_part);
    reveal(RangeView::is_whole);
}

impl RangeContents {
    /// Whose the range is.
    pub(in crate::seam::memory) fn whose(&self, span: Span) -> (r: Option<Owned>)
        ensures
            is_whose(self.map@, span, r),
    {
        let of = self.map.one(span.at, span.len);
        let ghost map = self.map@;
        proof {
            if let Some(o) = of {
                lemma_is_of(map, span, o);
            }
        }
        of
    }

    /// Whose the range is, by what was found in the map as it was (`was`), if it did not change
    /// since.
    pub(in crate::seam::memory) fn whose_still(
        &self,
        span: Span,
        found: Option<Owned>,
        changed: bool,
        Ghost(was): Ghost<RangeView>,
    ) -> (r: Option<Owned>)
        requires
            !changed ==> self.map@ == was,
            found matches Some(of) ==> is_of(was, span, of),
        ensures
            is_whose(self.map@, span, r),
    {
        if changed || found.is_none() {
            self.whose(span)
        } else {
            found
        }
    }

    /// **The source of an argument by what was noted of its number.** `of`: the array that all
    /// bytes of the range belong to. It is asked of the map at every launch, so the number lives,
    /// and what was noted of it is so still.
    pub(in crate::seam::memory) fn by_note(
        &self,
        notes: Option<usize>,
        (i, flats): (usize, &[Option<Flat>]),
        (span, of): (Span, Option<Owned>),
        Ghost(o): Ghost<OwnerView>,
        Ghost(takes): Ghost<ProgramTakesWire>,
    ) -> (r: Option<Source>)
        requires
            self.wf(o, self.told().dev),
            0 < span.len && span.at + span.len <= u64::MAX,
            of matches Some(own) ==> is_of(self.map@, span, own),
            i < flats@.len() && (flats@[i as int] matches Some(flat) ==> flat.is_of(takes.array)
                && !takes.donated),
        ensures
            r matches Some(s) ==> !takes.donated && s is Laid && forall|made: Seq<Made>| #[trigger]
                source_right(
                    o,
                    self.laid@,
                    made,
                    takes.array,
                    wanted(self.mem(), self.told().dev, span),
                    s,
                ),
    {
        let Some(own) = of else {
            return None;
        };
        let Some(flat) = &flats[i] else {
            return None;
        };
        if own.at != span.at || own.len != span.len {
            return None;
        }
        let value = self.laid.noted(notes, i, own.id, flat)?;
        proof {
            let dev = self.told().dev;
            lemma_first_byte(self.map@, span, own);
            self.lemma_in_table(o, dev, span.at as int);
            lemma_of_part(self.map@, span, own);
            self.lemma_from_array(o, dev, span, own.id);
            let array = self.laid@[own.id.0]->Array_0;
            flat.lemma_same_kind(array.wire, takes.array);
            lemma_as_one_array(
                o,
                array.wire,
                takes.array,
                array.values@,
                wanted(self.mem(), dev, span).bytes(),
            );
            reveal(source_right);
        }
        Some(Source::Laid(own.id))
    }
}

} // verus!
