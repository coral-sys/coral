//! **Where an argument comes from**: whether the bytes of its range are an array that the program
//! can take, and the arrays of it. What each source holds is in `sources.rs`, and what stays while
//! the next one is found in `kept.rs`.
use super::super::super::lies::same_lengths;
use super::super::super::stopped::CallStopped;
use super::super::super::words;
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
use super::super::{copy_of, CutArray, Laid, LaidArray, RangeContents, Span};
#[cfg(verus_keep_ghost)]
use super::fresh::{calls_grew, grew, made_of};
use super::fresh::value;
#[cfg(verus_keep_ghost)]
use super::grown::*;
#[cfg(verus_keep_ghost)]
use super::kept::*;
#[cfg(verus_keep_ghost)]
use super::request::*;
#[cfg(verus_keep_ghost)]
use super::sources::*;
#[cfg(verus_keep_ghost)]
use super::spans::*;
use super::{Made, Source};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
use crate::own::DeviceOwner;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
use coral_backend_compiled_driver::arrays::number_of;
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::*;
use coral_backend_compiled_ranges::{Inside, LaidOver, Owned};
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramTakesWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// Two values lie on the same chips.
fn same_place(a: ProgramPlaceWire, b: ProgramPlaceWire) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (ProgramPlaceWire::OnChip(one), ProgramPlaceWire::OnChip(other)) => one == other,
        (ProgramPlaceWire::Whole, ProgramPlaceWire::Whole) => true,
        (
            ProgramPlaceWire::Cut { axis, parts },
            ProgramPlaceWire::Cut { axis: axis2, parts: parts2 },
        ) => axis == axis2 && parts == parts2,
        _ => false,
    }
}

/// Whether the two are one format, shape and place.
pub(in crate::seam::memory) fn same_array(a: &ProgramArrayWire, b: &ProgramArrayWire) -> (r: bool)
    ensures
        r ==> one_array(*a, *b),
{
    number_of(a.element) == number_of(b.element) && same_place(a.place, b.place) && same_lengths(
        a.shape.as_slice(),
        b.shape.as_slice(),
    )
}

/// The two say one kind of array on the same chips.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn one_array(
    a: ProgramArrayWire,
    b: ProgramArrayWire,
) -> bool {
    kind_of(a) == kind_of(b) && a.place == b.place
}

/// Values that hold bytes as the one hold them as the other.
pub(in crate::seam::memory) proof fn lemma_as_one_array(
    o: OwnerView,
    a: ProgramArrayWire,
    b: ProgramArrayWire,
    values: Seq<(usize, crate::own::DeviceValue)>,
    all: Seq<u8>,
)
    requires
        one_array(a, b),
        values_hold(o, a, values, all),
    ensures
        values_hold(o, b, values, all),
{
    reveal(values_hold);
}

/// The place of the array of `wire` that was cut out of a copy from byte `from` on.
#[allow(clippy::ptr_arg, reason = "the memory holds a Vec, and its view is what the statements read")]
pub(super) fn cut_at(cuts: &Vec<CutArray>, from: u64, wire: &ProgramArrayWire) -> (r: Option<usize>)
    ensures
        r matches Some(at) ==> at < cuts@.len() && cuts@[at as int].from == from && one_array(
            cuts@[at as int].wire,
            *wire,
        ),
{
    let mut at: usize = 0;
    while at < cuts.len()
        decreases cuts@.len() - at,
    {
        if cuts[at].from == from && same_array(&cuts[at].wire, wire) {
            return Some(at);
        }
        at += 1;
    }
    None
}

/// **The program can take what lies on the range**: an array that lies over just the range and is
/// the program's kind of array, a part of a copy of the host's if the program only reads it, or
/// nothing at all.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn can_take(
    map: RangeView,
    laid: Map<u64, Laid>,
    takes: ProgramTakesWire,
    span: Span,
) -> bool {
    &&& forall|i: Inside| #[trigger]
        is_inside(map, span, i) ==> laid.contains_key(i.id.0) && match laid[i.id.0] {
            Laid::Array(array) => map.is_whole(span.at as int, span.len as int, i.id) && one_array(
                array.wire,
                takes.array,
            ),
            Laid::Host { .. } => !takes.donated,
        }
    &&& (forall|id: LaidId| !#[trigger] map.is_part(span.at as int, span.len as int, id))
        ==> nothing_there(map, span)
}

/// No array lies on a byte of the range.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn nothing_there(map: RangeView, span: Span) -> bool {
    forall|a: int| span.at <= a < span.at + span.len ==> !#[trigger] map.of.contains_key(a)
}

/// One array has the range: two answers of the map name the same one.
proof fn lemma_one_inside(map: RangeView, span: Span, i: Inside, j: Inside)
    requires
        span.len > 0,
        is_inside(map, span, i),
        is_inside(map, span, j),
    ensures
        i.id == j.id,
{
    reveal(is_inside);
    assert(map.of.contains_key(span.at as int));
}

impl RangeContents {
    /// Why the bytes of `span` are no array that the program can take, if they are none.
    pub(super) fn no_source(&self, takes: &ProgramTakesWire, span: Span, of: Option<Owned>) -> (r:
        Result<Option<&'static str>, CallStopped>)
        requires
            span.len > 0,
            is_whose(self.map@, span, of),
        ensures
            r matches Ok(None) ==> can_take(self.map@, self.laid@, *takes, span),
            r matches Err(why) ==> why.lost_it(),
    {
        let Some(own) = of else {
            return Ok(
                match self.map.whole(span.at, span.len) {
                    LaidOver::Nothing => {
                        proof {
                            assert forall|i: Inside| !#[trigger] is_inside(self.map@, span, i) by {
                                reveal(is_inside);
                                assert(!self.map@.of.contains_key(span.at as int));
                            }
                            reveal(nothing_there);
                            reveal(can_take);
                        }
                        None
                    },
                    LaidOver::Short => Some(words::PARTLY_THERE),
                    LaidOver::Mixed | LaidOver::One(_) => Some(words::SEVERAL_ARRAYS),
                },
            );
        };
        proof {
            lemma_of_inside(self.map@, span, own);
        }
        let inside = Inside { id: own.id, offset: span.at - own.at };
        proof {
            lemma_of_part(self.map@, span, own);
            assert forall|i: Inside| #[trigger] is_inside(self.map@, span, i) implies i.id
                == inside.id by {
                lemma_one_inside(self.map@, span, i, inside);
            }
        }
        match self.laid.get(&inside.id.0) {
            Some(Laid::Array(array)) => {
                if own.at != span.at || own.len != span.len {
                    Ok(Some(words::SEVERAL_ARRAYS))
                } else if !same_array(&array.wire, &takes.array) {
                    Ok(Some(words::OTHER_ARRAY))
                } else {
                    proof {
                        reveal(can_take);
                    }
                    Ok(None)
                }
            },
            Some(Laid::Host { .. }) => {
                if takes.donated {
                    Ok(Some(words::HOST_BYTES_FOR_GOOD))
                } else {
                    proof {
                        reveal(can_take);
                    }
                    Ok(None)
                }
            },
            None => Err(CallStopped::lost(words::LOST_ARRAY)),
        }
    }
}

// ---------------------------------------------------------------- the arrays of an argument
/// **What a launch that is being prepared has**: the memory is right for the owner and has the
/// bytes that it had, and the zeros that were made are nobody else's.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn prepared(
    o: OwnerView,
    c: RangeContents,
    m: Mem,
    dev: DeviceId,
    made: Seq<Made>,
) -> bool {
    c.wf(o, dev) && c.mem() == m && made_apart(o, c.laid@, m, dev, made)
}

/// What one argument asks: its values hold what the memory has on its range.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn wanted(m: Mem, dev: DeviceId, span: Span) -> LaidBytesAt {
    LaidBytesAt { m, dev, span }
}

/// Values that were added stand in the list once.
pub(in crate::seam::memory) proof fn lemma_added_once(
    o: OwnerView,
    o2: OwnerView,
    values: Seq<(usize, crate::own::DeviceValue)>,
)
    requires
        added(o, o2, values),
    ensures
        each_once(values),
        forall|x: crate::own::DeviceValue| #[trigger]
            listed(values).contains(x) ==> !o.values.contains_key(x),
{
    reveal(added);
    reveal(each_once);
    reveal(listed);
}

impl RangeContents {
    /// Every value that the memory names is the owner's.
    pub(in crate::seam::memory) proof fn lemma_all_owned(&self, o: OwnerView, dev: DeviceId)
        requires
            self.wf(o, dev),
        ensures
            forall|x: crate::own::DeviceValue| #[trigger]
                named(self.laid@).contains(x) ==> o.values.contains_key(x),
    {
        assert forall|x: crate::own::DeviceValue| #[trigger]
            named(self.laid@).contains(x) implies o.values.contains_key(x) by {
            reveal(named);
            self.lemma_named(o, dev, x);
        }
    }

    /// The memory is as right for an owner that has more values.
    pub(in crate::seam::memory) proof fn lemma_right_with_more(
        &self,
        o: OwnerView,
        o2: OwnerView,
        dev: DeviceId,
    )
        requires
            self.wf(o, dev),
            values_stay(o, o2),
        ensures
            self.wf(o2, dev),
    {
        reveal(values_stay);
        assert forall|x: crate::own::DeviceValue| #[trigger]
            self.names(x) implies o2.values.contains_key(x) && o2.values[x] == o.values[x] by {
            self.lemma_named(o, dev, x);
        }
        self.lemma_owner_went_on(o, o2, dev);
    }
}

/// Makes the zeros of an argument over whose range nothing was laid.
pub(super) fn zeros<D: ProgramDriver>(
    owner: &mut DeviceOwner<D>,
    takes: &ProgramTakesWire,
    span: Span,
    made: &mut Vec<Made>,
) -> (r: Result<Source, CallStopped>)
    requires
        old(owner).wf(),
        is_whole(takes.array.place),
    ensures
        final(owner).wf(),
        r matches Ok(s) ==> {
            &&& s == Source::Zeros(old(made)@.len() as usize)
            &&& final(made)@.len() == old(made)@.len() + 1 && old(made)@ == final(made)@.drop_last()
            &&& final(made)@.last().span == span
            &&& final(made)@.last().donated == takes.donated
            &&& one_array(final(made)@.last().array.wire, takes.array)
            &&& grew(*old(owner), *final(owner), final(made)@.last().array.values@)
            &&& values_hold(
                final(owner).view(),
                takes.array,
                final(made)@.last().array.values@,
                made_of(takes.array, None),
            )
        },
        r is Err ==> final(made)@ == old(made)@,
        r matches Err(why) ==> !why.lost_it() ==> final(owner).wf() && went_on(
            old(owner).view(),
            final(owner).view(),
            crate::own::did::<D>(),
        ),
        calls_grew(*old(owner), *final(owner)),
{
    let wire = copy_of(&takes.array);
    let array = LaidArray { wire, values: value(owner, &takes.array, None)?, by: None };
    let at = made.len();
    proof {
        assert(kind_of(array.wire) == kind_of(takes.array));
    }
    made.push(Made { span, donated: takes.donated, array });
    proof {
        assert(made@.drop_last() =~= old(made)@);
    }
    Ok(Source::Zeros(at))
}

} // verus!
