//! **Where a list of formats holds one** ([`FormatAt`]), by its type: the counterpart for formats
//! of [`At`](coral_graph_ir::plugin::op::At) for operators. A plugin that finds a format in its
//! library's list with this knows what a plan's row with that format's id reads, not only that the
//! row has some format.
use coral_plan_ir::plugin::codec::{CodecList, CodecSpec};
use coral_graph_ir::plugin::list::Cons;
use coral_graph_ir::plugin::op::{PlaceIn, There};
#[cfg(verus_keep_ghost)]
use crate::bounded::{u8_within, U8Within};
use crate::powers::Ue8m0;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
use vstd::prelude::*;

/// The type that `operators!` gives for the first position of a list. It is taken from there, so it
/// is not written out here.
type First = PlaceIn<two::Held, Ue8m0>;

verus! {

/// Format `F` is at position `I` of this list. The position is a type, so the two implementations
/// never overlap, and a crate that names a wrong position does not compile.
pub trait FormatAt<F: CodecSpec, I>: CodecList {
    /// The position as a number.
    spec fn format_pos() -> nat;

    /// The entry at `format_pos()` is `F`: its id, and what it reads.
    proof fn lemma_format_at()
        ensures
            Self::format_pos() < Self::len(),
            Self::id_at(Self::format_pos() as int) == F::id(),
            forall|w: Seq<nat>| #[trigger] Self::wf_at(Self::format_pos() as int, w) == F::wf(w),
            forall|w: Seq<nat>| #[trigger]
                Self::cells_at(Self::format_pos() as int, w) == F::cells(w),
            forall|w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>| #[trigger]
                Self::decode_at(Self::format_pos() as int, w, lane, cells) == F::decode(
                    w,
                    lane,
                    cells,
                ),
    ;

    /// Whether `i` is the position. A caller that has a row's position in the list compares
    /// positions, so it does not need to know that the list's ids differ.
    fn is_format_at(i: usize) -> (r: bool)
        ensures
            r == (i == Self::format_pos()),
    ;
}

impl<F: CodecSpec, T: CodecList> FormatAt<F, First> for Cons<F, T> {
    open spec fn format_pos() -> nat {
        0
    }

    proof fn lemma_format_at() {
    }

    fn is_format_at(i: usize) -> (r: bool) {
        i == 0
    }
}

impl<F: CodecSpec, A: CodecSpec, T: FormatAt<F, I>, I> FormatAt<F, There<I>> for Cons<A, T> {
    open spec fn format_pos() -> nat {
        1 + <T as FormatAt<F, I>>::format_pos()
    }

    proof fn lemma_format_at() {
        <T as FormatAt<F, I>>::lemma_format_at();
        let (here, there) = (
            <Self as FormatAt<F, There<I>>>::format_pos() as int,
            <T as FormatAt<F, I>>::format_pos() as int,
        );
        assert(here - 1 == there && here != 0);
        assert forall|w: Seq<nat>| #[trigger] Self::wf_at(here, w) == F::wf(w) by {
            assert(Self::wf_at(here, w) == T::wf_at(there, w));
        }
        assert forall|w: Seq<nat>| #[trigger] Self::cells_at(here, w) == F::cells(w) by {
            assert(Self::cells_at(here, w) == T::cells_at(there, w));
        }
        assert forall|w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>| #[trigger]
            Self::decode_at(here, w, lane, cells) == F::decode(w, lane, cells) by {
            assert(Self::decode_at(here, w, lane, cells) == T::decode_at(there, w, lane, cells));
        }
    }

    fn is_format_at(i: usize) -> (r: bool) {
        i > 0 && <T as FormatAt<F, I>>::is_format_at(i - 1)
    }
}

/// **A list that holds [`U8Within`](crate::bounded::U8Within) reads a byte by its bounds** wherever
/// a row has that format's position and two words.
pub proof fn lemma_bounded_bytes<L: FormatAt<U8Within, I>, I>(least: nat, most: nat, b: u8)
    ensures
        L::decode_at(
            <L as FormatAt<U8Within, I>>::format_pos() as int,
            seq![least, most],
            0,
            seq![seq![b]],
        ) == u8_within(least, most, b),
{
    <L as FormatAt<U8Within, I>>::lemma_format_at();
    assert(seq![seq![b]][0] == seq![b]);
}

/// The second of two formats is found, and it is not the first.
proof fn example_the_second_of_two()
    ensures
        <two::Formats as CodecList>::decode_at(1, seq![118nat, 129nat], 0, seq![seq![118u8]])
            == Scalar::Finite(118real),
        <two::Formats as CodecList>::decode_at(
            1,
            seq![118nat, 129nat],
            0,
            seq![seq![117u8]],
        ) is NonFinite,
{
    lemma_bounded_bytes::<two::Formats, PlaceIn<two::Held, U8Within>>(118, 129, 118);
    lemma_bounded_bytes::<two::Formats, PlaceIn<two::Held, U8Within>>(118, 129, 117);
}

} // verus!
/// A list of two formats and where it holds each. The position of its first format is that of the
/// first in any list.
mod two {
    use crate::bounded::U8Within;
    use crate::powers::Ue8m0;

    coral_graph_ir::operators! {
        /// The list.
        #[allow(dead_code, reason = "the example and the test alone read the list; the code takes its first place")]
        pub(super) type Formats = [Ue8m0, U8Within];
        /// The places.
        pub(super) struct Held;
    }
}

#[cfg(test)]
mod tests {
    use super::two::{Formats, Held};
    use super::FormatAt;
    use crate::bounded::U8Within;
    use crate::powers::Ue8m0;
    use coral_graph_ir::plugin::op::PlaceIn;

    #[test]
    fn a_place_is_one() {
        let bounded = |i| <Formats as FormatAt<U8Within, PlaceIn<Held, U8Within>>>::is_format_at(i);
        let powers = |i| <Formats as FormatAt<Ue8m0, PlaceIn<Held, Ue8m0>>>::is_format_at(i);
        assert_eq!([0, 1, 2].map(bounded), [false, true, false]);
        assert_eq!([0, 1, 2].map(powers), [true, false, false]);
    }
}
