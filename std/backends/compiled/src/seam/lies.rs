//! **What a chip has of a value, as an array**: its kind and its bytes, by the place that the
//! program's data gives it. A value lies whole on each chip that has it. One that is cut over the
//! chips is refused.
use coral_backend_compiled_driver::arrays::ArrayType;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::size_of;
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramTakesWire};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
use std::fmt;
pub(super) use variants::ArrayWrong;
use vstd::prelude::*;

verus! {

/// **A value that `mesh` chips can have**: it has bytes, their count fits a number, and if it lies
/// on one chip, that chip is there.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn fits_mesh(a: ProgramArrayWire, mesh: int) -> bool {
    &&& 0 < size_of(kind_of(a)) <= usize::MAX
    &&& a.place matches ProgramPlaceWire::OnChip(chip) ==> chip < mesh
}

/// The type of a value as a whole.
fn whole(array: &ProgramArrayWire) -> (r: ArrayType)
    ensures
        r.kind() == kind_of(*array),
{
    let r = ArrayType { element: array.element, dims: array.shape.clone() };
    assert(r.dims@ =~= array.shape@);
    assert(r.kind().dims =~= kind_of(*array).dims);
    r
}

/// The bytes of a value, if they fit the number.
pub(super) fn bytes(array: &ProgramArrayWire) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == size_of(kind_of(*array)),
{
    whole(array).bytes()
}

/// The lengths in bytes are those of the arguments, in their order. `None`: the count does not fit
/// the number.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn lens_right(lens: Seq<Option<u64>>, takes: Seq<ProgramTakesWire>) -> bool {
    &&& lens.len() == takes.len()
    &&& forall|i: int|
        0 <= i < lens.len() ==> (#[trigger] lens[i] matches Some(n) ==> n == size_of(
            kind_of(takes[i].array),
        ))
}

/// The length in bytes of each argument of a program, worked out once for all its launches.
#[allow(clippy::ptr_arg, reason = "a program's data hold a Vec, and its view is what the statements read")]
pub(super) fn lens_of(takes: &Vec<ProgramTakesWire>) -> (r: Vec<Option<u64>>)
    ensures
        lens_right(r@, takes@),
{
    let mut r: Vec<Option<u64>> = Vec::with_capacity(takes.len());
    while r.len() < takes.len()
        invariant
            r@.len() <= takes@.len(),
            forall|i: int|
                0 <= i < r@.len() ==> (#[trigger] r@[i] matches Some(n) ==> n == size_of(
                    kind_of(takes@[i].array),
                )),
        decreases takes@.len() - r@.len(),
    {
        r.push(bytes(&takes[r.len()].array));
    }
    r
}

/// Why no value of this kind can lie on `mesh` chips, if none can.
pub(super) fn refusal(array: &ProgramArrayWire, mesh: usize) -> (r: Option<ArrayWrong>)
    ensures
        r is None ==> fits_mesh(*array, mesh as int),
{
    let Some(all) = bytes(array) else {
        return Some(ArrayWrong::TooLong);
    };
    if all == 0 {
        return Some(ArrayWrong::NoBytes);
    }
    if all > usize::MAX as u64 {
        return Some(ArrayWrong::TooLong);
    }
    match array.place {
        ProgramPlaceWire::Whole => None,
        ProgramPlaceWire::OnChip(chip) => if chip as usize >= mesh {
            Some(ArrayWrong::NoSuchChip { chip, mesh })
        } else {
            None
        },
        ProgramPlaceWire::Cut { .. } => Some(ArrayWrong::Cut),
    }
}

/// What chip `chip` has of a value, if it has it: all or nothing.
pub(super) fn type_on(array: &ProgramArrayWire, chip: usize) -> (r: Option<ArrayType>)
    ensures
        forall|mesh: int|
            chip < mesh ==> (r is Some <==> #[trigger] chips_of(array.place, mesh).contains(
                chip as int,
            )),
        r matches Some(of) ==> of.kind() == kind_of(*array),
{
    match array.place {
        ProgramPlaceWire::Whole => Some(whole(array)),
        ProgramPlaceWire::OnChip(own) => if own as usize == chip {
            Some(whole(array))
        } else {
            None
        },
        ProgramPlaceWire::Cut { .. } => None,
    }
}

/// Whether two lists of lengths are the same, in the same order.
pub(super) fn same_lengths(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

} // verus!
/// The enum whose variants carry data, apart so that the lint exception below covers only the
/// accessors that Verus makes for them.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use vstd::prelude::*;

    verus! {

/// Why no value can lie on the chips as a program's data says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::seam) enum ArrayWrong {
    /// It has no bytes.
    NoBytes,
    /// Its bytes are more than a number can say.
    TooLong,
    /// It lies on a chip that is not there.
    NoSuchChip { chip: u32, mesh: usize },
    /// It is cut over the chips.
    Cut,
}

} // verus!
}

impl fmt::Display for ArrayWrong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArrayWrong::NoBytes => f.write_str("an array of no bytes"),
            ArrayWrong::TooLong => f.write_str("the array's length does not fit a number"),
            ArrayWrong::NoSuchChip { chip, mesh } => {
                write!(f, "an array on chip {chip}, and there are {mesh} chips")
            }
            ArrayWrong::Cut => f.write_str("an array that is cut over the chips"),
        }
    }
}
