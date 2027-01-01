//! **What is asked of a program before the start takes it** ([`program_refusal`]). A program that
//! is refused here refuses the start, and no launch of it is ever tried.
//!
//! **An array that comes back in place is of whole numbers.** A program gets it for good, writes
//! some of its bytes and gives it back, and the launch's contract says that all other bytes are as
//! they were. A chip changed bits of a `Bf16` array that no operation had written, and kept every
//! bit of the same array as `U16`. So a program takes such an array as whole numbers and converts
//! what it reads.
//!
//! **What is shown** (`in_place_right`): of a program that is not refused, each result that comes
//! back in place names an argument that the program has and takes for good, of the same kind and on
//! the same chips; its elements are whole numbers; and no two results name one. The words of a
//! refusal are made outside of the proof, and nothing is decided by them.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::{argument_of, in_place_right, kind_of};
use coral_backend_compiled_driver::arrays::ArrayType;
use coral_backend_compiled_fit::copies::is_whole_number;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::copies::whole_number;
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramResultWire, ProgramWire,
};
use std::fmt;
use variants::InPlaceWrong;
use vstd::prelude::*;

verus! {

/// Whether a chip may change bits of an array of this format when it only passes it on.
pub(crate) fn is_float(element: ElementWire) -> (r: bool)
    ensures
        r == !whole_number(element),
{
    !is_whole_number(element)
}

/// The kind of a value as a whole.
fn whole(array: &ProgramArrayWire) -> (r: ArrayType)
    ensures
        r.kind() == kind_of(*array),
{
    let r = ArrayType { element: array.element, dims: array.shape.clone() };
    assert(r.dims@ =~= array.shape@);
    assert(r.kind().dims =~= kind_of(*array).dims);
    r
}

/// Whether the two are one array: of one format and one shape, on the same chips in the same parts.
fn same_array(a: &ProgramArrayWire, b: &ProgramArrayWire) -> (r: bool)
    ensures
        r == (kind_of(*a) == kind_of(*b) && a.place == b.place),
{
    let same_place = match (a.place, b.place) {
        (ProgramPlaceWire::OnChip(one), ProgramPlaceWire::OnChip(other)) => one == other,
        (ProgramPlaceWire::Whole, ProgramPlaceWire::Whole) => true,
        (
            ProgramPlaceWire::Cut { axis, parts },
            ProgramPlaceWire::Cut { axis: axis2, parts: parts2 },
        ) => axis == axis2 && parts == parts2,
        _ => false,
    };
    same_place && whole(a).same_type(&whole(b))
}

/// The first result in place that the start does not take, if there is one.
fn wrong_in_place<'a>(program: &'a ProgramWire) -> (r: Option<InPlaceWrong<'a>>)
    ensures
        r is None ==> in_place_right(*program),
{
    let mut back: Vec<bool> = vec![false; program.takes.len()];
    let mut at: usize = 0;
    while at < program.gives.len()
        invariant
            at <= program.gives@.len(),
            back@.len() == program.takes@.len(),
            forall|r: int|
                #![trigger program.gives@[r]]
                0 <= r < at ==> (argument_of(*program, r) matches Some(i) ==> i
                    < program.takes@.len() && back@[i] && program.takes@[i].donated && kind_of(
                    program.takes@[i].array,
                ) == kind_of(program.gives@[r].array) && program.takes@[i].array.place
                    == program.gives@[r].array.place && whole_number(
                    program.gives@[r].array.element,
                )),
            forall|r: int, r2: int|
                #![trigger program.gives@[r], program.gives@[r2]]
                0 <= r < r2 < at && argument_of(*program, r) is Some ==> argument_of(*program, r)
                    != argument_of(*program, r2),
        decreases program.gives@.len() - at,
    {
        let gives = &program.gives[at];
        if let ProgramResultWire::InPlace(argument) = gives.into {
            let place = argument as usize;
            if place >= program.takes.len() {
                return Some(InPlaceWrong::Missing { at, argument });
            }
            let takes = &program.takes[place];
            if !takes.donated {
                return Some(InPlaceWrong::OnlyRead { at, argument });
            }
            if back[place] {
                return Some(InPlaceWrong::Second { at, argument });
            }
            back.set(place, true);
            if !same_array(&takes.array, &gives.array) {
                return Some(
                    InPlaceWrong::OtherArray {
                        at,
                        argument,
                        gives: &gives.array,
                        takes: &takes.array,
                    },
                );
            }
            if is_float(gives.array.element) {
                return Some(InPlaceWrong::Float { at, element: gives.array.element });
            }
        }
        at += 1;
    }
    proof {
        reveal(in_place_right);
    }
    None
}

/// Why the start does not take `program`, if it does not.
#[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
pub fn program_refusal(program: &ProgramWire) -> (r: Option<String>)
    ensures
        r is None ==> in_place_right(*program),
{
    match wrong_in_place(program) {
        Some(why) => Some(why.to_string()),
        None => None,
    }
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
    use super::{ElementWire, ProgramArrayWire};
    use vstd::prelude::*;

    verus! {

/// Why result `at` cannot come back in place, of argument `argument`.
pub(super) enum InPlaceWrong<'a> {
    /// There is no such argument.
    Missing { at: usize, argument: u32 },
    /// The program does not take the argument for good.
    OnlyRead { at: usize, argument: u32 },
    /// An earlier result comes back in its place.
    Second { at: usize, argument: u32 },
    /// The two are not one array.
    OtherArray {
        at: usize,
        argument: u32,
        gives: &'a ProgramArrayWire,
        takes: &'a ProgramArrayWire,
    },
    /// The array is of floats.
    Float { at: usize, element: ElementWire },
}

} // verus!
}

// The words of a refused start, for the operator. Nothing is decided by them.

impl fmt::Display for InPlaceWrong<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InPlaceWrong::Missing { at, argument } => write!(
                f,
                "result {at} comes back in place of argument {argument}, which the program does not have"
            ),
            InPlaceWrong::OnlyRead { at, argument } => write!(
                f,
                "result {at} comes back in place of argument {argument}, which the program only reads"
            ),
            InPlaceWrong::Second { at, argument } => write!(
                f,
                "result {at} is the second one in place of argument {argument}"
            ),
            InPlaceWrong::OtherArray { at, argument, gives, takes } => write!(
                f,
                "result {at} comes back in place of argument {argument} as another array: {gives:?}, and it was {takes:?}"
            ),
            InPlaceWrong::Float { at, element } => write!(
                f,
                "result {at} comes back in place as {element:?}, and a chip may change bits of it that nobody wrote"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::program::{
        ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramTakesWire,
    };

    /// A program that keeps one array of `element` in place and gives one new one.
    fn keeps(element: ElementWire) -> ProgramWire {
        let array = |element, shape| ProgramArrayWire {
            element,
            shape,
            place: ProgramPlaceWire::Whole,
        };
        let kept = array(element, vec![8, 4]);
        let takes = |slot, array, donated| ProgramTakesWire {
            slot,
            array,
            donated,
        };
        ProgramWire {
            text_sha256: [7; 32],
            mesh: 2,
            takes: vec![
                takes(0, kept.clone(), true),
                takes(1, array(ElementWire::Bf16, vec![4]), false),
            ],
            gives: vec![
                ProgramGivesWire {
                    into: ProgramResultWire::InPlace(0),
                    array: kept,
                },
                ProgramGivesWire {
                    into: ProgramResultWire::Fresh(2),
                    array: array(ElementWire::Bf16, vec![4]),
                },
            ],
        }
    }

    fn refused(program: &ProgramWire, why: &str) {
        let said = program_refusal(program).expect("a refusal");
        assert!(said.contains(why), "{said}");
    }

    /// The clean twin of the next test. Its new result is a float, which nothing speaks against.
    #[test]
    fn a_kept_array_of_whole_numbers_is_taken() {
        for element in [ElementWire::U16, ElementWire::U8, ElementWire::I32] {
            assert_eq!(program_refusal(&keeps(element)), None);
        }
    }

    #[test]
    fn a_kept_array_of_floats_is_refused() {
        for element in [
            ElementWire::Bf16,
            ElementWire::F8E4M3Fn,
            ElementWire::F16,
            ElementWire::F32,
        ] {
            refused(&keeps(element), "may change bits of it that nobody wrote");
        }
    }

    #[test]
    fn a_result_in_place_of_a_lent_or_missing_argument_is_refused() {
        let mut lent = keeps(ElementWire::U16);
        lent.takes[0].donated = false;
        refused(&lent, "which the program only reads");
        let mut missing = keeps(ElementWire::U16);
        missing.gives[0].into = ProgramResultWire::InPlace(2);
        refused(&missing, "which the program does not have");
    }

    #[test]
    fn two_results_in_one_place_are_refused() {
        let mut twice = keeps(ElementWire::U16);
        let again = twice.gives[0].clone();
        twice.gives.push(again);
        refused(&twice, "is the second one in place of argument 0");
    }

    #[test]
    fn a_result_that_is_another_array_than_its_argument_is_refused() {
        let changes: [fn(&mut ProgramArrayWire); 3] = [
            |a| a.element = ElementWire::I8,
            |a| a.shape = vec![4, 8],
            |a| a.place = ProgramPlaceWire::OnChip(1),
        ];
        for change in changes {
            let mut other = keeps(ElementWire::U16);
            change(&mut other.gives[0].array);
            refused(&other, "as another array");
        }
    }
}
