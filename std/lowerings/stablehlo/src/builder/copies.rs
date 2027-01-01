//! **Whether the chips have the same integers** ([`Copies`]). An array that lies whole on several
//! chips, and the copies of one node, have one value: the plan names one buffer or node, and the
//! next program may read any of them. Two chips that compute one float need not agree in its last
//! bits, so an integer that was made of a float (a token, the choice of experts) is a chip's own.
//! So is what an own integer decides: a comparison, a `select` by it, also between two values that
//! all chips have. **One thing alone ends that: the first chip's integers, given to all**
//! ([`crate::builder::ModuleBuilder::given_by_the_first_chip`]). A sum of own integers over all
//! chips is the same everywhere, and still nobody's choice.
//!
//! The bits of a float may be moved, stored and read as a float again, and nothing is claimed of
//! them. But where they stand is a matter of integers: numbers that were moved by a chip's own
//! places (an index, the places of a store, the order of a sort) are marked, and refused where all
//! chips have to have the same. Places that follow from the chip's number are how a cut value is
//! taken apart, and a join over the chips puts it together again; places that a chip found by its
//! own floats no join sets right. An index is never taken from the bits of a float as they are. A
//! number that is made of such bits (the sampler compares logits by them) is a chip's own.
//!
//! Slices here have fixed bounds, so no place comes of them. The builder has no loop and no branch,
//! so no chip waits for another one in a branch that the other did not take.
//!
//! In part this serves plans that are not cut: in a plan whose graph is cut each result lies on one
//! chip, and may be that chip's own, and only the copies of one node on several chips are held to
//! it.
use super::fits::same_element;
use crate::ir::{is_float, Element, Operation, Type};
use crate::layout::OwnPlaces;
use crate::why::EmitError;
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramTakesWire};
use vstd::prelude::*;

verus! {

/// What the builder knows of a value on its chips. Of a float it knows only how it was moved.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Copies {
    /// Integers that every chip has the same.
    pub(crate) same: bool,
    /// Integers that a chip made of its own floats, or that such integers decided.
    pub(crate) judged: bool,
    /// They are the bits of floats.
    pub(crate) of_floats: bool,
    /// They stand, floats too, where the chip's number, or a table of its own, put them.
    pub(crate) by_chip: bool,
    /// They stand, floats too, where integers put them that the chip judged for itself.
    pub(crate) by_judgement: bool,
}

impl Copies {
    /// Integers that every chip has the same, and no more.
    pub(crate) fn shared() -> Self {
        Copies { same: true, judged: false, of_floats: false, by_chip: false, by_judgement: false }
    }

    /// Nothing is known but that they are not known to be the same.
    pub(crate) fn unknown() -> Self {
        Copies { same: false, judged: false, of_floats: false, by_chip: false, by_judgement: false }
    }
}

/// An operand: its element type, and what is known of its copies.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Given {
    /// The element type.
    pub(crate) element: Element,
    /// Its copies.
    pub(crate) copies: Copies,
}

/// The array lies whole on every chip.
pub(crate) fn is_whole(array: &ProgramArrayWire) -> bool {
    matches!(array.place, ProgramPlaceWire::Whole)
}

/// Input `v` is one array on all chips, and lies whole there: then every chip has the same, by the
/// driver's word.
fn is_one_array(takes: &[ProgramTakesWire], places: &[OwnPlaces], v: usize) -> bool {
    let mut c: usize = 0;
    while c < places.len()
        invariant
            c <= places@.len(),
        decreases places@.len() - c,
    {
        let (own, first) = (&places[c].at, &places[0].at);
        if v >= own.len() || v >= first.len() || own[v] != first[v] || own[v] >= takes.len()
            || !is_whole(&takes[own[v]].array) {
            return false;
        }
        c += 1;
    }
    true
}

/// What is known of the inputs, which have the types `types`. `places`: which argument each is,
/// chip by chip. A kept 16-bit array holds floats.
pub(crate) fn of_inputs(takes: &[ProgramTakesWire], types: &[Type], places: &[OwnPlaces]) -> Vec<
    Copies,
> {
    let mut all: Vec<Copies> = Vec::new();
    while all.len() < types.len()
        invariant
            all@.len() <= types@.len(),
        decreases types@.len() - all@.len(),
    {
        let v = all.len();
        let element = types[v].element;
        let mut one = Copies::unknown();
        one.same = !is_float(element) && is_one_array(takes, places, v);
        one.of_floats = same_element(element, Element::U16);
        all.push(one);
    }
    all
}

fn refuse(why: &'static str) -> Result<Copies, EmitError> {
    Err(EmitError::Shape { at: "copies", why })
}

/// Result `k`, of type `to`, of an operation on `given`.
pub(crate) fn of_step(op: &Operation, chips: u64, given: &[Given], k: usize, to: Element) -> Result<
    Copies,
    EmitError,
> {
    let float = is_float(to);
    let mut all = Copies::shared();
    let mut j: usize = 0;
    while j < given.len()
        invariant
            j <= given@.len(),
        decreases given@.len() - j,
    {
        let one = given[j].copies;
        all.same = all.same && one.same;
        all.judged = all.judged || one.judged || is_float(given[j].element);
        all.of_floats = all.of_floats || one.of_floats;
        all.by_chip = all.by_chip || one.by_chip;
        all.by_judgement = all.by_judgement || one.by_judgement;
        j += 1;
    }
    all.same = all.same && !float;
    // What decides where the others go: the condition of a choice and the keys of a sort come
    // first, an index second.
    let decides = match op {
        Operation::Select | Operation::SortDescending => 0,
        _ => 1usize,
    };
    let (fixed, judged) = if decides < given.len() {
        let by = given[decides];
        (by.copies.same, by.copies.judged || is_float(by.element))
    } else {
        (true, false)
    };
    let index_of_floats = given.len() > 1 && given[1].copies.of_floats;
    // Integers that are moved say by `same` and `judged` that their places are own. Of floats and
    // their bits the places are told apart.
    let mut moved = all;
    moved.judged = all.judged && !float;
    if float || all.of_floats {
        moved.by_chip = all.by_chip || (!fixed && !judged);
        moved.by_judgement = all.by_judgement || (!fixed && judged);
    }
    // A number that is made of the bits of floats is as one that is made of the floats.

    let mut number = all;
    number.same = all.same && !all.of_floats;
    number.judged = !float && (all.judged || all.of_floats);
    number.of_floats = false;
    match op {
        Operation::Constant(_) | Operation::Iota { .. } => Ok(
            if float {
                Copies::unknown()
            } else {
                Copies::shared()
            },
        ),
        Operation::ChipIndex => Ok(Copies::unknown()),
        Operation::BitcastConvert => {
            let was_float = !given.is_empty() && is_float(given[0].element);
            all.same = all.same && !was_float;
            all.judged = all.judged && !was_float && !float;
            all.of_floats = !float && (was_float || all.of_floats);
            Ok(all)
        },
        Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. }
        | Operation::Concatenate { .. } => {
            all.judged = all.judged && !float;
            Ok(all)
        },
        // Of floats that an own truth value picks nothing is claimed; their bits stand where it
        // says.
        Operation::Select => if float {
            all.judged = false;
            Ok(all)
        } else {
            Ok(moved)
        },
        Operation::TakeRows
        | Operation::TakeAlong
        | Operation::PutRows
        | Operation::PutRowsAllDiffer => if index_of_floats {
            refuse("an index made of the bits of a float")
        } else {
            Ok(moved)
        },
        Operation::SortDescending => {
            if k == 0 {
                moved.by_chip = all.by_chip;
                moved.by_judgement = all.by_judgement;
            }
            moved.of_floats = k < given.len() && given[k].copies.of_floats;
            Ok(moved)
        },
        // The parts put together again: the bits of all parts, over all chips, are the same bits on
        // each.
        Operation::AllGather(cut) => {
            all.same = all.same || (all.of_floats && cut.parts == chips);
            all.judged = all.judged && !float;
            all.by_chip = false;
            Ok(all)
        },
        // Cut again: each chip has a part of its own, floats too, and where it stands is a matter
        // of the chip's number.
        Operation::AllToAll { .. } => {
            all.same = false;
            all.judged = all.judged && !float;
            all.by_chip = true;
            Ok(all)
        },
        Operation::AllReduce { .. } => {
            number.by_chip = false;
            Ok(number)
        },
        // A kernel hands on a store of floats' bits.
        Operation::Call { .. } => {
            all.same = false;
            all.judged = false;
            all.of_floats = !float;
            Ok(all)
        },
        // Its lines count by products of floats, so what they decide is a chip's own.
        Operation::Front { .. } => {
            number.same = false;
            number.judged = true;
            Ok(number)
        },
        // Each makes a number of its operands.
        Operation::Convert
        | Operation::Unary(_)
        | Operation::Binary(_)
        | Operation::Compare(_)
        | Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::DotGeneral { .. }
        | Operation::Reduce { .. } => Ok(number),
    }
}

} // verus!
