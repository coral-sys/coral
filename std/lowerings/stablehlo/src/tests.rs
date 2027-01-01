//! The builder's refusals, and each operation by running it.
use crate::ir::Element;
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
};

mod calls;
mod constants;
mod copies;
mod elementwise;
mod head;
mod joins;
mod left_facts;
pub mod near;
mod numbers;
mod one_reader;
mod refusals;
mod rows;
mod shapes;
mod text;

const WHOLE: ProgramPlaceWire = ProgramPlaceWire::Whole;

fn array(shape: &[u64], place: ProgramPlaceWire) -> ProgramArrayWire {
    ProgramArrayWire {
        element: Element::F32,
        shape: shape.to_vec(),
        place,
    }
}

fn takes(slot: u32, array: ProgramArrayWire, donated: bool) -> ProgramTakesWire {
    ProgramTakesWire {
        slot,
        array,
        donated,
    }
}

fn gives(into: ProgramResultWire, array: ProgramArrayWire) -> ProgramGivesWire {
    ProgramGivesWire { into, array }
}

/// The same as integers, the only form in which an array may go in and come back in place.
fn bits(of: ProgramArrayWire) -> ProgramArrayWire {
    let element = Element::U32;
    ProgramArrayWire { element, ..of }
}
