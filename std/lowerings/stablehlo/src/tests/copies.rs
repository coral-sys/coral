//! Whether the chips have the same integers: what is accepted, and a planted fault for each border.
use super::{array, gives, takes, WHOLE};
use crate::builder::ModuleBuilder;
use crate::emit::chosen_by_the_first_chip;
use crate::emit::dense::own_run;
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
use crate::layout::{Cut, MeshShape};
use crate::why::EmitError;
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramResultWire};

fn of(element: Element, shape: &[u64]) -> ProgramArrayWire {
    ProgramArrayWire {
        element,
        ..array(shape, WHOLE)
    }
}

/// A module on `chips` chips that takes these arrays, each whole on every chip.
fn on(chips: u64, given: &[ProgramArrayWire]) -> ModuleBuilder {
    let given = given
        .iter()
        .zip(0..)
        .map(|(a, s)| takes(s, a.clone(), false));
    ModuleBuilder::new(MeshShape { chips }, given.collect()).expect("fits")
}

/// What `finish` says of `v`, left whole on every chip.
fn left(b: ModuleBuilder, v: Val) -> Result<(), EmitError> {
    let array = of(b.element(v), b.shape(v));
    b.finish(vec![v], vec![gives(ProgramResultWire::Fresh(9), array)])
        .map(|_| ())
}

fn refused_for<T: core::fmt::Debug>(r: Result<T, EmitError>, reason: &str) {
    match r {
        Err(EmitError::Shape { at: "copies", why }) => assert!(why.contains(reason), "{why}"),
        other => panic!("not refused by the check of copies: {other:?}"),
    }
}

/// What `finish` says of value `n` of a module, made anew by `make` with the values that it gives.
fn left_of(make: impl Fn() -> (ModuleBuilder, Vec<Val>), n: usize) -> Result<(), EmitError> {
    let (b, values) = make();
    left(b, values[n])
}

/// Each row's largest number's place, as each chip finds it for itself.
fn argmax(b: &mut ModuleBuilder, scores: Val) -> Val {
    let shape = b.shape(scores).to_vec();
    let places = b.iota(Element::I32, &shape, 1).expect("fits");
    let sorted = b.sort_descending(scores, &[places]).expect("fits");
    b.slice(sorted[1], 1, 0, 1).expect("fits")
}

#[test]
fn a_token_that_each_chip_chose_for_itself_is_refused() {
    for chips in [4, 8] {
        let make = || {
            let mut b = on(chips, &[of(Element::F32, &[3, 16])]);
            let own = argmax(&mut b, Val(0));
            (b, vec![own])
        };
        refused_for(left_of(make, 0), "for itself");
        let (mut b, own) = make();
        refused_for(b.same_on_every_chip(own[0]), "for itself");
        let chosen = chosen_by_the_first_chip(&mut b, own[0]).expect("fits");
        b.same_on_every_chip(chosen)
            .expect("one chip's, given to all");
        left(b, chosen).expect("one chip's, given to all");
    }
}

/// A sum or a join of own integers is no choice, over a group or over all chips. The chips' values
/// differ, since each has its own row numbers.
#[test]
fn own_integers_that_are_summed_or_joined_are_nobodys_choice() {
    for parts in [2, 4, 8] {
        let make = || {
            let mut b = on(8, &[of(Element::F32, &[3, 16])]);
            let best = argmax(&mut b, Val(0));
            let part = b.part_index(8).expect("fits");
            let part = b.broadcast(part, &[3, 1], &[]).expect("fits");
            let own = b.binary(BinaryOperation::Add, best, part).expect("fits");
            let summed = b.all_reduce(own, parts).expect("fits");
            let gathered = b.all_gather(own, Cut { axis: 0, parts }).expect("fits");
            (b, vec![part, own, summed, gathered])
        };
        for v in 0..4 {
            refused_for(left_of(make, v), "for itself");
        }
    }
}

#[test]
fn what_an_own_integer_decides_is_own() {
    let make = || {
        let mut b = on(8, &[of(Element::F32, &[3, 16]), of(Element::I32, &[3, 1])]);
        let own = argmax(&mut b, Val(0));
        let less = b.compare(Order::Lt, own, Val(1)).expect("fits");
        // Both branches are the same everywhere, and which one it is is not.
        let ten = b.constant(Number::Int(10), Element::I32, &[3, 1]);
        let ten = ten.expect("fits");
        let by_own = b.select(less, Val(1), ten).expect("fits");
        let shared = b.compare(Order::Lt, ten, Val(1)).expect("fits");
        let by_shared = b.select(shared, Val(1), ten).expect("fits");
        (b, vec![less, by_own, by_shared])
    };
    refused_for(left_of(make, 0), "for itself");
    refused_for(left_of(make, 1), "for itself");
    left_of(make, 2).expect("every chip decides the same");
}

#[test]
fn numbers_that_an_own_place_moved_are_refused() {
    let begun = || {
        let b = on(
            8,
            &[
                of(Element::F32, &[1, 4]),
                of(Element::U16, &[4, 2]),
                of(Element::U16, &[1, 2]),
                of(Element::F32, &[4, 2]),
            ],
        );
        (b, Val(0))
    };
    for moved in [true, false] {
        let make = || {
            let (mut b, scores) = begun();
            let own = argmax(&mut b, scores);
            let own = b.reshape(own, &[1]).expect("fits");
            let given = chosen_by_the_first_chip(&mut b, own).expect("fits");
            let at = if moved { own } else { given };
            let stored = b.put_rows(Val(1), at, Val(2)).expect("fits");
            let taken = b.take_rows(Val(1), at).expect("fits");
            let floats = b.take_rows(Val(3), at).expect("fits");
            let bits = b.bits_as(floats, Element::U32).expect("fits");
            (b, vec![stored, taken, floats, bits])
        };
        for v in 0..4 {
            if moved {
                refused_for(left_of(make, v), "put them");
            } else {
                left_of(make, v).expect("moved by the first chip's places");
            }
        }
    }
    // The order of a sort by floats, put to numbers that every chip has.
    let (mut b, _) = begun();
    let ids = b.iota(Element::I32, &[1, 4], 1).expect("fits");
    let sorted = b.sort_descending(Val(0), &[ids]).expect("fits");
    refused_for(left(b, sorted[1]), "for itself");
}

#[test]
fn a_result_on_one_chip_may_be_its_own() {
    let mut b = on(4, &[of(Element::F32, &[3, 16])]);
    let own = argmax(&mut b, Val(0));
    let gave = (0..4).map(|c| {
        let one = ProgramArrayWire {
            place: ProgramPlaceWire::OnChip(c),
            ..of(Element::I32, &[3, 1])
        };
        gives(ProgramResultWire::Fresh(9 + c), one)
    });
    b.finish(vec![own], gave.collect())
        .expect("each chip has its own");
}

#[test]
fn the_bits_of_a_float_are_no_index_and_a_number_of_them_is_a_chips_own() {
    let mut b = on(8, &[of(Element::F32, &[3]), of(Element::I32, &[4, 2])]);
    let bits = b.bits_as(Val(0), Element::I32).expect("fits");
    let moved = b.reshape(bits, &[3, 1]).expect("bits may be moved");
    let back = b.bits_as(moved, Element::F32);
    back.expect("and read as floats again");
    refused_for(b.take_rows(Val(1), bits), "index");
    let rows = b
        .take_rows(Val(1), Val(1))
        .expect("whole numbers are an index");
    let _ = rows;
    let made = b
        .binary(BinaryOperation::Add, bits, bits)
        .expect("the sampler does so");
    refused_for(b.same_on_every_chip(made), "for itself");
    let folded = b.reduce(Fold::Add, bits, &[0]).expect("fits");
    refused_for(b.same_on_every_chip(folded), "for itself");
}

#[test]
fn rows_that_pass_between_programs_as_bits_may_lie_whole() {
    let make = || {
        let mut b = on(8, &[of(Element::F32, &[2, 4]), of(Element::U16, &[2, 4])]);
        let rows = b.convert(Val(0), Element::Bf16).expect("fits");
        let rows = b.bits_as(rows, Element::U16).expect("fits");
        (b, vec![rows, Val(1)])
    };
    left_of(make, 0).expect("nothing is claimed of the bits of floats");
    left_of(make, 1).expect("handed on");
}

#[test]
fn integers_made_of_the_same_integers_are_the_same() {
    let mut b = on(8, &[of(Element::I32, &[4]), of(Element::I32, &[4])]);
    let sum = b
        .binary(BinaryOperation::Add, Val(0), Val(1))
        .expect("fits");
    let order = b.iota(Element::I32, &[4], 0).expect("fits");
    let put = b.put_rows(sum, order, Val(1)).expect("fits");
    left(b, put).expect("every chip had the same");
}

/// A cut value is taken apart by the chip's number and put together over the chips; places that a
/// chip found by its floats stay wrong behind the same join.
#[test]
fn a_join_sets_the_places_of_a_cut_right_and_no_others() {
    for right in [true, false] {
        let make = || {
            let mut b = on(8, &[of(Element::F32, &[1, 8]), of(Element::F32, &[8, 2])]);
            let at = if right {
                b.part_index(8).expect("fits")
            } else {
                argmax(&mut b, Val(0))
            };
            let at = b.reshape(at, &[1]).expect("fits");
            let rows = b.take_rows(Val(1), at).expect("fits");
            let joined = b.all_gather(rows, Cut { axis: 0, parts: 8 }).expect("fits");
            let summed = b.all_reduce(rows, 8).expect("fits");
            (b, vec![rows, joined, summed])
        };
        refused_for(left_of(make, 0), "put them");
        for v in [1, 2] {
            if right {
                left_of(make, v).expect("every part once");
            } else {
                refused_for(left_of(make, v), "put them");
            }
        }
    }
}

/// A run of each row that begins where the chip's number says is no value of all chips: of floats,
/// whose bits these are, it stands where each chip put it. A join over all chips puts the runs
/// together, and that every chip has. A run that begins alike on every chip asks no number.
#[test]
fn a_run_by_the_chips_number_is_its_own_until_all_are_joined() {
    let make = || {
        let mut b = on(4, &[of(Element::I32, &[3, 8]), of(Element::Bf16, &[3, 8])]);
        let words = [1, 8, 0, 2];
        let bits = b.bits_as(Val(1), Element::U16).expect("fits");
        let run = own_run(&mut b, &words, 3, bits, &[0, 2, 4, 6]).expect("fits");
        let whole = b.all_gather(run, Cut { axis: 1, parts: 4 }).expect("fits");
        let of_same = own_run(&mut b, &words, 3, Val(0), &[0, 2, 4, 6]).expect("fits");
        let alike = b.slice(Val(0), 1, 2, 4).expect("fits");
        (b, vec![run, whole, of_same, alike])
    };
    refused_for(left_of(make, 0), "put them");
    left_of(make, 1).expect("every chip's run once");
    // The planted fault for numbers that every chip had the same: a run by the chip's number passes
    // for theirs no more.
    refused_for(left_of(make, 2), "each chip made for itself");
    left_of(make, 3).expect("every chip had the same");
}
