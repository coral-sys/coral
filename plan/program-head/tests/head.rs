//! **The head that the data of a program give, against the text's own**
//! (`coral_plan_program_head::check_head`): a text whose first lines say what its data say is
//! taken, and one difference in one field is seen.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_program_head::{check_head, with_head};
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire, ProgramWire,
};

/// The head of the format's own description (`std/lowerings/stablehlo/src/head.rs`), with one array
/// more on one chip.
const TEXT: &str = "// coral program 1
// mesh 8
// takes slot 0 ui16 [32, 2048] whole
// takes slot 1 bf16 [256, 2048] cut 0 into 8
// takes slot 2 ui16 [2048, 128, 2, 8, 128] cut 3 into 8 donated
// takes slot 10 i32 [] on 5
// gives slot 3 ui16 [32, 256] cut 1 into 8
// gives in place of 2 ui16 [2048, 128, 2, 8, 128] cut 3 into 8
// end of head
module @step {}
";

fn array(element: ElementWire, shape: &[u64], place: ProgramPlaceWire) -> ProgramArrayWire {
    ProgramArrayWire {
        element,
        shape: shape.to_vec(),
        place,
    }
}

/// What [`TEXT`] says.
fn data() -> ProgramWire {
    let cut = |axis, parts| ProgramPlaceWire::Cut { axis, parts };
    let takes = |slot, array, donated| ProgramTakesWire {
        slot,
        array,
        donated,
    };
    let pool = array(ElementWire::U16, &[2048, 128, 2, 8, 128], cut(3, 8));
    ProgramWire {
        text_sha256: [7; 32],
        mesh: 8,
        takes: vec![
            takes(
                0,
                array(ElementWire::U16, &[32, 2048], ProgramPlaceWire::Whole),
                false,
            ),
            takes(1, array(ElementWire::Bf16, &[256, 2048], cut(0, 8)), false),
            takes(2, pool.clone(), true),
            takes(
                10,
                array(ElementWire::I32, &[], ProgramPlaceWire::OnChip(5)),
                false,
            ),
        ],
        gives: vec![
            ProgramGivesWire {
                into: ProgramResultWire::Fresh(3),
                array: array(ElementWire::U16, &[32, 256], cut(1, 8)),
            },
            ProgramGivesWire {
                into: ProgramResultWire::InPlace(2),
                array: pool,
            },
        ],
    }
}

#[test]
fn a_text_that_says_what_its_data_say_is_taken() {
    assert!(check_head(TEXT.as_bytes(), &data()));
}

/// Each change is one field of the data, and the text stays as it is.
#[test]
fn one_field_that_differs_is_seen() {
    type Change = (&'static str, fn(&mut ProgramWire));
    let changes: [Change; 17] = [
        ("chips", |w| w.mesh = 4),
        ("a slot", |w| w.takes[1].slot = 4),
        ("two slots exchanged", |w| {
            w.takes[0].slot = 1;
            w.takes[1].slot = 0;
        }),
        ("a slot of two digits", |w| w.takes[3].slot = 1),
        ("a format", |w| w.takes[0].array.element = ElementWire::Bf16),
        ("a format of the same first letters", |w| {
            w.takes[0].array.element = ElementWire::U8;
        }),
        ("a length", |w| w.takes[0].array.shape[1] = 2047),
        ("two lengths exchanged", |w| {
            w.takes[0].array.shape.reverse()
        }),
        ("two lengths in one", |w| {
            w.takes[0].array.shape = vec![322_048]
        }),
        ("a length more", |w| w.takes[3].array.shape.push(1)),
        ("a place", |w| {
            w.takes[0].array.place = ProgramPlaceWire::OnChip(0)
        }),
        ("a chip", |w| {
            w.takes[3].array.place = ProgramPlaceWire::OnChip(4)
        }),
        ("an axis", |w| {
            w.takes[1].array.place = ProgramPlaceWire::Cut { axis: 1, parts: 8 };
        }),
        ("taken for good", |w| w.takes[1].donated = true),
        ("only read", |w| w.takes[2].donated = false),
        ("a new array", |w| {
            w.gives[1].into = ProgramResultWire::Fresh(2)
        }),
        ("a result less", |w| {
            w.gives.pop();
        }),
    ];
    for (what, change) in changes {
        let mut other = data();
        change(&mut other);
        assert!(!check_head(TEXT.as_bytes(), &other), "{what}");
    }
}

#[test]
fn a_text_without_its_whole_head_is_seen() {
    let without = TEXT.split_once("module").expect("a module").1;
    assert!(!check_head(without.as_bytes(), &data()));
    let cut = TEXT.split_once("// end").expect("an end").0;
    assert!(!check_head(cut.as_bytes(), &data()));
    assert!(!check_head(b"", &data()));
}

/// The writer gives the text of the format's own description, byte for byte, and what follows it.
#[test]
fn the_head_is_written_as_it_is_described() {
    let (at, wire) = (TEXT.find("module").expect("a module"), data());
    let text = with_head(wire.mesh, &wire.takes, &wire.gives, &TEXT.as_bytes()[at..]);
    assert_eq!(std::str::from_utf8(&text), Ok(TEXT));
}
