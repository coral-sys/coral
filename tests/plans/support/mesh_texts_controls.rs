//! **The controls of what the writer of texts asks by itself**: that a place has one array, that a
//! text has nothing that the chips get wrong, and that one text has one set of arrays.
use super::{lay, told_apart, unfit, Arrays};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramPlaceWire::{Cut, Whole};
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramTakesWire, ProgramWire,
};

/// The control of the check that a place has one array: another shape, place or element is refused,
/// the same array is not.
#[test]
fn a_buffer_with_two_arrays_is_refused() {
    let a = ProgramArrayWire {
        element: ElementWire::Bf16,
        shape: vec![32, 4096],
        place: Whole,
    };
    let mut all = Arrays::new();
    let at = (BufferIxWire(3), 0);
    assert_eq!(lay(&mut all, at, a.clone()), Ok(()));
    assert_eq!(lay(&mut all, at, a.clone()), Ok(()));
    let shape = ProgramArrayWire {
        shape: vec![4096, 32],
        ..a.clone()
    };
    let element = ProgramArrayWire {
        element: ElementWire::U16,
        ..a.clone()
    };
    let place = ProgramArrayWire {
        place: ProgramPlaceWire::Cut { axis: 1, parts: 8 },
        ..a
    };
    for other in [shape, element, place] {
        let said = lay(&mut all, at, other).expect_err("another array");
        assert!(said.starts_with("buffer 3: "), "{said}");
    }
}

/// The control of [`unfit`]: each fault is named, and its mended twin is taken.
#[test]
fn a_text_that_the_chips_get_wrong_is_named() {
    let product = |of: &str, asks: &str| {
        format!("  %5 = \"stablehlo.dot_general\"(%1, %2) <{{dot_dimension_numbers = #stablehlo.dot<>{asks}}}> : (tensor<2x3x{of}>, tensor<4x3x{of}>) -> tensor<2x4xf32>\n")
    };
    let all = ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]";
    let said = unfit("attend_x", &product("f32", "")).expect("fewer digits");
    assert!(said.contains("all digits"), "{said}");
    assert_eq!(unfit("attend_x", &product("f32", all)), None);
    assert_eq!(unfit("product_x", &product("bf16", "")), None);
    let copy = |of: &str| format!("  func.func public @main(%arg0: tensor<32x{of}>)\n");
    let said = unfit("keep_x", &copy("bf16")).expect("floats");
    assert!(said.contains("bf16"), "{said}");
    assert!(
        unfit("take_x", &copy("f32")).is_some() && unfit("cut_gates_x", &copy("bf16")).is_some()
    );
    assert_eq!(unfit("keep_x", &copy("ui16")), None);
    assert_eq!(unfit("norm_x", &copy("bf16")), None);
}

/// The control of [`told_apart`]: the same program is taken; one whose weight lies whole and not in
/// two parts, and one that takes it at another place of the launch, are refused.
#[test]
fn one_text_with_two_sets_of_arrays_is_refused() {
    let of = |place, slot| ProgramWire {
        text_sha256: [7; 32],
        mesh: 8,
        takes: vec![ProgramTakesWire {
            slot,
            array: ProgramArrayWire {
                element: ElementWire::Bf16,
                shape: vec![512, 2048],
                place,
            },
            donated: false,
        }],
        gives: vec![],
    };
    let two = Cut { axis: 0, parts: 2 };
    assert_eq!(told_apart(&of(two, 1), &of(two, 1)), Ok(()));
    for other in [of(Whole, 1), of(two, 2)] {
        let said = told_apart(&of(two, 1), &other).expect_err("other arrays");
        assert!(said.starts_with("one text with two sets"), "{said}");
    }
}
