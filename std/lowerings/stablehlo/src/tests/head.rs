//! What a text says of its own program: written, read again, and refused where it is not as the
//! emitter writes it.
use super::{array, gives, takes, WHOLE};
use crate::builder::ModuleBuilder;
use crate::cases::{builder, finish, given, shown};
use crate::head::{program_of, split_head, HeadFault};
use crate::ir::{Element, Module, Val};
use crate::layout::MeshShape;
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramResultWire};

const CUT: ProgramPlaceWire = ProgramPlaceWire::Cut { axis: 1, parts: 8 };
const TEXT: [u8; 32] = [7; 32];

fn of(element: Element, shape: &[u64], place: ProgramPlaceWire) -> ProgramArrayWire {
    let one = array(shape, place);
    ProgramArrayWire { element, ..one }
}

/// Every element whole, cut into as many parts as there are chips and into fewer; one number; an
/// array a chip, given for good; and one that is cut and given for good. Each is a result again.
fn all_kinds() -> Module {
    use Element::{Bf16, Bool, F8E4M3Fn, F16, F32, I32, I64, I8, U16, U32, U8};
    let half = ProgramPlaceWire::Cut { axis: 0, parts: 2 };
    let mut arrays = vec![];
    for e in [Bool, I8, I32, I64, U8, U16, U32, F8E4M3Fn, Bf16, F16, F32] {
        for place in [WHOLE, CUT, half] {
            arrays.push((of(e, &[4, 16], place), false));
        }
    }
    arrays.push((of(F32, &[], WHOLE), false));
    arrays.extend((0..8).map(|c| (of(U16, &[3], ProgramPlaceWire::OnChip(c)), true)));
    arrays.push((of(U32, &[2, 8, 5], CUT), true));
    let given = arrays.iter().zip(0..);
    let given = given.map(|((a, donated), slot)| takes(2 * slot + 1, a.clone(), *donated));
    let b = ModuleBuilder::new(MeshShape { chips: 8 }, given.collect()).expect("fits");
    // The results in the other order. A chip has one of the eight arrays that lie on one chip each.
    let left = arrays.iter().enumerate().rev();
    let left = left.map(|(at, (a, donated))| {
        let at = at as u32;
        let into = if *donated {
            ProgramResultWire::InPlace(at)
        } else {
            ProgramResultWire::Fresh(200 + at)
        };
        gives(into, a.clone())
    });
    let left = left.collect();
    let on_a_chip = arrays.len() as u32 - 7;
    b.finish((0..on_a_chip).rev().map(Val).collect(), left)
        .expect("fits")
}

#[test]
fn a_text_gives_back_what_its_program_takes_and_gives() {
    let module = all_kinds();
    let read = program_of(&shown(&module), TEXT).expect("its own head");
    assert_eq!((read.text_sha256, read.mesh), (TEXT, 8));
    assert_eq!((read.takes.len(), read.gives.len()), (43, 43));
    assert_eq!(read.takes, module.takes);
    assert_eq!(read.gives, module.gives);
    // Nothing at all is taken or given.
    let none = finish(builder(1, &[]), vec![]);
    let read = program_of(&shown(&none), TEXT).expect("its own head");
    assert_eq!((read.takes, read.gives), (vec![], vec![]));
}

/// The form of the head, which other programs read too.
#[test]
fn the_head_is_comment_lines_in_this_form() {
    let kept = of(Element::U16, &[6, 8], CUT);
    let given = vec![
        takes(0, of(Element::Bf16, &[2, 3], WHOLE), false),
        takes(4, kept.clone(), true),
    ];
    let b = ModuleBuilder::new(MeshShape { chips: 8 }, given).expect("fits");
    let left = vec![
        gives(ProgramResultWire::InPlace(1), kept),
        gives(
            ProgramResultWire::Fresh(5),
            of(Element::Bf16, &[2, 3], WHOLE),
        ),
    ];
    let text = shown(&b.finish(vec![Val(1), Val(0)], left).expect("fits"));
    let (head, module) = split_head(&text).expect("a head");
    assert_eq!(
        head,
        "// coral program 1\n\
         // mesh 8\n\
         // takes slot 0 bf16 [2, 3] whole\n\
         // takes slot 4 ui16 [6, 8] cut 1 into 8 donated\n\
         // gives in place of 1 ui16 [6, 8] cut 1 into 8\n\
         // gives slot 5 bf16 [2, 3] whole\n\
         // end of head\n"
    );
    assert!(module.starts_with("module @step attributes {"), "{module}");
    assert!(split_head(module).is_none());
}

/// Two products that compute the same on each chip: the one's result lies whole on all, the other's
/// is cut. Without the head they are one text, which cannot say whose arrays it has.
#[test]
fn programs_with_other_arrays_have_other_texts() {
    let text = |weight: &[u64], out: &[u64], place| {
        let given = vec![
            takes(0, array(&[2, 16], WHOLE), false),
            takes(
                1,
                array(weight, ProgramPlaceWire::Cut { axis: 0, parts: 8 }),
                false,
            ),
        ];
        let mut b = ModuleBuilder::new(MeshShape { chips: 8 }, given).expect("fits");
        let y = b.dot(Val(0), Val(1), (&[], &[]), (&[1], &[1]), Element::F32);
        let left = gives(ProgramResultWire::Fresh(2), array(out, place));
        shown(&b.finish(vec![y.expect("fits")], vec![left]).expect("fits"))
    };
    let whole = text(&[32, 16], &[2, 4], WHOLE);
    let cut = text(&[32, 16], &[2, 32], CUT);
    let module = |text: &str| split_head(text).expect("a head").1.to_string();
    assert_eq!(module(&whole), module(&cut));
    assert_ne!(whole, cut);
    let arrays = |text: &str| program_of(text, TEXT).expect("its own head").gives;
    assert_ne!(arrays(&whole), arrays(&cut));
}

#[test]
fn a_text_without_its_whole_head_is_refused() {
    let text = shown(&all_kinds());
    let (head, module) = split_head(&text).expect("a head");
    let read = |text: &str| program_of(text, TEXT);
    assert_eq!(read(module), Err(HeadFault::None));
    assert_eq!(read(&format!("\n{text}")), Err(HeadFault::None));
    assert_eq!(read(""), Err(HeadFault::None));
    let lines: Vec<&str> = head.lines().collect();
    let with = |lines: &[&str]| read(&format!("{}\n{module}", lines.join("\n")));
    assert!(with(&lines).is_ok());
    for at in 0..lines.len() {
        // A line taken out, one written twice, and one with a space or a word more.
        let (mut out, mut twice, mut more, mut word) =
            (lines.clone(), lines.clone(), lines.clone(), lines.clone());
        out.remove(at);
        twice.insert(at, lines[at]);
        let (space, last) = (format!("{} ", lines[at]), format!("{} more", lines[at]));
        more[at] = &space;
        word[at] = &last;
        for (what, changed) in [
            ("out", out),
            ("twice", twice),
            ("space", more),
            ("word", word),
        ] {
            assert!(with(&changed).is_err(), "line {at} {what}: {}", lines[at]);
        }
    }
}

/// The head says one thing and `@main` another.
#[test]
fn a_head_that_is_of_another_program_is_refused() {
    let kept = of(Element::U16, &[8, 8], CUT);
    let given = vec![
        takes(0, of(Element::Bf16, &[2, 3], WHOLE), false),
        takes(4, kept.clone(), true),
    ];
    let b = ModuleBuilder::new(MeshShape { chips: 8 }, given).expect("fits");
    let left = vec![
        gives(ProgramResultWire::InPlace(1), kept),
        gives(
            ProgramResultWire::Fresh(5),
            of(Element::Bf16, &[2, 3], WHOLE),
        ),
    ];
    let text = shown(&b.finish(vec![Val(1), Val(0)], left).expect("fits"));
    let changed = |from: &str, to: &str| {
        assert!(text.contains(from), "{from}");
        program_of(&text.replacen(from, to, 1), TEXT).map(|_| ())
    };
    let main = Err(HeadFault::Main);
    assert_eq!(
        changed("bf16 [2, 3] whole\n// takes", "f16 [2, 3] whole\n// takes"),
        main
    );
    assert_eq!(
        changed("[2, 3] whole\n// takes", "[3, 2] whole\n// takes"),
        main
    );
    assert_eq!(
        changed("// gives slot 5 bf16 [2, 3]", "// gives slot 5 bf16 [6]"),
        main
    );
    assert_eq!(changed("num_replicas = 8", "num_replicas = 4"), main);
    assert_eq!(changed(" {tf.aliasing_output = 0 : i32}", ""), main);
    assert_eq!(
        changed("%arg1: tensor<8x1xui16>", "%arg1: tensor<8x2xui16>"),
        main
    );
    // The arrays contradict each other: an argument given for good that does not come back, an
    // array for a chip that is not there, and unequal parts.
    for (from, to) in [
        ("into 8 donated", "into 8"),
        ("bf16 [2, 3] whole\n// takes", "bf16 [2, 3] on 8\n// takes"),
        ("[8, 8] cut 1 into 8 donated", "[8, 8] cut 1 into 3 donated"),
        ("// mesh 8", "// mesh 0"),
    ] {
        let said = changed(from, to);
        assert!(matches!(said, Err(HeadFault::Arrays(_))), "{to}: {said:?}");
    }
    // A number in another form, and a word that names nothing.
    assert_eq!(changed("// mesh 8", "// mesh 08"), Err(HeadFault::Line(2)));
    assert_eq!(
        changed("takes slot 4 ui16", "takes slot 4 u16"),
        Err(HeadFault::Line(4))
    );
}

/// The head has the slots, and the module behind it has none.
#[test]
fn a_launch_with_other_slots_has_the_same_module() {
    let one = finish(
        builder(4, &[given(Element::I32, &[2, 3], [])]),
        vec![Val(0)],
    );
    let mut other = one.clone();
    other.takes[0].slot = 9;
    let (one, other) = (shown(&one), shown(&other));
    assert_ne!(one, other);
    assert_eq!(
        split_head(&one).map(|t| t.1),
        split_head(&other).map(|t| t.1)
    );
}
