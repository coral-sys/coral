//! What the text as a whole is like.
use super::{array, bits, takes, WHOLE};
use crate::builder::front::front;
use crate::builder::luck::{drawn_words, log_of_wait};
use crate::builder::rank::rank_key;
use crate::builder::ModuleBuilder;
use crate::cases::{builder, finish, given, write_case};
use crate::ir::{BinaryOperation, Element, Module, Number, Order, UnaryOperation, Val};
use crate::layout::MeshShape;
use std::fs;
use std::path::{Path, PathBuf};

/// About as many operations as a whole model has, eight a round.
const ROUNDS: usize = 625;

fn large() -> Module {
    let mut b = builder(1, &[given(Element::I32, &[2, 3], [])]);
    let mut x = Val(0);
    for _ in 0..ROUNDS {
        x = round(&mut b, x).expect("fits");
    }
    finish(b, vec![x])
}

/// One more than each, turned into three rows, the last of which goes in front; read as two rows
/// again, and negated.
fn round(b: &mut ModuleBuilder, x: Val) -> Result<Val, crate::why::EmitError> {
    let one = b.constant(Number::Int(1), Element::I32, &[2, 3])?;
    let more = b.binary(BinaryOperation::Add, x, one)?;
    let turned = b.transpose(more, &[1, 0])?;
    let last = b.slice(turned, 0, 2, 3)?;
    let first = b.slice(turned, 0, 0, 2)?;
    let joined = b.concatenate(&[last, first], 0)?;
    let rows = b.reshape(joined, &[2, 3])?;
    b.unary(UnaryOperation::Negate, rows)
}

#[test]
fn a_text_as_long_as_a_model_is_right() {
    let module = large();
    assert_eq!(module.steps.len(), 8 * ROUNDS);
    assert!(module.text().split(|c| *c == b'\n').count() > 8 * ROUNDS);
    let start = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0];
    let mut x = start;
    for _ in 0..ROUNDS {
        // Row `r` of the turned one is `x[r], x[3 + r]`, and row 2 comes first.
        x = [x[2], x[5], x[0], x[3], x[1], x[4]].map(|v| -(v + 1.0));
    }
    write_case(
        "large",
        &module,
        &[vec![start.to_vec()]],
        &[vec![x.to_vec()]],
        0.0,
    );
}

/// The same launch of another unit has the same text, which is the same each time and names
/// nothing: it has the slots, the arrays, and the operations.
#[test]
fn a_text_says_nothing_of_the_unit_or_the_run() {
    let text = || {
        let first = takes(0, array(&[2, 3], WHOLE), false);
        let second = takes(3, bits(array(&[2], WHOLE)), false);
        let mut b = ModuleBuilder::new(MeshShape { chips: 4 }, vec![first, second]).expect("fits");
        let sum = b.all_reduce(Val(0), 4).expect("fits");
        finish(b, vec![sum, Val(1)]).text()
    };
    assert_eq!(text(), text());
    assert_eq!(large().text(), large().text());
}

/// Every `.rs` file under `folder` that is not of tests.
fn sources(folder: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(folder).expect("the crate's source") {
        let path = entry.expect("an entry").path();
        let name = path.file_name().and_then(|n| n.to_str()).expect("a name");
        if name == "tests" || name == "tests.rs" {
            continue;
        }
        if path.is_dir() {
            sources(&path, found);
        } else if name.ends_with(".rs") {
            found.push(path);
        }
    }
}

/// `stablehlo.logistic` is up to 369 x 2^-24 off on a TPU v5e, whatever its value; the CPU's is
/// not, so no case could tell. [`crate::emit::dense::sigmoid`] writes it out.
#[test]
fn no_text_asks_for_the_logistic_operation() {
    let mut files = vec![];
    sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    for of in [
        "ir.rs",
        "text.rs",
        "emit/dense.rs",
        "emit/recurrent/delta.rs",
    ] {
        assert!(files.iter().any(|f| f.ends_with(of)), "{of} was not read");
    }
    for file in &files {
        let source = fs::read_to_string(file).expect("a source");
        let code = source.lines().filter(|l| !l.trim_start().starts_with("//"));
        for line in code {
            let named = line.to_lowercase().contains("logistic");
            assert!(!named, "{}: {line}", file.display());
        }
    }
}

/// A clamp is one step of a module and four lines of its text: those of the two constants, the
/// minimum and the maximum, in this order.
#[test]
fn a_clamp_is_written_as_the_calls_that_it_stands_for() {
    let text = |clamp: fn(&mut ModuleBuilder, Val) -> Result<Val, crate::why::EmitError>| {
        let mut b = builder(1, &[given(Element::I32, &[2], [])]);
        let one = b
            .constant(Number::Int(1), Element::I32, &[2])
            .expect("fits");
        let more = b.binary(BinaryOperation::Add, Val(0), one).expect("fits");
        let last = clamp(&mut b, more).expect("fits");
        let wide = b.convert(last, Element::I64).expect("fits");
        finish(b, vec![wide]).text()
    };
    let one = text(|b, x| b.clamp(x, -2, 9));
    let many = text(|b, x| {
        let most = b.constant(Number::Int(9), Element::I32, &[2])?;
        let x = b.binary(BinaryOperation::Minimum, x, most)?;
        let least = b.constant(Number::Int(-2), Element::I32, &[2])?;
        b.binary(BinaryOperation::Maximum, x, least)
    });
    assert_eq!(one, many);
}

/// Bounds out of order, one that the type has not, and floats have no clamp.
#[test]
fn a_clamp_without_two_bounds_of_its_type_is_refused() {
    for (element, least, most) in [
        (Element::I32, 1, 0),
        (Element::I32, -2, 1 << 31),
        (Element::U32, -1, 7),
        (Element::F32, 0, 7),
        (Element::Bool, 0, 1),
    ] {
        let mut b = builder(1, &[given(element, &[2], [])]);
        assert!(b.clamp(Val(0), least, most).is_err(), "{element:?}");
    }
}

/// A look for what is no number is one step of a module and four lines of its text: infinity's
/// bits, the exponent, the same bits again and the comparison.
#[test]
fn a_look_for_no_number_is_written_as_the_calls_that_it_stands_for() {
    for (element, infinite) in [(Element::U32, 0x7F80_0000), (Element::U16, 0x7F80)] {
        let one = {
            let mut b = builder(1, &[given(element, &[2], [])]);
            let told = b.is_none(Val(0)).expect("fits");
            finish(b, vec![told]).text()
        };
        let mut b = builder(1, &[given(element, &[2], [])]);
        let ones = b
            .constant(Number::Int(infinite), element, &[2])
            .expect("fits");
        let exponent = b.binary(BinaryOperation::And, Val(0), ones).expect("fits");
        let ones = b
            .constant(Number::Int(infinite), element, &[2])
            .expect("fits");
        let told = b.compare(Order::Eq, exponent, ones).expect("fits");
        assert_eq!(one, finish(b, vec![told]).text());
    }
}

/// A key is one step of a module and the lines of [`rank_key`] in its text, which do not name the
/// logits themselves. The width is theirs: with f32 logits no line drops the lower half.
#[test]
fn a_key_is_written_as_the_calls_that_it_stands_for() {
    for (of, bits) in [(Element::Bf16, 16), (Element::F32, 32)] {
        let text = |by: &dyn Fn(&mut ModuleBuilder, Val) -> Val| {
            let mut b = builder(1, &[given(of, &[2, 3], [])]);
            let wide = b.convert(Val(0), Element::F32).expect("fits");
            let own = b.bits_as(wide, Element::U32).expect("fits");
            let key = by(&mut b, own);
            finish(b, vec![key]).text()
        };
        let one = text(&|b, own| b.rank_key(Val(0), own, false).expect("fits"));
        let many = text(&|b, own| rank_key(b, own, bits).expect("fits"));
        assert_eq!(one, many);
        let other = text(&|b, own| rank_key(b, own, 48 - bits).expect("fits"));
        assert_ne!(one, other, "the width is read");
        // With the flag these lines stand between the test for no number and the choice by it.
        let first = text(&|b, own| b.rank_key(Val(0), own, true).expect("fits"));
        assert_ne!(one, first, "the flag is read");
        let read = |t: Vec<u8>| String::from_utf8(t).expect("a text");
        let (first, one) = (read(first), read(one));
        assert_eq!(first.lines().count(), one.lines().count() + 6);
        assert!(first.contains(&format!("dense<{}>", (1u64 << bits) - 1)));
    }
}

/// A front is one step of a module and the lines of [`front`] in its text, by counts and by units.
#[test]
fn a_front_is_written_as_the_calls_that_it_stands_for() {
    for (counts, bits) in [
        (Element::I32, 16),
        (Element::I64, 16),
        (Element::I32, 32),
        (Element::I64, 32),
    ] {
        let text = |by: &dyn Fn(&mut ModuleBuilder) -> Val| {
            let inputs = [
                given(Element::U32, &[2, 700], []),
                given(Element::I32, &[2, 700], []),
                given(counts, &[2, 700], []),
                given(counts, &[2], []),
            ];
            let mut b = builder(1, &inputs);
            let one = b
                .constant(Number::Int(1), Element::I32, &[2, 700])
                .expect("fits");
            let among = b.compare(Order::Eq, Val(1), one).expect("fits");
            assert_eq!(among, Val(5));
            let kept = by(&mut b);
            // What stands behind it has its own line.
            let kept = b.convert(kept, Element::I32).expect("fits");
            finish(b, vec![kept]).text()
        };
        let one = text(&|b| b.front(Val(0), bits, Val(5), Val(2), Val(3)).expect("fits"));
        let many = text(&|b| front(b, Val(0), bits, Val(5), Val(2), Val(3)).expect("fits"));
        assert_eq!(one, many);
    }
}

/// A draw is one step of a module and in its text the lines of [`drawn_words`] and behind them
/// those of [`log_of_wait`].
#[test]
fn a_draw_is_written_as_the_calls_that_it_stands_for() {
    let text = |by: &dyn Fn(&mut ModuleBuilder) -> Val| {
        let word = || given(Element::U32, &[2], []);
        let inputs = [word(), word(), word(), given(Element::I32, &[2, 1], [])];
        let mut b = builder(1, &inputs);
        let drawn = by(&mut b);
        let drawn = b.unary(UnaryOperation::Negate, drawn).expect("fits");
        finish(b, vec![drawn]).text()
    };
    let stream = [Val(0), Val(1), Val(2)];
    let one = text(&|b| b.luck(stream, Val(3), 10).expect("fits"));
    let many = text(&|b| {
        let words = drawn_words(b, stream, Val(3), 10).expect("fits");
        log_of_wait(b, words).expect("fits")
    });
    assert_eq!(one, many);
}

/// Keys of another type, a limit of another one than the counts, and more places than are counted
/// exactly have no front.
#[test]
fn a_front_of_other_operands_is_refused() {
    let tried = |key: Element, counts: Element, limit: Element, n: u64| {
        let inputs = [
            given(key, &[1, n], []),
            given(Element::I32, &[1, n], []),
            given(counts, &[1, n], []),
            given(limit, &[1], []),
        ];
        let mut b = builder(1, &inputs);
        let one = b
            .constant(Number::Int(1), Element::I32, &[1, n])
            .expect("fits");
        let among = b.compare(Order::Eq, Val(1), one).expect("fits");
        b.front(Val(0), 32, among, Val(2), Val(3)).is_ok()
    };
    let (u32s, i32s, i64s) = (Element::U32, Element::I32, Element::I64);
    assert!(tried(u32s, i32s, i32s, 0x10_0000));
    assert!(!tried(i32s, i32s, i32s, 8), "keys below 0");
    assert!(!tried(u32s, i64s, i32s, 8), "a limit of another type");
    assert!(!tried(u32s, i32s, i32s, 0x10_0001), "too many places");
}
