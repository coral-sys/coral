//! The operators at the sizes of Llama 3.1 8B, and those of a rank of Gemma 3 27B, for two items,
//! and what they refuse.
use super::{result_of, Shape};
use crate::ir::Type;
use crate::ir::Element::{Bf16, F32, I32, I64, U32};
use crate::why::EmitError;

type Shapes<'a> = &'a [Shape<'a>];

#[test]
fn each_operator_has_a_text_at_the_published_sizes() {
    let hidden: Shape = (Bf16, Ok(&[2, 4096]));
    let wide: Shape = (Bf16, Ok(&[2, 14336]));
    let half: Shape = (Bf16, Ok(&[2, 128]));
    let (gemma, part): (Shape, Shape) = ((Bf16, Ok(&[2, 5376])), (Bf16, Ok(&[2, 2688])));
    let cases: [(&str, &[u64], Shapes, u64); 13] = [
        (
            "coral/lookup",
            &[1, 128_256, 4096],
            &[(I32, Ok(&[2, 1])), (Bf16, Err(&[128_256, 4096]))],
            4096,
        ),
        (
            "coral/lookup",
            &[1, 131_072, 128],
            &[(I64, Ok(&[2, 1])), (Bf16, Err(&[131_072, 128]))],
            128,
        ),
        ("coral/repeat-slice", &[128, 64, 64, 2], &[half], 128),
        (
            "coral/rms-norm",
            &[1, 4096, 1, 100_000, 0],
            &[hidden, (Bf16, Err(&[4096]))],
            4096,
        ),
        (
            "coral/matmul",
            &[1, 1024, 4096, 0],
            &[hidden, (Bf16, Err(&[1024, 4096]))],
            1024,
        ),
        (
            "coral/matmul",
            &[1, 128_256, 4096, 0],
            &[hidden, (Bf16, Err(&[128_256, 4096]))],
            128_256,
        ),
        (
            "coral/rotate",
            &[1, 32, 128, 0],
            &[hidden, half, half],
            4096,
        ),
        ("coral/add", &[4096, 2, 0], &[hidden, hidden], 4096),
        ("coral/gated-silu", &[14336, 0], &[wide, wide], 14336),
        ("coral/slice", &[1, 4096, 0, 1024], &[hidden], 1024),
        ("coral/concat", &[1, 4096, 4096], &[hidden, hidden], 8192),
        ("coral/scale", &[5376, 147, 2, 0], &[gemma], 5376),
        ("coral/gated-gelu-tanh", &[2688, 0], &[part, part], 2688),
    ];
    for (id, words, inputs, length) in cases {
        let made = result_of(id, words, 2, inputs);
        let wanted = Type {
            element: Bf16,
            shape: vec![2, length],
        };
        assert_eq!(made, Ok(Some(wanted)), "{id}");
    }
}

#[test]
fn the_choice_of_a_token_has_a_text_at_the_published_vocabulary() {
    let logits: Shape = (Bf16, Ok(&[2, 128_256]));
    let long: Shape = (I64, Ok(&[2, 1]));
    let settings: Shape = (U32, Ok(&[2, 7]));
    let made = result_of("coral/sample", &[128_256], 2, &[logits, settings, long]);
    let token = Type {
        element: I64,
        shape: vec![2, 1],
    };
    assert_eq!(made, Ok(Some(token)));
    let refused: [(&str, &str, &[u64], Shapes); 3] = [
        (
            "a vocabulary too large",
            "sample",
            &[1 << 23],
            &[(Bf16, Ok(&[2, 1 << 23])), settings, long],
        ),
        (
            "six settings",
            "sample",
            &[128_256],
            &[logits, (U32, Ok(&[2, 6])), long],
        ),
        (
            "settings in f32",
            "sample",
            &[128_256],
            &[logits, (F32, Ok(&[2, 7])), long],
        ),
    ];
    for (what, id, words, inputs) in refused {
        let made = result_of(&format!("coral/{id}"), words, 2, inputs);
        assert!(
            matches!(made, Err(EmitError::Shape { .. })),
            "{what}: {made:?}"
        );
    }
}

#[test]
fn words_and_shapes_that_do_not_fit_are_refused() {
    let row: Shape = (Bf16, Ok(&[2, 4]));
    let refused: [(&str, &str, &[u64], Shapes); 13] = [
        (
            "a word too few",
            "matmul",
            &[1, 3, 4],
            &[row, (Bf16, Err(&[3, 4]))],
        ),
        (
            "a weight the other way round",
            "matmul",
            &[1, 3, 4, 0],
            &[row, (Bf16, Err(&[4, 3]))],
        ),
        (
            "a weight an item",
            "matmul",
            &[1, 3, 4, 0],
            &[row, (Bf16, Ok(&[3, 4]))],
        ),
        (
            "one row for all items",
            "rms-norm",
            &[1, 4, 1, 9, 0],
            &[(Bf16, Err(&[2, 4])), (Bf16, Err(&[4]))],
        ),
        ("a format that is none", "add", &[4, 2, 2], &[row, row]),
        ("a term too few", "add", &[4, 3, 0], &[row, row]),
        (
            "an epsilon over 0",
            "rms-norm",
            &[1, 4, 1, 0, 0],
            &[row, (Bf16, Err(&[4]))],
        ),
        (
            "a head without halves",
            "rotate",
            &[1, 4, 1, 0],
            &[row, (Bf16, Ok(&[2, 1])), (Bf16, Ok(&[2, 1]))],
        ),
        (
            "row numbers in f32",
            "lookup",
            &[1, 5, 4],
            &[(F32, Ok(&[2, 1])), (Bf16, Err(&[5, 4]))],
        ),
        (
            "a table of no rows",
            "lookup",
            &[1, 0, 4],
            &[(I32, Ok(&[2, 1])), (Bf16, Err(&[0, 4]))],
        ),
        ("columns past the row", "slice", &[1, 4, 3, 2], &[row]),
        (
            "a run past the row",
            "repeat-slice",
            &[4, u64::MAX, 2, 1],
            &[row],
        ),
        (
            "parts of two formats",
            "concat",
            &[1, 4, 4],
            &[row, (F32, Ok(&[2, 4]))],
        ),
    ];
    for (what, id, words, inputs) in refused {
        let made = result_of(&format!("coral/{id}"), words, 2, inputs);
        assert!(
            matches!(made, Err(EmitError::Shape { .. })),
            "{what}: {made:?}"
        );
    }
    assert_eq!(result_of("coral/attention", &[], 2, &[row]), Ok(None));
}

/// By an i32 a temperature below 0 is a number below 0, which the operator does not take for 0 and
/// the text would: so settings are u32.
#[test]
fn settings_in_i32_are_refused_by_name() {
    let of = |settings| {
        let row: Shape = (Bf16, Ok(&[2, 4]));
        let inputs = [row, (settings, Ok(&[2, 7])), (I32, Ok(&[2, 1]))];
        result_of("coral/sample", &[4], 2, &inputs)
    };
    assert!(matches!(of(U32), Ok(Some(_))));
    match of(I32) {
        Err(EmitError::Shape { why, .. }) => assert!(why.contains("settings in i32"), "{why}"),
        other => panic!("{other:?}"),
    }
}
