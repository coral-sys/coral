//! The executable check of the quantizer's attribute words: what it accepts, what it refuses and
//! under which name, and the lengths of its result.
use coral_op_quant::fp8::{read_words, QuantFp8, QuantRefused};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec};

/// The input widths of Qwen3.6's FP8 linears, in each scale form.
#[test]
fn words_of_a_model_are_accepted() {
    assert_eq!(QuantFp8::id_exec(), "coral/quant-fp8-e4m3");
    for width in [512, 2048, 4096] {
        for form in [0, 1, 2] {
            let w = [32, width, 128, form];
            assert_eq!(read_words(&w), Ok(()));
            assert!(QuantFp8::check(&w).is_some());
            assert_eq!(QuantFp8::class_exec(&w), Some(OpClass::Rounded));
            assert_eq!(QuantFp8::out_len(&w, &[32 * width]), Some(32 * width));
        }
    }
}

#[test]
fn each_refusal_has_its_name() {
    let cases: [(&[u64], QuantRefused); 9] = [
        (&[], QuantRefused::Count),
        (&[1, 4096, 128], QuantRefused::Count),
        (&[1, 4096, 128, 0, 0], QuantRefused::Count),
        (&[0, 4096, 128, 0], QuantRefused::NoPlaces),
        (&[1, 0, 128, 0], QuantRefused::NoWidth),
        (&[1, 4096, 0, 0], QuantRefused::NoGroup),
        (&[1, 4096, 100, 0], QuantRefused::UnevenGroup),
        (&[1, 128, 256, 0], QuantRefused::UnevenGroup),
        (&[1, 4096, 128, 3], QuantRefused::ScaleForm),
    ];
    for (w, why) in cases {
        assert_eq!(read_words(w), Err(why), "{w:?}");
        assert!(QuantFp8::check(w).is_none(), "{w:?}");
        assert_eq!(QuantFp8::out_len(w, &[4096]), None, "{w:?}");
    }
}

#[test]
fn another_length_has_no_value() {
    let w = [2, 256, 128, 0];
    assert_eq!(QuantFp8::out_len(&w, &[512]), Some(512));
    for lens in [&[511][..], &[513], &[256], &[], &[512, 1]] {
        assert_eq!(QuantFp8::out_len(&w, lens), None, "{lens:?}");
    }
    assert_eq!(
        QuantFp8::out_len(&[u64::MAX, 2, 1, 0], &[u64::MAX]),
        None,
        "a length that does not fit a word"
    );
}
