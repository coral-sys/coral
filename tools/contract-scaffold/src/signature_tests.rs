//! The reader of symbols against `c++filt`, on the committed kernels' own.
use super::*;

/// A symbol on each line, and under it what `c++filt` says of its arguments.
const SAID: &str = include_str!("signatures.txt");

fn said() -> Vec<(&'static str, Vec<Argument>)> {
    let lines: Vec<&str> = SAID.lines().filter(|l| !l.starts_with('#')).collect();
    let argument = |word: &str| match word.strip_suffix('*') {
        Some(to) => Argument::To(to.trim_end_matches(" const").to_string()),
        None => Argument::Value,
    };
    let of = |two: &[&'static str]| (two[0], two[1].trim().split(" | ").map(argument).collect());
    lines.chunks_exact(2).map(of).collect()
}

#[test]
fn a_symbol_says_what_cxxfilt_says_of_it() {
    let said = said();
    assert_eq!(said.len(), 25);
    for (symbol, want) in said {
        assert_eq!(arguments(symbol), Some(want), "{symbol}");
    }
}

/// A plain name states no types, and vLLM's gated activation is given functions as template
/// arguments, a form that is not read. A kernel without arguments states that it has none.
#[test]
fn a_symbol_without_the_types_says_none() {
    let silu = "_ZN4vllm18act_and_mul_kernelIN3c108BFloat16E14__nv_bfloat162XadL_ZNS_11silu_kernelIS2_EET_RKS5_fEEXadL_ZNS_18packed_silu_kernelIS3_EES5_S7_fEELb1ELb1ELb0ELb0EEEvPS5_PS6_ifff";
    for symbol in ["coral_embed_gather", "triton_uattn", "", "_Z", silu] {
        assert_eq!(arguments(symbol), None, "{symbol}");
    }
    assert_eq!(arguments("_Z5emptyv"), Some(vec![]));
}

/// A type of the language that the reader has no word for is named by its letter: a pointer to it
/// is not taken for none.
#[test]
fn a_letter_without_a_word_is_named() {
    let to = |name: &str| Argument::To(name.to_string());
    assert_eq!(
        arguments("_Z1fPyPK13__nv_bfloat16"),
        Some(vec![to("unsigned long long"), to("__nv_bfloat16")])
    );
    assert_eq!(
        arguments("_Z1fPnPfo"),
        Some(vec![to("type letter n"), to("float"), Argument::Value])
    );
}

/// A symbol that is cut off anywhere is read as far as it is whole or not at all, and never beyond
/// its end.
#[test]
fn a_cut_symbol_is_no_panic() {
    for (symbol, want) in said() {
        for end in 0..symbol.len() {
            assert_ne!(
                arguments(&symbol[..end]),
                Some(want.clone()),
                "{symbol} cut at {end}"
            );
        }
    }
}
