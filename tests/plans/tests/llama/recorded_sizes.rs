//! **The recorded sizes that the guarantee text cites.** `data/act_ranges_fp32.tsv` holds the
//! largest absolute value of each graph node of fp32 transformers over 22 sequences, by layer.
//! `docs/guarantee/05i-wrong-numbers.md` says from it that the largest attention output of every
//! layer is at least 0.31. This checks the file's digest and that number; no kernel is judged by
//! it.
use coral_tcb::digest::sha256;
use std::collections::BTreeMap;

const RECORDED: &str = include_str!("../../data/act_ranges_fp32.tsv");
const RECORDED_SHA256: &str = "2a3d650209fcb86f14e508774275a6f0015e2099a452a54bcc19ec9a345bd417";
/// The model's layers, and the size the text states.
const LAYERS: u32 = 32;
const STATED: f64 = 0.31;

/// The largest attention output of each layer, from the rows (layer, node, largest, not finite,
/// count) of `text`.
fn attention(text: &str) -> Result<BTreeMap<u32, f64>, String> {
    let mut out = BTreeMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#')).skip(1) {
        let [layer, node, largest, nonfinite, _count] = line.split('\t').collect::<Vec<_>>()[..]
        else {
            return Err(format!("row {line:?}"));
        };
        if node == "attn" {
            let bad = |e: &dyn std::fmt::Display| format!("{line:?}: {e}");
            if nonfinite != "0" {
                return Err(bad(&"a value that is not finite"));
            }
            out.insert(
                layer.parse().map_err(|e| bad(&e))?,
                largest.parse().map_err(|e| bad(&e))?,
            );
        }
    }
    Ok(out)
}

/// The layers whose largest attention output is not at least the stated size, or that have no row.
fn below(found: &BTreeMap<u32, f64>) -> Vec<u32> {
    (0..LAYERS)
        .filter(|l| found.get(l).is_none_or(|x| x.is_nan() || *x < STATED))
        .collect()
}

#[test]
fn every_layers_attention_output_reaches_the_stated_size() -> Result<(), String> {
    let digest: String = sha256(RECORDED.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(digest, RECORDED_SHA256, "the recorded sizes");
    assert_eq!(below(&attention(RECORDED)?), Vec::<u32>::new());
    Ok(())
}

/// Planted: a layer just under the stated size and a layer with no row are each named.
#[test]
fn a_smaller_or_missing_layer_is_named() -> Result<(), String> {
    let mut found = attention(RECORDED)?;
    found.insert(3, STATED - 0.001);
    found.remove(&17);
    assert_eq!(below(&found), [3, 17]);
    Ok(())
}
