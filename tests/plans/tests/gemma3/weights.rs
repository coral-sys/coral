//! **How large the pinned Gemma 3 27B's weights are**: `data/gemma3_27b_weights.tsv` holds, for
//! each tensor that the graph reads from the checkpoint, its least and its greatest element and the
//! largest 2-norm of one of its rows. The bounds of the sizes in a run rest on it:
//! `attention_scores` and `worst_case_sizes`.
//!
//! - **The scan** (`the_checkpoint_gives_the_table`, ignored: the files are 55 GB) reads each file
//!   with the server's own reader, holds it to its pinned SHA-256, and compares what every element
//!   says with the committed table. By name: `CORAL_GEMMA3_27B=<checkpoint directory> cargo test
//!   --release -p coral-test-plans --test gemma3 weights::the_checkpoint_gives_the_table --
//!   --ignored --nocapture`. It holds one file in memory at a time, about 5 GB, and prints the
//!   table when it is another one.
//! - **The fast tests** read no weight: they hold the table to its digest and to the model's list
//!   of tensors.
pub use super::weight_sizes::{Sizes, Table};
use super::weight_sizes::{self, plain, scan, write, Committed};
use coral_format_tensor::safetensors::Safetensors;
use coral_model_gemma3::config::Gemma3Config;
use coral_model_gemma3::graph::{tensors, WHOLE_ANGLES, WINDOW_ANGLES};
use coral_plan_schema::token_step::CheckpointTensor;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::config;

const CONFIG: &str = include_str!("../../../../std/models/configs/gemma3_27b.config.json");
/// The reference outputs' record, which pins the checkpoint's files.
const REFERENCE: &str = include_str!("../../../hardware/bench/reference/gemma3_hf21_fp32.json");
/// The committed table.
const COMMITTED: Committed = Committed {
    file: "data/gemma3_27b_weights.tsv",
    text: include_str!("../../data/gemma3_27b_weights.tsv"),
    sha256: "c66f559c735036d7432f7a549bcf044093d386659b0b426e2f2f23252c50861e",
    head:
        "# The pinned Gemma 3 27B: tensor, its least and its greatest element, the largest 2-norm of a row, rounded up",
};

pub fn model() -> Result<Gemma3Config, String> {
    Gemma3Config::read(&mut config(CONFIG)?).map_err(|e| format!("{e:?}"))
}

/// The checkpoint's tensors: the graph's without the two tables of angles, which the target's own
/// file holds.
fn wanted(c: &Gemma3Config) -> Vec<CheckpointTensor> {
    tensors(c)
        .into_iter()
        .filter(|t| t.name != WINDOW_ANGLES && t.name != WHOLE_ANGLES)
        .collect()
}

/// The committed table.
pub fn stored(c: &Gemma3Config) -> Result<Table, String> {
    weight_sizes::stored(&wanted(c), &COMMITTED)
}

/// Planted, one at a time: a layer left out of the table, two lines in another order, one line
/// twice, and a line whose numbers are no sizes.
#[test]
fn a_table_that_is_not_the_models_is_refused() -> Result<(), String> {
    let c = model()?;
    let t = stored(&c)?;
    assert_eq!(t.len(), 808);
    assert!(
        write(&wanted(&c), COMMITTED.head, &t)? == COMMITTED.text,
        "what the scan would print is the committed text"
    );
    let lines: Vec<&str> = COMMITTED.text.lines().collect();
    let read = |lines: &[&str]| {
        weight_sizes::read(&wanted(&c), &lines.join("\n"))
            .map(|_| ())
            .err()
    };
    assert_eq!(read(&lines), None);
    let mut turned = lines.clone();
    turned.swap(5, 6);
    let first = "language_model.model.embed_tokens.weight";
    let with = |numbers: &str| {
        let line = format!("{first}\t{numbers}");
        read(&[&lines[..1], &[line.as_str()], &lines[2..]].concat())
    };
    let without_layer_7: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| !l.contains(".layers.7."))
        .collect();
    assert_eq!(lines.len() - without_layer_7.len(), 13);
    for (said, why) in [
        (
            read(&without_layer_7),
            "is not language_model.model.layers.7.input_layernorm.weight",
        ),
        (
            read(&lines[..lines.len() - 1]),
            "no line for language_model.model.norm.weight",
        ),
        (
            read(&turned),
            "is not language_model.model.layers.0.self_attn.v_proj.weight",
        ),
        (
            read(&[&lines[..], &lines[lines.len() - 1..]].concat()),
            "one line too many",
        ),
        (
            with("2\t-3\t1"),
            "not a least, a greatest and a row's number",
        ),
        (
            with("-3\tNaN\t1"),
            "not a least, a greatest and a row's number",
        ),
        (
            with("-3\t2\tinf"),
            "not a least, a greatest and a row's number",
        ),
        (with("-3\t2"), "not a least, a greatest and a row's number"),
    ] {
        let said = said.ok_or(format!("{why}: passed"))?;
        assert!(said.contains(why), "{said}");
    }
    Ok(())
}

/// The scan on a small file: the sizes of the tensors asked for and of no other; one of another
/// length, with an infinity or of another pin is refused.
#[test]
fn the_scan_reads_every_element() -> Result<(), String> {
    let json = br#"{"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]},"c":{"dtype":"BF16","shape":[2],"data_offsets":[12,16]}}"#;
    let header = [&(json.len() as u64).to_le_bytes()[..], json].concat();
    // Rows 3, 4 and 1, -2.5; then 4, 4; then an infinity, 0.
    let numbers = [0x4040u16, 0x4080, 0x3f80, 0xc020, 0x4080, 0x4080, 0x7f80, 0];
    let data: Vec<u8> = numbers.iter().flat_map(|c| c.to_le_bytes()).collect();
    let pin = file_digest(&[&header[..], &data].concat());
    let check = |pin| CheckpointFile::<Safetensors>::check(header.clone(), data.clone(), pin);
    let file = check(&pin).map_err(|e| format!("{e:?}"))?;
    let of = |name: &str, shape: &[u64]| {
        scan(
            &file,
            &plain(&[CheckpointTensor {
                name: name.into(),
                shape: shape.into(),
            }]),
        )
    };
    let row = 5f32.next_up();
    assert_eq!(
        of("a", &[2, 2])?,
        [(
            "a".to_string(),
            Sizes {
                least: -2.5,
                greatest: 4.0,
                row
            }
        )]
    );
    assert_eq!(of("z", &[2])?, []);
    assert!(of("b", &[3]).is_err_and(|e| e.starts_with("b: not 3")));
    assert!(of("c", &[2]).is_err_and(|e| e.starts_with("c: not 2")));
    let mut other = pin;
    other[0] ^= 1;
    assert!(check(&other).is_err(), "a file that is not the pinned one");
    Ok(())
}

/// **The scan**: the pinned checkpoint, read as the server reads it, has the committed sizes.
#[test]
#[ignore = "reads the 55 GB checkpoint, which the checks on main do not hold"]
fn the_checkpoint_gives_the_table() -> Result<(), String> {
    let want = wanted(&model()?);
    weight_sizes::scan_files(
        "CORAL_GEMMA3_27B",
        REFERENCE,
        (&want, &plain(&want)),
        &COMMITTED,
    )
}
