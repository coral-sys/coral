//! **How large the pinned Qwen3.6-35B-A3B's weights are**, in 16 bits and in FP8:
//! `data/qwen36_35b_a3b_weights.tsv` and `data/qwen36_35b_a3b_fp8_weights.tsv` hold, for each
//! tensor that the graph reads, by its name in the 16-bit checkpoint, its least and its greatest
//! element and the largest 2-norm of one of its rows. The experts' joined matrices have a row for
//! each expert's row. `worst_case_sizes` rests on these tables and on the drafter's (below).
//!
//! The FP8 checkpoint has the same matrices, most of them as 8-bit codes. An element is its code
//! times the scale of its block. The experts are tensors of their own there, and all gates and ups
//! of a layer count for one line, and all downs for another. So both tables have the same lines.
//!
//! The drafter that proposes tokens for the model is a network of its own in the same FP8
//! checkpoint, with one table more: `data/qwen36_35b_a3b_fp8_drafter_weights.tsv`. Its table of
//! words is the model's, and its head a copy of the model's in FP8, which is no tensor of the
//! checkpoint: `coral pin` makes it, and its sizes here come from the model's line ([`coded`]).
//!
//! The scans (`the_checkpoint_gives_the_table`, ignored: the files are 72 GB;
//! `the_fp8_checkpoint_gives_the_tables`: 37 GB) read each file as the server does and hold it to
//! its pinned SHA-256. By name: `CORAL_QWEN36_35B=<checkpoint directory> cargo test --release -p
//! coral-test-plans --test qwen36 weights::the_checkpoint_gives_the_table -- --ignored
//! --nocapture`, and with `CORAL_QWEN36_35B_FP8` for the other. A scan holds one file in memory at
//! a time, about 4 GB.
pub use super::weight_sizes::{Sizes, Table};
use super::weight_sizes::{self, plain, write, Committed, LineTensor};
use coral_model_qwen36::config::Qwen36Config;
use coral_model_qwen36::graph::{drafter, tensors, StoredLeaf};
use coral_plan_schema::model::CheckpointTensorWire;
use coral_plan_schema::token_step::{CheckpointTensor, ROPE_TABLE};
use coral_test_plans::config;
use coral_test_plans::qwen36_h100::{PUBLISHED, PUBLISHED_FP8};
use std::collections::BTreeSet;

/// The records of the reference outputs, which pin the files of each checkpoint.
const REFERENCE: &str = include_str!("../../../hardware/bench/reference/qwen36_hf21_bf16.json");
const REFERENCE_FP8: &str = include_str!("../../../hardware/bench/reference/qwen36_hf21_fp8.json");
/// The committed tables.
const COMMITTED: Committed = Committed {
    file: "data/qwen36_35b_a3b_weights.tsv",
    text: include_str!("../../data/qwen36_35b_a3b_weights.tsv"),
    sha256: "beee63e041b2243bb5b3a6bb3dfcadfe4fcae86503bfa6c68d6c463392712cff",
    head: "# The pinned Qwen3.6-35B-A3B, 16 bits: tensor, its least and its greatest element, the largest 2-norm of a row, rounded up",
};

const COMMITTED_FP8: Committed = Committed {
    file: "data/qwen36_35b_a3b_fp8_weights.tsv",
    text: include_str!("../../data/qwen36_35b_a3b_fp8_weights.tsv"),
    sha256: "e18d1bed15e53ebc0a789d909848439003f28bbc7966d90112cd5eef994dcddd",
    head: "# The pinned Qwen3.6-35B-A3B-FP8, codes times scales: tensor, its least and its greatest element, the largest 2-norm of a row, rounded up",
};
const COMMITTED_FP8_DRAFTER: Committed = Committed {
    file: "data/qwen36_35b_a3b_fp8_drafter_weights.tsv",
    text: include_str!("../../data/qwen36_35b_a3b_fp8_drafter_weights.tsv"),
    sha256: "9b4fb1a2dc9ca3e3378da0ef2dab8f575da95efc62eb8f0cde3f388f18742c00",
    head: "# The drafter of the pinned Qwen3.6-35B-A3B-FP8, codes times scales: tensor, its least and its greatest element, the largest 2-norm of a row, rounded up",
};

/// A network of the checkpoint.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Net {
    Model,
    /// The one that proposes tokens for the model.
    Drafter,
}

impl Net {
    /// The weights that the network's table lists: those that are its own in the checkpoint. The
    /// table of angles is in the target's own file. The drafter's table of words and in 16 bits its
    /// head are the model's, and in FP8 `coral pin` makes its head.
    fn leaves(self, c: &Qwen36Config) -> Vec<StoredLeaf> {
        let all = match self {
            Net::Model => tensors(c),
            Net::Drafter => drafter::tensors(c),
        };
        let own = |name: &str| {
            ![ROPE_TABLE, drafter::OWN_HEAD].contains(&name)
                && (self == Net::Model || name.starts_with("mtp."))
        };
        all.into_iter()
            .filter(|t| own(&t.tensors[0].name))
            .collect()
    }
}

pub fn model() -> Result<Qwen36Config, String> {
    Qwen36Config::read(&mut config(PUBLISHED)?).map_err(|e| format!("{e:?}"))
}

pub fn model_fp8() -> Result<Qwen36Config, String> {
    Qwen36Config::read(&mut config(PUBLISHED_FP8)?).map_err(|e| format!("{e:?}"))
}

/// The lines of the tables of `net`: its tensors in the 16-bit checkpoint. In this checkpoint each
/// weight is one tensor.
fn wanted(c: &Qwen36Config, net: Net) -> Result<Vec<CheckpointTensor>, String> {
    let one = |t: StoredLeaf| match (<[CheckpointTensorWire; 1]>::try_from(t.tensors), t.scales) {
        (Ok([t]), None) => Ok(CheckpointTensor {
            name: t.name,
            shape: t.shape,
        }),
        _ => Err("a weight of several tensors, or with scales".to_string()),
    };
    let c = Qwen36Config {
        fp8: None,
        ..c.clone()
    };
    net.leaves(&c).into_iter().map(one).collect()
}

/// The tensors of `net` in the FP8 checkpoint `c`, each with the line that it counts for: its own
/// name, or that of the matrix that joins all experts of a layer.
fn parts(c: &Qwen36Config, net: Net) -> Result<Vec<LineTensor>, String> {
    let block = c.fp8.as_ref().ok_or("no FP8 checkpoint")?.scale_block_shape;
    let line = |name: &str| match name.split_once(".experts.") {
        Some((mlp, one)) if one.ends_with(".down_proj.weight") => {
            format!("{mlp}.experts.down_proj")
        }
        Some((mlp, _)) => format!("{mlp}.experts.gate_up_proj"),
        None => name.to_string(),
    };
    let tensor = |t: CheckpointTensorWire| CheckpointTensor {
        name: t.name,
        shape: t.shape,
    };
    let mut out = vec![];
    for leaf in net.leaves(c) {
        let scales = leaf.scales.map_or(vec![None; leaf.tensors.len()], |s| {
            s.into_iter().map(Some).collect()
        });
        out.extend(
            leaf.tensors
                .into_iter()
                .zip(scales)
                .map(|(t, s)| LineTensor {
                    line: line(&t.name),
                    tensor: tensor(t),
                    scales: s.map(|s| (tensor(s), block)),
                }),
        );
    }
    Ok(out)
}

/// The matrices of `net` that are FP8 codes, by their lines, and the drafter's own head: the
/// published code rounds the row that such a product reads to 8 bits.
pub fn in_codes(c: &Qwen36Config, net: Net) -> Result<BTreeSet<String>, String> {
    if c.fp8.is_none() {
        return Ok(BTreeSet::new());
    }
    let made = drafter::own_head(c)
        .filter(|_| net == Net::Drafter)
        .map(|copy| copy.codes.to_string());
    Ok(parts(c, net)?
        .into_iter()
        .filter(|p| p.scales.is_some())
        .map(|p| p.line)
        .chain(made)
        .collect())
}

/// **The most that a matrix with rows of `width` numbers and the sizes `s` can have once it is FP8
/// codes**, a scale a block: the block's largest number over 448. That largest number stays what it
/// is. Every other number goes to the nearest code: it moves by at most a 17th of itself, or by
/// `2^-10` of its scale where that is more.
fn coded(s: Sizes, width: u64) -> Sizes {
    let faint = s.largest() / f64::from(448 * 1024);
    let grown = |x: f64, by: f64| ((x * 18.0 / 17.0 + by) as f32).next_up();
    let row = grown(f64::from(s.row), (width as f64).sqrt() * faint);
    Sizes {
        least: -grown(-f64::from(s.least), faint),
        greatest: grown(f64::from(s.greatest), faint),
        row,
    }
}

/// The committed table of the model in the checkpoint that `c` is of.
pub fn stored(c: &Qwen36Config) -> Result<Table, String> {
    weight_sizes::stored(
        &wanted(c, Net::Model)?,
        if c.fp8.is_some() {
            &COMMITTED_FP8
        } else {
            &COMMITTED
        },
    )
}

/// The committed table of the drafter in the FP8 checkpoint `c`, with a line for its own head: the
/// model's, as its codes can have it ([`coded`]).
pub fn stored_drafter(c: &Qwen36Config) -> Result<Table, String> {
    let mut t = weight_sizes::stored(&wanted(c, Net::Drafter)?, &COMMITTED_FP8_DRAFTER)?;
    let head = stored(c)?
        .remove("lm_head.weight")
        .ok_or("no line for the model's head")?;
    t.insert(drafter::OWN_HEAD.to_string(), coded(head, c.hidden));
    Ok(t)
}

/// The committed text is what the scan would print, and a table without one layer is refused.
/// (`tests/gemma3/weights.rs` plants the other faults of the same reader.)
#[test]
fn the_table_is_the_models() -> Result<(), String> {
    let c = model()?;
    let (want, t) = (wanted(&c, Net::Model)?, stored(&c)?);
    assert_eq!(t.len(), 693);
    assert!(
        write(&want, COMMITTED.head, &t)? == COMMITTED.text,
        "what the scan would print is the committed text"
    );
    let without_layer_7: Vec<&str> = COMMITTED
        .text
        .lines()
        .filter(|l| !l.contains(".layers.7."))
        .collect();
    let said = weight_sizes::read(&want, &without_layer_7.join("\n"))
        .err()
        .ok_or("a table without layer 7 passed")?;
    assert!(
        said.contains("is not model.language_model.layers.7.input_layernorm.weight"),
        "{said}"
    );
    Ok(())
}

/// **The scan**: the pinned checkpoint, read as the server reads it, has the committed sizes.
#[test]
#[ignore = "reads the 72 GB checkpoint, which the checks on main do not hold"]
fn the_checkpoint_gives_the_table() -> Result<(), String> {
    let want = wanted(&model()?, Net::Model)?;
    weight_sizes::scan_files(
        "CORAL_QWEN36_35B",
        REFERENCE,
        (&want, &plain(&want)),
        &COMMITTED,
    )
}

/// The FP8 table is of the FP8 checkpoint's tensors: 30,970 that hold codes, each with its scales,
/// on 330 lines, and 363 in 16 bits. What the checkpoint keeps in 16 bits it has from the other
/// one, so those lines are the same in both tables.
#[test]
fn the_fp8_table_is_the_models() -> Result<(), String> {
    let (c, bf16) = (model_fp8()?, stored(&model()?)?);
    let (want, t, parts, codes) = (
        wanted(&c, Net::Model)?,
        stored(&c)?,
        parts(&c, Net::Model)?,
        in_codes(&c, Net::Model)?,
    );
    assert!(
        write(&want, COMMITTED_FP8.head, &t)? == COMMITTED_FP8.text,
        "what the scan would print is the committed text"
    );
    assert_eq!((t.len(), parts.len(), codes.len()), (693, 31_333, 330));
    assert_eq!(
        parts.iter().map(|p| &p.line).collect::<BTreeSet<_>>(),
        t.keys().collect()
    );
    let same: BTreeSet<&String> = t.keys().filter(|name| t[*name] == bf16[*name]).collect();
    assert_eq!(
        same,
        t.keys().filter(|name| !codes.contains(*name)).collect()
    );
    Ok(())
}

/// The drafter's table is of the drafter's tensors: three norms and the projection of its two rows,
/// one layer that attends, 775 matrices in codes on 9 lines. Its head is no line of it, for the
/// checkpoint has none; of the codes it is the tenth.
#[test]
fn the_drafters_table_is_the_drafters() -> Result<(), String> {
    let c = model_fp8()?;
    let (want, parts, codes) = (
        wanted(&c, Net::Drafter)?,
        parts(&c, Net::Drafter)?,
        in_codes(&c, Net::Drafter)?,
    );
    let t = weight_sizes::stored(&want, &COMMITTED_FP8_DRAFTER)?;
    assert!(
        write(&want, COMMITTED_FP8_DRAFTER.head, &t)? == COMMITTED_FP8_DRAFTER.text,
        "what the scan would print"
    );
    assert_eq!((t.len(), parts.len(), codes.len()), (19, 785, 10));
    assert_eq!(parts.iter().filter(|p| p.scales.is_some()).count(), 775);
    assert_eq!(
        parts.iter().map(|p| &p.line).collect::<BTreeSet<_>>(),
        t.keys().collect()
    );
    assert!(
        !codes.contains("mtp.fc.weight") && codes.contains("mtp.layers.0.mlp.experts.down_proj")
    );
    assert!(!t.contains_key(drafter::OWN_HEAD) && codes.contains(drafter::OWN_HEAD));
    let (all, model) = (stored_drafter(&c)?, stored(&c)?["lm_head.weight"]);
    assert_eq!(all.len(), 20);
    let own = all[drafter::OWN_HEAD];
    assert!(
        own.least < model.least && own.greatest > model.greatest && own.row > model.row,
        "{own:?}"
    );
    assert!(
        own.largest() < 1.06 * model.largest() && own.row < 1.06 * model.row,
        "{own:?}"
    );
    Ok(())
}

/// The scan of a small matrix of codes: two blocks of rows and two of columns, the last of each cut
/// short. A scale from another block, one scale too few or a code that is no number is seen.
#[test]
fn a_code_is_multiplied_by_the_scale_of_its_block() -> Result<(), String> {
    // Rows 1, 2, -3; 0, 1, 1; 2, 2, 448 by blocks of 2 x 2 with the scales 1, 2; 4, 0.5.
    let codes = [0x38u8, 0x40, 0xc4, 0, 0x38, 0x38, 0x40, 0x40, 0x7e];
    let scales = [0x3f80u16, 0x4000, 0x4080, 0x3f00];
    let of = |codes: [u8; 9], scales: &[u16]| {
        let scales: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        weight_sizes::scaled_sizes(&codes, &scales, &[3, 3], [2, 2])
    };
    // 1, 2, -6; 0, 1, 2; 8, 8, 224.
    let want = Sizes {
        least: -6.0,
        greatest: 224.0,
        row: (f64::from(224u32 * 224 + 128).sqrt() as f32).next_up(),
    };
    assert_eq!(of(codes, &scales), Some(want));
    assert_ne!(of(codes, &[0x3f80, 0x4000, 0x3f00, 0x4080]), Some(want));
    assert_eq!(of(codes, &scales[..3]), None);
    let mut none = codes;
    none[4] = 0x7f;
    assert_eq!(of(none, &scales), None);
    Ok(())
}

/// **The scan** of the FP8 checkpoint, for the model and then for its drafter.
#[test]
#[ignore = "reads the 37 GB checkpoint, which the checks on main do not hold"]
fn the_fp8_checkpoint_gives_the_tables() -> Result<(), String> {
    let c = model_fp8()?;
    for (net, committed) in [
        (Net::Model, &COMMITTED_FP8),
        (Net::Drafter, &COMMITTED_FP8_DRAFTER),
    ] {
        let (want, parts) = (wanted(&c, net)?, parts(&c, net)?);
        weight_sizes::scan_files(
            "CORAL_QWEN36_35B_FP8",
            REFERENCE_FP8,
            (&want, &parts),
            committed,
        )?;
    }
    Ok(())
}
