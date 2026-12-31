//! **How large the weights of the two pinned checkpoints are**, DeepSeek-V2-Lite and
//! DeepSeek-V2-Lite-Chat, which have one configuration ([`CHECKPOINTS`]):
//! `data/deepseek_v2_lite_weights.tsv` and `data/deepseek_v2_lite_chat_weights.tsv` hold, for each
//! weight that the graph reads from the checkpoint, its least and its greatest element and the
//! largest 2-norm of one of its rows. The 64 experts of a layer stand in one line for each of their
//! three matrices, with a star for the expert's number. `worst_case_sizes` rests on it.
//!
//! The scan (`the_checkpoint_gives_the_table`, ignored: the files are 31 GB each) reads each file
//! as the server does and holds it to its pinned SHA-256. By name:
//! `CORAL_DEEPSEEK_V2_LITE=<checkpoint directory> CORAL_DEEPSEEK_V2_LITE_CHAT=<the other's> cargo
//! test --release -p coral-test-plans --test deepseek weights::the_checkpoint_gives_the_table --
//! --ignored --nocapture`. It holds one file in memory at a time, about 9 GB.
pub use super::weight_sizes::{Sizes, Table};
use super::weight_sizes::{self, write, Committed};
use coral_model_deepseek2::config::DeepSeekConfig;
use coral_model_deepseek2::graph::{tensors, FREQUENCIES};
use coral_plan_schema::token_step::CheckpointTensor;
use coral_test_plans::config;

/// The published settings, the same in both checkpoints.
const PUBLISHED: &str = include_str!("../../../../std/models/configs/deepseek_v2_lite.config.json");

/// **A checkpoint that the bounds are asked of.**
pub struct Checkpoint {
    pub name: &'static str,
    /// The variable that names its directory for a scan.
    pub var: &'static str,
    /// The record that pins its files: that of the reference outputs, or the files' digests alone.
    pub files: &'static str,
    /// The sizes of its weights.
    pub weights: Committed,
    /// The norms of the matrices on the way to an attention score (`attention_scores`).
    pub norms: Committed,
    /// The largest scaled score that they allow, rounded up. The guarantee states it.
    pub score: f64,
}

/// Those with this configuration that have a table.
pub const CHECKPOINTS: [Checkpoint; 2] = [
    Checkpoint {
        name: "DeepSeek-V2-Lite",
        var: "CORAL_DEEPSEEK_V2_LITE",
        files: include_str!("../../../hardware/bench/reference/deepseek_hf21_fp32.json"),
        weights: Committed {
            file: "data/deepseek_v2_lite_weights.tsv",
            text: include_str!("../../data/deepseek_v2_lite_weights.tsv"),
            sha256: "4a8a463193655081420d50ce717e67f1418e7e9a85a89a2743faa9c3e697bf46",
            head: "# The pinned DeepSeek-V2-Lite, 16 bits: weight, its least and its greatest element, the largest 2-norm of a row, rounded up. A star: a layer's experts together",
        },
        norms: Committed {
            file: "data/deepseek_v2_lite_score_norms.tsv",
            text: include_str!("../../data/deepseek_v2_lite_score_norms.tsv"),
            sha256: "4f54c815365e4c026ea7f3271ee5108ef61d09bce292e2c8506c64589a59c5a5",
            head: "# The pinned DeepSeek-V2-Lite's norms for its largest attention score, each rounded up in the fifth place: layer, matrix, numbers as tests/deepseek/attention_scores.rs names them",
        },
        score: 7_068.0,
    },
    Checkpoint {
        name: "DeepSeek-V2-Lite-Chat",
        var: "CORAL_DEEPSEEK_V2_LITE_CHAT",
        files: include_str!("../../data/deepseek_v2_lite_chat_files.json"),
        weights: Committed {
            file: "data/deepseek_v2_lite_chat_weights.tsv",
            text: include_str!("../../data/deepseek_v2_lite_chat_weights.tsv"),
            sha256: "ff670c45ff462698ad171b4a8bf1d196433e437f81fbb11ccf373749cc34b3d3",
            head: "# The pinned DeepSeek-V2-Lite-Chat, 16 bits: weight, its least and its greatest element, the largest 2-norm of a row, rounded up. A star: a layer's experts together",
        },
        norms: Committed {
            file: "data/deepseek_v2_lite_chat_score_norms.tsv",
            text: include_str!("../../data/deepseek_v2_lite_chat_score_norms.tsv"),
            sha256: "82147165970c4d45ec49dbcf22d1e411cff2d0465cd287a610d8e1ed937e5c69",
            head: "# The pinned DeepSeek-V2-Lite-Chat's norms for its largest attention score, each rounded up in the fifth place: layer, matrix, numbers as tests/deepseek/attention_scores.rs names them",
        },
        score: 7_012.0,
    },
];

pub fn model() -> Result<DeepSeekConfig, String> {
    DeepSeekConfig::read(&mut config(PUBLISHED)?).map_err(|e| format!("{e:?}"))
}

/// A checkpoint's tensors: the graph's without the frequencies, which the target's own file holds.
fn wanted(c: &DeepSeekConfig) -> Vec<CheckpointTensor> {
    let of = |t: coral_model_deepseek2::graph::LeafTensors| {
        let shape = t.shape;
        t.names.into_iter().map(move |name| CheckpointTensor {
            name,
            shape: shape.clone(),
        })
    };
    tensors(c)
        .into_iter()
        .filter(|t| t.names != [FREQUENCIES])
        .flat_map(of)
        .collect()
}

/// The line of the tensor `name`: a star in the place of an expert's number.
fn line_of(name: &str) -> String {
    match name.split_once(".experts.") {
        Some((layer, rest)) => {
            format!(
                "{layer}.experts.*.{}",
                rest.trim_start_matches(|c: char| c.is_ascii_digit())
                    .trim_start_matches('.')
            )
        }
        None => name.to_string(),
    }
}

/// The table's lines, in the order in which the graph names their first tensor.
fn lines(want: &[CheckpointTensor]) -> Vec<CheckpointTensor> {
    let mut out: Vec<CheckpointTensor> = vec![];
    for t in want {
        let name = line_of(&t.name);
        // A line that is there already is one of the last three: a layer names its experts one
        // after the other.
        if !out.iter().rev().take(3).any(|l| l.name == name) {
            out.push(CheckpointTensor {
                name,
                shape: t.shape.clone(),
            });
        }
    }
    out
}

/// The sizes of each line, from those of its tensors.
fn joined(all: &Table) -> Table {
    let mut out = Table::new();
    for (name, s) in all {
        let l = out.entry(line_of(name)).or_insert(*s);
        *l = Sizes {
            least: l.least.min(s.least),
            greatest: l.greatest.max(s.greatest),
            row: l.row.max(s.row),
        };
    }
    out
}

/// The committed table of `of`.
pub fn stored(c: &DeepSeekConfig, of: &Checkpoint) -> Result<Table, String> {
    weight_sizes::stored(&lines(&wanted(c)), &of.weights)
}

/// The committed text is what the scan would print, and a table without one layer, planted in the
/// base checkpoint's, is refused. An expert's tensors are joined, each to its own matrix.
#[test]
fn the_table_is_the_models() -> Result<(), String> {
    let c = model()?;
    let want = wanted(&c);
    let tables = CHECKPOINTS
        .iter()
        .map(|of| stored(&c, of))
        .collect::<Result<Vec<_>, _>>()?;
    for (Checkpoint { name, weights, .. }, t) in CHECKPOINTS.iter().zip(&tables) {
        assert_eq!((want.len(), t.len()), (5291, 377), "{name}");
        assert!(
            write(&lines(&want), weights.head, t)? == weights.text,
            "{name}: what the scan would print is the committed text"
        );
    }
    // Two checkpoints of one configuration: only the numbers tell them apart.
    let other = tables[0]
        .iter()
        .filter(|(name, s)| tables[1].get(*name) != Some(s))
        .count();
    assert_eq!(other, 376, "lines that differ");
    let without_layer_7: Vec<&str> = CHECKPOINTS[0]
        .weights
        .text
        .lines()
        .filter(|l| !l.contains(".layers.7."))
        .collect();
    let said = weight_sizes::read(&lines(&want), &without_layer_7.join("\n"))
        .err()
        .ok_or("a table without layer 7 passed")?;
    assert!(
        said.contains("is not model.layers.7.input_layernorm.weight"),
        "{said}"
    );
    let one = |e: u32, part: &str, row: f32| {
        (
            format!("model.layers.3.mlp.experts.{e}.{part}.weight"),
            Sizes {
                least: -row,
                greatest: 1.0,
                row,
            },
        )
    };
    let few = joined(&Table::from([
        one(0, "up_proj", 2.0),
        one(63, "up_proj", 5.0),
        one(12, "down_proj", 3.0),
    ]));
    let of = |part: &str| {
        few.get(&format!("model.layers.3.mlp.experts.*.{part}.weight"))
            .map(|s| (s.least, s.row))
    };
    assert_eq!(
        (few.len(), of("up_proj"), of("down_proj")),
        (2, Some((-5.0, 5.0)), Some((-3.0, 3.0)))
    );
    Ok(())
}

/// **The scan**: each pinned checkpoint, read as the server reads it, has the committed sizes.
#[test]
#[ignore = "reads two checkpoints of 31 GB, which the checks on main do not hold"]
fn the_checkpoint_gives_the_table() -> Result<(), String> {
    let want = wanted(&model()?);
    for Checkpoint {
        name,
        var,
        files,
        weights,
        ..
    } in &CHECKPOINTS
    {
        let all = weight_sizes::scan_all(var, files, &weight_sizes::plain(&want))?;
        assert_eq!(
            all.len(),
            want.len(),
            "{name}: each tensor of the graph is in the files"
        );
        weight_sizes::check_committed(&lines(&want), weights, &joined(&all))
            .map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(())
}
