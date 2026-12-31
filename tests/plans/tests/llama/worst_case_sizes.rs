//! **How large a number can get in a run of Llama 3.1 8B, for any prompt**, from its weights alone.
//! The claim asks nothing of an item whose result is not finite, so this says that no such item
//! comes from size in this model: the largest value any kernel reads or sums is far below the
//! largest `f32` and bf16 numbers, both about `2^128`.
//!
//! The bound ([`worst_case`]) follows one hidden row through the model. A normalized row has 2-norm
//! at most `sqrt(H)` times the norm weight's largest element, whatever the row was. An output of a
//! linear layer is a sum of products, at most the two rows' 2-norms multiplied (Cauchy-Schwarz),
//! and so is every partial sum, in any order and on any GPU of a split. Attention gives a weighted
//! mean of values. Each operation's result is taken [`SLACK`] times larger, for rounding, and a
//! norm's by the rule that its kernels are tested by. A test of size only: it says nothing of a NaN
//! made any other way, nor of how accurate a kernel is.
//!
//! `data/llama31_8b_weights.tsv` holds, for each tensor of the pinned checkpoint and for the rotary
//! table, its SHA-256, its element count, its least and greatest value and how many of its elements
//! are an infinity or a NaN.
//!
//! - **The scan** (`the_checkpoint_gives_the_table`, ignored: the files are 16 GB and the checks on
//!   main do not hold them) made that table. It reads the files with the server's own reader and
//!   checks each against its pinned SHA-256, as the startup does, before a byte is used, and
//!   compares what every element says with the committed table. It runs by name:
//!   `CORAL_LLAMA31_8B=<checkpoint directory> CORAL_ROPE_TABLE=<the pinned rotary file> cargo test
//!   -p coral-test-plans --test llama worst_case_sizes::the_checkpoint_gives_the_table -- --ignored
//!   --nocapture`; it prints the table. `startup_accepts_the_checkpoint` runs the same way: the
//!   session's own checks at open accept these files.
//! - **The fast tests**, on every run, read no weight. They check that the table was made from the
//!   pinned files (the digests beside the reference outputs, `llama31_hf21_fp32.json`, and
//!   `rope_file.sha256`) and holds the model's tensors, and the bound.
use coral_plan_ir::each_part::Sequential;
use super::pinned::{bf16_numbers, digest, hex, pinned_file, weight_pins, Allowed};
use crate::plans;
use coral_runtime_execution::session::opened::check_startup;
use coral_runtime_execution::session::opened::weight_limits::{check_weight_limits, limited_weights};
use coral_runtime_runner::loader::check_weights;
use coral_test_plans::libraries::LmLibrary;
use coral_graph_ir::plugin::op::PortBound;
use coral_plan_ir::plugin::Library;
use coral_runtime_plugin::plugin::checkpoint::file::{CheckpointFile, FileError};
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_format_tensor::safetensors::Safetensors;
use coral_op_dense::norm::RMS_NORM_WEIGHT;
use coral_oracle::large::LARGE;
use coral_model_llama31::{elements, tensors, Config, Llama31, Model, ROPE_TABLE};
use coral_planner_lm::plan::PlanRole;
use coral_graph_ir::list;
use coral_test_plans::read;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_server_command::read_files;
use coral_tcb::digest::sha256;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::config;
use coral_test_plans::llama::EIGHT_B;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;
use vstd::prelude::Ghost;

/// What the scan printed, and its SHA-256.
const TABLE: &str = include_str!("../../data/llama31_8b_weights.tsv");
pub(super) const TABLE_SHA256: &str =
    "bd0237c1c78ee0077a26ecab277d39ab82382426a917495f3f12de4b85861ea3";

/// The reference outputs' record, which pins the checkpoint's files, and the rotary table's pins.
const REFERENCE: &str = include_str!("../../../hardware/bench/reference/llama31_hf21_fp32.json");
const ROPE_PINS: &str = include_str!("../rope_file.sha256");
/// The rotary table's file and its tensor's bytes, as `ROPE_PINS` names them.
const ROPE_FILE: &str = "rope.cos_sin.safetensors";
const ROPE_BYTES: &str = "rope.cos_sin.bf16";

/// The plans' codec list: the formats of Llama's codec rows.
type Codecs = list![Bf16, F32, I32, I64, U32];

/// One tensor's line.
#[derive(Clone, Debug, PartialEq)]
struct Row {
    file: String,
    sha256: String,
    count: u64,
    /// Over the finite elements.
    least: f32,
    greatest: f32,
    nonfinite: u64,
}

/// The table: each file's SHA-256 and each tensor's line, by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Table {
    files: BTreeMap<String, String>,
    rows: BTreeMap<String, Row>,
}

impl Table {
    fn read(text: &str) -> Result<Table, String> {
        let mut t = Table::default();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let bad = |e: &dyn std::fmt::Display| format!("{line:?}: {e}");
            let new = match line.split('\t').collect::<Vec<_>>()[..] {
                ["file", name, sha256] => t.files.insert(name.into(), sha256.into()).is_none(),
                ["tensor", name, file, sha256, count, least, greatest, nonfinite] => {
                    let row = Row {
                        file: file.into(),
                        sha256: sha256.into(),
                        count: count.parse().map_err(|e| bad(&e))?,
                        least: least.parse().map_err(|e| bad(&e))?,
                        greatest: greatest.parse().map_err(|e| bad(&e))?,
                        nonfinite: nonfinite.parse().map_err(|e| bad(&e))?,
                    };
                    t.rows.insert(name.into(), row).is_none()
                }
                _ => return Err(bad(&"not a line of the table")),
            };
            if !new {
                return Err(bad(&"named twice"));
            }
        }
        Ok(t)
    }

    /// The text [`Table::read`] reads back.
    fn write(&self) -> String {
        let mut out =
            String::from("# file, name, sha256; then tensor, name, file, sha256, count, least, greatest, nonfinite\n");
        for (name, sha256) in &self.files {
            out += &format!("file\t{name}\t{sha256}\n");
        }
        for (name, r) in &self.rows {
            let Row {
                file,
                sha256,
                count,
                least,
                greatest,
                nonfinite,
            } = r;
            out += &format!(
                "tensor\t{name}\t{file}\t{sha256}\t{count}\t{least:e}\t{greatest:e}\t{nonfinite}\n"
            );
        }
        out
    }
}

/// The committed table.
pub(super) fn table() -> Result<Table, String> {
    let digest = hex(&sha256(TABLE.as_bytes()));
    if digest != TABLE_SHA256 {
        return Err(format!(
            "data/llama31_8b_weights.tsv has SHA-256 {digest}, not the pinned {TABLE_SHA256}"
        ));
    }
    Table::read(TABLE)
}

/// **The weights that an op limits are the 65 of the norms**, on one and on two GPUs, each read as
/// it is stored. `limited_weights`, the list that the session's startup (`check_weight_limits`)
/// holds to its limits, takes both plans, and every published number of a listed weight is within
/// its limit. On two GPUs a norm is three nodes, itself and one copy a GPU, and each is listed.
#[test]
fn the_limited_weights_are_the_norms_and_the_published_ones_are_small() -> Result<(), String> {
    let (m, table) = (read::model(&Llama31, config(EIGHT_B)?)?, table()?);
    let norms: BTreeSet<&str> = m
        .weights
        .iter()
        .map(|r| r.tensors[0].name.as_str())
        .filter(|n| n.contains("norm"))
        .collect();
    assert_eq!(norms.len(), 65);
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        let list = limited_weights::<<LmLibrary as Library>::Ops>(&m, d)
            .map_err(|e| format!("{gpus} GPU(s): {e:?}"))?;
        let names: BTreeSet<&str> = list
            .iter()
            .map(|x| m.weights[x.weight_index].tensors[0].name.as_str())
            .collect();
        let nodes = if gpus == 1 { 65 } else { 3 * 65 };
        assert_eq!((list.len(), &names), (nodes, &norms), "{gpus} GPU(s)");
        for x in list {
            let r = table
                .rows
                .get(&m.weights[x.weight_index].tensors[0].name)
                .ok_or("no line of the table")?;
            let most = 2f32.powi(x.exp as i32);
            assert!(
                x.exp == 16 && -most <= r.least && r.greatest <= most,
                "{r:?}"
            );
        }
    }
    Ok(())
}

/// The pinned SHA-256 of `name` among the rotary table's.
fn rope_pin(name: &str) -> Result<String, String> {
    let named = |l: &str| {
        l.split_once("  ")
            .filter(|(_, n)| *n == name)
            .map(|(d, _)| d.to_string())
    };
    ROPE_PINS
        .lines()
        .find_map(named)
        .ok_or(format!("rope_file.sha256 does not name {name}"))
}

/// The pinned files, by name: the checkpoint's and the rotary table's.
fn pins() -> Result<BTreeMap<String, String>, String> {
    let mut out = weight_pins(REFERENCE)?;
    out.insert(ROPE_FILE.into(), rope_pin(ROPE_FILE)?);
    Ok(out)
}

/// Why the table is not one of the pinned files' tensors: empty when it is.
fn not_pinned(t: &Table) -> Result<Vec<String>, String> {
    let mut bad = vec![];
    let pins = pins()?;
    for name in pins.keys().chain(t.files.keys()).collect::<BTreeSet<_>>() {
        if pins.get(name) != t.files.get(name) {
            bad.push(format!(
                "{name}: scanned {:?}, pinned {:?}",
                t.files.get(name),
                pins.get(name)
            ));
        }
    }
    for (name, r) in t
        .rows
        .iter()
        .filter(|(_, r)| !t.files.contains_key(&r.file))
    {
        bad.push(format!("{name}: its file {} is not listed", r.file));
    }
    let rope = rope_pin(ROPE_BYTES)?;
    if let Some(r) = t
        .rows
        .get(ROPE_TABLE)
        .filter(|r| r.sha256 != rope || r.file != ROPE_FILE)
    {
        bad.push(format!(
            "{ROPE_TABLE}: scanned {} of {}, pinned {rope}",
            r.sha256, r.file
        ));
    }
    Ok(bad)
}

pub(super) fn model() -> Result<Model, String> {
    Model::new(Config::read(&mut config(EIGHT_B)?).map_err(|e| format!("{e:?}"))?)
}

/// How much larger than exact each operation's result but a norm's is taken, for its rounding.
const SLACK: f64 = 1.05;
/// The largest norm weight that the norm's operator takes: its own limit, which a server's startup
/// checks.
const NORM_WEIGHT: f64 = match RMS_NORM_WEIGHT {
    PortBound::AtMost { exp, .. } => (1u64 << exp) as f64,
    PortBound::Unlimited => panic!("the operator limits no weight"),
};

/// The bound on a hidden value must stay below this power of two. The kernels' corner cases run at
/// larger values ([`LARGE`]).
const HIDDEN: f64 = 41.0;
/// The two sums inside a kernel ([`INSIDE`]) stay below this power of two: half the largest number
/// of an `f32` or a bf16.
const FINITE: f64 = 127.0;
/// The sums inside a kernel, which no kernel reads or stores. Every other value is read or stored,
/// and stays below [`LARGE`], where the kernels are tested.
const INSIDE: [&str; 2] = [
    "attention score, a sum over one head",
    "norm's sum of squares",
];

/// The largest element of tensor `name` in absolute value. A tensor the table lacks, or with an
/// element that is no number, has none.
pub(super) fn largest(t: &Table, name: &str) -> Result<f64, String> {
    let r = t.rows.get(name).ok_or(format!("{name} has no entry"))?;
    if r.nonfinite != 0 {
        return Err(format!(
            "{name} has {} elements that are no number",
            r.nonfinite
        ));
    }
    if !r.least.is_finite() || !r.greatest.is_finite() {
        return Err(format!("{name} has no finite least and greatest value"));
    }
    Ok(f64::from(r.least).abs().max(f64::from(r.greatest).abs()))
}

/// **The largest size of each value a run of `c` with the weights of `t` can hold**, by name, over
/// all layers, as a power of two.
fn worst_case(c: &Config, t: &Table) -> Result<BTreeMap<&'static str, f64>, String> {
    let (hidden, ffn, head) = (
        c.hidden as f64,
        c.ffn_dim as f64,
        (c.hidden / c.heads) as f64,
    );
    let mut top = BTreeMap::<&'static str, f64>::new();
    let mut note = |name: &'static str, x: f64| {
        let e = top.entry(name).or_insert(f64::MIN);
        // A size that is no number counts as endless: `max` alone would drop it.
        *e = e.max(if x.is_nan() { f64::INFINITY } else { x.log2() });
    };
    // The 2-norm of a normalized row, and so its largest element: at most sqrt(H) times the norm
    // weight's largest element. What the operator lets each of the H elements be off by, as a share
    // of the row's largest, adds up to a quarter of it.
    let norm = Allowed::by_rule("coral/rms-norm", &[]);
    let normed = |w: f64| hidden.sqrt() * w * (1.0 + norm.own + hidden.sqrt() * norm.row);
    // An element of a product with a matrix of `n` input columns whose elements are at most `w`, on
    // a row of 2-norm `two`.
    let product = |two: f64, n: f64, w: f64| two * n.sqrt() * w * SLACK;
    // The rotation by the table's cosines and sines makes no element larger than two can add up to.
    let turn = largest(t, ROPE_TABLE)?;
    if turn > 1.0 {
        return Err(format!(
            "{ROPE_TABLE} has an element of size {turn}, more than a cosine or a sine"
        ));
    }
    let mut h = largest(t, "model.embed_tokens.weight")?;
    for i in 0..c.layers {
        let w = |name: &str| largest(t, &format!("model.layers.{i}.{name}.weight"));
        note("hidden", h);
        let n = normed(w("input_layernorm")?);
        // A rotation mixes two elements.
        let turned = |x: f64| x * std::f64::consts::SQRT_2 * SLACK;
        let q = turned(product(n, hidden, w("self_attn.q_proj")?));
        let k = turned(product(n, hidden, w("self_attn.k_proj")?));
        let v = product(n, hidden, w("self_attn.v_proj")?);
        note("query", q);
        note("key", k);
        note("value", v);
        note("attention score, a sum over one head", q * k * head * SLACK);
        // Attention's output is a mean of values, so its elements are at most v.
        let o = product(v * hidden.sqrt(), hidden, w("self_attn.o_proj")?);
        note("attention's projection and its partial sums", o);
        h = (h + o) * SLACK;
        note("hidden", h);
        let n = normed(w("post_attention_layernorm")?);
        let (gate, up) = (
            product(n, hidden, w("mlp.gate_proj")?),
            product(n, hidden, w("mlp.up_proj")?),
        );
        // |silu(x)| <= |x| + 1.
        let act = (gate + 1.0) * up * SLACK;
        note("gate", gate);
        note("up", up);
        note("activation", act);
        let d = product(act * ffn.sqrt(), ffn, w("mlp.down_proj")?);
        note("down projection and its partial sums", d);
        h = (h + d) * SLACK;
    }
    note("hidden", h);
    note("norm's sum of squares", h * h * hidden * SLACK);
    let n = normed(largest(t, "model.norm.weight")?);
    note(
        "logit",
        product(
            n,
            hidden,
            largest(
                t,
                if c.tied_embeddings {
                    "model.embed_tokens.weight"
                } else {
                    "lm_head.weight"
                },
            )?,
        ),
    );
    Ok(top)
}

/// The values of `top` past their limit, by name: the hidden row's own limit, [`FINITE`] for the
/// sums [`INSIDE`] a kernel, and [`LARGE`] for all that a kernel reads or stores.
fn too_large(top: &BTreeMap<&'static str, f64>) -> Vec<&'static str> {
    let limit = |name: &str| match name {
        "hidden" => HIDDEN,
        _ if INSIDE.contains(&name) => FINITE,
        _ => LARGE.log2(),
    };
    top.iter()
        .filter(|(name, x)| **x >= limit(name))
        .map(|(name, _)| *name)
        .collect()
}

/// The norm weights of `c` with an element outside `[-NORM_WEIGHT, NORM_WEIGHT]`, by name, and how
/// many norms there are.
fn norm_weights_past(c: &Config, t: &Table) -> Result<(usize, Vec<String>), String> {
    let layer = |i| {
        ["input_layernorm", "post_attention_layernorm"]
            .map(|n| format!("model.layers.{i}.{n}.weight"))
    };
    let mut names: Vec<String> = (0..c.layers).flat_map(layer).collect();
    names.push("model.norm.weight".into());
    let mut past = vec![];
    for name in &names {
        if largest(t, name)? > NORM_WEIGHT {
            past.push(name.clone());
        }
    }
    Ok((names.len(), past))
}

/// **Every norm weight of Llama 3.1 8B is one the norm kernels are right for**: all 65 lie in
/// `[-2^16, 2^16]` ([`NORM_WEIGHT`]; `PortBound::AtMost` says what its case `norm.weight_edge`
/// rests on). A finite row can go wrong at a larger one: of `[2^57, 2^-99, 0, ..]` with weight
/// `2^127` the second result is `2^-23`, and every served norm, plain or fused, stores 0. Planted:
/// a weight one bf16 step past either end, in a layer's norm and in the last one, is named; the
/// ends pass.
#[test]
fn every_norm_weight_is_within_the_tested_ones() -> Result<(), String> {
    let (c, t) = (model()?.config, table()?);
    assert_eq!(norm_weights_past(&c, &t)?, (65, vec![]));
    let with = |name: &str, least: f32, greatest: f32| {
        let mut t = t.clone();
        let r = t.rows.get_mut(name).ok_or(format!("{name} has no entry"))?;
        (r.least, r.greatest) = (least, greatest);
        norm_weights_past(&c, &t).map(|(_, past)| past)
    };
    let (edge, over) = (65536.0, 66048.0);
    for name in [
        "model.layers.31.post_attention_layernorm.weight",
        "model.norm.weight",
    ] {
        assert_eq!(with(name, -edge, edge)?, Vec::<String>::new());
        assert_eq!(with(name, 0.0, over)?, [name]);
        assert_eq!(with(name, -over, 0.0)?, [name]);
    }
    Ok(())
}

/// The table holds the model's tensors and no other, each with its elements.
#[test]
fn the_table_is_of_the_pinned_files() -> Result<(), String> {
    let t = table()?;
    assert_eq!(not_pinned(&t)?, Vec::<String>::new());
    let want: BTreeMap<String, u64> = tensors(&model()?.config)
        .into_iter()
        .map(|w| (w.name, elements(&w.shape)))
        .collect();
    let have: BTreeMap<String, u64> = t.rows.iter().map(|(n, r)| (n.clone(), r.count)).collect();
    assert_eq!(have, want);
    Ok(())
}

/// **No prompt makes a value of Llama 3.1 8B too large for its format.**
#[test]
fn no_prompt_makes_a_value_too_large() -> Result<(), String> {
    let top = worst_case(&model()?.config, &table()?)?;
    for (name, x) in &top {
        println!("{name}: at most 2^{x:.1}");
    }
    assert_eq!(
        top.len(),
        12,
        "every kind of value of a layer, the norm's sum and the logits"
    );
    assert_eq!(too_large(&top), Vec::<&str>::new());
    assert!(
        HIDDEN < LARGE.log2(),
        "the kernels are tested above every hidden value"
    );
    Ok(())
}

/// Planted, one tensor at a time: a down projection `2^20` times larger puts its result and the
/// hidden row past their limits, one `2^60` times larger the norm's sum of squares too; a query
/// projection `2^100` times larger the score; and each value that a kernel reads or stores passes
/// its limit by the weight that makes it. A tensor missing, or with an element that is no number,
/// gives no bound, and neither does a rotary table with an element past 1.
#[test]
fn a_weight_that_is_too_large_is_seen() -> Result<(), String> {
    let (c, t) = (model()?.config, table()?);
    let with = |name: &str, change: &dyn Fn(&mut Row)| {
        let mut t = t.clone();
        change(t.rows.get_mut(name).ok_or(format!("{name} has no entry"))?);
        worst_case(&c, &t).map(|top| too_large(&top))
    };
    let times = |log2: i32| move |r: &mut Row| r.greatest *= 2f32.powi(log2);
    let (down, query) = (
        "model.layers.7.mlp.down_proj.weight",
        "model.layers.31.self_attn.q_proj.weight",
    );
    assert_eq!(with(down, &times(0))?, Vec::<&str>::new());
    let product = "down projection and its partial sums";
    assert_eq!(with(down, &times(20))?, [product, "hidden"]);
    assert_eq!(
        with(down, &times(60))?,
        [product, "hidden", "norm's sum of squares"]
    );
    assert_eq!(
        with(query, &times(100))?,
        ["attention score, a sum over one head", "query"]
    );
    for (value, weight) in [
        ("query", "model.layers.31.self_attn.q_proj.weight"),
        ("key", "model.layers.31.self_attn.k_proj.weight"),
        ("value", "model.layers.31.self_attn.v_proj.weight"),
        (
            "attention's projection and its partial sums",
            "model.layers.31.self_attn.o_proj.weight",
        ),
        ("gate", "model.layers.31.mlp.gate_proj.weight"),
        ("up", "model.layers.31.mlp.up_proj.weight"),
        ("activation", "model.layers.31.mlp.up_proj.weight"),
        (product, "model.layers.31.mlp.down_proj.weight"),
        ("logit", "lm_head.weight"),
    ] {
        assert!(
            with(weight, &times(50))?.contains(&value),
            "{value}: {weight}"
        );
    }
    let past = with(ROPE_TABLE, &|r| r.greatest = 1.0078125).expect_err("no cosine");
    assert!(past.starts_with(ROPE_TABLE), "{past}");
    assert_eq!(
        with(down, &|r| r.nonfinite = 1),
        Err(format!("{down} has 1 elements that are no number"))
    );
    assert_eq!(
        with(down, &|r| r.greatest = f32::NAN),
        Err(format!("{down} has no finite least and greatest value"))
    );
    let endless = BTreeMap::from([("logit", f64::INFINITY)]);
    assert_eq!(too_large(&endless), ["logit"]);
    let mut gone = t.clone();
    gone.rows.remove(down);
    assert_eq!(worst_case(&c, &gone), Err(format!("{down} has no entry")));
    Ok(())
}

/// Planted: a table of a file that is not the pinned one, and a rotary table whose bytes are not
/// the pinned ones.
#[test]
fn a_digest_that_is_not_the_pins_is_refused() -> Result<(), String> {
    let t = table()?;
    let zeros = "0".repeat(64);
    let name = t.files.keys().next().ok_or("no file")?.clone();
    let mut bad = t.clone();
    bad.files.insert(name.clone(), zeros.clone());
    assert_eq!(
        not_pinned(&bad)?,
        vec![format!(
            "{name}: scanned Some({zeros:?}), pinned {:?}",
            t.files.get(&name)
        )]
    );
    let mut bad = t.clone();
    bad.rows
        .get_mut(ROPE_TABLE)
        .ok_or("no rotary table")?
        .sha256
        .clone_from(&zeros);
    let pin = rope_pin(ROPE_BYTES)?;
    assert_eq!(
        not_pinned(&bad)?,
        vec![format!(
            "{ROPE_TABLE}: scanned {zeros} of {ROPE_FILE}, pinned {pin}"
        )]
    );
    Ok(())
}

/// The line of each tensor of `file`, named `name`: every element read once.
fn scan<F: CheckpointFormat>(
    file: &CheckpointFile<F>,
    name: &str,
) -> Result<Vec<(String, Row)>, String> {
    let mut out = vec![];
    for i in 0..file.count() {
        let (e, bytes) = (file.entry(i), file.tensor(i));
        let tensor = String::from_utf8(e.name.clone()).map_err(|e| e.to_string())?;
        if e.dtype != b"BF16" || bytes.len() % 2 != 0 {
            return Err(format!("{tensor}: not whole bf16 numbers"));
        }
        let (mut least, mut greatest, mut nonfinite) = (f32::INFINITY, f32::NEG_INFINITY, 0);
        for x in bf16_numbers(bytes) {
            if x.is_finite() {
                least = least.min(x);
                greatest = greatest.max(x);
            } else {
                nonfinite += 1;
            }
        }
        let count = bytes.len() as u64 / 2;
        let row = Row {
            file: name.into(),
            sha256: hex(&sha256(bytes)),
            count,
            least,
            greatest,
            nonfinite,
        };
        out.push((tensor, row));
    }
    Ok(out)
}

/// The scan on a small file: the ends and the count of its elements; and the loader refuses the
/// file under another pin.
#[test]
fn the_scan_reads_every_element() -> Result<(), String> {
    let json = br#"{"a":{"dtype":"BF16","shape":[5],"data_offsets":[0,10]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[10,12]}}"#;
    let header = [&(json.len() as u64).to_le_bytes()[..], json].concat();
    // 1, -2.5, an infinity, a NaN and 3; then -0.5.
    let data: Vec<u8> = [0x3f80u16, 0xc020, 0x7f80, 0x7fc0, 0x4040, 0xbf00]
        .iter()
        .flat_map(|c| c.to_le_bytes())
        .collect();
    let pin = file_digest(&[&header[..], &data].concat());
    let file = CheckpointFile::<Safetensors>::check(header.clone(), data.clone(), &pin)
        .map_err(|e| format!("{e:?}"))?;
    let rows = scan(&file, "small")?;
    let ends: Vec<_> = rows
        .iter()
        .map(|(n, r)| (n.as_str(), r.count, r.least, r.greatest, r.nonfinite))
        .collect();
    assert_eq!(ends, [("a", 5, -2.5, 3.0, 2), ("b", 1, -0.5, -0.5, 0)]);
    assert_eq!(rows[1].1.sha256, hex(&sha256(&data[10..])));
    let mut other = pin;
    other[0] ^= 1;
    assert_eq!(
        CheckpointFile::<Safetensors>::check(header, data, &other).err(),
        Some(FileError::Digest)
    );
    let t = Table {
        files: BTreeMap::from([("small".into(), hex(&pin))]),
        rows: rows.into_iter().collect(),
    };
    assert_eq!(Table::read(&t.write())?, t);
    Ok(())
}

/// The pinned checkpoint's files and the rotary table's, read as the server reads them, with their
/// digests; and each file's name and digest as text.
pub(super) type Pinned = (
    Vec<CheckpointFile<Safetensors>>,
    Vec<[u8; 32]>,
    Vec<(String, String)>,
);

/// The files that `CORAL_LLAMA31_8B` and `CORAL_ROPE_TABLE` name.
pub(super) fn pinned_checkpoint() -> Result<Pinned, String> {
    let var = |name: &str| std::env::var(name).map_err(|_| format!("{name} is not set"));
    let (dir, rope) = (var("CORAL_LLAMA31_8B")?, var("CORAL_ROPE_TABLE")?);
    let mut files: Vec<(PathBuf, [u8; 32])> = vec![];
    let mut names = vec![];
    for (name, pin) in pins()? {
        let path = if name == ROPE_FILE {
            PathBuf::from(&rope)
        } else {
            Path::new(&dir).join(&name)
        };
        files.push((path, digest(&pin).map_err(|e| format!("{name}: {e}"))?));
        names.push((name, pin));
    }
    let loaded = read_files(&files, |(path, pin)| pinned_file(path, *pin))?;
    Ok((loaded, files.into_iter().map(|f| f.1).collect(), names))
}

/// **The scan**: every element of the pinned checkpoint and rotary table, read as the server reads
/// it, gives the committed table; and the engine's own check of the weights accepts the files.
#[test]
#[ignore = "reads the 16 GB checkpoint, which the checks on main do not hold"]
fn the_checkpoint_gives_the_table() -> Result<(), String> {
    let (loaded, digests, names) = pinned_checkpoint()?;
    let mut found = Table {
        files: names.iter().cloned().collect(),
        rows: BTreeMap::new(),
    };
    let scans = std::thread::scope(|s| {
        let running: Vec<_> = loaded
            .iter()
            .zip(&names)
            .map(|(f, (name, _))| s.spawn(move || scan(f, name)))
            .collect();
        running
            .into_iter()
            .map(|t| t.join().unwrap_or(Err("a scan panicked".into())))
            .collect::<Result<Vec<_>, _>>()
    })?;
    for (tensor, row) in scans.into_iter().flatten() {
        if found.rows.insert(tensor.clone(), row).is_some() {
            return Err(format!("{tensor} is in two files"));
        }
    }
    println!("== table\n{}== end", found.write());
    let r = read::model(&Llama31, config(EIGHT_B)?)?;
    let at = check_weights::<Safetensors, Codecs, _>(&r, &loaded, &digests, &Sequential)
        .map_err(|e| format!("{e:?}"))?;
    println!(
        "== the engine's check found {} weights, each finite",
        at.count()
    );
    assert_eq!(at.count(), found.rows.len());
    assert!(
        found == table()?,
        "the committed table is not the one printed above"
    );
    Ok(())
}

/// **Verified startup accepts the published weights**: the checkpoint and the load plan
/// (`check_startup`), then the limits (`check_weight_limits`), on the plans for one and for two
/// GPUs. It prints the largest norm weight and the seconds of each check.
#[test]
#[ignore = "reads the 16 GB checkpoint, which the checks on main do not hold"]
fn startup_accepts_the_checkpoint() -> Result<(), String> {
    let (loaded, digests, _) = pinned_checkpoint()?;
    let (m, table) = (read::model(&Llama31, config(EIGHT_B)?)?, table()?);
    for gpus in [1, 2] {
        let all = plans(gpus)?;
        let load = all
            .plans
            .iter()
            .position(|p| matches!(p.role, PlanRole::Load))
            .ok_or("no load plan")?;
        let start = Instant::now();
        let opened = check_startup::<Safetensors, Codecs, _>(
            &m,
            &all.deployment,
            load,
            &loaded,
            &digests,
            &Sequential,
        );
        let opened = opened.map_err(|e| format!("{gpus} GPU(s): {e:?}"))?;
        let weights = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let from = Ghost::assume_new();
        check_weight_limits::<_, <LmLibrary as Library>::Ops, Codecs>(
            &m,
            &all.deployment,
            &loaded,
            &opened,
            from,
        )
        .map_err(|e| format!("{gpus} GPU(s): {e:?}"))?;
        let limits = start.elapsed().as_secs_f64();
        let list = limited_weights::<<LmLibrary as Library>::Ops>(&m, &all.deployment)
            .map_err(|e| format!("{e:?}"))?;
        let mut most = (0.0, "");
        for x in &list {
            let name = m.weights[x.weight_index].tensors[0].name.as_str();
            most = if largest(&table, name)? > most.0 {
                (largest(&table, name)?, name)
            } else {
                most
            };
        }
        println!(
            "{gpus} GPU(s): {} limited inputs, largest {} in {}",
            list.len(),
            most.0,
            most.1
        );
        println!("{gpus} GPU(s): check_startup {weights:.3} s, check_weight_limits {limits:.4} s");
    }
    Ok(())
}
