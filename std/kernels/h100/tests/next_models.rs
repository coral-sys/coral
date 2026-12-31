//! The rows of the shared contracts that DeepSeek-V2-Lite and Qwen3.6-35B-A3B need beside Llama's.
//! Each number here comes from the model's configuration and the kernel's manifest, not from the
//! contract's text. Both have rows of 2,048 values and epsilon 1 / 1,000,000. DeepSeek: 102,400
//! words, 10,944 values inside the dense layer and two times 1,408 inside the shared experts.
//! Qwen3.6: 248,320 words, a norm that multiplies by `1 + w`, 512 values inside the shared expert.
//! 8 rows are captured, the picks come from 64, the kept words are 32.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use coral_kernel_h100::contracts::rows::{
    embed::embed, feed_token::feed, head_rows::head_rows, sample::sampler,
    silu_and_mul::silu_and_mul,
};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;

const N: ParamIxWire = ParamIxWire(7);
const OTHER: ParamIxWire = ParamIxWire(9);
/// 1 as an f32.
const ONE: i64 = 0x3F80_0000;

/// What a row says: its build, its operations with their words, the bytes of its buffers in order,
/// and the launch: blocks, then each argument, a buffer by its number or the bytes and the value of
/// a word.
#[derive(Debug, PartialEq)]
struct Said {
    build: String,
    ops: Vec<(&'static str, Vec<Option<u64>>)>,
    bytes: Vec<u64>,
    blocks: i64,
    args: Vec<(&'static str, i64)>,
}

fn args(contract: &ContractWire) -> (i64, Vec<(&'static str, i64)>) {
    let launch = &contract.events[0].launches[0];
    let arg = |a: &ArgWire| match a {
        ArgWire::Ptr { buffer, .. } => ("buffer", i64::try_from(buffer.0).expect("a small number")),
        ArgWire::Scalar { value, width } => (
            if *width == 4 { "4 bytes" } else { "8 bytes" },
            value.linear.constant,
        ),
        _ => ("another", 0),
    };
    (
        launch.grid[0].linear.constant,
        launch.args.iter().map(arg).collect(),
    )
}

macro_rules! said {
    ($row:expr) => {{
        let row = $row.expect("a row");
        let contract = row.contract().expect("its contract");
        let (blocks, args) = args(&contract);
        let gathered = |(_, op, words, _)| (op, words);
        let said = Said {
            build: row.entries().expect("its builds").join(" "),
            ops: row
                .ops()
                .expect("its operations")
                .into_iter()
                .map(gathered)
                .collect(),
            bytes: row
                .bytes()
                .expect("its buffers")
                .into_iter()
                .map(|(_, bytes, _)| bytes.unwrap_or(0))
                .collect(),
            blocks,
            args,
        };
        (said, contract)
    }};
}

fn want(
    build: &str,
    ops: &[(&'static str, &[u64])],
    bytes: &[u64],
    blocks: i64,
    args: Vec<(&'static str, i64)>,
) -> Said {
    let ops = ops
        .iter()
        .map(|(op, words)| (*op, words.iter().copied().map(Some).collect()))
        .collect();
    Said {
        build: build.into(),
        ops,
        bytes: bytes.to_vec(),
        blocks,
        args,
    }
}

/// `pointers` buffers in their order, then words of `bytes`.
fn given(pointers: i64, bytes: &'static str, words: &[i64]) -> Vec<(&'static str, i64)> {
    (0..pointers)
        .map(|b| ("buffer", b))
        .chain(words.iter().map(|w| (bytes, *w)))
        .collect()
}

/// Token to row; the token a row goes on from; the rows that emit, values of the last norm; the
/// token they give. `nth` is the model's row in each text but the sampler's, which has two a model.
fn ends(nth: usize, vocab: u64, last_norm: &'static str) {
    let (long, words) = ("8 bytes", i64::try_from(vocab).expect("a small number"));
    let lookup: (&str, &[u64]) = ("coral/lookup", &[1, vocab, 2048]);
    let bytes = [8 * 4, vocab * 2048 * 2, 8 * 2048 * 2, 4];
    let numbers = given(4, long, &[8, 2048, words]);
    assert_eq!(
        said!(embed::variant(nth, N, 8)).0,
        want("embed_gather_bf16", &[lookup], &bytes, 8, numbers)
    );

    let fed: (&str, &[u64]) = ("coral/feed-word", &[vocab]);
    let numbers = [2, 3, 1, 0, 4].map(|b| ("buffer", b)).into_iter();
    let numbers = numbers
        .chain([
            (long, 32),
            (long, words),
            ("4 bytes", 8),
            ("another", 0),
            ("another", 0),
        ])
        .collect();
    let bytes = [32, 32 * 8, 32, 32, 32];
    assert_eq!(
        said!(feed::variant(nth, N, 8, OTHER, 32)).0,
        want("ind_2e3ec014_sm90", &[fed], &bytes, 1, numbers)
    );

    // The rows gathered are 8 of 64.
    let last: (&str, &[u64]) = (last_norm, &[1, 2048, 1, 1_000_000, 0]);
    let bytes = [8 * 4, 64 * 2048 * 2, 8 * 2048 * 2, 4];
    let numbers = given(4, long, &[8, 2048, 64]);
    assert_eq!(
        said!(head_rows::variant(nth, N, 8, OTHER, 64)).0,
        want("head_rows_bf16", &[last], &bytes, 8, numbers)
    );

    let sample: (&str, &[u64]) = ("coral/sample", &[vocab]);
    let bytes = [8 * vocab * 2, 8 * 7 * 4, 8 * 8, 8 * 8, 8 * 4];
    let numbers = given(4, long, &[8, words]);
    let picked = said!(sampler::variant(2 * nth, N, 8, OTHER)).0;
    assert_eq!(
        picked,
        want("sample_bf16", &[sample], &bytes, 8, numbers.clone())
    );
    let every_row = said!(sampler::variant(2 * nth + 1, N, 8, OTHER)).0;
    assert_eq!(
        every_row,
        want("sample_bf16", &[sample], &bytes[..4], 8, numbers)
    );
}

#[test]
fn the_ends_of_deepseek_s_step() {
    ends(1, 102_400, "coral/rms-norm");
}

#[test]
fn the_ends_of_qwen_s_step() {
    ends(2, 248_320, "coral/rms-norm-plus-one");
}

/// `silu(gate) * up`: DeepSeek's dense layer and Qwen3.6's shared expert.
#[test]
fn the_activation_has_two_widths() {
    for (nth, width, build) in [
        (0, 10_944, "vllm034_silu_and_mul_bf16_v8_b1024"),
        (1, 512, "vllm034_silu_and_mul_bf16_v8"),
    ] {
        let wide = i64::try_from(width).expect("a small number");
        // The kernel takes its output first.
        let mut args = vec![("buffer", 1), ("buffer", 0)];
        args.extend([wide, 0, ONE, 0].map(|w| ("4 bytes", w)));
        let act: (&str, &[u64]) = ("coral/gated-silu", &[width, 0]);
        let bytes = [8 * 2 * width * 2, 8 * width * 2];
        let (said, contract) = said!(silu_and_mul::variant(nth, N, 8));
        assert_eq!(said, want(build, &[act], &bytes, 8, args));
        // The gate is the first half of a row, and the operation takes it first.
        let start = |i: usize| contract.inputs[i].view.cells[0].offset.linear.constant;
        assert_eq!(
            (start(0), start(1), &contract.body[0].args[..]),
            (
                0,
                2 * wide,
                &[OperandWire::Input(0), OperandWire::Input(1)][..]
            )
        );
    }
}
