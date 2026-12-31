//! **The most rows that each kernel takes, by its own declaration** (`rel AtMost rows` of its
//! `.family` file, `ROWS_MOST` of its build): a contract at so many holds each of its facts about
//! sizes, and one at a row more has one that is false, so that no plan has it. The numbers here are
//! the kernels', none is a plan's.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_mi210::contracts::paged::{kv_write::kv_write, kv_write_slid::kv_write_slid};
use coral_kernel_mi210::contracts::picture::generated::*;
use coral_kernel_mi210::contracts::picture::products::matmul_picture;
use coral_kernel_mi210::contracts::rows::{
    add_norm::add_norm_split, embed::embed, embed_auxiliary::*, feed_token::feed,
    gated_act::gated_act, gated_gelu::gated_gelu, head_rows::head_rows, norm::norm,
    norm_generated::*, norm_plus_one::norm_plus_one, rope_rows::rope,
    rotary_normed::rotary_normed_qk, sample::sampler,
};
use coral_plan_schema::data::{AssertWire, ContractWire};
use coral_plan_schema::ids::ParamIxWire;

type Of = fn(usize) -> Result<ContractWire, &'static str>;

const N: fn(u64) -> ParamIxWire = ParamIxWire;

/// Whether each fact of `k` that names no variable holds.
fn sizes_hold(k: &ContractWire) -> bool {
    k.events.iter().flat_map(|e| &e.int_pre).all(|f| match f {
        AssertWire::AllHold {
            bounds, conclusion, ..
        } => {
            let bare = bounds.is_empty()
                && conclusion.linear.terms.is_empty()
                && conclusion.words.is_empty();
            !bare || conclusion.linear.constant >= 0
        }
        _ => true,
    })
}

macro_rules! by_rows {
    ($($contract:ident $row:literal $most:expr),+ $(,)?) => {
        [$((concat!(stringify!($contract), " ", $row), (|n| $contract::variant($row, N(0), n)?.contract()) as Of, $most)),+]
    };
}

#[test]
fn each_kernel_takes_its_most_rows_and_not_one_more() {
    let grid = |block: usize| (1 << 32) / block - 1;
    let mut all: Vec<(&str, Of, usize)> = by_rows![
        embed 0 grid(256), rope 0 grid(128), norm_plus_one 0 grid(256),
        norm 0 65_536, add_norm_split 0 65_536, norm_of_add_norm_generated 0 65_536,
        norm_add_norm_add_norm_generated 0 65_536, gated_act 0 65_536, gated_act 1 65_536, gated_gelu 0 65_536,
        rotary_normed_qk 0 65_536, embed_auxiliary 0 65_536, embed_none_auxiliary 0 grid(256),
        bias_generated 0 16, bias_generated 1 32, bias_gelu_generated 0 16, bias_gelu_generated 1 32,
        bias_add_layer_norm_generated 0 16, bias_add_layer_norm_generated 1 32,
        norm_plus_one_generated 0 256, matmul_picture 0 1, matmul_picture 3 1, matmul_picture 6 1,
    ]
    .to_vec();
    all.push((
        "feed",
        |n| feed::variant(0, N(0), n, N(1), 32)?.contract(),
        65_536,
    ));
    all.push((
        "head_rows",
        |n| head_rows::variant(0, N(0), n, N(1), n)?.contract(),
        grid(256),
    ));
    all.push((
        "sampler",
        |n| sampler::variant(0, N(0), n, N(1))?.contract(),
        grid(1024),
    ));
    all.push((
        "kv_write",
        |n| kv_write::variant(2, N(0), n, N(1), 32, N(2), 100, N(3))?.contract(),
        16_384,
    ));
    all.push((
        "kv_write_slid",
        |n| kv_write_slid::variant(0, N(0), n, N(1), 32, N(2), 100, N(3))?.contract(),
        16_384,
    ));
    let mut wrong = vec![];
    for (name, of, most) in all {
        match of(most) {
            Ok(k) if sizes_hold(&k) => {}
            other => wrong.push(format!(
                "{name} at {most}: {:?}",
                other.err().unwrap_or("a fact of sizes is false")
            )),
        }
        if of(most + 1).is_ok_and(|k| sizes_hold(&k)) {
            wrong.push(format!("{name} at {}: taken", most + 1));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}
