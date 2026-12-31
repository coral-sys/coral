//! The catalogs of the models after Llama 3.1 8B: every contract is written, each entry has a name
//! of its own, and it covers the classes of its model. What each contract says at a number of rows
//! is in `next_models.rs`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;
use coral_kernel_h100::catalog::by_vocab::{vocab_102400, vocab_129280, NamedEntries};
use coral_kernel_h100::catalog::{catalog_for, TARGET};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::*;
use coral_plan_schema::family::KernelChoice;
use hand::sizes::{DEEPSEEK_V2_KERNELS, DEEPSEEK_V4, DEEPSEEK_V4_BLOCK, LLAMA_KERNELS};
use std::collections::BTreeSet;
use std::path::Path;

/// The classes of a contract: the most requests of each, and the most rows.
type Classes = &'static [(u64, u64)];

/// Those of its entries: eight with a row a request, ten with draft tokens and nine with prompts in
/// pieces.
const DEEPSEEK: Classes = &[
    (1, 1),
    (1, 2),
    (2, 2),
    (3, 3),
    (3, 4),
    (4, 4),
    (7, 8),
    (8, 8),
    (15, 16),
    (16, 16),
    (23, 24),
    (24, 24),
    (31, 32),
    (32, 32),
    (32, 48),
    (32, 64),
    (32, 96),
    (32, 128),
    (32, 256),
    (32, 512),
    (32, 768),
    (32, 1_024),
    (32, 1_536),
    (32, 2_048),
    (32, 4_096),
    (32, 8_192),
    (32, 16_384),
];

/// Where each request has one row.
const DEEPSEEK_WORDS: Classes = &[
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (8, 8),
    (16, 16),
    (24, 24),
    (32, 32),
];

/// The contracts of DeepSeek-V4-Flash that end below 16 rows, each with another build for 32. The
/// index's choice has that build from 9 rows on.
const V4_FEW: [&str; 8] = [
    "fp8_matmul1, drafter",
    "fp8_matmul3, drafter",
    "hyper_out_in",
    "fp8_matmul2, query and row",
    "fp8_matmul1, query",
    "fp8_groups",
    "fp8_matmul1, output",
    "fp8_matmul2, gate and up",
];

/// Those of DeepSeek-V4-Flash on one of four GPUs: a row a request, the steps over six draft
/// tokens, that of one request with five more, those of the drafter, and prompts in pieces.
const V4: Classes = &[
    (1, 1),
    (1, 6),
    (1, 7),
    (1, 12),
    (8, 8),
    (8, 48),
    (32, 32),
    (32, 128),
    (32, 192),
    (32, 512),
    (32, 1_024),
    (32, 2_048),
    (32, 4_096),
];

/// Where each request has one row.
const V4_WORDS: Classes = &[(1, 1), (8, 8), (32, 32)];

/// Its mixing up to 32 rows, and above by parts: 16 up to 1,024 rows, 4 from 2,048 on.
const V4_UP_TO_32: Classes = &[(1, 1), (1, 6), (1, 7), (1, 12), (8, 8), (32, 32)];

const V4_BY_16_PARTS: Classes = &[(8, 48), (32, 128), (32, 192), (32, 512), (32, 1_024)];

/// Without those of up to 32 rows: the index's choice has one build for them.
const V4_OVER_32: Classes = &[
    (8, 48),
    (32, 128),
    (32, 192),
    (32, 512),
    (32, 1_024),
    (32, 2_048),
];

/// The classes of the entries of contract `name` in the model with the classes `all`.
fn classes_of(name: &str, all: Classes) -> Classes {
    match name {
        // The mix of the streams has another contract above 32 rows, which goes by parts.
        "hyper_in" if all == V4 => V4_UP_TO_32,
        // The entry ends at 2,048 rows, `TO_2048` in the catalog says why.
        "entries_attention, blocks of 4" if all == V4 => &all[..12],
        _ if all == V4 && name.ends_with("_by_parts, 16") => V4_BY_16_PARTS,
        _ if all == V4 && name.ends_with("_by_parts, 4") => &all[11..],
        // At 4,096 rows they have builds of their own; the others go on with that of 2,048.
        "fp8_matmul2, query and row, 2048 rows"
        | "fp8_matmul2, gate and up, 2048 rows"
        | "fp8_matmul3, drafter, 2048 rows" => &all[11..12],
        _ if all == V4 && name.ends_with(", 4096 rows") => &all[12..],
        _ if all == V4 && name.starts_with("index_choice part ") => {
            match name.ends_with(", 32 rows") {
                true => &[(1, 12), (32, 32)],
                false => &[(1, 1), (1, 6), (1, 7), (8, 8)],
            }
        }
        _ if all == V4 && name.ends_with(", 32 rows") => &all[6..7],
        _ if all == V4 && name.ends_with(", 48 rows") => &all[5..6],
        _ if all == V4 && name.ends_with(", 128 rows") => &all[7..8],
        _ if all == V4 && name.ends_with(", 192 rows") => &all[8..9],
        _ if all == V4 && name.ends_with(", 512 rows") => &all[9..10],
        _ if all == V4 && name.ends_with(", 1024 rows") => &all[10..11],
        _ if all == V4 && name.ends_with(", 2048 rows") => &all[11..],
        _ if all == V4 && name.starts_with("index_choice_many part ") => V4_OVER_32,
        // Attention over entries by a plan of parts up to 192 rows, and over unpacked rows from 512
        // on; over chosen entries from 1,024 on, those at once and longer steps in four pieces.
        "entries_attention, blocks of 128" if all == V4 => &all[..9],
        "chosen_attention" if all == V4 => &all[..10],
        "prompt_chosen_at_once" if all == V4 => &all[10..11],
        "prompt_chosen" if all == V4 => &all[11..],
        _ if all == V4 && name.starts_with("prompt_") => &all[9..],
        _ if all == V4 && V4_FEW.contains(&name) => &all[..5],
        // Of a block each of the six rows gives logits, as each row of a word does.
        "every_logits" if all == V4 => &[(1, 1), (1, 6), (8, 8), (8, 48), (32, 32), (32, 192)],
        _ if all == V4 && (name.starts_with("every_") || name == "feed, every row") => V4_WORDS,
        // Of the drafter alone: the block of six rows a request.
        "query_and_block" | "block_attention" => &[(1, 6), (8, 48), (32, 192)],
        // The experts of the live rows go in the experts' order from 2 rows on.
        "halved_experts" => &all[..1],
        "halved_sorted_experts" => &all[1..21],
        // On wider tiles from 1,024 rows on.
        "halved_wide_experts" => &all[21..],
        // With the router in one unit from 2 to 96 rows: of 128 it is no quicker.
        "routed_experts" => &all[1..17],
        // One product for the queries and the latent up to 512 rows, and behind it the launch that
        // reads their one row.
        "query_and_latent" | "latent_in_apart" => &all[..20],
        "query" | "latent_and_key" | "latent_in" if all == DEEPSEEK => &all[20..],
        "every_logits" | "every_sampler" if all == DEEPSEEK => DEEPSEEK_WORDS,
        // With prompts in pieces a request with more than 512 rows goes another way.
        "latent_split" => &all[..18],
        "latent_rows" => &all[18..],
        // Of one row that emits there is nothing to gather. Where prompts go in word by word one
        // row may emit nothing.
        "head_rows" | "logits" | "sampler" if all != V4 => &all[1..],
        _ => all,
    }
}

/// `all` as step sizes, rising as an application names them: a place of the entries may have some
/// behind the others.
fn rising(all: Classes) -> Vec<BatchBucketWire> {
    all.iter()
        .map(|(rows, steps)| BatchBucketWire {
            requests: *rows,
            tokens: *steps,
        })
        .collect()
}

/// Each model: its contracts, its catalog, and the classes of its entries.
fn models() -> [(&'static str, NamedEntries, KernelCatalogWire, Classes); 2] {
    [
        (
            "vocab_102400",
            vocab_102400::by_contract(DEEPSEEK_V2_KERNELS),
            vocab_102400::catalog_for(KernelChoice {
                classes: &rising(DEEPSEEK),
                ..DEEPSEEK_V2_KERNELS
            }),
            DEEPSEEK,
        ),
        (
            "vocab_129280",
            vocab_129280::by_contract(&DEEPSEEK_V4, DEEPSEEK_V4_BLOCK),
            vocab_129280::catalog_for(1, &DEEPSEEK_V4, &[], DEEPSEEK_V4_BLOCK),
            V4,
        ),
    ]
}

#[test]
fn no_contract_of_a_model_has_a_fault() {
    for (model, contracts, ..) in models() {
        for (name, entries) in contracts {
            assert_eq!(entries.err(), None, "{model} {name}");
        }
    }
}

/// Nor does one offer a size of which its contract can not be made: a catalog is laid out without
/// asking.
#[test]
fn no_contract_of_a_model_is_offered_at_a_size_that_it_refuses() {
    for (model, _, catalog, _) in models() {
        assert_eq!(catalog.unmade(), [], "{model}");
    }
}

/// A plan asks by class and operations, so each contract has one entry for each class of its model,
/// and no two entries one name.
#[test]
fn each_contract_has_one_entry_for_each_class_of_its_model() {
    for (model, contracts, catalog, all) in models() {
        let names: BTreeSet<&str> = catalog.entries.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(names.len(), catalog.entries.len(), "{model}: {names:?}");
        for (name, entries) in contracts {
            let entries = entries.expect("no fault");
            let mut classes: Vec<_> = entries
                .iter()
                .flat_map(|e| &e.covers.buckets)
                .map(|c| (c.requests, c.tokens))
                .collect();
            classes.sort_unstable();
            assert_eq!(classes, classes_of(name, all), "{model} {name}");
            assert!(
                entries.iter().all(|e| e.covers.target == TARGET),
                "{model} {name}"
            );
        }
    }
}

/// **Every catalog of this crate, by its name**, for one who asks something of every contract: for
/// a vocabulary of 128,256 tokens by the choice `of_128256`, for one of 102,400 by `of_102400` and
/// for one of 129,280 at the step sizes `of_129280` with so many rows in a block of its drafter. A
/// new one stands here too: a test counts the functions of that name in the sources.
fn all(
    of_128256: KernelChoice<'_>,
    of_102400: KernelChoice<'_>,
    of_129280: (&[BatchBucketWire], u64),
) -> Vec<(&'static str, KernelCatalogWire)> {
    vec![
        ("vocab_128256", catalog_for(1, of_128256)),
        ("vocab_102400", vocab_102400::catalog_for(of_102400)),
        (
            "vocab_129280",
            vocab_129280::catalog_for(1, of_129280.0, &[], of_129280.1),
        ),
    ]
}

/// Each model's catalog is in that list, whole.
#[test]
fn every_models_catalog_is_in_the_list_of_all() {
    let all = all(
        LLAMA_KERNELS,
        DEEPSEEK_V2_KERNELS,
        (&DEEPSEEK_V4, DEEPSEEK_V4_BLOCK),
    );
    let ids = |c: &KernelCatalogWire| c.entries.iter().map(|e| e.id.clone()).collect::<Vec<_>>();
    for (model, _, catalog, _) in models() {
        let (_, listed) = all
            .iter()
            .find(|(name, _)| *name == model)
            .unwrap_or_else(|| panic!("{model} is not in the list"));
        assert_eq!(ids(listed), ids(&catalog), "{model}");
    }
    assert!(all.iter().all(|(_, c)| !c.entries.is_empty()));
}

/// No catalog is left out of that list: it is as long as the sources have functions `catalog` and
/// `catalog_for`.
#[test]
fn every_catalog_of_the_sources_is_in_the_list_of_all() {
    fn catalogs(at: &Path) -> usize {
        if at.is_file() {
            let text = std::fs::read_to_string(at).expect("a source");
            return text
                .lines()
                .map(str::trim_start)
                .filter(|l| {
                    l.starts_with("pub fn catalog()") || l.starts_with("pub fn catalog_for(")
                })
                .count();
        }
        std::fs::read_dir(at)
            .expect("a folder")
            .map(|e| catalogs(&e.expect("an entry").path()))
            .sum()
    }
    let in_sources = catalogs(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"));
    let all = all(
        LLAMA_KERNELS,
        DEEPSEEK_V2_KERNELS,
        (&DEEPSEEK_V4, DEEPSEEK_V4_BLOCK),
    );
    let names: BTreeSet<_> = all.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        (names.len(), all.len()),
        (in_sources, in_sources),
        "{names:?}"
    );
}

/// An entry of a product has its name from its list of builds and its sizes from a row of the text,
/// which are two numbers in the catalog. Here each name with the sizes that the model's
/// configuration gives: the values out and the values in of each weight.
#[test]
fn each_product_has_the_sizes_of_its_name() {
    type Weights = &'static [[u64; 2]];
    // DeepSeek's shared experts are two more of the routed ones, so they have no product of their
    // own.
    let deepseek: [(&str, Weights); 9] = [
        (
            "lt_dsv2_q_kv_cat",
            &[[16 * (128 + 64), 2048], [512 + 64, 2048]],
        ),
        ("lt_dsv2_q", &[[16 * (128 + 64), 2048]]),
        ("lt_dsv2_kv_a", &[[512 + 64, 2048]]),
        ("lt_dsv2_o", &[[2048, 16 * 128]]),
        ("lt_dsv2_gate_up_cat", &[[10_944, 2048], [10_944, 2048]]),
        ("lt_dsv2_down", &[[2048, 10_944]]),
        ("lt_dsv2_router_f32", &[[64, 2048]]),
        ("lt_dsv2_head", &[[102_400, 2048]]),
        ("lt_dsv2_head_emitting", &[[102_400, 2048]]),
    ];
    let catalog = vocab_102400::catalog_for(DEEPSEEK_V2_KERNELS);
    // The latent attention has its name from such a list too, and is no product alone.
    let product = |e: &&KernelEntryWire| e.covers.ops.iter().all(|op| op.op == "coral/matmul");
    let products = catalog.entries.iter().filter(product);
    let sizes = |e: &KernelEntryWire| {
        let words = |op: &OpPatternWire| match op.words[..] {
            [WordRuleWire::Is(1), WordRuleWire::Is(out), WordRuleWire::Is(from), WordRuleWire::Is(format)] =>
            {
                // Two results are stored in f32, which is format 1: the logit of the shared
                // expert's gate, and a router's.
                let f32 = e.id.ends_with("shared_gate") || e.id.ends_with("router_f32");
                assert_eq!(
                    (op.op.as_str(), format),
                    ("coral/matmul", u64::from(f32)),
                    "{}",
                    e.id
                );
                [out, from]
            }
            _ => panic!("{}: {:?}", e.id, op.words),
        };
        e.covers.ops.iter().map(words).collect::<Vec<_>>()
    };
    let said: BTreeSet<_> = products.map(|e| (e.id.clone(), sizes(e))).collect();
    assert_eq!(
        said,
        deepseek
            .iter()
            .map(|(list, all)| (format!("coral.h100/{list}"), all.to_vec()))
            .collect()
    );
}

/// Each norm of a catalog has its model's width and epsilon, 1 / 1,000,000: a text has rows of
/// several models, and one of the others takes the same buffers. The last rows are a gather of the
/// last norm's values, and the launch that stores a latent has its norm. Qwen3.6 norms its heads
/// too: 128 values, and 256 of a query or a key.
#[test]
fn each_norm_has_the_width_of_its_model() {
    let deepseek = [
        ("norm", 2048),
        ("latent_in", 512),
        ("latent_in", 512),
        ("latent_in_apart", 512),
        ("latent_in_apart", 512),
        ("add_norm", 2048),
        ("head_rows", 2048),
    ];
    let contracts = vocab_102400::by_contract(DEEPSEEK_V2_KERNELS);
    let mut said = vec![];
    for (name, entries) in contracts {
        let ops = entries
            .expect("no fault")
            .into_iter()
            .flat_map(|e| e.covers.ops);
        for op in ops.filter(|op| op.op.starts_with("coral/rms-norm")) {
            let [_, WordRuleWire::Is(width), WordRuleWire::Is(1), WordRuleWire::Is(1_000_000), WordRuleWire::Is(0)] =
                op.words[..]
            else {
                panic!("{name}: {:?}", op.words)
            };
            said.push((name, width));
        }
    }
    assert_eq!(said, deepseek);
}

/// **The classes of pieces have contracts of their own**: each contract that follows from the rows
/// of a step alone is written at 512 and at 2,048 rows, and says something else there than at 8.
/// What the products say is in `products.rs`, the cache write in `wide_pages.rs`.
#[test]
fn each_class_of_pieces_has_contracts_of_its_own() {
    use coral_kernel_h100::contracts::rows::{
        embed, experts, gate, norm_plus_one, norm_rotary, silu_and_mul,
    };
    macro_rules! said {
        ($($contract:path, $nth:literal);+) => {
            [$({
                use $contract as contract;
                let at = |rows| contract::variant($nth, ParamIxWire(0), rows).and_then(|row| row.contract());
                (stringify!($contract), [8, 512, 2048].map(|rows| format!("{:?}", at(rows).expect("a contract"))))
            }),+]
        };
    }
    for (name, [few, middle, most]) in said![
        embed::embed, 2; norm_plus_one::norm_plus_one, 0; norm_plus_one::add_norm_plus_one, 0; silu_and_mul::silu_and_mul, 1;
        gate::recurrent_norm, 0; norm_rotary::norm_rotary, 0; gate::attention_gate, 0; gate::shared_expert_add, 0; experts::router_bf16, 0
    ] {
        assert!(few != middle && middle != most && few != most, "{name}");
    }
}

/// **A catalog lists the classes that its application names**, here at all of its entries.
#[test]
fn each_catalog_names_the_classes_of_its_plans() {
    for (model, _, catalog, all) in models() {
        let [list] = &catalog.batch_buckets[..] else {
            panic!("{model}: one list, for one GPU")
        };
        let classes: Vec<_> = list
            .buckets
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect();
        assert_eq!((list.devices, &classes[..]), (1, all), "{model}");
    }
}

/// Step sizes far past those of any application, each with a row a request or with up to 32
/// requests in pieces: a kernel that a target of tomorrow takes at one of them is offered there
/// only if its contract can be made.
fn wide() -> Vec<BatchBucketWire> {
    let class = |requests, tokens| BatchBucketWire { requests, tokens };
    let decode = [1, 2, 3, 4, 7, 8, 16, 24, 32].map(|n| class(n, n));
    let pieces = [
        64, 96, 128, 256, 512, 768, 1_024, 1_280, 1_536, 2_048, 3_072, 4_095, 4_096, 5_120, 6_144,
        8_191, 8_192, 12_288, 16_383, 16_384,
    ];
    decode
        .into_iter()
        .chain(pieces.map(|n| class(32, n)))
        .collect()
}

/// The end of one is the last size at which it can be made, and not a round number below.
#[test]
fn the_window_attention_is_offered_up_to_its_last_size() {
    let sizes = [16_251, 16_252].map(|tokens| BatchBucketWire {
        requests: 32,
        tokens,
    });
    let all = vocab_129280::by_contract(&sizes, DEEPSEEK_V4_BLOCK);
    let (_, entries) = all
        .into_iter()
        .find(|(name, _)| *name == "window_attention")
        .expect("the contract");
    let entries = entries.expect("no fault");
    assert_eq!(entries[0].covers.buckets, sizes[..1]);
    let KernelBuild::OfText(text) = &entries[0].build else {
        panic!("an entry of a text");
    };
    assert_eq!((text.made)(sizes[0]), Ok(()));
    assert!((text.made)(sizes[1]).is_err());
}

/// What no catalog of `contracts` may offer at the sizes [`wide`]: each fault with its contract.
fn offered_in_vain(contracts: NamedEntries) -> Vec<String> {
    let mut out = vec![];
    for (name, entries) in contracts {
        match entries {
            Err(why) => out.push(format!("{name} {why}")),
            Ok(entries) => {
                let of = KernelCatalogWire {
                    entries,
                    ..KernelCatalogWire::default()
                };
                out.extend(
                    of.unmade()
                        .iter()
                        .map(|(id, at, why)| format!("{name}, {id} at {at:?}: {why}")),
                );
            }
        }
    }
    out
}

/// **No kernel is offered at a size of which nothing can be made, whatever sizes an application
/// has.** Its entry says where it ends, with the reason.
#[test]
fn an_entry_says_where_its_kernel_ends() {
    let classes = &wide();
    let of = [
        (
            "vocab_128256",
            coral_kernel_h100::catalog::by_contract(KernelChoice {
                classes,
                ..LLAMA_KERNELS
            }),
        ),
        (
            "vocab_102400",
            vocab_102400::by_contract(KernelChoice {
                classes,
                ..DEEPSEEK_V2_KERNELS
            }),
        ),
        (
            "vocab_129280",
            vocab_129280::by_contract(classes, DEEPSEEK_V4_BLOCK),
        ),
    ];
    let mut all = vec![];
    for (model, contracts) in of {
        all.extend(
            offered_in_vain(contracts)
                .into_iter()
                .map(|why| format!("VAIN {model} {why}")),
        );
    }
    assert!(all.is_empty(), "{} sizes\n{}", all.len(), all.join("\n"));
}
