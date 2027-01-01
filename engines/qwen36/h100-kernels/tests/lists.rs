//! The lists of kernels of the three servers of Qwen3.6-35B-A3B on one H100: every contract is
//! written, each entry has a name of its own and covers the step sizes that its server asks, and
//! the lists agree where the checkpoints do.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_qwen36_h100_kernels::{bf16, fp8, fp8_with_drafts};
mod needs;
use coral_kernel_h100::catalog::by_vocab::{vocab_248320, NamedEntries};
use coral_kernel_h100::catalog::TARGET;
use coral_kernel_h100::declared::table_digest_of;
use coral_kernel_h100::contracts::rows::experts_folded_sorted::folded_sorted_experts;
use coral_kernel_h100::pools::{STATES_113, STATES_241};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::family::KernelChoice;
use needs::{need, policy, FP8_DRAFTS_KERNELS, FP8_KERNELS, PREV, QWEN36, REQUESTS, ROWS};
use std::collections::BTreeSet;

/// The classes of a contract: the most requests of each, and the most rows.
type Classes = &'static [(u64, u64)];

/// The contracts of Qwen3.6 that end at 8 rows: the experts built for few rows, and the FP8
/// checkpoint's dense products, which have another kernel for more.
const UP_TO_8: [&str; 4] = [
    "few_rows_experts_034",
    "fp8_recurrent_in",
    "fp8_attention_in",
    "fp8_layer_out",
];

/// Those that begin after 8 rows: that other kernel's.
const FROM_32: [&str; 3] = [
    "fp8_recurrent_in_many",
    "fp8_attention_in_many",
    "fp8_layer_out_many",
];

/// Those with no entry for prompts in pieces: they take one row a request, or give a token for
/// every row.
const ONE_ROW_ONLY: [&str; 5] = [
    "conv_step",
    "gated_delta_step",
    "split_kv",
    "every_logits",
    "every_sampler",
];

/// Those for prompts in pieces alone.
const PIECES_ONLY: [&str; 3] = ["conv_runs", "gated_delta_runs", "flash_rows"];

/// The classes of Qwen3.6: a row a request, and prompts in pieces.
const QWEN: Classes = &[
    (1, 1),
    (2, 2),
    (4, 4),
    (8, 8),
    (32, 32),
    (32, 512),
    (32, 2048),
];

/// Those of its FP8 checkpoint.
const QWEN_FP8: Classes = &[
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (7, 7),
    (8, 8),
    (16, 16),
    (24, 24),
    (32, 32),
    (32, 64),
    (32, 96),
    (32, 512),
    (32, 768),
    (32, 1024),
    (32, 1280),
    (32, 2048),
    (32, 4096),
    (32, 6144),
    (32, 8192),
    (32, 12_288),
    (32, 16_384),
];

/// Those of its server with speculative decoding, by their rows.
const SPECULATIVE_CLASSES: [(u64, u64); 20] = [
    (1, 4),
    (2, 8),
    (4, 16),
    (8, 32),
    (32, 32),
    (16, 64),
    (32, 64),
    (24, 96),
    (32, 96),
    (32, 128),
    (32, 512),
    (32, 768),
    (32, 1024),
    (32, 1280),
    (32, 2048),
    (32, 4096),
    (32, 6144),
    (32, 8192),
    (32, 12_288),
    (32, 16_384),
];

/// Those of them with draft tokens, those with one token a request, and those with prompts.
const DRAFT_CLASSES: [(u64, u64); 7] = [
    (1, 4),
    (2, 8),
    (4, 16),
    (8, 32),
    (16, 64),
    (24, 96),
    (32, 128),
];

const ONE_TOKEN_EACH: [(u64, u64); 1] = [(32, 32)];

const PROMPTS: [(u64, u64); 12] = [
    (32, 64),
    (32, 96),
    (32, 512),
    (32, 768),
    (32, 1024),
    (32, 1280),
    (32, 2048),
    (32, 4096),
    (32, 6144),
    (32, 8192),
    (32, 12_288),
    (32, 16_384),
];

/// The classes of the entries of contract `name` in the model with the classes `all`.
fn classes_of(name: &str, all: Classes) -> Classes {
    let a_row_each = all
        .iter()
        .filter(|(requests, rows)| requests == rows)
        .count();
    match name {
        // Of one row that emits there is nothing to gather. Where prompts go in word by word one
        // row may emit nothing.
        "head_rows" | "logits" | "sampler" => &all[1..],
        "flash_split" => &all[..12],
        "flash_rows" if all == QWEN_FP8 => &all[12..],
        // Nine choices a row go in the experts' order from 8 rows on.
        "folded_experts_fp8" => &all[..5],
        "folded_sorted_experts_fp8" => &all[5..10],
        "folded_many_experts_fp8" => &all[10..],
        _ if FROM_32.contains(&name) => &all[6..],
        _ if UP_TO_8.contains(&name) && name.starts_with("fp8") => &all[..6],
        _ if UP_TO_8.contains(&name) => &all[..a_row_each - 1],
        _ if ONE_ROW_ONLY.contains(&name) => &all[..a_row_each],
        _ if PIECES_ONLY.contains(&name) => &all[a_row_each..],
        _ => all,
    }
}

/// The contracts of Qwen3.6's 16-bit checkpoint, with the one that its FP8 checkpoint does not
/// share.
fn with_the_fold() -> NamedEntries {
    let mut all = bf16::by_contract(&QWEN36);
    all.push(("folded_experts", vocab_248320::folded(&QWEN36)));
    all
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
            "bf16",
            with_the_fold(),
            bf16::catalog_for(&rising(QWEN)),
            QWEN,
        ),
        (
            "fp8",
            fp8::by_contract(FP8_KERNELS),
            fp8::catalog_for(FP8_KERNELS),
            QWEN_FP8,
        ),
    ]
}

#[test]
fn no_contract_of_a_model_has_a_fault() {
    for (model, contracts, catalog, _) in models() {
        for (name, entries) in contracts {
            assert_eq!(entries.err(), None, "{model} {name}");
        }
        assert_eq!(catalog.unmade(), [], "{model}");
    }
}

/// A step has draft tokens where each request has four rows, its last token and three more: none of
/// the server without them.
#[test]
fn a_step_with_four_rows_a_request_has_draft_tokens() {
    let has = |all: &[BatchBucketWire]| {
        all.iter()
            .filter(|c| fp8_with_drafts::has_drafts(**c))
            .map(|c| (c.requests, c.tokens))
            .collect::<Vec<_>>()
    };
    assert_eq!(has(FP8_KERNELS.classes), []);
    let drafts = [
        (1, 4),
        (2, 8),
        (4, 16),
        (8, 32),
        (16, 64),
        (24, 96),
        (32, 128),
    ];
    assert_eq!(has(FP8_DRAFTS_KERNELS.classes), drafts);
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

/// The experts of a few rows have a build for each class: vLLM's tile for its most rows
/// (`tiles/q36_bf16_tp1.tiles`: 1 to 3, 4 to 6, 7 to 12).
#[test]
fn each_class_has_the_experts_tile_of_its_rows() {
    let all = bf16::by_contract(&QWEN36);
    let (_, entries) = all
        .into_iter()
        .find(|(name, _)| *name == "few_rows_experts_034")
        .expect("the experts");
    let entries = entries.expect("no fault");
    let most = |e: &KernelEntryWire| e.covers.buckets.last().map_or(0, |c| c.tokens);
    let said: Vec<_> = entries.iter().map(|e| (most(e), e.id.as_str())).collect();
    let want = [
        (2, "m16_n32_k64_g1_w4_s4"),
        (4, "m16_n32_k64_g1_w4_s3"),
        (8, "m16_n128_k128_g1_w8_s3"),
    ]
    .map(|(rows, tile)| (rows, format!("coral.h100/q36_bf16_up_naive_{tile}")));
    assert_eq!(said, want.each_ref().map(|(rows, id)| (*rows, id.as_str())));
}

/// What `entry` builds for a step of `class`, where each operation reads what `body`, of the
/// contract's own text, says.
fn built_for(entry: &KernelEntryWire, body: &[BodyNodeWire], class: BatchBucketWire) -> BuiltWire {
    let node = |operand: &OperandWire| match operand {
        OperandWire::Input(port) => NodeIdWire {
            base: NodeIxWire(1000 + port),
            sub: 0,
        },
        // A row goes on from what the same operation gave the row before, or the rows before.
        OperandWire::Body(n)
        | OperandWire::Carry { body: n, .. }
        | OperandWire::Extended { body: n, .. } => NodeIdWire {
            base: NodeIxWire(100 + body[*n as usize].op),
            sub: 0,
        },
    };
    let ops = &entry.covers.ops;
    let is = |word: &WordRuleWire| {
        if let WordRuleWire::Is(n) = word {
            *n
        } else {
            panic!("{word:?}")
        }
    };
    let words: Vec<Vec<u64>> = ops
        .iter()
        .map(|op| op.words.iter().map(is).collect())
        .collect();
    let named: Vec<_> = ops
        .iter()
        .zip(&words)
        .map(|(op, words)| (op.op.as_str(), &words[..]))
        .collect();
    let policy = policy(&named);
    let mut need = need(&policy, class);
    need.ops = (0..)
        .zip(ops)
        .map(|(i, op)| NeedOpWire {
            node: NodeIdWire {
                base: NodeIxWire(100 + i),
                sub: 0,
            },
            mode: op.mode,
            steps: op.steps,
            inputs: body
                .iter()
                .find(|n| n.op == i)
                .expect("in the body")
                .args
                .iter()
                .map(node)
                .collect(),
            op: i,
            len: is(&op.len),
        })
        .collect();
    assert!(entry.covers.matches(&need), "{}", entry.id);
    entry
        .build
        .of(&need)
        .unwrap_or_else(|e| panic!("{}: {e}", entry.id))
}

/// What each of `entries` launches in event `event`, at each class: its rows and the launch digest.
/// An entry is asked for its contract as a plan does, by what the contract's own `body` says that
/// its operations read.
fn launched(
    entries: Vec<KernelEntryWire>,
    body: &[BodyNodeWire],
    event: usize,
) -> Vec<(u64, Vec<u8>)> {
    let each = |e: &KernelEntryWire| -> Vec<_> {
        let said = |c: &BatchBucketWire| {
            (
                c.tokens,
                built_for(e, body, *c).contract.events[event].launches[0]
                    .digest
                    .clone(),
            )
        };
        e.covers.buckets.iter().map(said).collect()
    };
    entries.iter().flat_map(each).collect()
}

/// The experts in their order have a build for each class too: vLLM's tile for 7 to 12 rows, for 29
/// to 40, for 385 to 768 and for 1,793 to 2,560. Every tile is right at every size, so an exchange
/// would only be slow, and the entries have names of their own. So the tile's product with gate and
/// up is asked for by its launch, the fourth: the first one writes the choices.
#[test]
fn each_class_of_pieces_has_the_experts_tile_of_its_rows() {
    let tile = |build: &str| {
        table_digest_of(build)
            .expect("a build of the table")
            .to_vec()
    };
    let folded = [
        (8, "m16_n128_k128_g1_w8_s3"),
        (32, "m16_n32_k128_g1_w4_s2"),
        (512, "m32_n128_k128_g1_w8_s3"),
        (2048, "m128_n128_k64_g16_w8_s3"),
    ]
    .map(|(rows, name)| (rows, tile(&format!("q36_bf16_up_k9_{name}"))));
    let body =
        folded_sorted_experts::variant(1, ROWS, 512, REQUESTS, 32).and_then(|row| row.contract());
    let body = body.expect("the contract").body;
    let ordered = vocab_248320::folded(&QWEN36)
        .expect("no fault")
        .into_iter()
        .filter(|e| e.covers.buckets[0].tokens >= 8)
        .collect();
    assert_eq!(launched(ordered, &body, 3), folded);
}

/// **A server that tries draft tokens has the plain server's contracts at each step without a draft
/// token, and beside them those of its seven steps with draft tokens.** Each contract has one entry
/// for each class that it takes. By name, what it has beside the plain server's catalog and what it
/// leaves out.
#[test]
fn the_speculative_server_has_one_entry_for_each_class() {
    let catalog = fp8_with_drafts::catalog_for(FP8_DRAFTS_KERNELS);
    let mut ids = BTreeSet::new();
    let twice: Vec<&str> = catalog
        .entries
        .iter()
        .map(|e| e.id.as_str())
        .filter(|id| !ids.insert(*id))
        .collect();
    assert!(twice.is_empty(), "two entries of one name: {twice:?}");
    let mut names = vec![];
    for (name, entries) in fp8_with_drafts::by_contract(FP8_DRAFTS_KERNELS) {
        let entries = entries.unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut classes: Vec<_> = entries
            .iter()
            .flat_map(|e| &e.covers.buckets)
            .map(|c| (c.requests, c.tokens))
            .collect();
        // An entry a build, so a contract with several does not name its sizes in their order.
        classes.sort_unstable_by_key(|(rows, steps)| (*steps, *rows));
        let split = [&ONE_TOKEN_EACH[..], &PROMPTS[..3]].concat();
        // From 8,192 rows on the experts' two products are this project's own.
        let long = SPECULATIVE_CLASSES.partition_point(|c| c.1 < 8_192);
        let want: &[(u64, u64)] = match name {
            "conv_drafts" | "gated_delta_drafts" | "flash_drafts" => &DRAFT_CLASSES,
            "conv_runs" | "gated_delta_runs" => &PROMPTS[..1],
            "conv_beside" | "gated_delta_beside" => &PROMPTS[1..],
            "flash_split" => &split,
            "flash_rows" => &PROMPTS[3..],
            _ if ONE_ROW_ONLY.contains(&name) => &ONE_TOKEN_EACH,
            "folded_experts_fp8" => &SPECULATIVE_CLASSES[..1],
            _ if UP_TO_8.contains(&name) => &SPECULATIVE_CLASSES[..2],
            "folded_sorted_experts_fp8" => &SPECULATIVE_CLASSES[1..7],
            "folded_many_experts_fp8" => &SPECULATIVE_CLASSES[7..long],
            "experts_in_two_fp8" => &SPECULATIVE_CLASSES[long..],
            _ if FROM_32.contains(&name) => &SPECULATIVE_CLASSES[2..],
            _ => &SPECULATIVE_CLASSES,
        };
        assert_eq!(classes, want, "{name}");
        names.push(name);
    }
    let plain: Vec<_> = fp8::by_contract(FP8_KERNELS)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    let only = |a: &[&'static str], b: &[&'static str]| {
        a.iter()
            .copied()
            .filter(|name| !b.contains(name))
            .collect::<BTreeSet<_>>()
    };
    let of_drafts = [
        "experts_in_two_fp8",
        "conv_drafts",
        "gated_delta_drafts",
        "flash_drafts",
        "conv_beside",
        "gated_delta_beside",
    ];
    assert_eq!(only(&names, &plain), of_drafts.into());
    // The token that goes from step to step on the GPU.
    assert_eq!(
        only(&plain, &names),
        only(&plain, &names)
            .into_iter()
            .filter(|name| *name == "feed")
            .collect()
    );
    let [list] = &catalog.batch_buckets[..] else {
        panic!("one list, for one GPU")
    };
    let classes: Vec<_> = list
        .buckets
        .iter()
        .map(|c| (c.requests, c.tokens))
        .collect();
    assert_eq!((list.devices, classes), (1, SPECULATIVE_CLASSES.to_vec()));
}

/// **At a step without a draft token it has the plain server's own entries**, by their names, but
/// for the recurrent layers at a token of each request: no step writes a state over the one that it
/// began with here.
#[test]
fn a_step_without_draft_tokens_is_the_plain_servers() {
    let at = |c: &KernelCatalogWire, class: (u64, u64)| {
        let here = |e: &&KernelEntryWire| {
            e.covers
                .buckets
                .iter()
                .any(|c| (c.requests, c.tokens) == class)
        };
        c.entries
            .iter()
            .filter(here)
            .map(|e| e.id.clone())
            .collect::<BTreeSet<_>>()
    };
    let (plain, speculative) = (
        fp8::catalog_for(FP8_KERNELS),
        fp8_with_drafts::catalog_for(FP8_DRAFTS_KERNELS),
    );
    for class in SPECULATIVE_CLASSES
        .into_iter()
        .filter(|c| !DRAFT_CLASSES.contains(c))
    {
        let (had, has) = (at(&plain, class), at(&speculative, class));
        let more = has.difference(&had).count();
        // Beside draft tokens the two recurrent layers have contracts of their own, and the head
        // the long list's build; from 8,192 rows on the experts have theirs.
        let beside = PROMPTS[1..].contains(&class);
        assert_eq!(
            more,
            if beside {
                3 + usize::from(class.1 >= 8_192)
            } else if ONE_TOKEN_EACH.contains(&class) {
                2
            } else {
                0
            },
            "{class:?}"
        );
        // The two that write over the old state, and the word that the GPU feeds.
        let fed = "coral.h100/ind_2e3ec014_sm90";
        let less: Vec<_> = had.difference(&has).filter(|id| **id != fed).collect();
        assert_eq!(less.len(), more, "{class:?}: {less:?}");
    }
}

/// **From 32 rows on each of the three FP8 products runs the build that DeepGEMM's rule names for
/// the rows of the step**, as vLLM does, in the model's steps and in the passes of the draft model:
/// at 128 rows too, a size that the plain server does not have. Passes of 16 and 24 rows run the
/// build of 32, as the plain server's steps do, where the rule names kernels of the other form.
/// Planted: the build of the next smaller step is refused at 64, 96 and 128 rows.
#[test]
fn each_product_of_draft_steps_has_the_build_of_its_rows() {
    let table = include_str!("../../../../std/kernels/h100/kernels/sm90-fp8-linear/picks.txt");
    let rule: Vec<(&str, u64, u64)> = table
        .lines()
        .filter(|l| l.starts_with("dg1d2d_"))
        .map(|l| {
            let [name, from, to] = l.split(' ').collect::<Vec<_>>()[..] else {
                panic!("{l}")
            };
            (name, from.parse().expect("rows"), to.parse().expect("rows"))
        })
        .collect();
    let right = |id: &str, rows: u64| {
        let build = id.strip_prefix("coral.h100/").expect("this crate's");
        // The list ends at 8,192 rows. Asked at 12,288 and 16,384 (`best` of
        // `tools/kbuild/deepgemm_sm90.py`), the rule names the build of 8,192 for each of the
        // three.
        let rows = if [12_288, 16_384].contains(&rows) {
            8_192
        } else {
            rows
        };
        rule.iter()
            .any(|(name, from, to)| *name == build && *from <= rows.max(32) && rows <= *to)
    };
    for (of, contracts) in [
        ("steps", fp8_with_drafts::by_contract(FP8_DRAFTS_KERNELS)),
        ("passes", fp8_with_drafts::passes(FP8_DRAFTS_KERNELS)),
    ] {
        for (name, entries) in contracts
            .into_iter()
            .filter(|(name, _)| FROM_32.contains(name))
        {
            let mut at: Vec<_> = entries
                .expect("no fault")
                .into_iter()
                .flat_map(|e| {
                    let id = e.id.clone();
                    e.covers
                        .buckets
                        .into_iter()
                        .map(move |c| (c.tokens, id.clone()))
                })
                .collect();
            at.sort_unstable();
            at.dedup();
            let wrong: Vec<_> = at.iter().filter(|(rows, id)| !right(id, *rows)).collect();
            assert!(wrong.is_empty(), "{of} {name}: {wrong:?}");
            let of_rows = |rows| {
                &at.iter()
                    .find(|x| x.0 == rows)
                    .expect("a step of so many rows")
                    .1
            };
            for (less, rows) in [(32, 64), (64, 96), (64, 128)] {
                assert!(
                    !right(of_rows(less), rows),
                    "{of} {name}: {rows} rows would run the build of {less}"
                );
            }
        }
    }
}

/// The draft model has two contracts of its own, with one entry each, for all its passes and for
/// the later ones, and each is built at every class. The later passes' word is one of the
/// vocabulary in every captured row, as the kernel of the next pass asks: the plain text of `feed`
/// says it of the live rows alone.
#[test]
fn the_draft_model_has_two_entries_of_its_own() {
    use coral_kernel_h100::contracts::rows::{draft_input, feed_token::feed};
    let feed = feed::variant(3, ROWS, 8, PREV, 32)
        .and_then(|row| row.contract())
        .expect("the contract")
        .body;
    let start = draft_input::mtp_in_fc::variant(0, ROWS, 8)
        .and_then(|row| row.contract())
        .expect("the contract")
        .body;
    let mut said = vec![];
    for (name, entries) in fp8_with_drafts::draft_model(FP8_DRAFTS_KERNELS) {
        let entries = entries.expect("no fault");
        let [entry] = &entries[..] else {
            panic!("{name}: {} entries", entries.len())
        };
        let classes: Vec<_> = entry
            .covers
            .buckets
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect();
        for class in &entry.covers.buckets {
            let first = name == "draft_start";
            let built = built_for(entry, if first { &start } else { &feed }, *class);
            // Both ends of the vocabulary, over the captured rows and not the live ones.
            let captured = [LinearWire {
                constant: class.tokens as i64,
                terms: vec![],
                stride_terms: vec![],
            }];
            let every = |f: &&AssertWire| matches!(f, AssertWire::AllHold { bounds, guards, .. } if bounds[..] == captured && guards.is_empty());
            let event = &built.contract.events[0];
            let facts = if first {
                &event.int_pre
            } else {
                &event.int_post
            };
            assert_eq!(
                facts.iter().filter(every).count(),
                2,
                "{name} at {class:?}: {facts:?}"
            );
        }
        said.push((name, entry.id.clone(), classes));
    }
    let later = [(1, 1), (2, 2), (4, 4), (8, 8), (16, 16), (24, 24), (32, 32)];
    let wide = [&later[..], &PROMPTS, &DRAFT_CLASSES].concat();
    let id = |name: &str| format!("coral.h100/{name}");
    assert_eq!(
        said,
        [
            ("draft_start", id("mtp_in_fc"), wide),
            ("feed_every_row", id("feed_word_every_row"), later.to_vec()),
        ]
    );
}

/// **Every kernel of a pass has one entry at each class it runs in**: the first pass behind each
/// class of the server of draft tokens, and the later ones, a row a request. The first behind a
/// token of each request has the size of a later one. No name and no operation stands there twice
/// for one class, and the experts and the FP8 products have the build of their rows.
#[test]
fn each_pass_of_the_draft_model_has_its_kernels() {
    let later = [(1, 1), (2, 2), (4, 4), (8, 8), (16, 16), (24, 24), (32, 32)];
    let all = [&later[..], &DRAFT_CLASSES, &PROMPTS].concat();
    let of_rows = |least: u64, most: u64| {
        all.iter()
            .copied()
            .filter(|c| least <= c.1 && c.1 <= most)
            .collect::<BTreeSet<_>>()
    };
    // Of a plain list all but the embedding and the recurrent layers, and what stops at 4 rows.
    let not_there = [
        "embed",
        "recurrent_in",
        "fp8_recurrent_in",
        "fp8_recurrent_in_many",
        "recurrent_rates",
        "conv_step",
        "gated_delta_step",
        "conv_runs",
        "gated_delta_runs",
        "recurrent_norm",
        // The head of a pass is its own, in FP8.
        "logits",
        "every_logits",
        // A pass picks its word by kernels of its own, and the model alone draws by the settings of
        // a request.
        "sampler",
        "every_sampler",
        // Behind long steps the first pass only keeps keys and values, so no pass attends from more
        // than 128 rows.
        "flash_rows",
    ];
    {
        let (passes, catalog) = (
            fp8_with_drafts::passes(FP8_DRAFTS_KERNELS),
            fp8_with_drafts::catalog_of_passes_for(FP8_DRAFTS_KERNELS),
        );
        let plain = fp8::by_contract(FP8_KERNELS);
        let (mut seen, mut names) = (BTreeSet::new(), vec![]);
        for (name, entries) in passes {
            let entries = entries.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut classes = BTreeSet::new();
            for e in &entries {
                for c in &e.covers.buckets {
                    assert!(
                        classes.insert((c.requests, c.tokens)),
                        "{name} twice at {c:?}"
                    );
                    // Two entries may cover the same and differ in the operation that has to stand
                    // behind it.
                    let of = &e.covers;
                    let covered = (
                        format!(
                            "{:?} {:?} {:?} {:?}",
                            of.ops, of.items, of.parts, of.followed_by
                        ),
                        c.requests,
                        c.tokens,
                    );
                    assert!(
                        seen.insert(covered),
                        "{name} covers at {c:?} what another does"
                    );
                }
            }
            let want: BTreeSet<_> = match name {
                "flash_drafts" => DRAFT_CLASSES.into(),
                "flash_split" => all
                    .iter()
                    .copied()
                    .filter(|c| !DRAFT_CLASSES.contains(c) && c.1 <= 512)
                    .collect(),
                "feed_every_row" | "every_fp8_head" | "every_draft_token" => later.into(),
                "folded_experts_fp8" => of_rows(1, 7),
                "folded_sorted_experts_fp8" => of_rows(8, 64),
                "folded_many_experts_fp8" => of_rows(65, 16_384),
                "fp8_attention_in" | "fp8_layer_out" => of_rows(1, 8),
                "fp8_attention_in_many" | "fp8_layer_out_many" => of_rows(16, 16_384),
                "head_rows" | "fp8_head" | "draft_token" => {
                    all.iter().copied().filter(|c| *c != (1, 1)).collect()
                }
                _ => all.iter().copied().collect(),
            };
            assert_eq!(classes, want, "{name}");
            names.push(name);
        }
        let ids: BTreeSet<&str> = catalog.entries.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids.len(), catalog.entries.len(), "{ids:?}");
        let plain: Vec<_> = plain
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| *name != "feed")
            .collect();
        let left_out: Vec<_> = plain.iter().filter(|name| !names.contains(name)).collect();
        assert_eq!(
            left_out,
            plain
                .iter()
                .filter(|name| not_there.contains(name))
                .collect::<Vec<_>>()
        );
        let own = [
            "draft_token",
            "every_draft_token",
            "fp8_head",
            "every_fp8_head",
        ];
        assert_eq!(
            own.map(|name| names.contains(&name)),
            [true; 4],
            "{names:?}"
        );
        // `mtp.fc` is a product in 16 bits, and the attention's output is one of the same sizes in
        // FP8.
        assert_eq!(
            ["layer_out", "draft_start"].map(|name| names.contains(&name)),
            [false, true],
            "{names:?}"
        );
        let [list] = &catalog.batch_buckets[..] else {
            panic!("one list, for one GPU")
        };
        assert_eq!(
            list.buckets
                .iter()
                .map(|c| (c.requests, c.tokens))
                .collect::<Vec<_>>(),
            SPECULATIVE_CLASSES
        );
    }
}

/// **All that reads or writes a state takes a store of one length** in a server, a longer one where
/// tokens are proposed. A plan builder refuses a kernel that takes another. A state is the last
/// three inputs of 8,192 channels in bf16, or a matrix of 128 by 128 numbers in f32 for each of 32
/// heads.
#[test]
fn every_store_has_one_length() {
    use coral_kernel_h100::contracts::rows::{recurrent_drafts, recurrent_runs, recurrent_step};
    const LIVE: ParamIxWire = ParamIxWire(0);
    macro_rules! body {
        ($nth:expr, $contract:path, $($size:expr),+) => {{
            use $contract as contract;
            contract::variant($nth, $($size),+).and_then(|row| row.contract()).expect("the contract").body
        }};
    }
    let bodies = [
        (
            "conv_step",
            49_152,
            body!(0, recurrent_step::conv_step, LIVE, 8),
        ),
        (
            "gated_delta_step",
            2_097_152,
            body!(0, recurrent_step::gated_delta_step, LIVE, 8),
        ),
        (
            "conv_runs",
            49_152,
            body!(
                0,
                recurrent_runs::conv_runs_step,
                LIVE,
                512,
                ParamIxWire(1),
                32
            ),
        ),
        (
            "gated_delta_runs",
            2_097_152,
            body!(
                0,
                recurrent_runs::gated_delta_prompt,
                LIVE,
                512,
                ParamIxWire(1),
                32
            ),
        ),
        (
            "conv_drafts",
            49_152,
            body!(
                0,
                recurrent_drafts::conv_drafts_step,
                LIVE,
                32,
                ParamIxWire(1),
                8
            ),
        ),
        (
            "gated_delta_drafts",
            2_097_152,
            body!(
                0,
                recurrent_drafts::gated_delta_drafts_step,
                LIVE,
                32,
                ParamIxWire(1),
                8
            ),
        ),
    ];
    let plain = &[
        "conv_step",
        "gated_delta_step",
        "conv_runs",
        "gated_delta_runs",
    ][..];
    let speculative = &[
        "conv_step",
        "gated_delta_step",
        "conv_runs",
        "conv_drafts",
        "gated_delta_runs",
        "gated_delta_drafts",
    ][..];
    for (states, contracts, bodies, takes) in [
        (STATES_113, bf16::by_contract(&QWEN36), &bodies[..], plain),
        (
            STATES_241,
            fp8_with_drafts::by_contract(FP8_DRAFTS_KERNELS),
            &bodies[..],
            speculative,
        ),
    ] {
        let mut said = vec![];
        for (name, entries) in contracts {
            let Some((_, state, body)) = bodies.iter().find(|(n, ..)| *n == name) else {
                continue;
            };
            for entry in entries.expect("no fault") {
                for class in &entry.covers.buckets {
                    let built = built_for(&entry, body, *class);
                    let store = built
                        .buffers
                        .iter()
                        .find(|b| b.role == "state")
                        .expect("the store");
                    assert_eq!(
                        store.bytes,
                        Some(states as u64 * state),
                        "{name} at {class:?}"
                    );
                }
            }
            said.push(name);
        }
        assert_eq!(said, takes);
    }
}

/// How the entries of the experts apart begin, by their first build.
const EXPERTS_APART: &str = "coral.h100/q36_bf16_up";

/// The folded experts have an entry for each class, one for 1 and 2 rows together. The FP8 catalog
/// has none of these, but contracts of its own. Each entry covers the operations of the experts
/// apart and of the shared expert after them, so a plan takes the fold. From 32 rows on the catalog
/// has no experts apart.
#[test]
fn the_folded_experts_cover_what_the_separate_ones_do() {
    let id = "coral.h100/moe_pick9";
    let of = |c: &KernelCatalogWire| {
        c.entries
            .iter()
            .filter(|e| e.id.starts_with(id))
            .cloned()
            .collect::<Vec<_>>()
    };
    let catalog = bf16::catalog_for(&rising(QWEN));
    let folded = of(&catalog);
    let most = |e: &KernelEntryWire| e.covers.buckets.last().map_or(0, |c| c.tokens);
    let rows: Vec<_> = folded.iter().map(|e| (e.id.as_str(), most(e))).collect();
    // From 8 rows on they are in the order, and a row without a request names no expert; without
    // the order it names the shared one alone.
    let build = |rows| {
        if rows < 8 {
            "kept_bf16_h2048_e256_k8"
        } else {
            "live_bf16_h2048_e256_k8"
        }
    };
    let want = [2, 4, 8, 32, 512, 2048].map(|rows| (format!("{id}_{}.r{rows}", build(rows)), rows));
    assert_eq!(rows, want.each_ref().map(|(id, rows)| (id.as_str(), *rows)));
    let fp8 = of(&fp8::catalog_for(FP8_KERNELS));
    // Its own fold: one entry for up to 7 rows, with the same first build as in 16 bits, and the
    // ordered one for 8, for 16 to 64 and for more.
    let live = |rows| format!("{id}_live_bf16_h2048_e256_k8.r{rows}");
    let want = [
        format!("{id}_kept_bf16_h2048_e256_k8"),
        live(8),
        live(64),
        live(4096),
    ];
    assert_eq!(fp8.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), want);
    assert!(fp8.iter().all(|e| e.covers.ops == fp8[0].covers.ops));
    let mut alone = vec![];
    for e in &folded {
        assert_eq!(e.covers.ops.len(), 14);
        assert_ne!(fp8[0].covers.ops, e.covers.ops);
        let apart = catalog
            .entries
            .iter()
            .find(|c| c.covers.buckets == e.covers.buckets && c.id.starts_with(EXPERTS_APART));
        match apart {
            Some(apart) => assert_eq!(apart.covers.ops[..], e.covers.ops[..7]),
            None => alone.push(most(e)),
        }
    }
    assert_eq!(alone, [32, 512, 2048]);
}

/// An entry of a product has its name from its list of builds and its sizes from a row of the text,
/// which are two numbers in the catalog. Here each name with the sizes that the model's
/// configuration gives: the values out and the values in of each weight.
#[test]
fn each_product_has_the_sizes_of_its_name() {
    type Weights = &'static [[u64; 2]];
    let qwen: [(&str, Weights); 10] = [
        (
            "lt_q36_qkvz",
            &[[(16 + 16 + 32) * 128, 2048], [32 * 128, 2048]],
        ),
        ("lt_q36_ba_dense", &[[32, 2048], [32, 2048]]),
        (
            "lt_q36_qkv",
            &[[2 * 16 * 256, 2048], [2 * 256, 2048], [2 * 256, 2048]],
        ),
        ("lt_q36_out", &[[2048, 16 * 256]]),
        ("lt_q36_router", &[[256, 2048]]),
        ("lt_q36_shared_gu", &[[512, 2048], [512, 2048]]),
        ("lt_q36_shared_down", &[[2048, 512]]),
        ("lt_q36_shared_gate", &[[1, 2048]]),
        ("lt_q36_head", &[[248_320, 2048]]),
        ("lt_q36_head_emitting", &[[248_320, 2048]]),
    ];
    let catalog = bf16::catalog_for(&rising(QWEN));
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
        qwen.iter()
            .map(|(list, all)| (format!("coral.h100/{list}"), all.to_vec()))
            .collect()
    );
}

/// Each norm of a catalog has its model's width and epsilon, 1 / 1,000,000: a text has rows of
/// several models, and one of the others takes the same buffers. The last rows are a gather of the
/// last norm's values, and the cache write stores the latent norm's. Qwen3.6 norms its heads too:
/// 128 values, and 256 of a query or a key.
#[test]
fn each_norm_has_the_width_of_its_model() {
    let qwen = [
        ("norm", 2048),
        ("recurrent_norm", 128),
        ("norm_rotary", 256),
        ("norm_rotary", 256),
        ("add_norm", 2048),
        ("head_rows", 2048),
    ];
    // On FP8 weights the norm in front of a layer rounds its row too, and a recurrent layer's norm
    // has a build for each number of rows a block.
    let qwen_fp8 = [
        &qwen[..1],
        &[
            ("add_norm_rounded", 2048),
            ("add_norm_rounded_by_row", 2048),
        ],
        &[qwen[1]; 3],
        &qwen[2..],
    ]
    .concat();
    for (contracts, want) in [
        (bf16::by_contract(&QWEN36), &qwen[..]),
        (fp8::by_contract(FP8_KERNELS), &qwen_fp8[..]),
    ] {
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
        assert_eq!(said, want);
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

/// The words of each operation `op` of `entry`, in their order.
fn words_of(entry: &KernelEntryWire, op: &str) -> Vec<Vec<u64>> {
    let word = |w: &WordRuleWire| match w {
        WordRuleWire::Is(n) => *n,
        other => panic!("{}: {other:?}", entry.id),
    };
    entry
        .covers
        .ops
        .iter()
        .filter(|o| o.op == op)
        .map(|o| o.words.iter().map(word).collect())
        .collect()
}

/// The FP8 checkpoint against the other: which contracts one has and the other has not. What the
/// checkpoint keeps in bf16 (`modules_to_not_convert`: the recurrent rates, the router, the head)
/// is in both, by listings of its own, but for the shared expert's gate: on FP8 weights that expert
/// runs among the routed ones, and one contract holds all of it. Its recurrent layers step in place
/// and end in vLLM's norm, and have texts for 4,096 rows and more.
#[test]
fn the_fp8_checkpoint_has_other_products_and_all_else_alike() {
    let ids = |all: NamedEntries| -> Vec<(&str, Vec<String>)> {
        all.into_iter()
            .map(|(n, e)| (n, e.expect("no fault").into_iter().map(|e| e.id).collect()))
            .collect()
    };
    let (bf16, fp8) = (
        ids(bf16::by_contract(&QWEN36)),
        ids(fp8::by_contract(FP8_KERNELS)),
    );
    let only = |a: &[(&'static str, Vec<String>)], b: &[(&'static str, Vec<String>)]| {
        a.iter()
            .filter(|x| !b.contains(x))
            .map(|x| x.0)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        only(&bf16, &fp8),
        [
            "recurrent_in",
            "recurrent_rates",
            "conv_step",
            "gated_delta_step",
            "conv_runs",
            "gated_delta_runs",
            "recurrent_norm",
            "attention_in",
            "split_kv",
            "layer_out",
            "router_logits",
            "few_rows_experts_034",
            "shared_gate_up",
            "silu_and_mul",
            "shared_down",
            "shared_gate",
            "shared_expert_add",
            "logits",
            "every_logits"
        ]
    );
    assert_eq!(
        only(&fp8, &bf16),
        [
            "add_norm_rounded",
            "add_norm_rounded_by_row",
            "fp8_row",
            "fp8_recurrent_in",
            "fp8_recurrent_in_many",
            "recurrent_rates",
            "conv_step",
            "gated_delta_step",
            "conv_runs",
            "gated_delta_runs",
            "recurrent_norm",
            "fp8_attention_in",
            "fp8_attention_in_many",
            "flash_split",
            "fp8_gated",
            "fp8_layer_out",
            "fp8_layer_out_many",
            "router_logits",
            "folded_experts_fp8",
            "folded_sorted_experts_fp8",
            "folded_many_experts_fp8",
            "logits",
            "every_logits"
        ]
    );
    // Those that both have stand in one order.
    let shared = |a: &[(&'static str, Vec<String>)], b: &[(&'static str, Vec<String>)]| {
        a.iter()
            .filter(|x| b.contains(x))
            .map(|x| x.0)
            .collect::<Vec<_>>()
    };
    assert_eq!(shared(&bf16, &fp8), shared(&fp8, &bf16));
}

/// Each product and each rounding of the FP8 checkpoint by its entry's name: the values out and the
/// values in of each weight, and the numbers that are rounded, in groups of 128 with the scale as
/// computed. By the model's configuration.
#[test]
fn each_fp8_contract_has_the_sizes_of_its_name() {
    let all = fp8::by_contract(FP8_KERNELS);
    let entry = |name: &str| {
        let of = all
            .iter()
            .find(|x| x.0 == name)
            .unwrap_or_else(|| panic!("{name}"));
        of.1.as_ref().expect("no fault").clone()
    };
    // Each with its builds from 16 rows on, by the most rows of a step that each is for: what
    // DeepGEMM's rule names for so many (`kernels/sm90-fp8-linear/picks.txt`). The one for 32 rows
    // runs in steps of 16 and 24 too, where the rule names another kernel. In those of `c2` two
    // blocks work together.
    type Product = (
        &'static str,
        &'static str,
        &'static [[u64; 2]],
        &'static [(u64, &'static str)],
    );
    let products: [Product; 3] = [
        (
            "fp8_recurrent_in",
            "n12288_k2048",
            &[[(16 + 16 + 32) * 128, 2048], [32 * 128, 2048]],
            &[
                (32, "b32x96_s13_c1"),
                (64, "b64x96_s10_c1"),
                (96, "b128x96_s7_c1"),
                (512, "b128x192_s4_c2b"),
                (16_384, "b256x128_s3_c2a"),
            ],
        ),
        (
            "fp8_attention_in",
            "n9216_k2048",
            &[[2 * 16 * 256, 2048], [2 * 256, 2048], [2 * 256, 2048]],
            &[
                (32, "b32x80_s15_c1"),
                (64, "b64x80_s11_c1"),
                (96, "b64x144_s7_c1"),
                (512, "b128x144_s5_c2b"),
                (2048, "b128x192_s4_c2b"),
                (16_384, "b256x128_s3_c2a"),
            ],
        ),
        (
            "fp8_layer_out",
            "n2048_k4096",
            &[[2048, 16 * 256]],
            &[
                (32, "b32x16_s16_c1"),
                (64, "b64x16_s16_c1"),
                (96, "b64x32_s16_c1"),
                (512, "b64x128_s8_c1"),
                (1024, "b128x128_s5_c1"),
                (2048, "b256x128_s3_c1"),
                (16_384, "b256x128_s3_c2a"),
            ],
        ),
    ];
    for (name, tile, want, many) in products {
        let [few] = &entry(name)[..] else {
            panic!("{name}: one entry")
        };
        assert_eq!(few.id, format!("coral.h100/dgswab_{tile}_b128x16_s8_c1"));
        let more = entry(&format!("{name}_many"));
        let most =
            |e: &KernelEntryWire| e.covers.buckets.iter().map(|r| r.tokens).max().unwrap_or(0);
        assert_eq!(
            more.iter()
                .map(|e| (most(e), e.id.clone()))
                .collect::<Vec<_>>(),
            many.iter()
                .map(|(rows, b)| (*rows, format!("coral.h100/dg1d2d_{tile}_{b}")))
                .collect::<Vec<_>>()
        );
        for e in more.iter().chain([few]) {
            assert_eq!(
                words_of(e, "coral/matmul"),
                want.iter()
                    .map(|[out, from]| vec![1, *out, *from, 0])
                    .collect::<Vec<_>>()
            );
        }
    }
    let rounded = [("fp8_row", 2048, ""), ("fp8_gated", 4096, ".w4096")];
    for (name, width, end) in rounded {
        let [e] = &entry(name)[..] else {
            panic!("{name}: one entry")
        };
        assert_eq!(e.id, format!("coral.h100/act8_mn_bf16_e4m3_g128{end}"));
        assert_eq!(words_of(e, "coral/quant-fp8-e4m3"), [[1, width, 128, 0]]);
    }
    // The experts round their inner numbers alone, each chosen expert's own, then the shared one's:
    // the row comes rounded, by the norm before it.
    let [e] = &entry("folded_experts_fp8")[..] else {
        panic!("one entry")
    };
    assert_eq!(e.id, "coral.h100/moe_pick9_kept_bf16_h2048_e256_k8");
    assert_eq!(
        words_of(e, "coral/quant-fp8-e4m3"),
        [[8, 512, 128, 2], [1, 512, 128, 2]]
    );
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
        ("bf16", bf16::by_contract(classes)),
        (
            "fp8",
            fp8::by_contract(KernelChoice {
                classes,
                ..FP8_KERNELS
            }),
        ),
        (
            "fp8 with drafts",
            fp8_with_drafts::by_contract(KernelChoice {
                classes,
                ..FP8_DRAFTS_KERNELS
            }),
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
