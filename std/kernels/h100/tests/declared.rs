//! The table of the H100's kernels: every contract of the source stands in it or among those that
//! may not run, what it gives is the contract's own row, and a size past the most is refused.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_h100::contracts::paged::{flash_split::fa3_split, latent_split::latent_split};
use coral_kernel_h100::contracts::products::matmul::matmul1;
use coral_kernel_h100::contracts::products::{fp8_many_rows, fp8_matmul};
use coral_kernel_h100::declared::{declared, table_digest_of, KERNELS};
use coral_kernel_h100::pools::V4_INDEX_PAGES;
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::contract_form::digested;
use coral_plan_schema::data::ArgWire;
use coral_plan_schema::declared::DeclaredWire;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::normal::normal;
use std::collections::BTreeSet;

/// The most rows of a step that a text is for. A size that may be larger is a number of pages.
const MOST_ROWS: i64 = 16_384;

/// `contract-scaffold sync` writes the list of the contracts from their source files, and its test
/// holds the list to them.
#[test]
fn every_contract_is_a_kernel_of_the_card() {
    let mut all: Vec<&str> = coral_kernel_h100::contracts::ALL
        .iter()
        .flat_map(|of| of.iter().map(|c| c.0))
        .collect();
    all.sort_unstable();
    let table: Vec<&str> = KERNELS.iter().map(|k| k.text.name).collect();
    assert_eq!(table, all);
    // A plan finds what a text said by its contract's name: no two may have one.
    assert!(table.is_sorted_by(|a, b| a < b));
}

/// Each kernel gives a contract at some small size, with a digest for every launch and a name for
/// every buffer, and none past the most of any size, below 1, or with a size too many or too few.
#[test]
fn each_kernel_gives_its_rows_up_to_its_most() {
    // All that is wrong, and not the first alone.
    let mut wrong = vec![];
    for k in KERNELS {
        let (name, most) = (k.text.name, k.most);
        // Some texts are for one size of a step, and a build of a list for a few.
        const SIZES: [i64; 11] = [1, 2, 4, 8, 16, 32, 64, 96, 128, 512, 2_048];
        // The scorer of DeepSeek V4's index ends its maps at the last page of its store, so its
        // text is for that number of pages alone.
        const PAGES: [i64; 2] = [1_024, V4_INDEX_PAGES as i64];
        let two = |row| {
            SIZES
                .iter()
                .flat_map(move |r| SIZES.iter().map(move |q| (row, *r, *q)))
        };
        let tried = PAGES.iter().flat_map(|p| {
            (0..99u64)
                .flat_map(two)
                .map(move |(row, r, q)| (row, r, q, *p))
        });
        let args = |rows: i64, requests: i64, pages: i64| {
            let all = [rows, requests.min(rows), pages];
            (0..most.len())
                .map(|i| {
                    if most[i] > MOST_ROWS {
                        all[2]
                    } else {
                        all[i.min(1)]
                    }
                })
                .collect::<Vec<i64>>()
        };
        let found = tried
            .map(|(row, r, q, p)| (row, args(r, q, p)))
            .find_map(|(n, a)| Some((n, declared(name, n, &a)?, a)));
        let Some((row, of, right)) = found else {
            wrong.push(format!("{name}: no row at any size"));
            continue;
        };
        let launches = of.contract.events.iter().flat_map(|e| &e.launches);
        assert!(
            launches.clone().count() == of.builds.len()
                && launches.clone().all(|l| l.digest.len() == 32),
            "{name}"
        );
        assert!(!of.buffers.is_empty(), "{name}");
        // The stores of pages of a plan have one table of starts and one of lengths (`BY_REQUEST`
        // of the plan builder). A second name for one of them would lie on the first, and a startup
        // takes no two buffers of a kernel on one place.
        if let Some(twice) = of
            .buffers
            .iter()
            .find(|r| ["starts_2", "lens_2"].contains(&r.name))
        {
            wrong.push(format!(
                "{name}: `{}` is a second name of the step's one table",
                twice.name
            ));
        }
        // So has a step one number of slots: with a second name for it the plan's text, told one
        // number for both, stands in another order than this one.
        if let Some(twice) = of.params.iter().find(|p| p.name.ends_with("_slots")) {
            wrong.push(format!(
                "{name}: `{}` is a second name of the step's one number of slots",
                twice.name
            ));
        }
        // A startup refuses a kernel with a count that nothing bounds.
        let unbounded: Vec<_> = of
            .params
            .iter()
            .filter(|p| p.range.is_none())
            .map(|p| p.name)
            .collect();
        if !unbounded.is_empty() {
            wrong.push(format!("{name}: no legal range of {unbounded:?}"));
        }
        for i in 0..right.len() {
            for n in [0, -1, most[i] + 1] {
                let mut args = right.clone();
                args[i] = n;
                if declared(name, row, &args).is_some() {
                    wrong.push(format!("{name} {row}: {args:?} is taken"));
                }
            }
        }
        // A gather of rows whose counts are all parameters has no size at all.
        assert!(
            right
                .get(1..)
                .is_none_or(|few| declared(name, row, few).is_none()),
            "{name}: a size too few"
        );
        assert!(
            declared(name, row, &[&right[..], &[1]].concat()).is_none(),
            "{name}: a size too many"
        );
        assert!(declared(name, 99, &right).is_none(), "{name}: no such row");
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(declared("matmul", 0, &[1]).is_none(), "no such name");
}

/// A product takes the build that was recorded for its rows, and a size that no build was recorded
/// for gives nothing.
#[test]
fn a_product_is_the_build_of_its_rows() -> Result<(), &'static str> {
    let of = declared("matmul1", 0, &[12]).ok_or("12 rows")?;
    let variant = matmul1::variant(0, ParamIxWire(0), 12, ParamIxWire(1))?;
    let own =
        digested(variant.contract()?, &variant.entries()?, table_digest_of).ok_or("a digest")?;
    assert_eq!(of.contract, normal(own)?);
    assert!(
        of.builds.len() == 1 && of.builds[0].starts_with("lt_l31_o_m12_"),
        "{:?}",
        of.builds
    );
    let most = (1..=8_192)
        .rev()
        .find(|n| declared("matmul1", 0, &[*n]).is_some())
        .ok_or("no size")?;
    assert!(most < 8_192, "a list that ends says so");
    println!("Llama's `o` is recorded up to {most} rows");
    assert!(declared("matmul1", 0, &[most + 1]).is_none());
    Ok(())
}

/// **More than 8,192 rows are for these kernels alone, and for this one of their sizes** (0: the
/// first): those that a step of 12,288 or 16,384 rows of Qwen3.6 FP8 with draft tokens, or that of
/// 16,384 of DeepSeek-V2-Lite, runs at so many, by their plans. A card is asked for each of them at
/// such a size before it stands here.
#[test]
fn a_kernel_goes_past_8192_rows_only_where_a_card_was_asked() {
    let long: Vec<(&str, usize)> = KERNELS
        .iter()
        .flat_map(|k| (k.most.iter().enumerate()).map(|(i, n)| (k.text.name, i, *n)))
        .filter(|(_, _, n)| (8_193..=MOST_ROWS).contains(n))
        .map(|(name, i, _)| (name, i))
        .collect();
    let first = |name| (name, 0);
    let mut want: Vec<(&str, usize)> = [
        "add_norm_plus_one",
        "add_norm_rounded",
        "add_norm_rounded_by_row",
        "add_norm_split",
        "attention_gate",
        "conv_words_and_runs",
        // No card was asked for this one, for `rope` and for `turn_rows`: they may not land before
        // one was.
        "draft_head_start",
        "embed",
        "experts_in_two_fp8",
        "flash_rows",
        "folded_many_experts_fp8",
        "fp8_many1",
        "fp8_many2",
        "fp8_many3",
        "gated_delta_drafts_and_runs",
        "halved_wide_experts_live",
        "kv_write",
        "latent_in",
        "latent_in_apart",
        "latent_rows_long",
        "matmul1",
        "matmul1_f32",
        "matmul2",
        "mtp_in_fc",
        "norm",
        "norm_plus_one",
        "norm_rotary",
        "quantize_by_group",
        "rope",
        "router",
        "router_bf16",
        "silu_and_mul",
        "turn_rows",
    ]
    .map(first)
    .to_vec();
    want.push(("head_rows", 1));
    want.sort_unstable();
    assert_eq!(long, want);
}

/// The conditions between sizes that a text states by itself, one of each family: the last size
/// that it takes, and the first that it does not.
#[test]
fn a_text_ends_where_it_says() {
    let pairs: [(&str, u64, &[i64], &[i64]); 18] = [
        // vLLM's rule for experts without an order: at most a quarter as many entries as experts, 8
        // a row of 256.
        ("few_rows_experts_034", 0, &[8], &[9]),
        ("folded_experts", 0, &[8, 8], &[9, 9]),
        // The same of 66 matrices and 8 entries a row.
        ("halved_experts_live", 0, &[2, 2], &[3, 3]),
        // The rows for which the delta rule over runs is declared: the row that the servers share,
        // and that of the longer steps, which ends where the table of kernels does.
        ("gated_delta_prompt", 0, &[4_096, 32], &[4_097, 32]),
        ("gated_delta_prompt", 2, &[8_192, 32], &[8_193, 32]),
        // A block for each of 32 heads of a request, and a grid's side of 65,535.
        ("gated_delta_step", 0, &[2_047], &[2_048]),
        // The convolution's list of blocks of 8 rows, 288, 544, 800, 1,056, 1,568 and 2,080 of
        // them, with 32 runs that may each begin a block of their own. The last three have room for
        // 8,231 rows and more, and the table of kernels ends before: no server runs this one at
        // more.
        ("conv_runs_step", 0, &[2_087, 32], &[2_088, 32]),
        ("conv_runs_step", 1, &[4_135, 32], &[4_136, 32]),
        ("conv_runs_step", 3, &[6_183, 32], &[6_184, 32]),
        ("conv_runs_step", 4, &[8_192, 32], &[8_193, 32]),
        ("conv_runs_step", 5, &[8_192, 32], &[8_193, 32]),
        ("conv_runs_step", 6, &[8_192, 32], &[8_193, 32]),
        // The same list for a step with draft tokens, which goes on to 16,384 rows; and the rows of
        // the head, of which 128 at the most give a token.
        ("conv_words_and_runs", 5, &[16_384, 32], &[16_385, 32]),
        ("head_rows", 2, &[128, 16_384], &[128, 16_385]),
        // The positions of a pool in 32 bits with a sign, 16 a page: what a plan of Llama and of
        // DeepSeek is written at.
        ("kv_write", 0, &[8, 8, 134_217_727], &[8, 8, 134_217_728]),
        ("latent_in", 0, &[8, 8, 134_217_727], &[8, 8, 134_217_728]),
        // One block orders the experts' entries of a step, and it has room for those of 128 rows.
        ("routed_experts_live", 2, &[128, 128], &[129, 128]),
        // And 64 a page, for Qwen3.6.
        ("kv_write", 1, &[8, 8, 33_554_431], &[8, 8, 33_554_432]),
    ];
    for (name, row, last, first) in pairs {
        assert!(declared(name, row, last).is_some(), "{name} {row} {last:?}");
        assert!(
            declared(name, row, first).is_none(),
            "{name} {row} {first:?}"
        );
    }
}

/// **The rows' codes and the weight's stand where each kernel reads them.** Both have one format,
/// and with as many rows as outputs one shape too, so a text with the two exchanged compiles, and
/// its numbers are wrong in silence. A plan cannot exchange them, since each is an input of the
/// graph; this holds the text. By the kernels' sources: DeepGEMM's own takes the rows as `a`
/// (`sm90_fp8_gemm_1d2d.cuh`), FlashInfer's with its operands exchanged takes the weight there
/// (`fp8_gemm_impl.cuh`).
#[test]
fn an_fp8_product_has_its_rows_and_its_weight_in_their_places() {
    let own = [
        ("tensor_map_a", "a"),
        ("tensor_map_b", "w"),
        ("sfb", "w_scale"),
        ("tensor_map_sfa", "a_scale"),
    ];
    let exchanged = [
        ("tensor_map_a", "w"),
        ("tensor_map_b", "a"),
        ("scales_a", "w_scale"),
        ("tensor_map_scales_b", "a_scale"),
    ];
    let kernels = [
        ("fp8_many1", fp8_many_rows::fp8_many1::LAUNCHES, own),
        ("fp8_many2", fp8_many_rows::fp8_many2::LAUNCHES, own),
        ("fp8_many3", fp8_many_rows::fp8_many3::LAUNCHES, own),
        ("fp8_matmul1", fp8_matmul::fp8_matmul1::LAUNCHES, exchanged),
        ("fp8_matmul2", fp8_matmul::fp8_matmul2::LAUNCHES, exchanged),
        ("fp8_matmul3", fp8_matmul::fp8_matmul3::LAUNCHES, exchanged),
    ];
    for (name, builds, places) in kernels {
        let rows: Vec<_> = (0..99)
            .map_while(|row| declared(name, row, &[2_048]))
            .collect();
        assert_eq!(
            rows.len(),
            builds.len(),
            "{name}: every row, at as many rows as an output has numbers"
        );
        for of in rows {
            let build = builds
                .iter()
                .flat_map(|b| b.iter())
                .find(|b| b.entry == of.builds[0])
                .expect("its build");
            // DeepGEMM's own have `dg1d2d` in their names, the exchanged ones `dgswab`.
            assert_eq!(
                build.entry.starts_with("dgswab"),
                places == exchanged,
                "{name}: {}",
                build.entry
            );
            let args = &of.contract.events[0].launches[0].args;
            for (param, role) in places {
                let at = build
                    .params
                    .iter()
                    .position(|p| p.name == param)
                    .expect("the kernel's parameter");
                let ArgWire::Ptr { buffer, .. } = &args[at] else {
                    panic!("{name}: {param} is no pointer")
                };
                let given = &of.buffers[usize::try_from(buffer.0).expect("a place")];
                assert_eq!(given.name, role, "{name}, {}: {param}", build.entry);
            }
        }
    }
}

/// **The schedule that runs once a step stands alone, and the rest rests on what it wrote**: each
/// row that says so gives two contracts, `.once` and the plain name; the other rows give one, with
/// the schedule in it.
#[test]
fn a_schedule_of_the_step_is_a_contract_of_its_own() {
    // Each row's rows and requests, and the first row whose schedule runs once a step.
    let of_heads: &[[i64; 2]] = &[
        [1, 1],
        [32, 32],
        [8, 8],
        [1, 1],
        [2, 2],
        [3, 3],
        [4, 4],
        [7, 7],
        [8, 8],
        [16, 16],
        [24, 24],
        [32, 32],
        [64, 32],
        [96, 32],
        [512, 32],
        [4, 1],
        [8, 2],
        [16, 4],
        [32, 8],
        [64, 16],
        [96, 24],
        [128, 32],
    ];
    let of_latents: &[[i64; 2]] = &[
        [1, 1],
        [2, 2],
        [8, 8],
        [32, 32],
        [4, 4],
        [16, 16],
        [24, 24],
        [3, 3],
        [2, 1],
        [4, 3],
        [8, 7],
        [16, 15],
        [24, 23],
        [32, 31],
        [48, 32],
        [64, 32],
        [96, 32],
        [128, 32],
    ];
    let schedules = |of: &DeclaredWire| {
        of.builds
            .iter()
            .filter(|b| b.starts_with("fa3_prepare_varlen_"))
            .count()
    };
    let [rows, requests, pages, slots] = [0, 1, 2, 3].map(ParamIxWire);
    let behind = [
        fa3_split::variant(of_heads.len(), rows, 8, requests, 8, pages, 1_024, slots).err(),
        latent_split::variant(of_latents.len(), rows, 8, requests, 8, pages, 1_024, slots).err(),
    ];
    assert_eq!(
        behind,
        [Some("the contract has no such variant"); 2],
        "every row of both is asked"
    );
    for (name, sizes, once_from) in [
        ("fa3_split", of_heads, 3),
        ("fa3_split_from", &of_heads[3..], 0),
        ("latent_split", of_latents, 0),
    ] {
        for (row, &[rows, requests]) in sizes.iter().enumerate() {
            let args = [rows, requests, 1_024];
            let ask = |name: &str| declared(name, row as u64, &args);
            let rest = ask(name).unwrap_or_else(|| panic!("{name}, row {row}: not declared"));
            let alone = ask(&format!("{name}.once"));
            assert_eq!(alone.is_some(), row >= once_from, "{name}, row {row}");
            let Some(alone) = alone else {
                assert_eq!(schedules(&rest), 1, "{name}, row {row}");
                continue;
            };
            assert_eq!(
                (alone.builds.len(), schedules(&alone), schedules(&rest)),
                (1, 1, 0),
                "{name}, row {row}"
            );
            let c = &alone.contract;
            assert!(
                c.events.len() == 1 && c.inputs.is_empty() && c.outputs.is_empty(),
                "{name}, row {row}"
            );
            // It writes something, and the rest is given all that it writes to read: scratch of one
            // launch alone would say nothing to the other.
            let cells = c.events[0]
                .writes
                .iter()
                .flat_map(|v| v.cells.iter().chain(&v.write_units));
            let wrote: BTreeSet<usize> = cells
                .map(|c| usize::try_from(c.buffer.0).expect("a place"))
                .collect();
            assert!(!wrote.is_empty(), "{name}, row {row}");
            for i in wrote {
                assert_eq!(
                    alone.buffers[i].usage,
                    BinaryUse::Write,
                    "{name}, row {row}: {}",
                    alone.buffers[i].name
                );
                assert!(
                    matches!(rest.buffers[i].usage, BinaryUse::Read | BinaryUse::Both),
                    "{:?}",
                    rest.buffers[i]
                );
            }
        }
    }
}
