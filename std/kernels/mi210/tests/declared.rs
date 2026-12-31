//! The table of the MI210's kernels: it has every contract of the source and no other, and what it
//! gives is the contract's own row, with every parameter in its legal range.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_mi210::declared::table_digest_of;
use coral_kernel_mi210::contracts::paged::attention::split_kv;
use coral_kernel_mi210::declared::{declared, KERNELS, NOT_SERVED};
use coral_plan_schema::contract_form::digested;
use coral_plan_schema::declared::DeclaredWire;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::normal::normal;
use std::fs;
use std::path::{Path, PathBuf};

/// The functions under `#[kernel_contract]` below `dir`, by their names. A draft is not built, and
/// stands in every row of its contract.
fn written(dir: &Path, out: &mut Vec<String>) {
    let entries = fs::read_dir(dir).expect("the contracts' folder");
    let mut paths: Vec<PathBuf> = entries.map(|e| e.expect("an entry").path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            written(&p, out);
            continue;
        }
        let text = fs::read_to_string(&p).expect("a source file");
        for one in text.split("\n#[kernel_contract(").skip(1) {
            let (_, rest) = one.split_once(")]\n").expect("the attribute's end");
            let name = rest
                .split("pub fn ")
                .nth(1)
                .expect("its function")
                .split(['<', '('])
                .next()
                .expect("its name");
            out.push(name.to_string());
        }
    }
}

#[test]
fn the_table_has_every_contract_and_no_other() {
    let mut all = vec![];
    written(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src/contracts"),
        &mut all,
    );
    all.sort();
    let mut table: Vec<&str> = KERNELS.iter().map(|k| k.text.name).collect();
    assert!(table.is_sorted() && NOT_SERVED.is_sorted());
    table.extend(NOT_SERVED);
    table.sort_unstable();
    assert_eq!(table, all);
    // A plan finds what a text said by its contract's name: no two may have one.
    assert!(table.is_sorted_by(|a, b| a < b));
}

/// The split attention of 24 requests, in the plan's own form and in the table's: one contract. Its
/// parameters go to the ends that its facts say, and its buffers have the names of the text.
#[test]
fn a_row_of_the_table_is_the_contracts_own() -> Result<(), &'static str> {
    let nth = 5;
    let [rows, requests, pages, slots] = [0, 1, 2, 3].map(ParamIxWire);
    let variant = split_kv::variant(nth, rows, 24, requests, pages, 31_638, slots, 27)?;
    let own = digested(
        normal(variant.contract()?)?,
        &variant.entries()?,
        table_digest_of,
    )
    .ok_or("a digest")?;
    let of = declared("split_kv", nth as u64, &[24, 31_638, 27]).ok_or("the table's row")?;
    assert_eq!(of.contract, own);
    assert_eq!(
        of.builds,
        [
            "vua_decode_bf16_qh16_g2_d128_p16_s16",
            "vua_reduce_bf16_qh16_g2_d128_s16"
        ]
    );
    let ranges: Vec<_> = of.params.iter().map(|p| (p.name, p.range)).collect();
    println!("{ranges:?}");
    assert_eq!(
        ranges[..2],
        [("tokens", Some((0, 24))), ("requests", Some((0, 24)))]
    );
    assert_eq!(ranges[3], ("slots", Some((24, 256))));
    let roles: Vec<_> = of.buffers.iter().map(|r| r.name).collect();
    println!("{roles:?} {:?} {:?}", of.ops, of.codecs);
    assert!(
        ["kv", "table", "lens", "starts", "partial"]
            .iter()
            .all(|n| roles.contains(n)),
        "{roles:?}"
    );
    Ok(())
}

/// How many rows the contract `name` has at `sizes`, each of whose parameters has a legal range.
fn rows_with_ranges(name: &str, sizes: &[Vec<i64>]) -> usize {
    let mut taken = 0;
    for (row, args) in (0..64).flat_map(|row| sizes.iter().map(move |args| (row, args))) {
        let Some(of) = declared(name, row, args) else {
            continue;
        };
        taken += 1;
        for p in &of.params {
            assert!(
                p.range.is_some_and(|(a, b)| a <= b),
                "{name}, row {row}, at {args:?}: {p:?}"
            );
        }
    }
    taken
}

/// **Every parameter of every row has a legal range**, at the least sizes and at the most ones that
/// its text takes: a plan with a parameter that nothing bounds is refused by startup, so such a
/// kernel could not run.
#[test]
fn every_parameter_has_a_range() {
    let mut asked = 0;
    for k in KERNELS {
        let (name, most) = (k.text.name, k.most);
        let few = [
            vec![1; most.len()],
            most.iter().map(|m| (*m).min(24)).collect(),
        ];
        // A contract for long steps alone has no row at so few: 1,024 rows of 24 requests.
        let many = [most
            .iter()
            .enumerate()
            .map(|(n, m)| (*m).min(if n == 0 { 1_024 } else { 24 }))
            .collect()];
        let taken = match rows_with_ranges(name, &few) {
            0 => rows_with_ranges(name, &many),
            taken => taken,
        };
        assert!(taken > 0, "{name}: no row at any of these sizes");
        asked += taken;
    }
    println!("{asked} rows of {} kernels", KERNELS.len());
}

/// **How many blocks a split attention has changes its first launch's grid and nothing else**, at
/// every count that its text allows, and at the least of them it is the launch of vLLM.
#[test]
fn the_number_of_blocks_is_in_the_grid_alone() {
    for (name, row, args, need) in [
        ("split_kv", 0, vec![4, 10_000], 5),
        ("split_kv", 5, vec![24, 31_638], 27),
        ("split_kv_rows", 0, vec![512, 32, 31_638], 96),
        ("split_kv_rows", 1, vec![16, 15, 21_056], 19),
    ] {
        let at = |blocks: i64| {
            let args: Vec<i64> = args.iter().copied().chain([blocks]).collect();
            declared(name, row, &args)
        };
        let least = at(need).expect("the least count");
        let grid = |of: &DeclaredWire| of.contract.events[0].launches[0].grid[0].linear.constant;
        assert_eq!(grid(&least), need, "{name} {row}");
        for more in 0..=8 {
            let mut of = at(need + more).unwrap_or_else(|| panic!("{name} {row}: {more} more"));
            assert_eq!(grid(&of), need + more);
            of.contract.events[0].launches[0].grid[0] =
                least.contract.events[0].launches[0].grid[0].clone();
            assert_eq!(of, least, "{name} {row}: {more} more");
        }
        assert!(
            at(need - 1).is_none() && at(need + 9).is_none(),
            "{name} {row}"
        );
    }
}

/// Planted: another name, a kernel that no server runs, a row that is not there, a size too many or
/// too few, one that is no size, and sizes that a text refuses by its own bound.
#[test]
fn what_no_text_gives_is_refused() {
    assert!(declared("split_kv", 5, &[16_383, 31_638, 18_430]).is_some());
    assert!(
        declared("word_join", 2, &[32]).is_some() && declared("sum_join", 1, &[4_864]).is_some()
    );
    assert!(declared("head_join", 1, &[2_432]).is_some());
    assert!(declared("uattn", 2, &[2_048, 1_024, 31_638]).is_some());
    assert!(declared("split_kv_rows", 0, &[512, 32, 31_638, 96]).is_some());
    assert!(declared("split_kv_rows", 1, &[16, 15, 21_056, 19]).is_some());
    assert!(declared("split_kv_rows", 2, &[16, 15, 21_056, 19]).is_some());
    assert!(declared("split_kv_rows", 4, &[8, 7, 21_056, 9]).is_some());
    assert!(declared("split_kv_rows", 5, &[16, 15, 21_056, 19]).is_some());
    assert!(
        declared("split_kv", 5, &[24, 31_638, 27]).is_some()
            && declared("mean_generated", 0, &[1]).is_some()
    );
    assert!(declared("bias_add_layer_norm_generated", 0, &[1]).is_some());
    // The same pair in 64 parts of a request, which leaves four times as much a row.
    assert!(declared("split_kv", 7, &[4_095, 31_638, 4_606]).is_some());
    // As many draft tokens as the call has room for: its catalog asks for no other number.
    assert!(declared("draft_word_join", 0, &[32]).is_some());
    assert!(declared("split_kv_rows", 3, &[8, 7, 31_638, 8]).is_some());
    let wrong: [(&str, u64, &[i64]); 25] = [
        ("split", 5, &[24, 31_638, 27]),
        ("split_kv", 8, &[24, 31_638, 27]),
        // Rows of the text that no server runs.
        ("uattn", 3, &[2_048, 1_024, 31_638]),
        ("split_kv", 6, &[24, 31_638, 27]),
        ("split_kv", 5, &[24]),
        ("split_kv", 5, &[24, 31_638]),
        ("split_kv", 5, &[24, 31_638, 27, 1]),
        ("split_kv", 5, &[-1, 31_638, 27]),
        // Fewer blocks than 24 rows of 24 requests need, and more than 8 over that.
        ("split_kv", 5, &[24, 31_638, 26]),
        ("split_kv", 5, &[24, 31_638, 36]),
        ("split_kv", 5, &[24, 31_638, 0]),
        ("split_kv_rows", 0, &[512, 32, 31_638, 95]),
        ("split_kv_rows", 0, &[512, 32, 31_638, 105]),
        // The first launch leaves 131,072 bytes a row for the second, and its pointers count bytes
        // in 32 bits.
        ("split_kv", 5, &[16_384, 31_638, 18_432]),
        ("split_kv", 7, &[4_096, 31_638, 4_608]),
        // More words than the call has room for, more rows than two cards have summed or gathered,
        // and none.
        ("word_join", 2, &[33]),
        ("draft_word_join", 0, &[33]),
        ("sum_join", 1, &[4_865]),
        ("head_join", 1, &[2_433]),
        ("sum_join", 1, &[0]),
        ("uattn", 2, &[2_048, 1_025, 31_638]),
        ("split_kv_rows", 0, &[512, 1_025, 31_638, 1_089]),
        ("split_kv_rows", 6, &[512, 32, 31_638, 96]),
        // One picture a step: `requires![ROWS == 1]`.
        ("mean_generated", 0, &[2]),
        // Nothing in its text ends it; the kernel's own count of cells is wrong from 456 pictures
        // on.
        ("bias_add_layer_norm_generated", 0, &[2]),
    ];
    for (name, row, args) in wrong {
        assert!(declared(name, row, args).is_none(), "{name} {row} {args:?}");
    }
}
