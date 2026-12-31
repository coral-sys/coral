//! Each variant of the list gives its entry, asked for by name, since the catalog leaves out what
//! gives an error; which kernel computes a product on each side of every border, with the numbers
//! written out; and what the products' kernels do not take is refused.
use super::*;
use crate::catalog::served::Served;
use crate::places::bucket;
use coral_plan_schema::borders::{moved, ExpectedFamilyRanges, ExpectedKernelRanges};
use coral_plan_schema::family::KernelApplicability;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::ids::ParamIxWire;

/// Step sizes of both kinds, those of no model.
const SIZES: &[BatchBucketWire] = &[
    bucket(1, 1),
    bucket(2, 2),
    bucket(8, 8),
    bucket(4, 8),
    bucket(32, 256),
    bucket(32, 2_048),
];

/// The entry of `served` at `sizes`.
fn id(served: &Served, sizes: &[BatchBucketWire]) -> Result<String, &'static str> {
    Ok(served
        .entry_at(served.places[0].part, sizes)?
        .id
        .trim_start_matches("coral.mi210/")
        .to_string())
}

/// Whether a contract has a build for so many rows.
type Has = fn(usize) -> bool;

macro_rules! has {
    ($contract:ident, $nth:literal, one) => {
        |rows| $contract::variant($nth, ParamIxWire(0), rows, ParamIxWire(1)).is_ok()
    };
    ($contract:ident, $nth:literal, several) => {
        |rows| $contract::variant($nth, ParamIxWire(0), rows).is_ok()
    };
}

/// Each variant gives the entries that are named here, and no variant gives none.
#[test]
fn each_row_gives_its_entries() {
    let expected: [&str; 17] = [
        "ind_2e3ec014",
        "embed_gather_bf16",
        "rope_rows_gather_bf16",
        "ind_86034d73",
        "ind_5727e995",
        "ind_267af156",
        "ind_e15bcaed",
        "kv_write_bf16_kvh8_d128_p16",
        "lt_l31_tp1_qkv",
        "lt_l31_tp1_o",
        "lt_l31_tp1_gate_up",
        "lt_l31_tp1_down",
        "head_rows_bf16",
        "lt_l31_tp1_head",
        "lt_l31_tp1_head_emitting",
        "sample_bf16",
        "sample_bf16.rows",
    ];
    let of = |k: &Kernel| {
        let sizes: Vec<_> = SIZES.iter().copied().filter(|c| (k.right)(*c)).collect();
        id(&k.served, &sizes)
    };
    assert_eq!(
        ALONE.iter().map(of).collect::<Vec<_>>(),
        expected.map(|n| Ok(n.to_string()))
    );
}

/// Controls: a small-batch row of another product, one that the contract lacks, a kernel of the
/// family without a variant, the head on the gathered rows as one on every token, and a variant of
/// its own that is not there.
#[test]
fn two_rows_that_do_not_belong_together_give_no_entry() {
    let differ = Err("the classes of one place give different entries");
    let other = shared!(O, Some(false), "lt_l31_tp1_o", |n| {
        "small" => one!(n, skinny1, 2, false),
        "library" => one!(n, matmul1, 0, false),
    });
    assert_eq!(id(&other, &SIZES[1..3]), differ);
    let none = shared!(O, Some(false), "lt_l31_tp1_o", |n| {
        "small" => one!(n, skinny1, 99, false),
        "library" => one!(n, matmul1, 0, false),
    });
    assert_eq!(
        id(&none, &SIZES[1..3]),
        Err("the contract has no such variant")
    );
    let hole = shared!(O, Some(false), "lt_l31_tp1_o", |n| {
        "small" => one!(n, skinny1, 0, false),
    });
    assert_eq!(
        id(&hole, &SIZES[1..3]),
        Err("no contract of the entry is served at this class")
    );
    let gathered = shared!(HEAD_EMITTING, Some(false), "lt_l31_tp1_head", |n| {
        "library" => one!(n, matmul1, 3, true),
    });
    let flag = "a row served on the picks has a table that names them, and one served on every row has none";
    assert_eq!(id(&gathered, &SIZES[4..]), Err(flag));
    let missing = served!(&[EVERY], None, |n| split_attention(n, usize::MAX));
    assert_eq!(id(&missing, SIZES), Err("the contract has no such variant"));
}

/// **A kernel of a product is right for the rows for which its contract has a build, and for no
/// others**: each family names the lists of builds that the contracts' rows do. Asked at every
/// number of rows up to one more than the longest list has.
#[test]
fn a_product_is_right_where_its_contract_has_a_build() {
    let families: [(&str, &[KernelApplicability], &[Has]); 6] = [
        (
            "qkv",
            &QKV.kernels,
            &[has!(skinny3, 0, several), has!(matmul3, 0, several)],
        ),
        (
            "o",
            &O.kernels,
            &[has!(skinny1, 0, one), has!(matmul1, 0, one)],
        ),
        (
            "gate_up",
            &GATE_UP.kernels,
            &[has!(skinny2, 0, several), has!(matmul2, 0, several)],
        ),
        (
            "down",
            &DOWN.kernels,
            &[has!(skinny1, 1, one), has!(matmul1, 1, one)],
        ),
        (
            "head",
            &HEAD.kernels,
            &[has!(skinny1, 2, one), has!(matmul1, 2, one)],
        ),
        (
            "head of picks",
            &HEAD_EMITTING.kernels,
            &[has!(matmul1, 3, one)],
        ),
    ];
    for (name, kernels, contracts) in families {
        assert_eq!(kernels.len(), contracts.len(), "{name}");
        for (kernel, has) in kernels.iter().zip(contracts) {
            // One row a request, so that the rows and the picks are the same number.
            let wrong: Vec<usize> = (1..=4097)
                .filter(|n| kernel.is_supported(bucket(*n as u64, *n as u64)) != has(*n))
                .collect();
            assert!(
                wrong.is_empty(),
                "{name}, {}: {} numbers of rows, from {}",
                kernel.name,
                wrong.len(),
                wrong[0]
            );
        }
    }
}

/// Which kernel runs on each side of every border. A list of builds that gets a new one moves a
/// border, and is red here.
#[test]
fn the_products_change_kernels_at_these_rows() {
    let rows = |f: &KernelFamily<2>, n: u64| f.at(bucket(n, n)).unwrap_or("none");
    let four = ["small", "small", "library", "small", "library"];
    for f in [QKV, O, GATE_UP] {
        assert_eq!([1, 2, 3, 4, 5].map(|n| rows(f, n)), four);
        assert_eq!(
            [256, 257, 4096, 4097].map(|n| rows(f, n)),
            ["library", "library", "library", "none"]
        );
    }
    assert_eq!(
        [1, 2, 3, 4, 4096, 4097].map(|n| rows(DOWN, n)),
        ["small", "small", "library", "library", "library", "none"]
    );
    assert_eq!([1, 2, 3, 4, 5].map(|n| rows(HEAD, n)), four);
    assert_eq!(
        [31, 32, 256, 257].map(|n| rows(HEAD, n)),
        ["library", "library", "library", "none"]
    );
    // Over the picks the rows of the step say nothing.
    let picks = |n| HEAD_EMITTING.at(bucket(n, 2048)).unwrap_or("none");
    assert_eq!(
        [1, 32, 256, 257].map(picks),
        ["library", "library", "library", "none"]
    );
}

/// **Every family of this file: the steps at which each kernel is right**, by the rows of its
/// builds, or by the requests where it is over the gathered rows, and those of them at which it is
/// taken. A family that the table lacks is red too.
#[test]
fn every_family_has_the_borders_written_here() {
    const ANY: BatchBucketRange = BatchBucketRange::ANY;
    const SMALL: ExpectedKernelRanges<'_> = (
        "small",
        &[ANY.with_tokens(1, 2), ANY.with_tokens(4, 4)],
        ANY,
    );
    const LIBRARY: ExpectedKernelRanges<'_> = ("library", &[ANY.with_tokens(1, 4_096)], ANY);
    const OF_HEAD: ExpectedKernelRanges<'_> = ("library", &[ANY.with_tokens(1, 256)], ANY);
    const OF_PICKS: ExpectedKernelRanges<'_> = ("library", &[ANY.with_requests(1, 256)], ANY);
    let families: [ExpectedFamilyRanges<'_>; 6] = [
        ("QKV", &QKV.kernels, &[SMALL, LIBRARY]),
        ("O", &O.kernels, &[SMALL, LIBRARY]),
        ("GATE_UP", &GATE_UP.kernels, &[SMALL, LIBRARY]),
        (
            "DOWN",
            &DOWN.kernels,
            &[("small", &[ANY.with_tokens(1, 2)], ANY), LIBRARY],
        ),
        ("HEAD", &HEAD.kernels, &[SMALL, OF_HEAD]),
        ("HEAD_EMITTING", &HEAD_EMITTING.kernels, &[OF_PICKS]),
    ];
    assert_eq!(moved(include_str!("drafts.rs"), &families), [""; 0]);
}

/// What the small-batch kernel does not take is refused when a variant is asked for: four rows of
/// 14,336 inputs, which its local memory does not hold, and more than one gathered row.
#[test]
fn the_small_batch_kernel_takes_no_more_rows_than_it_holds() {
    let at = coral_plan_schema::ids::ParamIxWire;
    // A row has one launch, so its builds stand at its own number in the contract's list.
    let takes = |nth: usize, rows| {
        let entry = skinny1::variant(nth, at(0), rows, at(1))?.entries()?[0];
        let picked = skinny1::LAUNCHES[nth].iter().find(|b| b.entry == entry);
        picked
            .map(|b| b.consts[0])
            .ok_or("a build that the row does not name")
    };
    let none = Err("no build of the list takes so many rows");
    let down = [1, 2, 3, 4].map(|rows| takes(1, rows));
    assert_eq!(
        down,
        [Ok(("WV_N", 1)), Ok(("WV_N", 2)), none, none],
        "one GPU's down"
    );
    assert_eq!(
        [1, 2, 4].map(|rows| takes(3, rows)),
        [Ok(("WV_N", 1)), none, none],
        "the gathered row"
    );
}

/// Whether the library's build `manifest` writes its output without reading it: the fifth word of
/// its `lt-op`, the factor on the old output, is 0. The contracts say that the output is written
/// alone.
fn writes_alone(manifest: &str) -> bool {
    let op = manifest
        .lines()
        .find_map(|l| l.strip_prefix("family lt-op "));
    op.and_then(|words| words.split(' ').nth(4)) == Some("0")
}

/// Every build that a variant may take, not only those that the catalog's step sizes reach.
#[test]
fn every_build_of_a_product_writes_its_output_alone() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/hipblaslt/manifests");
    let read =
        |entry: &str| std::fs::read_to_string(dir.join(format!("{entry}.manifest"))).expect(entry);
    let builds: Vec<&str> = [matmul1::LAUNCHES, matmul2::LAUNCHES, matmul3::LAUNCHES]
        .concat()
        .concat()
        .iter()
        .map(|b| b.entry)
        .collect();
    assert!(builds.len() > 100, "{} builds", builds.len());
    for entry in &builds {
        assert!(
            writes_alone(&read(entry)),
            "{entry} adds to what its output held"
        );
    }
    // Controls: another factor, and a manifest that does not say one.
    let one = read(builds[0]);
    assert!(!writes_alone(&one.replace(
        "family lt-op 2 0 112 111 0",
        "family lt-op 2 0 112 111 1"
    )));
    assert!(!writes_alone(&one.replace("family lt-op", "family op")));
}
