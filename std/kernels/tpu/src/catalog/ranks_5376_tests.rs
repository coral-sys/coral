use super::*;
use crate::binaries::ranks::pictures_5376::BUILT_FOR_PICTURES;
use crate::binaries::ranks::width_5376::BUILT_FOR;
use coral_plan_schema::data::PolicyWire;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::{ItemFormWire, NeedWire, PartNeedWire, StateShapeWire};

/// The pages of the two stores in these tests.
const WHOLE: usize = BUILT_FOR[0];
const WINDOW: usize = BUILT_FOR[1];
/// The whole text's with pictures.
const WITH_PICTURES: usize = BUILT_FOR_PICTURES[0];
type Of = Rows<WHOLE, WINDOW>;

/// Row `row` of the lists `of`, one behind the other.
fn nth(of: &[&'static [OfferedRow]], row: usize) -> &'static OfferedRow {
    let mut all = of.iter().copied().flatten();
    all.nth(row).expect("a row")
}

fn many(of: &[&[OfferedRow]]) -> usize {
    of.iter().map(|list| list.len()).sum()
}

const fn size(requests: u64, tokens: u64) -> BatchBucketWire {
    BatchBucketWire { requests, tokens }
}

/// The steps: a token of each of up to 32 and 64 requests, and more rows of 64 requests.
const STEPS: [BatchBucketWire; 6] = [
    size(32, 32),
    size(64, 64),
    size(64, 128),
    size(64, 256),
    size(64, 512),
    size(64, 1_024),
];

/// Every row of both forms gives an entry at each step size.
#[test]
fn no_row_is_left_out() {
    assert_eq!(
        faults_ranks_5376_fed::<WHOLE, WINDOW>(&STEPS),
        Vec::<String>::new()
    );
    assert_eq!(
        faults_ranks_5376::<WHOLE, WINDOW>(&STEPS),
        Vec::<String>::new()
    );
}

/// Each row runs the programs of its own sizes: a row is named by its place in the text's list,
/// which another list may move.
#[test]
fn a_row_runs_the_program_of_its_size() {
    let stems = [
        "embed_by_rows_v262208_h32776_w5376",
        "scale_w5376_n147_d2",
        "norm_plus_one_h1_d5376",
        "product_k5376_n512",
        "product_k5376_n256",
        "norm_plus_one_h4_d128",
        "norm_plus_one_h2_d128",
        "angles_t131072_h64_v6e",
        "turn_h4_d128_v6e",
        "turn_h2_d128",
        "keep_g2_d128_c128",
        "attend_scaled_h4_g2_d128_c128_s168",
        "attend_slid_h4_g2_d128_c128_w1024_s168",
        "products_summed_k512_n5376",
        "add_w5376",
        "product_k5376_n2688",
        "gelu_gate_w2688",
        "products_summed_k2688_n5376",
    ];
    let builds = |row: usize, step| {
        let said = (nth(&Of::ALL, row).read)(RowNumbers::Unasked(step));
        said.expect("a row").builds
    };
    for (row, stem) in stems.iter().enumerate() {
        for step in STEPS {
            let requests = match stem.starts_with("attend_") {
                true => format!("_q{}", step.requests),
                false => String::new(),
            };
            let name = format!("all8_{stem}_r{}{requests}_bf16", step.tokens);
            assert_eq!(builds(row, step), [name]);
        }
    }
    let head = stems.len();
    assert_eq!(many(&Of::ALL), head + 1 + 4);
    for step in &STEPS[..2] {
        let name = format!("all8_heads_sampled_k5376_n32776_r{}_bf16", step.tokens);
        assert_eq!(builds(head, *step), [name]);
    }
    for (row, step) in STEPS[2..].iter().enumerate() {
        let of = step.tokens;
        let name = format!("all8_picked_heads_sampled_k5376_n32776_of{of}_r64_bf16");
        assert_eq!(builds(head + 1 + row, *step), [name]);
    }
}

/// **The form whose tokens are fed on the chips differs in its words and its head alone**: a feed
/// and an embedding of what each chip has in the place of the embedding, and heads whose tokens
/// stay on chip 0.
#[test]
fn the_fed_form_has_its_own_words_and_heads() {
    let builds = |row: usize, step| {
        let said = (nth(&Of::FED, row).read)(RowNumbers::Unasked(step));
        said.expect("a row").builds
    };
    let layers = |of: &[&[OfferedRow]]| -> Vec<_> {
        let said = |row: &OfferedRow| (row.read)(RowNumbers::Unasked(STEPS[1]));
        let builds = |row: &OfferedRow| said(row).expect("a row").builds;
        of[1..4].iter().copied().flatten().map(builds).collect()
    };
    assert_eq!(layers(&Of::ALL), layers(&Of::FED));
    assert_eq!([many(&Of::ALL), many(&Of::FED)], [23, 29]);
    for step in STEPS {
        let rows = step.tokens;
        let feed = format!("all8_feed_once_v262208_r{rows}_bf16");
        assert_eq!(builds(0, step), [feed]);
        let embed = format!("all8_embed_fed_by_rows_v262208_h32776_w5376_r{rows}_bf16");
        assert_eq!(builds(1, step), [embed]);
    }
    for (first, choice) in [(0, "once"), (5, "greedy")] {
        let head = many(&Of::FED[..4]) + first;
        for step in &STEPS[..2] {
            let name = format!("all8_heads_{choice}_k5376_n32776_r{}_bf16", step.tokens);
            assert_eq!(builds(head, *step), [name]);
        }
        for (row, step) in STEPS[2..].iter().enumerate() {
            let of = step.tokens;
            let name = format!("all8_picked_heads_{choice}_k5376_n32776_of{of}_r64_bf16");
            assert_eq!(builds(head + 1 + row, *step), [name]);
        }
    }
    // The stores are the plan's in this form too.
    let other = faults_ranks_5376_fed::<WHOLE, { WINDOW + 1 }>(&STEPS);
    let named = |f: &String| f.contains("is made for a store of so many pages");
    assert_eq!(other.iter().filter(|f| named(f)).count(), 2, "{other:?}");
    assert_eq!(other.len(), 2);
}

/// What row `row` gives a plan whose store keeps the last `kept` steps of a request, or all.
fn for_store(row: usize, kept: Option<u64>) -> Result<RowSaid, &'static str> {
    let policy = PolicyWire {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let roles = ["rows", "requests", "pages", "slots"];
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: TARGET_V6E.into(),
        ops: vec![],
        bucket: size(32, 32),
        max_picked_tokens: 32,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: 131_072,
            cells_per_unit: 128,
            layer: 0,
            max_requests: 32,
            store: 0,
            units: None,
            steps_read: kept,
        }),
        second_state_layout: None,
        params: (roles.iter().zip(0..))
            .map(|(role, n)| ((*role).into(), ParamIxWire(n)))
            .collect(),
        rank: 0,
        device: 0,
        ranks: vec![0],
    };
    (nth(&Of::ALL, row).read)(RowNumbers::Need(&need))
}

/// **A plan whose stores have a page more or fewer than the programs are built for finds no
/// program**, by the contract's name; every other row is offered as before. And the contracts
/// refuse such a number themselves, whoever asks them.
#[test]
fn another_number_of_pages_finds_no_program() {
    let sizes = STEPS;
    let no = |row: usize, name: &str| {
        format!("row {row}: no program of {name} is made for a store of so many pages")
    };
    for faults in [
        faults_ranks_5376::<WHOLE, { WINDOW + 1 }>(&sizes),
        faults_ranks_5376::<WHOLE, { WINDOW - 1 }>(&sizes),
    ] {
        assert_eq!(faults, [no(10, "all_keep_slid"), no(12, "all_attend_slid")]);
    }
    assert_eq!(
        faults_ranks_5376::<{ WHOLE + 1 }, WINDOW>(&sizes),
        [no(10, "all_keep"), no(11, "all_attend_scaled")]
    );
    let left = catalog_ranks_5376::<WHOLE, { WINDOW + 1 }>(&sizes)
        .entries
        .len();
    assert_eq!(left, many(&Of::ALL) - 2);
    let declared = crate::declared::declared;
    for (name, row, pages) in [
        ("all_keep", 2, WHOLE),
        ("all_keep", 3, WITH_PICTURES),
        ("all_keep_slid", 1, WITH_PICTURES),
        ("all_attend_scaled", 1, WITH_PICTURES),
        ("all_attend_scaled", 0, WHOLE),
        ("all_keep_slid", 0, WINDOW),
        ("all_attend_slid", 0, WINDOW),
    ] {
        let at = |pages: usize| declared(name, row, &[1_024, 64, pages as i64]).is_some();
        assert_eq!(
            [at(pages - 1), at(pages), at(pages + 1)],
            [false, true, false],
            "{name}"
        );
    }
}

/// A layer whose old pages leave gets the program of its own pool, any other that of the whole
/// text; and the attention with a window reads no store that keeps another number of steps.
#[test]
fn the_store_and_the_window_follow_the_plans_store() {
    let [store, window] = [10, 12];
    for (kept, stem) in [
        (None, "keep_g2_d128_c128"),
        (Some(1024), "keep_slid_g2_d128_c128"),
    ] {
        let said = for_store(store, kept).expect("a store");
        assert_eq!(said.builds, [format!("all8_{stem}_r32_bf16")]);
        let has_first = said.variant.buffers.iter().any(|b| b.role == "first");
        assert_eq!(has_first, kept.is_some());
    }
    assert!(for_store(window, Some(1024)).is_ok());
    for kept in [None, Some(1023), Some(1025)] {
        let why = for_store(window, kept).map(drop);
        assert_eq!(
            why,
            Err("the plan's store does not keep the steps of the program's window")
        );
    }
}
