//! The attention of Gemma 3 27B's layers on each of two GPUs: what tells its rows from Llama's,
//! held to the model and to vLLM's source.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_mi210::binaries::code::*;
use coral_kernel_mi210::catalog::blocks::blocks;
use coral_kernel_mi210::contracts::paged::attention::{split_kv, split_kv_rows, uattn};
use coral_kernel_mi210::pools::{pages_in_range32, HEADS_16_8, HEADS_32_8, MOST_PAGES};
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::declared::OpModeWire;

/// The unified row and the pair of the layers that see all, then of those that see the last 1,024
/// positions.
const ROWS: [(usize, usize); 2] = [(2, 5), (3, 6)];

fn unified(row: usize) -> uattn::Variant {
    // Llama's builds count bytes in 32 bits, so their rows take no more pages than end within that
    // reach.
    let most = if row < ROWS[0].0 {
        pages_in_range32(&HEADS_32_8)
    } else {
        MOST_PAGES
    };
    let p = ParamIxWire;
    uattn::variant(row, p(0), 64, p(1), 32, p(2), most, p(3)).expect("a row")
}

fn pair(row: usize) -> split_kv::Variant {
    let p = ParamIxWire;
    split_kv::variant(
        row,
        p(0),
        32,
        p(1),
        p(2),
        MOST_PAGES,
        p(3),
        blocks(split_kv::LAUNCHES, row, 32, 32),
    )
    .expect("a row")
}

/// The positions that `view`'s guards let row `t` read, one of the `own` rows that the step has of
/// its only request, which has `len` positions with them.
fn through(view: &ViewWire, (t, own): (i64, i64), len: i64) -> Vec<i64> {
    let word = |w: &WordWire| match (w.buffer.0, w.index.constant) {
        (4, 0) => len,
        (5, 0) => 0,
        (5, 1) => own,
        other => panic!("a guard reads {other:?}"),
    };
    let holds = |g: &AffineWire, at: &[i64]| {
        let terms = g.linear.terms.iter().map(|(k, v)| match v {
            VarWire::Dim(d) => k * at[*d as usize],
            other => panic!("a guard of {other:?}"),
        });
        g.linear.constant
            + terms.sum::<i64>()
            + g.words.iter().map(|(k, w)| k * word(w)).sum::<i64>()
            >= 0
    };
    (0..len)
        .filter(|&j| {
            view.guards
                .iter()
                .all(|g| holds(g, &[t, j, 0, 0, j / 16, j % 16]))
        })
        .collect()
}

/// The row of the unified kernel over the whole chat with 128 rows a block: 64 places of one
/// request.
const WIDE: usize = 4;

/// The pair for steps in which a request has several rows, over the whole chat.
fn pair_of_rows() -> split_kv_rows::Variant {
    let p = ParamIxWire;
    split_kv_rows::variant(
        0,
        p(0),
        64,
        p(1),
        32,
        p(2),
        MOST_PAGES,
        p(3),
        blocks(split_kv_rows::LAUNCHES, 0, 64, 32),
    )
    .expect("a row")
}

/// The number that launch `n` of `c` gives the parameter `name` of its build.
fn given(c: &ContractWire, n: usize, build: &Binary, name: &str) -> i64 {
    let at = build
        .params
        .iter()
        .position(|p| p.name == name)
        .expect("a parameter of the build");
    match &c.events[n].launches[0].args[at] {
        ArgWire::Scalar { value, .. }
            if value.linear.terms.is_empty() && value.words.is_empty() =>
        {
            value.linear.constant
        }
        other => panic!("{name} is {other:?}"),
    }
}

/// The scale that a kernel is given is the root's inverse, and its operation names the same number
/// and the same window.
#[test]
fn the_scores_are_divided_by_the_root_of_the_models_number() -> Result<(), &'static str> {
    let bits = |divisor: f64| i64::from(((1.0 / divisor.sqrt()) as f32).to_bits());
    let builds = [
        (
            &UATTN_BF16_QH16_KVH8_D128_P16,
            &VUA_DECODE_BF16_QH16_G2_D128_P16_S16,
        ),
        (
            &UATTN_BF16_QH16_KVH8_D128_P16_W1024,
            &VUA_DECODE_BF16_QH16_G2_D128_P16_S16_W1024,
        ),
    ];
    for (((whole, two), (one, decode)), window) in ROWS.into_iter().zip(builds).zip([0, 1024]) {
        let (a, b) = (unified(whole), pair(two));
        assert_eq!(
            (
                given(&a.contract()?, 0, one, "scale"),
                given(&b.contract()?, 0, decode, "scale")
            ),
            (bits(168.0), bits(168.0))
        );
        // Places, heads, key and value heads, a head's size, any mask, the window, no marks, bf16,
        // the divisor.
        let words = [
            Some(1),
            Some(16),
            Some(8),
            Some(128),
            None,
            Some(window),
            Some(0),
            Some(0),
            Some(168),
        ]
        .to_vec();
        let op = vec![(
            OpModeWire::Compute,
            "coral/attention-scaled",
            words,
            Some(2048),
        )];
        assert_eq!((a.ops()?, b.ops()?), (op.clone(), op));
        assert_eq!((a.S, b.S), (HEADS_16_8, HEADS_16_8));
    }
    assert_eq!(
        (unified(0).DIVISOR, i64::from(unified(0).SCALE_BITS)),
        (128, bits(128.0)),
        "Llama's rows"
    );
    Ok(())
}

/// A row is given every position up to its own, wherever it stands among its request's rows, in the
/// layers with a window too: which of them it sees is its operator's word, 1,024 or all, and the
/// build's.
#[test]
fn a_row_is_given_every_position_up_to_its_own() -> Result<(), &'static str> {
    for rows in ROWS {
        let (one, two) = (unified(rows.0).contract()?, pair(rows.1).contract()?);
        for (c, own) in [(&one, 20), (&two, 1)] {
            for (t, len) in (0..own).flat_map(|t| [1000, 1024, 1040, 1500].map(|len| (t, len))) {
                let given: Vec<i64> = (0..=len - own + t).collect();
                for port in &c.inputs[1..3] {
                    assert_eq!(
                        through(&port.view, (t, own), len),
                        given,
                        "row {t} of {own}, {len} positions"
                    );
                }
            }
        }
    }
    Ok(())
}

/// **A block of 64 rows of a request is the same operation as one of 8**: the same words, the same
/// launch but for its number of blocks, and each row is given every position up to its own. Its
/// masked cells are the up to 63 positions past the row that a later row of its block needs,
/// exactly these for a block's first row, and none past the request's last.
#[test]
fn the_wide_blocks_are_given_what_the_narrow_ones_are() -> Result<(), &'static str> {
    let block = |b: &Binary| b.consts.iter().find(|c| c.0 == "BLOCK_Q").map(|c| c.1);
    let (narrow_build, wide_build) = (
        &UATTN_BF16_QH16_KVH8_D128_P16,
        &UATTN_BF16_QH16_KVH8_D128_P16_M128,
    );
    assert_eq!(
        (block(narrow_build), block(wide_build)),
        (Some(8), Some(64))
    );
    let (narrow, wide) = (unified(ROWS[0].0), unified(WIDE));
    assert_eq!(
        (narrow.entries()?, wide.entries()?),
        (vec![narrow_build.entry], vec![wide_build.entry])
    );
    assert_eq!(narrow.ops()?, wide.ops()?);
    let (a, b) = (narrow.contract()?, wide.contract()?);
    let args = |c: &ContractWire| format!("{:?}", c.events[0].launches[0].args);
    assert_eq!(
        (args(&a), format!("{:?}", a.inputs)),
        (args(&b), format!("{:?}", b.inputs))
    );
    let masked = wide.masked()?;
    assert_eq!(masked.len(), 1);
    let own = 128;
    for len in [128, 129, 1000, 1024, 1087, 1500] {
        for t in 0..own {
            let (last, place) = (len - own + t, t % 64);
            let after: Vec<i64> = (last + 1..=last + 63 - place).collect();
            let named = through(&masked[0], (t, own), len);
            assert!(
                after.iter().all(|j| named.contains(j)),
                "row {t}, {len} positions: {after:?} in {named:?}"
            );
            assert!(
                place != 0 || named == after,
                "row {t}, {len} positions: {named:?} for {after:?}"
            );
            assert!(
                named.len() <= 63 && named.iter().all(|j| (last + 1..len).contains(j)),
                "row {t}, {len}: {named:?}"
            );
            let given = through(&b.inputs[2].view, (t, own), len);
            assert_eq!(
                given,
                (0..=last).collect::<Vec<_>>(),
                "row {t}, {len} positions"
            );
        }
    }
    Ok(())
}

/// A value that the kernel loads for a row, does not set to 0 and multiplies by 0 is in the row's
/// ports or among its masked cells. By the source a block of 8 rows sets to 0 the values before the
/// window of its first row, and loads none past its last row; each row then has weight 0 outside
/// its own window. Those before a row's window are in its ports; the masked cells are those past
/// the row, in the first row of a block exactly these, and in both kinds of layer the same. The
/// pair has one row a request, so none.
#[test]
fn the_masked_cells_are_the_values_that_another_row_of_the_block_needs() -> Result<(), &'static str>
{
    let ((all, all_pair), (window, window_pair)) = (ROWS[0], ROWS[1]);
    assert_eq!(
        (pair(all_pair).masked()?, pair(window_pair).masked()?),
        (vec![], vec![])
    );
    let (later, windowed) = (unified(all).masked()?, unified(window));
    assert_eq!((later.len(), &later), (1, &windowed.masked()?));
    let values = &windowed.contract()?.inputs[2].view;
    let own = 16;
    for len in (1000..1100).chain([16, 17, 1500]) {
        for t in 0..own {
            let (last, place) = (len - own + t, t % 8);
            let (first_row, last_row) = (last - place, last + 7 - place);
            let after: Vec<i64> = (last + 1..=last_row).collect();
            let before = (first_row - 1023).max(0)..(last - 1023).max(0);
            let (named, given) = (
                through(&later[0], (t, own), len),
                through(values, (t, own), len),
            );
            assert!(
                after.iter().all(|j| named.contains(j)),
                "row {t}, {len} positions: {after:?} in {named:?}"
            );
            assert!(
                place != 0 || named == after,
                "row {t}, {len} positions: {named:?} for {after:?}"
            );
            assert!(
                before.clone().all(|j| given.contains(&j)),
                "row {t}, {len} positions: {before:?}"
            );
            assert!(named.len() <= 7 && named.iter().all(|j| !given.contains(j)));
        }
    }
    Ok(())
}

/// **The pair with several rows a request says of a step what the unified kernel says**: the same
/// operation and scale, each row is given every position up to its own, and the values of a block's
/// later rows are its masked cells, since both kernels take 8 rows of one request at a time. It
/// launches a block for each request beside those that the rows fill, as the unified one, and not
/// one for each row.
#[test]
fn the_pair_of_several_rows_is_given_what_the_unified_kernel_is() -> Result<(), &'static str> {
    let (one, two) = (unified(ROWS[0].0), pair_of_rows());
    assert_eq!((one.ops()?, one.masked()?), (two.ops()?, two.masked()?));
    let (a, b) = (one.contract()?, two.contract()?);
    let decode = &VUA_DECODE_BF16_QH16_G2_D128_P16_S16;
    assert_eq!(
        given(&a, 0, &UATTN_BF16_QH16_KVH8_D128_P16, "scale"),
        given(&b, 0, decode, "scale")
    );
    assert_eq!(
        [
            given(&a, 0, &UATTN_BF16_QH16_KVH8_D128_P16, "num_seqs"),
            given(&b, 0, decode, "num_seqs")
        ],
        [32; 2]
    );
    assert_eq!(
        given(&b, 1, &VUA_REDUCE_BF16_QH16_G2_D128_S16, "num_seqs"),
        32
    );
    for own in [1, 7, 8, 9, 20, 64] {
        for (t, len) in (0..own).flat_map(|t| [own, 1000, 1040].map(|len| (t, len.max(own)))) {
            let seen: Vec<i64> = (0..=len - own + t).collect();
            for port in &b.inputs[1..3] {
                assert_eq!(
                    through(&port.view, (t, own), len),
                    seen,
                    "row {t} of {own}, {len} positions"
                );
            }
        }
    }
    Ok(())
}
