//! The catalog's answers for the paged kernels and the rotary turn, each held whole by its pin, and
//! what stands beside them: the cells that a launch loads and multiplies by 0, and the pages past
//! which a contract is refused.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::paged::{over_the_pool, PAGES, REQUESTS, ROWS, SLOTS};
use common::{pinned::hold_all, pins::PAGED};
use coral_kernel_mi210::catalog::{blocks::blocks, masked_family};
use coral_kernel_mi210::contracts::paged::attention::{split_kv, uattn};
use coral_kernel_mi210::contracts::paged::attention_slid::{
    split_kv_rows_slid, split_kv_slid, uattn_slid,
};
use coral_kernel_mi210::pools::{pages_in_range32, HEADS_16_4, HEADS_16_8, HEADS_32_8};
use coral_plan_schema::data::ContractWire;
use std::collections::BTreeSet;

#[test]
fn every_answer_is_the_pinned_one_and_a_changed_one_is_not() {
    hold_all(&PAGED);
    // No row over the pool is without a pin.
    let served: BTreeSet<&str> = over_the_pool().iter().map(|p| p.builds[0].entry).collect();
    let pinned: BTreeSet<&str> = PAGED
        .iter()
        .map(|e| e.id)
        .filter(|id| !id.starts_with("ind_"))
        .collect();
    assert_eq!(served, pinned);
}

/// The unified kernel and the prefix kernel have one list of masked cells, at every class where
/// they are served. So have the split pair where a request may have several rows, and the contract
/// that gives answers and prompts a kernel each. The other kernels over the pool have none. A
/// kernel that no row launches is refused: its list is not known. What the lists hold is compared
/// with the values that a block loads in `meaning.rs`.
#[test]
fn the_kernels_that_load_past_a_row_say_which_cells() {
    for of in over_the_pool() {
        let entry = of.builds[0].entry;
        let lists = masked_family(entry, of.rows, of.requests)
            .expect("a served kernel")
            .map(|(_, views)| views.len());
        // The split pair loads past a row only where a request has several.
        let pair = entry.starts_with("vua_") && of.rows > of.requests;
        let loads = pair
            || ["uattn_", "pfx_", "starts_parted", "prompts_parted"]
                .iter()
                .any(|of| entry.starts_with(of));
        assert_eq!(lists, loads.then_some(1), "{}", of.name());
    }
    // The catalog at width 5,376 is asked too: a prompt's step, and one row a request.
    for (entry, requests, rows) in [
        ("uattn_bf16_qh16_kvh8_d128_p16_w1024_r32", 32, 256),
        ("starts_parted", 32, 1024),
        ("uattn_bf16_qh16_kvh8_d128_p16", 32, 512),
        ("uattn_bf16_qh16_kvh8_d128_p16_m128", 32, 1024),
        ("uattn_bf16_qh16_kvh8_d128_p16_w1024_r32_m128", 32, 1024),
        ("vua_decode_bf16_qh16_g2_d128_p16_s16", 8, 8),
        ("vua_decode_bf16_qh16_g2_d128_p16_s64", 8, 7),
        ("vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_r32", 8, 8),
        (
            "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_rows_r32",
            11,
            12,
        ),
    ] {
        assert!(masked_family(entry, rows, requests).is_ok(), "{entry}");
    }
    // And that of a record with a picture: the values behind a row's group, and in a window those
    // before the row's own.
    for (entry, lists) in [
        ("uattn_bf16_qh16_kvh8_d128_p16_mm8", 1),
        ("uattn_bf16_qh16_kvh8_d128_p16_w1024_mm8", 2),
    ] {
        for rows in [320, 384, 512, 576, 704, 1024, 2048] {
            let views = masked_family(entry, rows, 32)
                .expect("a served kernel")
                .expect("masked cells")
                .1;
            assert_eq!(views.len(), lists, "{entry} at {rows} rows");
        }
    }
    assert!(masked_family("a_kernel_of_no_list", 1, 1).is_err());
}

/// K and V are behind pointers that count bytes in 32 bits, so the pool has to end within their
/// reach: one page more is refused where the contract is made.
#[test]
fn one_page_past_the_reach_is_refused_at_the_capture() {
    const WHY: &str =
        "a launch reaches past 2 GB from a pointer whose build keeps 32-bit distances";
    let whole = |n, most| {
        uattn::variant(n, ROWS, 64, REQUESTS, 32, PAGES, most, SLOTS).and_then(|r| r.contract())
    };
    let pair = |n, most| {
        split_kv::variant(
            n,
            ROWS,
            32,
            REQUESTS,
            PAGES,
            most,
            SLOTS,
            blocks(split_kv::LAUNCHES, n, 32, 32),
        )
        .and_then(|r| r.contract())
    };
    // The two over a store whose old pages leave.
    let whole_slid = |n, most| {
        uattn_slid::variant(n, ROWS, 64, REQUESTS, 32, PAGES, most, SLOTS)
            .and_then(|r| r.contract())
    };
    let pair_slid = |n, most| {
        split_kv_slid::variant(n, ROWS, 32, REQUESTS, PAGES, most, SLOTS).and_then(|r| r.contract())
    };
    let rows_slid = |n, most| {
        split_kv_rows_slid::variant(n, ROWS, 48, REQUESTS, 32, PAGES, most, SLOTS)
            .and_then(|r| r.contract())
    };
    type Make<'a> = &'a dyn Fn(usize, usize) -> Result<ContractWire, &'static str>;
    let (one, two, wide) = (&HEADS_32_8, &HEADS_16_4, &HEADS_16_8);
    let made: [(Make, &[_]); 5] = [
        (&whole, &[one, two]),
        (&pair, &[one, one, two, two, two]),
        (&whole_slid, &[wide, wide, wide]),
        (&pair_slid, &[wide]),
        (&rows_slid, &[wide, wide]),
    ];
    for (make, pools) in made {
        for (n, pool) in pools.iter().enumerate() {
            let most = pages_in_range32(pool);
            assert!(make(n, most).is_ok(), "row {n} at {most} pages");
            let why = make(n, most + 1).expect_err("a pool past the reach");
            assert!(why.contains(WHY), "row {n}: {why}");
        }
        assert_eq!(make(usize::MAX, 1), Err("the contract has no such variant"));
    }
}
