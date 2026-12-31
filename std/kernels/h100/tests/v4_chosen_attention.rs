//! DeepSeek-V4-Flash's attention over the window and the entries that an index chose: what differs
//! from its attention over every entry (`v4_window_attention.rs`), written here by hand from
//! `v4_index_rows.cu`, `v4_chosen_rows.cu` and FlashMLA's host code.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;
#[path = "hand/words.rs"]
mod words;

use coral_kernel_h100::contracts::paged::chosen_attention::chosen_attention;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, Given};
use hand::*;
use words::unasked;

fn of(rows: usize) -> Given {
    let more = (
        ParamIxWire(1),
        ParamIxWire(2),
        ParamIxWire(3),
        ParamIxWire(4),
    );
    given!(
        chosen_attention,
        0,
        rows,
        more.0,
        32,
        more.1,
        9,
        more.2,
        9,
        more.3
    )
    .expect("a contract")
}

/// The slots of launch `n` as `name=what`, those with NULL and 0 left out.
fn slots(of: &Given, n: usize) -> Vec<String> {
    let line = &of.launches()[n];
    let (_, all) = line.split_once(": ").expect("a launch's slots");
    all.split(' ').map(str::to_string).collect()
}

#[test]
fn the_second_list_is_made_of_the_choice() {
    for rows in [1usize, 8, 32] {
        let of = of(rows);
        let builds: Vec<_> = of
            .launches()
            .iter()
            .map(|l| l.split(' ').next().unwrap_or("").to_string())
            .collect();
        assert_eq!(
            builds,
            [
                "v4_block_list_i32",
                "v4_index_rows_i32",
                "flashmla_v4_sched_both",
                "v4_chosen_rows_i32",
                "flashmla_v4_sparse_h64",
                "flashmla_combine_bf16_s160"
            ]
        );
        assert_eq!(
            slots(&of, 1),
            [
                "starts=starts",
                "lens=lens",
                "closed=closed",
                "counts=counts_2",
                "requests=32",
                "table_row=4096",
                "every=4",
                "columns=512",
                "each=32",
                "parts=1"
            ]
        );
        assert_eq!(
            slots(&of, 3),
            [
                "choice=choice",
                "starts=starts",
                "closed=closed",
                "table=table_2",
                "list=list_2",
                "requests=32",
                "table_row=4096",
                "each=32",
                "columns=512"
            ]
        );
        // The plan and the attention take the number of places that count, never that of the closed
        // blocks: behind the list's end the kernel would read on.
        for n in [2, 4] {
            let all = slots(&of, n);
            for want in ["params.extra_topk=512", "params.extra_topk_length=counts_2"] {
                assert!(
                    all.contains(&want.to_string()),
                    "launch {n} has no `{want}`: {all:?}"
                );
            }
            assert!(
                !all.iter().any(|s| s.ends_with("=closed")),
                "launch {n}: {all:?}"
            );
        }
        let attended = slots(&of, 4);
        for want in [
            "params.extra_kv=pool_2",
            "params.extra_indices=list_2",
            "params.stride_extra_indices_b=512",
        ] {
            assert!(
                attended.contains(&want.to_string()),
                "no `{want}`: {attended:?}"
            );
        }
    }
}

#[test]
fn a_head_reads_its_window_and_the_entries_that_the_choice_names() {
    let of = of(8);
    let [value] = &of.values()[..] else {
        panic!("one value: {:?}", of.values())
    };
    assert!(
        value.starts_with("out = coral/attend-blocks[16 512 64 64 128 4 512 0](q, sink, "),
        "{value}"
    );
    assert!(value.ends_with(", choice)"), "{value}");
}

/// The window's list, the counts and the plan stand for a whole step; the rows that the choice
/// names are made in each layer.
#[test]
fn the_plan_is_made_once_a_step_and_the_list_in_each_layer() {
    let more = (
        ParamIxWire(1),
        ParamIxWire(2),
        ParamIxWire(3),
        ParamIxWire(4),
    );
    let variant = chosen_attention::variant(0, ROWS, 8, more.0, 32, more.1, 9, more.2, 9, more.3)
        .expect("a row");
    assert_eq!(variant.once(), Ok(3));
}

/// **No launch of a layer finds a byte by a number that it asks nothing of**, once those that run
/// once a step stand apart: above all none by the choice, which comes from another GPU.
#[test]
fn no_byte_is_found_by_a_number_that_nobody_bounds() {
    let of = of(8);
    let (first, rest) = coral_plan_schema::once::cut(of.contract.clone(), 3)
        .expect("three launches that run once a step");
    assert_eq!(unasked(&of, &first.events), [""; 0]);
    assert_eq!(unasked(&of, &rest.events), [""; 0]);
    let by_choice = |v: &ViewWire| {
        let all = v
            .guards
            .iter()
            .chain(v.cells.iter().chain(&v.write_units).map(|c| &c.offset));
        all.flat_map(|a| &a.words)
            .any(|(_, w)| of.name(w.buffer.0) == "choice")
    };
    let events = &rest.events;
    assert!(!events
        .iter()
        .flat_map(|e| e.reads.iter().chain(&e.writes))
        .any(by_choice));
}
