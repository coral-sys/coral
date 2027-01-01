use super::*;
use crate::catalog::offer::RowSaid;
use crate::pools::dealt::{PART_BYTES, POOL};
use coral_plan_schema::contract_data::{OperandWire, ViewWire};
use coral_plan_schema::contract_entry::EntryBytes;
use coral_plan_schema::data::ArgWire;
use coral_plan_schema::ids::BufferIxWire;

/// The places of three of [`ROWS`].
const LATENT_IN: usize = 6;
const ATTEND: usize = 7;
const ATTEND_OF_FEW: usize = 8;

/// The place of the attention of a step.
fn attend_at(size: BatchBucketWire) -> usize {
    let at = [ATTEND, ATTEND_OF_FEW].map(|r| ROWS[r].at.holds(size));
    assert_eq!(at.iter().filter(|a| **a).count(), 1, "{size:?}");
    if at[0] {
        ATTEND
    } else {
        ATTEND_OF_FEW
    }
}

fn said(row: usize, size: BatchBucketWire) -> RowSaid {
    (ROWS[row].read)(RowNumbers::Unasked(size)).expect("a row")
}

/// The buffer of `role`.
fn buffer(of: &RowSaid, role: &str) -> BufferIxWire {
    let b = of.variant.buffers.iter().find(|b| b.role == role);
    b.expect(role).buffer
}

/// Every row gives an entry at each step size of the form, or at those that it is for.
#[test]
fn no_row_is_left_out() {
    assert_eq!(faults_dealt(), Vec::<String>::new());
    assert_eq!(catalog_dealt().entries.len(), ROWS.len());
}

/// Each row runs the program of its own sizes: a row is named by its place in the text's list,
/// which another list may move.
#[test]
fn a_row_runs_the_program_of_its_size() {
    let stems = [
        "dealt8_feed_once_v102400",
        "dealt8_embed_v102400_w2048",
        "dealt8_angles_p131072_d32",
        "dealt8_norm_w2048",
        "dealt8_product_k2048_n3072",
        "dealt8_product_k2048_n576",
        "dealt8_latent_in_h16_n128_t64_l512_w640",
        "dealt8_attend_latent_h16_n128_t64_l512_v128_w640",
        "dealt8_attend_latent_of_few_h16_n128_t64_l512_v128_w640",
        "dealt8_product_k2048_n2048",
        "dealt8_add_w2048",
        "dealt8_products_k2048_n1368",
        "all8_gate_w1368",
        "dealt8_products_summed_k1368_n2048",
        "dealt8_routes_f32_undivided_k2048_n8_t6",
        "dealt8_experts_shared_e64_k6_w2048_i176_s352",
        "dealt8_heads_once_k2048_n12800",
        "dealt8_last_norm_w2048",
        "dealt8_picked_heads_once_k2048_n12800_of512",
        "dealt8_picked_heads_once_k2048_n12800_of1024",
        "dealt8_picked_heads_once_k2048_n12800_of2048",
        "dealt8_heads_greedy_k2048_n12800",
        "dealt8_picked_heads_greedy_k2048_n12800_of512",
        "dealt8_picked_heads_greedy_k2048_n12800_of1024",
        "dealt8_picked_heads_greedy_k2048_n12800_of2048",
    ];
    assert_eq!(ROWS.len(), stems.len());
    let mut seen = 0;
    for (row, stem) in ROWS.iter().zip(stems) {
        for size in STEPS.iter().copied().filter(|s| row.at.holds(*s)) {
            let (requests, rows) = (size.requests, size.tokens);
            let of = match stem {
                s if s.contains("_attend_") => format!("r{rows}_q{requests}"),
                s if s.contains("_picked_") => format!("r{requests}"),
                _ => format!("r{rows}"),
            };
            let of_row = (row.read)(RowNumbers::Unasked(size)).expect("a row");
            assert_eq!(of_row.builds, [format!("{stem}_{of}_bf16")]);
            seen += 1;
        }
    }
    // 14 rows at 10 sizes, the two of the attention at 7 and 3, the two heads without picks at 4,
    // the last norm at the six with prompts, the six heads with picks at two each.
    assert_eq!(seen, 14 * 10 + 10 + 2 * 4 + 6 + 2 * 3 * 2);
}

/// Where the launch's pointers into the one pool stand, in bytes, in the order of its arguments.
fn parts(of: &RowSaid) -> Vec<i64> {
    let pool = buffer(of, "pool");
    let args = &of.contract.events[0].launches[0].args;
    let into = args.iter().filter_map(|a| match a {
        ArgWire::Ptr { buffer, offset } if *buffer == pool => {
            assert!(offset.words.is_empty() && offset.linear.terms.is_empty());
            Some(offset.linear.constant)
        }
        _ => None,
    });
    into.collect()
}

/// Whether eight such pointers cut the pool into runs of equal length, the chips' own in order.
fn are_dealt(at: &[i64]) -> bool {
    let part = (PAGES / 8 * POOL.PAGE_BYTES) as i64;
    at.len() == 8 && at.iter().zip(0..).all(|(at, k)| *at == k * part)
}

/// **The pool is one buffer that both launches name by eight pointers**, an eighth of its pages
/// each, at the same places in every program: what one leaves on a chip the next one finds there.
#[test]
fn every_program_cuts_the_pool_at_the_same_pages() {
    assert_eq!((PAGES / 8, PART_BYTES), (2_560, 2_560 * 256 * 640 * 2));
    let mut seen = 0;
    for size in STEPS {
        for row in [LATENT_IN, attend_at(*size)] {
            let of = said(row, *size);
            let pools = of.variant.buffers.iter();
            let pools = pools.filter(|b| matches!(b.bytes, EntryBytes::Pool));
            assert_eq!(pools.count(), 1);
            assert!(are_dealt(&parts(&of)), "{:?}", of.builds);
            seen += 1;
        }
    }
    assert_eq!(seen, 20);
    // Planted: two chips exchanged; one twice; one page further; one missing.
    let own = parts(&said(ATTEND, STEPS[0]));
    let (mut turned, mut twice, mut further) = (own.clone(), own.clone(), own.clone());
    turned.swap(2, 5);
    twice[3] = twice[2];
    further[7] += POOL.PAGE_BYTES as i64;
    for wrong in [&turned[..], &twice, &further, &own[..7]] {
        assert!(!are_dealt(wrong), "{wrong:?}");
    }
}

/// The first byte of a position at which `v` has its first number, and the byte behind its last.
fn span(v: &ViewWire) -> (i64, i64) {
    let c = &v.cells[0];
    let from = c.offset.linear.constant;
    (from, from + v.bounds[2].constant * c.width as i64)
}

/// The spans of a position in the pool that some of the views `all` name.
fn spans<'a>(of: &RowSaid, all: impl Iterator<Item = &'a ViewWire>) -> Vec<(i64, i64)> {
    let pool = buffer(of, "pool");
    let own = all.filter(|v| v.cells[0].buffer == pool);
    let mut own: Vec<_> = own.map(span).collect();
    own.sort_unstable();
    own
}

/// A position has 1,280 bytes: the latent, the key's part, and 128 that are left free. The store
/// writes the first two alone, both are nodes of its own text, and they are the attention's only
/// operands there.
#[test]
fn the_free_room_is_neither_written_nor_an_operand() {
    const KEPT: [(i64, i64); 2] = [(0, 1024), (1024, 1152)];
    for size in STEPS {
        let mut of = said(LATENT_IN, *size);
        assert_eq!(spans(&of, of.contract.events[0].writes.iter()), KEPT);
        let pool = buffer(&of, "pool");
        let kept = of.contract.outputs.iter();
        let kept = kept.filter(|o| o.view.cells[0].buffer == pool);
        assert!(kept
            .clone()
            .all(|o| matches!(o.source, OperandWire::Body(_))));
        assert_eq!(kept.count(), 2);
        let attend = said(attend_at(*size), *size);
        let ports = attend.contract.inputs.iter().map(|p| &p.view);
        assert_eq!(spans(&attend, ports), KEPT);
        // Planted: the key's part as wide as its tile.
        let writes = &mut of.contract.events[0].writes;
        let key = writes
            .iter_mut()
            .find(|v| v.cells[0].buffer == pool && span(v).0 == 1024);
        key.expect("the key's part").bounds[2].constant = 128;
        let wide = spans(&of, of.contract.events[0].writes.iter());
        assert_eq!(wide, [(0, 1024), (1024, 1280)]);
    }
}

/// The buffers of a row whose name ends in the number of a chip, each name once, without it.
fn a_chip_each(of: &RowSaid) -> Vec<&'static str> {
    let stem = |n: &'static str| n.trim_end_matches(|c: char| c.is_ascii_digit());
    let names = of.variant.buffers.iter().map(|b| b.role);
    let mut all: Vec<_> = names.filter(|n| stem(n) != *n).map(stem).collect();
    all.sort_unstable();
    all.dedup();
    all
}

/// **What all chips need is there once, and is read through one port**: only what the model's cut
/// deals out has a buffer for each chip, and the choices and tokens, given or taken. A row
/// read through a port a chip would want seven copies that nobody writes.
#[test]
fn only_what_is_cut_has_a_buffer_a_chip() {
    const EXPERTS: &[&str] = &["down", "gate_up", "shared_down", "shared_gate", "shared_up"];
    let mut seen = 0;
    for (row, of) in ROWS.iter().enumerate() {
        let cut: &[&str] = match row {
            0 => &["beside", "last", "tok"],
            1..=10 => &[],
            11 => &["w", "y"],
            12 => &["gate", "up", "y"],
            13 => &["w", "x"],
            14 => &["ids", "w"],
            15 => EXPERTS,
            16 | 21 => &["beside", "out", "w"],
            17 => &["y"],
            _ => &["beside", "k", "out", "w", "x"],
        };
        for size in STEPS.iter().copied().filter(|s| of.at.holds(*s)) {
            assert_eq!(a_chip_each(&said(row, size)), cut, "row {row}");
            seen += 1;
        }
    }
    assert_eq!(seen, 14 * 10 + 10 + 2 * 4 + 6 + 2 * 3 * 2);
    // Planted: the router over eight ranks, which reads its row through a port a chip.
    let n = RowNumbers::Unasked(STEPS[0]);
    let (live, rows) = n.live("ROWS").expect("rows");
    let ranks = crate::contracts::ranks::experts::all_routes::variant(1, live, rows);
    let ranks = crate::catalog::offer::said(&ranks.expect("a row")).expect("a contract");
    assert_eq!(a_chip_each(&ranks), ["ids", "w", "weights", "x"]);
}
