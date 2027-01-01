use super::*;
use crate::catalog::offer::RowSaid;
use crate::pools::latents;
use coral_plan_schema::contract_data::{OperandWire, ViewWire};
use coral_plan_schema::contract_entry::EntryBytes;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::BatchBucketWire;

/// The places of two of [`ROWS`].
const LATENT_IN: usize = 4;
const ATTEND: usize = 5;

fn size(tokens: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: 32,
        tokens,
    }
}

fn said(row: usize, tokens: u64) -> RowSaid {
    (ROWS[row].read)(RowNumbers::Unasked(size(tokens))).expect("a row")
}

/// Every row gives an entry at both step sizes.
#[test]
fn no_row_is_left_out() {
    assert_eq!(
        faults_ranks_latent(&[size(32), size(512)]),
        Vec::<String>::new()
    );
}

/// Each row runs the program of its own sizes: a row is named by its place in the text's list,
/// which another list may move.
#[test]
fn a_row_runs_the_program_of_its_size() {
    let stems = [
        "embed_v102400_w2048",
        "norm_w2048",
        "product_k2048_n384",
        "product_k2048_n576",
        "latent_in_h2_n128_t64_l512_w640_c128_p5120",
        "attend_latent_h2_n128_t64_l512_v128_w640_c128_p5120_m1024_q32",
        "products_summed_k256_n2048",
        "add_w2048",
        "product_k2048_n1368",
        "gate_w1368",
        "products_summed_k1368_n2048",
        "routes_f32_undivided_k2048_n8_t6",
        "experts_shared_e64_k6_w2048_i176_s352",
    ];
    for (row, stem) in stems.iter().enumerate() {
        for tokens in [32, 512] {
            assert_eq!(
                said(row, tokens).builds,
                [format!("all8_{stem}_r{tokens}_bf16")]
            );
        }
    }
    assert_eq!(ROWS.len(), stems.len() + 2);
    let heads = [
        "all8_heads_sampled_k2048_n12800_r32_bf16",
        "all8_picked_heads_sampled_k2048_n12800_of512_r32_bf16",
    ];
    assert_eq!(said(13, 32).builds, [heads[0]]);
    assert_eq!(said(14, 512).builds, [heads[1]]);
}

/// The buffer of `role`.
fn buffer(of: &RowSaid, role: &str) -> BufferIxWire {
    let b = of.variant.buffers.iter().find(|b| b.role == role);
    b.expect(role).buffer
}

/// The first byte of a position at which `v` has its first number, and the byte behind its last.
fn span(v: &ViewWire) -> (i64, i64) {
    let c = &v.cells[0];
    let from = c.offset.linear.constant;
    (from, from + v.bounds[2].constant * c.width as i64)
}

/// The spans that the store writes of a position in the pool of `role`.
fn written(of: &RowSaid, role: &str) -> Vec<(i64, i64)> {
    let pool = buffer(of, role);
    let all = of.contract.events[0].writes.iter();
    let mut all: Vec<_> = all
        .filter(|v| v.cells[0].buffer == pool)
        .map(span)
        .collect();
    all.sort_unstable();
    all
}

/// A position has 1,280 bytes, of which the store writes the first 1,152: the latent and the key's
/// part behind it. The free room is named by no write, in no rank's pool.
#[test]
fn the_free_room_is_never_written() {
    for tokens in [32, 512] {
        let of = said(LATENT_IN, tokens);
        for r in 0..8 {
            let own = format!("pool{r}");
            assert_eq!(written(&of, &own), [(0, 1024), (1024, 1152)], "{own}");
        }
        // Planted: the key's part as wide as its tile.
        let mut wide = of;
        let pool = buffer(&wide, "pool3");
        let writes = &mut wide.contract.events[0].writes;
        let key = writes
            .iter_mut()
            .find(|v| v.cells[0].buffer == pool && span(v).0 == 1024);
        key.expect("the key's part").bounds[2].constant = 128;
        assert_eq!(written(&wide, "pool3"), [(0, 1024), (1024, 1280)]);
    }
}

/// Both stored values are nodes of the store's own text, so a part that reads the pool behind it
/// can take them; and the pool comes back in place.
#[test]
fn what_the_store_keeps_is_computed_there() {
    let of = said(LATENT_IN, 512);
    let mut seen = 0;
    for b in &of.variant.buffers {
        if !b.role.starts_with("pool") {
            continue;
        }
        assert!(matches!(b.bytes, EntryBytes::Pool), "{}", b.role);
        let kept = of
            .contract
            .outputs
            .iter()
            .filter(|o| o.view.cells[0].buffer == b.buffer);
        for o in kept {
            assert!(matches!(o.source, OperandWire::Body(_)), "{}", b.role);
            seen += 1;
        }
    }
    assert_eq!(seen, 16);
}

/// No operand of the attention lies in the free room of a position, in any rank's pool: the ports
/// there are the latent and the key's part.
#[test]
fn the_free_room_is_no_operand() {
    let of = said(ATTEND, 512);
    for r in 0..8 {
        let pool = buffer(&of, &format!("pool{r}"));
        let ports = of.contract.inputs.iter().map(|p| &p.view);
        let own: Vec<_> = ports
            .filter(|v| v.cells[0].buffer == pool)
            .map(span)
            .collect();
        assert_eq!(own, [(0, 1024), (1024, 1152)], "pool{r}");
    }
}

/// The limits of a pool are arguments: requests of 131,072 positions have 1,024 entries of the
/// table, and nothing else of a page changes.
#[test]
fn a_pool_takes_its_limits() {
    let long = latents(2, 128, 131_072, 32, 4_096);
    assert_eq!((long.TABLE_ROW, long.MAX_PAGES), (1_024, 4_096));
    assert_eq!(
        coral_kernel_contract_parts::latent::PagedLatent {
            MAX_LEN: LATENTS_2.MAX_LEN,
            TABLE_ROW: LATENTS_2.TABLE_ROW,
            MAX_PAGES: LATENTS_2.MAX_PAGES,
            ..long
        },
        LATENTS_2
    );
}
