//! The kernels over a pool of 64 positions a page, Qwen3.6's: each launch slot by slot, by the
//! build's own names, against numbers worked out here from the model's shape (Qwen3.6: 16 query
//! heads, 2 key and value heads, 256 values each) and the kernel's source.
//!
//! Not held: what the kernel does with them. Only a run on a card shows that.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;

use coral_kernel_h100::binaries::code;
use coral_kernel_h100::declared::table_digest_of;
use coral_kernel_h100::contracts::paged::{kv_write::kv_write, split_kv::split_kv};
use coral_kernel_h100::pools::{most_pages, HEADS_16_2};
use coral_kernel_contract_parts::paged::PagedKv;
use coral_plan_schema::binary::{Binary, BinaryUse};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use hand::{PAGES, REQUESTS, ROWS, SLOTS};

/// How many heads of queries and of keys the model has, and its pool.
const WHOLE: (i64, i64, PagedKv) = (16, 2, HEADS_16_2);

/// A contract's buffers, as its row gives them.
type Buffers = Vec<(BufferIxWire, &'static str, BinaryUse, Option<u64>)>;

/// The build called `entry`, which has a launch digest.
fn build(entry: &str) -> &'static Binary {
    assert!(
        table_digest_of(entry).is_some(),
        "{entry} has no launch digest"
    );
    code::ALL
        .iter()
        .find(|b| b.entry == entry)
        .unwrap_or_else(|| panic!("no build {entry}"))
}

/// What `launch` gives each slot of `build`, by its name: `x + bytes` for a pointer into buffer
/// `x`, else the number.
fn given(build: &Binary, launch: &LaunchWire, buffers: &Buffers) -> Vec<(&'static str, String)> {
    let whole = |a: &AffineWire| {
        assert!(
            a.words.is_empty() && a.linear.terms.is_empty(),
            "{a:?} is no constant"
        );
        a.linear.constant
    };
    let said = |arg: &ArgWire| match arg {
        ArgWire::Null => "null".to_string(),
        ArgWire::Scalar { value, .. } => whole(value).to_string(),
        ArgWire::Ptr { buffer, offset } => {
            let name = buffers
                .iter()
                .find(|b| b.0 == *buffer)
                .expect("a buffer of the contract")
                .1;
            format!("{name} + {}", whole(offset))
        }
    };
    assert_eq!(launch.args.len(), build.params.len(), "{}", build.entry);
    build
        .params
        .iter()
        .map(|p| p.name)
        .zip(launch.args.iter().map(said))
        .collect()
}

/// The numbers of a launch's grid or block.
fn numbers(all: &[AffineWire]) -> Vec<i64> {
    all.iter().map(|a| a.linear.constant).collect()
}

/// A page is 64 rows of keys, 2 heads of 256 values each, then as many of values: 65,536 bytes of
/// keys and 65,536 values in all. The values are read out of the fused row, 16 query heads with a
/// gate as wide, then keys, then values: 8,192 + 512 + 512. A program has a thread for each key
/// value, 512 at most.
#[test]
fn the_store_of_a_joined_key_is_launched_with_the_pools_numbers() -> Result<(), &'static str> {
    let (nth, (queries, keys, pool)) = (1, WHOLE);
    for rows in [1, 8, 2048] {
        let variant = kv_write::variant(
            nth,
            ROWS,
            rows,
            REQUESTS,
            rows.min(32),
            PAGES,
            most_pages(&pool),
            SLOTS,
        )?;
        let (contract, buffers) = (variant.contract()?, variant.buffers()?);
        let [event] = &contract.events[..] else {
            panic!("one launch")
        };
        let launch = &event.launches[0];
        let wide = keys * 256;
        let want = [
            ("key", "k + 0".to_string()),
            ("value", "v + 0".to_string()),
            ("key_cache", "kv + 0".to_string()),
            ("value_cache", format!("kv + {}", 64 * wide * 2)),
            ("slot_mapping", "slots + 0".to_string()),
            ("block_stride", (2 * 64 * wide).to_string()),
            ("page_stride", wide.to_string()),
            ("head_stride", "256".to_string()),
            ("key_stride", wide.to_string()),
            ("value_stride", (queries * 512 + 2 * wide).to_string()),
            ("num_heads", keys.to_string()),
            ("head_size", "256".to_string()),
            ("block_size", "64".to_string()),
            ("k_scale", "null".to_string()),
            ("v_scale", "null".to_string()),
            ("kv_scale_stride", "0".to_string()),
        ];
        assert_eq!(given(build(variant.entries()?[0]), launch, &buffers), want);
        assert_eq!(
            (numbers(&launch.grid), numbers(&launch.block)),
            (vec![rows as i64, 1, 1], vec![wide, 1, 1])
        );
        // The key is the node that joins 64 turned values of each head with the 192 others; the
        // value is the product's.
        let ops: Vec<_> = variant.ops()?.into_iter().map(|o| (o.1, o.2)).collect();
        let words = |all: &[i64]| all.iter().map(|w| Some(*w as u64)).collect::<Vec<_>>();
        assert_eq!(
            ops,
            [
                ("coral/concat", words(&[keys, 64, 192])),
                ("coral/matmul", words(&[1, wide, 2048, 0]))
            ]
        );
    }
    Ok(())
}

/// One row a request. A page of the table is 64 positions, so a request of 262,144 has 4,096 words.
/// Strides count values: 65,536 from page to page, 512 from position to position, 256 from head to
/// head. The scale is the f32 `1 / sqrt(256)`. The kernel takes `rows / 2 + rows` blocks of 2 query
/// rows, a program for each key head and each of 16 segments; the second joins them, a program a
/// row and query head.
#[test]
fn the_split_pair_is_launched_with_the_pools_numbers() -> Result<(), &'static str> {
    let bits = |x: f32| x.to_bits().to_string();
    let (nth, (queries, keys, pool)) = (0, WHOLE);
    for rows in [1, 2, 32] {
        let variant =
            split_kv::variant(nth, ROWS, rows, REQUESTS, PAGES, most_pages(&pool), SLOTS)?;
        let (contract, buffers, n) = (variant.contract()?, variant.buffers()?, rows.to_string());
        let [decode, reduce] = &contract.events[..] else {
            panic!("two launches")
        };
        assert_eq!(
            (&decode.preds[..], &reduce.preds[..]),
            (&[][..], &[0][..]),
            "the second waits for the first"
        );
        let (wide, position) = ((queries * 256).to_string(), (keys * 256).to_string());
        let (page, values) = (
            (2 * 64 * keys * 256).to_string(),
            format!("kv + {}", 64 * keys * 256 * 2),
        );
        let want: [(&'static str, &str); 29] = [
            ("output_ptr", "null"),
            ("query_ptr", "q + 0"),
            ("key_cache_ptr", "kv + 0"),
            ("value_cache_ptr", &values),
            ("block_tables_ptr", "table + 0"),
            ("seq_lens_ptr", "lens + 0"),
            ("scale", &bits(1.0 / 256_f32.sqrt())),
            ("out_scale", &bits(1.0)),
            ("softcap", "0"),
            ("block_table_stride", "4096"),
            ("query_stride_0", &wide),
            ("query_stride_1", "256"),
            ("output_stride_0", &wide),
            ("output_stride_1", "256"),
            // Read by no code of this build.
            ("qq_bias_stride_0", "16"),
            ("rswa_prefix_lens_ptr", "null"),
            ("stride_k_cache_0", &page),
            ("stride_k_cache_1", &position),
            ("stride_k_cache_2", "256"),
            ("stride_v_cache_0", &page),
            ("stride_v_cache_1", &position),
            ("stride_v_cache_2", "256"),
            ("query_start_len_ptr", "starts + 0"),
            ("num_seqs", &n),
            ("segm_output_ptr", "partial + 0"),
            ("segm_max_ptr", "max + 0"),
            ("segm_expsum_ptr", "sum + 0"),
            ("global_scratch", "null"),
            ("profile_scratch", "null"),
        ];
        let owned = |all: &[(&'static str, &str)]| {
            all.iter()
                .map(|(s, holds)| (*s, holds.to_string()))
                .collect::<Vec<_>>()
        };
        let builds = variant.entries()?;
        assert_eq!(
            given(build(builds[0]), &decode.launches[0], &buffers),
            owned(&want)
        );
        let blocks = rows as i64 / 2 + rows as i64;
        assert_eq!(
            (
                numbers(&decode.launches[0].grid),
                numbers(&decode.launches[0].block)
            ),
            (vec![blocks, keys, 16], vec![128, 1, 1])
        );
        let want = [
            ("output_ptr", "out + 0"),
            ("segm_output_ptr", "partial + 0"),
            ("segm_max_ptr", "max + 0"),
            ("segm_expsum_ptr", "sum + 0"),
            ("seq_lens_ptr", "lens + 0"),
            ("num_seqs", &n),
            ("out_scale_inv", &bits(1.0)),
            ("output_stride_0", &wide),
            ("output_stride_1", "256"),
            ("block_table_stride", "4096"),
            ("query_start_len_ptr", "starts + 0"),
            ("global_scratch", "null"),
            ("profile_scratch", "null"),
        ];
        assert_eq!(
            given(build(builds[1]), &reduce.launches[0], &buffers),
            owned(&want)
        );
        assert_eq!(
            (
                numbers(&reduce.launches[0].grid),
                numbers(&reduce.launches[0].block)
            ),
            (vec![rows as i64, queries, 1], vec![128, 1, 1])
        );
        assert_eq!(
            variant.masked()?,
            vec![],
            "a row is its request's last: nothing behind it is loaded"
        );
    }
    Ok(())
}
