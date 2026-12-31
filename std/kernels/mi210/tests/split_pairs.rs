//! The two kernels of split attention, as a contract launches them together, were built for one
//! another. The decode build cuts a request's positions into segments of its tiles and the reduce
//! build works out from its own tile which segments there are, so with a decode tile of 16 and a
//! reduce tile of 32 a request of 100 positions loses positions 64 to 99.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::catalog;
use coral_plan_schema::binary::{constant, Binary};
use common::paged::PAIR;
use std::collections::BTreeSet;

/// The decode and the reduce of each row of the contract.
fn pairs() -> Vec<[&'static Binary; 2]> {
    (0..)
        .map_while(|n| PAIR(n, 1, 1))
        .map(|p| <[_; 2]>::try_from(p.builds).expect("two launches"))
        .collect()
}

/// The constants of the reduce build, speed or not, that the decode build has with another value or
/// not at all.
fn unlike(decode: &Binary, reduce: &Binary) -> Vec<&'static str> {
    let all = |b: &Binary| b.consts.iter().chain(b.tune).copied().collect::<Vec<_>>();
    let ours = all(decode);
    all(reduce)
        .into_iter()
        .filter(|c| !ours.contains(c))
        .map(|c| c.0)
        .collect()
}

#[test]
fn the_kernels_of_a_served_pair_have_the_same_tile_segments_and_heads() {
    let pairs = pairs();
    for [decode, reduce] in &pairs {
        assert!(decode.entry.starts_with("vua_decode_") && reduce.entry.starts_with("vua_reduce_"));
        assert_eq!(
            unlike(decode, reduce),
            Vec::<&str>::new(),
            "{} and {}",
            decode.entry,
            reduce.entry
        );
        for name in [
            "TILE_SIZE",
            "HEAD_SIZE_PADDED",
            "NUM_SEGMENTS_PER_SEQ",
            "HEAD_SIZE",
            "num_query_heads",
        ] {
            assert_eq!(
                constant(reduce, name),
                constant(decode, name),
                "{} {name}",
                reduce.entry
            );
        }
    }
    // The catalog launches no other pair. The contract has rows of Gemma 3 27B too, which the list
    // at width 4,096 does not have.
    let served: BTreeSet<String> = catalog()
        .entries
        .into_iter()
        .map(|e| e.id)
        .filter(|id| id.contains("vua_"))
        .collect();
    let of_the_contract: BTreeSet<String> = pairs
        .iter()
        .map(|[decode, _]| format!("coral.mi210/{}", decode.entry))
        .collect();
    assert!(
        !served.is_empty() && served.is_subset(&of_the_contract),
        "{served:?} in {of_the_contract:?}"
    );
}

/// A decode tile of 16 against a reduce tile of 32, all else the same: the tile alone is named.
#[test]
fn a_pair_with_two_tiles_is_refused_for_its_tile_alone() {
    let of_16 = |p: &[&'static Binary; 2]| constant(p[0], "TILE_SIZE") == 16;
    let [decode, reduce] = pairs()
        .into_iter()
        .find(of_16)
        .expect("a pair of tiles of 16");
    let mut reduce = *reduce;
    let other = |c: &(&'static str, usize)| if c.0 == "TILE_SIZE" { (c.0, 32) } else { *c };
    assert_eq!(
        (
            constant(decode, "TILE_SIZE"),
            constant(&reduce, "TILE_SIZE")
        ),
        (16, 16)
    );
    reduce.consts = reduce.consts.iter().map(other).collect::<Vec<_>>().leak();
    assert_eq!(unlike(decode, &reduce), ["TILE_SIZE"]);
}
