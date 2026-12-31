//! The kernels whose build counts bytes from K and from V in 32 bits, by the marks in their
//! manifests: their contracts bound the pages by that reach, at every event. The other kernels over
//! the pool have no mark, and their bound is that of the pages' numbers.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use coral_kernel_mi210::pools::{pages_in_range32, HEADS_16_4, HEADS_32_8, MOST_PAGES};
use coral_plan_schema::data::*;
use common::paged::{over_the_pool, PAGES};
use common::slots::manifest;
use std::collections::BTreeSet;

/// Whether the manifest of `entry` marks K, and V. None where it names neither: a launch without
/// the pool, or AMD's kernel, whose places are 32-bit words in its own code, with the pair's bound.
fn marks(entry: &str) -> Option<[bool; 2]> {
    let text = manifest(entry);
    let [k, v] = [["key_cache_ptr", "K_cache"], ["value_cache_ptr", "V_cache"]].map(|names| {
        let line = text.lines().find(|l| {
            names
                .iter()
                .any(|n| l.starts_with(&format!("param {n} ptr 16")))
        });
        line.map(|l| l.ends_with(" range32"))
    });
    assert_eq!(k.is_some(), v.is_some(), "{entry}: one of K and V is named");
    Some([k?, v?])
}

/// The most pages each event of `c` takes, by its fact over the pages alone.
fn most(c: &ContractWire) -> Vec<i64> {
    let fact = |e: &EventWire| {
        e.int_pre.iter().find_map(|f| match f {
            AssertWire::AllHold {
                rank: 0,
                conclusion,
                ..
            } if conclusion.words.is_empty()
                && conclusion.linear.terms == [(-1, VarWire::Param(PAGES))] =>
            {
                Some(conclusion.linear.constant)
            }
            _ => None,
        })
    };
    c.events
        .iter()
        .map(|e| fact(e).expect("a fact bounds the pages"))
        .collect()
}

#[test]
fn a_contract_bounds_the_pages_by_the_marks_of_its_build() {
    assert_eq!(
        [&HEADS_32_8, &HEADS_16_4].map(pages_in_range32),
        [32_767, 65_535]
    );
    let (mut marked, mut free) = (BTreeSet::new(), BTreeSet::new());
    for of in over_the_pool() {
        // One marked build bounds the whole contract: where a step's rows go apart, two of its
        // launches have the pool.
        let mut under = None;
        for build in &of.builds {
            let Some([k, v]) = marks(build.entry) else {
                continue;
            };
            assert_eq!(k, v, "{}: one of K and V is marked", build.entry);
            if k { &mut marked } else { &mut free }.insert(build.entry);
            under = Some(k || under == Some(true));
        }
        let under = under.unwrap_or_else(|| panic!("{}: no launch names the pool", of.name()));
        // The pool of all 32 heads has pages of 64 KiB, that of half of them pages of half the
        // size.
        let page = of
            .contract
            .inputs
            .iter()
            .map(|p| &p.view)
            .chain(of.contract.outputs.iter().map(|o| &o.view));
        let page = page.flat_map(|v| &v.cells).flat_map(|c| {
            c.offset
                .words
                .iter()
                .map(|w| w.0)
                .chain(c.offset.linear.terms.iter().map(|t| t.0))
        });
        let pool = if page.max() == Some(65_536) {
            &HEADS_32_8
        } else {
            &HEADS_16_4
        };
        let want = if under {
            pages_in_range32(pool)
        } else {
            MOST_PAGES
        } as i64;
        assert_eq!(
            most(&of.contract),
            vec![want; of.contract.events.len()],
            "{}",
            of.name()
        );
    }
    // The unified kernel in both its builds and the decode of the split pair, of both plans; the
    // write and the prefix kernel have no mark.
    assert_eq!(
        (marked.len(), free.len()),
        (4 + 5, 2 + 2),
        "{marked:?}, {free:?}"
    );
}
