//! The rule of the recurrent layer over draft tokens: its builds for few requests give each head to
//! several blocks, and which numbers of their launches are not those of the build for many is
//! written here by hand.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::declared::table_digest_of;
use coral_kernel_h100::contracts::rows::recurrent_drafts::gated_delta_drafts_step;
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_plan_schema::contract_form::digested;
use given::{given, Given};
use hand::{REQUESTS, ROWS};

/// Every number that differs between the launches of `whole` and of `split`, in a line for each
/// launch: the builds, the blocks, then each slot by its name. A slot that passes a buffer passes
/// the same one from the same byte.
fn changed(whole: &Given, split: &Given) -> Vec<String> {
    let (all, own) = (whole.launches(), split.launches());
    assert_eq!(all.len(), own.len());
    let parts = |line: &str| {
        line.split([' ', ',', '[', ']'])
            .filter(|x| !x.is_empty())
            .map(String::from)
            .collect::<Vec<_>>()
    };
    let line = |(a, b): (&String, &String)| {
        let (a, b) = (parts(a), parts(b));
        assert_eq!(a.len(), b.len(), "{a:?} {b:?}");
        let differ = a.iter().zip(&b).filter(|(a, b)| a != b);
        differ
            .map(|(a, b)| format!("{a} > {}", b.rsplit('=').next().expect("a word")))
            .collect::<Vec<_>>()
            .join(", ")
    };
    all.iter().zip(&own).map(line).collect()
}

/// **The rule over draft tokens for few requests is the same but for its build and the blocks of a
/// head**: four for up to two requests, two for up to four, as vLLM takes them. The digest that a
/// plan's launch carries, put in by the build's name as the catalog does it, is that of the row's
/// own build in the generated table, another one for each of the three.
#[test]
fn the_rule_for_few_requests_takes_a_head_in_parts() {
    let at = |nth| given!(gated_delta_drafts_step, nth, 16, REQUESTS, 4).expect("a contract");
    let whole = at(0);
    for (nth, parts) in [(1, 4), (2, 2)] {
        let rule = "gdn_mtp_post_conv_f32_vh2_silu_split";
        let mut split = at(nth);
        assert_eq!(
            changed(&whole, &split),
            [
                String::new(),
                format!("{rule}1 > {rule}{parts}, 1 > {parts}")
            ]
        );
        // And with the blocks of row 0 it is that contract, word for word: what it reads, writes,
        // asks and says.
        split.contract.events[1].launches[0].grid[2] =
            whole.contract.events[1].launches[0].grid[2].clone();
        assert_eq!(split.contract, whole.contract, "row {nth}");
        assert_eq!(split.ops, whole.ops, "row {nth}");
        assert_eq!(split.buffers, whole.buffers, "row {nth}");
    }
    let carried = [(0, 1), (1, 4), (2, 2)].map(|(nth, parts)| {
        let variant = gated_delta_drafts_step::variant(nth, ROWS, 16, REQUESTS, 4).expect("a row");
        let (contract, builds) = (
            variant.contract().expect("a contract"),
            variant.entries().expect("its builds"),
        );
        let made = digested(contract, &builds, table_digest_of).expect("a digest for each launch");
        let digest = made.events[1].launches[0].digest.clone();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        let name = format!("gdn_mtp_post_conv_f32_vh2_silu_split{parts}");
        let own = LAUNCH_DIGESTS
            .iter()
            .find(|(entry, _)| *entry == name)
            .expect("in the table");
        assert_eq!(hex, own.1, "{name}");
        hex
    });
    assert!(carried[0] != carried[1] && carried[1] != carried[2] && carried[0] != carried[2]);
}
