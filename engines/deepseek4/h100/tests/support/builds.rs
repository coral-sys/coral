//! What the plans of V4 with its drafter launch, and the builds that its startup reads.
//! `src/tests.rs` uses this with a few layers, `tests/whole.rs` once a day with all 43.
use super::{H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS};
use coral_plan_schema::data::ArgWire;
use coral_server_startup::Options;
use coral_server_command::hex;
use std::collections::{BTreeMap, BTreeSet};

/// A launch: its digest, and what the digest does not tell, which is the number of rows for which a
/// library product is called, or a kernel's block size. Two builds can have the same digest;
/// startup takes the one with these numbers.
pub type Launch = (String, Vec<i64>);

/// The builds that V4's startup reads: the name, the digest, whether it is a library product, and
/// its numbers from its manifest. For a product these are the rows, from (exclusive) and to
/// (inclusive); for a kernel the three sizes of its block.
pub fn opened() -> Vec<(&'static str, &'static str, bool, Vec<i64>)> {
    let digests: BTreeMap<&str, &str> = H100_DEEPSEEK4
        .card
        .kernels
        .digests
        .iter()
        .copied()
        .collect();
    let kernels = coral_deepseek4_h100_session::kernels();
    let picks = coral_deepseek4_h100_session::picks();
    let rows = kernels
        .lines()
        .map(|l| (l, false))
        .chain(picks.lines().map(|l| (l, true)));
    let rows = rows.filter(|(l, _)| !l.is_empty() && !l.starts_with('#'));
    rows.map(|(l, product)| {
        let mut words = l.split(' ');
        let (entry, path) = (words.next().expect("a name"), words.next().expect("a file"));
        let at = format!(
            "{}/../../../std/kernels/h100/{path}",
            env!("CARGO_MANIFEST_DIR")
        );
        let text = std::fs::read_to_string(&at).expect("its manifest");
        let line = |of: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(of))
                .map(str::to_string)
        };
        let numbers = if product {
            line("rows ")
        } else {
            line("block ")
        }
        .unwrap_or_default();
        let mut own: Vec<i64> = numbers
            .split([' ', 'x'])
            .filter_map(|n| n.parse().ok())
            .collect();
        own.resize(if product { 2 } else { 3 }, 1);
        (
            entry,
            *digests.get(entry).expect("its digest"),
            product,
            own,
        )
    })
    .collect()
}

/// Those of `launched` that no build in `of` runs: none has the digest together with the rows or
/// the block.
pub fn without_a_build(
    launched: &BTreeSet<Launch>,
    of: &[(&str, &str, bool, Vec<i64>)],
) -> Vec<Launch> {
    let runs = |(digest, own): &Launch| {
        of.iter().any(|(_, d, product, n)| {
            d == digest
                && if *product {
                    n[0] < own[0] && own[0] <= n[1]
                } else {
                    n == own
                }
        })
    };
    launched.iter().filter(|l| !runs(l)).cloned().collect()
}

/// The launches of the plans of `config` with its drafter on four GPUs that have the digest of a
/// build of [`opened`], each with its rows or block. The other launches are printed.
///
/// # Errors
/// What the plan builder refuses, and a product that is called with other arguments than its six.
pub fn launched(config: &str) -> Result<BTreeSet<Launch>, String> {
    let target = &H100_DEEPSEEK4_DRAFTS;
    let options = Options::default();
    let (_, plans) = target
        .sizing(config.as_bytes(), &options, None)?
        .sized(&[])?;
    let opened = opened();
    let products: BTreeSet<&str> = opened.iter().filter(|b| b.2).map(|b| b.1).collect();
    let kernels: BTreeSet<&str> = opened.iter().filter(|b| !b.2).map(|b| b.1).collect();
    let (mut launched, mut others) = (BTreeSet::new(), BTreeSet::new());
    for l in plans
        .deployment
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
    {
        let digest = hex(&l.digest);
        if products.contains(digest.as_str()) {
            let Some(ArgWire::Scalar { value, .. }) = l.args.get(3).filter(|_| l.args.len() == 6)
            else {
                return Err(format!("{digest}: a product with other words than six"));
            };
            launched.insert((digest, vec![value.linear.constant]));
        } else if kernels.contains(digest.as_str()) {
            launched.insert((digest, l.block.iter().map(|b| b.linear.constant).collect()));
        } else {
            others.insert((digest, l.comm.is_some(), l.peer.is_some()));
        }
    }
    println!(
        "V4 AND ITS DRAFTER: {} builds are opened, {} launches by rows or block",
        opened.len(),
        launched.len()
    );
    others
        .iter()
        .for_each(|o| println!("V4 BY NO BUILD (a copy, the host, or all cards together): {o:?}"));
    Ok(launched)
}
