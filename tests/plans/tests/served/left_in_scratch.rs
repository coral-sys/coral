//! **Whole numbers that one launch of a served contract leaves for a later one, where no fact of
//! the later launch bounds them.** The later launch may make an address of such a number, and then
//! it keeps to its bytes only because the earlier one left it in range. That is trusted, and limit
//! (8) of the trust assumption `kernel-contracts` names the served contracts it is trusted of. This
//! test holds the names against the plans, both ways: a contract of the kind that the row does not
//! name, and a name that no served plan needs. What a launch does with the number is not asked: one
//! that only compares it is counted too. A contract has the name of the declared kernel that its
//! plan says it is of.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_oracle::judge::stored::Elem;
use coral_qwen36_h100::H100_QWEN36;
use coral_plan_ir::data::{
    ArgData, AssertData, ContractData, DeploymentData, EventData, PolicyData, ViewData,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::served_plans::{each_served, served, ServedPlans};

/// The trust assumption, and the page that says the same at length.
const FILES: [&str; 2] = [
    "../../trust/assumptions/kernel-contracts.md",
    "../../docs/guarantee/50b-what-k-says.md",
];
/// What stands before the names in the row's file. They are a list of their own, under the row's
/// table and to the end of the file, one on a line, so that two changes that add one each do not
/// conflict.
const NAMES: &str = "**Limit (8), the served contracts with such numbers**, sorted:\n\n";
/// The part of the page that speaks of them: from its title to that of the next.
const PART: [&str; 2] = [
    "- **Numbers that one launch leaves for the next.**",
    "- **Cached positions of a store that one launch lists for another.**",
];

/// The oracle's `Elem` has no format for these two: codes of FP8 alone, as a rounding leaves them
/// in scratch, and codes with their scales. They are numbers to calculate with, not whole numbers.
const CODES: [&str; 2] = ["coral/fp8-e4m3", "coral/fp8-e4m3-blk"];

/// Whether the cells of `codec` hold whole numbers. A codec that is not known here counts as one.
fn is_integer_codec(policy: &PolicyData, codec: u64) -> bool {
    let row = usize::try_from(codec)
        .ok()
        .and_then(|i| policy.codecs.get(i));
    row.is_none_or(|r| {
        !CODES.contains(&r.id.as_str())
            && Elem::of_codec(&r.id, &r.attributes).map_or(true, Elem::is_integer)
    })
}

/// The buffers whose cells `v` names.
fn cells(v: &ViewData) -> impl Iterator<Item = u64> + '_ {
    v.cells.iter().chain(&v.write_units).map(|c| c.buffer.0)
}

/// Whether the facts that `e` asks hold a word of buffer `b` from below and from above. Which
/// words, and how tightly, is not asked.
fn bounds(e: &EventData, b: u64) -> bool {
    let signs: BTreeSet<bool> = e
        .int_pre
        .iter()
        .filter_map(|f| match f {
            AssertData::AllHold { conclusion, .. } => Some(conclusion),
            _ => None,
        })
        .filter_map(|c| match c.words.as_slice() {
            [(k, w)] if w.buffer.0 == b && *k != 0 => Some(*k > 0),
            _ => None,
        })
        .collect();
    signs.len() == 2
}

/// **The buffers of `c` with whole numbers that a launch writes and a later one is given, with no
/// range asked there**, each with the later event.
fn left_open(d: &DeploymentData, c: &ContractData) -> BTreeSet<(u64, usize)> {
    let (mut left, mut open) = (BTreeSet::new(), BTreeSet::new());
    for (at, e) in c.events.iter().enumerate() {
        let given = e
            .launches
            .iter()
            .flat_map(|l| &l.args)
            .filter_map(|a| match a {
                ArgData::Ptr { buffer, .. } => Some(buffer.0),
                _ => None,
            });
        open.extend(
            given
                .filter(|b| left.contains(b) && !bounds(e, *b))
                .map(|b| (b, at)),
        );
        left.extend(
            e.writes
                .iter()
                .filter(|v| is_integer_codec(&d.policy, v.codec))
                .flat_map(cells),
        );
    }
    open
}

/// What stands between `ends` in `text`.
fn between<'a>(text: &'a str, ends: [&str; 2]) -> Result<&'a str, String> {
    let from = text
        .split_once(ends[0])
        .ok_or_else(|| format!("no `{}`", ends[0]))?
        .1;
    Ok(from
        .split_once(ends[1])
        .ok_or_else(|| format!("nothing ends with `{}`", ends[1]))?
        .0)
}

/// DeepSeek-V4 has fewer layers here than it is served with, so each list of experts is compared by
/// itself. The served model compares eight at once, by the other contract, whose launches are the
/// same.
const FEW: (Named<'_>, Named<'_>) = (("one_list_alike", "H100"), ("lists_alike", "H100"));

/// A contract by its name, with the card that serves it: a contract on two cards stands there
/// twice.
type Named<'a> = (&'a str, &'a str);

/// The names of limit (8) in the text `row`. Refused: a line of another form than a name and its
/// card, or one out of its order; also an empty one, so that nothing stands behind the list which
/// nobody compares.
fn limit_8(row: &str) -> Result<BTreeSet<Named<'_>>, String> {
    let list = row
        .split_once(NAMES)
        .ok_or_else(|| format!("no `{}`", NAMES.trim_end()))?
        .1;
    let (mut names, mut last) = (BTreeSet::new(), ("", ""));
    for line in list.lines() {
        let of = line
            .strip_prefix("- `")
            .and_then(|l| l.split_once("`, "))
            .unwrap_or_default();
        if of.0.is_empty() || of.1.is_empty() || line.matches('`').count() != 2 || of <= last {
            return Err(format!(
                "limit (8): `{line}` is no line \"- `<name>`, <card>\" in the order of the names"
            ));
        }
        names.insert(of);
        last = of;
    }
    Ok(names)
}

/// The names in backticks of `text`.
fn quoted(text: &str) -> BTreeSet<&str> {
    text.split('`').skip(1).step_by(2).collect()
}

/// Where the names `found` in the plans, those of the row and the page do not agree, a sentence
/// each. The page is asked for the names alone.
fn differ(found: &BTreeSet<Named<'_>>, row: &str, page: &str) -> Result<BTreeSet<String>, String> {
    let (row, page) = (limit_8(row)?, quoted(between(page, PART)?));
    let mut out: BTreeSet<String> = found
        .difference(&row)
        .map(|(n, card)| format!("{n} on the {card}: limit (8) does not name it"))
        .collect();
    let more = row.difference(found);
    out.extend(more.map(|(n, card)| {
        format!("{n} on the {card}: limit (8) names it, and no served plan needs that")
    }));
    let names = row.iter().map(|(n, _)| *n).filter(|n| !page.contains(n));
    out.extend(names.map(|n| format!("{n}: 50b does not name it")));
    Ok(out)
}

/// The row and the page as they are now. Read when the test runs, so that no build hangs on a page.
fn texts() -> Result<[String; 2], String> {
    let read = |f: &str| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(f);
        std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
    };
    Ok([read(FILES[0])?, read(FILES[1])?])
}

/// The name of the declared kernel of each contract of `p` that has one.
fn kernels(p: &ServedPlans) -> impl Iterator<Item = (Option<&str>, &ContractData)> {
    p.built
        .origins
        .iter()
        .map(|o| o.as_ref().map(|o| o.name.as_str()))
        .zip(&p.deployment.contracts)
}

/// **Limit (8) names the served contracts whose launches leave each other whole numbers without a
/// range, and no other.** A new one is red here until its contract says the range, or until the row
/// and the page name it.
#[test]
fn limit_8_names_every_number_left_in_scratch() -> Result<(), String> {
    let [row, page] = texts()?;
    let (mut found, mut asked) = (BTreeMap::<(String, &str), usize>::new(), 0);
    for p in each_served(|_| true)? {
        let p = &p?;
        assert_eq!(
            p.built.origins.len(),
            p.deployment.contracts.len(),
            "{}: an origin for each contract",
            p.name()
        );
        for (at, (kernel, c)) in kernels(p).enumerate() {
            asked += 1;
            if !left_open(&p.deployment, c).is_empty() {
                let of = kernel.ok_or_else(|| {
                    format!("{}: contract {at}, of no declared kernel, leaves whole numbers without a range", p.name())
                })?;
                *found
                    .entry((of.to_string(), p.target.card.device_noun))
                    .or_default() += 1;
            }
        }
    }
    println!("{asked} contracts asked, with such numbers: {found:?}");
    let mut names: BTreeSet<Named<'_>> = found
        .keys()
        .map(|(of, card)| (of.as_str(), *card))
        .collect();
    assert!(names.contains(&FEW.0), "{names:?}");
    names.insert(FEW.1);
    assert_eq!(differ(&names, &row, &page)?, BTreeSet::new());

    // Planted: a name that the row lacks, one too many, one with another card, and one that the
    // page alone lacks.
    let why = |s: &str| BTreeSet::from([s.to_string()]);
    let mut less = names.clone();
    assert!(less.remove(&("fa3_split", "H100")));
    let surplus = "fa3_split on the H100: limit (8) names it, and no served plan needs that";
    assert_eq!(differ(&less, &row, &page)?, why(surplus));
    let more: BTreeSet<Named<'_>> = names.iter().copied().chain([("planted", "H100")]).collect();
    assert_eq!(
        differ(&more, &row, &page)?,
        why("planted on the H100: limit (8) does not name it")
    );
    let other = row.replace("- `flash_rows`, H100\n", "- `flash_rows`, MI210\n");
    let two = [
        "on the H100: limit (8) does not name it",
        "on the MI210: limit (8) names it, and no served plan needs that",
    ];
    assert_eq!(
        differ(&names, &other, &page)?,
        two.map(|s| format!("flash_rows {s}")).into()
    );
    let unnamed = page.replace("`flash_rows`", "flash_rows");
    assert_eq!(
        differ(&names, &row, &unnamed)?,
        why("flash_rows: 50b does not name it")
    );
    // And a list in another form: two names on a line, one out of its order, one twice, one with no
    // card, one behind an empty line.
    let (a, b) = ("- `fa3`, H100\n", "- `fa3_split`, H100\n");
    assert!(row.contains(&format!("{a}{b}")));
    for (form, line) in [
        (
            "- `fa3`, `fa3_split`, H100\n".to_string(),
            "- `fa3`, `fa3_split`, H100",
        ),
        (format!("{b}{a}"), "- `fa3`, H100"),
        (format!("{a}{a}{b}"), "- `fa3`, H100"),
        (format!("- `fa3`\n{b}"), "- `fa3`"),
        (format!("{a}\n{b}"), ""),
    ] {
        let refused = differ(&names, &row.replace(&format!("{a}{b}"), &form), &page);
        assert!(
            refused
                .as_ref()
                .is_err_and(|e| e.contains(&format!("`{line}` is no line"))),
            "{refused:?}"
        );
    }
    Ok(())
}

/// **A contract that says the range is not found, and the same without its facts is.** Qwen3.6's
/// experts for a few rows bound the choices that their first launch leaves: both products ask it.
/// Planted: every fact on them taken away, and then the lower ones alone.
#[test]
fn a_range_that_is_asked_is_seen() -> Result<(), String> {
    let mut asked = 0;
    for p in &served(|t| t.name == H100_QWEN36.name)? {
        let d = &p.deployment;
        for c in kernels(p)
            .filter(|(kernel, _)| *kernel == Some("folded_experts"))
            .map(|(_, c)| c)
        {
            assert_eq!(left_open(d, c), BTreeSet::new());
            let left: BTreeSet<u64> = c.events[0]
                .writes
                .iter()
                .filter(|v| is_integer_codec(&d.policy, v.codec))
                .flat_map(cells)
                .collect();
            assert_eq!(left.len(), 1, "the choices alone");
            let without = |gone: &dyn Fn(i64) -> bool| {
                let mut c = c.clone();
                for e in &mut c.events[1..] {
                    e.int_pre.retain(|f| match f {
                        AssertData::AllHold { conclusion, .. } => !conclusion
                            .words
                            .iter()
                            .any(|(k, w)| left.contains(&w.buffer.0) && gone(*k)),
                        _ => true,
                    });
                }
                left_open(d, &c).len()
            };
            assert_eq!(
                [without(&|_| true), without(&|k| k > 0)],
                [2, 2],
                "both products"
            );
            asked += 1;
        }
    }
    println!("{asked} contracts with a range");
    assert!(
        asked > 0,
        "no served contract states such a range: give this test another"
    );
    Ok(())
}

/// Each target that has a test of its own below.
const ALONE: [&str; 19] = [
    "mi210",
    "mi210-drafter",
    "mi210-gemma3",
    "h100",
    "h100-qwen36",
    "h100-deepseek-v2",
    "h100-deepseek-v2-drafter",
    "h100-qwen36-fp8",
    "h100-qwen36-fp8-mtp",
    "h100-two",
    "mi210-gemma3-pictures",
    "h100-deepseek4",
    "h100-deepseek4-drafts",
    "tpu",
    "tpu-v6e",
    "tpu-gemma3",
    "tpu-deepseek2",
    "tpu-deepseek4",
    "tpu-gemma3-pictures",
];

/// What the plans of `target` leave each other without a range and limit (8) or the page does not
/// name, a sentence each. A target that `coral serve` does not list needs no name there. The other
/// way round, a name that no plan needs, is seen only by
/// [`limit_8_names_every_number_left_in_scratch`], which asks all of them together.
fn unnamed(target: &str) -> Result<(), String> {
    let plans = served(|t| t.name == target)?;
    let [row, page] = texts()?;
    let (row, page) = (limit_8(&row)?, quoted(between(&page, PART)?));
    let (mut asked, mut lacks) = (0, BTreeSet::new());
    for p in &plans {
        for (kernel, c) in kernels(p) {
            asked += 1;
            if left_open(&p.deployment, c).is_empty() {
                continue;
            }
            let of = kernel.ok_or_else(|| {
                format!(
                    "{}: a contract of no declared kernel leaves whole numbers without a range",
                    p.name()
                )
            })?;
            if !row.contains(&(of, p.target.card.device_noun)) || !page.contains(of) {
                lacks.insert(format!(
                    "{of} on the {}: limit (8) or page 50b does not name it",
                    p.target.card.device_noun
                ));
            }
        }
    }
    let listed = coral_cli::SERVED.iter().chain(coral_cli::WITHDRAWN);
    let mut listed = listed.chain(coral_cli::UNFINISHED);
    let listed = listed.any(|t| t.name() == target);
    assert_eq!(asked > 0, listed, "{target}: {asked} contracts asked");
    assert_eq!(lacks, BTreeSet::new());
    Ok(())
}

/// A target that `coral serve` lists, or listed until it was withdrawn, and that has no test here
/// would land with numbers that no check before the merge asks for.
#[test]
fn each_listed_target_is_asked_alone() {
    let without: Vec<&str> = coral_cli::SERVED
        .iter()
        .chain(coral_cli::WITHDRAWN)
        .chain(coral_cli::UNFINISHED)
        .map(|t| t.name())
        .filter(|n| !ALONE.contains(n))
        .collect();
    assert_eq!(
        without,
        Vec::<&str>::new(),
        "give each a test below, and its rows in config/consumers/55-limit-8.toml and ci/bar_gate_tests.tsv"
    );
}

#[test]
fn limit_8_has_what_mi210_leaves() -> Result<(), String> {
    unnamed("mi210")
}

#[test]
fn limit_8_has_what_mi210_drafter_leaves() -> Result<(), String> {
    unnamed("mi210-drafter")
}

#[test]
fn limit_8_has_what_mi210_gemma3_leaves() -> Result<(), String> {
    unnamed("mi210-gemma3")
}

#[test]
fn limit_8_has_what_tpu_leaves() -> Result<(), String> {
    unnamed("tpu")
}

#[test]
fn limit_8_has_what_tpu_gemma3_leaves() -> Result<(), String> {
    unnamed("tpu-gemma3")
}

#[test]
fn limit_8_has_what_tpu_deepseek2_leaves() -> Result<(), String> {
    unnamed("tpu-deepseek2")
}

#[test]
fn limit_8_has_what_tpu_gemma3_pictures_leaves() -> Result<(), String> {
    unnamed("tpu-gemma3-pictures")
}

#[test]
fn limit_8_has_what_tpu_v6e_leaves() -> Result<(), String> {
    unnamed("tpu-v6e")
}

#[test]
fn limit_8_has_what_h100_leaves() -> Result<(), String> {
    unnamed("h100")
}

#[test]
fn limit_8_has_what_h100_qwen36_leaves() -> Result<(), String> {
    unnamed("h100-qwen36")
}

#[test]
fn limit_8_has_what_h100_deepseek_v2_leaves() -> Result<(), String> {
    unnamed("h100-deepseek-v2")
}

#[test]
fn limit_8_has_what_h100_deepseek_v2_drafter_leaves() -> Result<(), String> {
    unnamed("h100-deepseek-v2-drafter")
}

#[test]
fn limit_8_has_what_h100_qwen36_fp8_leaves() -> Result<(), String> {
    unnamed("h100-qwen36-fp8")
}

#[test]
fn limit_8_has_what_h100_qwen36_fp8_mtp_leaves() -> Result<(), String> {
    unnamed("h100-qwen36-fp8-mtp")
}

#[test]
fn limit_8_has_what_h100_two_leaves() -> Result<(), String> {
    unnamed("h100-two")
}

#[test]
fn limit_8_has_what_mi210_gemma3_pictures_leaves() -> Result<(), String> {
    unnamed("mi210-gemma3-pictures")
}

#[test]
fn limit_8_has_what_h100_deepseek4_leaves() -> Result<(), String> {
    unnamed("h100-deepseek4")
}

#[test]
fn limit_8_has_what_h100_deepseek4_drafts_leaves() -> Result<(), String> {
    unnamed("h100-deepseek4-drafts")
}

#[test]
fn limit_8_has_what_tpu_deepseek4_leaves() -> Result<(), String> {
    unnamed("tpu-deepseek4")
}
