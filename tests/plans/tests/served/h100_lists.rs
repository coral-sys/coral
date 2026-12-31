//! **What a server on the card opens is what the plans of its targets launch**: the lists of
//! `std/devices/h100` against the plans, by launch digest. Two builds can have one digest under two
//! names, so names say nothing here; its rows or its block tell them apart.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_deepseek4_h100_pins as v4;
use coral_deepseek2_h100::drafter::H100_DEEPSEEK_DRAFTER;
use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_deepseek4_h100::H100_DEEPSEEK4_DRAFTS;
use coral_plan_schema::data::ArgWire;
use coral_llama31_h100::H100;
use coral_qwen36_h100::H100_QWEN36;
use coral_qwen36_h100_fp8::{H100_QWEN36_FP8, H100_QWEN36_FP8_SPECULATIVE};
use coral_qwen36_h100_fp8_pins as fp8;
use coral_server_startup::{Application, Files};
use coral_server_device_h100::CARD;
use coral_server_command::hex;
use coral_test_plans::deepseek::LITE_EAGLE;
use coral_test_plans::deepseek_h100::at_every_step;
use std::collections::{BTreeMap, BTreeSet};

use crate::served_plans::as_started::{self, started};
use crate::served_plans::{started_once, the};
use coral_planner_lm::plan::Plans;

const LLAMA: &str = include_str!("../../../../std/models/configs/llama31_8b.config.json");
const DEEPSEEK: &str = include_str!("../../../../std/models/configs/deepseek_v2_lite.config.json");
const QWEN36: &str = include_str!("../../../../std/models/configs/qwen36_35b_a3b.config.json");
const QWEN36_FP8: &str =
    include_str!("../../../../std/models/configs/qwen36_35b_a3b_fp8.config.json");
/// DeepSeek at every step size of its catalog, of which the target names some: the lists have their
/// builds.
const ALL_STEPS: Application = Application {
    catalog: at_every_step,
    ..H100_DEEPSEEK
};
/// The builds that the lists have for a catalog beside Llama's.
const OPENED: &str = include_str!("../../../../std/kernels/h100/opened.txt");

fn entries(list: &str) -> impl Iterator<Item = &str> {
    list.lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.split(' ').next())
}

/// A launch digest and what it does not name: for a library product the rows that the call passes,
/// since the library takes a pick only for the rows it was made for; for a kernel its block, since
/// the server takes the one of a digest that is registered with the launch's block.
type Launch = (String, Runs);
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Runs {
    Rows(i64),
    Block(Vec<i64>),
}
type Launched = BTreeSet<Launch>;
/// The place of the rows among the six words of a product's call (`lib_words::ROWS` of the
/// backend).
const ROWS: usize = 3;

/// How the name of a join of several cards begins.
const JOIN: &str = "nccl_";

/// The kernels and library products that the plans of `target` launch. A copy of the plan's own, a
/// unit of the host and a join of several cards, which is a call of NCCL's library, are in no list.
fn launched(target: &Application, config: &str) -> Result<Launched, String> {
    launched_by(&started_once(the(target)?, config)?.plans)
}

/// The same of `plans`.
fn launched_by(plans: &Plans) -> Result<Launched, String> {
    let picks: BTreeSet<&str> = digests()
        .filter(|(e, _)| rows_of(e).is_some())
        .map(|(_, d)| d)
        .collect();
    let known: BTreeSet<&str> = digests()
        .filter(|(e, _)| !e.starts_with(JOIN))
        .map(|(_, d)| d)
        .collect();
    let mut out = BTreeSet::new();
    for l in plans
        .deployment
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
    {
        let digest = hex(&l.digest);
        if picks.contains(digest.as_str()) {
            let Some(ArgWire::Scalar { value, .. }) =
                l.args.get(ROWS).filter(|_| l.args.len() == 6)
            else {
                return Err(format!("{digest}: a product with other words than six"));
            };
            assert!(
                value.linear.terms.is_empty() && value.words.is_empty(),
                "{digest}: its rows are no number of the plan"
            );
            out.insert((digest, Runs::Rows(value.linear.constant)));
        } else if known.contains(digest.as_str()) {
            assert!(
                l.block
                    .iter()
                    .all(|b| b.linear.terms.is_empty() && b.words.is_empty()),
                "{digest}: a block of no number"
            );
            out.insert((
                digest,
                Runs::Block(l.block.iter().map(|b| b.linear.constant).collect()),
            ));
        }
    }
    Ok(out)
}

/// The lists that a server on the card opens its kernels and its library products by.
fn opened() -> Result<[&'static str; 2], String> {
    let picks = CARD
        .groups
        .iter()
        .find(|g| g.name == "pick manifests")
        .ok_or("the card has no picks")?;
    match (CARD.kernels.manifests, picks.files) {
        (Files::CommittedList(kernels), Files::CommittedList(picks)) => Ok([kernels, picks]),
        _ => Err("a list of the card is none of paths".into()),
    }
}

fn digests() -> impl Iterator<Item = (&'static str, &'static str)> {
    CARD.kernels.digests.iter().map(|(e, d)| (*e, *d))
}

/// The rows `(lo, hi]` for which the library takes the product of this name: `None` for any other
/// build.
fn rows_of(entry: &str) -> Option<(i64, i64)> {
    let at = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../std/kernels/h100/kernels/cublaslt/manifests"
    );
    let text = std::fs::read_to_string(format!("{at}/{entry}.manifest")).ok()?;
    let (lo, hi) = text
        .lines()
        .find_map(|l| l.strip_prefix("rows "))?
        .split_once(' ')?;
    Some((lo.parse().ok()?, hi.parse().ok()?))
}

/// The block that the manifest of the kernel `entry` says, in three numbers (`block 32x4` is 32, 4
/// and 1).
fn block_of(entry: &str) -> Option<Vec<i64>> {
    let sets = std::fs::read_dir(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../std/kernels/h100/kernels"
    ))
    .ok()?;
    let texts = sets.flatten().filter_map(|d| {
        std::fs::read_to_string(d.path().join("manifests").join(format!("{entry}.manifest"))).ok()
    });
    let line = texts
        .last()?
        .lines()
        .find_map(|l| l.strip_prefix("block ").map(str::to_string))?;
    let mut block: Vec<i64> = line
        .split('x')
        .filter_map(|n| n.trim().parse().ok())
        .collect();
    block.resize(3, 1);
    Some(block)
}

/// Whether the build `entry` with launch digest `digest` runs what `of` launches.
fn runs((entry, digest): (&str, &str), of: &Launch) -> bool {
    digest == of.0
        && match &of.1 {
            Runs::Rows(n) => rows_of(entry).is_some_and(|(lo, hi)| lo < *n && *n <= hi),
            Runs::Block(b) => block_of(entry).is_some_and(|own| own == *b),
        }
}

/// Those of `launched` that no entry of `listed` runs, each with the names of its builds and its
/// rows or block.
fn lacking(launched: &Launched, listed: &BTreeSet<&str>) -> Vec<(Vec<&'static str>, Runs)> {
    let of = |l| {
        digests()
            .filter(move |b| runs(*b, l))
            .map(|(e, _)| e)
            .collect::<Vec<_>>()
    };
    launched
        .iter()
        .map(|l| (of(l), l.1.clone()))
        .filter(|(names, _)| !names.iter().any(|e| listed.contains(e)))
        .collect()
}

/// **Verified startup reads every build that a target's plans launch**, a library product for the
/// very rows of each call and a kernel with the very block, and `opened.txt` names no build that
/// neither Qwen3.6's plans launch nor DeepSeek's, those at every step size of its catalog and those
/// with its draft head. Planted: each line of `opened.txt` that no other listed name stands in for
/// is missed when it is gone; among them are products with one digest.
#[test]
fn a_server_opens_what_the_plans_launch() -> Result<(), String> {
    let listed: BTreeSet<&str> = opened()?.into_iter().flat_map(entries).collect();
    let all = [
        ("Llama", launched(&H100, LLAMA)?),
        ("Qwen3.6", launched(&H100_QWEN36, QWEN36)?),
        ("DeepSeek", launched(&H100_DEEPSEEK, DEEPSEEK)?),
        (
            "DeepSeek at every step size",
            launched_by(&started(&ALL_STEPS, DEEPSEEK)?.plans)?,
        ),
        (
            "DeepSeek with its head",
            launched(&H100_DEEPSEEK_DRAFTER, LITE_EAGLE)?,
        ),
    ];
    for (whose, of) in &all {
        println!(
            "{whose} launches {} builds; {} are listed",
            of.len(),
            listed.len()
        );
        assert!(of.len() > 20, "{whose}");
        assert_eq!(
            lacking(of, &listed),
            vec![],
            "{whose}: no startup reads these; add one name of each to opened.txt and run contract-scaffold sync"
        );
    }

    let digest: BTreeMap<&str, &str> = digests().collect();
    let others: Launched = all[1..]
        .iter()
        .flat_map(|(_, of)| of.iter().cloned())
        .collect();
    let spare: Vec<&str> = entries(OPENED)
        .filter(|e| !others.iter().any(|l| runs((*e, digest[e]), l)))
        .collect();
    assert_eq!(
        spare,
        Vec::<&str>::new(),
        "opened.txt: no plan launches these"
    );

    let (mut missed, mut by_rows) = (0, 0);
    for gone in entries(OPENED) {
        let less: BTreeSet<&str> = listed.iter().copied().filter(|e| *e != gone).collect();
        let without = lacking(&others, &less);
        let stands_in = |l| {
            less.iter()
                .any(|e| digest.get(e).is_some_and(|d| runs((*e, *d), l)))
        };
        let alone = others
            .iter()
            .filter(|l| runs((gone, digest[gone]), l))
            .any(|l| !stands_in(l));
        assert_eq!(!without.is_empty(), alone, "{gone}");
        missed += usize::from(alone);
        by_rows += usize::from(alone && less.iter().any(|e| digest.get(e) == digest.get(gone)));
    }
    println!(
        "{missed} of {} lines are missed when they are gone, {by_rows} by their rows or their block alone",
        entries(OPENED).count()
    );
    assert!(missed > 20 && by_rows > 0);
    Ok(())
}

/// **The same of a server that opens a list of its own**, `lists`, the kernels and the library
/// products: each that the plans of `target` launch stands there, at every step size. One that does
/// not is refused by its name only at a start on a card. Planted: a kernel and a product that the
/// plans launch, gone from the list.
fn opens_its_own_list(
    target: &Application,
    config: &str,
    lists: [&str; 2],
    opened: &str,
) -> Result<(), String> {
    let listed: BTreeSet<&str> = lists.into_iter().flat_map(entries).collect();
    let of = launched(target, config)?;
    println!(
        "{} launches {} builds; {} are listed",
        target.name,
        of.len(),
        listed.len()
    );
    assert!(of.len() > 20, "{}", target.name);
    let lacks = lacking(&of, &listed);
    assert_eq!(
        lacks,
        vec![],
        "{}: its start on a card refuses these; add one name of each to {opened}",
        target.name
    );
    for list in lists {
        let without = |gone: &str| {
            lacking(
                &of,
                &listed.iter().copied().filter(|e| *e != gone).collect(),
            )
        };
        let (gone, missed) = entries(list)
            .map(|e| (e, without(e)))
            .find(|(_, missed)| !missed.is_empty())
            .ok_or("no name of the list is missed when it is gone")?;
        println!("PLANTED {} without {gone}: {missed:?}", target.name);
        assert!(
            missed.iter().all(|(names, _)| names.contains(&gone)),
            "{gone}: {missed:?}"
        );
    }
    Ok(())
}

const V4_LISTS: [&str; 2] = [v4::DEEPSEEK4_KERNELS, v4::DEEPSEEK4_PICKS];
const FP8_LISTS: [&str; 2] = [fp8::QWEN36_FP8_KERNELS, fp8::QWEN36_FP8_PICKS];

/// With one layer of each make: the whole launches the same builds.
#[test]
fn deepseek_v4_with_drafts_opens_what_its_plans_launch() -> Result<(), String> {
    let config = coral_test_plans::v4_slice::one_of_each_make()?;
    opens_its_own_list(
        &H100_DEEPSEEK4_DRAFTS,
        &config,
        V4_LISTS,
        "engines/deepseek4/h100-pins/opened.txt",
    )
}

#[test]
fn fp8_opens_what_its_plans_launch() -> Result<(), String> {
    opens_its_own_list(
        &H100_QWEN36_FP8,
        QWEN36_FP8,
        FP8_LISTS,
        "engines/qwen36/h100-fp8-pins",
    )
}

#[test]
fn fp8_with_drafts_opens_what_its_plans_launch() -> Result<(), String> {
    opens_its_own_list(
        &H100_QWEN36_FP8_SPECULATIVE,
        QWEN36_FP8,
        FP8_LISTS,
        "engines/qwen36/h100-fp8-pins",
    )
}

/// **Every target on the card that `coral serve` lists is asked above**: the listed ones are those
/// with no stand-ins.
#[test]
fn every_served_target_is_asked() {
    let served = as_started::TARGETS
        .iter()
        .map(|(t, _)| t)
        .filter(|t| t.stand_ins.is_empty());
    let served: BTreeSet<&str> = served
        .map(|t| t.name)
        .filter(|n| n.starts_with("h100"))
        .collect();
    let own = [
        &H100_DEEPSEEK_DRAFTER,
        &H100_DEEPSEEK4_DRAFTS,
        &H100_QWEN36_FP8,
        &H100_QWEN36_FP8_SPECULATIVE,
    ];
    let asked = [&H100, &H100_QWEN36, &H100_DEEPSEEK]
        .into_iter()
        .chain(own)
        .map(|t| t.name)
        .collect();
    assert_eq!(served, asked);
}

/// **No name of FP8's lists is one whose code neither of its two servers launches.** One that they
/// launch under another name or for other rows stays: a start asks for each build of a launched
/// digest (`each_list_has_every_build_of_a_digest`). Planted: a kernel of the 16-bit server in the
/// list.
#[test]
fn fp8s_lists_name_no_build_that_nobody_launches() -> Result<(), String> {
    let digest: BTreeMap<&str, &str> = digests().collect();
    let mut of = launched(&H100_QWEN36_FP8, QWEN36_FP8)?;
    of.extend(launched(&H100_QWEN36_FP8_SPECULATIVE, QWEN36_FP8)?);
    let spare = |listed: &[&'static str]| -> Vec<&'static str> {
        let runs_one = |e: &&str| {
            digest
                .get(*e)
                .is_some_and(|d| of.iter().any(|(launched, _)| launched == *d))
        };
        listed.iter().copied().filter(|e| !runs_one(e)).collect()
    };
    let mut listed: Vec<&'static str> = FP8_LISTS.into_iter().flat_map(entries).collect();
    println!("{} are listed, {} launched", listed.len(), of.len());
    assert_eq!(
        spare(&listed),
        Vec::<&str>::new(),
        "engines/qwen36/h100-fp8-pins: no plan launches these"
    );
    let other = "vua_decode_bf16_qh16_g8_d256_p64_s16_i32";
    listed.push(other);
    assert_eq!(spare(&listed), vec![other]);
    Ok(())
}

/// **DeepSeek-V2-Lite's plans launch one code with two blocks**, 1,024 threads for the dense layer
/// and 176 for the experts, and the card's list has it under a third name too, which comes first
/// and has 64. So its server on the pretend card (`fake_serve_h100_deepseek`) starts only since
/// each launch takes the name with its own block.
#[test]
fn deepseek_launches_one_code_with_two_blocks() -> Result<(), String> {
    let mut blocks: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    for (digest, runs) in launched(&H100_DEEPSEEK, DEEPSEEK)? {
        if let Runs::Block(b) = runs {
            blocks.entry(digest).or_default().push(b[0]);
        }
    }
    blocks.retain(|_, b| b.len() > 1);
    let code = digests()
        .find(|(e, _)| *e == "vllm034_silu_and_mul_bf16_v8")
        .ok_or("the card has the build with a block of 64")?
        .1;
    assert_eq!(
        blocks,
        BTreeMap::from([(code.to_string(), vec![176, 1024])])
    );
    Ok(())
}

/// Each build that `listed` lacks though its launch has the digest of a listed one, with a listed
/// one.
fn twins_left_out(listed: &BTreeSet<&str>) -> Vec<(&'static str, &'static str)> {
    let mut of: BTreeMap<&str, &str> = BTreeMap::new();
    for (entry, digest) in digests().filter(|(e, _)| listed.contains(e)) {
        of.entry(digest).or_insert(entry);
    }
    digests()
        .filter(|(e, _)| !listed.contains(e))
        .filter_map(|(e, d)| Some((e, *of.get(d)?)))
        .collect()
}

/// **Each list has every build whose launch has the digest of a listed one**, under whatever name
/// and for whatever rows: a start asks each of them for its manifest (`plan_judged`,
/// `std/backends/gpu-init`), so a list that lacks one refuses the first plan that launches the
/// code. No plan is built here, so a list that somebody joined by hand is found in a second.
/// Planted: each build that shares a digest with another listed one is missed when it is gone.
#[test]
fn each_list_has_every_build_of_a_digest() -> Result<(), String> {
    for (whose, lists) in [
        ("std/devices/h100", opened()?),
        ("engines/deepseek4/h100-pins", V4_LISTS),
        ("engines/qwen36/h100-fp8-pins", FP8_LISTS),
    ] {
        let listed: BTreeSet<&str> = lists.into_iter().flat_map(entries).collect();
        assert_eq!(twins_left_out(&listed), vec![], "{whose}: add these");
        let shared = |digest: &str, but: &str| {
            digests().any(|(e, d)| d == digest && e != but && listed.contains(e))
        };
        let mut planted = 0;
        for (entry, _) in digests().filter(|(e, d)| listed.contains(e) && shared(d, e)) {
            let mut less = listed.clone();
            less.remove(entry);
            let missed: Vec<_> = twins_left_out(&less).into_iter().map(|(e, _)| e).collect();
            assert_eq!(missed, vec![entry], "{whose}");
            planted += 1;
        }
        println!("{whose}: {} builds, {planted} with a twin", listed.len());
        assert!(planted > 1, "{whose}: nothing was planted");
    }
    Ok(())
}
