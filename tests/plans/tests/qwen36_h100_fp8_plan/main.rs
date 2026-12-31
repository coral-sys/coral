//! **The plans of the real Qwen3.6-35B-A3B on one H100 from its published FP8 weights**, for the
//! class of 2 requests alone and for every size of a step that the server's catalog lists, with
//! prompts in pieces in the sizes that have more rows than requests. On a CPU, with made-up
//! kernels. The plan verifier refuses codes and scales on the same bytes; the first test here asks
//! more, the exact place of both in every weight.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_runtime_runner::loader::entry_pairs::whole_pairs;
use coral_kernel_h100::pools::{HEADS_16_2, STATES_113};
use coral_test_plans::libraries::Fp8Library;
use coral_planner_lm::plan::PlanRole;
use coral_model_qwen36::Qwen36Fp8;
use coral_device_h100::constants;
use coral_plan_ir::data::{AssertData, CellData, PlanData, VarData, ViewData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::plugin::library::Library;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::values_src::CAUSE_NO_SOURCE;
use coral_plan_units::owned_cells::STORED_ELSEWHERE;
use coral_plan_verifier::formats::{check_formats, WIDTHS};
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::start::check_placement;
use coral_tcb::digest::sha256;
use coral_test_plans::qwen36_h100::{
    fp8_plans_of as plans_of, with_classes_up_to, PAGES, PUBLISHED_FP8,
};
use coral_test_plans::read::{self, ReadPlans};
use coral_test_plans::{config, made_up};
use coral_qwen36_h100_fp8::H100_QWEN36_FP8;
use std::collections::BTreeMap;
use std::sync::LazyLock;

mod other_places;
mod port_layouts;
mod right_kernels;
#[path = "../support/written.rs"]
mod written;
#[path = "../support/launched.rs"]
mod launched;
#[path = "../support/contracts_run.rs"]
mod contracts_run;
#[path = "../support/pool_reads.rs"]
mod pool_reads;
#[path = "../support/state_reads.rs"]
mod state_reads;
#[path = "../support/states_aside.rs"]
mod states_aside;
use contracts_run::contracts_run;

type Whole = LazyLock<Result<ReadPlans, String>>;

static TWO: Whole = LazyLock::new(|| {
    plans_of(
        PUBLISHED_FP8,
        &with_classes_up_to(2, (H100_QWEN36_FP8.catalog)()),
        PAGES,
    )
});
/// The sizes that the catalog itself lists, which are those that a server of this checkpoint plans.
/// So whatever a server offers is what these tests ask.
static ALL: Whole = LazyLock::new(|| plans_of(PUBLISHED_FP8, &(H100_QWEN36_FP8.catalog)(), PAGES));

fn plans(of: &'static Whole) -> Result<&'static ReadPlans, String> {
    of.as_ref().map_err(Clone::clone)
}

/// The bytes of buffer `b`, whose tiles have fixed sizes.
fn bytes(p: &PlanData, b: BufferIx) -> i64 {
    let of = &p.frame.buffers[b.0 as usize];
    let tiles = &p.frame.allocs[of.alloc as usize].tiles;
    tiles
        .iter()
        .skip(of.first as usize)
        .take(of.count as usize)
        .map(|t| t.constant)
        .sum()
}

/// The first byte after the cells `c` of view `v`, for the most items that the plan's parameters
/// allow.
fn end(p: &PlanData, v: &ViewData, c: &CellData) -> i64 {
    let most = |d: u64| {
        let of = &v.bounds[d as usize];
        let live = of.terms.iter().map(|(k, x)| match x {
            VarData::Param(n) => k * p.frame.params[n.0 as usize].1,
            _ => panic!("a bound by no parameter"),
        });
        of.constant + live.sum::<i64>()
    };
    let far = c.offset.linear.terms.iter().map(|(k, x)| match x {
        VarData::Dim(d) => k * (most(*d) - 1),
        _ => panic!("an offset by no coordinate"),
    });
    c.offset.linear.constant + far.sum::<i64>() + c.width as i64
}

/// The cell in words: its buffer, its first byte, the bytes from one place of each coordinate to
/// the next, and its width.
fn said(c: &CellData) -> String {
    let by = c.offset.linear.terms.iter().map(|(k, x)| match x {
        VarData::Dim(d) => format!(" + {k} d{d}"),
        _ => " + another term".to_string(),
    });
    format!(
        "buffer {} at {}{}, {} wide",
        c.buffer.0,
        c.offset.linear.constant,
        by.collect::<String>(),
        c.width
    )
}

/// **The codes and the scales of every value lie apart**, in one buffer that holds both. A weight
/// has the one form that a server's startup takes: at the entry and the exit of each plan its
/// scales begin at the byte after its last code, and its buffer ends with its last scale.
#[test]
fn the_scales_of_every_value_lie_after_its_codes() -> Result<(), String> {
    let (mut wrong, mut weights, mut rows) = (vec![], BTreeMap::<Vec<i64>, usize>::new(), 0);
    for (q, p) in plans(&ALL)?.deployment.plans.iter().enumerate() {
        for fact in p.entry.iter().chain(&p.exit) {
            let AssertData::Stores { view, target } = fact else {
                continue;
            };
            let [code, scale] = &view.cells[..] else {
                continue;
            };
            let b: Vec<i64> = view.bounds.iter().map(|x| x.constant).collect();
            assert_eq!(b.len(), 9, "node {}", target.node.base.0);
            let got = (
                (
                    b[0],
                    b[1],
                    code.buffer == scale.buffer,
                    code.offset.linear.constant,
                    scale.offset.linear.constant,
                ),
                bytes(p, code.buffer),
                (
                    target.group.linear.constant,
                    target.index.linear.constant,
                    target.node.sub,
                ),
            );
            if got != ((1, 1, true, 0, b[2]), b[2] + 4 * b[5] * b[7], (-1, 0, 0)) {
                wrong.push(format!(
                    "plan {q}, weight {} {b:?}: {got:?}",
                    target.node.base.0
                ));
            }
            if !weights.contains_key(&b) {
                println!(
                    "weight {}, bounds {b:?}: {} and {}",
                    target.node.base.0,
                    said(code),
                    said(scale)
                );
            }
            *weights.entry(b).or_default() += 1;
        }
        for unit in &p.units {
            let c = &plans(&ALL)?.deployment.contracts[unit.contract.0 as usize];
            for v in c
                .inputs
                .iter()
                .map(|x| &x.view)
                .chain(c.outputs.iter().map(|x| &x.view))
            {
                let [code, scale] = &v.cells[..] else {
                    continue;
                };
                let all = bytes(p, code.buffer);
                if code.buffer != scale.buffer
                    || scale.offset.linear.constant < end(p, v, code)
                    || end(p, v, scale) > all
                {
                    wrong.push(format!(
                        "plan {q}: {} and {} in {all} bytes",
                        said(code),
                        said(scale)
                    ));
                }
                rows += 1;
            }
        }
    }
    for (b, n) in &weights {
        println!("{n} facts of weights {b:?}");
    }
    println!("{rows} views of kernels");
    assert!(
        wrong.is_empty(),
        "{} wrong: {:#?}",
        wrong.len(),
        &wrong[..wrong.len().min(8)]
    );
    assert!(rows > 0, "no kernel reads a value of codes and scales");
    // Rows and columns of each kind, and the layers that have one: the output of either mixer;
    // queries, keys and values of the attention layers; the recurrent layers' qkv and z; the downs
    // of all 257 experts, the shared one the last; and their gates and ups.
    let facts = 2 * plans(&ALL)?.deployment.plans.len();
    let layers: Vec<_> = weights
        .iter()
        .map(|(b, n)| ([b[3], b[4]], n / facts, n % facts))
        .collect();
    let want = [
        ([2048, 4096], 40, 0),
        ([9216, 2048], 10, 0),
        ([12288, 2048], 30, 0),
        ([257 * 2048, 512], 40, 0),
        ([257 * 1024, 2048], 40, 0),
    ];
    assert_eq!(layers, want);
    Ok(())
}

/// **The load plan names each FP8 weight as a server's start takes it**: the check that a start
/// makes on the fact finds the codes and the scales where the plan has them, and the host's buffer
/// is as long as both. 160 weights: in each of 40 layers what the mixer reads, its output, and the
/// experts' two.
#[test]
fn a_start_takes_every_fact_of_the_load_plan() -> Result<(), String> {
    for of in [&TWO, &ALL] {
        let p = plans(of)?;
        let load = p
            .plans
            .iter()
            .position(|b| b.role == PlanRole::Load)
            .ok_or("no load plan")?;
        let load = &p.deployment.plans[load];
        let mut weights = 0;
        for fact in &load.entry {
            let AssertData::Stores { view, target } = fact else {
                continue;
            };
            let [_, scale] = &view.cells[..] else {
                continue;
            };
            let node = target.node.base.0;
            let l = whole_pairs(fact, vec![])
                .ok_or_else(|| format!("weight {node} is not in the one form"))?;
            let s = l.scales.as_ref().ok_or("no scales")?;
            assert_eq!(
                (l.buffer, l.width, l.key),
                (scale.buffer.0, 1, (-1, 0)),
                "weight {node}"
            );
            assert_eq!((s.start, s.width), (l.count, 4), "weight {node}");
            let blocks = view.bounds[5].constant * view.bounds[7].constant;
            assert_eq!(
                bytes(load, scale.buffer),
                l.count as i64 + 4 * blocks,
                "weight {node}"
            );
            weights += 1;
        }
        assert_eq!(weights, 4 * 40);
    }
    Ok(())
}

fn refusal_of(of: &'static Whole) -> Result<Option<Refusal>, String> {
    let model = read::model(&Qwen36Fp8, config(PUBLISHED_FP8)?)?;
    Ok(verify_plan::<Fp8Library>(&model, &plans(of)?.deployment).err())
}

/// **An output of codes whose scale is left out.** The unit's check asks where the cells of an
/// output lie, and not how many an element has: that is its format's to say (`check_formats`). A
/// plan with one such output is refused before that is asked: who reads the value looks for codes
/// with a scale, and nobody stored them.
#[test]
fn an_output_of_codes_without_its_scale_is_refused() -> Result<(), String> {
    let model = read::model(&Qwen36Fp8, config(PUBLISHED_FP8)?)?;
    let d = &plans(&TWO)?.deployment;
    let coded = |v: &ViewData| v.cells.len() == 2 && v.guards.len() == 2;
    let at: Vec<(usize, usize)> = (0..d.contracts.len())
        .flat_map(|c| (0..d.contracts[c].outputs.len()).map(move |o| (c, o)))
        .filter(|&(c, o)| coded(&d.contracts[c].outputs[o].view))
        .collect();
    assert!(!at.is_empty(), "no unit stores codes");
    let formats = <Fp8Library as Library>::formats(d).ok_or("no formats")?;
    let (n, mut said) = (at.len(), BTreeMap::new());
    for (c, o) in at {
        let mut d = d.clone();
        d.contracts[c].outputs[o].view.cells.truncate(1);
        let alone = check_formats(&d, &formats, &mut 0).err();
        let by = matches!(&alone, Some(Refusal::Failed { cause, .. }) if *cause == WIDTHS);
        assert!(by, "contract {c}, output {o}: {alone:?}");
        match verify_plan::<Fp8Library>(&model, &d).err() {
            Some(Refusal::Failed { rule, cause, .. }) => {
                *said.entry((format!("{rule:?}"), cause)).or_insert(0) += 1;
            }
            other => return Err(format!("contract {c}, output {o}: {other:?}")),
        }
    }
    let unread = ("ReachingDefs".to_string(), CAUSE_NO_SOURCE);
    assert_eq!(said, BTreeMap::from([(unread, n)]));
    Ok(())
}

/// **A store that is not where the value lies**, a megabyte behind it, and the kernel's declaration
/// says the same. Whoever reads the value reads bytes that this unit never stored, and the stores
/// of a step are compared by the bytes beside them.
#[test]
fn a_store_beside_its_value_is_refused_though_the_kernel_declares_it() -> Result<(), String> {
    const BEHIND: i64 = 1 << 20;
    let model = read::model(&Qwen36Fp8, config(PUBLISHED_FP8)?)?;
    let d = &plans(&ALL)?.deployment;
    // Stores of codes whose buffer has room for the megabyte behind the last row.
    let mut at = BTreeMap::new();
    for p in &d.plans {
        for c in p.units.iter().map(|u| u.contract.0 as usize) {
            for (o, x) in d.contracts[c].outputs.iter().enumerate() {
                let v = &x.view;
                let Some((_, VarData::Param(n))) = v.bounds[0].terms.first() else {
                    continue;
                };
                if v.cells.len() != 2 || v.write_units.is_empty() {
                    continue;
                }
                let codes = &v.cells[0].offset.linear;
                let end = codes.constant + p.frame.params[n.0 as usize].1 * v.bounds[2].constant;
                if end + BEHIND <= bytes(p, v.cells[0].buffer) {
                    at.insert((c, o), end);
                }
            }
        }
    }
    let mut said = BTreeMap::new();
    for (c, o) in at.into_keys().take(3) {
        let mut d = d.clone();
        for w in &mut d.contracts[c].outputs[o].view.write_units {
            w.offset.linear.constant += BEHIND;
        }
        let why = made_up::refusal::<Fp8Library<made_up::Kernels>>(&model, &d)?;
        *said.entry(why.map(brief)).or_insert(0) += 1;
    }
    let by = format!("Bindings: {STORED_ELSEWHERE}");
    assert_eq!(said, BTreeMap::from([(Some(by), 3)]));
    Ok(())
}

/// The rule and the cause.
fn brief(r: Refusal) -> String {
    match r {
        Refusal::Failed { rule, cause, .. } => format!("{rule:?}: {cause}"),
        other => format!("{other:?}"),
    }
}

/// Without draft tokens each step writes over its request's state: neither a start nor the store
/// sets one aside.
#[test]
fn a_start_and_the_store_set_no_state_aside() -> Result<(), String> {
    assert_eq!(
        states_aside::set_aside(plans(&ALL)?, STATES_113 as u64),
        Ok(0)
    );
    Ok(())
}

#[test]
fn the_plan_verifier_accepts_the_class_of_two() -> Result<(), String> {
    assert_eq!(refusal_of(&TWO)?, None);
    Ok(())
}

#[test]
fn the_plan_verifier_accepts_every_class() -> Result<(), String> {
    assert_eq!(refusal_of(&ALL)?, None);
    Ok(())
}

/// **A row without a request names no routed expert, at every size of a step**: the kernel that
/// writes the choices is one that is told how many rows have a request. With one user in a step of
/// 2 rows, a build that is not told so would have the second row's products compute nine experts
/// that old memory names.
#[test]
fn a_row_without_a_request_names_no_routed_expert() -> Result<(), String> {
    let mut sizes = 0;
    for p in &plans(&ALL)?.plans {
        let PlanRole::Serving(class) = &p.role else {
            continue;
        };
        let picks: Vec<_> = p
            .kernels
            .iter()
            .filter(|k| k.contains("/moe_pick9"))
            .collect();
        assert_eq!(picks.len(), 40, "{class:?}: one in each layer");
        assert!(
            picks
                .iter()
                .all(|k| k.contains("_kept_") || k.contains("_live_")),
            "{class:?}: {:?}",
            picks[0]
        );
        sizes += 1;
    }
    assert_eq!(sizes, SIZES.len(), "every size of a step");
    Ok(())
}

/// The rows of the sizes that a server offers.
const SIZES: [u64; 12] = [1, 2, 4, 8, 16, 24, 32, 512, 2048, 4096, 6144, 8192];

/// The contracts that run a kernel, by name, and that each size of a step has some of its own.
#[test]
fn the_contracts_that_run_a_kernel() -> Result<(), String> {
    let all = contracts_run(plans(&ALL)?)?;
    let mut list: Vec<_> = all
        .iter()
        .map(|(k, (rows, e))| (*rows, *e, sha256(k)))
        .collect();
    list.sort_unstable();
    for (rows, entry, digest) in &list {
        println!(
            "{rows} rows  {entry}  {}",
            digest
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
    }
    println!(
        "{} for all; by the rows of a step {:?}",
        all.len(),
        SIZES.map(|r| list.iter().filter(|x| x.0 == r).count())
    );
    let sizes: std::collections::BTreeSet<u64> = list.iter().map(|x| x.0).collect();
    assert_eq!(
        sizes.into_iter().collect::<Vec<_>>(),
        SIZES,
        "a size more is offered: look at what it runs"
    );
    Ok(())
}

/// With each contract declared the deployment is certified, that of the class of 2 and that of
/// every size which a server offers; with none it is refused for that alone.
#[test]
fn what_a_server_offers_is_certified_on_made_up_kernels() -> Result<(), String> {
    let model = read::model(&Qwen36Fp8, config(PUBLISHED_FP8)?)?;
    for of in [&TWO, &ALL] {
        let d = &plans(of)?.deployment;
        let why = made_up::refusal_without_origins::<Fp8Library<made_up::Kernels>>(&model, d);
        assert!(
            matches!(
                why,
                Some(Refusal::Failed {
                    rule: Rule::KernelDeclared,
                    ..
                })
            ),
            "{why:?}"
        );
        assert_eq!(
            made_up::refusal::<Fp8Library<made_up::Kernels>>(&model, d)?,
            None
        );
    }
    Ok(())
}

/// The card holds the plans up to the last page that its bytes allow, and is refused one page more.
#[test]
fn the_plans_fit_the_card() -> Result<(), String> {
    let at = constants();
    for of in [&TWO, &ALL] {
        let built = &plans(of)?.built;
        let bytes = |pages: u64| {
            let sizes = [pages as i64, 0, 0, 0, at.max_requests as i64];
            check_placement(built, &sizes, at.first_gpu, at.max_plan_device_bytes).map(|m| m.bytes)
        };
        let page = bytes(2)? - bytes(1)?;
        assert_eq!(page, 10 * HEADS_16_2.PAGE_BYTES as u64);
        let without = bytes(1)? - page;
        let most = (at.max_plan_device_bytes - without) / page;
        println!(
            "{without} bytes and {page} a page, so {most} pages, {} words",
            HEADS_16_2.PAGE as u64 * most
        );
        assert!(most >= PAGES);
        assert_eq!(bytes(most)?, without + most * page);
        assert!(bytes(most + 1).is_err(), "one page more is taken too");
    }
    Ok(())
}

/// **Every build that the plans launch is in the lists of the root that opens them**
/// (`engines/qwen36/h100-fp8-pins`).
#[test]
fn the_roots_lists_hold_every_build_that_the_plans_launch() -> Result<(), String> {
    use coral_qwen36_h100_fp8_pins::{QWEN36_FP8_KERNELS, QWEN36_FP8_PICKS};
    let (all, left) = launched::unlisted(
        &plans(&ALL)?.deployment,
        &[QWEN36_FP8_KERNELS, QWEN36_FP8_PICKS],
    );
    assert!(all > 20, "{all} kernels");
    assert!(
        left.is_empty(),
        "the lists lack these builds, one of each line: {left:#?}"
    );
    Ok(())
}

/// Every read that a serving plan's event declares of a page pool stays on pages which its rows
/// list, whatever a port takes of it.
#[test]
fn every_declared_read_of_a_pool_stays_on_listed_pages() -> Result<(), String> {
    for of in [&TWO, &ALL] {
        pool_reads::check_all(plans(of)?);
    }
    Ok(())
}

/// Every read of a state's unit is of the unit that a live request's word names, by a table of
/// which the plan's own facts speak.
#[test]
fn every_declared_read_of_a_state() -> Result<(), String> {
    for of in [&TWO, &ALL] {
        assert_eq!(state_reads::check_all(plans(of)?), []);
    }
    Ok(())
}
