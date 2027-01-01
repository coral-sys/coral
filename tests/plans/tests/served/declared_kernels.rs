//! **Every kernel that a served plan runs is one that its card declares, and a launch that is wrong
//! in one thing is none** ([`wrong_launches`]). The plans are built as a start builds them, with
//! the origins that the planner writes; the kernels are those that the target's own root names. No
//! record of a test is asked: a plan of a size that nobody ever ran passes by the same check.
//! Nobody lists the faults either: each argument of each build that a plan launches is changed,
//! alone.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_test_plans::libraries::V4Library;
use coral_test_plans::libraries::Fp8Library;
use coral_test_plans::libraries::{H100LmLibrary, LmLibrary};
use coral_model_qwen36::Qwen36Fp8;
use coral_device_h100::H100Kernels;
use coral_device_mi210::Mi210Kernels;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{
    kind_width, AffineData, AssertData, CellData, ContractData, DeploymentData, LinearData,
    PlanData, VarData, ViewData, WordData,
};
use coral_plan_ir::ids::{BufferIx, ContractIx, PlanIx};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::kernels::{DeclaredKernel, DeclaredOp, KernelDeclarations, PartAsked};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::contract_bytes::placed::{OriginData, RolePlace};
use coral_plan_devices::declared::{DeclarationCheck, DeclaredVerdict};
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_server_startup::Application;
use coral_llama31_h100::H100;
use coral_llama31_mi210::MI210;
use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_deepseek4_h100::{H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS};
use coral_qwen36_h100_fp8::{H100_QWEN36_FP8_SPECULATIVE};
use coral_gemma3_mi210::{MI210_GEMMA3, MI210_GEMMA3_PICTURES};
use coral_test_plans::moved::places;
use coral_test_plans::qwen36_h100::{fp8_plans_of, with_classes_up_to, PAGES, PUBLISHED_FP8};
use coral_test_plans::wrong_launches::{builds, wrong_launches, Build};
use coral_test_plans::{config, read};
use coral_qwen36_h100_fp8::H100_QWEN36_FP8;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::time::Instant;

use crate::served_plans::as_started::{deepseek_v4_whole, on_card, TARGETS};
use crate::served_plans::{started_once, the, Once};

/// What a startup with the library `L` says of a deployment: none, it opens.
type Asked = fn(&ModelData, &DeploymentData, &[Option<OriginData>]) -> Option<Refusal>;
/// What the declarations of `L` say of one contract.
type VerdictOf = fn(&DeploymentData, &[Option<OriginData>], PlanIx, ContractIx) -> DeclaredVerdict;

fn opens<L: ServedLibrary>(
    m: &ModelData,
    d: &DeploymentData,
    o: &[Option<OriginData>],
) -> Option<Refusal> {
    verify_deployment::<L>(m, d, o).err()
}

fn verdict<L: ServedLibrary>(
    d: &DeploymentData,
    o: &[Option<OriginData>],
    p: PlanIx,
    c: ContractIx,
) -> DeclaredVerdict {
    DeclarationCheck::<L>::of(d, o).contract_verdict(p, c)
}

/// The kernels of `K`, whose last answer is remembered: thousands of questions behind each other
/// change only where a contract's buffers lie, and the declaration is the same.
struct Remembered<K>(PhantomData<K>);

/// A question of [`Remembered`], the card's name first, and its answer.
type Said = (
    (&'static str, String, u64, Vec<i64>),
    Option<DeclaredKernel>,
);

thread_local! {
    static LAST: RefCell<Option<Said>> = const { RefCell::new(None) };
}

/// `x` once more.
fn again(x: &DeclaredKernel) -> DeclaredKernel {
    let op = |o: &DeclaredOp| DeclaredOp {
        id: o.id.clone(),
        words: o.words.clone(),
    };
    DeclaredKernel {
        contract: x.contract.clone(),
        ops: x.ops.iter().map(op).collect(),
        codecs: x.codecs.clone(),
        params: x.params.clone(),
        roles: x.roles.clone(),
        places: x.places.clone(),
        masked: x.masked.clone(),
    }
}

impl<K: KernelDeclarations> KernelDeclarations for Remembered<K> {
    fn target() -> &'static str {
        K::target()
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        LAST.with_borrow_mut(|last| {
            let same = |((card, n, r, a), _): &Said| {
                (*card, n.as_str(), *r, a.as_slice()) == (K::target(), name, row, args)
            };
            if !last.as_ref().is_some_and(same) {
                let asked = (K::target(), name.to_string(), row, args.to_vec());
                *last = Some((asked, K::declared(name, row, args)));
            }
            last.as_ref()
                .and_then(|(_, answer)| answer.as_ref().map(again))
        })
    }

    fn program(parts: &[PartAsked], inner: &[bool]) -> Option<Vec<u8>> {
        K::program(parts, inner)
    }
}

/// The library that the root of `target` opens with.
fn library(target: &Application) -> (Asked, VerdictOf) {
    match target.name {
        n if n.starts_with("mi210") => (
            opens::<LmLibrary<Mi210Kernels>>,
            verdict::<LmLibrary<Remembered<Mi210Kernels>>>,
        ),
        n if n.contains("fp8") => (
            opens::<Fp8Library<H100Kernels>>,
            verdict::<Fp8Library<Remembered<H100Kernels>>>,
        ),
        n if n == H100_DEEPSEEK4.name || n == H100_DEEPSEEK4_DRAFTS.name => (
            opens::<V4Library<H100Kernels>>,
            verdict::<V4Library<Remembered<H100Kernels>>>,
        ),
        _ => (
            opens::<H100LmLibrary<H100Kernels>>,
            verdict::<H100LmLibrary<Remembered<H100Kernels>>>,
        ),
    }
}

/// The builds of the card of `target`.
fn builds_of(target: &Application) -> Vec<Build> {
    if target.name.starts_with("mi210") {
        use coral_kernel_mi210::binaries::{code, coll, matmul};
        builds(
            &[code::ALL, coll::ALL, matmul::ALL].concat(),
            coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS,
        )
    } else {
        use coral_kernel_h100::binaries::{code, coll, matmul, matmul_v4};
        builds(
            &[code::ALL, coll::ALL, matmul::ALL, matmul_v4::ALL].concat(),
            coral_kernel_h100::launch_digests::LAUNCH_DIGESTS,
        )
    }
}

/// What the check says of a kernel that is not in the card's table.
const NO_SUCH: &str = "the target declares no such kernel, row or size";

/// Targets, each with the `config.json` that its plans are built from.
type Those = Vec<(&'static Application, String)>;

/// The targets of `card` that are opened whole here: all but the one of Qwen3.6 FP8 with draft
/// tokens, whose startup takes over two minutes. Its own tests ask both halves of it:
/// `the_plan_verifier_accepts_model_and_drafter_together`, and of the card's own table
/// `every_kernel_of_the_plans_is_one_that_the_card_lets_run` (`qwen36_h100_fp8_mtp`).
fn opened_here(card: &str) -> Result<Those, String> {
    let mut those = on_card(card)?;
    those.retain(|(t, _)| t.name != H100_QWEN36_FP8_SPECULATIVE.name);
    Ok(those)
}

/// The H100's targets in three parts, each with tests of its own, so that they run beside each
/// other: each of the two of DeepSeek-V4 asks more than all the others together.
#[derive(Clone, Copy, PartialEq, Eq)]
enum H100Part {
    DeepSeek4,
    DeepSeek4Drafts,
    AllOthers,
}

/// The targets of [`on_card`] in `part`. A target that is new is one of the others until it has a
/// part here.
fn on_h100(part: H100Part) -> Result<Those, String> {
    let mut those = on_card("h100")?;
    those.retain(|(t, _)| {
        let of = match t.name {
            n if n == H100_DEEPSEEK4.name => H100Part::DeepSeek4,
            n if n == H100_DEEPSEEK4_DRAFTS.name => H100Part::DeepSeek4Drafts,
            _ => H100Part::AllOthers,
        };
        of == part
    });
    Ok(those)
}

/// Asks `ask` of each target of `those`, on each number of GPUs, each on a thread of its own, and
/// gives what failed. Fewer than `least`: a list lost its targets.
fn each(
    those: &Those,
    least: usize,
    ask: impl Fn(&str, &Application, &Once) -> Result<(), String> + Sync,
) -> Result<(), String> {
    let wrong: Vec<String> = std::thread::scope(|s| {
        let ask = &ask;
        let all: Vec<_> = those
            .iter()
            .map(|(t, c)| {
                s.spawn(move || {
                    let name = format!("{} on {} GPUs", t.name, t.config.world.devices);
                    let begun = Instant::now();
                    let built = started_once(the(t)?, c)?;
                    println!("{name}: built in {:.1?}", begun.elapsed());
                    ask(&name, t, &built).map_err(|why| format!("{name}: {why}"))
                })
            })
            .collect();
        assert!(all.len() >= least, "{} targets, not {least}", all.len());
        all.into_iter()
            .filter_map(|t| {
                t.join()
                    .unwrap_or_else(|_| Err("a panic".to_string()))
                    .err()
            })
            .collect()
    });
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

/// The refused contracts `refused`, each with its plan and why, by the name and the row of its
/// kernel: how many, the first, and the first one's buffers that begin at one byte, by their places
/// in the declaration.
fn by_name(origins: &[Option<OriginData>], refused: &[(u64, u64, String)]) -> String {
    let mut of: BTreeMap<(String, &str), Vec<(u64, u64)>> = BTreeMap::new();
    for (p, c, why) in refused {
        let name = origins[*c as usize]
            .as_ref()
            .map_or("no kernel".into(), |o| {
                format!("{} variant {}", o.name, o.variant)
            });
        of.entry((name, why.as_str())).or_default().push((*p, *c));
    }
    let told = |((name, why), all): (&(String, &str), &Vec<(u64, u64)>)| {
        let (p, c) = all[0];
        let at = origins[c as usize].as_ref().map_or(&[][..], |o| &o.places);
        let one = |(i, j): &(usize, usize)| {
            (at[*i].buffer, at[*i].at.constant) == (at[*j].buffer, at[*j].at.constant)
        };
        let pairs: Vec<_> = (0..at.len())
            .flat_map(|j| (0..j).map(move |i| (i, j)))
            .filter(one)
            .collect();
        format!(
            "{} of {name}: {why}; first plan {p} contract {c}, buffers at one byte {pairs:?}",
            all.len()
        )
    };
    of.iter().map(told).collect::<Vec<_>>().join("\n  ")
}

/// **Each served target's plans open**: the kernels are what is asked, for a contract without its
/// origin is refused. Of the targets of Gemma 3 each contract is asked alone: a whole startup of
/// theirs takes longer than this test may, and [`plans_open_whole`] has one of each. Of DeepSeek-V4
/// each is asked alone first, so that a refusal names all of them, and then its plans open.
fn plans_run_declared_kernels(those: &Those, least: usize) -> Result<(), String> {
    each(those, least, |name, target, Once { model, plans }| {
        let (opens, of) = library(target);
        let origins = origins_of(plans.origins.clone());
        let (model, d) = (
            model_of(model.clone()),
            deployment_of(plans.deployment.clone()),
        );
        let known = origins.iter().flatten().count();
        println!(
            "{name}: {} plans, {} contracts, {known} with an origin",
            d.plans.len(),
            d.contracts.len()
        );
        let runs = |(p, q): (u64, &PlanData)| {
            q.units
                .iter()
                .map(|u| (p, u.contract.0))
                .collect::<Vec<_>>()
        };
        let all: BTreeSet<(u64, u64)> = (0..).zip(&d.plans).flat_map(runs).collect();
        let bare: Vec<Option<OriginData>> = origins.iter().map(|_| None).collect();
        let first = all
            .iter()
            .find(|(_, c)| origins.get(*c as usize).is_some_and(Option::is_some));
        let &(p, c) = first.ok_or("no contract with an origin")?;
        if !matches!(
            of(&d, &bare, PlanIx(p), ContractIx(c)),
            DeclaredVerdict::Lacks(_)
        ) {
            return Err(format!(
                "plan {p} contract {c} is declared without its origin"
            ));
        }
        let asked = Instant::now();
        let lacks = |&(p, c): &(u64, u64)| match of(&d, &origins, PlanIx(p), ContractIx(c)) {
            DeclaredVerdict::Lacks(why) => Some(why.to_string()),
            _ => None,
        };
        let gemma3 = target.name.starts_with(GEMMA3_TARGET);
        if gemma3 || [H100_DEEPSEEK4.name, H100_DEEPSEEK4_DRAFTS.name].contains(&target.name) {
            let refused: Vec<(u64, u64, String)> = all
                .iter()
                .filter_map(|&(p, c)| lacks(&(p, c)).map(|why| (p, c, why)))
                .collect();
            println!(
                "{name}: {} contracts, each asked alone in {:.1?}",
                all.len(),
                asked.elapsed()
            );
            let told = || {
                format!(
                    "{} are refused:\n  {}",
                    refused.len(),
                    by_name(&origins, &refused)
                )
            };
            if !refused.is_empty() {
                return Err(told());
            }
            if gemma3 {
                return Ok(());
            }
        }
        match opens(&model, &d, &origins) {
            None => println!("{name}: opens, asked in {:.1?}", asked.elapsed()),
            Some(refused) => return Err(format!("{refused:?}")),
        }
        Ok(())
    })
}

/// **Planted: one contract of Llama's plans on an H100 by the name of a kernel that the card's
/// table lacks.** The start refuses the plans for that contract; with its own name they open, which
/// [`every_h100_plan_runs_declared_kernels`] asks.
#[test]
fn a_start_refuses_a_kernel_that_the_cards_table_lacks() -> Result<(), String> {
    const NOT_IN_THE_TABLE: &str = "a_kernel_of_no_card";
    let has = |of: &str| {
        coral_kernel_h100::declared::KERNELS
            .iter()
            .any(|k| k.text.name == of)
    };
    assert!(
        !has(NOT_IN_THE_TABLE),
        "the card's table has it now: take another"
    );
    let those = opened_here(H100.name)?;
    let (target, config) = those
        .iter()
        .find(|(t, _)| t.name == H100.name)
        .ok_or("no Llama")?;
    let one = started_once(the(target)?, config)?;
    let (opens, _) = library(target);
    let (model, d) = (
        model_of(one.model.clone()),
        deployment_of(one.plans.deployment.clone()),
    );
    let mut origins = origins_of(one.plans.origins.clone());
    let at = d
        .plans
        .iter()
        .flat_map(|p| p.units.iter())
        .map(|u| u.contract.0);
    let planted = at
        .into_iter()
        .find(|c| origins[*c as usize].is_some())
        .ok_or("no kernel")?;
    origins[planted as usize].as_mut().ok_or("no origin")?.name = NOT_IN_THE_TABLE.into();
    let said = opens(&model, &d, &origins);
    assert!(
        matches!(&said, Some(Refusal::Failed { rule: Rule::KernelDeclared, cause: NO_SUCH, site, .. }) if site.contract == Some(ContractIx(planted))),
        "{said:?}"
    );
    Ok(())
}

/// The plans of the H100's targets, but for the one with speculative decoding.
#[test]
fn every_h100_plan_runs_declared_kernels() -> Result<(), String> {
    plans_run_declared_kernels(&opened_here("h100")?, 2)
}

/// The plans of the MI210's targets, but for the one with pictures, whose test is the next: every
/// check before a landing runs both, each in a process with a limit of its own.
#[test]
fn every_mi210_plan_runs_declared_kernels() -> Result<(), String> {
    let mut those = opened_here("mi210")?;
    let all = those.len();
    those.retain(|(t, _)| t.name != MI210_GEMMA3_PICTURES.name);
    assert_eq!(
        those.len() + 1,
        all,
        "the target with pictures is one of them"
    );
    plans_run_declared_kernels(&those, 2)
}

/// The plans of Gemma 3 with pictures on two MI210s, beside those of the card's quickest target:
/// all but Gemma's text.
#[test]
fn every_mi210_plan_with_pictures_runs_declared_kernels() -> Result<(), String> {
    let mut those = opened_here("mi210")?;
    those.retain(|(t, _)| t.name != GEMMA3_TARGET);
    assert!(
        those
            .iter()
            .any(|(t, _)| t.name == MI210_GEMMA3_PICTURES.name),
        "the target with pictures is one of them"
    );
    plans_run_declared_kernels(&those, 2)
}

/// The served target of Gemma 3 27B, text alone.
const GEMMA3_TARGET: &str = "mi210-gemma3";

/// The plans of `name` on each number of GPUs that it is served on pass every rule of a startup,
/// the kernels' among them.
fn plans_open_whole(name: &str) -> Result<(), String> {
    let mut of = TARGETS.iter().filter(|(t, _)| t.name == name).peekable();
    of.peek().ok_or("no target of that name")?;
    of.try_for_each(|&(target, config)| {
        let w = &target.config.world;
        let built = started_once(the(target)?, config)?;
        let Once { model, plans } = &*built;
        let (opens, _) = library(target);
        let refused = opens(
            &model_of(model.clone()),
            &deployment_of(plans.deployment.clone()),
            &origins_of(plans.origins.clone()),
        );
        println!(
            "{} on {} GPUs: opens: {}",
            target.name,
            w.devices,
            refused.is_none()
        );
        refused.map_or(Ok(()), |why| {
            Err(format!("{} on {} GPUs: {why:?}", target.name, w.devices))
        })
    })
}

/// Llama 3.1 8B on one MI210 and on two. The plan of each step with several rows of a request has
/// room for draft tokens, and one with a row of each takes none.
#[test]
fn the_plans_of_llama_with_draft_tokens_open() -> Result<(), String> {
    takes_draft_tokens(MI210.name, 5)?;
    plans_open_whole(MI210.name)
}

/// DeepSeek-V2-Lite on one H100.
#[test]
fn the_plans_of_deepseek_with_draft_tokens_open() -> Result<(), String> {
    takes_draft_tokens(H100_DEEPSEEK.name, 7)?;
    plans_open_whole(H100_DEEPSEEK.name)
}

/// Each plan of `name` with several rows of a request takes as many draft tokens as fit beside its
/// last one, `most` at the most, and one with a row of each takes none: on each number of GPUs that
/// it serves.
fn takes_draft_tokens(name: &str, most: u64) -> Result<(), String> {
    let of: Vec<_> = TARGETS.iter().filter(|(t, _)| t.name == name).collect();
    if of.is_empty() {
        return Err("no such target".into());
    }
    for &&(target, config) in &of {
        let w = &target.config.world;
        let built = started_once(the(target)?, config)?;
        let sizes = coral_test_plans::start::sizes(&built.plans).map_err(|e| format!("{e:?}"))?;
        for s in sizes.iter().flatten() {
            println!(
                "{} GPUs: {} requests, {} tokens: {} draft tokens",
                w.devices, s.max_requests, s.max_steps, s.max_proposed_tokens
            );
            let want = if s.max_requests == s.max_steps {
                0
            } else {
                (s.max_steps - 1).min(most)
            };
            if s.max_proposed_tokens != want {
                return Err(format!("on {} GPUs {s:?}: {want} draft tokens", w.devices));
            }
        }
    }
    Ok(())
}

/// **Each small step of Gemma 3 with draft tokens launches the builds made for its number of
/// rows**, by the digests in its plan: a step without a build of its own would run the next larger
/// one, and nothing else would say so. Two builds of one code have one digest and stand for each
/// other, as the head's up to 16 rows do.
///
/// The target with pictures has the weights of q, k and v, and of o twice and takes the small-batch
/// kernel for them to four rows; that of text alone has them once, a row for each input, which that
/// kernel does not read. In the layers with a window both take the split pair for several rows a
/// request.
#[test]
fn the_small_steps_of_gemma_3_with_draft_tokens_have_their_own_builds() -> Result<(), String> {
    small_steps_launch(&MI210_GEMMA3, false)?;
    small_steps_launch(&MI210_GEMMA3_PICTURES, true)
}

fn small_steps_launch(target: &Application, twice: bool) -> Result<(), String> {
    let config = TARGETS
        .iter()
        .find(|(t, _)| t.name == target.name)
        .ok_or("no such target")?
        .1;
    let built = started_once(the(target)?, config)?;
    let (plans, known) = (&built.plans, builds_of(target));
    // Of each code its first build.
    let code = |entry: &str| {
        let of = known.iter().find(|b| b.entry == entry)?;
        known
            .iter()
            .find(|b| b.digest == of.digest)
            .map(|b| b.entry)
    };
    let launched = |rows: u64, steps: u64| -> Result<BTreeSet<&str>, String> {
        let role = PlanRole::Serving(BatchBucketWire {
            requests: rows,
            tokens: steps,
        });
        let at = plans
            .plans
            .iter()
            .position(|p| p.role == role)
            .ok_or(format!("no plan of {rows}, {steps}"))?;
        let units = plans.deployment.plans[at].units.iter();
        let contracts = units.map(|u| &plans.deployment.contracts[u.contract.0 as usize]);
        let launches = contracts.flat_map(|c| &c.events).flat_map(|e| &e.launches);
        let digests: BTreeSet<&[u8]> = launches.map(|l| l.digest.as_slice()).collect();
        let entries = digests
            .iter()
            .filter_map(|d| known.iter().find(|b| b.digest == *d))
            .map(|b| b.entry);
        Ok(entries
            .filter(|e| {
                ["lt_", "wvsplitk_", "few_rows_", "ranges_", "uattn_", "vua_"]
                    .iter()
                    .any(|k| e.starts_with(k))
            })
            .collect())
    };
    // The layers with a window: a decode kernel of their own, and the sum of 16 parts that is also
    // the one of the whole chat.
    let window = [
        "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_rows_r32",
        "vua_reduce_bf16_qh16_g2_d128_s16",
    ];
    // The attention over the whole chat: in 64 parts of a request up to twelve rows, by the text's
    // target alone.
    let pair = |steps: u64| {
        if !twice && steps <= 12 {
            [
                "vua_decode_bf16_qh16_g2_d128_p16_s64",
                "vua_reduce_bf16_qh16_g2_d128_s64",
            ]
        } else {
            [
                "vua_decode_bf16_qh16_g2_d128_p16_s16",
                "vua_reduce_bf16_qh16_g2_d128_s16",
            ]
        }
    };
    let library = |of: &[&str], rows: u64| -> Vec<String> {
        of.iter()
            .map(|p| format!("lt_g3_tp2_{p}_m{rows}_8c4e3458"))
            .collect()
    };
    // Up to 16 rows q k v, o and down go by the kernel for few rows, and `few` is its build. Where
    // q k v and o are kept twice, that kernel runs nowhere, and those two go by `small` as far as
    // it has a build.
    for ((rows, steps), build, small, few) in [
        (
            (1, 2),
            2,
            Some("wvsplitk_bf16_y2_u1_n2"),
            Some("few_rows_by_input_n4"),
        ),
        (
            (2, 3),
            4,
            Some("wvsplitk_bf16_mf_y2_u1_n3"),
            Some("few_rows_by_input_n4"),
        ),
        (
            (3, 4),
            4,
            Some("wvsplitk_bf16_mf_y2_u1_n4"),
            Some("few_rows_by_input_n4"),
        ),
        ((7, 8), 8, None, Some("few_rows_by_input_n8")),
        ((11, 12), 16, None, Some("few_rows_by_input_n12")),
        ((23, 24), 32, None, None),
        ((31, 32), 32, None, None),
        ((32, 48), 64, None, None),
    ] {
        let (small, few) = (small.filter(|_| twice), few.filter(|_| !twice));
        let mut products = library(&["gate_up", "head"], build);
        if few.is_none() {
            products.extend(library(&["down"], build));
        }
        if small.is_none() && few.is_none() {
            products.extend(library(&["o", "qkv"], build));
        }
        let own = few.into_iter().chain(few.map(|_| "ranges_added"));
        let builds = products
            .iter()
            .map(String::as_str)
            .chain(small)
            .chain(own)
            .chain(window)
            .chain(pair(steps));
        let want: BTreeSet<&str> = builds
            .map(|b| code(b).ok_or(format!("{b} has no digest")))
            .collect::<Result<_, _>>()?;
        let got = launched(rows, steps)?;
        println!("{}: {rows} requests, {steps} rows: {got:?}", target.name);
        if got != want {
            return Err(format!(
                "{}: {rows} requests, {steps} rows launch {got:?}, not {want:?}",
                target.name
            ));
        }
    }
    Ok(())
}

/// Gemma 3 27B on two MI210s, text alone, whose steps take draft tokens. By itself: it takes most
/// of a minute.
#[test]
fn the_plans_of_gemma_3_open() -> Result<(), String> {
    takes_draft_tokens(GEMMA3_TARGET, 5)?;
    plans_open_whole(GEMMA3_TARGET)
}

/// Gemma 3 27B with pictures on two MI210s: the steps without a picture take draft tokens.
#[test]
fn the_plans_of_gemma_3_with_pictures_take_draft_tokens() -> Result<(), String> {
    takes_draft_tokens(MI210_GEMMA3_PICTURES.name, 5)
}

/// The same plans opened whole, in one call. Each push asks both halves of it apart, on plans built
/// alike: every check of the plan verifier side by side (`mi210_gemma3_pictures_on_2` of
/// `written_gemma3.rs`, over two layers; once a day over all of them), and each contract's
/// declaration ([`every_mi210_plan_with_pictures_runs_declared_kernels`]). Here nothing is left to
/// that.
#[test]
#[ignore = "over a minute: coral-main-daily runs it"]
fn the_plans_of_gemma_3_with_pictures_open() -> Result<(), String> {
    plans_open_whole(MI210_GEMMA3_PICTURES.name)
}

/// **No launch that is wrong in one thing is the declaration's**: two pointers exchanged, a pointer
/// some bytes further, none, or into the buffer of another layer, a number or the grid one more,
/// another build of as many arguments, the card or the part of another rank, another communicator.
/// Each contract is declared as the builder made it.
fn wrong_launches_are_not_declared(those: &Those, least: usize) -> Result<(), String> {
    each(those, least, |name, target, Once { plans, .. }| {
        let (_, of) = library(target);
        let begun = Instant::now();
        let origins = origins_of(plans.origins.clone());
        let mut d = deployment_of(plans.deployment.clone());
        let mut asked: BTreeMap<&str, usize> = BTreeMap::new();
        let mut elsewhere = 0;
        let mut taken = vec![];
        for wrong in wrong_launches(&d, &builds_of(target)) {
            let (p, c) = (PlanIx(wrong.plan as u64), ContractIx(wrong.contract as u64));
            if !asked.contains_key(wrong.entry) {
                if let DeclaredVerdict::Lacks(why) = of(&d, &origins, p, c) {
                    return Err(format!(
                        "contract {} as it is, {}: {why}",
                        wrong.contract, wrong.entry
                    ));
                }
            }
            *asked.entry(wrong.entry).or_default() += 1;
            elsewhere += usize::from(wrong.name.contains("on the card of rank"));
            let was = d.contracts[wrong.contract].clone();
            wrong.put(&mut d);
            if !matches!(of(&d, &origins, p, c), DeclaredVerdict::Lacks(_)) {
                taken.push(wrong.name);
            }
            d.contracts[wrong.contract] = was;
        }
        println!(
            "{name}: {} wrong launches of {} builds: {asked:?}",
            asked.values().sum::<usize>(),
            asked.len()
        );
        println!(
            "{name}: {elsewhere} of them on another rank's card, asked in {:.1?}",
            begun.elapsed()
        );
        if (elsewhere > 0) == name.ends_with(" 1 GPUs") {
            return Err(format!("{elsewhere} launches on another rank's card"));
        }
        if asked.len() < 5 {
            return Err(format!("only {} builds were asked", asked.len()));
        }
        match taken.len() {
            0 => Ok(()),
            n => Err(format!("{n} are taken: {:?}", &taken[..n.min(12)])),
        }
    })
}

/// The H100's wrong launches, but for those of DeepSeek-V4.
#[test]
fn a_launch_of_the_h100_that_is_wrong_in_one_thing_is_not_declared() -> Result<(), String> {
    wrong_launches_are_not_declared(&on_h100(H100Part::AllOthers)?, 6)
}

/// Those of DeepSeek-V4.
#[test]
fn a_launch_of_deepseek4_that_is_wrong_in_one_thing_is_not_declared() -> Result<(), String> {
    wrong_launches_are_not_declared(&on_h100(H100Part::DeepSeek4)?, 1)
}

/// Those of DeepSeek-V4 with draft tokens.
#[test]
fn a_launch_of_deepseek4_with_drafts_that_is_wrong_in_one_thing_is_not_declared(
) -> Result<(), String> {
    wrong_launches_are_not_declared(&on_h100(H100Part::DeepSeek4Drafts)?, 1)
}

/// The MI210's wrong launches.
#[test]
fn a_launch_of_the_mi210_that_is_wrong_in_one_thing_is_not_declared() -> Result<(), String> {
    wrong_launches_are_not_declared(&on_card("mi210")?, 2)
}

/// Where one buffer of a declared kernel lies: the plan's buffer, its first byte there, and the
/// first byte of the kernel's next one there.
type Span = (u64, i64, i64);

fn spans(o: &OriginData) -> Vec<Span> {
    let at: Vec<(u64, i64)> = o
        .places
        .iter()
        .map(|p| (p.buffer.0, p.at.constant))
        .collect();
    let next = |b: u64, from: i64| {
        at.iter()
            .filter(|x| x.0 == b && x.1 > from)
            .map(|x| x.1)
            .min()
    };
    at.iter()
        .map(|&(b, from)| (b, from, next(b, from).unwrap_or(i64::MAX)))
        .collect()
}

/// Whether a kernel reads what lies at `(b, from, end)`, by a view or by a word that a view or a
/// fact hangs on, and writes nothing there.
fn only_read(c: &ContractData, (b, from, end): Span) -> bool {
    let there = |x: &CellData| x.buffer.0 == b && (from..end).contains(&x.offset.linear.constant);
    let has = |v: &ViewData| v.cells.iter().chain(&v.write_units).any(there);
    let mut loads = c.events.iter().any(|e| e.reads.iter().any(has));
    let word = &mut |s: &mut AffineData| loads |= words_at(s, (b, from, end)).next().is_some();
    places(&mut c.clone(), &mut |_, _| (), word);
    loads && !c.events.iter().any(|e| e.writes.iter().any(has))
}

/// The words that `s` reads at `(b, from, end)`.
fn words_at(s: &mut AffineData, (b, from, end): Span) -> impl Iterator<Item = &mut WordData> {
    let words = s.words.iter_mut().map(|(_, w)| w);
    words.filter(move |w| {
        w.buffer.0 == b
            && (from..end).contains(&(w.index.constant * kind_width(&w.kind).cast_signed()))
    })
}

/// Puts what `c` says of the bytes at `from` onto those at `on`: in its launches, its views and its
/// facts.
fn lay(c: &mut ContractData, from: Span, on: Span) {
    let by = on.1 - from.1;
    let pointer = &mut |b: &mut BufferIx, x: &mut AffineData| {
        if b.0 == from.0 && (from.1..from.2).contains(&x.linear.constant) {
            *b = BufferIx(on.0);
            x.linear.constant += by;
        }
    };
    let word = &mut |s: &mut AffineData| {
        for w in words_at(s, from) {
            w.buffer = BufferIx(on.0);
            w.index.constant += by / kind_width(&w.kind).cast_signed();
        }
    };
    places(c, pointer, word);
}

/// `l` at the coordinates `at` and the parameters `params`; `None` where it hangs on something
/// else.
fn value(l: &LinearData, at: &[i64], params: &[i64]) -> Option<i64> {
    let of = |v: &VarData| match v {
        VarData::Dim(d) => at.get(*d as usize).copied(),
        VarData::Param(p) => params.get(p.0 as usize).copied(),
        VarData::ItemDiv(_) | VarData::ItemMod(_) => None,
    };
    let mut sum = l.constant;
    for (k, v) in &l.terms {
        sum += k * of(v)?;
    }
    for (d, p) in &l.stride_terms {
        sum += at.get(*d as usize)? * params.get(*p as usize)?;
    }
    Some(sum)
}

/// The bytes at `(b, from, end)`, counted from `from`, that the views of `c` name with the
/// parameters `params`, one by one. `None` where a word is read there, a word places one, or they
/// are too many to count.
fn bytes_at(c: &ContractData, (b, from, end): Span, params: &[i64]) -> Option<BTreeSet<i64>> {
    let mut words = false;
    let word = &mut |s: &mut AffineData| words |= words_at(s, (b, from, end)).next().is_some();
    places(&mut c.clone(), &mut |_, _| (), word);
    if words {
        return None;
    }
    let ports = c
        .inputs
        .iter()
        .map(|p| &p.view)
        .chain(c.outputs.iter().map(|p| &p.view));
    let views = c
        .events
        .iter()
        .flat_map(|e| e.reads.iter().chain(&e.writes))
        .chain(ports);
    let mut out = BTreeSet::new();
    for v in views {
        for x in v.cells.iter().chain(&v.write_units) {
            let offset = &x.offset.linear;
            if x.buffer.0 != b || !(from..end).contains(&offset.constant) {
                continue;
            }
            let used = |d: usize| {
                let named = offset
                    .terms
                    .iter()
                    .any(|(_, t)| matches!(t, VarData::Dim(n) if *n as usize == d));
                named || offset.stride_terms.iter().any(|(n, _)| *n as usize == d)
            };
            let most: Option<Vec<i64>> = v.bounds.iter().map(|l| value(l, &[], params)).collect();
            let most: Vec<i64> = most?
                .into_iter()
                .enumerate()
                .map(|(d, n)| if used(d) { n } else { 1 })
                .collect();
            let all = most.iter().try_fold(1i64, |n, m| n.checked_mul(*m))?;
            if !x.offset.words.is_empty() || all > 1 << 22 {
                return None;
            }
            for mut n in 0..all {
                let at: Vec<i64> = most.iter().map(|m| (n % m, n /= m).0).collect();
                let first = value(offset, &at, params)? - from;
                out.extend(first..first + x.width.cast_signed());
            }
        }
    }
    Some(out)
}

/// **No kernel takes two of the buffers that it only reads at one place**, though its launch, its
/// views, its facts and its origin all say so. Each kernel of each plan is asked once for each two
/// of them. One is taken only where the two have no byte in common, counted byte by byte, as with
/// the first bytes of a row of which the kernel reads the last ones alone.
///
/// With `half`, every second row of a kernel in a plan, from the first (0) or the second (1): the
/// two halves of DeepSeek-V4 are tests that run beside each other.
fn read_buffers_are_apart(those: &Those, least: usize, half: Option<usize>) -> Result<(), String> {
    each(those, least, |name, target, Once { plans, .. }| {
        let (_, of) = library(target);
        let (begun, mut origins) = (Instant::now(), origins_of(plans.origins.clone()));
        let mut d = deployment_of(plans.deployment.clone());
        let runs = |(p, q): (u64, &PlanData)| {
            q.units
                .iter()
                .map(|u| (p, u.contract.0))
                .collect::<Vec<_>>()
        };
        let all: BTreeSet<(u64, u64)> = (0..).zip(&d.plans).flat_map(runs).collect();
        let (mut kinds, mut kernels, mut said) = (
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeMap::<&str, usize>::new(),
        );
        let mut taken = vec![];
        for (p, c) in all {
            let i = c as usize;
            let Some(right) = origins.get(i).and_then(Option::as_ref) else {
                continue;
            };
            let (kernel, row, at) = (right.name.clone(), right.variant, spans(right));
            if !kinds.insert((p, kernel.clone(), row))
                || half.is_some_and(|h| (kinds.len() + 1) % 2 != h)
            {
                continue;
            }
            if let DeclaredVerdict::Lacks(why) = of(&d, &origins, PlanIx(p), ContractIx(c)) {
                return Err(format!("contract {c} as it is, {kernel}: {why}"));
            }
            let was = d.contracts[i].clone();
            let read: Vec<usize> = (0..at.len()).filter(|&r| only_read(&was, at[r])).collect();
            for (&a, &b) in read.iter().flat_map(|a| read.iter().map(move |b| (a, b))) {
                if a == b || (at[a].0, at[a].1) == (at[b].0, at[b].1) {
                    continue;
                }
                lay(&mut d.contracts[i], at[a], at[b]);
                let o = origins[i].as_mut().ok_or("no origin")?;
                let there = RolePlace {
                    buffer: BufferIx(at[b].0),
                    at: o.places[b].at.clone(),
                };
                let own = std::mem::replace(&mut o.places[a], there);
                kernels.insert(kernel.clone());
                match of(&d, &origins, PlanIx(p), ContractIx(c)) {
                    DeclaredVerdict::Lacks(why) => *said.entry(why).or_default() += 1,
                    _ => {
                        let params: Vec<i64> = d.plans[p as usize]
                            .frame
                            .params
                            .iter()
                            .map(|x| x.1)
                            .collect();
                        let of =
                            |r: usize| bytes_at(&was, at[r], &params).filter(|b| !b.is_empty());
                        let case = format!("plan {p} contract {c} {kernel} row {row}: {a} on {b}");
                        if of(a).zip(of(b)).is_some_and(|(a, b)| a.is_disjoint(&b)) {
                            println!("{name}: {case}: no byte in common");
                            *said.entry("taken, with no byte in common").or_default() += 1;
                        } else {
                            taken.push(case);
                        }
                    }
                }
                d.contracts[i] = was.clone();
                origins[i].as_mut().ok_or("no origin")?.places[a] = own;
            }
        }
        let asked = said.values().sum::<usize>() + taken.len();
        println!(
            "{name}: {asked} times two read buffers at one place, {} kernels of {} have two, in {:.1?}: {said:?}",
            kernels.len(),
            kinds.iter().map(|k| &k.1).collect::<BTreeSet<_>>().len(),
            begun.elapsed()
        );
        if asked < 20 {
            return Err(format!("only {asked} times two read buffers"));
        }
        match taken.len() {
            0 => Ok(()),
            n => Err(format!(
                "{n} of {asked} are taken: {:?}",
                &taken[..n.min(12)]
            )),
        }
    })
}

/// The H100's kernels, but for those of DeepSeek-V4.
#[test]
fn no_kernel_of_the_h100_takes_two_read_buffers_at_one_place() -> Result<(), String> {
    read_buffers_are_apart(&on_h100(H100Part::AllOthers)?, 6, None)
}

/// Those of DeepSeek-V4: first half.
#[test]
fn no_kernel_of_deepseek4_takes_two_read_buffers_at_one_place_first_half() -> Result<(), String> {
    read_buffers_are_apart(&on_h100(H100Part::DeepSeek4)?, 1, Some(0))
}

/// Those of DeepSeek-V4: second half.
#[test]
fn no_kernel_of_deepseek4_takes_two_read_buffers_at_one_place_second_half() -> Result<(), String> {
    read_buffers_are_apart(&on_h100(H100Part::DeepSeek4)?, 1, Some(1))
}

/// Those of DeepSeek-V4 with draft tokens: first half.
#[test]
fn no_kernel_of_deepseek4_with_drafts_takes_two_read_buffers_at_one_place_first_half(
) -> Result<(), String> {
    read_buffers_are_apart(&on_h100(H100Part::DeepSeek4Drafts)?, 1, Some(0))
}

/// Those of DeepSeek-V4 with draft tokens: second half.
#[test]
fn no_kernel_of_deepseek4_with_drafts_takes_two_read_buffers_at_one_place_second_half(
) -> Result<(), String> {
    read_buffers_are_apart(&on_h100(H100Part::DeepSeek4Drafts)?, 1, Some(1))
}

/// The MI210's kernels.
#[test]
fn no_kernel_of_the_mi210_takes_two_read_buffers_at_one_place() -> Result<(), String> {
    read_buffers_are_apart(&on_card("mi210")?, 2, None)
}

/// The check of a whole deployment refuses by the rule `KernelDeclared`: plans without their
/// origins, and one wrong launch, at its contract. That launch has another stride of the values
/// that a page write reads, which the plan's own check has nothing against.
#[test]
fn the_check_of_a_deployment_names_the_rule_and_the_contract() -> Result<(), String> {
    let text = TARGETS
        .iter()
        .find(|(t, _)| t.name == H100.name)
        .ok_or("no target")?
        .1;
    let built = started_once(the(&H100)?, text)?;
    let Once { model, plans } = &*built;
    let origins = origins_of(plans.origins.clone());
    let (model, mut d) = (
        model_of(model.clone()),
        deployment_of(plans.deployment.clone()),
    );
    let bare: Vec<Option<OriginData>> = origins.iter().map(|_| None).collect();
    let said = opens::<H100LmLibrary<H100Kernels>>(&model, &d, &bare);
    assert!(
        matches!(
            &said,
            Some(Refusal::Failed {
                rule: Rule::KernelDeclared,
                ..
            })
        ),
        "without origins: {said:?}"
    );
    let all = wrong_launches(&d, &builds_of(&H100));
    let stride = |w: &&coral_test_plans::wrong_launches::Wrong| {
        w.name.starts_with("vllm_kv_write") && w.name.ends_with("value_stride + 1")
    };
    let wrong = all.iter().find(stride).ok_or("no stride")?;
    wrong.put(&mut d);
    let said = opens::<H100LmLibrary<H100Kernels>>(&model, &d, &origins);
    let at = Some(ContractIx(wrong.contract as u64));
    assert!(
        matches!(&said, Some(Refusal::Failed { rule: Rule::KernelDeclared, site, .. }) if site.contract == at),
        "{said:?}"
    );
    Ok(())
}

/// Puts count `to` in the place of `from` where the fact names it first. `false`: it does not name
/// it.
fn takes_the_other(f: &mut AssertData, from: u64, to: u64) -> bool {
    let AssertData::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = f
    else {
        return false;
    };
    let all = bounds
        .iter_mut()
        .chain(guards.iter_mut().map(|g| &mut g.linear))
        .chain([&mut conclusion.linear]);
    let named = all.flat_map(|l| &mut l.terms).find_map(|(_, v)| match v {
        VarData::Param(p) if p.0 == from => Some(p),
        _ => None,
    });
    named.map(|p| p.0 = to).is_some()
}

/// **A contract that takes one of its counts for another in one fact is not the declared one**: of
/// each kernel of Llama's plans the first contract with counts of different numbers, for instance
/// the rows and the requests of a step. Each fact that names one of them gets another there, alone.
/// A plan may give two counts one number, and then the two texts are the same: a plan builder sorts
/// a contract by numbers of its own for that (`plan_numbers::own_param`).
#[test]
fn a_count_in_the_place_of_another_is_not_declared() -> Result<(), String> {
    let text = TARGETS
        .iter()
        .find(|(t, _)| t.name == H100.name)
        .ok_or("no target")?
        .1;
    let built = started_once(the(&H100)?, text)?;
    let Once { plans, .. } = &*built;
    let (origins, mut d) = (
        origins_of(plans.origins.clone()),
        deployment_of(plans.deployment.clone()),
    );
    let mut kernels: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (p, plan) in d.plans.iter().enumerate() {
        for c in plan.units.iter().map(|u| u.contract.0 as usize) {
            if let Some(o) = origins[c]
                .as_ref()
                .filter(|o| o.params.iter().any(|x| x.0 != o.params[0].0))
            {
                kernels.entry(o.name.clone()).or_insert((p, c));
            }
        }
    }
    let mut changed: BTreeMap<&str, usize> = BTreeMap::new();
    for (name, &(p, c)) in &kernels {
        let says = |d: &DeploymentData| {
            verdict::<H100LmLibrary<H100Kernels>>(
                d,
                &origins,
                PlanIx(p as u64),
                ContractIx(c as u64),
            )
        };
        assert!(
            matches!(says(&d), DeclaredVerdict::Declared),
            "{name} as it is served"
        );
        let counts: BTreeSet<u64> = origins[c]
            .iter()
            .flat_map(|o| &o.params)
            .map(|x| x.0)
            .collect();
        for e in 0..d.contracts[c].events.len() {
            for f in 0..d.contracts[c].events[e].int_pre.len() {
                for (from, to) in counts
                    .iter()
                    .flat_map(|a| counts.iter().map(move |b| (*a, *b)))
                    .filter(|x| x.0 != x.1)
                {
                    let was = d.contracts[c].events[e].int_pre[f].clone();
                    if takes_the_other(&mut d.contracts[c].events[e].int_pre[f], from, to) {
                        let said = says(&d);
                        assert!(
                            matches!(said, DeclaredVerdict::Lacks(_)),
                            "{name}, event {e}, fact {f}: {from} is {to}"
                        );
                        *changed.entry(name).or_default() += 1;
                    }
                    d.contracts[c].events[e].int_pre[f] = was;
                }
            }
        }
    }
    println!("facts with a count in the place of another, each refused: {changed:?}");
    assert!(changed.len() > 2, "{changed:?} of {kernels:?}");
    Ok(())
}

/// **A legal plan that nobody ever ran opens**: FP8's step of two requests with a few pages less
/// than the tests' pool has.
#[test]
fn a_size_that_nobody_ran_opens_if_the_card_declares_it() -> Result<(), String> {
    let model = read::model(&Qwen36Fp8, config(PUBLISHED_FP8)?)?;
    let catalog = with_classes_up_to(2, (H100_QWEN36_FP8.catalog)());
    for pages in [PAGES - 1, PAGES - 37] {
        let built = fp8_plans_of(PUBLISHED_FP8, &catalog, pages)?.built;
        let d = deployment_of(built.deployment);
        assert_eq!(
            opens::<Fp8Library<H100Kernels>>(&model, &d, &origins_of(built.origins)),
            None,
            "{pages} pages"
        );
    }
    Ok(())
}

/// The one of [`deepseek_v4_whole`] named so: each has its minutes for itself.
fn deepseek_v4_whole_as(name: &str) -> Result<Those, String> {
    let mut those = deepseek_v4_whole();
    those.retain(|(t, _)| t.name == name);
    if those.len() == 1 {
        Ok(those)
    } else {
        Err(format!("{} targets {name}", those.len()))
    }
}

/// All 43 layers of DeepSeek-V4: its plans open.
#[test]
#[ignore = "minutes: the bar asks one layer of each make, coral-main-daily all"]
fn every_plan_of_deepseek_v4_whole_runs_declared_kernels() -> Result<(), String> {
    plans_run_declared_kernels(&deepseek_v4_whole_as(H100_DEEPSEEK4.name)?, 1)
}

/// All 43 layers of DeepSeek-V4 with its drafter: its plans open.
#[test]
#[ignore = "minutes: the bar asks one layer of each make, coral-main-daily all"]
fn every_plan_of_deepseek_v4_whole_with_drafts_runs_declared_kernels() -> Result<(), String> {
    plans_run_declared_kernels(&deepseek_v4_whole_as(H100_DEEPSEEK4_DRAFTS.name)?, 1)
}

/// The two tests above leave out no target that has all layers.
#[test]
fn each_target_of_deepseek_v4_whole_has_its_test() {
    let names: Vec<_> = deepseek_v4_whole().iter().map(|(t, _)| t.name).collect();
    assert_eq!(names, [H100_DEEPSEEK4.name, H100_DEEPSEEK4_DRAFTS.name]);
}

/// All 43 layers of DeepSeek-V4: the wrong launches.
#[test]
#[ignore = "minutes: the bar asks one layer of each make, coral-main-daily all"]
fn a_launch_of_deepseek_v4_whole_that_is_wrong_in_one_thing_is_not_declared() -> Result<(), String>
{
    wrong_launches_are_not_declared(&deepseek_v4_whole(), 2)
}

/// All 43 layers of DeepSeek-V4: two read buffers at one place.
#[test]
#[ignore = "minutes: the bar asks one layer of each make, coral-main-daily all"]
fn no_kernel_of_deepseek_v4_whole_takes_two_read_buffers_at_one_place() -> Result<(), String> {
    read_buffers_are_apart(&deepseek_v4_whole(), 2, None)
}
