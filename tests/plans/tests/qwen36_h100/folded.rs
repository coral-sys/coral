//! The shared expert as one more pick of the routed ones, by the H100's contract for both
//! (`vocab_248320::folded`), in all 40 layers: where the matrices lie, that the plan verifier takes
//! the plans, alone and beside classes that compute the shared expert by itself, and the card's
//! memory.
use super::{plans, Whole, EIGHT, TWO};
use coral_qwen36_h100::H100_QWEN36;
use coral_test_plans::libraries::H100LmLibrary as LmLibrary;
use coral_planner_lm::plan::PlanRole;
use coral_model_qwen36::Qwen36;
use coral_device_h100::constants;
use coral_plan_ir::data::{AssertData, ContractData};
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::start::check_placement;
use coral_test_plans::qwen36_h100::{plans_of, with_classes_up_to, PAGES, PUBLISHED};
use coral_test_plans::read::{self, ReadPlans};
use coral_test_plans::{config, made_up};
use std::sync::LazyLock;

/// Whether the entry `id` is the folded experts.
pub(super) fn is_fold(id: &str) -> bool {
    id.starts_with("coral.h100/moe_pick9")
}

/// The plans for the classes up to `most` requests from a catalog whose folded-experts entries are
/// kept only for the row counts in `folded`.
fn fold(most: u64, folded: &[u64]) -> Result<ReadPlans, String> {
    let mut c = with_classes_up_to(most, (H100_QWEN36.catalog)());
    c.entries.retain(|e| {
        !is_fold(&e.id)
            || e.covers
                .buckets
                .iter()
                .any(|r| folded.contains(&r.requests))
    });
    plans_of(PUBLISHED, &c, PAGES)
}

/// The catalogs of `TWO` and `EIGHT` in `main.rs` without any fold: the experts and the shared
/// expert are computed apart.
static TWO_APART: Whole = LazyLock::new(|| fold(2, &[]));
static EIGHT_APART: Whole = LazyLock::new(|| fold(8, &[]));

fn model() -> Result<ModelData, String> {
    read::model(&Qwen36, config(PUBLISHED)?)
}

/// How many units of each serving plan are the folded experts.
pub(super) fn folds(p: &ReadPlans) -> Vec<usize> {
    let serving = p
        .plans
        .iter()
        .filter(|q| matches!(q.role, PlanRole::Serving(_)));
    serving
        .map(|q| q.kernels.iter().filter(|k| is_fold(k)).count())
        .collect()
}

/// **The model's catalog folds the shared expert in all 40 layers of each class.** Planted: a
/// catalog without the folded entries folds none.
#[test]
fn every_layer_takes_the_fold() -> Result<(), String> {
    let counts = [&TWO, &EIGHT, &TWO_APART, &EIGHT_APART].map(|of| plans(of).map(folds));
    assert_eq!(
        counts,
        [Ok(vec![40]), Ok(vec![40; 3]), Ok(vec![0]), Ok(vec![0; 3])]
    );
    Ok(())
}

/// **The fold can be served**: with each contract declared the deployment is certified. Its
/// products take experts by the numbers of a list that the unit's first launch writes, and no input
/// or output shows them. Each product states the most that such a number is, as the fact that the
/// last number of each row is the largest; a plan whose contract leaves it out at either product is
/// refused.
#[test]
fn the_class_of_two_with_the_fold_is_certified() -> Result<(), String> {
    let good = &plans(&TWO)?.deployment;
    assert_eq!(
        made_up::refusal::<LmLibrary<made_up::Kernels>>(&model()?, good)?,
        None
    );
    let launches = |c: &ContractData| c.events.iter().map(|e| e.launches.len()).sum::<usize>();
    let fold = good
        .contracts
        .iter()
        .position(|c| c.body.len() == 14 && launches(c) == 5)
        .ok_or("no contract of the fold")?;
    for product in [1, 3] {
        let last = |f: &AssertData| matches!(f, AssertData::AllHold { conclusion, .. } if conclusion.linear.constant == -256 && conclusion.words.len() == 1);
        let mut d = good.clone();
        let facts = &mut d.contracts[fold].events[product].int_pre;
        assert_eq!(
            facts.iter().filter(|f| last(f)).count(),
            1,
            "launch {product} says it once"
        );
        facts.retain(|f| !last(f));
        let why = verify_plan::<LmLibrary>(&model()?, &d).err();
        println!("launch {product} without it: {why:?}");
        assert!(why.is_some(), "launch {product}: taken without it");
    }
    Ok(())
}

/// Planted: the fold's entry names two of its operations in another order than the model's graph
/// has them. The builder then makes the plans without it.
#[test]
fn a_fold_in_another_order_is_never_picked() -> Result<(), String> {
    let mut c = with_classes_up_to(2, (H100_QWEN36.catalog)());
    c.entries
        .iter_mut()
        .filter(|e| is_fold(&e.id))
        .for_each(|e| e.covers.ops.swap(1, 2));
    assert_eq!(folds(&plans_of(PUBLISHED, &c, PAGES)?), [0]);
    Ok(())
}

fn accepted(folded: &[u64], units: [usize; 3]) -> Result<(), String> {
    let p = fold(8, folded)?;
    assert_eq!(folds(&p), units);
    assert_eq!(
        verify_plan::<LmLibrary>(&model()?, &p.deployment).err(),
        None,
        "{folded:?}"
    );
    Ok(())
}

#[test]
fn the_plan_verifier_accepts_a_class_without_the_fold_after_two_with_it() -> Result<(), String> {
    accepted(&[2, 4], [40, 40, 0])
}

#[test]
fn the_plan_verifier_accepts_a_class_without_the_fold_before_two_with_it() -> Result<(), String> {
    accepted(&[4, 8], [0, 40, 40])
}

/// In every layer the shared expert's gate, up and down begin where the routed experts' matrices
/// end, in buffers that end with them.
#[test]
fn the_shared_matrices_begin_where_the_routed_ones_end() -> Result<(), String> {
    let p = plans(&TWO)?;
    let model = model()?;
    let serving = &p.deployment.plans[0];
    for l in 0..40 {
        let at = |name: &str| -> Result<(u64, i64), String> {
            let name = format!("model.language_model.layers.{l}.mlp.{name}");
            let source = model
                .weights
                .iter()
                .find(|r| r.tensors.len() == 1 && r.tensors[0].name == name)
                .ok_or(format!("no {name}"))?;
            let fact = |a: &AssertData| match a {
                AssertData::Stores { view, target } if target.node.base == source.node => {
                    Some((view.cells[0].buffer.0, view.cells[0].offset.linear.constant))
                }
                _ => None,
            };
            serving
                .entry
                .iter()
                .find_map(fact)
                .ok_or(format!("no fact of {name}"))
        };
        let ((inside, first), (below, start)) =
            (at("experts.gate_up_proj")?, at("experts.down_proj")?);
        assert_eq!((first, start), (0, 0), "layer {l}");
        assert_eq!(
            at("shared_expert.gate_proj.weight")?,
            (inside, 1_073_741_824),
            "layer {l}"
        );
        assert_eq!(
            at("shared_expert.up_proj.weight")?,
            (inside, 1_075_838_976),
            "layer {l}"
        );
        assert_eq!(
            at("shared_expert.down_proj.weight")?,
            (below, 536_870_912),
            "layer {l}"
        );
        let bytes = |b: u64| -> i64 {
            let f = &serving.frame;
            let of = &f.buffers[b as usize];
            let tiles = f.allocs[of.alloc as usize]
                .tiles
                .iter()
                .skip(of.first as usize);
            tiles.take(of.count as usize).map(|t| t.constant).sum()
        };
        assert_eq!(
            (bytes(inside), bytes(below)),
            (1_077_936_128, 538_968_064),
            "layer {l}"
        );
    }
    Ok(())
}

/// The weights take the same room in one buffer as in several, so the card has as many pages as
/// without the fold, or a page or two more or fewer for what a step computes.
#[test]
fn the_fold_leaves_the_card_its_pages() -> Result<(), String> {
    let at = constants();
    let most = |p: &ReadPlans| -> Result<u64, String> {
        let bytes = |pages: u64| {
            let sizes = [pages as i64, 0, 0, 0, at.max_requests as i64];
            check_placement(&p.built, &sizes, at.first_gpu, at.max_plan_device_bytes)
                .map(|m| m.bytes)
        };
        let page = bytes(2)? - bytes(1)?;
        let most = (at.max_plan_device_bytes - (bytes(1)? - page)) / page;
        println!(
            "{} bytes without pages, {page} a page, {most} pages",
            bytes(1)? - page
        );
        assert!(bytes(most).is_ok() && bytes(most + 1).is_err());
        Ok(most)
    };
    for (with, without) in [(&TWO, &TWO_APART), (&EIGHT, &EIGHT_APART)] {
        let (with, without) = (most(plans(with)?)?, most(plans(without)?)?);
        assert!(
            with >= PAGES && with.abs_diff(without) <= 2,
            "{with} pages with the fold, {without} without"
        );
    }
    Ok(())
}
