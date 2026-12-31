//! Which serving plans of the other served models are right as they are written
//! (`written::block::open_written`), one test a model: Llama 3.1 8B, Qwen3.6-35B-A3B and
//! DeepSeek-V2-Lite on one H100, and Gemma 3 27B on two MI210s. A plan that opens is written in
//! place; of one that does not, this names the fact that it lacks. `llama_served` asks the same of
//! Llama on the MI210.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_llama31_h100::{H100, H100_TWO};
use coral_qwen36_h100::H100_QWEN36;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
use coral_runtime_table_checks::staged_facts::record_check::{LentLists, BatchPages};
use coral_runtime_table_checks::staged_facts::record_feed::TokenFeed;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_states::{RequestStateRead, UnitWordsByStore};
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_runtime_table_checks::staged_facts::written::rows_give::StepFault;
use coral_runtime_table_checks::staged_facts::written::rows_give::{
    step_checks, PageMarks, StepCheckInputs,
};
use coral_test_plans::libraries::{Fp8Codecs, Fp8Library};
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::{self as llama31, Llama31};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::plugin::codec::CodecList;
use coral_plan_schema::token_step::TokenFamily;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, deepseek_h100, gemma3, gemma3_27b, h100, qwen36_h100};
use coral_qwen36_h100_fp8::H100_QWEN36_FP8;
use vstd::prelude::Ghost;

#[path = "support/reserved_pages.rs"]
mod reserved_pages;
#[path = "support/lists_same.rs"]
mod lists_same;
#[path = "support/numbers.rs"]
mod numbers;
#[path = "support/written.rs"]
mod written;

/// The pages of a pool.
const PAGES: u64 = 4_096;

/// How many serving plans `p` has, and why those that do not open do not. Of a plan that opens, the
/// block has a column for each word too: it is written in place.
fn left(p: &ReadPlans) -> Result<(usize, Vec<String>), String> {
    let (plans, why) = (written::serving(p).len(), written::all(p)?.1);
    let rest = if why.is_empty() {
        written::without_columns(p)?
    } else {
        Vec::new()
    };
    Ok((plans, why.into_iter().chain(rest).collect()))
}

/// The lists of blocks of plan `q`, whose writer is `w`, are those of the kernels' rule in the
/// block that stays.
fn lists_are_todays(p: &ReadPlans, q: usize, w: &PlanBlockWriter) -> Result<(), String> {
    let PlanRole::Serving(size) = p.plans[q].role else {
        return Err(format!("plan {q} serves nobody"));
    };
    let (done, full, shorter) = lists_same::same(w, size.tokens as usize)?;
    assert!(
        done > 200 && full > 0 && shorter > 100,
        "plan {q}: {done} written, {full} without room, {shorter} shorter"
    );
    Ok(())
}

#[test]
fn llama_on_an_h100() -> Result<(), String> {
    let (plans, why) = left(&h100::plans_of(EIGHT_B, &(H100.catalog)(), h100::PAGES)?)?;
    assert!(
        plans > 0 && why.is_empty(),
        "{} of {plans}:\n{}",
        why.len(),
        why.join("\n")
    );
    Ok(())
}

/// Llama halved over two H100s, one pool over both.
#[test]
fn llama_on_two_h100s() -> Result<(), String> {
    let model = Llama31
        .read(config(EIGHT_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let one = h100::placement(2 * h100::PAGES);
    let at = Placement {
        devices: vec![one.devices[0], one.devices[0] + 1],
        ..one
    };
    let p = plans_on_gpus(
        &model,
        &Parallelism::of(&[2], &llama31::tp2::HALVES),
        &(H100_TWO.catalog)(),
        &at,
    )
    .map(ReadPlans::from);
    let (plans, why) = left(&p.map_err(|e| format!("plan builder: {e:?}"))?)?;
    assert!(
        plans > 0 && why.is_empty(),
        "{} of {plans}:\n{}",
        why.len(),
        why.join("\n")
    );
    Ok(())
}

#[test]
fn qwen36_on_an_h100() -> Result<(), String> {
    let kernels = qwen36_h100::with_classes_up_to(8, (H100_QWEN36.catalog)());
    let (plans, why) = left(&qwen36_h100::plans_of(
        qwen36_h100::PUBLISHED,
        &kernels,
        qwen36_h100::PAGES,
    )?)?;
    assert!(
        plans > 0 && why.is_empty(),
        "{} of {plans}:\n{}",
        why.len(),
        why.join("\n")
    );
    Ok(())
}

/// Qwen3.6 from its published FP8 weights: her experts' kernels read lists of blocks, which are cut
/// from all rows of a step.
#[test]
fn qwen36_fp8_on_an_h100() -> Result<(), String> {
    let p = qwen36_h100::fp8_plans_of(
        qwen36_h100::PUBLISHED_FP8,
        &(H100_QWEN36_FP8.catalog)(),
        qwen36_h100::PAGES,
    )?;
    let (plans, why) = (
        written::serving(&p).len(),
        written::all_by::<Fp8Library, Fp8Codecs>(&p)?.1,
    );
    assert!(
        plans > 0 && why.is_empty(),
        "{} of {plans}:\n{}",
        why.len(),
        why.join("\n")
    );
    let bare = written::without_columns_by::<Fp8Library, Fp8Codecs>(&p)?;
    assert!(
        bare.is_empty(),
        "words without a column:\n{}",
        bare.join("\n")
    );
    let mut lists = 0;
    for q in written::serving(&p) {
        let writer = written::opened_by::<Fp8Library, Fp8Codecs>(&p.deployment, q)?.0;
        if !writer.runs_plan.lists.is_empty() {
            lists += 1;
            lists_are_todays(&p, q, &writer)?;
        }
    }
    assert!(lists > 0, "no plan has lists");
    Ok(())
}

/// At every size that the catalog has, with the folded experts where it has them. The plans whose
/// kernels take a prompt in blocks read lists of these blocks.
#[test]
fn qwen36_at_every_size_on_an_h100() -> Result<(), String> {
    let p = qwen36_h100::plans_of(
        qwen36_h100::PUBLISHED,
        &(H100_QWEN36.catalog)(),
        qwen36_h100::PAGES,
    )?;
    let (mut lists, mut why) = (0, vec![]);
    for q in written::serving(&p) {
        let (writer, r) = written::opened(&p.deployment, q)?;
        if !writer.runs_plan.lists.is_empty() {
            lists += 1;
            lists_are_todays(&p, q, &writer)?;
        }
        why.extend(
            r.err()
                .map(|e| format!("plan {q}: {}", written::told(&p.deployment, q, &e))),
        );
    }
    assert!(
        lists > 0 && why.is_empty(),
        "{lists} with lists, {} do not open:\n{}",
        why.len(),
        why.join("\n")
    );
    let bare = written::without_columns(&p)?;
    assert!(
        bare.is_empty(),
        "words without a column:\n{}",
        bare.join("\n")
    );
    Ok(())
}

/// **A model with recurrent states keeps them in one store, in each of its plans**: a server by
/// request slots refuses a plan with states in two at its start. (Each plan that these tests open
/// is asked for that too.)
#[test]
fn qwen36_keeps_its_states_in_one_store() -> Result<(), String> {
    let sixteen = qwen36_h100::plans_of(
        qwen36_h100::PUBLISHED,
        &(H100_QWEN36.catalog)(),
        qwen36_h100::PAGES,
    )?;
    let eight = qwen36_h100::fp8_plans_of(
        qwen36_h100::PUBLISHED_FP8,
        &(H100_QWEN36_FP8.catalog)(),
        qwen36_h100::PAGES,
    )?;
    for q in written::serving(&sixteen) {
        assert_eq!(
            written::state_stores::<LmLibrary>(&sixteen.deployment, q)?,
            1,
            "16-bit weights, plan {q}"
        );
    }
    for q in written::serving(&eight) {
        assert_eq!(
            written::state_stores::<Fp8Library>(&eight.deployment, q)?,
            1,
            "FP8 weights, plan {q}"
        );
    }
    Ok(())
}

#[test]
fn deepseek_on_an_h100() -> Result<(), String> {
    let (plans, why) = left(&deepseek_h100::plans_in_halves(
        &(H100_DEEPSEEK.catalog)(),
        PAGES,
    )?)?;
    assert!(
        plans > 0 && why.is_empty(),
        "{} of {plans}:\n{}",
        why.len(),
        why.join("\n")
    );
    Ok(())
}

/// The small Gemma's plans: some layers keep every page of a request, the others are read a window
/// back. The first page of each row and the two words more of the second store have laws of their
/// own (`written::window_laws`).
#[test]
fn a_small_gemma_with_a_window() -> Result<(), String> {
    for p in [
        gemma3::build_paged()?,
        gemma3::build_paged_with([16, 16], |_| ())?,
    ] {
        reserved_pages::sets_nothing_aside(&p);
        let (plans, why) = left(&p)?;
        assert!(
            plans > 0 && why.is_empty(),
            "{} of {plans}:\n{}",
            why.len(),
            why.join("\n")
        );
    }
    Ok(())
}

/// Gemma's plans have a store that is read a window back: the first page of each row, and the two
/// words more, have laws of their own (`written::window_laws`).
#[test]
fn gemma_on_two_mi210s() -> Result<(), String> {
    let (plans, why) = left(gemma3_27b::whole()?)?;
    assert!(
        plans > 0 && why.is_empty(),
        "{} of {plans}:\n{}",
        why.len(),
        why.join("\n")
    );
    Ok(())
}

/// What the serving plans of `p` with room for two rows say of a step of two rows that both write
/// to page 5 and both write unit 1: how many plans, how many of them with units, and what is not as
/// it is to be. No session stands behind these rows, so nothing promises that each has its own.
fn shared_rows<L: SessionLibrary, C: CodecList>(
    p: &ReadPlans,
) -> Result<(usize, usize, Vec<String>), String> {
    let (mut plans, mut with_units, mut wrong) = (0, 0, vec![]);
    for q in written::serving(p) {
        let PlanRole::Serving(size) = p.plans[q].role else {
            continue;
        };
        if size.requests < 2 || size.tokens < 2 {
            continue;
        }
        let (places, params, _, plan) = written::placed_by::<L, C>(&p.deployment, q)?;
        let asks = plan.map_err(|e| format!("plan {q}: {e:?}"))?.asks;
        assert!(
            asks.many.is_empty() && asks.windows.is_empty(),
            "plan {q} asks more of its rows"
        );
        let row = |first| BatchEntry {
            first,
            count: 1,
            old: 1,
            gives: OutputSteps::last(1, true),
            chain: Ghost::assume_new(),
            way: None,
        };
        let batch = Batch {
            requests: vec![row(1), row(2)],
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        let most = numbers::most_of(&batch);
        let numbers = params
            .of(&InvocationKeys::Tokens(&batch), &most, 0, 0)
            .map_err(|e| format!("plan {q}: {e:?}"))?;
        let (mut pages, mut stores) = (vec![], vec![]);
        for t in &places.cells {
            let mut lists = LentLists::new();
            (0..t.at.requests).for_each(|i| lists.push_list(if i < 2 { &[5] } else { &[] }));
            pages.push(BatchPages::whole(lists));
            stores.push(OwnedPages {
                cells: t.at.cells,
                pages: 6,
                pages_may_leave: t.at.window.is_some(),
            });
        }
        let mut words = UnitWordsByStore::new();
        let stores_of_units = asks
            .units
            .iter()
            .map(|u| u.of.w.store + 1)
            .max()
            .unwrap_or(0);
        (0..stores_of_units).for_each(|_| {
            words.push(
                vec![
                    RequestStateRead {
                        from: 1,
                        cell: 0,
                        has: true
                    };
                    2
                ],
                vec![1, 1],
                vec![],
            )
        });
        let asked = |stores: &[OwnedPages], units: usize| {
            let feed = Some(TokenFeed {
                ups: &[None, None],
                prev: &[],
            });
            let owned = OwnedStores {
                pages: stores,
                units,
            };
            let x = StepCheckInputs {
                pages: &pages,
                feed,
                words: &words,
                aux_inputs: &[],
                params: &numbers,
                owned,
            };
            step_checks(
                &asks,
                &places,
                &batch,
                &x,
                &most,
                &mut PageMarks::new(),
                Ghost::assume_new(),
            )
        };
        let half: Vec<_> = stores
            .iter()
            .map(|s| OwnedPages {
                cells: s.cells / 2,
                ..*s
            })
            .collect();
        let mut look = |what: &str, said: Result<(), StepFault>, want: Result<(), StepFault>| {
            if said != want {
                wrong.push(format!("plan {q}, {what}: {said:?}"));
            }
        };
        look("shared rows", asked(&stores, 2), Ok(()));
        look(
            "pages of another size",
            asked(&half, 2),
            Err(StepFault::Room),
        );
        if stores_of_units > 0 {
            look(
                "units that nobody promises",
                asked(&stores, 0),
                Err(StepFault::Room),
            );
            with_units += 1;
        }
        plans += 1;
    }
    Ok((plans, with_units, wrong))
}

/// **A step looks at no page and no unit of its rows.** That each row has its own is promised by
/// proof by who owns them (`owned_rows::batch_owned`), and is asked by nobody again. So a step made
/// by hand in which two rows share both is taken by the plans of Llama and of Qwen3.6's FP8
/// weights, and one of stores of another size is not.
#[test]
fn a_step_looks_at_no_page_and_no_unit() -> Result<(), String> {
    let llama = h100::plans_of(EIGHT_B, &(H100.catalog)(), h100::PAGES)?;
    let (plans, _, wrong) = shared_rows::<LmLibrary, written::Codecs>(&llama)?;
    assert!(
        plans > 0 && wrong.is_empty(),
        "Llama, {} of {plans}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    let fp8 = qwen36_h100::fp8_plans_of(
        qwen36_h100::PUBLISHED_FP8,
        &(H100_QWEN36_FP8.catalog)(),
        qwen36_h100::PAGES,
    )?;
    let (plans, units, wrong) = shared_rows::<Fp8Library, Fp8Codecs>(&fp8)?;
    assert!(
        plans > 0 && units == plans,
        "FP8: {units} of {plans} plans have units"
    );
    assert!(
        wrong.is_empty(),
        "FP8, {} of {plans}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    Ok(())
}
