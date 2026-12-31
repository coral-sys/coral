//! What the uploads of a record state of its block (`open_uploads`), on every serving plan of Llama
//! 3.1 8B on one MI210 and on two, of the tiny model, and on the block diffusion plans: every one
//! opens; three facts a GPU are left to the page table, and they are the cache write's; a second
//! GPU's facts are the first one's, but for the sampler's, which runs on the first GPU alone.
//!
//! Controls, by a step built as a session does it: a token past the vocabulary, a request past the
//! model's last position, and a request of two rows where the plan's attention takes one, each
//! refused before a byte is written. At verified startup: one number changed in the second GPU's
//! facts, a fact that reads a buffer nobody stages, and an upload without its word pairs.
use crate::checked_group::{open, table_state, step, leaf_values, Step, ROWS};
use crate::plans;
use crate::records::{key_parts, listed, table, Given, PlanRecords, KNOWN, TOKEN};
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::batch::OutputSteps;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::apart_kv::slot_fact::slot_fact_matches;
use coral_runtime_table_checks::staged_facts::apart_kv::{read_kv_ids, kv_fact_data, KvIds};
use coral_runtime_table_checks::staged_facts::elems::Elems;
use coral_runtime_table_checks::staged_facts::record_group::StepInvocationsFault;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_open::{open_places, PlanPlacesFault};
use coral_runtime_table_checks::staged_facts::record_uploads::{open_uploads, BlockUpload, FactFrom};
use coral_runtime_table_checks::staged_facts::written::rows_give::StepFault;
use coral_planner_block_diffusion::plan::{INPUT_PLAN, ROUND_PLAN};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AssertData, DeploymentData, FamilyData};
use coral_test_plans::block as block_model;
use coral_test_plans::llama::pages;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::paged::build_paged;

fn opened(d: &DeploymentData, q: usize) -> Result<Vec<BlockUpload>, PlanPlacesFault> {
    let places = open_places(d, q, &mut 0)?;
    open_uploads(d, q, &places, &mut CopyChains::of_plan(d, q), &mut 0)
}

/// The facts after unit `u` of plan `q`.
fn facts(d: &DeploymentData, q: usize, u: usize) -> &[AssertData] {
    &d.contracts[d.plans[q].units[u].contract.0 as usize].events[0].int_post
}

fn serving(p: &ReadPlans) -> Vec<usize> {
    let served = |(i, o): (usize, &coral_test_plans::read::ReadPlan)| {
        matches!(o.role, PlanRole::Serving(_)).then_some(i)
    };
    p.plans.iter().enumerate().filter_map(served).collect()
}

/// How many of the uploads of `d`'s plan `q` the record check evaluates by themselves, and the
/// facts that it leaves to the page table, one list a GPU.
fn told(d: &DeploymentData, q: usize) -> (usize, Vec<Vec<(usize, KvIds)>>) {
    let us = opened(d, q).unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
    let left = |u: &BlockUpload| {
        let of = |(i, f): (usize, &FactFrom)| match f {
            FactFrom::Table(ids) => Some((i, *ids)),
            _ => None,
        };
        u.from.iter().enumerate().filter_map(of).collect::<Vec<_>>()
    };
    for u in &us {
        assert_eq!(u.from.len(), facts(d, q, u.unit).len());
        assert_eq!(
            u.from
                .iter()
                .filter(|f| matches!(f, FactFrom::Copy))
                .count(),
            2,
            "the copy's word pair, both ways"
        );
    }
    (
        us.iter().filter(|u| u.like.is_none()).count(),
        us.iter().map(left).filter(|l| !l.is_empty()).collect(),
    )
}

/// The facts that only the sampler asks of the block: the two ends of a row's top_p and one of its
/// min_p.
const SAMPLERS: usize = 3;

/// Which of a plan's uploads state the same part as an earlier one and are evaluated all the same:
/// their places.
fn unshared_repeats(us: &[BlockUpload]) -> Vec<usize> {
    let part = |u: &BlockUpload| (u.part.buffer.0, u.part.start, u.part.end);
    let again =
        |x: &usize| us[*x].like.is_none() && us[..*x].iter().any(|v| part(v) == part(&us[*x]));
    (0..us.len()).filter(again).collect()
}

fn every_plan(p: &ReadPlans, gpus: usize, plans: usize) {
    let d = &p.deployment;
    let ix = serving(p);
    assert_eq!(ix.len(), plans);
    for q in ix {
        let (evaluated, left) = told(d, q);
        let parts = open_places(d, q, &mut 0).expect("places").parts.len();
        let us = opened(d, q).expect("uploads");
        // Where every row emits, the sampler's settings are in the rows' block, and the first GPU
        // states its facts there too.
        let every_step = matches!(p.plans[q].role, PlanRole::Serving(b) if b.requests == b.tokens);
        let more = unshared_repeats(&us);
        assert_eq!(
            more,
            if gpus == 2 && every_step {
                vec![1]
            } else {
                vec![]
            },
            "plan {q}: the second GPU's, by itself"
        );
        for x in &more {
            assert_eq!(
                facts(d, q, us[*x].unit).len() + SAMPLERS,
                facts(d, q, us[0].unit).len(),
                "plan {q}"
            );
        }
        assert_eq!(
            evaluated,
            parts + more.len(),
            "plan {q}: each other part's facts are evaluated once"
        );
        assert_eq!(
            left.len(),
            gpus,
            "plan {q}: one upload a GPU has the cache write's tables"
        );
        let with = us
            .iter()
            .filter(|u| u.from.iter().any(|f| matches!(f, FactFrom::Table(_))));
        for (u, l) in with.zip(&left) {
            let fs = facts(d, q, u.unit);
            assert_eq!(l.len(), 3, "plan {q}");
            assert_eq!(
                l.iter()
                    .filter(|(i, _)| read_kv_ids(&fs[*i]).is_some())
                    .count(),
                1,
                "plan {q}: the cache fact"
            );
            for up in [false, true] {
                assert_eq!(
                    l.iter()
                        .filter(|(i, ids)| slot_fact_matches(&fs[*i], ids, up))
                        .count(),
                    1,
                    "plan {q}: {up}"
                );
            }
        }
    }
}

#[test]
fn every_plan_on_one_gpu_opens() -> Result<(), String> {
    every_plan(plans(1)?, 1, 31);
    Ok(())
}

#[test]
fn every_plan_on_two_gpus_opens() -> Result<(), String> {
    every_plan(plans(2)?, 2, 33);
    Ok(())
}

#[test]
fn the_tiny_and_the_block_models_plans_open() -> Result<(), String> {
    every_plan(&build_paged()?, 1, 3);
    let b = block_model::plans(block_model::config(6))?;
    for q in [INPUT_PLAN, ROUND_PLAN] {
        assert!(told(&b.data, q).1.is_empty(), "a plan with no page table");
    }
    Ok(())
}

// ---------------------------------------------------------------- Controls: a step that breaks a
// fact

/// Why the step `s` is refused, with `token` for its first token. Nothing of its block is written
/// then.
fn refused(s: &Step, o: &PlanRecords<'_>, token: Option<i64>) -> Result<Option<StepFault>, String> {
    let mut vs = leaf_values(s);
    if let Some(id) = token {
        vs.iter_mut()
            .find(|v| v.node.base.0 == TOKEN)
            .ok_or("a token")?
            .elems = Elems::one(id);
    }
    let g = Given {
        pages: &listed(ROWS, &s.pages),
        values: &vs,
        fed: KNOWN,
        feed: None,
    };
    match o.build(
        &InvocationKeys::Tokens(&s.batch),
        &g,
        vec![],
        &table_state(),
    ) {
        Ok(()) => Ok(None),
        Err((StepInvocationsFault::Unmet(e), block)) if block.is_empty() => Ok(Some(e)),
        Err((e, _)) => Err(format!("{e:?}")),
    }
}

/// The vocabulary of the 8B, which the embedding's fact bounds a token by.
const VOCAB: i64 = 128_256;

#[test]
fn a_token_id_out_of_range_is_refused() -> Result<(), String> {
    let o = open()?;
    let s = step(&o, 3, 40, 1);
    assert_eq!(refused(&s, &o, Some(VOCAB - 1))?, None, "the last token");
    let why = refused(&s, &o, Some(VOCAB))?;
    assert!(
        matches!(
            why,
            Some(StepFault::Value {
                batch_index: Some(0),
                ..
            })
        ),
        "{why:?}"
    );
    Ok(())
}

/// A request past the model's last position, 131,071.
#[test]
fn a_position_past_the_last_is_refused() -> Result<(), String> {
    let o = open()?;
    assert_eq!(
        refused(&step(&o, 1, 131_071, 1), &o, None)?,
        None,
        "the last position"
    );
    let why = refused(&step(&o, 1, 131_072, 1), &o, None)?;
    assert_eq!(why.and_then(StepFault::batch_index), Some(0), "{why:?}");
    Ok(())
}

/// The fact of a kernel that takes one row a request: `1 - (starts[r + 1] - starts[r]) >= 0`.
fn one_row_a_request(f: &AssertData) -> bool {
    let AssertData::AllHold { conclusion, .. } = f else {
        return false;
    };
    let [(a, x), (b, y)] = &conclusion.words[..] else {
        return false;
    };
    let next = (x.index.constant - y.index.constant).abs() == 1;
    conclusion.linear.constant == 1 && a.abs() == 1 && *a + *b == 0 && x.buffer == y.buffer && next
}

/// Planted, vllm#31625: rows with draft tokens went to an attention kernel that takes one row a
/// request. Here one of three requests runs two steps, both with an output, on each plan of one
/// step a request with room for it. **Where the plan's attention takes one row a request, the
/// record is refused. Where it takes several, as from 16 rows on on one GPU, the same record
/// passes, and it may.**
#[test]
fn a_request_of_two_rows_is_refused_by_the_kernel_for_one() -> Result<(), String> {
    for (gpus, one, several) in [(1, 3, 3), (2, 6, 0)] {
        let p = plans(gpus)?;
        let d = &p.deployment;
        let (keys, table_state) = (key_parts(d)?, table(pages(gpus)));
        let mut seen = (0, 0);
        for q in serving(p) {
            let PlanRole::Serving(class) = p.plans[q].role else {
                continue;
            };
            if class.requests != class.tokens || class.requests < 4 {
                continue;
            }
            let what = format!("{gpus} GPUs, {} rows", class.requests);
            let o = PlanRecords::open(d, &keys, q, InvocationKind::Tokens)?;
            let refused = |s: &Step| {
                let g = Given {
                    pages: &listed(ROWS, &s.pages),
                    values: &leaf_values(s),
                    fed: KNOWN,
                    feed: None,
                };
                o.build(&InvocationKeys::Tokens(&s.batch), &g, vec![], &table_state)
                    .err()
                    .map(|e| e.0)
            };
            assert_eq!(
                refused(&step(&o, 3, 40, 1)),
                None,
                "{what}: one row a request"
            );
            let mut s = step(&o, 3, 40, 1);
            // Request 1 runs its next step too. Its page of 16 cells has room for it.
            let r = &mut s.batch.requests[1];
            (r.count, r.gives) = (2, OutputSteps { first: 0, count: 2 });
            let why = refused(&s);
            let events = d.plans[q]
                .units
                .iter()
                .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
            if !events.flat_map(|e| &e.int_pre).any(one_row_a_request) {
                assert_eq!(why, None, "{what}: a kernel for several rows a request");
                seen.1 += 1;
                continue;
            }
            assert!(
                matches!(why, Some(StepInvocationsFault::Unmet(e)) if e.batch_index() == Some(1)),
                "{what}: {why:?}"
            );
            seen.0 += 1;
        }
        assert_eq!(
            seen,
            (one, several),
            "{gpus} GPUs: the plans whose attention takes one row a request, and several"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------- Controls: a plan that states
// another fact

/// A plan on two GPUs, its uploads, and a copy of the deployment to change.
type Changed = (usize, Vec<BlockUpload>, DeploymentData);

/// The first plan on two GPUs whose rows and emitting rows are as `is` asks.
fn on_two(is: impl Fn(u64, u64) -> bool) -> Result<Changed, String> {
    let p = plans(2)?;
    let q = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(b) if is(b.requests, b.tokens)))
        .ok_or("no such plan")?;
    Ok((
        q,
        opened(&p.deployment, q).map_err(|e| format!("{e:?}"))?,
        p.deployment.clone(),
    ))
}

/// The plan for 32 requests, each of which emits: one upload a GPU.
fn two() -> Result<Changed, String> {
    on_two(|rows, steps| (rows, steps) == (32, 32))
}

/// The facts of an upload, to change.
fn facts_mut<'a>(d: &'a mut DeploymentData, u: &BlockUpload) -> &'a mut Vec<AssertData> {
    &mut d.contracts[u.contract].events[0].int_post
}

/// One number changed in one fact of the second GPU: the first GPU's evaluation does not speak for
/// it, so it is evaluated by itself. In a plan where not every row emits: the first GPU has an
/// upload of the picks too, and the rows' facts are the same on both.
#[test]
fn a_changed_fact_of_the_second_gpu_is_not_the_firsts() -> Result<(), String> {
    let (q, us, mut d) = on_two(|rows, steps| rows != steps)?;
    assert_eq!(
        us.iter().map(|u| u.like).collect::<Vec<_>>(),
        [None, None, Some(0)]
    );
    let fs = facts_mut(&mut d, &us[2]);
    let evaluated = |i: &usize| {
        matches!(
            (&us[2].from[*i], &fs[*i]),
            (FactFrom::Block, AssertData::AllHold { .. })
        )
    };
    let i = (0..fs.len()).find(evaluated).ok_or("an evaluated fact")?;
    let AssertData::AllHold { conclusion, .. } = &mut fs[i] else {
        return Err("its form".into());
    };
    conclusion.linear.constant += 1;
    let changed = opened(&d, q).map_err(|e| format!("{e:?}"))?;
    assert_eq!(
        changed.iter().map(|u| u.like).collect::<Vec<_>>(),
        [None, None, None]
    );
    Ok(())
}

/// One fact more, the slot fact with a one added: it is not the cache write's, and it reads the
/// page table, which no upload of the record stages. No one could give it.
#[test]
fn a_table_fact_of_another_form_is_refused_at_open() -> Result<(), String> {
    let (q, us, mut d) = two()?;
    let fs = facts_mut(&mut d, &us[0]);
    let slot = |i: &usize| matches!(&us[0].from[*i], FactFrom::Table(ids) if slot_fact_matches(&fs[*i], ids, true));
    let i = (0..fs.len()).find(slot).ok_or("the slot fact")?;
    let mut other = fs[i].clone();
    let AssertData::AllHold { conclusion, .. } = &mut other else {
        return Err("its form".into());
    };
    conclusion.linear.constant += 1;
    // Before the copy's word pair, which stands last.
    fs.insert(fs.len() - 2, other);
    assert_eq!(opened(&d, q).map(|_| ()), Err(PlanPlacesFault::UploadFact));
    Ok(())
}

/// One fact more, that two families of rows have no value in common, over words of the block: the
/// record check has it to judge. With the second family's words in the page table, which no upload
/// of the record stages, no one could give it.
#[test]
fn an_apart_fact_of_rows_is_judged_and_one_outside_the_block_is_refused_at_open(
) -> Result<(), String> {
    let (q, us, mut d) = two()?;
    let fs = facts_mut(&mut d, &us[0]);
    let table = fs
        .iter()
        .find_map(read_kv_ids)
        .ok_or("the cache fact")?
        .block;
    let rows = fs
        .iter()
        .enumerate()
        .find_map(|(i, f)| match (&us[0].from[i], f) {
            (
                FactFrom::Block,
                AssertData::Distinct {
                    rank: 1,
                    bounds,
                    value,
                    ..
                },
            ) if !value.words.is_empty() => Some(FamilyData {
                rank: 1,
                bounds: bounds.clone(),
                guards: vec![],
                value: value.clone(),
            }),
            _ => None,
        });
    let left = rows.ok_or("a fact of rows")?;
    let mut right = left.clone();
    right.value.linear.constant -= 1;
    // Before the copy's word pair, which stands last.
    let at = fs.len() - 2;
    fs.insert(
        at,
        AssertData::Apart {
            left: left.clone(),
            right: right.clone(),
        },
    );
    let judged = opened(&d, q).map_err(|e| format!("{e:?}"))?;
    assert!(
        matches!(judged[0].from[at], FactFrom::Block),
        "the block decides it"
    );
    right.value.words[0].1.buffer = table;
    facts_mut(&mut d, &us[0])[at] = AssertData::Apart { left, right };
    assert_eq!(opened(&d, q).map(|_| ()), Err(PlanPlacesFault::UploadFact));
    Ok(())
}

/// The plan with its first upload's cache fact made over other ids; its two slot facts stay.
fn with_ids(
    change: impl FnOnce(&DeploymentData, usize, &mut KvIds),
) -> Result<Option<PlanPlacesFault>, String> {
    let (q, us, mut d) = two()?;
    let places = open_places(&d, q, &mut 0).map_err(|e| format!("{e:?}"))?;
    let fs = facts(&d, q, us[0].unit);
    let (i, mut ids) = fs
        .iter()
        .enumerate()
        .find_map(|(i, f)| Some((i, read_kv_ids(f)?)))
        .ok_or("the cache fact")?;
    change(&d, q, &mut ids);
    facts_mut(&mut d, &us[0])[i] = kv_fact_data(&ids);
    Ok(open_uploads(&d, q, &places, &mut CopyChains::of_plan(&d, q), &mut 0).err())
}

/// **The page table of a fact that the check leaves out is the plan's own.** A cache fact over a
/// buffer that is no page table, the cache itself: nobody would check it, and nothing that the
/// engine keeps gives it. The same fact as it was passes.
#[test]
fn a_cache_fact_over_no_page_table_is_refused_at_open() -> Result<(), String> {
    assert_eq!(with_ids(|_, _, _| ())?, None);
    let cache = |d: &DeploymentData, q: usize| {
        let asks = |k: &&coral_plan_ir::data::ContractData| {
            k.events
                .iter()
                .any(|e| e.int_pre.iter().any(|a| read_kv_ids(a).is_some()))
        };
        let of = |u: &coral_plan_ir::data::UnitData| &d.contracts[u.contract.0 as usize];
        let k = d.plans[q]
            .units
            .iter()
            .map(of)
            .find(asks)
            .expect("a cache write");
        k.events[0].writes[0].cells[0].buffer
    };
    let r = with_ids(|d, q, ids| {
        assert_ne!(ids.block, cache(d, q));
        ids.block = cache(d, q);
    });
    // It is the block table of no store.
    assert_eq!(r?, Some(PlanPlacesFault::CellsDiffer));
    Ok(())
}

/// A row of the page table is 8,192 entries, and not 42.
#[test]
fn a_cache_fact_by_another_width_is_refused_at_open() -> Result<(), String> {
    assert_eq!(
        with_ids(|_, _, ids| ids.width = 42)?,
        Some(PlanPlacesFault::UploadTable)
    );
    Ok(())
}

/// The picks' parameter has the range of the requests', and counts something else.
#[test]
fn a_cache_fact_with_another_requests_bound_is_refused_at_open() -> Result<(), String> {
    let r = with_ids(|d, q, ids| {
        let ps = &d.plans[q].frame.params;
        let other = (0..ps.len())
            .find(|p| *p as u64 != ids.reqs.0 && ps[*p].1 == ps[ids.reqs.0 as usize].1);
        ids.reqs.0 = other.expect("a parameter with that range") as u64;
    });
    assert_eq!(r?, Some(PlanPlacesFault::UploadTable));
    Ok(())
}

/// A copy with a precondition is refused by its unit.
#[test]
fn a_copy_that_asks_something_is_refused_at_open() -> Result<(), String> {
    let (q, us, mut d) = two()?;
    let places = open_places(&d, q, &mut 0).map_err(|e| format!("{e:?}"))?;
    let asked = facts(&d, q, us[1].unit)[0].clone();
    d.contracts[us[1].contract].events[0].int_pre.push(asked);
    let unit = us[1].unit;
    assert_eq!(
        open_uploads(&d, q, &places, &mut CopyChains::of_plan(&d, q), &mut 0).err(),
        Some(PlanPlacesFault::UploadAsks { unit })
    );
    Ok(())
}

/// An upload that states facts and no word pair does not say what it copies.
#[test]
fn an_upload_without_its_pairs_is_refused_at_open() -> Result<(), String> {
    let (q, us, mut d) = two()?;
    let places = open_places(&d, q, &mut 0).map_err(|e| format!("{e:?}"))?;
    let from = us[1].from.clone();
    let mut i = 0;
    facts_mut(&mut d, &us[1]).retain(|_| {
        i += 1;
        !matches!(from[i - 1], FactFrom::Copy)
    });
    assert_eq!(
        open_uploads(&d, q, &places, &mut CopyChains::of_plan(&d, q), &mut 0).map(|_| ()),
        Err(PlanPlacesFault::UploadApart)
    );
    Ok(())
}
