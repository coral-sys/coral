//! What a session checks across all plans when it opens, on every deployment that is served or
//! tested: a plan whose records run steps reads pages if any plan does (`check_pages`), and a plan
//! of one-request records sets the request slot at the parameter by which the plans' facts name it
//! (`buffer_part_param_of`, `open_params`); and every plan writes the pages of rows that the others
//! read, none if it runs no step, and states a fact of its page tables (`check_page_facts`), and
//! has no host unit with a precondition (`check_host_free`); no plan but one that copies names a
//! page by a number of its record's (`check_page_facts` too); what a plan keeps in a request's
//! buffer part lies on devices, and the load plan uses no request slot (`check_buffer_parts`). No
//! plan is refused. Controls, each on changed plans: a serving plan with no paged value at its
//! entry; a reader with pages of half the rows; one with a row for two positions; a plan with cells
//! taken for an update; a plan that states nothing of its table, or, on two GPUs, of the second's;
//! a host fill with a precondition; a fact that names a second parameter for the request slot, or
//! one that no request slot has; a value of a request's buffer part in host memory; a load plan
//! that states a request's rows.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_execution::session::names::plan_takes::open_kind;
use coral_runtime_execution::session::opened_plans::open_params;
use coral_runtime_execution::session::opened_plans::host_free::check_host_free;
use coral_runtime_execution::session::opened_plans::pages::{check_page_facts, check_pages, reads_pool};
use coral_runtime_execution::session::opened_plans::OpenRefusal;
use coral_runtime_execution::session::opened_plans::buffer_part::{
    check_buffer_parts, buffer_part_param_of,
};
use coral_runtime_table_checks::frame_names::kind::{runs_last_step, InvocationKind};
use coral_runtime_table_checks::staged_facts::apart_kv::read_kv_ids;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_params::ParamFault;
use coral_test_plans::llama::catalog;
use coral_planner_block_diffusion::plan::{BlockTarget, INPUT_PLAN, LOAD_PLAN, ROUND_PLAN, UNIT};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, DeviceKindData, VarData};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_ir::ids::ParamIx;
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_dataflow::kept_named::page_key_x;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_units::key_plans::check_key_forms;
use coral_test_plans::read::{ReadBlockPlan, ReadPlans};
use coral_test_plans::tiny::paged::build_paged;
use coral_test_plans::{block, llama};
use std::collections::BTreeSet;

/// What verified startup says of one plan: its kind, and the request slot's parameter where its
/// records run steps.
type PlanSaid = (InvocationKind, Option<u64>);

/// Why verified startup refuses a deployment for its pages or its request slot, with the plan.
#[derive(Debug, PartialEq, Eq)]
enum Why {
    /// Fact `.1` of the plan names another request slot.
    BufferPart(usize, usize),
    /// Where the value of a request's buffer part lies, or the load plan (`check_buffer_parts`).
    BufferParts(OpenRefusal),
    /// The plan reads no page.
    NoPages(usize),
    /// The pages of the plan and those of the others do not fit.
    Pages(OpenRefusal),
    /// Unit `.1` of the plan runs on a host row and has a precondition.
    HostPre(usize, usize),
    /// The plan's parameters.
    Params(usize, ParamFault),
}

fn parts(d: &DeploymentData) -> KeyParts {
    let (names, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plans' own graph");
    check_key_forms(d, &names, &t, &mut 0)
        .expect("every key is of a known form")
        .parts
}

/// Every plan of `d`, whose load plan is `load`, through the checks in the order of `open_plans`.
/// `n` is what the keys count with.
fn opened(d: &DeploymentData, n: &KeyParts, load: usize) -> Result<Vec<PlanSaid>, Why> {
    let pool = reads_pool(d);
    let buffer_part = buffer_part_param_of(d).map_err(|(q, x)| Why::BufferPart(q, x))?;
    check_buffer_parts(d, load, buffer_part).map_err(Why::BufferParts)?;
    let mut said = vec![];
    for (q, p) in d.plans.iter().enumerate() {
        let one_request = runs_last_step(p).expect("one kind of names");
        let kind = open_kind(d, n, q, load, one_request).expect("the plan fits its kind");
        let places = open_places(d, q, &mut 0).expect("the block's places");
        let params =
            open_params(p, n, &places, kind, buffer_part).map_err(|e| Why::Params(q, e))?;
        if !check_pages(
            d,
            q,
            pool,
            params.is_some() && !matches!(kind, InvocationKind::TakesValue),
        ) {
            return Err(Why::NoPages(q));
        }
        check_page_facts(d, q, &places, kind, pool).map_err(Why::Pages)?;
        check_host_free(d, q).map_err(|u| Why::HostPre(q, u))?;
        said.push((kind, params.map(|x| x.names.buffer_part)));
    }
    Ok(said)
}

/// A language model's plans pass: there is a pool, each serving plan reads it, and no plan has a
/// request slot.
fn language(name: &str, p: &ReadPlans) {
    let d = &p.deployment;
    let load = p
        .plans
        .iter()
        .position(|x| matches!(x.role, PlanRole::Load))
        .expect("a load plan");
    assert!(reads_pool(d), "{name}");
    assert_eq!(buffer_part_param_of(d), Ok(None), "{name}");
    let said = opened(d, &parts(d), load).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let kinds = |k: InvocationKind| said.iter().filter(|x| x.0 == k).count();
    let serving = p
        .plans
        .iter()
        .filter(|x| matches!(x.role, PlanRole::Serving(_)))
        .count();
    assert!(
        serving > 0 && kinds(InvocationKind::Tokens) == serving,
        "{name}: {said:?}"
    );
    assert!(
        kinds(InvocationKind::Load) == 1 && kinds(InvocationKind::Update) > 0,
        "{name}: {said:?}"
    );
    assert_eq!(
        said.len(),
        serving + 1 + kinds(InvocationKind::Update),
        "{name}"
    );
}

#[test]
fn the_tiny_plans_read_their_pool() {
    language("tiny", &build_paged().expect("the tiny plans"));
}

#[test]
fn llama_8b_on_one_and_two_gpus_reads_its_pool() {
    for gpus in [1, 2] {
        language(
            &format!("8B on {gpus}"),
            llama::plans(gpus).expect("the plans"),
        );
    }
}

/// Llama with two layers. The session cannot open these plans, since the MI210's paged kernels fit
/// the pages of 32 layers only (`open_places` refuses them first), so the checks that read no
/// places run alone here.
#[test]
fn a_small_llama_on_one_and_two_gpus_reads_its_pool() {
    let (all, two) = ("\"num_hidden_layers\":32", "\"num_hidden_layers\":2");
    assert_eq!(llama::EIGHT_B.matches(all).count(), 1);
    let text = llama::EIGHT_B.replace(all, two);
    for gpus in [1, 2] {
        let at = Placement {
            device_kind: "hip:gfx90a:64".into(),
            backend: "hip:gfx90a".into(),
            devices: (1..=gpus).collect(),
            rows_per_page: 16,
            pages: vec![8193],
            slots: 32,
            recurrent_states: None,
            copy_digest: vec![0; 32],
            host_copy_digest: vec![1; 32],
            host_read_digest: vec![2; 32],
            host_slice_digest: vec![6; 32],
        };
        let plans = llama::plans_of_text(&text, &catalog(), &at)
            .map(ReadPlans::from)
            .expect("the plans");
        let d = &plans.deployment;
        assert_eq!(buffer_part_param_of(d), Ok(None));
        assert!(reads_pool(d));
        for (q, p) in plans.plans.iter().enumerate() {
            let serves = matches!(p.role, PlanRole::Serving(_));
            assert!(check_pages(d, q, true, serves), "plan {q} on {gpus}");
            assert_eq!(check_host_free(d, q), Ok(()), "plan {q} on {gpus}");
        }
    }
}

/// The block plans for `requests` requests under way at once.
fn block_plans(requests: u64) -> DeploymentData {
    let at = BlockTarget {
        requests,
        ..block::target()
    };
    let built = block::plan(&mut block::config(6), &coral_cpu_kernels::catalog(), &at)
        .expect("the block plans");
    ReadBlockPlan::from(built).data
}

const BLOCK_SAID: [PlanSaid; 3] = {
    let buffer_part = Some(UNIT.0);
    [
        (InvocationKind::TakesInput, buffer_part),
        (InvocationKind::RunsStep, buffer_part),
        (InvocationKind::Load, None),
    ]
};

/// The input's plan has no fact about a request slot, and with one request at once the request
/// slot's parameter has one value: both take the parameter that the round's facts name.
#[test]
fn every_block_plan_sets_the_buffer_part_that_the_rounds_facts_name() {
    assert_eq!((INPUT_PLAN, ROUND_PLAN, LOAD_PLAN), (0, 1, 2));
    for requests in [1, 3] {
        let d = block_plans(requests);
        assert!(!reads_pool(&d));
        assert_eq!(
            d.plans[ROUND_PLAN].frame.params[UNIT.0 as usize],
            (0, requests as i64 - 1)
        );
        assert_eq!(buffer_part_param_of(&d), Ok(Some(UNIT.0)));
        assert_eq!(
            opened(&d, &parts(&d), LOAD_PLAN),
            Ok(BLOCK_SAID.to_vec()),
            "{requests} requests"
        );
    }
    let (_, d) = block::without_layers("cpu", vec![0; 32]).expect("the smallest plans");
    assert_eq!(opened(&d, &parts(&d), LOAD_PLAN), Ok(BLOCK_SAID.to_vec()));
}

#[test]
fn a_serving_plan_that_reads_no_page_is_refused() {
    let plans = build_paged().expect("the tiny plans");
    let load = plans
        .plans
        .iter()
        .position(|x| matches!(x.role, PlanRole::Load))
        .expect("a load plan");
    let n = parts(&plans.deployment);
    let serving = |q: &usize| matches!(plans.plans[*q].role, PlanRole::Serving(_));
    for q in (0..plans.plans.len()).filter(serving) {
        let mut d = build_paged().expect("the tiny plans").deployment;
        d.plans[q].entry.retain(|a| !paged_x(a));
        assert_eq!(opened(&d, &n, load), Err(Why::NoPages(q)));
    }
    // With no paged value in any plan there is no pool, and the first plan that writes pages has
    // nowhere to write.
    let mut d = build_paged().expect("the tiny plans").deployment;
    d.plans
        .iter_mut()
        .for_each(|p| p.entry.retain(|a| !paged_x(a)));
    let writes = (0..d.plans.len())
        .find(|&p| {
            !open_places(&d, p, &mut 0)
                .expect("the places")
                .cells
                .is_empty()
        })
        .expect("a plan with cells");
    assert!(!reads_pool(&d));
    assert_eq!(
        opened(&d, &n, load),
        Err(Why::Pages(OpenRefusal::NoPages { plan: writes }))
    );
}

/// The tiny plans, with the first that serves and the one that loads the weights.
fn serving_and_load() -> (ReadPlans, usize, usize) {
    let plans = build_paged().expect("the tiny plans");
    let at = |f: fn(&PlanRole) -> bool| {
        plans
            .plans
            .iter()
            .position(|x| f(&x.role))
            .expect("the plan")
    };
    let (serving, load) = (
        at(|r| matches!(r, PlanRole::Serving(_))),
        at(|r| matches!(r, PlanRole::Load)),
    );
    (plans, serving, load)
}

/// Paged fact `a` finds its rows by pages of half as many rows.
fn halved(a: &mut AssertData) {
    let AssertData::Stores { view, .. } = a else {
        panic!("a stored value")
    };
    let rows = view.bounds[4].constant;
    assert!(rows > 1 && rows % 2 == 0);
    view.bounds[4].constant = rows / 2;
    for (c, _) in view
        .guards
        .iter_mut()
        .flat_map(|g| g.linear.terms.iter_mut())
    {
        if c.abs() == rows {
            *c /= 2;
        }
    }
}

#[test]
fn a_reader_of_other_pages_is_refused() {
    let (plans, q, load) = serving_and_load();
    let (mut d, n) = (
        plans.deployment,
        parts(&build_paged().expect("the tiny plans").deployment),
    );
    let fact = d.plans[q]
        .entry
        .iter()
        .position(paged_x)
        .expect("a paged fact");
    halved(&mut d.plans[q].entry[fact]);
    let plan = (0..d.plans.len())
        .find(|&p| {
            !open_places(&d, p, &mut 0)
                .expect("the places")
                .cells
                .is_empty()
        })
        .expect("a plan with cells");
    assert_eq!(
        opened(&d, &n, load),
        Err(Why::Pages(OpenRefusal::PagedValueLayout {
            plan,
            reader: q,
            fact
        }))
    );
}

/// Paged fact `a` has a row for each two positions: it counts rows whose second position counts,
/// and names each by it.
fn packed(a: &mut AssertData) {
    let AssertData::Stores { view, target } = a else {
        panic!("a stored value")
    };
    let count = view
        .guards
        .iter_mut()
        .find(|g| g.linear.terms.len() == 1 && !g.words.is_empty())
        .expect("the count");
    (count.linear.constant, count.linear.terms[0].0) = (-2, -2);
    (target.index.linear.constant, target.index.linear.terms[0].0) = (1, 2);
}

/// A value with one row for two positions has pages of half as many rows as the others. Planted:
/// pages of as many, which would be of twice the store's cells.
#[test]
fn a_reader_of_packed_rows_reads_the_stores_pages() {
    let (plans, q, load) = serving_and_load();
    let n = parts(&plans.deployment);
    let fact = plans.deployment.plans[q]
        .entry
        .iter()
        .position(paged_x)
        .expect("a paged fact");
    let with = |changes: &[fn(&mut AssertData)]| {
        let mut d = build_paged().expect("the tiny plans").deployment;
        changes
            .iter()
            .for_each(|change| change(&mut d.plans[q].entry[fact]));
        let plan = (0..d.plans.len())
            .find(|&p| {
                !open_places(&d, p, &mut 0)
                    .expect("the places")
                    .cells
                    .is_empty()
            })
            .expect("a plan with cells");
        (opened(&d, &n, load), plan)
    };
    assert_eq!(
        with(&[packed, halved]).0,
        opened(&plans.deployment, &n, load)
    );
    let (said, plan) = with(&[packed]);
    assert_eq!(
        said,
        Err(Why::Pages(OpenRefusal::PagedValueLayout {
            plan,
            reader: q,
            fact
        }))
    );
}

#[test]
fn a_plan_that_writes_pages_is_no_update() {
    let (plans, q, _) = serving_and_load();
    let d = &plans.deployment;
    let places = open_places(d, q, &mut 0).expect("the places");
    assert!(check_page_facts(d, q, &places, InvocationKind::Tokens, true).is_ok());
    for kind in [InvocationKind::Load, InvocationKind::Update] {
        assert_eq!(
            check_page_facts(d, q, &places, kind, true),
            Err(OpenRefusal::StoresRows { plan: q })
        );
    }
}

#[test]
fn an_update_that_reads_pages_is_refused() {
    let (plans, q, load) = serving_and_load();
    let mut d = plans.deployment;
    let update = (0..d.plans.len())
        .find(|&p| p != load && !matches!(plans.plans[p].role, PlanRole::Serving(_)))
        .expect("an update");
    let places = open_places(&d, update, &mut 0).expect("the places");
    assert!(
        places.cells.is_empty()
            && check_page_facts(&d, update, &places, InvocationKind::Update, true).is_ok()
    );
    // A serving plan's entry facts, the ones of its table too, at the update's entry.
    d.plans[update].entry = std::mem::take(&mut d.plans[q].entry);
    assert_eq!(
        check_page_facts(&d, update, &places, InvocationKind::Update, true),
        Err(OpenRefusal::ReadsPages { plan: update })
    );
}

/// Only a record that copies says by a number of its own which page it leaves. Of any other plan's
/// record the step table says it, and a fact that names its batched request by a parameter would be
/// believed by nobody.
#[test]
fn a_plan_that_serves_names_no_page_by_a_number() {
    let (plans, q, load) = serving_and_load();
    let mut d = plans.deployment;
    let update = (0..d.plans.len())
        .find(|&p| p != load && !matches!(plans.plans[p].role, PlanRole::Serving(_)))
        .expect("an update");
    let places = open_places(&d, update, &mut 0).expect("the places");
    let at = d.plans[q]
        .exit
        .iter()
        .position(paged_x)
        .expect("a page at the end");
    let mut fact = d.plans[q].exit.swap_remove(at);
    let AssertData::Stores { target, .. } = &mut fact else {
        panic!("a value")
    };
    target.group.words.clear();
    target.group.linear.terms = vec![(1, VarData::Param(ParamIx(0)))];
    d.plans[update].exit.push(fact);
    let asked = |kind| check_page_facts(&d, update, &places, kind, true);
    assert_eq!(
        asked(InvocationKind::Update),
        Err(OpenRefusal::NamesPages { plan: update })
    );
    assert_eq!(asked(InvocationKind::Copies), Ok(()));
}

#[test]
fn a_plan_that_states_nothing_of_its_table_is_refused() {
    let (plans, q, load) = serving_and_load();
    let (mut d, n) = (
        plans.deployment,
        parts(&build_paged().expect("the tiny plans").deployment),
    );
    d.plans[q]
        .entry
        .retain(|a| matches!(a, AssertData::Stores { .. }));
    let fact = d.plans[q]
        .entry
        .iter()
        .position(paged_x)
        .expect("a paged fact");
    assert_eq!(
        opened(&d, &n, load),
        Err(Why::Pages(OpenRefusal::TableUnstated { plan: q, fact }))
    );
}

/// Integer fact `a` reads a word of buffer `b`.
fn reads(a: &AssertData, b: u64) -> bool {
    let among = |xs: &[AffineData]| xs.iter().flat_map(|x| &x.words).any(|w| w.1.buffer.0 == b);
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold {
            guards, conclusion, ..
        } => among(guards) || among(std::slice::from_ref(conclusion)),
        AssertData::Distinct { guards, value, .. } => {
            among(guards) || among(std::slice::from_ref(value))
        }
        AssertData::Apart { .. } => panic!("no entry fact of these plans is one"),
    }
}

/// Every serving plan on two GPUs writes the pages of each by that GPU's table. One that states the
/// second's paged values and nothing else of its table is refused. So is one that states no paged
/// value on the second either, though each paged value that it does state is by a table that it
/// speaks of.
#[test]
fn a_plan_silent_on_the_second_gpus_table_is_refused() {
    let plans = llama::plans(2).expect("the plans");
    let q = plans
        .plans
        .iter()
        .position(|x| matches!(x.role, PlanRole::Serving(_)))
        .expect("a serving plan");
    let mut d = plans.deployment.clone();
    let places = open_places(&d, q, &mut 0).expect("the places");
    let tables: BTreeSet<u64> = d.plans[q]
        .entry
        .iter()
        .filter_map(|a| page_key_x(a).map(|k| k.table))
        .collect();
    assert_eq!(tables.len(), 2);
    let second = *tables.last().expect("a table");
    let is_second = |a: &AssertData| {
        if paged_x(a) {
            page_key_x(a).is_some_and(|k| k.table == second)
        } else {
            reads(a, second)
        }
    };
    d.plans[q].entry.retain(|a| !is_second(a) || paged_x(a));
    let fact = d.plans[q]
        .entry
        .iter()
        .position(&is_second)
        .expect("a paged value on the second GPU");
    let said = check_page_facts(&d, q, &places, InvocationKind::Tokens, true);
    assert_eq!(said, Err(OpenRefusal::TableUnstated { plan: q, fact }));
    d.plans[q].entry.retain(|a| !is_second(a));
    let writes = |u: usize| {
        let c = &d.contracts[d.plans[q].units[u].contract.0 as usize];
        c.events
            .iter()
            .flat_map(|e| &e.int_pre)
            .filter_map(read_kv_ids)
            .any(|k| k.block.0 == second)
    };
    let unit = (0..d.plans[q].units.len())
        .find(|&u| writes(u))
        .expect("a unit that writes the second GPU's pages");
    let said = check_page_facts(&d, q, &places, InvocationKind::Tokens, true);
    assert_eq!(said, Err(OpenRefusal::CacheTableUnstated { plan: q, unit }));
}

#[test]
fn a_host_fill_with_a_precondition_is_refused() {
    let (plans, q, _) = serving_and_load();
    let mut d = plans.deployment;
    assert_eq!(check_host_free(&d, q), Ok(()));
    let on_host = |d: &DeploymentData, c: usize| {
        d.contracts[c].events.iter().any(|e| {
            let there = |x: u64| matches!(d.devices[x as usize].kind, DeviceKindData::Host);
            !e.writes.is_empty() && e.launches.iter().any(|l| there(l.device))
        })
    };
    let unit = d.plans[q]
        .units
        .iter()
        .position(|u| on_host(&d, u.contract.0 as usize))
        .expect("a host unit that writes");
    let c = d.plans[q].units[unit].contract.0 as usize;
    // The plan's own integer fact about its page table: true or not, a host unit may not ask for
    // it.
    let at = d.plans[q]
        .entry
        .iter()
        .position(|a| matches!(a, AssertData::AllHold { .. }))
        .expect("an integer fact");
    let fact = d.plans[q].entry.remove(at);
    d.contracts[c].events[0].int_pre.push(fact);
    assert_eq!(check_host_free(&d, q), Err(unit));
}

/// Entry fact `x` of the round names its part by parameter `to`.
fn renamed(d: &mut DeploymentData, x: usize, to: u64) {
    let AssertData::Stores { view, .. } = &mut d.plans[ROUND_PLAN].entry[x] else {
        panic!("a stored value")
    };
    for (_, v) in view
        .cells
        .iter_mut()
        .flat_map(|c| c.offset.linear.terms.iter_mut())
    {
        if matches!(v, VarData::Param(p) if p.0 == UNIT.0) {
            *v = VarData::Param(ParamIx(to));
        }
    }
}

#[test]
fn a_fact_that_names_another_buffer_part_is_refused() {
    let n = parts(&block_plans(3));
    // The round's second fact about a request slot names parameter 4, its first still names 3.
    let mut d = block_plans(3);
    renamed(&mut d, 1, 4);
    assert_eq!(
        opened(&d, &n, LOAD_PLAN),
        Err(Why::BufferPart(ROUND_PLAN, 1))
    );
    // Both name parameter 4: parameter 3, with several values, is then no request slot and no
    // count.
    renamed(&mut d, 0, 4);
    assert_eq!(buffer_part_param_of(&d), Ok(Some(4)));
    assert_eq!(
        opened(&d, &n, LOAD_PLAN),
        Err(Why::Params(INPUT_PLAN, ParamFault::Unnamed(UNIT.0)))
    );
}

/// Each of the round's two facts about a request slot, moved to a host row's allocation: the
/// prompt, and the block of the round before.
#[test]
fn a_value_in_a_buffer_part_in_host_memory_is_refused() {
    let n = parts(&block_plans(3));
    for x in [0, 1] {
        let mut d = block_plans(3);
        let host = d
            .devices
            .iter()
            .position(|r| matches!(r.kind, DeviceKindData::Host))
            .expect("a host row") as u64;
        let f = &mut d.plans[ROUND_PLAN];
        let AssertData::Stores { view, .. } = &f.entry[x] else {
            panic!("a stored value")
        };
        let alloc = f.frame.buffers[view.cells[0].buffer.0 as usize].alloc;
        assert_ne!(f.frame.allocs[alloc as usize].device, host);
        f.frame.allocs[alloc as usize].device = host;
        let refused = OpenRefusal::BufferPartOnHost {
            plan: ROUND_PLAN,
            fact: x,
        };
        assert_eq!(opened(&d, &n, LOAD_PLAN), Err(Why::BufferParts(refused)));
    }
}

/// The load plan states the prompt's rows at its end, which no request gave it. It computes
/// nothing, so it passes for a plan that takes a request's input in. Where no plan keeps anything
/// in a request's buffer part, the same load plan is asked nothing.
#[test]
fn a_load_plan_of_one_request_records_is_refused() {
    let n = parts(&block_plans(3));
    let mut d = block_plans(3);
    let rows = |a: &&AssertData| matches!(a, AssertData::Stores { target, .. } if target.group.linear.constant == 0);
    let stated = d.plans[INPUT_PLAN]
        .exit
        .iter()
        .find(rows)
        .expect("the prompt's rows")
        .clone();
    d.plans[LOAD_PLAN].exit.push(stated);
    assert_eq!(runs_last_step(&d.plans[LOAD_PLAN]), Some(true));
    assert_eq!(
        opened(&d, &n, LOAD_PLAN),
        Err(Why::BufferParts(OpenRefusal::BufferPartInLoad {
            plan: LOAD_PLAN
        }))
    );
    assert_eq!(check_buffer_parts(&d, LOAD_PLAN, None), Ok(()));
}
