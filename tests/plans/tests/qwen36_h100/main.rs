//! **The plans of the real Qwen3.6-35B-A3B on one H100**, its 16-bit checkpoint, one prompt token a
//! step: the builder makes them from the H100's own contracts, and the plan verifier takes them, on
//! a CPU: for the class of 2 requests alone, and for the classes of 2, 4 and 8. Nothing runs on a
//! GPU, and the declarations of its kernels are made up.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_kernel_h100::catalog::by_vocab::vocab_248320;
use coral_qwen36_h100_kernels::bf16 as bf16_catalog;
use coral_qwen36_h100::H100_QWEN36;
use coral_kernel_h100::pools::HEADS_16_2;
use coral_test_plans::libraries::H100LmLibrary as LmLibrary;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_model_qwen36::Qwen36;
use coral_device_h100::constants;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::declared::no_origin;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::{KernelBuild, BufferRoleWire, BuiltWire, KernelCatalogWire, NeedWire};
use coral_test_plans::start::check_placement;
use coral_tcb::digest::sha256;
use coral_test_plans::qwen36_h100::{plans_of, with_classes_up_to, PAGES, PUBLISHED};
use coral_test_plans::read::{self, ReadPlan, ReadPlans};
use coral_test_plans::{config, made_up};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

mod folded;
mod open;
mod stores_apart;
#[path = "../support/opens.rs"]
mod opens;

#[path = "../support/contracts_run.rs"]
mod contracts_run;
use contracts_run::contracts_run;

type Whole = LazyLock<Result<ReadPlans, String>>;

/// The plans for the class of 2 alone, and for all three. Built once: a control that needs a wrong
/// plan changes a copy.
static TWO: Whole = LazyLock::new(|| {
    plans_of(
        PUBLISHED,
        &with_classes_up_to(2, (H100_QWEN36.catalog)()),
        PAGES,
    )
});
static EIGHT: Whole = LazyLock::new(|| {
    plans_of(
        PUBLISHED,
        &with_classes_up_to(8, (H100_QWEN36.catalog)()),
        PAGES,
    )
});

fn plans(of: &'static Whole) -> Result<&'static ReadPlans, String> {
    of.as_ref().map_err(Clone::clone)
}

/// The catalog would leave out the entry of a contract with a fault, without a word.
#[test]
fn no_contract_of_the_catalog_has_a_fault() {
    let sizes = &(H100_QWEN36.catalog)().batch_buckets[0].buckets;
    let faults: Vec<_> = bf16_catalog::by_contract(sizes)
        .into_iter()
        .filter_map(|(n, e)| e.err().map(|e| (n, e)))
        .collect();
    assert_eq!(faults, []);
    assert_eq!(vocab_248320::folded(sizes).err(), None);
}

/// Every node of the model that reads another is made by each serving plan, by one unit; the others
/// are weights and the step's words. A residual sum stands there twice, as copies 1 and 2 of its
/// node: the norm of the same launch reads the first, before it is rounded, and every later reader
/// the second, which is stored. The sum of a layer's experts is no residual sum, and stands there
/// once.
#[test]
fn each_node_is_computed_once() -> Result<(), String> {
    let p = plans(&EIGHT)?;
    let d = &p.deployment;
    let nodes = &d.reference_graph.nodes;
    let id = |n: u64| d.policy.ops[nodes[n as usize].op as usize].id.as_str();
    let reads: Vec<u64> = (0u64..)
        .zip(nodes)
        .filter(|(_, n)| !n.inputs.is_empty())
        .map(|(i, _)| i)
        .collect();
    let norms = reads
        .iter()
        .filter(|n| id(**n) == "coral/rms-norm-plus-one");
    let sums: BTreeSet<u64> = norms
        .flat_map(|n| &nodes[*n as usize].inputs)
        .map(|i| i.source.base.0)
        .filter(|n| id(*n) == "coral/add")
        .collect();
    assert_eq!(sums.len(), 80, "two residual sums a layer");
    let mut classes = Vec::new();
    for (built, plan) in p.plans.iter().zip(&d.plans) {
        let PlanRole::Serving(class) = built.role else {
            continue;
        };
        classes.push(class.requests);
        let mut made: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for n in plan.units.iter().flat_map(|u| &u.binding.body_nodes) {
            made.entry(n.base.0).or_default().push(n.sub);
        }
        assert_eq!(made.keys().copied().collect::<Vec<_>>(), reads, "{class:?}");
        let wrong: Vec<_> = made
            .iter()
            .filter(|(n, subs)| {
                **subs
                    != if sums.contains(n) {
                        vec![1, 2]
                    } else {
                        vec![0]
                    }
            })
            .map(|(n, subs)| (n, id(*n), subs))
            .collect();
        assert!(wrong.is_empty(), "{class:?}: {wrong:?}");
    }
    assert_eq!(classes, [2, 4, 8]);
    Ok(())
}

/// **Each step plan takes words of a prompt**, read off its facts, though the model keeps states:
/// its kernels ask none of a request's first words.
#[test]
fn each_step_plan_takes_prompts() -> Result<(), String> {
    for of in [&TWO, &EIGHT] {
        let steps = plans(of)?
            .built
            .plans
            .iter()
            .filter(|b| matches!(b.role, PlanRole::Serving(_)));
        let says: Vec<_> = steps.map(|b| b.takes_prompts).collect();
        assert!(!says.is_empty() && says.iter().all(|p| *p), "{says:?}");
    }
    Ok(())
}

/// **The pool rows that the cache write goes to begin the upload block**, where a session looks for
/// them, though the first layer is a recurrent one and the words of its states' rows are read
/// before. Of the tables at the first byte of a block, `slots` is the only one.
#[test]
fn the_pool_rows_begin_the_upload_block() -> Result<(), String> {
    for (of, classes) in [(&TWO, 1), (&EIGHT, 3)] {
        let serving = plans(of)?
            .plans
            .iter()
            .filter(|b| matches!(b.role, PlanRole::Serving(_)));
        let mut seen = 0;
        for built in serving {
            let at_zero = built
                .staged
                .iter()
                .filter(|(_, _, _, at)| *at == 0)
                .map(|(_, home, _, _)| home);
            // The words of the rows that emit begin a block of their own: a leaf of the model, no
            // table.
            let tables: Vec<_> = at_zero.filter(|h| matches!(h, Home::Shared(_))).collect();
            assert_eq!(tables, [&Home::Shared("slots".into())], "{:?}", built.role);
            seen += 1;
        }
        assert_eq!(seen, classes);
    }
    Ok(())
}

fn refusal_of(of: &'static Whole) -> Result<Option<Refusal>, String> {
    let model = read::model(&Qwen36, config(PUBLISHED)?)?;
    Ok(verify_plan::<LmLibrary>(&model, &plans(of)?.deployment).err())
}

#[test]
fn the_plan_verifier_accepts_the_class_of_two() -> Result<(), String> {
    assert_eq!(refusal_of(&TWO)?, None);
    Ok(())
}

#[test]
fn the_plan_verifier_accepts_the_classes_up_to_eight() -> Result<(), String> {
    assert_eq!(refusal_of(&EIGHT)?, None);
    Ok(())
}

/// The contracts that run a kernel: 20 a class, none in two classes. Those of the class of 2 are
/// the same ones when it is the only class, so what is declared for that class alone serves the
/// three classes too.
#[test]
fn each_class_runs_twenty_contracts() -> Result<(), String> {
    let (first, all) = (contracts_run(plans(&TWO)?)?, contracts_run(plans(&EIGHT)?)?);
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
    assert_eq!(
        [2, 4, 8].map(|rows| list.iter().filter(|x| x.0 == rows).count()),
        [20; 3]
    );
    assert_eq!(list.len(), 60);
    let other: Vec<_> = first
        .iter()
        .filter(|(k, at)| all.get(*k) != Some(at))
        .map(|(_, at)| at)
        .collect();
    assert_eq!(
        (first.len(), other),
        (20, vec![]),
        "contracts of the class of 2 alone that the plans for all three do not have"
    );
    Ok(())
}

/// The first kernel of the plans that reads a table of the states: the convolution's step.
const FIRST_OF_A_STATE: &str = "coral.h100/state_unit_init_u12288_s12";

/// Its place in `c`.
fn first_of_a_state(c: &KernelCatalogWire) -> Option<usize> {
    c.entries.iter().position(|e| e.id == FIRST_OF_A_STATE)
}

/// The contract of the entry `id` with one more table, of `bytes`, which no launch reads.
fn with_table(
    id: &str,
    role: &str,
    bytes: u64,
    need: &NeedWire<'_>,
) -> Result<BuiltWire, &'static str> {
    let c = (H100_QWEN36.catalog)();
    let entry = c
        .entries
        .iter()
        .find(|e| e.id == id)
        .ok_or("not in the catalog")?;
    let mut built = entry.build.of(need)?;
    built.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(built.buffers.len() as u64),
        role: role.into(),
        bytes: Some(bytes),
        scratch: false,
        rank: None,
        persistent: false,
    });
    Ok(built)
}

/// The convolution's step with one more table of its state, a word a row.
fn with_one_more_table(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    with_table(FIRST_OF_A_STATE, "more", 4 * need.bucket.requests, need)
}

/// The first kernel of the plans, which reads the token ids and no table.
const EMBEDDING: &str = "coral.h100/embed_gather_bf16";

/// The embedding with the table of where each request's rows start, which the attention reads after
/// the lengths.
fn with_the_starts(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    with_table(EMBEDDING, "starts", 4 * (need.bucket.requests + 1), need)
}

/// The tables of each step's block by their places, those of the states with the store's number
/// after the name.
fn tables(p: &ReadPlans) -> Vec<Vec<String>> {
    let serving = p
        .plans
        .iter()
        .filter(|b| matches!(b.role, PlanRole::Serving(_)));
    let of = |b: &ReadPlan| {
        let mut at: Vec<_> = b
            .staged
            .iter()
            .filter(|s| matches!(s.1, Home::Shared(_)))
            .collect();
        at.sort_by_key(|s| s.3);
        at.iter()
            .map(|s| {
                if let Home::Shared(name) = &s.1 {
                    name.clone()
                } else {
                    String::new()
                }
            })
            .collect()
    };
    serving.map(of).collect()
}

/// **A kernel that reads a table of the attention before any attention does changes no contract**,
/// and moves no table in the upload block.
#[test]
fn an_earlier_reader_of_the_starts_moves_no_key() -> Result<(), String> {
    let mut c = with_classes_up_to(8, (H100_QWEN36.catalog)());
    c.entries
        .iter_mut()
        .find(|e| e.id == EMBEDDING)
        .ok_or("not in the catalog")?
        .build = KernelBuild::Whole(with_the_starts);
    let (more, today) = (plans_of(PUBLISHED, &c, PAGES)?, plans(&EIGHT)?);
    assert!(more
        .plans
        .iter()
        .filter(|p| matches!(p.role, PlanRole::Serving(_)))
        .all(|p| p.kernels[0] == EMBEDDING));
    assert_eq!(tables(&more), tables(today));
    assert_eq!(contracts_run(&more)?, contracts_run(today)?);
    Ok(())
}

/// **One more table of a state changes no other contract**, not even the write into the pages,
/// which holds the distances between the tables that it reads in the upload block: the tables of
/// the pages stand together before those of the states.
#[test]
fn one_more_table_of_a_state_moves_no_key() -> Result<(), String> {
    let mut c = with_classes_up_to(8, (H100_QWEN36.catalog)());
    let at = first_of_a_state(&c).ok_or("not in the catalog")?;
    c.entries[at].build = KernelBuild::Whole(with_one_more_table);
    let (more, today) = (plans_of(PUBLISHED, &c, PAGES)?, plans(&EIGHT)?);
    // The word `filled` is of the experts without an order, which 2 and 4 rows take.
    let pages = ["slots", "filled", "lens", "starts", "pick_rows"];
    let filled = |t: &[String]| t.iter().any(|name| name == "filled");
    let (was, now) = (tables(today), tables(&more));
    assert_eq!((was.len(), now.len()), (3, 3));
    assert_eq!(was.iter().filter(|t| filled(t)).count(), 2);
    for (was, now) in was.into_iter().zip(now) {
        let pages: Vec<_> = pages
            .into_iter()
            .filter(|name| *name != "filled" || filled(&was))
            .collect();
        let (first, recurrent_states) = was.split_at(pages.len());
        assert_eq!(first, pages);
        assert!(
            !recurrent_states.is_empty()
                && recurrent_states.iter().all(|name| name.ends_with(".1")),
            "{recurrent_states:?}"
        );
        assert_eq!(now, [was, vec!["more.1".to_string()]].concat());
    }
    let (more, today) = (contracts_run(&more)?, contracts_run(today)?);
    assert_eq!(
        today
            .values()
            .filter(|(_, e)| e.contains("kv_write"))
            .count(),
        3
    );
    let moved: Vec<_> = today
        .iter()
        .filter(|(k, at)| more.get(*k) != Some(at))
        .map(|(_, at)| at)
        .collect();
    assert_eq!((more.len(), moved), (60, vec![]));
    Ok(())
}

/// With each contract declared the deployment of the class of 2 is certified; with none declared it
/// is refused for that alone.
#[test]
fn the_class_of_two_is_certified_on_made_up_kernels() -> Result<(), String> {
    let d = plans(&TWO)?.deployment.clone();
    let model = read::model(&Qwen36, config(PUBLISHED)?)?;
    {
        let why = made_up::refusal_without_origins::<LmLibrary<made_up::Kernels>>(&model, &d);
        let cause = no_origin();
        assert!(
            matches!(why, Some(Refusal::Failed { rule: Rule::KernelDeclared, cause: c, .. }) if c == cause),
            "{why:?}"
        );
    }
    assert_eq!(
        made_up::refusal::<LmLibrary<made_up::Kernels>>(&model, &d)?,
        None
    );
    Ok(())
}

/// The card holds the plans up to the last page that its bytes allow, and one page more is refused.
/// A page is one of each of the ten attention layers, and nothing else.
#[test]
fn the_plans_fit_the_card() -> Result<(), String> {
    let at = constants();
    for of in [&TWO, &EIGHT] {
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
        let why = bytes(most + 1).err().ok_or("one page more is taken too")?;
        assert!(
            why.contains(&format!("need {} bytes", without + (most + 1) * page)),
            "{why}"
        );
    }
    Ok(())
}

/// Planted: without any one of their entries the plans are not built, and the refusal names the
/// operation that nothing covers. The 20 entries of the class of 2 are left out of its own plans,
/// the two that only 4 or 8 requests use out of the plans for all three classes. The folded experts
/// alone have a stand-in: without them a class computes the experts and the shared expert apart.
#[test]
fn an_entry_left_out_is_refused_by_what_it_covers() -> Result<(), String> {
    let used = |of| -> Result<BTreeSet<&String>, String> {
        Ok(plans(of)?.plans.iter().flat_map(|p| &p.kernels).collect())
    };
    let (two, all) = (used(&TWO)?, used(&EIGHT)?);
    assert_eq!((two.len(), all.len()), (20, 22));
    assert!(two.is_subset(&all));
    let mut apart = Vec::new();
    for id in all {
        let mut c = with_classes_up_to(
            if two.contains(id) { 2 } else { 8 },
            (H100_QWEN36.catalog)(),
        );
        assert_eq!(c.entries.iter().filter(|e| e.id == *id).count(), 1, "{id}");
        let gone = c
            .entries
            .iter()
            .position(|e| e.id == *id)
            .ok_or("an entry that is not in the catalog")?;
        let gone = c.entries.remove(gone);
        let without = plans_of(PUBLISHED, &c, PAGES);
        if folded::is_fold(id) {
            apart.push(folded::folds(&without?));
            continue;
        }
        let op = &gone.covers.ops[0].op;
        let why = without.err().ok_or_else(|| format!("built without {id}"))?;
        assert!(
            why.contains("Uncovered(") && why.contains(&format!("op: {op:?},")),
            "{id}: {why}"
        );
    }
    assert_eq!(apart, [vec![0], vec![40, 0, 40], vec![40, 40, 0]]);
    Ok(())
}
