//! **The tiny Gemma 3 with its keys in one store of pages and its values in another**, so that one
//! kernel, attention, reads two stores: its plans through the plan verifier, and its tokens from
//! the engine's own session on the CPU backend ([`crate::cpu_session`]). They are those that the
//! published code says.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_session::{with_session, Live, Small, Store, REQUEST_SLOTS};
use coral_cpu_kernels::apart_catalog;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_planner_lm::plan::frame::Home;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::{KernelBuild, BuiltWire, KernelCatalogWire, NeedWire};
use coral_test_plans::authors::gemma3::weights;
use coral_test_plans::made_up::Kernels;
use coral_test_plans::authors::published::gemma3;
use coral_test_plans::gemma3::{apart_model, build_apart_stores, PAGES, PAGE_ROWS, TABLE};
use coral_test_plans::read::ReadPlans;

/// Pages of store 1, fewer than store 0 has: so a page number of the one is not that of the other.
const FEW: u64 = 29;
/// Those of the three stores; the last is the window's.
const POOLS: [u64; 3] = [PAGES, FEW, 24];
const ATTENTION: &str = "coral.cpu/apart-attention-scaled-f32";

/// What makes a kernel's contract for a need.
type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;

/// What the CPU's attention over two stores says of `need`.
fn attention(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    (apart_catalog()
        .by_id(ATTENTION)
        .ok_or("no such kernel")?
        .build)
        .of(need)
}

/// The attention of every layer that sees each place by `build`.
fn by(build: Build) -> impl Fn(&mut KernelCatalogWire) {
    move |c| {
        c.entries
            .iter_mut()
            .filter(|e| e.id == ATTENTION)
            .for_each(|e| e.build = KernelBuild::Whole(build))
    }
}

/// Gives `run` a session over plans whose attention is `build`'s and whose keys lie in store
/// `keys`.
fn session(keys: u64, build: Build, run: impl FnOnce(Live<'_, LmLibrary<Kernels>, LmRule>)) {
    let stored = weights().expect("weights");
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let plans = build_apart_stores(keys, POOLS, by(build)).expect("plans");
    let small = apart_model(keys).expect("a model");
    let model = model_of(small.reference.data);
    let stores = plans.built.stores.iter().map(|s| Store {
        table: s.table.clone(),
        regions: (0..)
            .zip(&small.regions)
            .filter(|(_, r)| r.store == s.store)
            .map(|(at, _)| at)
            .collect(),
        pages: s.units,
        size: TABLE,
        back: s.back.map(|n| n as u32),
        told: true,
    });
    let stores = stores.collect();
    let small = Small {
        plans,
        model,
        weights: &numbers,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores,
        request_slots: REQUEST_SLOTS,
    };
    with_session::<LmLibrary<Kernels>, LmRule, _, _>(small, run);
}

/// The tokens of every published prompt alone, by 8 and by 3 tokens a record, beside the published
/// ones.
fn alone(keys: u64, build: Build) -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut all = vec![];
    for n in [8, 3] {
        session(keys, build, |mut live| {
            for at in gemma3().expect("the published answers") {
                let mut one = [live.admit(&at.prompt, at.tokens.len() as u32)];
                live.whole(&mut one, n)
                    .unwrap_or_else(|e| panic!("{n} a record: {e}"));
                all.push((one[0].heard().0, at.tokens.clone()));
            }
            live.close();
        });
    }
    all
}

fn plans(keys: u64) -> ReadPlans {
    build_apart_stores(keys, POOLS, |_| ()).expect("plans")
}

/// **Each store has one table, whichever kernel names it**: the values' store's is `table` for the
/// kernel that keeps the values and `table_2` for attention, and the two are one buffer. Its
/// lengths and starts are that store's own too. Store 0 has the names that a model with one store
/// has, whichever of the two attention names first.
#[test]
fn the_tables_of_the_second_store_are_those_of_its_own_kernels() {
    (0..2).for_each(tables_of);
}

fn tables_of(keys: u64) {
    let plans = plans(keys);
    let of = |s: &coral_plan_schema::planned::PagedStore| (s.store, s.table.clone(), s.units);
    let want = [
        (0, "table".to_string(), PAGES),
        (1, "table.1".to_string(), FEW),
        (2, "table.2".to_string(), POOLS[2]),
    ];
    let mut stores: Vec<_> = plans.built.stores.iter().map(of).collect();
    stores.sort();
    assert_eq!(stores, want);
    for (p, out) in plans
        .built
        .deployment
        .plans
        .iter()
        .zip(&plans.plans)
        .filter(|(_, o)| !o.kernels.is_empty())
    {
        let shared: Vec<&String> = out
            .homes
            .iter()
            .filter_map(|(_, h, _)| {
                if let Home::Shared(name) = h {
                    Some(name)
                } else {
                    None
                }
            })
            .collect();
        for name in ["table", "lens", "starts", "slots"] {
            for role in [name.to_string(), format!("{name}.1")] {
                assert_eq!(
                    shared.iter().filter(|s| ***s == role).count(),
                    1,
                    "{role} in {shared:?}"
                );
            }
        }
        assert!(
            !shared.iter().any(|s| s.contains("_2") || s.ends_with(".0")),
            "{shared:?}"
        );
        // The regions of store 1 count their pages by its own parameter.
        assert_eq!(p.frame.params[5], (FEW as i64, FEW as i64));
        assert!(p
            .captured
            .as_ref()
            .is_some_and(|c| c.contains(&ParamIxWire(5))));
    }
}

#[test]
fn verify_plan_accepts_a_kernel_of_two_stores() {
    for keys in [0, 1] {
        let plans = plans(keys);
        let model = model_of(apart_model(keys).expect("model").reference.data);
        let refusal = verify_plan::<LmLibrary>(&model, &plans.deployment).err();
        assert_eq!(refusal, None, "the keys in store {keys}");
    }
}

/// **A session over these plans says the published tokens**, whichever store has the keys.
#[test]
fn attention_over_two_stores_says_the_published_tokens() {
    for keys in [0, 1] {
        let said = alone(keys, attention);
        assert!(said.len() >= 8, "{} prompts", said.len());
        for (heard, want) in said {
            assert_eq!(heard, want, "the keys in store {keys}");
        }
    }
}

/// Why the plan verifier refuses the plans whose attention is `build`'s: its rule and its words.
fn refused(build: Build) -> Option<(Rule, &'static str)> {
    let plans = build_apart_stores(0, POOLS, by(build)).expect("plans");
    match verify_plan::<LmLibrary>(
        &model_of(apart_model(0).expect("model").reference.data),
        &plans.deployment,
    )
    .err()?
    {
        Refusal::Failed { rule, cause, .. } => Some((rule, cause)),
        other => panic!("{other:?}"),
    }
}

/// Planted: the program is given the values' table for the keys too, while its contract says the
/// right one. The plan verifier asks that each table of the contract is passed to the launch.
#[test]
fn the_other_stores_table_in_the_launch_is_refused() {
    let wrong: Build = |need| {
        let mut b = attention(need)?;
        let args = &mut b.contract.events[0].launches[0].args;
        args[4] = args[16].clone();
        Ok(b)
    };
    let why = "an event touches a buffer that no launch on its device is passed";
    assert_eq!(
        (refused(attention), refused(wrong)),
        (None, Some((Rule::Contract, why)))
    );
}

/// `need`'s attention with the roles `roles` as the first store's.
fn of_the_first(need: &NeedWire<'_>, roles: &[&str]) -> Result<BuiltWire, &'static str> {
    let mut b = attention(need)?;
    for role in b
        .buffers
        .iter_mut()
        .filter(|b| roles.contains(&b.role.as_str()))
    {
        role.role.truncate(role.role.len() - 2);
    }
    Ok(b)
}

/// Planted: the contract finds the values by the keys' table.
#[test]
fn the_first_stores_table_for_the_second_is_refused() {
    let why = build_apart_stores(0, POOLS, by(|need| of_the_first(need, &["table_2"])))
        .err()
        .unwrap_or_default();
    assert!(why.starts_with("StoreTables"), "{why}");
}

/// Planted: the lengths and the starts of the first store beside the table of the second. They have
/// the same words, and still the plan verifier refuses them: the rows that this step keeps are
/// found by the lengths and starts that belong to their own store.
#[test]
fn the_first_stores_lengths_beside_the_seconds_table_are_refused() {
    let why = "a new-row piece's read, source or carried facts are not the served forms";
    assert_eq!(
        refused(|need| of_the_first(need, &["lens_2", "starts_2"])),
        Some((Rule::ReachingDefs, why))
    );
}
