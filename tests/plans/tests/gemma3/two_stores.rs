//! The tiny Gemma 3 with its windowed layers in a store of pages of their own: each store has a
//! block table, its update plans and a number of pages, and no kernel is told that there are two.
//! The kernels of the store with a sliding window name the pages that left.
use coral_cpu_kernels::sliding_window_catalog;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{run_lengths, PlanRole, PARAMS};
use coral_plan_schema::planned::PagedStore;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_plan_units::one_output::OUT_OFFSET;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::{KernelBuild, BuiltWire, KernelCatalogWire, NeedWire};
use coral_test_plans::authors::gemma3::model;
use coral_test_plans::gemma3::{build_paged_with, WINDOW_PAGES, CLASSES, PAGES, TABLE, WHOLE, WINDOW};
use coral_test_plans::read::ReadPlans;

/// The parameter that counts the pages of the sliding-window store: the first one behind those that
/// every plan has.
const FURTHER: u64 = PARAMS.len() as u64;
const ATTENTION: &str = "coral.cpu/paged-attention-scaled-f32";
const WINDOWED: &str = "coral.cpu/slid-attention-scaled-f32";
const KEEP: &str = "coral.cpu/keep-slid-f32";
/// What makes a kernel's contract for a need.
type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;

fn two(pages: [u64; 2]) -> ReadPlans {
    build_paged_with(pages, |_| ()).expect("plans")
}

fn refusal(d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<LmLibrary>(&model_of(model().expect("model").data), d).err()
}

/// `d` is refused for `why` under `rule`.
fn refused(d: &DeploymentData, rule: Rule, why: &str) {
    match refusal(d) {
        Some(Refusal::Failed { rule: r, cause, .. }) => assert_eq!((r, cause), (rule, why)),
        other => panic!("{other:?}"),
    }
}

/// Each store has its own table, number of pages and update plans. The first layer has a window, so
/// its store's table is the first that the entry facts name.
#[test]
fn each_store_has_a_table_and_a_size() {
    for few in [WINDOW_PAGES, PAGES] {
        let plans = two([PAGES, few]);
        let of = |store, table: &str, units, back| PagedStore {
            store,
            table: table.to_string(),
            table_bytes: (TABLE.0 * TABLE.1 * 4) as u64,
            units,
            reserved_pages: 0,
            parts: 1,
            cells: 4,
            unit_bytes: 2 * 4 * 2 * 16 * 4,
            back,
            pass_rows: false,
        };
        assert_eq!(
            plans.built.stores,
            [
                of(WINDOW, "table.1", few, Some(3)),
                of(WHOLE, "table", PAGES, None)
            ]
        );
        for (p, out) in plans.built.deployment.plans.iter().zip(&plans.plans) {
            let one = |n: u64| (n as i64, n as i64);
            assert_eq!(
                (p.frame.params[0], p.frame.params[5]),
                (one(PAGES), one(few)),
                "{:?}",
                out.role
            );
            assert_eq!(p.frame.params.len(), 6);
            // Layers 0 and 2 have the window. A region is as long as its own store's pages.
            let counts: Vec<_> = p.frame.allocs[..4]
                .iter()
                .map(|a| a.tiles[0].terms.clone())
                .collect();
            let by = |n: u64| vec![(512, coral_plan_schema::data::VarWire::Param(ParamIxWire(n)))];
            assert_eq!(
                counts,
                [by(FURTHER), by(0), by(FURTHER), by(0)],
                "{:?}",
                out.role
            );
            let step = matches!(out.role, PlanRole::Serving(_));
            assert_eq!(
                p.captured,
                step.then(|| vec![ParamIxWire(0), ParamIxWire(FURTHER)])
            );
        }
        let table = |r: &PlanRole| {
            if let PlanRole::Update { table, rows } = r {
                Some((table.clone(), *rows))
            } else {
                None
            }
        };
        let updates: Vec<_> = plans.plans.iter().filter_map(|p| table(&p.role)).collect();
        let want = ["table", "table.1"].map(|t| {
            run_lengths(TABLE.0 as u64)
                .into_iter()
                .map(move |n| (t.to_string(), n))
        });
        assert_eq!(updates, want.into_iter().flatten().collect::<Vec<_>>());
        // Both tables are the same two buffers in every plan.
        for name in ["table", "table.1"] {
            let home = Home::Shared(name.to_string());
            let at = |p: usize| {
                plans.plans[p]
                    .homes
                    .iter()
                    .find(|(_, h, _)| *h == home)
                    .map(|(_, _, b)| *b)
            };
            assert!(
                at(0).is_some() && (0..plans.plans.len()).all(|p| at(p) == at(0)),
                "{name}"
            );
        }
    }
}

/// The builder says the store of each cache as the plan verifier lists them: the keys and the
/// values of each layer.
#[test]
fn the_caches_have_their_stores() {
    let plans = two([PAGES, WINDOW_PAGES]);
    let homes = &plans.plans[0].homes;
    let store_at = |buffer: u64| match homes.iter().find(|(_, _, b)| b.0 == buffer) {
        // Layers 0 and 2 have the window, and that store is listed first.
        Some((_, Home::Pool(region), _)) => region % 2,
        other => panic!("{other:?}"),
    };
    let caches = caches_of(&plans.deployment, &mut 0).expect("the caches");
    assert_eq!(caches.len(), 8);
    assert_eq!(
        plans.built.store_of,
        caches
            .iter()
            .map(|c| store_at(c.layout.pool.0))
            .collect::<Vec<_>>()
    );
}

/// With kernels that name the pages which left behind the window, and updates that pass the facts
/// of the table that they do not write on, the plan verifier takes these plans, whether the stores
/// have as many pages or not.
#[test]
fn verify_plan_accepts_two_stores() {
    for few in [WINDOW_PAGES, PAGES] {
        let plans = two([PAGES, few]);
        assert_eq!(refusal(&plans.deployment), None);
        assert!(plans.plans.len() > CLASSES.len());
    }
}

/// What the CPU's kernel `id` says of `need`.
fn of_cpu(id: &str, need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let kernel = sliding_window_catalog()
        .entries
        .into_iter()
        .find(|e| e.id == id)
        .ok_or("no such kernel")?;
    kernel.build.of(need)
}

fn with(id: &'static str, build: Build) -> impl Fn(&mut KernelCatalogWire) {
    move |c| {
        c.entries
            .iter_mut()
            .filter(|e| e.id == id)
            .for_each(|e| e.build = KernelBuild::Whole(build))
    }
}

/// Attention of every layer that sees each place, by the other store's table.
fn others_table(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut built = of_cpu(ATTENTION, need)?;
    built
        .buffers
        .iter_mut()
        .filter(|b| b.role == "table")
        .for_each(|b| b.role = "table.1".to_string());
    Ok(built)
}

/// The same in the second of those layers alone.
fn others_table_in_one_layer(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    match need.state_layout {
        Some(s) if s.layer == 1 => others_table(need),
        _ => of_cpu(ATTENTION, need),
    }
}

/// Planted: two stores that share a table, and one layer that reads the other store's table. Both
/// are refused by the store that is found by two tables or by a table that is another's, and with
/// as many pages in each store too, where no size tells them apart.
#[test]
fn a_table_of_another_store_is_refused() {
    for few in [WINDOW_PAGES, PAGES] {
        for wrong in [others_table, others_table_in_one_layer] {
            let why = build_paged_with([PAGES, few], with(ATTENTION, wrong))
                .err()
                .unwrap_or_default();
            assert_eq!(
                why, r#"StoreTables { store: 0, table: "table.1" }"#,
                "{few} pages"
            );
        }
    }
}

/// A table of its own in the plan of one row alone.
fn another_table_in_one_plan(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut built = of_cpu(ATTENTION, need)?;
    let role = built
        .buffers
        .iter_mut()
        .filter(|b| b.role == "table" && need.bucket.tokens == 1);
    role.for_each(|b| b.role = "table.2".to_string());
    Ok(built)
}

/// Planted: the plan of one row finds the pages of a store by another table than the other plans
/// do.
#[test]
fn a_plan_with_a_table_of_its_own_is_refused() {
    let why = build_paged_with(
        [PAGES, WINDOW_PAGES],
        with(ATTENTION, another_table_in_one_plan),
    )
    .err()
    .unwrap_or_default();
    assert_eq!(why, "StoreLists { plan: 1 }");
}

/// The windowed layers' attention by a table that the host writes for each record, as the lengths
/// are.
fn read_by_the_records_table(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut built = of_cpu(WINDOWED, need)?;
    built.buffers.iter_mut().for_each(|b| b.persistent = false);
    Ok(built)
}

/// The write of the same layers, which has to say the same of the table.
fn kept_by_the_records_table(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut built = of_cpu(KEEP, need)?;
    let windowed = need.state_layout.is_some_and(|s| s.store == WINDOW);
    built
        .buffers
        .iter_mut()
        .filter(|_| windowed)
        .for_each(|b| b.persistent = false);
    Ok(built)
}

/// Planted: a store whose pages no table that outlives a record finds. It is refused by its number,
/// and does not fall out of the list.
#[test]
fn a_store_without_a_table_is_refused() {
    let change = |c: &mut KernelCatalogWire| {
        with(WINDOWED, read_by_the_records_table)(c);
        with(KEEP, kept_by_the_records_table)(c);
    };
    let why = build_paged_with([PAGES, WINDOW_PAGES], change)
        .err()
        .unwrap_or_default();
    assert_eq!(why, "StoreWithoutTable { store: 1 }");
}

/// `need` with the parameter of the store that it is not about.
fn with_other_page_count<'a>(need: &NeedWire<'a>) -> NeedWire<'a> {
    let mut need = need.clone();
    let own = need.state_layout.is_some_and(|s| s.store == WINDOW);
    let other = ParamIxWire(if own { 0 } else { FURTHER });
    need.params
        .iter_mut()
        .filter(|(role, _)| role == "pages")
        .for_each(|(_, p)| *p = other);
    need
}

/// Planted: a kernel that counts its pages by the other store's parameter, the attention of either
/// store and the write of both. The builder refuses it whether the other store has more pages,
/// fewer or as many: with fewer or as many the plan verifier would take the plan.
#[test]
fn a_kernel_that_is_told_the_other_stores_pages_is_refused() {
    let kernels: [(&'static str, Build, u64); 3] = [
        (WINDOWED, |n| of_cpu(WINDOWED, &with_other_page_count(n)), 0),
        (
            ATTENTION,
            |n| of_cpu(ATTENTION, &with_other_page_count(n)),
            FURTHER,
        ),
        // The first layer has a window.
        (KEEP, |n| of_cpu(KEEP, &with_other_page_count(n)), 0),
    ];
    for few in [WINDOW_PAGES, PAGES] {
        for (id, wrong, param) in kernels {
            let why = build_paged_with([PAGES, few], with(id, wrong))
                .err()
                .unwrap_or_default();
            assert_eq!(
                why,
                format!("OtherPages {{ entry: {id:?}, param: {param} }}"),
                "{few} pages"
            );
        }
    }
}

/// The builder gives each store the size that it is told. Planted: the sizes of a region of each
/// store exchanged in the plans' frames, so that each is counted by the other's parameter; the plan
/// verifier refuses it.
#[test]
fn a_size_given_to_the_other_store_is_seen() {
    let right = two([PAGES, WINDOW_PAGES]);
    let exchanged = two([WINDOW_PAGES, PAGES]);
    let units = |p: &ReadPlans| {
        p.built
            .stores
            .iter()
            .map(|s| (s.store, s.units))
            .collect::<Vec<_>>()
    };
    assert_eq!(units(&right), [(WINDOW, WINDOW_PAGES), (WHOLE, PAGES)]);
    assert_eq!(units(&exchanged), [(WINDOW, PAGES), (WHOLE, WINDOW_PAGES)]);
    // The regions of one store counted by the other's parameter: its tables may name a page after
    // its end.
    let mut wrong = right.deployment.clone();
    for p in &mut wrong.plans {
        let first = p.frame.allocs[0].tiles[0].clone();
        p.frame.allocs[0].tiles[0] = std::mem::replace(&mut p.frame.allocs[1].tiles[0], first);
    }
    refused(&wrong, Rule::Bindings, OUT_OFFSET);
}
