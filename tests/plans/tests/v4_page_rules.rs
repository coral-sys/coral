//! **Each fact on a table of pages is settled by a rule of the engine**, for DeepSeek-V4's target
//! on the mesh at both step sizes, one layer of each kind, as a start builds its plans and takes
//! them (`support/opens.rs`), and for the other targets on TPU chips, whose facts have the same
//! forms. No program runs. What the rules are is said in `support/page_rules.rs`.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "this test asks for the targets on a TPU")]
mod as_started;
#[path = "support/opens.rs"]
mod opens;
#[path = "support/page_rules.rs"]
mod page_rules;
#[path = "support/v4_eight_stand_ins.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod v4_eight_stand_ins;
#[path = "support/v4_mesh_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod v4_mesh_plans;
#[path = "support/written.rs"]
mod written;

use coral_cli::DEEPSEEK4_ON_TPU;
use coral_decode_rules::token::sample_one::SampleOne;
use coral_plan_ir::data::AssertData;
use coral_plan_ir::plugin::codec::CodecList;
use coral_planner_lm::plan::PlanRole;
use coral_rewrite_deepseek4::lists::{V4MeshHeld, V4MeshOperators};
use coral_runtime_execution::session::opened::load_ints::check_load_ints;
use coral_runtime_runner::loader::entry::ArrayLayout;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_test_plans::libraries::{LmCodecs, LmLibrary, V4Codecs};
use coral_test_plans::read::ReadPlans;
use page_rules::{change, rules, tables, writers_of, Rule, Settled, Unsettled};
use std::collections::BTreeMap;
use v4_eight_stand_ins::V4MeshLibrary;
use v4_mesh_plans::{built, model, Of};

/// The token rule of V4's root on the mesh.
type TokenRule = SampleOne<V4MeshOperators, V4MeshHeld>;

/// The facts of every serving plan of `p`, by the rows of its steps.
///
/// # Errors
/// What refuses a plan when it is opened.
fn asked<L: SessionLibrary, C: CodecList>(
    name: &str,
    p: &ReadPlans,
) -> Result<Vec<(u64, Vec<Settled>)>, String> {
    let mut all = vec![];
    for (q, o) in p.plans.iter().enumerate() {
        let PlanRole::Serving(c) = &o.role else {
            continue;
        };
        let of = rules::<L, C>(p, q).map_err(|e| format!("{name}, plan {q}: {e}"))?;
        let mut by: BTreeMap<(usize, String), usize> = BTreeMap::new();
        for (store, _, rule) in &of {
            *by.entry((*store, format!("{rule:?}"))).or_default() += 1;
        }
        println!("RULES {name}, {} rows: {} facts", c.tokens, of.len());
        for ((store, rule), many) in by {
            println!(
                "RULE {name}, {} rows, store {store}: {rule}: {many}",
                c.tokens
            );
        }
        all.push((c.tokens, of));
    }
    Ok(all)
}

/// The start's refusals of the plans `p`, and of what the load states of the zeros that it leaves
/// in the tables.
fn refused(p: &ReadPlans) -> Vec<String> {
    let d = &p.deployment;
    let said = opens::refusals::<V4MeshLibrary, TokenRule, _>(p, d);
    let load = |o: &PlanRole| matches!(o, PlanRole::Load);
    let q = p
        .plans
        .iter()
        .position(|o| load(&o.role))
        .expect("the load");
    // The buffers that get a weight's bytes: what the load's facts of the files are about.
    let of = |(i, a): (usize, &AssertData)| {
        let AssertData::Stores { view, .. } = a else {
            panic!("a fact of the load that is of no weight")
        };
        let layout = ArrayLayout {
            buffer: view.cells[0].buffer.0,
            width: 1,
            count: 1,
            codec: 0,
            key: (0, 0),
            scales: None,
        };
        (i, layout)
    };
    let weights: Vec<_> = d.plans[q].entry.iter().enumerate().map(of).collect();
    let zeros = check_load_ints(d, q, &weights).err();
    let zeros = zeros.map(|why| format!("the load's zeros: {why:?}"));
    let said = said.unwrap_or_else(|e| vec![e]);
    said.into_iter().chain(zeros).collect()
}

/// The five facts that a store's table has, each with its rule.
const OF_A_STORE: [Rule; 5] = [
    Rule::WritesApart,
    Rule::PlaceOfRow { most: false },
    Rule::PlaceOfRow { most: true },
    Rule::PageOfStore,
    Rule::PageOfStore,
];

/// The steps of V4's plans `p`, which a start takes, each with its 15 facts: five in each of the
/// three stores, and a rule for each.
fn settled(name: &str, p: &ReadPlans) -> Vec<(u64, Vec<Settled>)> {
    assert_eq!(refused(p), Vec::<String>::new());
    let steps = asked::<V4MeshLibrary, V4Codecs>(name, p);
    let steps = steps.unwrap_or_else(|e| panic!("{e}"));
    let rows: Vec<u64> = steps.iter().map(|(rows, _)| *rows).collect();
    assert_eq!(rows, [32, 1_024]);
    for (rows, facts) in &steps {
        for store in 0..3 {
            let of = facts.iter().filter(|(e, ..)| *e == store);
            let mut by: Vec<_> = of.map(|(.., rule)| rule.clone().expect("a rule")).collect();
            by.sort();
            let mut wanted = OF_A_STORE;
            wanted.sort();
            assert_eq!(by, wanted, "{rows} rows, store {store}");
        }
        assert_eq!(facts.len(), 15, "{rows} rows");
    }
    steps
}

/// The plans of V4's target, with all layers or with one of each kind.
fn v4(whole: bool, merged: bool) -> ReadPlans {
    ReadPlans::from(built(&model(whole), Of { whole, merged }))
}

/// Adds `by` to the number that a fact says is 0 or more.
fn one_more(by: i64) -> impl Fn(&mut AssertData) {
    move |f| {
        let AssertData::AllHold { conclusion, .. } = f else {
            panic!("a fact of one number")
        };
        conclusion.linear.constant += by;
    }
}

/// **The start takes V4's plans, and a rule of it settles all 15 facts of each step.**
#[test]
fn a_rule_settles_each_fact_of_v4s_step_as_one_program() {
    settled("V4 as one program", &v4(false, true));
}

/// The same of all 43 layers.
#[test]
#[ignore = "all 43 layers: minutes; coral-main-daily"]
fn a_rule_settles_each_fact_of_all_layers() {
    settled("V4, 43 layers", &v4(true, true));
}

/// The same with a unit an operator.
#[test]
fn a_rule_settles_each_fact_of_v4s_step_in_units() {
    settled("V4 in units", &v4(false, false));
}

/// **A fact that no rule takes stops the start, by name.** Planted in all places alike, so that the
/// launches still have what they ask: a place for a new row that may be one further on, a fact that
/// is weaker and true, but of no form that the engine knows. And in the plans that write a table
/// alone: a bound that a page of the store breaks, and one that is another than the step asks for.
#[test]
fn a_fact_that_no_rule_takes_stops_the_start() {
    let mut p = v4(false, true);
    let steps = settled("V4, before the faults", &p);
    let serving = |o: &PlanRole| matches!(o, PlanRole::Serving(_));
    let q = p
        .plans
        .iter()
        .position(|o| serving(&o.role))
        .expect("a step");
    let tables = tables::<V4MeshLibrary, V4Codecs>(&p, q).expect("the tables");
    println!("TABLES {tables:?}, in the builder's order {:?}", {
        let of = p.built.stores.iter().map(|s| (s.table.clone(), s.units));
        of.collect::<Vec<_>>()
    });
    let facts = |store: usize, rule: Rule| {
        let of = steps[0]
            .1
            .iter()
            .filter(move |(e, _, r)| *e == store && *r == Ok(rule));
        of.map(|(_, fact, _)| fact.clone()).collect::<Vec<_>>()
    };

    let [place] = &facts(0, Rule::PlaceOfRow { most: true })[..] else {
        panic!("one fact")
    };
    let n = change(&mut p.deployment, place, None, &one_more(1));
    let why = asked::<V4MeshLibrary, V4Codecs>("a place of a row", &p).err();
    let said = refused(&p);
    println!("PLANTED the place of a row, in {n} places: {why:?}; the start: {said:?}");
    let named = |why: &String| why.contains("UploadFact");
    assert!(n > 1 && why.as_ref().is_some_and(named) && said.iter().any(named));

    // In the serving plans too it would stop the start before the update of this table is read.
    for bound in facts(1, Rule::PageOfStore) {
        let mut p = v4(false, true);
        let writers = writers_of(&p, &tables[1]);
        let n = change(&mut p.deployment, &bound, Some(&writers), &one_more(-1));
        let said = refused(&p);
        let of = &tables[1];
        println!(
            "PLANTED a bound that a page breaks, in {n} places of the writers of {of}: {said:?}"
        );
        let named = |why: &String| why.contains(&format!("block table {of}: States"));
        assert!(n > 0 && said.iter().any(named), "{said:?}");
    }

    let mut p = v4(false, true);
    let writers = writers_of(&p, &tables[2]);
    let bound = &facts(2, Rule::PageOfStore)[0];
    let n = change(&mut p.deployment, bound, Some(&writers), &one_more(1));
    let steps = asked::<V4MeshLibrary, V4Codecs>("a bound in the writers", &p).expect("opens");
    let without = |facts: &[Settled]| -> Vec<(usize, Unsettled)> {
        let of = facts
            .iter()
            .filter_map(|(e, _, r)| Some((*e, r.clone().err()?)));
        of.collect()
    };
    let said: Vec<_> = steps.iter().map(|(_, facts)| without(facts)).collect();
    println!("PLANTED a bound in {n} places of the writers alone: {said:?}");
    let last = *writers.last().expect("a writer");
    assert!(n > 0);
    assert_eq!(
        said,
        [(); 2].map(|()| vec![(2, Unsettled::NotKeptBy(last))])
    );
}

/// **The other TPU targets have the same rules**, five facts a store. DeepSeek-V4's own are asked
/// above, by its library.
#[test]
fn the_same_rules_settle_the_other_targets() -> Result<(), String> {
    let mut targets = 0;
    for (target, text) in as_started::TARGETS {
        if !target.name.starts_with("tpu") || target.name == DEEPSEEK4_ON_TPU.name {
            continue;
        }
        let p = ReadPlans::from(as_started::started(target, text)?.plans);
        for (rows, facts) in asked::<LmLibrary, LmCodecs>(target.name, &p)? {
            let without = facts.iter().filter(|(.., r)| r.is_err()).count();
            assert_eq!(without, 0, "{}, {rows} rows", target.name);
            assert!(!facts.is_empty() && facts.len() % OF_A_STORE.len() == 0);
        }
        targets += 1;
    }
    assert!(targets >= 4, "{targets} targets");
    Ok(())
}
