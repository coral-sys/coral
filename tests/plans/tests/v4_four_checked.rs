//! **What DeepSeek-V4's plans for four H100s are made of**, on a CPU and without a file: the plans
//! that the target `h100-deepseek4` builds, from its own contracts, by its own lines and with the
//! pages that its start gives each store, of one layer of each kind that the published model has.
//! What verified startup says of them is asked in `written_v4`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

#[path = "support/planner_of.rs"]
mod planner_of;

use planner_of::planner_of;
use coral_server_scheduling_policy::{WindowPoolSizing, Window};
use coral_runtime_table_checks::staged_facts::record_exits::{check_placed_plain, batch_token_group_x};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_deepseek4_h100_kernels::mixing::SHARED_FROM;
use coral_model_deepseek4::cards::drafters_start;
use coral_test_plans::listed::lists_of;
use coral_test_plans::libraries::V4Library;
use coral_model_deepseek4::config::WindowReads;
use coral_model_deepseek4::DeepSeek4;
use coral_planner_lm::plan::frame::Home;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::visit::view_cells;
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use coral_plan_ir::data::{AffineData, AssertData, ContractData, DeploymentData, UnitData, VarData};
use coral_plan_ir::ids::{BufferIx, ContractIx, UnitIx};
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_plan_analysis::reach_sound::check_reaching_src;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_ir::each_part::Sequential;
use coral_plan_dataflow::nodes_order::check_nodes_ordered;
use coral_plan_dataflow::values_src::check_value_sources;
use coral_plan_units::key_forms::PORT_KEY;
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::data::{
    ArgWire, AssertWire, ContractWire, EventWire, LaunchWire, LinearWire, NodeWire, PlanWire,
    SrcWire, UnitWire, VarWire, ViewWire,
};
use coral_kernel_h100::catalog::by_vocab::vocab_129280::{by_contract, without_an_index, ONE_PRODUCT};
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, ParamIxWire, StreamIxWire, UnitIxWire};
use coral_plan_schema::pieces::pieces;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_server_startup::Application;
use coral_deepseek4_h100::{
    BLOCK, CLASSES, GPUS, H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS, LONGEST, PAGE_ROWS,
};
use coral_test_plans::config;
use coral_test_plans::h100::placement;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::v4_slice::one_of_each_kind;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

/// The steps that the stores behind the window keep.
const BACK: u32 = 128;

/// The pages of such a store, as the target's start counts them: those of each of the 32 request
/// slots, and once those of the most prompt words that a step has.
fn window_pages() -> u64 {
    let steps = CLASSES.iter().map(|c| c.tokens).max().expect("a class") as u32;
    let load = WindowPoolSizing {
        request_slots: 32,
        places: LONGEST as u32,
        ahead: 1,
        batches: 1,
        steps,
        kept: 0,
    };
    Window::sized(BACK, PAGE_ROWS as u32, load).pages.into()
}

/// Texts whose closed blocks of 4 words are no more than attention takes, so that it reads every
/// entry.
const SHORT: u64 = 2_048;

/// The layers of the cut that has one of each kind ([`one_of_each_kind`]).
const KINDS: usize = 8;

/// The configuration of one layer of each kind.
fn cut() -> ConfigReader {
    config(&one_of_each_kind().expect("the cut")).expect("JSON")
}

/// The plans that `target` makes for one layer of each kind on its four cards, with the model that
/// `of` reads and the stores of pages, for its steps of up to `rows` rows.
fn plans_with(target: &Application, rows: u64, of: &dyn Fn(ConfigReader) -> TokenModel) -> Plans {
    // As the start gives it to the plan builder.
    let m = of(cut());
    let most = target.config.world.max_pages.unwrap_or(0) * GPUS as u64;
    let one = placement(most);
    let mut pages = vec![window_pages(); m.stores.len()];
    pages[0] = most;
    let devices = (one.devices[0]..).take(GPUS).collect();
    let at = Placement {
        devices,
        rows_per_page: PAGE_ROWS,
        pages,
        ..one
    };
    let mut catalog = (target.catalog)();
    catalog
        .batch_buckets
        .iter_mut()
        .for_each(|c| c.buckets.retain(|c| c.tokens <= rows));
    planner_of(target).expect("a served target")(cut(), &m, &catalog, &at)
        .expect("the plan builder")
}

/// The same, of the target's own model. Built once and shared by the tests of this program: nearly
/// each asks these plans, and one build takes seconds.
fn read_by(target: &Application) -> &'static ReadPlans {
    static WITHOUT_DRAFTS: OnceLock<ReadPlans> = OnceLock::new();
    static WITH_DRAFTS: OnceLock<ReadPlans> = OnceLock::new();
    let of = if target.name == H100_DEEPSEEK4_DRAFTS.name {
        &WITH_DRAFTS
    } else {
        assert_eq!(target.name, H100_DEEPSEEK4.name);
        &WITHOUT_DRAFTS
    };
    of.get_or_init(|| {
        plans_with(target, u64::MAX, &|c| {
            target.model.read(c).expect("the model")
        })
        .into()
    })
}

/// Those plans as the builder wrote them.
fn plans_by(target: &Application) -> &'static Plans {
    &read_by(target).built
}

/// The target's kernels with those of a layer without an index in the place of the one product and
/// of the stores that read it. On four cards they stand for a whole or a part as those did.
fn without_the_index() -> KernelCatalogWire {
    let mut all = (H100_DEEPSEEK4.catalog)();
    let ids: BTreeSet<String> = by_contract(&CLASSES, BLOCK)
        .into_iter()
        .filter(|(name, _)| ONE_PRODUCT.contains(name))
        .flat_map(|(_, entries)| entries.expect("no fault"))
        .map(|e| e.id)
        .collect();
    let (of_one, mut entries): (Vec<_>, Vec<_>) =
        all.entries.into_iter().partition(|e| ids.contains(&e.id));
    assert_eq!(of_one.len(), ONE_PRODUCT.len());
    let own = without_an_index(&CLASSES).into_iter();
    entries.extend(
        own.flat_map(|(_, entries)| entries.expect("no fault"))
            .map(|mut e| {
                e.covers.parts.clone_from(&of_one[0].covers.parts);
                e
            }),
    );
    all.entries = entries;
    all
}

/// The same, of the server without guesses, for texts of up to `texts` words. Where attention reads
/// every entry, its list for a step of 4,096 rows would be 2 GiB, which no contract takes; so there
/// a step has no more rows than a text has words.
///
/// Each length is built once, as in [`read_by`].
fn read_of(texts: u64) -> &'static ReadPlans {
    static EVERY_ENTRY: OnceLock<ReadPlans> = OnceLock::new();
    static CHOSEN: OnceLock<ReadPlans> = OnceLock::new();
    let (of, rows) = match texts {
        SHORT => (&EVERY_ENTRY, SHORT),
        LONGEST => (&CHOSEN, u64::MAX),
        _ => panic!("no test asks for texts of {texts} words"),
    };
    let model = DeepSeek4 {
        longest: Some(LONGEST),
        max_request_tokens: Some(texts),
        reads: WindowReads::LastSteps,
        chips: None,
        floats: false,
    };
    // The served target has an index in each such layer. A shorter text's layer has none, and
    // products of its own.
    let target = Application {
        catalog: if texts == SHORT {
            without_the_index
        } else {
            H100_DEEPSEEK4.catalog
        },
        ..H100_DEEPSEEK4
    };
    of.get_or_init(|| plans_with(&target, rows, &|c| model.read(c).expect("the model")).into())
}

/// **Each serving plan has a form that a record of a session can run**, which verified startup asks
/// after the weights are loaded and the plan verifier does not, **and each speaks of requests of
/// `texts` words**, which the session's start asks of every store whose old pages leave: a fact
/// about kept pages that spoke of fewer would refuse every longer text. For a plan without a form,
/// the token rows that it leaves are printed, by node and place.
fn a_record_runs_each(p: &ReadPlans, texts: u64) {
    let d = &p.deployment;
    let serving = (0..)
        .zip(&p.plans)
        .filter(|(_, o)| matches!(o.role, PlanRole::Serving(_)));
    let (mut without, mut short) = (0, 0);
    for (q, o) in serving {
        let why = match open_places(d, q, &mut 0) {
            Err(why) => why,
            Ok(places) => {
                let most = places
                    .cells
                    .iter()
                    .filter_map(|c| c.at.window.as_ref())
                    .map(|w| u64::from(w.most))
                    .min();
                if most.is_some_and(|m| m < texts) {
                    short += 1;
                    println!("FEW WORDS plan {q} {:?}: {most:?} of {texts}", o.role);
                }
                continue;
            }
        };
        without += 1;
        println!("NO FORM plan {q} {:?}: {why:?}", o.role);
        for fact in &d.plans[q].exit {
            let AssertData::Stores { view, target } = fact else {
                continue;
            };
            if batch_token_group_x(&target.group) && check_placed_plain(view) {
                let of = |b: BufferIx| {
                    o.homes
                        .iter()
                        .find(|(_, _, home)| *home == b)
                        .map(|(_, home, _)| home)
                };
                let homes: Vec<_> = view
                    .cells
                    .iter()
                    .map(|c| of(BufferIx(c.buffer.0)))
                    .collect();
                let (words, node) = (target.index.words.len(), target.node.base.0);
                println!("  LEAVES node {node}, its row by {words} words, in {homes:?}");
            }
        }
    }
    assert_eq!(
        (without, short),
        (0, 0),
        "plans that no record can run, plans that speak of shorter requests alone"
    );
}

/// Of each kind of layer, for a text whose every entry attention reads and for one of which an
/// index chooses.
#[test]
fn a_record_runs_each_plan() {
    for texts in [SHORT, LONGEST] {
        a_record_runs_each(read_of(texts), texts);
    }
}

/// **Behind each size of a step the server that guesses has two plans of its drafter**: every pass,
/// and the first alone, which keeps the rows where nobody wants a guess.
#[test]
fn the_drafter_has_two_plans_behind_each_size() {
    let draft_tokens = |p: &&PlanOut| matches!(p.role, PlanRole::Proposes { .. });
    let plans = plans_by(&H100_DEEPSEEK4_DRAFTS);
    let sizes = (H100_DEEPSEEK4_DRAFTS.catalog)().batch_buckets[0]
        .buckets
        .len();
    assert_eq!(plans.plans.iter().filter(draft_tokens).count(), 2 * sizes);
}

/// **The plan verifier takes the model and its drafter together**, as a start asks it: `written_v4`
/// asks what a session asks of these plans, and the verifier stands in front of it. The classes of
/// records stand in parts, side by side, each with all its plans and with every plan that is of no
/// class.
#[test]
fn the_plan_verifier_accepts_model_and_drafter_together() {
    const PARTS: usize = 4;
    let m = H100_DEEPSEEK4_DRAFTS.model.read(cut()).expect("the model");
    let model = model_of(m.reference.data);
    let p = plans_by(&H100_DEEPSEEK4_DRAFTS);
    let class = |q: usize| match &p.plans[q].role {
        PlanRole::Serving(c) | PlanRole::Using(c) | PlanRole::Proposes { after_class: c, .. } => {
            Some(*c)
        }
        _ => None,
    };
    let mut classes = vec![];
    (0..p.plans.len()).filter_map(class).for_each(|c| {
        if !classes.contains(&c) {
            classes.push(c);
        }
    });
    let part = |q: usize| {
        class(q)
            .and_then(|c| classes.iter().position(|x| *x == c))
            .map(|n| n % PARTS)
    };
    let parts = PARTS.min(classes.len());
    let runs: Vec<Vec<usize>> = (0..parts)
        .map(|a| {
            (0..p.plans.len())
                .filter(|q| part(*q).is_none_or(|n| n == a))
                .collect()
        })
        .collect();
    let drafts = |run: &[usize]| {
        run.iter()
            .filter(|q| matches!(p.plans[**q].role, PlanRole::Proposes { .. }))
            .count()
    };
    assert_eq!(
        runs.iter().map(|run| drafts(run)).sum::<usize>(),
        2 * classes.len(),
        "each pass is in one part"
    );
    let refused: Vec<String> = std::thread::scope(|s| {
        let asked: Vec<_> = runs
            .iter()
            .map(|run| {
                let (model, p) = (&model, &p);
                s.spawn(move || {
                    let mut d = p.deployment.clone();
                    let mut at = 0..;
                    d.plans
                        .retain(|_| at.next().is_some_and(|q| run.contains(&q)));
                    println!("{} of {} plans", d.plans.len(), p.plans.len());
                    let why = verify_plan::<V4Library>(model, &deployment_of(d)).err();
                    why.map(|why| format!("plans {run:?}, by their place here: {why:?}"))
                })
            })
            .collect();
        asked
            .into_iter()
            .filter_map(|t| t.join().expect("a part"))
            .collect()
    });
    assert_eq!(refused, Vec::<String>::new(), "the verifier refuses a plan");
}

/// **The weights of 1 to 32 MiB of a card lie in one allocation**, and every plan finds each there:
/// a driver gives each allocation whole pieces of 2 MiB.
fn shares_an_allocation(target: &Application) {
    const MIB: i64 = 1 << 20;
    let plans = plans_by(target);
    let load = plans
        .plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .expect("a load plan");
    let values = plans.plans[load]
        .homes
        .iter()
        .filter(|(_, home, _)| matches!(home, Home::Value(..)));
    // By buffer, since two weights may have one.
    let weights: BTreeMap<usize, u64> = values.map(|(rank, _, b)| (b.0 as usize, *rank)).collect();
    let f = &plans.deployment.plans[load].frame;
    let mut by_card: BTreeMap<u64, (BTreeSet<u64>, usize, i64)> = BTreeMap::new();
    for (b, rank) in weights {
        let own = &f.buffers[b];
        assert!(
            plans
                .deployment
                .plans
                .iter()
                .all(|p| p.frame.buffers.get(b) == Some(own)),
            "buffer {b}"
        );
        let tiles = &f.allocs[own.alloc as usize].tiles[own.first as usize..][..own.count as usize];
        let bytes: i64 = tiles.iter().map(|t| t.constant).sum();
        if (MIB..=32 * MIB).contains(&bytes) {
            let of = by_card.entry(rank).or_default();
            of.0.insert(own.alloc);
            of.1 += 1;
            of.2 += (bytes + 2 * MIB - 1) / (2 * MIB) * (2 * MIB) - bytes;
        }
    }
    for (rank, (allocs, many, less)) in &by_card {
        println!(
            "SIDE BY SIDE {}, card {rank}: {many} buffers, {less} bytes less",
            target.name
        );
        assert_eq!(allocs.len(), 1, "card {rank}");
    }
    assert_eq!(by_card.len(), GPUS);
    assert!(
        by_card
            .values()
            .all(|(_, many, less)| *many > KINDS && *less > 64 * MIB),
        "{by_card:?}"
    );
}

#[test]
fn the_middle_weights_of_a_card_share_an_allocation() {
    shares_an_allocation(&H100_DEEPSEEK4);
}

#[test]
fn the_middle_weights_of_a_card_share_an_allocation_with_the_drafter() {
    shares_an_allocation(&H100_DEEPSEEK4_DRAFTS);
}

/// **Attention's lists and its plan are made once in a step for each kind of layer with entries,
/// and not in every layer**: on each card twice, though layers with entries of 4 and of 128 take
/// turns.
#[test]
fn each_kind_of_layer_makes_its_lists_once_in_a_step() {
    // Attention over every entry, and over those that an index chose.
    let attends = |k: &str| {
        [
            "entries_attention",
            "chosen_attention",
            "prompt_entries",
            "prompt_chosen",
        ]
        .iter()
        .any(|n| k.contains(n))
    };
    for texts in [SHORT, LONGEST] {
        let plans = &read_of(texts).built;
        let mut steps = 0;
        for p in plans
            .plans
            .iter()
            .filter(|p| matches!(p.role, PlanRole::Serving(_)))
        {
            let count = |is: &dyn Fn(&str) -> bool| p.kernels.iter().filter(|k| is(k)).count();
            let made = count(&|k| attends(k) && k.ends_with(".once"));
            let layers_there = count(&|k| attends(k) && !k.ends_with(".once"));
            println!(
                "ONCE {KINDS} layers, {texts} words, {:?}: {made} made, {layers_there} layers, on {GPUS} cards",
                p.role
            );
            // All but the two that see the window alone.
            assert_eq!((made, layers_there), (2 * GPUS, (KINDS - 2) * GPUS));
            // Three of them have their experts from a table; of the others each card chooses for
            // itself, in one unit of all cards, and no choice is sent.
            let chosen = count(&|k| k.contains("router_on_each"));
            let sent = count(&|k| k.contains("router_choice") || k.contains("router_weights"));
            assert_eq!((chosen, sent), (KINDS - 3, 0), "each card's own choice");
            steps += 1;
        }
        assert!(steps > 0, "no plan of a step");
    }
}

/// **A layer with an index has one product of its row, and the two stores and the choice that read
/// it**, once a layer and card in every plan of both targets.
#[test]
fn the_products_of_a_layers_row_are_one() {
    let of_a_row = [
        "lt_v4_three_of_a_row_f32",
        "keep_raw_rows_4",
        "keep_raw_rows_index",
    ];
    for target in [&H100_DEEPSEEK4, &H100_DEEPSEEK4_DRAFTS] {
        let mut seen = 0;
        for p in &plans_by(target).plans {
            let count = |name: &str| {
                let all = p.kernels.iter();
                all.filter(|k| k.rsplit('/').next() == Some(name)).count()
            };
            // What a choice makes once a step on each card is no layer.
            let is_choice = |k: &&String| k.contains("/index_choice_") && !k.ends_with(".once");
            let layers = p.kernels.iter().filter(is_choice).count();
            assert_eq!(of_a_row.map(count), [layers; 3], "{:?}", p.role);
            assert_eq!(count("lt_v4_blocks4_f32"), 0, "{:?}", p.role);
            seen += usize::from(layers > 0);
        }
        println!("ONE ROW {}: {seen} plans", target.name);
        assert!(seen > 1, "{}: {seen}", target.name);
    }
}

/// What a node of the graph computes, without `coral/`.
fn op(d: &DeploymentData, n: u64) -> &str {
    d.policy.ops[d.reference_graph.nodes[n as usize].op as usize]
        .id
        .trim_start_matches("coral/")
}

/// **Each card writes the entries that it searches**: in every plan of a step, on each card, a
/// launch of the kernel that makes an entry writes the very store of entries that a launch of the
/// index's scorer reads there, once for each layer with an index, and the plan says that it finds
/// what earlier steps wrote. A card that searched a store which it never wrote would choose among
/// old bytes, and no card would refuse.
fn writes_what_it_searches(target: &Application) {
    let digest = |name: &str| {
        let all = H100_DEEPSEEK4.card.kernels.digests;
        all.iter()
            .find(|(n, _)| *n == name)
            .map(|(_, d)| d.to_string())
            .expect(name)
    };
    let (makes, scores) = (
        digest("v4_index_entry_r4_p32_s4224"),
        digest("v4_index_score_h64_p32"),
    );
    let hex = |d: &[u8]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let plans = plans_by(target);
    let g = &plans.deployment.reference_graph;
    let is_index =
        |n: &&NodeWire| plans.deployment.policy.ops[n.op as usize].id == "coral/choice-of-parts";
    let indexes = g.nodes.iter().filter(is_index).count();
    assert!(indexes > 1, "layers with an index");
    let mut steps = 0;
    for (plan, out) in plans.deployment.plans.iter().zip(&plans.plans) {
        if !matches!(out.role, PlanRole::Serving(_)) {
            continue;
        }
        // The stores among the buffers of these views, each with its region.
        let stores = |views: &[ViewWire]| -> Vec<(u64, u64)> {
            let region = |b: BufferIxWire| match out.homes.iter().find(|(_, _, x)| *x == b) {
                Some((_, Home::Pool(region), _)) => Some((b.0, *region)),
                _ => None,
            };
            let all: BTreeSet<_> = views
                .iter()
                .flat_map(view_cells)
                .filter_map(region)
                .collect();
            all.into_iter().collect()
        };
        let (mut written, mut searched) = (vec![vec![]; GPUS], vec![vec![]; GPUS]);
        let events = plan
            .units
            .iter()
            .flat_map(|u| &plans.deployment.contracts[u.contract.0 as usize].events);
        for e in events {
            for l in &e.launches {
                let own = hex(&l.digest);
                if own == makes {
                    written[l.rank as usize].extend(stores(&e.writes));
                } else if own == scores {
                    searched[l.rank as usize].extend(stores(&e.reads));
                }
            }
        }
        // What the plan says that it finds: a store that some plan finds so keeps its place from
        // step to step, and one that none does is lent to others.
        let found: BTreeSet<u64> = plan
            .entry
            .iter()
            .filter_map(|a| {
                if let AssertWire::Stores { view, .. } = a {
                    Some(view_cells(view))
                } else {
                    None
                }
            })
            .flatten()
            .map(|b| b.0)
            .collect();
        for (card, (written, searched)) in written.iter().zip(&searched).enumerate() {
            let kept = searched.iter().filter(|(b, _)| found.contains(b)).count();
            println!(
                "ENTRIES {} {:?}, card {card}: {} stores written and searched, {kept} found at the start",
                target.name,
                out.role,
                searched.len()
            );
            assert_eq!(
                (written.len(), written),
                (indexes, searched),
                "{:?}, card {card}",
                out.role
            );
            assert_eq!(
                kept, indexes,
                "{:?}, card {card}: a store that no plan finds is not kept",
                out.role
            );
        }
        steps += 1;
    }
    assert_eq!(steps, (target.catalog)().batch_buckets[0].buckets.len());
}

#[test]
fn each_card_writes_the_entries_that_it_searches() {
    writes_what_it_searches(&H100_DEEPSEEK4);
}

#[test]
fn each_card_writes_the_entries_that_it_searches_with_the_drafter() {
    writes_what_it_searches(&H100_DEEPSEEK4_DRAFTS);
}

/// Takes unit `at` out of `plan`, as if the builder had never laid it: the units behind it have the
/// numbers before theirs, and who waited for it waits for what it waited for on other streams.
fn take_out(plan: &mut PlanWire, at: usize) -> UnitWire {
    let streams: Vec<_> = plan.units.iter().map(|u| u.stream).collect();
    let gone = plan.units.remove(at);
    let at = at as u64;
    let now = |u: u64| if u > at { u - 1 } else { u };
    let moved = |srcs: &mut Vec<SrcWire>| {
        for src in srcs {
            if let SrcWire::Post { unit, .. } = src {
                assert_ne!(*unit, at, "a fact that this unit leaves is asked for");
                *unit = now(*unit);
            }
        }
    };
    for u in &mut plan.units {
        let other = |w: &UnitIxWire| streams[w.0 as usize] != u.stream;
        let mut waits: Vec<u64> = u
            .waits
            .iter()
            .filter(|w| w.0 != at)
            .map(|w| now(w.0))
            .collect();
        if waits.len() < u.waits.len() {
            waits.extend(gone.waits.iter().filter(|w| other(w)).map(|w| w.0));
        }
        waits.sort_unstable();
        waits.dedup();
        u.waits = waits.into_iter().map(UnitIxWire).collect();
        u.int_srcs.iter_mut().for_each(|e| moved(&mut e.srcs));
    }
    moved(&mut plan.exit_srcs);
    gone
}

/// Puts `unit` back at `at`, and every later unit of another stream waits for it: at least what the
/// builder's own plan has.
fn put_back(plan: &mut PlanWire, at: usize, unit: UnitWire) {
    let (stream, first) = (unit.stream, at as u64);
    let now = |u: u64| if u >= first { u + 1 } else { u };
    let moved = |srcs: &mut Vec<SrcWire>| {
        for src in srcs {
            if let SrcWire::Post { unit, .. } = src {
                *unit = now(*unit);
            }
        }
    };
    for (i, u) in plan.units.iter_mut().enumerate() {
        u.waits.iter_mut().for_each(|w| w.0 = now(w.0));
        if i >= at && u.stream != stream {
            u.waits.push(UnitIxWire(first));
            u.waits.sort_unstable_by_key(|w| w.0);
        }
        u.int_srcs.iter_mut().for_each(|e| moved(&mut e.srcs));
    }
    moved(&mut plan.exit_srcs);
    plan.units.insert(at, unit);
}

/// **A card that searches entries which it does not write is refused by the plan verifier**, in a
/// step of any size, as a builder that forgot the card would leave the plan: the unit that writes
/// them on card 2 is gone with its number, and the hints are made anew from what is left. First
/// what the plan says of the store at its end stays, then that is gone too, and at last that alone.
/// The unit put back is taken again.
fn refused_without_its_write(longest: bool) {
    let digests = H100_DEEPSEEK4.card.kernels.digests;
    let makes = digests
        .iter()
        .find(|(n, _)| *n == "v4_index_entry_r4_p32_s4224")
        .expect("the entry's kernel")
        .1;
    let is = |l: &LaunchWire| {
        l.digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            == makes
    };
    let m = H100_DEEPSEEK4.model.read(cut()).expect("the model");
    let model = model_of(m.reference.data);
    let p = plans_by(&H100_DEEPSEEK4);
    let of = |i: &usize| {
        if let PlanRole::Serving(c) = &p.plans[*i].role {
            Some(c.tokens)
        } else {
            None
        }
    };
    let steps = (0..p.plans.len()).filter(|i| of(i).is_some());
    let plan = if longest {
        steps.max_by_key(of)
    } else {
        steps.min_by_key(of)
    }
    .expect("a step");
    let contracts = &p.deployment.contracts;
    let made = |c: &ContractWire| {
        c.events
            .iter()
            .any(|e| e.launches.iter().any(|l| is(l) && l.rank == 2))
    };
    let units = &p.deployment.plans[plan].units;
    let at = units
        .iter()
        .position(|u| made(&contracts[u.contract.0 as usize]))
        .expect("a launch on card 2");
    let store: Vec<BufferIxWire> = contracts[units[at].contract.0 as usize]
        .outputs
        .iter()
        .flat_map(|o| view_cells(&o.view))
        .collect();
    let says = |a: &AssertWire| match a {
        AssertWire::Stores { view, .. } => view_cells(view).iter().any(|b| store.contains(b)),
        _ => false,
    };
    // Whether the unit goes, whether what the plan says of the store at its end goes, and whether
    // the unit comes back.
    for (gone, unsaid, back) in [
        (true, false, false),
        (true, true, false),
        (false, true, false),
        (true, false, true),
    ] {
        let mut d = p.deployment.clone();
        let own = &mut d.plans[plan];
        let unit = gone.then(|| take_out(own, at));
        if let Some(unit) = unit.filter(|_| back) {
            put_back(own, at, unit);
        }
        if unsaid {
            let ends = std::mem::take(&mut own.exit)
                .into_iter()
                .zip(std::mem::take(&mut own.exit_srcs));
            (own.exit, own.exit_srcs) = ends.filter(|(a, _)| !says(a)).unzip();
        }
        own.hints = pieces(own, &d.contracts);
        // The other steps say nothing of this one: without them the verifier reads a seventh.
        let mut roles = p
            .plans
            .iter()
            .enumerate()
            .map(|(i, o)| i == plan || !matches!(o.role, PlanRole::Serving(_)));
        d.plans.retain(|_| roles.next().expect("one each"));
        let why = verify_plan::<V4Library>(&model, &deployment_of(d)).err();
        let what = format!(
            "plan {plan} {:?}, unit {at}: gone {gone}, unsaid at the end {unsaid}, put back {back}",
            p.plans[plan].role
        );
        println!("NOT WRITTEN on card 2, {what}: {why:?}");
        // What is refused at a unit is the very read of that store.
        if let Some(Refusal::Failed {
            site:
                Site {
                    unit: Some(u),
                    port: Some(port),
                    ..
                },
            ..
        }) = &why
        {
            let reader = &units[u.0 as usize + usize::from(gone && u.0 as usize >= at)];
            let read =
                view_cells(&contracts[reader.contract.0 as usize].inputs[*port as usize].view);
            assert!(
                read.iter().any(|b| store.contains(b)),
                "{what}: another read, of {read:?} and not {store:?}"
            );
        }
        if back {
            assert!(why.is_none(), "{what}: the plan as it was");
            continue;
        }
        let Some(Refusal::Failed { rule, .. }) = why else {
            panic!("{what}: {why:?}")
        };
        assert_eq!(rule, Rule::ReachingDefs, "{what}: a read without a write");
    }
}

#[test]
fn a_card_that_does_not_write_the_entries_it_searches_is_refused_in_the_shortest_step() {
    refused_without_its_write(false);
}

#[test]
fn a_card_that_does_not_write_the_entries_it_searches_is_refused_in_the_longest_step() {
    refused_without_its_write(true);
}

/// **The rows' starts that a layer knows by a fact alone are guarded as if it read them.**
/// Attention over chosen entries goes by lists that are made once a step, and no launch of a layer
/// is given the starts, by which its ports say whose row is whose. Planted: a launch that writes
/// the first start of card 0. Between the lists and a layer it is refused, since the layer asks for
/// a fact about each start and the write lies between that and whoever left it; on another stream
/// with no order to the layers it is refused as a clash; the same launch between them that writes
/// nothing passes. A layer that asks of the starts only that no request ends before it starts is
/// refused before any of that: nothing ties them to what it reads, so it may not name its rows by
/// them.
#[test]
fn a_start_written_between_the_lists_and_a_layer_or_beside_it_is_refused() {
    let digests = H100_DEEPSEEK4.card.kernels.digests;
    let attends = digests
        .iter()
        .find(|(n, _)| *n == "flashmla_v4_sparse_h64")
        .expect("attention's kernel")
        .1;
    let hex = |l: &LaunchWire| {
        l.digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    let m = H100_DEEPSEEK4.model.read(cut()).expect("the model");
    let model = model_of(m.reference.data);
    let p = plans_by(&H100_DEEPSEEK4);
    let of = |i: &usize| {
        if let PlanRole::Serving(c) = &p.plans[*i].role {
            Some(c.tokens)
        } else {
            None
        }
    };
    let plan = (0..p.plans.len())
        .filter(|i| of(i).is_some())
        .min_by_key(of)
        .expect("a step");
    let contracts = &p.deployment.contracts;
    let units = &p.deployment.plans[plan].units;
    let of_unit = |u: &UnitWire| &contracts[u.contract.0 as usize];
    // The starts by which a unit's ports find a row's request, and whether a launch is given them.
    let starts_of = |c: &ContractWire| {
        c.inputs
            .iter()
            .find_map(|i| i.pin.as_ref())
            .map(|p| p.guards[0].words[0].1.buffer)
    };
    let given = |e: &EventWire, b: BufferIxWire| e.reads.iter().any(|v| view_cells(v).contains(&b));
    let (layer, starts) = units
        .iter()
        .enumerate()
        .find_map(|(i, u)| {
            let c = of_unit(u);
            let mut launches = c.events.iter().flat_map(|e| &e.launches);
            let starts = launches
                .any(|l| l.rank == 0 && hex(l) == attends)
                .then(|| starts_of(c))
                .flatten()?;
            (!c.events.iter().any(|e| given(e, starts))).then_some((i, starts))
        })
        .expect("a layer on card 0 of which no launch is given the starts");
    // The unit that makes the layer's lists: it computes no value, and its one launch, made to
    // write the first start in place of a row's count, is the planted one.
    let lists = units[..layer]
        .iter()
        .rposition(|u| {
            let c = of_unit(u);
            u.stream == units[layer].stream
                && c.inputs.is_empty()
                && c.outputs.is_empty()
                && given(&c.events[0], starts)
        })
        .expect("the lists of the layer");
    let mut contract = of_unit(&units[lists]).clone();
    contract.events.truncate(1);
    let writer = &mut contract.events[0];
    let one = |v: &ViewWire| {
        v.cells.iter().all(|c| c.width == 4) && v.bounds[1..].iter().all(|b| b.constant == 1)
    };
    let mut view = writer
        .writes
        .iter()
        .find(|v| one(v))
        .expect("a number a row")
        .clone();
    view.cells
        .iter_mut()
        .chain(&mut view.write_units)
        .for_each(|c| c.buffer = starts);
    // Its arguments still point into what the lists' own launch writes: here it reads those.
    let own = std::mem::replace(&mut writer.writes, vec![view]);
    writer.reads.extend(own.into_iter().map(|v| ViewWire {
        cells: v.write_units.clone(),
        write_units: vec![],
        ..v
    }));
    writer.int_post.clear();
    let mut unit = units[lists].clone();
    unit.contract.0 = contracts.len() as u64;
    unit.int_srcs.truncate(1);
    let other = p.deployment.plans[plan].streams;
    // The layer that asks of the starts one fact alone: a rank of one, no guard, the end of a
    // request less its start.
    let grows = |a: &AssertWire| matches!(a, AssertWire::AllHold { rank: 1, guards, conclusion, .. } if guards.is_empty() && conclusion.words.len() == 2);
    let speaks = |a: &AssertWire| match a {
        AssertWire::AllHold {
            guards, conclusion, ..
        } => guards
            .iter()
            .chain([conclusion])
            .flat_map(|t| &t.words)
            .any(|(_, w)| w.buffer == starts),
        _ => false,
    };
    let mut alone = (of_unit(&units[layer]).clone(), units[layer].clone());
    for (e, srcs) in alone.0.events.iter_mut().zip(&mut alone.1.int_srcs) {
        let kept = std::mem::take(&mut e.int_pre)
            .into_iter()
            .zip(std::mem::take(&mut srcs.srcs));
        (e.int_pre, srcs.srcs) = kept.filter(|(a, _)| grows(a) || !speaks(a)).unzip();
    }
    let left = alone
        .0
        .events
        .iter()
        .flat_map(|e| &e.int_pre)
        .filter(|a| speaks(a))
        .count();
    assert!(left > 0, "the layer asks nothing of the starts");
    alone.1.contract.0 = contracts.len() as u64 + 1;
    let between = Some((Rule::ReachingDefs, "may write the fact's tiles"));
    let beside = Some((Rule::Conflicts, "leaves unordered"));
    let own = unit.stream.0;
    for (writes, stream, one, says) in [
        (true, own, false, between),
        (true, other, false, beside),
        (false, own, false, None),
        (
            false,
            own,
            true,
            Some((Rule::Devices, "the contract cites a buffer no event reads")),
        ),
    ] {
        let mut d = p.deployment.clone();
        let mut launch = contract.clone();
        if !writes {
            launch.events[0].writes.clear();
        }
        d.contracts.extend([launch, alone.0.clone()]);
        let own = &mut d.plans[plan];
        if one {
            own.units[layer] = alone.1.clone();
        }
        put_back(
            own,
            layer,
            UnitWire {
                stream: StreamIxWire(stream),
                ..unit.clone()
            },
        );
        if stream == other {
            own.streams += 1;
            own.units
                .iter_mut()
                .for_each(|u| u.waits.retain(|w| w.0 != layer as u64));
            own.units[layer].waits.push(UnitIxWire(lists as u64));
            own.units[layer].waits.sort_unstable_by_key(|w| w.0);
            own.units[layer].waits.dedup();
        }
        own.hints = pieces(own, &d.contracts);
        let mut roles = p
            .plans
            .iter()
            .enumerate()
            .map(|(i, o)| i == plan || !matches!(o.role, PlanRole::Serving(_)));
        d.plans.retain(|_| roles.next().expect("one each"));
        let why = verify_plan::<V4Library>(&model, &deployment_of(d)).err();
        let what = format!("a launch in front of unit {layer}, on stream {stream}, writes {writes}, one fact {one}");
        println!("A START WRITTEN: {what}: {why:?}");
        match (says, why) {
            (None, None) => {}
            (
                Some((rule, word)),
                Some(Refusal::Failed {
                    rule: told, cause, ..
                }),
            ) => {
                assert!(
                    told == rule && cause.contains(word),
                    "{what}: {told:?}, {cause}"
                );
            }
            (_, why) => panic!("{what}: {why:?}"),
        }
    }
}

/// **A plan whose index may be scored with a row of length 0 is refused by the plan verifier**, at
/// the fact that is missing: the vendor's scorer gives the row behind such a one another row's
/// query. Planted on each card's launch that writes the lengths: it says of them that they are 0 or
/// more, in place of 1. The plan as it was is taken.
#[test]
fn an_index_scored_with_a_length_of_0_is_refused() {
    let digests = H100_DEEPSEEK4.card.kernels.digests;
    let writes = digests
        .iter()
        .find(|(n, _)| *n == "v4_index_rows_i32")
        .expect("the lengths' kernel")
        .1;
    let is = |l: &LaunchWire| {
        l.digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            == writes
    };
    // The step of one row alone: the others say nothing of it.
    let p = plans_with(&H100_DEEPSEEK4, 1, &|c| {
        H100_DEEPSEEK4.model.read(c).expect("the model")
    });
    assert_eq!(
        p.plans
            .iter()
            .filter(|o| matches!(o.role, PlanRole::Serving(_)))
            .count(),
        1
    );
    let as_it_was = p.deployment;
    // The check by which the plan verifier refuses it, alone.
    let asked = |d| {
        let d = deployment_of(d);
        check_reaching_src(&d, &lists_of(&d), &Sequential, &mut 0).err()
    };
    assert_eq!(asked(as_it_was.clone()), None);
    // The contracts of the plan's units with a launch that says of a list that its words are 1 or
    // more.
    let least = |f: &AssertWire| match f {
        AssertWire::AllHold {
            rank: 1,
            guards,
            conclusion: c,
            ..
        } => {
            guards.is_empty() && c.linear.constant == -1 && c.words.len() == 1 && c.words[0].0 == 1
        }
        _ => false,
    };
    let says = |c: &ContractWire| {
        c.events
            .iter()
            .any(|e| e.launches.iter().any(is) && e.int_post.iter().any(least))
    };
    let used: BTreeSet<_> = as_it_was
        .plans
        .iter()
        .flat_map(|p| &p.units)
        .map(|u| u.contract.0 as usize)
        .collect();
    let writers: Vec<_> = used
        .into_iter()
        .filter(|c| says(&as_it_was.contracts[*c]))
        .collect();
    assert_eq!(writers.len(), GPUS, "one launch a card writes the lengths");
    for c in writers {
        let mut d = as_it_was.clone();
        for e in d.contracts[c]
            .events
            .iter_mut()
            .filter(|e| e.launches.iter().any(is))
        {
            for f in e.int_post.iter_mut().filter(|f| least(f)) {
                let AssertWire::AllHold { conclusion, .. } = f else {
                    unreachable!("such a fact")
                };
                conclusion.linear.constant = 0;
            }
        }
        let why = asked(d);
        println!("A LENGTH OF 0, contract {c}: {why:?}");
        assert!(
            matches!(&why, Some(Refusal::Failed { rule: Rule::ReachingDefs, cause, .. }) if cause.contains("the fact's post source int_post is not this fact")),
            "contract {c}: {why:?}"
        );
    }
}

/// **Each card searches its own part of the entries, and all together take the best of the four
/// bests**, in every plan of a step and each layer with an index: the search of part `k` stands on
/// card `k` alone, and one call over all cards takes the last choice and leaves it on each.
/// Planted, each refused by the plan verifier: card 2 says that what it found is card 3's part, and
/// the call reads what card 2 found as card 3's.
#[test]
fn each_card_searches_its_part_of_the_entries() {
    let m = H100_DEEPSEEK4.model.read(cut()).expect("the model");
    let model = model_of(m.reference.data);
    let p = read_by(&H100_DEEPSEEK4);
    let part = |d: &DeploymentData, n: u64| {
        let words = &d.policy.ops[d.reference_graph.nodes[n as usize].op as usize].attributes;
        (op(d, n) == "block-choice-part").then(|| words[7])
    };
    // The places of a search of part 1 and of a last choice, for the faults.
    let (mut search, mut choice) = (None, None);
    for (i, plan) in p.deployment.plans.iter().enumerate() {
        let d = &p.deployment;
        if !matches!(p.plans[i].role, PlanRole::Serving(_)) {
            continue;
        }
        let (mut found, mut last) = ([0usize; GPUS], 0);
        for (at, u) in plan.units.iter().enumerate() {
            let nodes = &u.binding.body_nodes;
            for k in nodes.iter().filter_map(|n| part(d, n.base.0)) {
                assert_eq!(
                    u.stream.0, k,
                    "plan {i}, unit {at}: a part is searched on another card"
                );
                found[k as usize] += 1;
                search = search.or((k == 1).then_some((i, at)));
            }
            if nodes.iter().any(|n| op(d, n.base.0) == "choice-of-parts") {
                let reads: Vec<_> = u
                    .binding
                    .inputs
                    .iter()
                    .filter_map(|t| part(d, t.node.base.0))
                    .collect();
                // The choice on each card, and beside it on each what the four parts told, which it
                // chose from.
                let (told, chosen): (Vec<_>, Vec<_>) = u
                    .binding
                    .outputs
                    .iter()
                    .partition(|t| part(d, t.node.base.0).is_some());
                assert_eq!(
                    (reads.as_slice(), told.len(), chosen.len()),
                    (&[0, 1, 2, 3][..], GPUS * GPUS, GPUS),
                    "plan {i}, unit {at}"
                );
                last += 1;
                choice = choice.or(Some((i, at)));
            }
        }
        println!(
            "SEARCHED {:?}: {found:?} on the four cards, {last} last choices",
            p.plans[i].role
        );
        assert!(last > 0 && found == [last; GPUS], "{found:?}, {last}");
    }
    // As they are they are taken, which `every_h100_plan_runs_declared_kernels` asks. Here each
    // refusal has to name the very unit of its fault.
    let refused = |of: Option<(usize, usize)>,
                   what: &str,
                   plant: &dyn Fn(&mut DeploymentData, usize, usize)| {
        let (plan, unit) = of.expect(what);
        let mut d = p.deployment.clone();
        plant(&mut d, plan, unit);
        let why = verify_plan::<V4Library>(&model, &d).err();
        println!("{what}: {why:?}");
        let Some(Refusal::Failed {
            rule: Rule::Bindings,
            site,
            ..
        }) = why
        else {
            panic!("{what}: {why:?}")
        };
        assert_eq!(
            (site.plan, site.unit),
            (Some(plan as u64), Some(UnitIx(unit as u64))),
            "{what}"
        );
    };
    let next = |d: &DeploymentData, n: u64| {
        (0..d.reference_graph.nodes.len() as u64).find(|m| *m > n && part(d, *m) == Some(2))
    };
    refused(
        search,
        "card 2 says that its part is card 3's",
        &|d, plan, unit| {
            let own = d.plans[plan].units[unit]
                .binding
                .body_nodes
                .iter()
                .map(|n| n.base.0)
                .find(|n| part(d, *n) == Some(1));
            let own = own.expect("part 1");
            let other = next(d, own).expect("part 2");
            let b = &mut d.plans[plan].units[unit].binding;
            let outputs = b.outputs.iter_mut().map(|t| &mut t.node);
            b.body_nodes
                .iter_mut()
                .chain(outputs)
                .filter(|n| n.base.0 == own)
                .for_each(|n| n.base.0 = other);
        },
    );
    refused(
        choice,
        "the last choice reads card 2's best as card 3's",
        &|d, plan, unit| {
            let inputs = &mut d.plans[plan].units[unit].binding.inputs;
            let second = inputs[1].node.base;
            inputs[1].node.base = inputs[2].node.base;
            inputs[2].node.base = second;
        },
    );
}

/// **The row that the drafter starts from has all rows of a step on each card**: where the cards
/// share the mixing by rows, one gather of all four writes it into the place that every plan
/// numbers alike, and each card's own rows lie elsewhere. In a smaller step each card makes all of
/// it there.
#[test]
fn the_drafters_start_has_every_row_on_each_card() {
    let plans = plans_by(&H100_DEEPSEEK4_DRAFTS);
    let d = &plans.deployment;
    let m = H100_DEEPSEEK4_DRAFTS.model.read(cut()).expect("the model");
    let from = drafters_start(&m.graph)
        .last()
        .expect("the drafter's start")
        .0;
    let (mut gathered, mut whole) = (0, 0);
    for (plan, out) in d.plans.iter().zip(&plans.plans) {
        let PlanRole::Serving(class) = &out.role else {
            continue;
        };
        let places: BTreeSet<_> = out
            .homes
            .iter()
            .filter(|(_, h, _)| *h == Home::Value(from, 1))
            .map(|(rank, _, b)| (*rank, b.0))
            .collect();
        let own = out
            .homes
            .iter()
            .filter(|(_, h, _)| *h == Home::OwnRows(from))
            .count();
        assert_eq!(places.len(), GPUS, "{class:?}: {places:?}");
        // The units that store the row, and how many cards each writes it on.
        let stores: Vec<(usize, usize)> = plan
            .units
            .iter()
            .enumerate()
            .filter_map(|(at, u)| {
                let into = u
                    .binding
                    .outputs
                    .iter()
                    .filter(|t| t.node.base.0 == from)
                    .count();
                (into > 0).then_some((at, into))
            })
            .collect();
        println!(
            "START {class:?}: homes {places:?}, own rows in {own}, stored by {stores:?} of {} units",
            plan.units.len()
        );
        if class.tokens >= SHARED_FROM {
            // Each card its own rows, then one unit on all.
            assert_eq!((own, stores.len()), (GPUS, GPUS + 1), "{class:?}");
            gathered += 1;
        } else {
            assert_eq!((own, stores.len()), (0, GPUS), "{class:?}");
            whole += 1;
        }
    }
    assert_eq!((gathered, whole), (4, 4));
}

/// **Behind each first half of a sum by rows comes its second half**, and no other call for rows of
/// 4,096 between them: our library takes a gather with a first half in front of it for its second,
/// and refuses any other call there. Each layer has two sums, and every sum is asked in halves. The
/// gathers with no first half in front are that of the first mixing, which is made of the
/// embedding's copies, and that of the row that the drafter starts from.
fn halves_follow_each_other(target: &Application, alone: usize) {
    let mut shared = 0;
    for p in &plans_by(target).plans {
        let PlanRole::Serving(class) = &p.role else {
            continue;
        };
        let of = |k: &String| {
            let calls = [
                ("nccl_reduce_scatter_sum_w4_h4096", '1'),
                ("nccl_all_gather_w4_h4096", '2'),
                ("nccl_all_reduce_sum_w4_h4096", 'S'),
            ];
            let is = calls.iter().find(|(name, _)| k.contains(name));
            is.map(|(_, c)| *c)
        };
        let calls: String = p.kernels.iter().filter_map(of).collect();
        println!("HALVES {} {class:?}: {calls}", target.name);
        if class.tokens < SHARED_FROM {
            assert_eq!(calls, "S".repeat(2 * KINDS), "{class:?}");
            continue;
        }
        let drafters = "2".repeat(alone - 1);
        let want = format!("2{}{drafters}", "12".repeat(2 * KINDS));
        assert_eq!(calls, want, "{class:?}");
        shared += 1;
    }
    assert_eq!(shared, 4, "{}", target.name);
}

#[test]
fn behind_each_first_half_of_a_sum_comes_its_second() {
    halves_follow_each_other(&H100_DEEPSEEK4, 1);
}

#[test]
fn behind_each_first_half_of_a_sum_comes_its_second_with_the_drafter() {
    halves_follow_each_other(&H100_DEEPSEEK4_DRAFTS, 2);
}

/// **A drafter's start that lacks rows is refused at the first unit that reads them**: where the
/// gather reads card 1's rows at the place of card 0's, where it stands in front of card 2's norm,
/// and where that norm counts by card 3's rows, which can be fewer than its card's. The plan as it
/// is is taken. Asked of the longest step alone.
#[test]
fn a_drafters_start_that_lacks_rows_is_refused_where_they_are_read() {
    let m = H100_DEEPSEEK4_DRAFTS.model.read(cut()).expect("the model");
    let from = *drafters_start(&m.graph)
        .last()
        .expect("the drafter's start");
    // The longest step alone and its own contracts: each question below copies them.
    let mut alone = plans_by(&H100_DEEPSEEK4_DRAFTS).deployment.clone();
    let serves = |o: &PlanOut| matches!(&o.role, PlanRole::Serving(c) if c.tokens == 4_096);
    let built = &plans_by(&H100_DEEPSEEK4_DRAFTS).plans;
    let longest = built.iter().position(serves).expect("a step");
    alone.plans = vec![alone.plans.swap_remove(longest)];
    let mut kept = BTreeMap::new();
    let mut contracts = Vec::new();
    for u in &mut alone.plans[0].units {
        let at = *kept.entry(u.contract.0).or_insert_with(|| {
            contracts.push(alone.contracts[u.contract.0 as usize].clone());
            contracts.len() as u64 - 1
        });
        u.contract = ContractIxWire(at);
    }
    alone.contracts = contracts;
    let stores = |u: &UnitWire| u.binding.outputs.iter().any(|t| t.node.base == from);
    let units = &alone.plans[0].units;
    let makers: Vec<usize> = (0..units.len()).filter(|at| stores(&units[*at])).collect();
    let [_, _, third, _, gather] = makers[..] else {
        panic!("{makers:?}")
    };
    // The verifier's rule by which each of them is refused, asked alone, for a whole check of the
    // plan takes much longer.
    let refused = |what: &str, plant: &dyn Fn(&mut PlanWire, &mut Vec<ContractWire>)| {
        let mut d = alone.clone();
        plant(&mut d.plans[0], &mut d.contracts);
        d.plans[0].hints = pieces(&d.plans[0], &d.contracts);
        let d = deployment_of(d);
        let named = derive_expansions(&d.reference_graph, &d.cert, &mut 0);
        let nodes = Arc::new(named.expect("the graph").0);
        let ordered = check_nodes_ordered(&d, &nodes, &Sequential, &mut 0).err();
        let why = ordered.or_else(|| check_value_sources(&d, &nodes, &Sequential, &mut 0).err());
        println!("START {what}: {why:?}");
        why
    };
    assert_eq!(refused("as it is", &|_, _| {}), None);
    let contract = units[gather].contract.0 as usize;
    // Card 1's rows, sent and named one quarter before their place: there card 1 made none. What
    // the call may read is the whole buffer, and stays.
    let other_quarter = refused(
        "card 1's rows are read at card 0's place",
        &|_, contracts| {
            let k = &mut contracts[contract];
            let began = |q: usize| {
                let cell = k.inputs[q].view.cells.first().expect("a cell");
                (cell.buffer, cell.offset.linear.constant)
            };
            let [first, second, third] = [0, 1, 2].map(began);
            let quarter = second.1 - first.1;
            assert!(quarter > 0 && third.1 - second.1 == quarter);
            let mut sent = 0;
            let launches = k.events.iter_mut().flat_map(|e| &mut e.launches);
            for arg in launches.flat_map(|l| &mut l.args) {
                if let ArgWire::Ptr { buffer, offset } = arg {
                    if *buffer == second.0 {
                        offset.linear.constant -= quarter;
                        sent += 1;
                    }
                }
            }
            let port = k.inputs[1].view.cells.iter_mut();
            port.for_each(|c| c.offset.linear.constant -= quarter);
            assert_eq!(sent, 1, "one launch sends card 1's rows");
        },
    );
    // In order with every unit before it, and each unit behind the norm's place has the number
    // after its own.
    let too_early = refused("the gather stands in front of card 2's norm", &|plan, _| {
        let mut unit = take_out(plan, gather);
        let last = |stream: u64| {
            (0..third)
                .rev()
                .find(|at| plan.units[*at].stream.0 == stream)
        };
        let others = (0..GPUS as u64).filter(|s| *s != unit.stream.0);
        let mut waits: Vec<u64> = others.filter_map(last).map(|at| at as u64).collect();
        waits.sort_unstable();
        unit.waits = waits.into_iter().map(UnitIxWire).collect();
        put_back(plan, third, unit);
    });
    // With another card's count the norm already reads rows of its own input that no unit is shown
    // to have made: it is refused itself, before the gather.
    let another_count = refused(
        "card 2's norm counts by card 3's rows",
        &|plan, contracts| {
            let k = &mut contracts[plan.units[third].contract.0 as usize];
            let counted = |(_, v): &(i64, VarWire)| match v {
                VarWire::Param(p) => Some(*p),
                _ => None,
            };
            let own = k.items.linear.terms.iter().find_map(counted);
            let own = own.expect("the card's count");
            let next = |l: &mut LinearWire| {
                let counts = l
                    .terms
                    .iter_mut()
                    .filter(|(_, v)| *v == VarWire::Param(own));
                counts.for_each(|(_, v)| *v = VarWire::Param(ParamIxWire(own.0 + 1)));
            };
            next(&mut k.items.linear);
            let ports = k.inputs.iter_mut().map(|p| &mut p.view);
            let results = k.outputs.iter_mut().map(|o| &mut o.view);
            let events = k.events.iter_mut();
            let touched = events.flat_map(|e| e.reads.iter_mut().chain(&mut e.writes));
            for view in ports.chain(results).chain(touched) {
                view.bounds.iter_mut().for_each(next);
                view.guards.iter_mut().for_each(|g| next(&mut g.linear));
            }
        },
    );
    let said = [other_quarter, too_early, another_count].map(|why| match why {
        Some(Refusal::Failed { rule, site, .. }) => Some((rule, site.unit)),
        _ => None,
    });
    let at = |unit: usize| Some((Rule::ReachingDefs, Some(UnitIx(unit as u64))));
    assert_eq!(said, [at(gather), at(third), at(third)]);
}

/// **The hyper-connections of a step of more than 32 rows go by vLLM's launches for many rows, and
/// never by the one that does all**: the copies go through the matrix in TF32 by parts, twice a
/// layer and card. Up to 32 rows none does. Asked of the server and of the one that guesses, whose
/// sizes include 48 and 192 rows.
#[test]
fn the_mixing_of_more_than_32_rows_goes_by_parts() {
    let layers = KINDS;
    for target in [&H100_DEEPSEEK4, &H100_DEEPSEEK4_DRAFTS] {
        let plans = plans_by(target);
        let (mut few, mut many) = (0, 0);
        for p in &plans.plans {
            let PlanRole::Serving(class) = &p.role else {
                let mixes = p.kernels.iter().filter(|k| k.contains("hyper_")).count();
                println!(
                    "MIXING {} {layers} layers {:?}: {mixes} units",
                    target.name, p.role
                );
                continue;
            };
            let count = |is: &dyn Fn(&str) -> bool| p.kernels.iter().filter(|k| is(k)).count();
            // By the catalog's names: in the first layer, between two halves, and behind the last
            // layer. `hyper_in_16_parts` and `hyper_in_4_parts` are of the launches by parts.
            let parts = if class.tokens > 1_664 {
                "_4_parts"
            } else {
                "_16_parts"
            };
            let first = count(&|k| k.contains("hyper_in") && !k.contains("_parts"));
            let first_by_parts = count(&|k| k.contains("hyper_in") && k.contains(parts));
            let one = count(&|k| k.contains("hyper_out_in") && !k.contains("_parts"));
            let by_parts = count(&|k| k.contains("hyper_out_in") && k.contains(parts));
            let last = count(&|k| k.contains("hyper_out") && !k.contains("hyper_out_in"));
            println!(
                "MIXING {} {layers} layers, {} rows: first {first} or {first_by_parts} by parts, {one} or {by_parts}, last {last}",
                target.name, class.tokens
            );
            let between = 2 * layers - 1;
            let want = if class.tokens > 32 {
                [0, 1, 0, between, 1]
            } else {
                [1, 0, between, 0, 1]
            };
            // Each card has a unit for its own rows, or one unit makes the one value on all.
            let units = if class.tokens >= SHARED_FROM { GPUS } else { 1 };
            assert_eq!(
                [first, first_by_parts, one, by_parts, last],
                want.map(|n| n * units),
                "{} rows",
                class.tokens
            );
            *(if class.tokens > 32 {
                &mut many
            } else {
                &mut few
            }) += 1;
        }
        assert!(
            few > 0 && many > 0,
            "{}: {few} plans up to 32 rows, {many} above",
            target.name
        );
    }
}

/// What the rule on names says of `d`: whether each port names the steps through which the graph
/// reads its node. The plan verifier asks it of every plan (`verify_plan`).
fn names_of(d: &DeploymentData) -> Option<Refusal> {
    match derive_expansions(&d.reference_graph, &d.cert, &mut 0) {
        Ok((nodes, lens)) => check_key_forms(d, &nodes, &lens, &mut 0).err(),
        Err(why) => Some(Refusal::of_graph(why)),
    }
}

/// **No served plan takes the drafter's attention with its values.** The drafter's kernel gives
/// every word of a block the rows of the whole block, those behind the word too, and its contract
/// says so: it counts them from the request's last word back. A step of a graph reads nothing
/// behind itself. The drafter's own plans claim no value, so nothing rests on it there. Here a
/// served graph has the operator, in the layers that see the window alone, and one such unit runs
/// the drafter's contract with its values. It is refused for its names, and taken where the same
/// rows are named from the first one that the word itself reads: nothing else is wrong with them.
#[test]
fn a_served_plan_with_the_drafters_attention_is_refused() {
    let p = read_by(&H100_DEEPSEEK4_DRAFTS);
    let mut d = p.deployment.clone();
    assert_eq!(names_of(&d), None);
    // The kept rows are its ports 2 to 4, of five. The drafter's contract with its values stands in
    // the list, run by no unit.
    let has = |c: &ContractData, id: &str| {
        c.inputs.len() == 5 && c.body.iter().any(|n| d.policy.ops[n.op as usize].id == id)
    };
    let block = d
        .contracts
        .iter()
        .find(|c| has(c, "coral/attend-block"))
        .expect("the drafter's contract")
        .clone();
    let q = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)))
        .expect("a plan that serves");
    let of = |c: ContractIx| &d.contracts[c.0 as usize];
    let window = |u: &UnitData| has(of(u.contract), "coral/attend-blocks");
    let u = d.plans[q]
        .units
        .iter()
        .position(window)
        .expect("a layer that sees the window alone");
    let (served, names) = (
        of(d.plans[q].units[u].contract).clone(),
        d.plans[q].units[u].binding.clone(),
    );
    // The served graph's operator is that of a block.
    let op = served.body[0].op;
    d.policy.ops[op as usize] = d.policy.ops[block.body[0].op as usize].clone();
    // The same rows, counted as in `counts`; `back`: named from the last word back, as the
    // contract's own guard has them: `lens[r] - 1 - j`.
    let asked = |counts: &ContractData, back: bool| {
        let (mut d, mut k, mut names) = (d.clone(), block.clone(), names.clone());
        // A drafter's plan counts the rows of a block by a parameter of its own.
        (k.body[0].op, k.items) = (op, served.items.clone());
        for x in 2..5 {
            k.inputs[x].members = counts.inputs[x].members.clone();
            // As many rows as the graph reads: 128, where a block and its window have 133. The
            // other cards' units read the same node.
            k.inputs[x].view.bounds[1] = served.inputs[x].view.bounds[1].clone();
            // That guard: such a word is there, and not in front of the request's first row. The
            // word that counts the rows alone says its place.
            let place = |g: &&AffineData| {
                g.words.len() == 2 && matches!(g.linear.terms[..], [(-1, VarData::Dim(1))])
            };
            let place = block.inputs[x]
                .view
                .guards
                .iter()
                .find(place)
                .expect("the guard that there is such a word");
            if back {
                names.inputs[x].index = place.clone();
                names.inputs[x].index.words.retain(|w| w.0 > 0);
                assert_eq!(
                    names.inputs[x].index.words.len(),
                    1,
                    "the length alone counts up"
                );
            }
        }
        d.plans[q].units[u].binding = names;
        d.plans[q].units[u].contract = ContractIx(d.contracts.len() as u64);
        d.contracts.push(k);
        d
    };
    let site = Site {
        plan: Some(q as u64),
        unit: Some(UnitIx(u as u64)),
        port: Some(2),
        ..Site::none()
    };
    let refused = Some(Refusal::Failed {
        rule: Rule::KeyForms,
        cause: PORT_KEY,
        site,
        values: vec![],
    });
    assert_eq!(
        names_of(&asked(&block, true)),
        refused,
        "as the drafter's contract says"
    );
    assert_eq!(
        names_of(&asked(&served, true)),
        refused,
        "counted as a served one, from the last word back"
    );
    assert_eq!(
        names_of(&asked(&served, false)),
        None,
        "from the first row that the word reads"
    );
}
