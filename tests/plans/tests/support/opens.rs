//! **What verified startup of a session refuses in a deployment, all of it** ([`refusals`]): each
//! check that it makes of the plans alone (`coral_runtime_execution::session::startup`,
//! `opened_plans`), asked by itself, also after another has refused. The path to the devices asks
//! more of the plans (`ReadyPath::check`): of that, its questions of the block tables are asked
//! here, who writes them and that every plan loads their words as the engine writes them. Verified
//! startup stops at the first. Left out is what needs more than the plans: the weights and their
//! limits (`check_startup`, `check_weight_limits`), and the host units' kernels
//! (`open_plan_hosts`). So this is not the one call that a session makes, and no GPU and no
//! checkpoint is behind its yes. Test code: it calls verified functions whose conditions only
//! proofs check.
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_execution::session::control::record_works::keep_launches;
use coral_runtime_execution::session::homes::pools::check_pools;
use coral_runtime_execution::session::homes::slots::check_staged;
use coral_runtime_execution::session::names::edges::check_edges;
use coral_runtime_execution::session::names::{
    pieces_read_by_tables::check_pieces, plan_takes::open_kind, served::check_stages,
    words::check_words,
};
use coral_runtime_execution::session::opened::check_leaf_lengths;
use coral_runtime_execution::session::opened_plans::host_free::check_host_free;
use coral_runtime_execution::session::opened_plans::left::places_and_left;
use coral_runtime_execution::session::opened_plans::olds::check_olds;
use coral_runtime_execution::session::opened_plans::outputs::{check_outputs, open_output};
use coral_runtime_execution::session::opened_plans::pages::{check_page_facts, check_pages, reads_pool};
use coral_runtime_execution::session::opened_plans::value_unit::{kind_made, unit_of};
use coral_runtime_execution::session::opened_plans::wide_tokens::check_has_wide_token;
use coral_runtime_execution::session::opened_plans::{
    check_orders, check_readbacks, open_params, buffer_part::check_buffer_parts,
    buffer_part::buffer_part_param_of,
};
use coral_runtime_execution::session::opened_rule::open_rule;
use coral_runtime_execution::session::startup::counts::{library_said, open_counts};
use coral_plan_analysis::event_tiles::list_events;
use coral_plan_ir::each_part::Sequential;
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::frame_names::kind::{runs_last_step, InvocationKind};
use coral_runtime_table_checks::served_list::{cells_of_stores, named_of};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::opened::open_plan;
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilder;
use coral_runtime_table_checks::staged_facts::record_leaves::leaf_places;
use coral_runtime_table_checks::staged_facts::record_open_backs::check_backs;
use coral_runtime_table_checks::staged_facts::record_open_stores::open_stores;
use coral_runtime_table_checks::staged_facts::record_uploads::{
    open_uploads, BlockUpload, BlockUploads, FactFrom,
};
use coral_runtime_table_checks::staged_facts::record_writer::plain::{
    check_facts_placed, check_first_on, open_plain_writer,
};
use coral_runtime_table_checks::staged_facts::record_writer::{open_block_writer, WriterFault};
use coral_runtime_table_checks::staged_facts::table_of::{
    check_caches_on, check_passes_on, check_stores_on,
};
use coral_runtime_table_checks::staged_facts::table_open::open_table;
use coral_runtime_table_checks::staged_facts::table_words::TableShape;
use coral_runtime_runner::host_units::{HostReadContent, PlanRead};
use coral_runtime_runner::runner::plan_events::events_of;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, LinearData, PlanData, VarData, WordData,
};
use coral_plan_ir::plugin::decode::{DecodeAt, DecodeSpec};
use coral_plan_devices::host_reads::{block_read_of, read_unit_of};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::group_inputs::check_no_group_read;
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_units::window_stages::check_windows_held;
use coral_plan_dataflow::fed_outputs_promised::check_fed_outputs_promised;
use coral_plan_dataflow::kept_picks::plan_keeps_outputs;
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::word_join::check_join_apart;
use coral_plan_dataflow::proposals::proposes_x;
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_plan_dataflow::stores::KeepsStores;
use coral_runtime_plugin::plugin::aux_inputs::check_formats;
use coral_runtime_plugin::plugin::StepRule;
use coral_test_plans::read::{ReadPlan, ReadPlans};
use coral_spec::model::value::WordKindData;
use std::fmt::Debug;
use vstd::prelude::Ghost;

/// What was refused, each with the plan it is of.
struct Said(Vec<String>);

impl Said {
    /// `r`, and its refusal in the list as `name` of `of`.
    fn ask<T, E: Debug>(&mut self, of: &str, name: &str, r: Result<T, E>) -> Option<T> {
        r.map_err(|why| self.0.push(format!("{of}, {name}: {why:?}")))
            .ok()
    }
}

/// `l` in words: `d` is a coordinate, `p` a parameter.
fn sum_of(l: &LinearData) -> String {
    let term = |(k, v): &(i64, VarData)| match v {
        VarData::Dim(d) => format!(" + {k} d{d}"),
        VarData::Param(p) => format!(" + {k} p{}", p.0),
        VarData::ItemDiv(_) | VarData::ItemMod(_) => format!(" + {k} of the item"),
    };
    format!(
        "{}{}",
        l.constant,
        l.terms.iter().map(term).collect::<String>()
    )
}

/// A sum of numbers and words, as it is read.
fn sum(x: &AffineData) -> String {
    let words = x
        .words
        .iter()
        .map(|(k, w)| format!(" + {k} b{}[{}]", w.buffer.0, sum_of(&w.index)));
    format!("{}{}", sum_of(&x.linear), words.collect::<String>())
}

/// **A fact that some numbers are all different, as it is read**, and whether it leaves out those
/// that are below 0, as that of the places of a step's rows does. Two such facts are one if they
/// read alike. `None`: another fact.
#[allow(dead_code, reason = "each test asks its own part of it")]
pub fn all_differ(a: &AssertData) -> Option<(String, bool)> {
    let AssertData::Distinct {
        bounds,
        guards,
        value,
        ..
    } = a
    else {
        return None;
    };
    let bounds: Vec<_> = bounds.iter().map(sum_of).collect();
    let (guards, value): (Vec<_>, _) = (guards.iter().map(sum).collect(), sum(value));
    let of_places = guards == [value.clone()];
    let said = format!("over {bounds:?}, where {guards:?} >= 0: no two of {value} are equal");
    Some((said, of_places))
}

/// The first entry facts of `plan` that read the word at byte `at` of buffer `buffer`, whatever
/// else they read: what a table is whose words nobody writes.
fn facts_of_word(plan: &PlanData, buffer: u64, at: usize) -> Vec<String> {
    let there = |w: &WordData| {
        let width = match w.kind {
            WordKindData::U8 => 1,
            WordKindData::U32 | WordKindData::I32 => 4,
            WordKindData::U64 | WordKindData::I64 => 8,
        };
        w.buffer.0 == buffer
            && usize::try_from(w.index.constant).is_ok_and(|from| from * width == at)
    };
    let of = |a: &AssertData| {
        let AssertData::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = a
        else {
            return None;
        };
        if !guards
            .iter()
            .chain([conclusion])
            .flat_map(|x| &x.words)
            .any(|(_, w)| there(w))
        {
            return None;
        }
        let (bounds, guards): (Vec<_>, Vec<_>) = (
            bounds.iter().map(sum_of).collect(),
            guards.iter().map(sum).collect(),
        );
        Some(format!(
            "over {bounds:?}, where {guards:?}: {} >= 0",
            sum(conclusion)
        ))
    };
    plan.entry.iter().filter_map(of).take(8).collect()
}

/// The bytes of an entry of a block table.
const ENTRY: u64 = 4;

/// **The block tables of `p`'s stores, each opened as a session opens it** (`open_tables`): with
/// the plans that the builder made to write it, and as many rows as the longest of them writes. A
/// table has a plan for each length of a run up to all its rows. Then the caches of `d`, each on
/// its own store's table and over its own store's pages. `None`: a table did not open, so no plan
/// can be held against it.
fn tables_of(
    said: &mut Said,
    p: &ReadPlans,
    d: &DeploymentData,
    load: usize,
) -> Option<Vec<TableShape>> {
    let all = "the deployment";
    let stores = &p.built.stores;
    let events = said.ask(
        all,
        "the events' lists",
        list_events(d, &Sequential, &mut 0),
    )?;
    if stores.is_empty() {
        said.ask(
            all,
            "no block table",
            open_table(d, None, load, &events, &mut 0),
        )?;
    }
    let mut tables = Vec::with_capacity(stores.len());
    for s in stores {
        let name = &format!("block table {}", s.table);
        let runs = |(q, o): (usize, &ReadPlan)| match &o.role {
            PlanRole::Update { table, rows } if *table == s.table => Some((q, *rows)),
            _ => None,
        };
        let (writes, lengths): (Vec<usize>, Vec<u64>) =
            p.plans.iter().enumerate().filter_map(runs).unzip();
        let rows = said.ask(
            all,
            name,
            lengths.into_iter().max().ok_or("no plan writes it"),
        )?;
        let width = (s.table_bytes / (ENTRY * rows)) as usize;
        let table = BlockTable::open(s.units as u32, rows as usize, width)
            .ok_or("its numbers make no table");
        let table = said.ask(all, name, table)?;
        let updates = said.ask(
            all,
            name,
            open_table(d, Some((&writes, &table)), load, &events, &mut 0),
        )?;
        let buffers = updates[0].copies.iter().map(|c| c.table).collect();
        tables.push(TableShape {
            buffers,
            rows: rows as usize,
            width,
        });
    }
    let caches = said.ask(all, "caches", caches_of(d, &mut 0))?;
    // A store's table stands where the store does.
    let of: Vec<usize> = p.built.store_of.iter().map(|s| *s as usize).collect();
    said.ask(
        all,
        "the caches' tables",
        check_caches_on(d, &caches, &of, &tables, &events, &mut 0),
    );
    let pools: Vec<_> = caches
        .into_iter()
        .zip(&of)
        .map(|(c, s)| (c, stores[*s].units as u32))
        .collect();
    said.ask(all, "the caches' pages", check_pools(d, &pools));
    Some(tables)
}

/// Of `tables`, those of `p`'s stores, the one by which a plan that only proposes finds its rows:
/// that of the store that says it has them.
fn of_passes<'a>(p: &ReadPlans, tables: &'a [TableShape]) -> &'a TableShape {
    const NONE: &TableShape = &TableShape {
        buffers: vec![],
        rows: 0,
        width: 0,
    };
    p.built
        .stores
        .iter()
        .zip(tables)
        .find(|(s, _)| s.pass_rows)
        .map_or(NONE, |(_, t)| t)
}

/// **Each check of verified startup that refuses `d`, whose plans are those of `p`, for a server
/// with library `L` and step rule `R`**, with what it says. One that needs what another check gives
/// is not asked where that one refuses.
///
/// # Errors
/// The deployment has no key forms or no load plan, so that nothing can be asked.
#[allow(dead_code, reason = "each test asks its own part of it")]
pub fn refusals<L: SessionLibrary, R: StepRule<L::Ops>, I>(
    p: &ReadPlans,
    d: &DeploymentData,
) -> Result<Vec<String>, String>
where
    L::Decodes: DecodeAt<L::Ops, R, I>,
{
    facts_of_blocks::<L, R, I>(p, d, None).map(|(said, _)| said)
}

/// **How the start has each fact that the copies of a plan's block state** ([`facts_of_blocks`]).
#[allow(dead_code, reason = "each test asks its own part of it")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Has {
    /// By a law of who writes the block's tables, matched once: no step looks at a word for it.
    ByLaw,
    /// No law gives it: every step works it out on its finished block, and is refused if it is
    /// false.
    AskedEachStep,
    /// The copy itself gives it, or the block table.
    OfTheCopy,
}

/// The facts of the block of plan `plan`, or why it has no block.
#[allow(dead_code, reason = "each test asks its own part of it")]
pub struct BlockFacts {
    pub plan: usize,
    pub facts: Result<Vec<(AssertData, Has)>, String>,
}

/// [`refusals`], and for each plan of batch tokens how the start has the facts of its block: from
/// the list that `BlockBuilder::open` gives back. `only`: that plan alone. A plugin's writer is not
/// asked, so the facts of its tables count as asked here.
///
/// # Errors
/// As [`refusals`].
pub fn facts_of_blocks<L: SessionLibrary, R: StepRule<L::Ops>, I>(
    p: &ReadPlans,
    d: &DeploymentData,
    only: Option<usize>,
) -> Result<(Vec<String>, Vec<BlockFacts>), String>
where
    L::Decodes: DecodeAt<L::Ops, R, I>,
{
    let mut blocks = vec![];
    let text = |e: &dyn Debug| format!("{e:?}");
    let (names, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).map_err(|e| text(&e))?;
    let forms = check_key_forms(d, &names, &t, &mut 0).map_err(|e| text(&e))?;
    let keys = &forms.parts;
    let load = p
        .plans
        .iter()
        .position(|x| matches!(x.role, PlanRole::Load))
        .ok_or("no load plan")?;
    let codecs = L::formats(d).ok_or("a codec row without a format")?;
    let mut said = Said(vec![]);
    let all = "the deployment";

    let links = <R as DecodeSpec<L::Ops>>::links_exec(&d.policy.decode[0].attributes);
    said.ask(all, "formats", check_formats(&links));
    if !links
        .aux_input_kinds
        .iter()
        .any(|b| b.places.as_ref().is_some_and(|x| x.together))
    {
        said.ask(
            all,
            "a read of a group",
            check_no_group_read(&d.reference_graph),
        );
    }
    said.ask(all, "windows", check_windows_held(d, &links, &mut 0));
    if let Some(f) = links.feed {
        said.ask(all, "the join of the token", check_join_apart(d, &links));
        let fed = [NodeIdData {
            base: f.from,
            sub: 0,
        }];
        let promised = check_fed_outputs_promised::<L::Ops, L::Codecs>(d, &fed, &mut 0);
        said.ask(all, "the token of a later step", promised);
    }
    said.ask(all, "edges", check_edges(d, keys, &links, load));
    // The servers' input row is one number for each token.
    let mut wide = false;
    if let Some((rule, _)) = said.ask(all, "the rule", open_rule::<L, R, I>(d)) {
        said.ask(
            all,
            "leaf lengths",
            check_leaf_lengths::<L::Ops, R>(d, &rule, &links, &[]),
        );
        wide = check_has_wide_token::<L::Ops, R>(&rule);
    }
    let pool = reads_pool(d);
    let buffer_part = said
        .ask(all, "the buffer part", buffer_part_param_of(d))
        .flatten();
    said.ask(
        all,
        "buffer parts",
        check_buffer_parts(d, load, buffer_part),
    );
    let tables = tables_of(&mut said, p, d, load);
    let cells = cells_of_stores::<<L as SessionLibrary>::Kinds>(d, keys);
    let counting = library_said::<L::Ops, L::Codecs>(d, &codecs, Ghost::assume_new());

    let wanted = |(q, _): &(usize, &PlanData)| only.is_none_or(|one| one == *q);
    for (q, plan) in d.plans.iter().enumerate().filter(wanted) {
        let of = &format!("plan {q}, {:?}", p.plans[q].role);
        let runs = matches!(p.plans[q].role, PlanRole::Serving(_) | PlanRole::Using(_));
        let facts = said.ask(
            of,
            "entry facts",
            open_plan(
                &plan.entry,
                &d.reference_graph,
                &codecs,
                Ghost::assume_new(),
            ),
        );
        said.ask(of, "host free", check_host_free(d, q));

        // What verified startup asks of the events, with the host units that read an answer.
        let read = |(x, a): (usize, &AssertData)| {
            let AssertData::Stores { view, .. } = a else {
                return None;
            };
            read_unit_of(d, q, view, &mut 0).map(|(unit, _)| (unit, HostReadContent::Fact(x)))
        };
        let mut reads: Vec<PlanRead> = plan.exit.iter().enumerate().filter_map(read).collect();
        // A plan that only proposes says no value, and hands out a block that no fact names.
        if proposes_x(d, q, &mut 0) {
            let block = |u: &usize| block_read_of(d, q, *u, &mut 0).is_some();
            reads.extend(
                (0..plan.units.len())
                    .filter(block)
                    .map(|u| (u, HostReadContent::Bytes)),
            );
        }
        said.ask(of, "orders", check_orders(d, q, &reads));
        let events = said.ask(of, "events", events_of(d, q, &reads));
        if let Some(events) = &events {
            said.ask(of, "launches", keep_launches(d, q, events));
            said.ask(of, "staged", check_staged(plan, &events.events));
        }

        let one = said.ask(
            of,
            "its parameters' names",
            runs_last_step(plan).ok_or("of no kind"),
        );
        let Some(kind) =
            one.and_then(|one| said.ask(of, "its kind", open_kind(d, keys, q, load, one)))
        else {
            continue;
        };
        // The steps are of one kind and no other plan is of it; so are the plans that compute a
        // value.
        let (steps, value) = (
            matches!(kind, InvocationKind::Tokens),
            matches!(kind, InvocationKind::TakesValue),
        );
        if (steps, value) != (runs, matches!(p.plans[q].role, PlanRole::Value(_))) {
            said.ask::<(), _>(of, "its kind", Err(kind));
        }
        let copies = matches!(kind, InvocationKind::Copies);
        if let Some(events) = &events {
            said.ask(
                of,
                "readbacks",
                check_readbacks(d, q, &reads, events, copies),
            );
        }
        let (now, by) = ((kind, reads.as_slice()), Ghost::assume_new());
        said.ask(
            of,
            "counts",
            open_counts::<()>(d, q, &counting, now, Ghost::assume_new(), by, &mut 0),
        );
        if copies {
            said.ask(of, "olds", check_olds(d, q));
        }
        said.ask(of, "what it makes", kind_made(d, q, kind));
        if value && plan_keeps_outputs(d, q, &mut 0) {
            said.ask::<(), _>(
                of,
                "kept outputs",
                Err("a plan that computes a value keeps an output"),
            );
        }
        if open_output(d, &links, q, kind).is_some() != steps {
            said.ask::<(), _>(
                of,
                "output",
                Err("an answer without a step, or a step without one"),
            );
        }

        let Some(places) = said.ask(
            of,
            "places",
            places_and_left::<<L as KeepsStores>::Stores>(
                d,
                q,
                !value,
                &mut CopyChains::of_plan(d, q),
                &mut 0,
            ),
        ) else {
            continue;
        };
        let named = named_of::<<L as SessionLibrary>::Kinds>(d, keys, q, &cells);
        let Some(places) = said.ask(
            of,
            "stores",
            open_stores(
                d,
                q,
                places,
                named,
                keys.token_count_param,
                &mut CopyChains::of_plan(d, q),
                &mut 0,
            ),
        ) else {
            continue;
        };
        if !copies {
            said.ask(
                of,
                "words",
                check_words(d, q, &places, &mut CopyChains::of_plan(d, q)),
            );
        }
        if let Some(tables) = &tables {
            let found = match kind {
                InvocationKind::Proposes => check_passes_on(&places.cells, of_passes(p, tables)),
                _ => check_stores_on(&places.cells, tables),
            };
            said.ask(of, "its tables", found);
        }
        let (recurrent_states, of_copies) = (places.recurrent_states.as_slice(), &places.copies);
        if steps {
            said.ask(of, "backs", check_backs(d, q, recurrent_states, of_copies));
            said.ask(
                of,
                "pieces",
                check_pieces(d, q, &links, recurrent_states, of_copies),
            );
        } else if let Some(store) = recurrent_states.iter().position(Option::is_some) {
            said.ask::<(), _>(
                of,
                "stores",
                Err(format!(
                    "a table of store {store} in a plan without a batch"
                )),
            );
        }
        said.ask(
            of,
            "page facts",
            check_page_facts(d, q, &places, kind, pool),
        );
        said.ask(
            of,
            "stages",
            check_stages(forms.plans.get(q), &links, kind, places.every_step),
        );
        said.ask(
            of,
            "outputs",
            check_outputs(d, &links, q, kind, &places.picks, keys.token_count_param),
        );

        // The number of a record that computes a value is the unit that its plan's own facts name.
        let number = if value {
            said.ask(of, "its unit", unit_of(d, q))
        } else {
            buffer_part
        };
        let Some(params) = said.ask(
            of,
            "parameters",
            open_params(plan, keys, &places, kind, number),
        ) else {
            continue;
        };
        if params.is_some() != (steps || value) {
            said.ask::<(), _>(of, "parameters", Err("those of another kind of plan"));
        }
        if !check_pages(d, q, pool, params.is_some() && !value) {
            said.ask::<(), _>(of, "pages", Err("it reads no page of the pool"));
        }
        let mut listed = None;
        if params.is_some() || matches!(kind, InvocationKind::Proposes) {
            let uploads = said.ask(
                of,
                "uploads",
                open_uploads(d, q, &places, &mut CopyChains::of_plan(d, q), &mut 0),
            );
            if let (InvocationKind::Proposes, Some(uploads), Some(tables)) =
                (kind, &uploads, &tables)
            {
                said.ask(
                    of,
                    "its uploads' table",
                    check_facts_placed(uploads, of_passes(p, tables)),
                );
            }
            if let (InvocationKind::Proposes, Some(uploads)) = (kind, &uploads) {
                let input = token_links_exec(&d.policy.decode[0].attributes).input_node;
                let writer = said.ask(
                    of,
                    "its plain writer",
                    open_plain_writer(d, q, &places, uploads, input, wide, &mut 0),
                );
                if let (Some(w), Some(tables)) = (writer, &tables) {
                    said.ask(
                        of,
                        "the pages of its first rows",
                        check_first_on(&w.first, of_passes(p, tables)),
                    );
                }
            }
            listed = uploads;
        }
        if let (Some(params), Some(facts)) = (&params, &facts) {
            let writer = open_block_writer(d, q, &places, facts);
            if let (Ok(w), Some(list)) = (&writer, &listed) {
                let list: &[_] = list;
                let u = BlockUploads {
                    contracts: &d.contracts,
                    list,
                };
                let opened = BlockBuilder::<L::Writer>::open(
                    w,
                    &places,
                    facts,
                    &plan.entry,
                    (&params.names, params.base.len(), &[]),
                    &leaf_places(&plan.entry, facts),
                    (&u, None),
                );
                let facts = opened.map_err(|why| text(&why)).map(|b| {
                    let first = list.iter().enumerate().filter(|(_, x)| x.like.is_none());
                    let stated = |(x, up): (usize, &_)| facts_of(d, b.asked(), x, up);
                    first.flat_map(stated).collect()
                });
                blocks.push(BlockFacts { plan: q, facts });
            }
            let why = writer.map(|_| ()).map_err(|why| match why {
                WriterFault::Unwritten { buffer, at } => (why, facts_of_word(plan, buffer.0, at)),
                _ => (why, vec![]),
            });
            said.ask(of, "block writer", why);
        }
    }
    Ok((said.0, blocks))
}

/// The facts of upload `up`, number `x` of its plan, each with how the start has it.
fn facts_of(
    d: &DeploymentData,
    asked: &[(usize, usize)],
    x: usize,
    up: &BlockUpload,
) -> Vec<(AssertData, Has)> {
    let has = |i: usize| match up.from[i] {
        _ if asked.contains(&(x, i)) => Has::AskedEachStep,
        FactFrom::Block => Has::ByLaw,
        FactFrom::Copy | FactFrom::Table(_) => Has::OfTheCopy,
    };
    let stated = &d.contracts[up.contract].events[0].int_post;
    let of = |(i, fact): (usize, &AssertData)| (fact.clone(), has(i));
    stated.iter().enumerate().map(of).collect()
}
