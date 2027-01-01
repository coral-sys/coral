//! For plans that copy pages and states between the card and the host's memory (`add_moves`): the
//! deployment with one such plan, and what **every** check of `verify_plan` says of it.
//! `verify_plan` ends at the first refusal, and a check that does not know such plans may stand
//! before others that are to refuse a wrong one.
use std::sync::Arc;
use coral_plan_ir::each_part::Sequential;
use coral_test_plans::listed::lists_of;
use coral_test_plans::read::checked;
use coral_planner_lm::plan::frame::{Home, Homes};
use coral_planner_lm::plan::{
    add_moves, MoveError, MoveParams, PlanOut, PlanRole, Plans, TransferDirection,
};
use coral_runtime_execution::session::control::StoreShape;
use coral_runtime_execution::session::path::open::copies::{open_copies, CopyPlans};
use coral_runtime_execution::session::path::open::host_cache::{
    build_host_cache_kinds, HostCacheRequest,
};
use coral_runtime_execution::session::opened_plans::copy_stream_eligible::check_copy_stream;
use coral_runtime_execution::session::opened_plans::olds::check_olds;
use coral_runtime_execution::session::path::open::offload_layout::HostCacheLayout;
use coral_runtime_execution::session::path::open::offload_plans::{
    RestorePlan, HostCacheRead, OffloadedPage, PagePlans,
};
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_runtime_execution::session::path::take::{PlanTakes, SlotTake};
use coral_runtime_runner::runner::plan_events::sources::PlanSources;
use coral_runtime_runner::runner::plan_events::work::plan_work;
use coral_runtime_runner::runner::plan_events::{Doing, PlanOwner};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::refusal::Refusal;
use coral_plan_devices::{
    aligned, capture, comms_whole, copy, devices, host_one, host_reads, host_static, joints_plain,
    outputs, post_launch,
};
use coral_plan_analysis::{hb, int_params, reach_sound};
use coral_plan_units::key_forms::KeyParts;
use coral_graph_rewrites::derived::{LensData, NodesData};
use coral_graph_rewrites::derived;
use coral_plan_units::{key_plans, operands_within, static_bindings, value_cells};
use coral_plan_verifier::more_asked::AskedOfUnits;
use coral_plan_dataflow::restore_params::restore_params;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_dataflow::stores::StoreList;
use coral_plan_dataflow::{
    closed_block_reads, copied_facts, entry_kinds, host_copies, kept_cells_check, page_copies,
    kept_named, kept_state_check, kept_states, kept_picks, kept_buffer_parts, kept_stated,
    kept_whole, param_parts, proposals, reach_int, kept_cache_writes, values,
};
use coral_plan_verifier::{
    accesses_in_frame, conflicts_ordered, int_carry, joints_ordered, only_upload,
};
use coral_plan_schema::data::DeploymentWire;
use std::time::{Duration, Instant};
use vstd::prelude::Ghost;

/// A deployment with one plan that copies.
#[derive(Clone)]
pub struct Moving {
    /// The deployment, whose last plan is the one.
    pub d: DeploymentWire,
    /// Its number.
    pub at: usize,
    /// Its parameters.
    pub params: MoveParams,
    /// What its buffers are for.
    pub homes: Homes,
}

/// What a plan copies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum What {
    /// So many pages of the first store of pages.
    Pages(u64),
    /// A unit of the first store of states.
    State,
}

/// `plans` with the one plan that copies `what` this way.
///
/// # Errors
/// The builder refuses.
pub fn moving(mut plans: Plans, what: What, way: TransferDirection) -> Result<Moving, MoveError> {
    let before = plans.plans.len();
    let pages = if let What::Pages(n) = what { n } else { 1 };
    add_moves(&mut plans, &[pages], &[pages])?;
    let is = |r: &PlanRole| match r {
        PlanRole::MovesPages {
            store: 0,
            direction: w,
            params,
            ..
        } if what != What::State && *w == way => Some(*params),
        PlanRole::MovesState {
            store: 0,
            direction: w,
            params,
        } if what == What::State && *w == way => Some(*params),
        _ => None,
    };
    let (q, params) = plans
        .plans
        .iter()
        .enumerate()
        .find_map(|(q, o)| Some((q, is(&o.role)?)))
        .ok_or(MoveError::NoPages)?;
    let mut d = plans.deployment;
    let one = d.plans.swap_remove(q);
    d.plans.truncate(before);
    d.plans.push(one);
    Ok(Moving {
        d,
        at: before,
        params,
        homes: plans.plans.swap_remove(q).homes,
    })
}

/// A check by name, what it says no to, and how long it took.
pub type Said = (&'static str, Option<No>, Duration);

/// `plans` with every plan that copies: out in each size of `out`, back one page at a time, and a
/// state both ways. What the checks of kept values say of the whole deployment: the plan and the
/// cause of each no, by the check's name.
///
/// # Errors
/// The builder refuses.
///
/// # Panics
/// A unit that the builder made copies positions that no fact of its plan's start counts: verified
/// startup would refuse it.
#[allow(
    clippy::result_large_err,
    reason = "a test: a check returns the crate's Refusal"
)]
pub fn kept_both_ways(
    mut plans: Plans,
    out: &[u64],
    change: impl Fn(&mut Plans),
) -> Result<Vec<Said>, MoveError> {
    add_moves(&mut plans, out, &[1])?;
    let d = checked(&plans.deployment);
    assert_eq!(
        (0..d.plans.len()).find_map(|q| Some((q, check_olds(&d, q).err()?))),
        None,
        "a plan and its unit"
    );
    change(&mut plans);
    let d = checked(&plans.deployment);
    type Check = fn(&DeploymentData, &mut u64) -> Result<(), Refusal>;
    let checks: [(&str, Check); 5] = [
        ("writes", |d, n| {
            kept_cache_writes::check_cache_writes(d, &lists_of(d), &Sequential, n)
        }),
        ("pages", |d, n| {
            kept_cells_check::check_kept_cells(d, &Sequential, n)
        }),
        ("copies", page_copies::check_copies),
        ("states", kept_states::check_states_and_copies),
        ("whole", host_copies::check_copies_whole),
    ];
    let one = |(name, check): (&'static str, Check)| {
        let start = Instant::now();
        let said = check(&d, &mut 0);
        (name, said.err().map(no), start.elapsed())
    };
    Ok(checks.into_iter().map(one).collect())
}

/// The pieces of a place, each as its GPU (a row of the device table), the buffer on that card and
/// the bytes of a unit there.
type Pieces = Vec<(u64, u64, i64)>;

/// **Whether a place in the host's memory is cut as the plans that copy cut a page or a state.**
/// The session's startup orders the pieces of a kind as the plans' own facts name them, and the
/// n-th buffer of such a plan on a GPU gets the slot of the n-th piece there; a piece that no fact
/// names, a draft model's, stands behind them. For each store of pages and then the states: the
/// pieces in startup's order, and those of the plan that takes one out.
///
/// # Errors
/// The plans say their caches or their states in no form that a session opens.
pub fn pieces_both(plans: &Plans) -> Result<Vec<(Pieces, Pieces)>, String> {
    let d = checked(&plans.deployment);
    let gpu = |q: usize, b: u64| {
        let f = &d.plans[q].frame;
        f.allocs[f.buffers[b as usize].alloc as usize].device
    };
    // By GPU, as verified startup does it, each buffer once.
    let sorted = |all: Pieces| {
        let mut one: Pieces = vec![];
        all.into_iter().for_each(|x| {
            if !one.contains(&x) {
                one.push(x)
            }
        });
        one.sort_by_key(|(gpu, ..)| *gpu);
        one
    };
    let out = |q: usize| -> Pieces {
        let of = |u: &coral_plan_ir::data::UnitData| {
            let read = &d.contracts[u.contract.0 as usize].events[0].reads[0];
            let b = read.cells[0].buffer.0;
            (gpu(q, b), b, read.bounds[0].constant)
        };
        sorted(d.plans[q].units.iter().map(of).collect())
    };
    let caches = kept_cache_writes::caches_of(&d, &mut 0).map_err(|e| format!("{e:?}"))?;
    let mut recurrent_states: Pieces = vec![];
    for q in 0..d.plans.len() {
        let words = kept_states::words_of_plan_x(&d, q);
        for a in d.plans[q]
            .entry
            .iter()
            .filter(|a| kept_states::about_state_x(a, false))
        {
            let c = words
                .as_ref()
                .and_then(|t| kept_state_check::state_fact_x(a, t, None))
                .ok_or("a state in no form")?;
            recurrent_states.push((
                gpu(q, c.layout.pool.0),
                c.layout.pool.0,
                c.layout.page_bytes,
            ));
        }
    }
    let recurrent_states = sorted(recurrent_states);
    let mut all = vec![];
    for (q, o) in plans.plans.iter().enumerate() {
        match &o.role {
            PlanRole::MovesPages {
                direction: TransferDirection::Offload,
                pages: 1,
                ..
            } => {
                let of = out(q);
                // The caches of the store: those in the plan's buffers.
                let ours = caches
                    .iter()
                    .filter(|c| of.iter().any(|(_, b, _)| *b == c.layout.pool.0));
                let said = ours.map(|c| {
                    (
                        gpu(0, c.layout.pool.0),
                        c.layout.pool.0,
                        c.layout.page_bytes,
                    )
                });
                let unsaid = of
                    .iter()
                    .filter(|(_, b, _)| caches.iter().all(|c| c.layout.pool.0 != *b));
                all.push((sorted(said.chain(unsaid.copied()).collect()), of));
            }
            PlanRole::MovesState {
                direction: TransferDirection::Offload,
                ..
            } => all.push((recurrent_states.clone(), out(q))),
            _ => {}
        }
    }
    Ok(all)
}

/// What a record of plan `q` takes: a slot for each copy between the host and a card, the uploads
/// first, in the order of the plan's events, as verified startup lists them.
fn takes(d: &DeploymentData, q: usize) -> PlanTakes {
    let f = &d.plans[q].frame;
    let one = |buffer: u64, row: &PlanOwner, read: bool| {
        let a = &f.allocs[f.buffers[buffer as usize].alloc as usize];
        let PlanOwner::Device(gpu) = *row else {
            return None;
        };
        Some(SlotTake {
            gpu,
            host: a.device,
            buffer,
            len: a.tiles[0].constant as u64,
            is_outbox: read,
        })
    };
    let events = plan_work(d, q)
        .map(|(_, all)| all.events)
        .unwrap_or_default();
    let of = |back: bool| {
        events.iter().filter_map(move |e| match e.doing {
            Doing::Upload { buffer, .. } if !back => one(buffer, &e.owner, false),
            Doing::Read { buffer } if back => one(buffer, &e.owner, true),
            _ => None,
        })
    };
    let from = PlanSources {
        of: vec![],
        slots: vec![],
        outboxes: vec![],
        inputs: vec![],
    };
    PlanTakes {
        read_sources: from,
        host: 0,
        takes: of(false).chain(of(true)).collect(),
        leaves: vec![],
    }
}

/// By store of pages in the session's order, which is the model's: its place among the plans'
/// stores, which is the number of its block table too.
fn tables_of(plans: &Plans) -> Vec<usize> {
    let mut all: Vec<usize> = (0..plans.stores.len()).collect();
    all.sort_by_key(|t| plans.stores[*t].store);
    all
}

/// Whether verified startup sends the copies of the deployment `d` of `plans` to the copy stream
/// (`copy_stream_eligible::check_copy_stream`).
pub fn copies_use_copy_stream(plans: &Plans, d: &DeploymentData) -> bool {
    let kind = |o: &PlanOut| match o.role {
        PlanRole::Load => InvocationKind::Load,
        PlanRole::Update { .. } => InvocationKind::Update,
        PlanRole::Serving(_) | PlanRole::Using(_) => InvocationKind::Tokens,
        PlanRole::Value(_) => InvocationKind::TakesValue,
        PlanRole::Proposes { .. } => InvocationKind::Proposes,
        PlanRole::MovesPages { .. } | PlanRole::MovesState { .. } => InvocationKind::Copies,
    };
    let kinds: Vec<_> = plans.plans.iter().map(kind).collect();
    check_copy_stream(d, &kinds).is_ok()
}

/// What a session's startup reads of the plans that copy (`open_copies`), with host cache places.
fn opened_copies<L: SessionLibrary>(
    d: &DeploymentData,
    plans: &Plans,
    parts: &KeyParts,
) -> Result<CopyPlans, String> {
    let (homes, of) = place_allocation_ranges(d).map_err(|e| format!("{e:?}"))?;
    let caches = kept_cache_writes::caches_of(d, &mut 0).map_err(|e| format!("{e:?}"))?;
    let pools: Vec<_> = caches.into_iter().map(|c| (c, 1)).collect();
    let tables = tables_of(plans);
    let shape = |t: &usize| StoreShape {
        units: 1,
        reserved_pages: 0,
        parts: 1,
        rows: 1,
        width: 1,
        cells: 1,
        table: Some(*t),
        pass_rows: false,
    };
    let of_cache = |t: &u64| {
        tables
            .iter()
            .position(|x| *x as u64 == *t)
            .ok_or("a cache of no store")
    };
    let stores = (
        tables.iter().map(shape).collect(),
        plans
            .store_of
            .iter()
            .map(of_cache)
            .collect::<Result<Vec<_>, _>>()?,
    );
    let windows = tables
        .iter()
        .map(|t| plans.stores[*t].back.is_some())
        .collect();
    let ask = HostCacheRequest {
        pages: vec![1; tables.len()],
        windows,
        recurrent_states: 1,
        max_pages_each_way: 1,
    };
    let copies: Vec<bool> = plans
        .plans
        .iter()
        .map(|o| {
            matches!(
                o.role,
                PlanRole::MovesPages { .. } | PlanRole::MovesState { .. }
            )
        })
        .collect();
    let takes: Vec<PlanTakes> = (0..d.plans.len()).map(|q| takes(d, q)).collect();
    let kinds = build_host_cache_kinds(d, &of, &pools, (&stores.1, tables.len()), &ask)
        .map_err(|e| format!("{e:?}"))?;
    let layout = HostCacheLayout {
        takes: &takes,
        kinds: &kinds,
        homes: &homes,
        windows: &ask.windows,
    };
    let over = (parts, Ghost::assume_new());
    open_copies::<L>(d, &copies, &pools, &stores, over, layout, &mut 0)
        .map_err(|e| format!("{e:?}"))
}

/// **The plans of a transfer that a session picks of `plans`** with every plan that copies, out in
/// each size of `out` and back one page at a time (`open_copies`): how many pages the plans out
/// take, store by store in the session's order, whether each that brings a page back is the one
/// that the builder made for it, and the same of the two of a state.
///
/// # Errors
/// The builder refuses, or verified startup's look does, by its own name.
pub fn offload_plans<L: SessionLibrary>(
    plans: Plans,
    out: &[u64],
) -> Result<(Vec<usize>, bool, Option<bool>), String> {
    offload_plans_changed::<L>(plans, out, |_| ())
}

/// The same after `change`, a fault of the builder in the plans.
///
/// # Errors
/// As `offload_plans`.
pub fn offload_plans_changed<L: SessionLibrary>(
    mut plans: Plans,
    out: &[u64],
    change: impl Fn(&mut Plans),
) -> Result<(Vec<usize>, bool, Option<bool>), String> {
    add_moves(&mut plans, out, &[1]).map_err(|e| format!("{e:?}"))?;
    change(&mut plans);
    offload_plans_of::<L>(&plans, &checked(&plans.deployment))
}

/// `offload_plans` of `plans` that has the plans that copy already, with its deployment `d` as the
/// checked crates read it.
///
/// # Errors
/// Verified startup's look refuses, by its own name.
pub fn offload_plans_of<L: SessionLibrary>(
    plans: &Plans,
    d: &DeploymentData,
) -> Result<(Vec<usize>, bool, Option<bool>), String> {
    let (ns, t) = derived::derive_expansions(&d.reference_graph, &d.cert, &mut 0)
        .map_err(|e| format!("{e:?}"))?;
    let parts = key_plans::check_key_forms(d, &ns, &t, &mut 0)
        .map_err(|e| format!("{e:?}"))?
        .parts;
    let copying = opened_copies::<L>(d, plans, &parts)?;
    let t = copying
        .offload_plans()
        .ok_or("startup found no trips, and said nothing")?;
    let role = |q: usize| &plans.plans[q].role;
    // The builder numbers the stores of a copy as the plans do, by their tables.
    let of = |table: usize, q: usize, w: TransferDirection| matches!(role(q), PlanRole::MovesPages { store, direction: way, .. } if *store == table as u64 && *way == w);
    let ours = |p: &PagePlans| {
        of(p.table, p.restore.plan, TransferDirection::Restore)
            && p.offload
                .iter()
                .all(|o| of(p.table, o.plan, TransferDirection::Offload))
    };
    let one = |p: &PagePlans| matches!(role(p.restore.plan), PlanRole::MovesPages { pages: 1, .. });
    let back = t.pages.iter().all(|p| ours(p) && one(p))
        && t.pages.iter().map(|p| p.table).eq(tables_of(plans));
    let state = |way: TransferDirection, q: usize| matches!(role(q), PlanRole::MovesState { direction: w, .. } if *w == way);
    let recurrent_states = t.recurrent_states.as_ref().map(|(o, b)| {
        state(TransferDirection::Offload, *o) && state(TransferDirection::Restore, b.plan)
    });
    // Of each page that a plan out takes, the way back has a slot for each of its own copies: that
    // of the same region of the same page.
    let place = |q: usize, b: u64| {
        plans.plans[q]
            .homes
            .iter()
            .find(|(_, _, x)| x.0 == b)
            .map(|(rank, h, _)| (rank, h))
    };
    let own = |b: &RestorePlan, l: &OffloadedPage, r: &HostCacheRead| match (
        place(b.plan, r.buffer),
        place(l.plan, r.offload_buffer),
    ) {
        (
            Some((to, Home::HostCache { region, .. })),
            Some((of, Home::HostCache { page, region: left })),
        ) => (to, region) == (of, left) && *page == u64::from(l.page),
        _ => false,
    };
    let units = |b: &RestorePlan| plans.deployment.plans[b.plan].units.len();
    let reads = |b: &RestorePlan| {
        b.offloaded_pages
            .iter()
            .all(|l| l.reads.len() == units(b) && l.reads.iter().all(|r| own(b, l, r)))
    };
    let whole = t.pages.iter().all(|p| reads(&p.restore));
    // What a record of each such plan writes for a parameter that it says nothing of itself
    // (`rest`) lies in the plan's ranges: the pools' sizes are numbers there, not 0, and the path
    // refuses any other.
    let states_out = t.recurrent_states.as_ref().map(|(o, _)| *o);
    let outs = t
        .pages
        .iter()
        .flat_map(|p| &p.offload)
        .map(|o| o.plan)
        .chain(states_out)
        .filter_map(|q| Some((q, &copying.of_plan(q)?.rest)));
    let backs = t
        .pages
        .iter()
        .map(|p| &p.restore)
        .chain(t.recurrent_states.as_ref().map(|(_, b)| b))
        .map(|b| (b.plan, &b.rest));
    for (q, rest) in outs.chain(backs) {
        let ranges = &d.plans[q].frame.params;
        if rest.len() != ranges.len()
            || rest
                .iter()
                .zip(ranges)
                .any(|(n, (least, most))| n < least || n > most)
        {
            return Err(format!(
                "plan {q}: a record would write {rest:?}, out of {ranges:?}"
            ));
        }
    }
    Ok((
        t.pages
            .iter()
            .flat_map(|p| &p.offload)
            .map(|o| o.pages)
            .collect(),
        back && whole,
        recurrent_states,
    ))
}

/// How many plans of `plans` copy back, and of how many of them the check reads the three numbers
/// that the builder gave them (`restore_params`).
pub fn plans_back(plans: &Plans) -> (usize, usize) {
    let d = checked(&plans.deployment);
    let of = |(q, o): (usize, &PlanOut)| match &o.role {
        PlanRole::MovesPages {
            direction: TransferDirection::Restore,
            params,
            ..
        }
        | PlanRole::MovesState {
            direction: TransferDirection::Restore,
            params,
            ..
        } => {
            let read = restore_params(&d, q, &mut 0).map(|k| [k.device_unit, k.row, k.first]);
            Some(read == Some([params.device_unit.0, params.request_index.0, params.first.0]))
        }
        _ => None,
    };
    let right: Vec<bool> = plans.plans.iter().enumerate().filter_map(of).collect();
    (right.len(), right.iter().filter(|r| **r).count())
}

/// What one check says no to: its words, the plan and the unit.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct No {
    /// The check's own words.
    pub cause: String,
    /// The plan.
    pub plan: Option<u64>,
    /// The unit.
    pub unit: Option<u64>,
    /// The numbers.
    pub values: Vec<i64>,
}

fn no(r: Refusal) -> No {
    match r {
        Refusal::Failed {
            cause,
            site,
            values,
            ..
        } => No {
            cause: cause.to_string(),
            plan: site.plan,
            unit: site.unit.map(|u| u.0),
            values,
        },
        other => No {
            cause: format!("{other:?}"),
            plan: None,
            unit: None,
            values: vec![],
        },
    }
}

/// What a check says no to, if it does.
fn said<T>(r: Result<T, Refusal>) -> Option<No> {
    r.err().map(no)
}

/// A check of `verify_plan` that reads plans, by its name there, asked of one deployment.
type Check<'a> = (
    &'static str,
    Box<dyn Fn(&mut u64) -> Option<No> + Send + Sync + 'a>,
);

fn ask<'a>(
    name: &'static str,
    of: impl Fn(&mut u64) -> Option<No> + Send + Sync + 'a,
) -> Check<'a> {
    (name, Box::new(of))
}

/// What the later checks of `verify_plan` read beside the deployment: the names of its nodes, and
/// the parts of its keys.
struct Rows {
    names: Arc<NodesData>,
    lens: Arc<LensData>,
    /// Where the keys are refused, those of the plans without the last one stand in for them.
    parts: Result<KeyParts, No>,
}

fn rows(d: &DeploymentData) -> Result<Rows, No> {
    let (names, lens) = derived::derive_expansions(&d.reference_graph, &d.cert, &mut 0)
        .map_err(|e| no(Refusal::of_graph(e)))?;
    let parts = |d: &DeploymentData| {
        key_plans::check_key_forms(d, &names, &lens, &mut 0)
            .map(|k| k.parts)
            .map_err(no)
    };
    let parts = parts(d).or_else(|_| parts(&without_last(d)));
    Ok(Rows {
        names: Arc::new(names),
        lens: Arc::new(lens),
        parts,
    })
}

/// The checks that come before the names of the nodes, in the verifier's order.
fn checks_before(d: &DeploymentData) -> Vec<Check<'_>> {
    vec![
        ask("check_input_bounds", move |n| {
            said(coral_plan_ir::bounds::check_input_bounds(d, n))
        }),
        ask("check_order_rule", move |n| {
            said(hb::check_order_rule(d, n))
        }),
        ask("check_devices", move |n| said(devices::check_devices(d, n))),
        ask("check_host_reads", move |n| {
            said(host_reads::check_host_reads(
                d,
                &proposals::proposing_x(d, n),
                n,
            ))
        }),
        ask("check_host_static", move |n| {
            said(host_static::check_host_static(d, n))
        }),
        ask("check_host_writes_fixed", move |n| {
            said(host_static::writes_fixed::check_host_writes_fixed(d, n))
        }),
        ask("check_host_copies_meet", move |n| {
            said(host_static::meet::check_host_copies_meet(d, n))
        }),
        ask("check_host_uses", move |n| {
            said(host_static::uses::check_host_uses(d, n))
        }),
        ask("check_host_one_writer", move |n| {
            said(host_static::uses::one_writer::check_host_one_writer(d, n))
        }),
        ask("check_capture", move |n| said(capture::check_capture(d, n))),
        ask("check_copies", move |n| said(copy::check_copies(d, n))),
        ask("check_value_cells", move |n| {
            said(value_cells::check_value_cells(d, n))
        }),
        ask("check_posts", move |n| said(post_launch::check_posts(d, n))),
        ask("check_joints_plain", move |n| {
            said(joints_plain::check_joints_plain(d, n))
        }),
        ask("check_comms_whole", move |n| {
            said(comms_whole::check_comms_whole(d, n))
        }),
        ask("check_host_launch_once", move |n| {
            said(host_one::check_host_launch_once(d, n))
        }),
    ]
}

/// The checks behind them, in the verifier's order, for library `L`.
fn checks_behind<'a, L: ServedLibrary>(d: &'a DeploymentData, r: &'a Rows) -> Vec<Check<'a>> {
    let Rows { names, lens, parts } = r;
    let mut all: Vec<Check<'a>> = vec![
        ask("check_static_bindings", move |n| {
            said(match AskedOfUnits::of_deployment(d, &Sequential, &mut 0) {
                Ok(more) => {
                    static_bindings::check_static_bindings(d, (names, lens), more, &Sequential, n)
                }
                Err(no) => Err(no),
            })
        }),
        ask("check_operands_within", move |n| {
            said(operands_within::check_operands_within(d, n))
        }),
        ask("check_accesses_in_frame", move |n| {
            said(accesses_in_frame::check_accesses_in_frame(d, n))
        }),
        ask("check_conflicts", move |n| {
            said(conflicts_ordered::check_conflicts(
                d,
                &lists_of(d),
                &Sequential,
                n,
            ))
        }),
        ask("check_joints_ordered", move |n| {
            said(joints_ordered::check_joints_ordered(d, n))
        }),
        ask("check_reaching_src", move |n| {
            said(reach_sound::check_reaching_src(
                d,
                &lists_of(d),
                &Sequential,
                n,
            ))
        }),
        ask("check_reaching_int", move |n| {
            said(reach_int::check_reaching_int(d, n))
        }),
        ask("check_values", move |n| {
            said(values::check_values(d, names, &Sequential, n))
        }),
        ask("check_entries_carried", move |n| {
            said(int_carry::check_entries_carried(d, n))
        }),
        ask("check_entry_params_fixed", move |n| {
            said(int_params::check_entry_params_fixed(d, n))
        }),
        ask("check_formats", move |n| {
            L::formats(d).and_then(|formats| {
                said(coral_plan_verifier::formats::check_formats(d, &formats, n))
            })
        }),
        ask("check_copied_lists", move |n| {
            L::formats(d).and_then(|formats| {
                said(copied_facts::check_copied_lists(
                    d,
                    &formats,
                    Ghost::assume_new(),
                    n,
                ))
            })
        }),
        ask("check_outputs", move |n| said(outputs::check_outputs(d, n))),
        ask("check_aligned", move |n| said(aligned::check_aligned(d, n))),
        ask("check_staged_tables", move |n| {
            said(only_upload::check_staged_tables(
                d,
                &lists_of(d),
                &Sequential,
                n,
            ))
        }),
        ask("check_key_forms", move |n| {
            said(key_plans::check_key_forms(d, names, lens, n))
        }),
        ask("check_proposals", move |n| {
            said(proposals::check_proposals(d, n))
        }),
        ask("check_kept_stated", move |n| {
            said(kept_stated::check_kept_stated(d, &Sequential, n))
        }),
        ask("check_kept_named", move |n| {
            said(kept_named::check_kept_named(d, &Sequential, n))
        }),
        ask("check_param_parts", move |n| {
            said(param_parts::check_param_parts(d, n))
        }),
        ask("check_kept_whole", move |n| {
            said(kept_whole::check_kept_whole(d, &Sequential, n))
        }),
        ask("check_cache_writes", move |n| {
            said(kept_cache_writes::check_cache_writes(
                d,
                &lists_of(d),
                &Sequential,
                n,
            ))
        }),
        ask("check_kept_cells", move |n| {
            said(kept_cells_check::check_kept_cells(d, &Sequential, n))
        }),
        ask("check_closed_blocks", move |n| {
            said(closed_block_reads::check_closed_blocks(d, &[], n))
        }),
    ];
    match parts {
        Ok(parts) => {
            let of_parts: [Check<'a>; 3] = [
                ask("check_kept_buffer_parts", move |n| {
                    said(kept_buffer_parts::check_kept_buffer_parts(d, parts, n))
                }),
                ask("check_kept_picks", move |n| {
                    said(kept_picks::check_kept_picks(d, parts, n))
                }),
                ask("check_all", move |n| {
                    said(<L::Stores as StoreList>::check_all(d, parts, n))
                }),
            ];
            all.extend(of_parts);
        }
        Err(e) => all.push(ask("check_key_forms", move |_| Some(e.clone()))),
    }
    all.push(ask("check_entry_kinds", move |n| {
        said(entry_kinds::check_entry_kinds::<L::Stores>(d, n))
    }));
    all
}

/// What each of `all` says no to, one after the other.
fn first_noes(all: &[Check<'_>]) -> Vec<No> {
    all.iter().filter_map(|(_, check)| check(&mut 0)).collect()
}

/// The first refusal of each check of `verify_plan` that reads plans, in its order, for library
/// `L`.
pub fn refusals<L: ServedLibrary>(d: &DeploymentWire) -> Vec<No> {
    let d = &checked(d);
    let before = first_noes(&checks_before(d));
    let behind = match rows(d) {
        Ok(r) => first_noes(&checks_behind::<L>(d, &r)),
        Err(e) => vec![e],
    };
    before.into_iter().chain(behind).collect()
}

/// The one check that is asked group by group: of all the time that the verifier takes for the
/// plans of Gemma 3 it takes two fifths. **It looks at each plan by itself**: both its halves go
/// over the plans one by one (`check_nodes_ordered`, `check_value_sources`), each step is given the
/// number of its plan and reads no other, and what it proves of a plan names that plan alone
/// (`port_ordered`, `plan_reads_found`). What a plan's entry says of another plan's records is a
/// premise there, and other checks ask it.
const BY_ITSELF: &str = "check_values";

/// The same checks of `d` side by side, each once and on a thread of its own, over all plans at
/// once; [`BY_ITSELF`] alone over each of `groups`, deployments that have the plans of `d` between
/// them. What each says no to, by its name.
///
/// # Errors
/// The graph and its certificate give no names, so half of the checks cannot be asked.
pub fn refusals_side_by_side<L: ServedLibrary>(
    d: &DeploymentData,
    groups: &[DeploymentData],
) -> Result<Vec<(&'static str, No)>, String> {
    let r = &rows(d).map_err(|e| format!("{e:?}"))?;
    let mut all: Vec<Check<'_>> = checks_before(d)
        .into_iter()
        .chain(checks_behind::<L>(d, r))
        .collect();
    let listed = all.len();
    // One taken out of the lists would be missed by nobody else: 44 where the keys have their
    // parts, which three of them read.
    assert!(
        r.parts.is_err() || listed == 44,
        "{listed} checks are listed"
    );
    all.retain(|(name, _)| *name != BY_ITSELF);
    assert_eq!(
        all.len() + 1,
        listed,
        "{BY_ITSELF} is one check of the list"
    );
    all.extend(groups.iter().map(|g| {
        ask(BY_ITSELF, move |n| {
            said(values::check_values(g, &r.names, &Sequential, n))
        })
    }));
    Ok(std::thread::scope(|s| {
        let asked: Vec<_> = all
            .iter()
            .map(|(name, check)| s.spawn(move || Some((*name, check(&mut 0)?))))
            .collect();
        asked
            .into_iter()
            .filter_map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    }))
}

fn without_last(d: &DeploymentData) -> DeploymentData {
    let mut d = d.clone();
    d.plans.pop();
    d
}
