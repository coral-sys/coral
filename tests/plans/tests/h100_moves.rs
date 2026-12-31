//! **The plans that copy pages and states between the card and the host's memory, of two served
//! models on one H100**: the real Qwen3.6-35B-A3B from its published FP8 weights, whose recurrent
//! layers keep states, and Llama 3.1 8B, which has pages alone. How many copies a page and a state
//! take, read off the model's own plan, and what the plans cost a start. What such a plan is and
//! what it is refused for: `tiny/moves.rs`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

#[path = "support/copy_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod copy_plans;

use coral_llama31_h100::H100;
use coral_runtime_execution::session::opened_plans::copy_stream_eligible::check_copy_stream;
use coral_runtime_execution::session::opened_plans::stays::CopyStreamRefusal;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_test_plans::libraries::Fp8Library;
use coral_test_plans::libraries::H100LmLibrary as LmLibrary;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{add_moves, MoveError, PlanRole, Plans, TransferDirection};
use coral_plan_ir::data::DeviceKindData;
use coral_plan_devices::host_static::uses::NOT_FILLED;
use coral_plan_dataflow::host_copies::CAUSE_COPY_PART;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_schema::data::{
    AffineWire, ArgWire, AssertWire, ContractWire, LinearWire, PlanWire, TargetWire, UnitWire,
    ViewWire,
};
use coral_plan_schema::kernel::{BatchBucketListWire, KernelCatalogWire, BatchBucketWire};
use coral_test_plans::llama::EIGHT_B;
use copy_plans::{
    copies_use_copy_stream, kept_both_ways, moving, pieces_both, plans_back, refusals,
    offload_plans, Said, What,
};
use coral_test_plans::qwen36_h100::{fp8_plans_of, PUBLISHED_FP8};
use coral_test_plans::read::checked;
use coral_test_plans::{h100, qwen36_h100};
use coral_qwen36_h100_fp8::H100_QWEN36_FP8;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// A model's plans, and how long every check takes on them. Every check takes them.
struct Before {
    plans: Plans,
    took: Duration,
}

fn before<L: ServedLibrary>(plans: Plans) -> Before {
    let start = Instant::now();
    assert_eq!(
        refusals::<L>(&plans.deployment),
        vec![],
        "the plans without a copy"
    );
    Before {
        plans,
        took: start.elapsed(),
    }
}

/// `kernels` for a step of `requests` alone: the plans that copy are the same for every list of
/// sizes.
fn one_size(mut kernels: KernelCatalogWire, requests: u64) -> KernelCatalogWire {
    kernels.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: vec![BatchBucketWire {
            requests,
            tokens: requests,
        }],
    }];
    kernels
}

static QWEN: LazyLock<Before> = LazyLock::new(|| {
    let of = fp8_plans_of(
        PUBLISHED_FP8,
        &one_size((H100_QWEN36_FP8.catalog)(), 2),
        qwen36_h100::PAGES,
    );
    before::<Fp8Library>(of.expect("plans").built)
});

static LLAMA: LazyLock<Before> = LazyLock::new(|| {
    let mut kernels = (H100.catalog)();
    kernels.batch_buckets[0].buckets.truncate(1);
    before::<LmLibrary>(
        h100::plans_of(EIGHT_B, &kernels, h100::PAGES)
            .expect("plans")
            .built,
    )
});

fn copy(p: &Plans) -> Plans {
    let (deployment, stores, store_of) =
        (p.deployment.clone(), p.stores.clone(), p.store_of.clone());
    Plans {
        deployment,
        origins: p.origins.clone(),
        plans: p.plans.clone(),
        stores,
        store_of,
        unstated: p.unstated.clone(),
        regions: p.regions.clone(),
        work: p.work,
    }
}

/// The bytes of a list, without what each of them has in lists of its own.
fn list<T>(l: &[T]) -> usize {
    std::mem::size_of_val(l)
}

fn of_linear(l: &LinearWire) -> usize {
    list(&l.terms) + list(&l.stride_terms)
}

fn of_affine(a: &AffineWire) -> usize {
    of_linear(&a.linear)
        + list(&a.words)
        + a.words
            .iter()
            .map(|(_, w)| of_linear(&w.index))
            .sum::<usize>()
}

fn of_view(v: &ViewWire) -> usize {
    let cells = v
        .cells
        .iter()
        .chain(&v.write_units)
        .map(|c| of_affine(&c.offset))
        .sum::<usize>();
    let rest = v.bounds.iter().map(of_linear).sum::<usize>()
        + v.guards.iter().map(of_affine).sum::<usize>();
    list(&v.cells)
        + list(&v.write_units)
        + list(&v.bounds)
        + list(&v.guards)
        + cells
        + rest
        + of_linear(&v.lane)
}

fn of_target(t: &TargetWire) -> usize {
    of_affine(&t.group) + of_affine(&t.index) + of_affine(&t.element)
}

/// The bytes of a plan and its contracts as the data says them: every list at its length. A fact
/// about words, of which these plans pass on those of the block table, counts by its own size
/// alone.
fn bytes(p: &PlanWire, contracts: &[&ContractWire]) -> usize {
    let fact = |a: &AssertWire| match a {
        AssertWire::Stores { view, target } => of_view(view) + of_target(target),
        _ => 0,
    };
    let arg = |a: &ArgWire| match a {
        ArgWire::Ptr { offset: x, .. } | ArgWire::Scalar { value: x, .. } => of_affine(x),
        ArgWire::Null => 0,
    };
    let contract = |k: &ContractWire| {
        let events = k.events.iter().map(|e| {
            let launches = e
                .launches
                .iter()
                .map(|l| list(&l.args) + list(&l.digest) + l.args.iter().map(arg).sum::<usize>());
            let views = e.reads.iter().chain(&e.writes).map(of_view).sum::<usize>();
            list(&e.launches) + list(&e.reads) + list(&e.writes) + launches.sum::<usize>() + views
        });
        let ports = k
            .inputs
            .iter()
            .map(|x| of_view(&x.view))
            .chain(k.outputs.iter().map(|x| of_view(&x.view)));
        list(&k.events)
            + list(&k.inputs)
            + list(&k.outputs)
            + events.sum::<usize>()
            + ports.sum::<usize>()
    };
    let unit = |u: &UnitWire| {
        let b = &u.binding;
        let targets = b
            .inputs
            .iter()
            .chain(&b.outputs)
            .map(of_target)
            .sum::<usize>();
        list(&b.inputs)
            + list(&b.outputs)
            + targets
            + of_affine(&b.item_group)
            + of_affine(&b.item_index)
    };
    let frame = list(&p.frame.params) + list(&p.frame.allocs) + list(&p.frame.buffers);
    let tiles = p
        .frame
        .allocs
        .iter()
        .map(|a| list(&a.tiles) + a.tiles.iter().map(of_linear).sum::<usize>());
    let facts = list(&p.entry)
        + list(&p.exit)
        + list(&p.exit_srcs)
        + p.entry.iter().chain(&p.exit).map(fact).sum::<usize>();
    let units = list(&p.units) + p.units.iter().map(unit).sum::<usize>();
    let run = contracts
        .iter()
        .map(|k| std::mem::size_of::<ContractWire>() + contract(k))
        .sum::<usize>();
    frame + tiles.sum::<usize>() + facts + units + run
}

/// The plan that copies `what` this way has `units` units and as many host cache buffers, and every
/// check takes it, if it goes out.
fn check_copy_plan<L: ServedLibrary>(
    of: &Before,
    what: What,
    way: TransferDirection,
    units: usize,
) {
    let (before, took) = (copy(&of.plans), of.took);
    let start = Instant::now();
    let m = moving(before, what, way).expect("a plan that copies");
    let built = start.elapsed();
    let p = &m.d.plans[m.at];
    assert_eq!(p.units.len(), units);
    assert_eq!(
        m.homes
            .iter()
            .filter(|(_, h, _)| matches!(h, Home::HostCache { .. }))
            .count(),
        units
    );
    let start = Instant::now();
    let said: Vec<String> = refusals::<L>(&m.d).into_iter().map(|n| n.cause).collect();
    let all = start.elapsed();
    // A plan out is taken whole. A plan back alone is not: no plan out beside it fills its slot.
    assert_eq!(
        said.first().map(String::as_str),
        (way == TransferDirection::Restore).then_some(NOT_FILLED)
    );
    let run: Vec<_> = p
        .units
        .iter()
        .map(|u| &m.d.contracts[u.contract.0 as usize])
        .collect();
    println!(
        "{what:?} {way:?}: {units} units, {} facts at the start and {} at the end, built in {built:?}; every check without it {took:?} and with it {all:?}; {} bytes",
        p.entry.len(),
        p.exit.len(),
        bytes(p, &run)
    );
}

/// **A page of Qwen3.6 has 10 pieces, one for each layer with attention, and a state 60**, two for
/// each of the 30 recurrent layers.
#[test]
fn qwen_out_of_32_pages() {
    check_copy_plan::<Fp8Library>(&QWEN, What::Pages(32), TransferDirection::Offload, 320);
}

#[test]
fn qwen_out_of_8_pages() {
    check_copy_plan::<Fp8Library>(&QWEN, What::Pages(8), TransferDirection::Offload, 80);
}

#[test]
fn qwen_one_page_and_a_state() {
    for way in [TransferDirection::Offload, TransferDirection::Restore] {
        check_copy_plan::<Fp8Library>(&QWEN, What::Pages(1), way, 10);
        check_copy_plan::<Fp8Library>(&QWEN, What::State, way, 60);
    }
}

/// **A page of Llama has 32 pieces**, one for each layer, and it has no state to copy.
#[test]
fn llama_out_and_back() {
    for (pages, way) in [
        (32, TransferDirection::Offload),
        (8, TransferDirection::Offload),
        (1, TransferDirection::Offload),
        (1, TransferDirection::Restore),
    ] {
        check_copy_plan::<LmLibrary>(&LLAMA, What::Pages(pages), way, 32 * pages as usize);
    }
    assert_eq!(
        moving(copy(&LLAMA.plans), What::State, TransferDirection::Offload).err(),
        Some(MoveError::NoPages)
    );
}

/// **The start asks for the stores of a page one after the other, and names them as copied**:
/// `layers` homes of one size, and each plan that copies pages goes through them in that order,
/// page by page. So a device that lays homes alike side by side has the pieces of each page at one
/// distance, whatever the page. Of the stores of the states it says the same: they are copied too.
/// Control: without a plan that copies no home is named so.
fn stores_stand_in_turn(of: &Before, layers: usize) {
    let mut plans = copy(&of.plans);
    let (none, _) = place_allocation_ranges(&checked(&plans.deployment)).expect("the homes");
    assert!(none.iter().all(|h| !h.copied), "nothing copies");
    add_moves(&mut plans, &[32], &[1]).expect("plans that copy");
    let d = checked(&plans.deployment);
    let (homes, of) = place_allocation_ranges(&d).expect("the homes");
    let rows: Vec<&[usize]> = of.iter().collect();
    let mut pages = 0;
    for (q, o) in plans.plans.iter().enumerate() {
        let out = match &o.role {
            PlanRole::MovesPages { direction, .. } => *direction == TransferDirection::Offload,
            _ => continue,
        };
        let stores: Vec<usize> = d.plans[q]
            .units
            .iter()
            .map(|u| {
                let e = &d.contracts[u.contract.0 as usize].events[0];
                let cell = &if out { &e.reads[0] } else { &e.writes[0] }.cells[0];
                let buffer = &d.plans[q].frame.buffers[cell.buffer.0 as usize];
                rows[q][buffer.alloc as usize]
            })
            .collect();
        let first = &homes[stores[0]];
        let alike: Vec<usize> = (0..homes.len()).filter(|&h| homes[h] == *first).collect();
        assert!(first.copied, "plan {q}");
        for page in stores.chunks(layers) {
            assert_eq!(page, alike, "plan {q}: the stores of a page, in their turn");
            pages += 1;
        }
    }
    assert_eq!(pages, 33, "32 out and one back");
}

#[test]
fn the_stores_of_a_page_stand_in_turn() {
    stores_stand_in_turn(&QWEN, 10);
    stores_stand_in_turn(&LLAMA, 32);
}

/// The causes of the checks of kept values, by their names.
fn refused_causes(said: &[Said]) -> Vec<(&'static str, &str)> {
    said.iter()
        .filter_map(|(name, no, _)| Some((*name, no.as_ref()?.cause.as_str())))
        .collect()
}

/// The last plan with a role that `is` says.
fn last(p: &mut Plans, is: impl Fn(&PlanRole) -> bool) -> &mut PlanWire {
    let at = p
        .plans
        .iter()
        .rposition(|o| is(&o.role))
        .expect("a plan that copies");
    &mut p.deployment.plans[at]
}

/// Whether some plan copies, and how many of the events of such plans say a fact about a word or
/// ask one: verified startup takes none of these.
fn words_of_copies(p: &Plans) -> (bool, usize) {
    let of = |r: &PlanRole| matches!(r, PlanRole::MovesPages { .. } | PlanRole::MovesState { .. });
    let copies: Vec<_> = p
        .plans
        .iter()
        .zip(&p.deployment.plans)
        .filter(|(o, _)| of(&o.role))
        .map(|(_, d)| d)
        .collect();
    let events = copies
        .iter()
        .flat_map(|d| &d.units)
        .flat_map(|u| &p.deployment.contracts[u.contract.0 as usize].events);
    (
        !copies.is_empty(),
        events
            .filter(|e| !e.int_pre.is_empty() || !e.int_post.is_empty())
            .count(),
    )
}

/// **The copies of the real plans of one GPU go to the copy stream**: FP8's and Llama's have one
/// launch an event, and no plan that proposes tokens. Without a plan that copies there is nothing
/// to send; and a second launch in one event of a step or a second GPU, each planted, keeps them on
/// the steps' queue.
#[test]
fn on_one_gpu_the_copies_use_the_copy_stream() {
    for of in [&*QWEN, &*LLAMA] {
        let mut p = copy(&of.plans);
        assert!(
            !copies_use_copy_stream(&p, &checked(&p.deployment)),
            "no plan copies"
        );
        add_moves(&mut p, &[1, 8, 32], &[1]).expect("plans that copy");
        let of = || checked(&p.deployment);
        assert!(copies_use_copy_stream(&p, &of()));
        let step = p
            .plans
            .iter()
            .position(|o| matches!(o.role, PlanRole::Serving(_)))
            .expect("a step");
        let mut joint = of();
        let c = joint.plans[step].units[0].contract.0;
        let e = &mut joint.contracts[c as usize].events[0];
        let again = e.launches[0].clone();
        e.launches.push(again);
        assert!(
            !copies_use_copy_stream(&p, &joint),
            "two launches in one event"
        );
        let mut two = of();
        let gpu = two
            .devices
            .iter()
            .find(|d| !matches!(d.kind, DeviceKindData::Host))
            .expect("a GPU")
            .clone();
        two.devices.push(gpu);
        assert!(!copies_use_copy_stream(&p, &two), "a second GPU");
    }
}

/// **That a plan proposes tokens keeps no copy on the steps' queue**: what it reads is asked, plan
/// by plan (`names_no_page`), and not its kind. Without a plan that copies there is nothing to
/// send.
#[test]
fn a_plan_that_drafts_is_no_reason_by_its_kind() {
    let mut p = copy(&QWEN.plans);
    add_moves(&mut p, &[1], &[1]).expect("plans that copy");
    let d = checked(&p.deployment);
    let kinds = |step: InvocationKind| vec![InvocationKind::Load, step, InvocationKind::Copies];
    assert_eq!(
        check_copy_stream(&d, &kinds(InvocationKind::Tokens)),
        Ok(())
    );
    assert_eq!(
        check_copy_stream(&d, &kinds(InvocationKind::Proposes)),
        Ok(())
    );
    assert_eq!(
        check_copy_stream(
            &d,
            &[
                InvocationKind::Load,
                InvocationKind::Tokens,
                InvocationKind::Proposes
            ]
        ),
        Err(CopyStreamRefusal::NoCopy)
    );
}

/// **Every check of `verify_plan` takes all of them together**, out in records of 1, 8 and 32 pages
/// and back one by one, and a state both ways.
#[test]
fn everything_both_ways() {
    fn said<L: ServedLibrary>(of: &Before) -> Vec<String> {
        let mut p = copy(&of.plans);
        add_moves(&mut p, &[1, 8, 32], &[1]).expect("plans that copy");
        for (ours, theirs) in pieces_both(&p).expect("caches and states") {
            assert!(!ours.is_empty());
            assert_eq!(ours, theirs, "a place is cut in another order");
        }
        let (back, read) = plans_back(&p);
        assert!(
            back > 0 && back == read,
            "{read} of {back} plans back have their numbers"
        );
        assert_eq!(
            words_of_copies(&p),
            (true, 0),
            "startup refuses a copy that says or asks a fact about a word (`CopySaysWord`)"
        );
        let start = Instant::now();
        let said = refusals::<L>(&p.deployment)
            .into_iter()
            .map(|n| n.cause)
            .collect();
        println!("every check, both ways: {:?}", start.elapsed());
        said
    }
    assert_eq!(said::<Fp8Library>(&QWEN), Vec::<String>::new());
    assert_eq!(said::<LmLibrary>(&LLAMA), Vec::<String>::new());
}

/// **Both ways at once, the real pages and states pass the checks of kept values**, out in records
/// of 1, 8 and 32 pages and back one by one; and with the last value left out of what goes out they
/// do not.
fn whole(of: &Before, recurrent_states: bool) {
    let sizes = [1, 8, 32];
    let said = kept_both_ways(copy(&of.plans), &sizes, |_| {}).expect("plans that copy");
    println!("both ways: {said:?}");
    assert_eq!(refused_causes(&said), []);
    let out = |r: &PlanRole| {
        matches!(
            r,
            PlanRole::MovesPages {
                direction: TransferDirection::Offload,
                ..
            }
        )
    };
    let said = kept_both_ways(copy(&of.plans), &sizes, |p| drop(last(p, out).exit.pop()))
        .expect("plans that copy");
    assert_eq!(refused_causes(&said), [("whole", CAUSE_COPY_PART)]);
    if recurrent_states {
        let out = |r: &PlanRole| {
            matches!(
                r,
                PlanRole::MovesState {
                    direction: TransferDirection::Offload,
                    ..
                }
            )
        };
        let said = kept_both_ways(copy(&of.plans), &[1], |p| drop(last(p, out).exit.pop()))
            .expect("plans that copy");
        assert_eq!(refused_causes(&said), [("whole", CAUSE_COPY_PART)]);
    }
}

#[test]
fn qwen_both_ways() {
    whole(&QWEN, true);
}

#[test]
fn llama_both_ways() {
    whole(&LLAMA, false);
}

/// What records of more pages cost a start: not asked by a server, so run by hand
/// (`--ignored --nocapture`), one size alone and all of them at once.
#[test]
#[ignore = "a table for the choice of the sizes, half a minute"]
fn qwen_out_of_more_pages() {
    for pages in [32, 64, 128, 256] {
        check_copy_plan::<Fp8Library>(
            &QWEN,
            What::Pages(pages),
            TransferDirection::Offload,
            10 * pages as usize,
        );
        let said = kept_both_ways(copy(&QWEN.plans), &[pages], |_| {}).expect("plans that copy");
        println!("  both ways: {said:?}");
        assert_eq!(refused_causes(&said), []);
    }
}

/// **A session finds the plans of a transfer among the real ones**: pages out by 1, 8 and 32, one
/// page back and, where the model keeps states, a state both ways. Else the server that is asked
/// for host cache places does not start.
#[test]
fn a_session_finds_the_offload_plans() {
    let out = [1, 8, 32];
    let all = out.map(|n| n as usize).to_vec();
    assert_eq!(
        offload_plans::<Fp8Library>(copy(&QWEN.plans), &out),
        Ok((all.clone(), true, Some(true)))
    );
    assert_eq!(
        offload_plans::<LmLibrary>(copy(&LLAMA.plans), &out),
        Ok((all, true, None))
    );
}
