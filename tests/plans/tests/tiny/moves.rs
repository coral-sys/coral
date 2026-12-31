//! **Plans that copy pages and states between the card and the host's memory**
//! (`coral_planner_lm::plan::add_moves`), on the small models: what such a plan has, what the
//! checks of `verify_plan` say of it, and that a wrong one is refused by its cause.
use coral_runtime_execution::session::opened_plans::olds::check_olds;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::{add_moves, MoveError, PlanRole, Plans, TransferDirection};
use coral_plan_devices::copy::ends::copy_ends;
use coral_plan_devices::copy::{copy_args, copy_outside};
use coral_plan_devices::host_reads::NO_READ;
use coral_plan_devices::host_static::uses::NOT_FILLED;
use coral_plan_analysis::contract_check::LEAVES_BUFFER;
use coral_plan_units::key_forms::ITEM_KEY;
use coral_plan_dataflow::copy_numbers::{copy_numbers, DeploymentStates, NoNumbers};
use coral_plan_dataflow::values_src::{CAUSE_NO_SOURCE, CAUSE_WRITER_BETWEEN};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, ParamIxWire};
use crate::copy_plans::{moving, pieces_both, plans_back, refusals, offload_plans, Moving, What};
use coral_test_plans::read::checked;
use coral_test_plans::tiny::{carried, model as small_model};
use coral_test_plans::tiny::drafter::{drafted, PASSES};
use coral_test_plans::tiny::paged::{build_layers, Linked, PAGES, PAGE_ROWS};

/// The small model with pages alone.
fn paged() -> Plans {
    build_layers(2).expect("plans")
}

/// The small model with a state beside them.
fn with_a_state() -> Plans {
    let (m, _) = carried::model(false).expect("a model");
    plans_on_gpus(
        &m,
        &Parallelism::ONE,
        &carried::kernels(&carried::CLASSES),
        &carried::placement(),
    )
    .expect("plans")
}

fn plan(what: What, way: TransferDirection) -> Moving {
    let plans = if what == What::State {
        with_a_state()
    } else {
        paged()
    };
    moving(plans, what, way).expect("a plan that copies")
}

const WAYS: [TransferDirection; 2] = [TransferDirection::Offload, TransferDirection::Restore];

/// The place of a copy's argument: the buffer, and the factor of each parameter.
fn place(a: &ArgWire) -> (BufferIxWire, i64, Vec<(i64, u64)>) {
    let ArgWire::Ptr { buffer, offset } = a else {
        panic!("a pointer")
    };
    let by = |(k, v): &(i64, VarWire)| {
        if let VarWire::Param(p) = v {
            (*k, p.0)
        } else {
            panic!("a parameter")
        }
    };
    (
        *buffer,
        offset.linear.constant,
        offset.linear.terms.iter().map(by).collect(),
    )
}

/// **A unit copies one piece of one page and nothing else**, page by page and piece by piece: from
/// the place that the page's parameter names to a buffer of the host that no other unit names, or
/// the other way.
#[test]
fn a_unit_copies_one_piece_of_one_page() {
    for (what, pages, regions) in [
        (What::Pages(1), 1, 2),
        (What::Pages(3), 3, 2),
        (What::State, 1, 1),
    ] {
        for way in WAYS {
            let m = plan(what, way);
            let p = &m.d.plans[m.at];
            assert_eq!(p.units.len() as u64, pages * regions, "{what:?} {way:?}");
            let mut host_buffers = vec![];
            for (at, u) in (0..).zip(&p.units) {
                let k = &m.d.contracts[u.contract.0 as usize];
                let ([e], []) = (&k.events[..], &k.body[..]) else {
                    panic!("one event, no body")
                };
                let [l] = &e.launches[..] else {
                    panic!("one launch")
                };
                let [from, to, ArgWire::Scalar { value, width: 8 }] = &l.args[..] else {
                    panic!("a copy")
                };
                let (near, far) = if way == TransferDirection::Offload {
                    (place(from), place(to))
                } else {
                    (place(to), place(from))
                };
                let bytes = value.linear.constant;
                let home = |b| {
                    m.homes
                        .iter()
                        .find(|(_, _, x)| *x == b)
                        .map(|(_, h, _)| h.clone())
                };
                let page = at / regions;
                let terms = vec![(bytes, m.params.device_unit.0 + page)];
                let Some(Home::Pool(region)) = home(near.0) else {
                    panic!("the pool's buffer")
                };
                assert_eq!(
                    home(far.0),
                    Some(Home::HostCache { page, region }),
                    "{what:?} {way:?} unit {at}"
                );
                assert_eq!((near.1, &near.2), (0, &terms), "{what:?} {way:?} unit {at}");
                // Out, the parameter's term and its opposite; back, nothing.
                assert_eq!(
                    (far.1, far.2.iter().map(|(k, _)| k).sum::<i64>()),
                    (0, 0),
                    "{what:?} {way:?} unit {at}"
                );
                let of = &p.frame.allocs[p.frame.buffers[far.0 .0 as usize].alloc as usize];
                assert_eq!((of.tiles[0].constant, of.tiles.len()), (bytes, 1));
                assert!(matches!(
                    m.d.devices[of.device as usize].kind,
                    DeviceKindWire::Host
                ));
                host_buffers.push(far.0);
            }
            host_buffers.sort();
            host_buffers.dedup();
            assert_eq!(
                host_buffers.len(),
                p.units.len(),
                "a far buffer for each unit"
            );
        }
    }
}

/// Those of `facts`, at one end of the plan, that are about the values of the batched request whose
/// number is the plan's row.
fn own(m: &Moving, facts: &[AssertWire]) -> Vec<AssertWire> {
    let is = |a: &&AssertWire| matches!(a, AssertWire::Stores { target, .. } if target.group.linear.terms == [(1, VarWire::Param(m.params.request_index))]);
    facts.iter().filter(is).cloned().collect()
}

/// **A plan finds each value of each page in one place and leaves it in the other**, under one
/// name. Of the first place it says nothing at its end.
#[test]
fn a_plan_says_where_each_value_of_each_page_lies() {
    for (what, values) in [(What::Pages(1), 4), (What::Pages(3), 12), (What::State, 1)] {
        for way in WAYS {
            let m = plan(what, way);
            let p = &m.d.plans[m.at];
            let (entry, exit) = (own(&m, &p.entry), own(&m, &p.exit));
            assert_eq!(
                (entry.len(), exit.len()),
                (values, values),
                "{what:?} {way:?}"
            );
            for (from, to) in entry.iter().zip(&exit) {
                let [(v, name), (w, left)] = [from, to].map(|a| match a {
                    AssertWire::Stores { view, target } => (view, target),
                    _ => panic!("a value"),
                });
                assert_eq!(
                    (name, &v.bounds, v.codec),
                    (left, &w.bounds, w.codec),
                    "{what:?} {way:?}"
                );
                let of = |v: &ViewWire| {
                    m.homes
                        .iter()
                        .find(|(_, _, b)| *b == v.cells[0].buffer)
                        .map(|(_, h, _)| h.clone())
                };
                let (near, far) = if way == TransferDirection::Offload {
                    (of(v), of(w))
                } else {
                    (of(w), of(v))
                };
                assert!(
                    matches!((near, far), (Some(Home::Pool(a)), Some(Home::HostCache { region: b, .. })) if a == b)
                );
            }
            assert_eq!(p.exit.len(), p.exit_srcs.len());
            let AssertWire::Stores { view, target } = entry.last().expect("a fact") else {
                panic!("a value")
            };
            let (pages, rows) = match what {
                What::Pages(n) => (n, PAGE_ROWS as i64),
                What::State => (1, 1),
            };
            assert_eq!(view.bounds[0].constant, rows);
            let first = (1, VarWire::Param(ParamIxWire(m.params.first.0 + pages - 1)));
            assert_eq!(target.index.linear.constant, 0);
            assert_eq!(target.index.linear.terms, [first, (1, VarWire::Dim(0))]);
            assert_eq!(p.frame.params[m.params.request_index.0 as usize], (0, 0));
            let near = &p.frame.params[m.params.device_unit.0 as usize..];
            assert_eq!(near.len() as u64, pages);
            if what != What::State {
                assert!(
                    near.iter().all(|at| *at == (0, PAGES as i64 - 1)),
                    "{near:?}"
                );
            }
        }
    }
}

/// The plans of a server that does not ask for them are the same, and so is each other plan of one
/// that does.
#[test]
fn no_other_plan_changes() {
    let (before, mut after) = (paged(), paged());
    add_moves(&mut after, &[1, 3], &[1]).expect("plans that copy");
    let n = before.deployment.plans.len();
    assert_eq!(after.deployment.plans.len(), n + 3);
    assert_eq!(after.deployment.plans[..n], before.deployment.plans[..]);
    assert_eq!(
        after.deployment.contracts[..before.deployment.contracts.len()],
        before.deployment.contracts[..]
    );
}

/// A record of no page is refused.
#[test]
fn a_record_of_no_page_is_refused() {
    assert_eq!(
        add_moves(&mut paged(), &[1, 0], &[]),
        Err(MoveError::NoPages)
    );
    assert_eq!(add_moves(&mut paged(), &[1], &[0]), Err(MoveError::NoPages));
}

/// **A value that is kept once in eight positions is refused by name**: a copy says a row for each.
/// As it is, with a row a position, the same model has the plans.
#[test]
fn a_row_for_eight_positions_is_refused() {
    let mut plans = paged();
    let serving = plans
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)))
        .expect("a serving plan");
    for fact in &mut plans.deployment.plans[serving].entry {
        let AssertWire::Stores { view, target } = fact else {
            continue;
        };
        if view.cells.iter().any(|c| !c.offset.words.is_empty()) {
            target
                .index
                .linear
                .terms
                .iter_mut()
                .for_each(|(k, _)| *k *= 8);
        }
    }
    let Err(MoveError::Form { why, .. }) = add_moves(&mut plans, &[1], &[1]) else {
        panic!("it has plans that copy")
    };
    assert_eq!(why, "a row of it stands for several positions");
}

/// **A plan that takes a state along with a page has no numbers**: a page has more rows than a
/// state's one, and a record writes one number of rows for all. Each alone has them.
#[test]
fn a_state_beside_pages_has_no_numbers() {
    let mut p = with_a_state();
    add_moves(&mut p, &[1], &[1]).expect("plans that copy");
    let at = |is: fn(&PlanRole) -> bool| {
        p.plans
            .iter()
            .position(|o| is(&o.role))
            .expect("a plan out")
    };
    let page = at(|r| {
        matches!(
            r,
            PlanRole::MovesPages {
                direction: TransferDirection::Offload,
                ..
            }
        )
    });
    let state = at(|r| {
        matches!(
            r,
            PlanRole::MovesState {
                direction: TransferDirection::Offload,
                ..
            }
        )
    });
    let rows = |d: &DeploymentWire, q| {
        let d = checked(d);
        copy_numbers(&d, q, &DeploymentStates::read(&d, &mut 0), &mut 0)
            .map(|n| (n.pages.len(), n.rows))
    };
    assert_eq!(rows(&p.deployment, page), Ok((1, PAGE_ROWS as i64)));
    assert_eq!(rows(&p.deployment, state), Ok((1, 1)));
    let plans = &mut p.deployment.plans;
    let first = plans[page].entry.len();
    let more: Vec<_> = plans[state]
        .entry
        .iter()
        .filter(|a| !plans[page].entry.contains(a))
        .cloned()
        .collect();
    assert!(!more.is_empty());
    plans[page].entry.extend(more);
    assert_eq!(
        rows(&p.deployment, page),
        Err(NoNumbers::Rows { fact: first })
    );
}

/// The causes of what every check says of `d`, in the checks' order.
fn causes(d: &DeploymentWire) -> Vec<String> {
    refusals::<LmLibrary>(d)
        .into_iter()
        .map(|n| n.cause)
        .collect()
}

/// **Every check takes a plan out, of pages and of a state. A plan back alone is refused by one**:
/// no plan out stands beside it, whose readbacks fill the host's buffer that it reads (the core's
/// rule for host memory).
#[test]
fn every_check_takes_a_plan_out_and_these_refuse_a_plan_back() {
    let back: &[&str] = &[NOT_FILLED];
    for (what, way, left) in [
        (What::Pages(1), TransferDirection::Offload, &[][..]),
        (What::Pages(2), TransferDirection::Offload, &[]),
        (What::State, TransferDirection::Offload, &[]),
        (What::Pages(1), TransferDirection::Restore, back),
        (What::State, TransferDirection::Restore, back),
    ] {
        assert_eq!(causes(&plan(what, way).d), *left, "{what:?} {way:?}");
    }
}

/// `verify_plan` itself takes the deployments with a plan out.
#[test]
fn the_plan_check_takes_a_plan_out() {
    let model = model_of(small_model().expect("model").data);
    for pages in [1, 3] {
        let m = plan(What::Pages(pages), TransferDirection::Offload);
        assert_eq!(
            verify_plan::<LmLibrary>(&model, &checked(&m.d)).err(),
            None,
            "{pages} pages"
        );
    }
    let (state, _) = carried::model(false).expect("a model");
    let m = plan(What::State, TransferDirection::Offload);
    assert_eq!(
        verify_plan::<LmLibrary>(&model_of(state.reference.data), &checked(&m.d)).err(),
        None,
        "a state"
    );
}

/// **Each unit that copies counts its positions as a fact of its plan's start does**
/// (`check_olds`), both ways, a page and a state. One that counts from another parameter is
/// refused, and one that has a position more than the fact has rows.
#[test]
fn a_unit_copies_positions_that_a_fact_counts() {
    for mut plans in [paged(), with_a_state()] {
        let first = plans.plans.len();
        add_moves(&mut plans, &[1, 3], &[1]).expect("plans that copy");
        for q in first..plans.plans.len() {
            let says = |change: fn(&mut ContractWire, &mut BindingWire)| {
                let mut d = plans.deployment.clone();
                let u = &mut d.plans[q].units[0];
                change(&mut d.contracts[u.contract.0 as usize], &mut u.binding);
                check_olds(&checked(&d), q)
            };
            assert_eq!(says(|_, _| {}), Ok(()), "plan {q}");
            assert_eq!(
                says(|_, b| b.item_index.linear.terms[0].1 = b.item_group.linear.terms[0].1.clone()),
                Err(0)
            );
            assert_eq!(says(|k, _| k.items.linear.constant += 1), Err(0));
        }
    }
}

/// **`verify_plan` itself takes the deployments with every plan that copies**, both ways: a page
/// back beside those that took it out.
#[test]
fn the_plan_check_takes_both_ways() {
    for (model, mut plans) in [
        (model_of(small_model().expect("model").data), paged()),
        (
            model_of(carried::model(false).expect("a model").0.reference.data),
            with_a_state(),
        ),
    ] {
        add_moves(&mut plans, &[1, 3], &[1]).expect("plans that copy");
        for (ours, theirs) in pieces_both(&plans).expect("caches and states") {
            assert!(!ours.is_empty());
            assert_eq!(ours, theirs, "a place is cut in another order");
        }
        let (back, read) = plans_back(&plans);
        assert!(
            back > 0 && back == read,
            "{read} of {back} plans back have their numbers"
        );
        assert_eq!(
            verify_plan::<LmLibrary>(&model, &checked(&plans.deployment)).err(),
            None
        );
    }
}

/// The small model with a network that proposes tokens, which keeps rows of its own in the region
/// behind the model's two; and what the model is.
fn with_a_network() -> (Plans, coral_plan_schema::model::ModelWire) {
    let m = drafted().expect("a model and its network");
    (
        m.plans(&m.proposer(), [PASSES; 3]).expect("plans"),
        m.reference.data,
    )
}
/// The network's region.
const NETWORK: u64 = 2;

/// **What a network that proposes tokens keeps in a page stays on the card**: each plan copies the
/// model's own pieces of a page, a session finds its transfers, and the plan check takes them all.
/// A region of the model without a value is refused as ever.
#[test]
fn a_page_goes_without_the_piece_of_the_network_that_drafts() {
    let (mut plans, data) = with_a_network();
    add_moves(&mut plans, &[1, 3], &[1]).expect("plans that copy");
    let mut seen = 0;
    for (p, o) in plans.deployment.plans.iter().zip(&plans.plans) {
        let PlanRole::MovesPages { pages, .. } = o.role else {
            continue;
        };
        assert_eq!(p.units.len() as u64, pages * NETWORK);
        assert!(!o.homes.iter().any(|(_, h, _)| matches!(
            h,
            Home::HostCache {
                region: NETWORK,
                ..
            }
        )));
        seen += pages;
    }
    assert_eq!(seen, 1 + 3 + 1, "pages of the plans that copy");
    assert_eq!(
        verify_plan::<Linked>(&model_of(data), &checked(&plans.deployment)).err(),
        None
    );
    assert_eq!(
        offload_plans::<Linked>(with_a_network().0, &[1, 3]),
        Ok((vec![1, 3], true, None))
    );
    let mut wrong = with_a_network().0;
    wrong.unstated = vec![];
    assert_eq!(
        add_moves(&mut wrong, &[1], &[1]),
        Err(MoveError::NoValue { region: NETWORK })
    );
}

/// **A layer of the model is never taken for a network's piece**: where the first serving plan has
/// lost what it says of one, the builder refuses it by the region, though the network's own region
/// says nothing either.
#[test]
fn a_layer_without_a_value_is_refused() {
    for region in 0..NETWORK {
        let (mut plans, _) = with_a_network();
        let at = plans
            .plans
            .iter()
            .position(|o| matches!(o.role, PlanRole::Serving(_)))
            .expect("a serving plan");
        let near: Vec<_> = plans.plans[at]
            .homes
            .iter()
            .filter(|(_, h, _)| *h == Home::Pool(region))
            .map(|(_, _, b)| *b)
            .collect();
        let of_layer = |a: &AssertWire| matches!(a, AssertWire::Stores { view, .. } if view.cells.iter().any(|c| near.contains(&c.buffer)));
        let entry = &mut plans.deployment.plans[at].entry;
        let before = entry.len();
        entry.retain(|a| !of_layer(a));
        assert!(entry.len() < before);
        assert_eq!(
            add_moves(&mut plans, &[1], &[1]),
            Err(MoveError::NoValue { region })
        );
    }
}

/// Nor is one that the plans speak of, where somebody says that no plan does: the builder refuses
/// it by the region.
#[test]
fn a_layer_that_is_said_to_have_no_value_is_refused() {
    let (mut plans, _) = with_a_network();
    plans.unstated.push(0);
    assert!(matches!(
        add_moves(&mut plans, &[1], &[1]),
        Err(MoveError::Form { region: 0, .. })
    ));
}

/// Two pages back may have one place, as far as the parameters' ranges say.
#[test]
fn two_pages_back_are_refused_for_their_places() {
    let said = causes(&plan(What::Pages(2), TransferDirection::Restore).d);
    assert!(said.iter().any(|c| c == CAUSE_WRITER_BETWEEN), "{said:#?}");
    assert!(!causes(&plan(What::Pages(1), TransferDirection::Restore).d)
        .iter()
        .any(|c| c == CAUSE_WRITER_BETWEEN));
}

/// The contract of unit `u` of the plan.
fn unit_contract(m: &mut Moving, u: usize) -> &mut ContractWire {
    let k = m.d.plans[m.at].units[u].contract.0 as usize;
    &mut m.d.contracts[k]
}

/// Every view of the contract.
fn views(k: &mut ContractWire) -> Vec<&mut ViewWire> {
    let events = k
        .events
        .iter_mut()
        .flat_map(|e| e.reads.iter_mut().chain(&mut e.writes));
    let ports = k
        .inputs
        .iter_mut()
        .map(|p| &mut p.view)
        .chain(k.outputs.iter_mut().map(|o| &mut o.view));
    events.chain(ports).collect()
}

/// Every place of `v`.
fn cells(v: &mut ViewWire) -> impl Iterator<Item = &mut CellWire> {
    v.cells.iter_mut().chain(&mut v.write_units)
}

/// The pointer that is argument `at` of the unit's launch.
fn pointer(m: &mut Moving, u: usize, at: usize) -> (&mut BufferIxWire, &mut AffineWire) {
    match &mut unit_contract(m, u).events[0].launches[0].args[at] {
        ArgWire::Ptr { buffer, offset } => (buffer, offset),
        _ => panic!("a pointer"),
    }
}

/// The bytes that the unit's launch copies.
fn bytes(m: &mut Moving, u: usize) -> &mut i64 {
    match &mut unit_contract(m, u).events[0].launches[0].args[2] {
        ArgWire::Scalar { value, .. } => &mut value.linear.constant,
        _ => panic!("a count"),
    }
}

/// Unit `u` with `to` in the place of the buffer that its argument `at` names, in its launch and in
/// every view.
fn points_at(m: &mut Moving, (u, at): (usize, usize), to: BufferIxWire) {
    let from = std::mem::replace(pointer(m, u, at).0, to);
    for c in views(unit_contract(m, u))
        .into_iter()
        .flat_map(cells)
        .filter(|c| c.buffer == from)
    {
        c.buffer = to;
    }
}

/// The plan's facts about buffer `from`, at both ends, with `change`.
fn facts_about(
    m: &mut Moving,
    from: BufferIxWire,
    change: impl Fn(&mut ViewWire, &mut TargetWire),
) {
    let p = &mut m.d.plans[m.at];
    for a in p.entry.iter_mut().chain(&mut p.exit) {
        if let AssertWire::Stores { view, target } = a {
            if view.cells[0].buffer == from {
                change(view, target);
            }
        }
    }
}

const FROM: usize = 0;
const TO: usize = 1;

/// **Each wrong copy is refused by its cause**, by a check that takes the plan as it was built.
#[test]
fn a_wrong_copy_is_refused() {
    type Change = fn(&mut Moving);
    let (pages, page, state) = (What::Pages(2), What::Pages(1), What::State);
    let changes: Vec<(&str, What, TransferDirection, &str, Change)> = vec![
        (
            "a piece left out",
            pages,
            TransferDirection::Offload,
            NO_READ,
            |m| drop(m.d.plans[m.at].units.remove(1)),
        ),
        (
            "a piece left out",
            page,
            TransferDirection::Restore,
            CAUSE_NO_SOURCE,
            |m| drop(m.d.plans[m.at].units.remove(1)),
        ),
        (
            "one piece twice",
            pages,
            TransferDirection::Offload,
            NO_READ,
            |m| {
                let p = &mut m.d.plans[m.at];
                p.units.push(p.units[1].clone());
            },
        ),
        (
            "one piece twice, and one never",
            page,
            TransferDirection::Restore,
            CAUSE_NO_SOURCE,
            |m| {
                let first = *pointer(m, 0, FROM).0;
                points_at(m, (1, FROM), first);
            },
        ),
        (
            "two pages with one far buffer",
            pages,
            TransferDirection::Offload,
            NO_READ,
            |m| {
                let first = *pointer(m, 0, TO).0;
                let second = *pointer(m, 2, TO).0;
                points_at(m, (2, TO), first);
                facts_about(m, second, |v, _| cells(v).for_each(|c| c.buffer = first));
            },
        ),
        (
            "a source shifted by a piece, in the launch alone",
            pages,
            TransferDirection::Offload,
            copy_args(),
            |m| {
                let by = *bytes(m, 1);
                pointer(m, 1, FROM).1.linear.constant += by;
            },
        ),
        (
            "a source shifted by a piece, in all of the unit",
            page,
            TransferDirection::Offload,
            LEAVES_BUFFER,
            |m| {
                let by = *bytes(m, 1);
                let from = *pointer(m, 1, FROM).0;
                pointer(m, 1, FROM).1.linear.constant += by;
                for c in views(unit_contract(m, 1))
                    .into_iter()
                    .flat_map(cells)
                    .filter(|c| c.buffer == from)
                {
                    c.offset.linear.constant += by;
                }
            },
        ),
        (
            "a target shifted by a page, in the launch alone",
            page,
            TransferDirection::Restore,
            copy_args(),
            |m| {
                let by = *bytes(m, 1);
                pointer(m, 1, TO).1.linear.constant += by;
            },
        ),
        (
            "a length one number short, in the launch alone",
            page,
            TransferDirection::Offload,
            copy_args(),
            |m| *bytes(m, 0) -= 4,
        ),
        (
            "a length one number short, in all of the unit",
            page,
            TransferDirection::Offload,
            NO_READ,
            |m| {
                *bytes(m, 0) -= 4;
                let e = &mut unit_contract(m, 0).events[0];
                e.reads
                    .iter_mut()
                    .chain(&mut e.writes)
                    .for_each(|v| v.bounds[0].constant -= 4);
            },
        ),
        (
            "a length one number short, in all of the unit",
            page,
            TransferDirection::Restore,
            copy_outside(),
            |m| {
                *bytes(m, 0) -= 4;
                let e = &mut unit_contract(m, 0).events[0];
                e.reads
                    .iter_mut()
                    .chain(&mut e.writes)
                    .for_each(|v| v.bounds[0].constant -= 4);
            },
        ),
        (
            "a length one number short, in all of the unit",
            state,
            TransferDirection::Restore,
            copy_outside(),
            |m| {
                *bytes(m, 0) -= 4;
                let e = &mut unit_contract(m, 0).events[0];
                e.reads
                    .iter_mut()
                    .chain(&mut e.writes)
                    .for_each(|v| v.bounds[0].constant -= 4);
            },
        ),
        (
            "a source on the card",
            page,
            TransferDirection::Restore,
            copy_ends(),
            |m| {
                let card = *pointer(m, 1, TO).0;
                points_at(m, (0, FROM), card);
            },
        ),
        (
            "a state's source on the card",
            state,
            TransferDirection::Restore,
            copy_ends(),
            |m| {
                let card = *pointer(m, 0, TO).0;
                points_at(m, (0, FROM), card);
            },
        ),
        (
            "a value of the other piece",
            page,
            TransferDirection::Offload,
            CAUSE_NO_SOURCE,
            |m| {
                let far = *pointer(m, 0, TO).0;
                let AssertWire::Stores { target, .. } =
                    m.d.plans[m.at].entry.last().expect("a fact").clone()
                else {
                    panic!("a value")
                };
                facts_about(m, far, |_, t| t.node = target.node.clone());
            },
        ),
        (
            "a far fact of the page before",
            pages,
            TransferDirection::Offload,
            CAUSE_NO_SOURCE,
            |m| {
                let far = *pointer(m, 2, TO).0;
                let first = m.params.first;
                facts_about(m, far, |_, t| {
                    t.index.linear.terms[0].1 = VarWire::Param(first)
                });
            },
        ),
        (
            "a batched request that no number says",
            page,
            TransferDirection::Offload,
            ITEM_KEY,
            |m| {
                let row = m.params.request_index;
                let none =
                    |a: &mut AffineWire| a.linear.terms.retain(|(_, v)| *v != VarWire::Param(row));
                let p = &mut m.d.plans[m.at];
                for b in p.units.iter_mut().map(|u| &mut u.binding) {
                    none(&mut b.item_group);
                    b.inputs
                        .iter_mut()
                        .chain(&mut b.outputs)
                        .for_each(|t| none(&mut t.group));
                }
                for a in p.entry.iter_mut().chain(&mut p.exit) {
                    if let AssertWire::Stores { target, .. } = a {
                        none(&mut target.group);
                    }
                }
            },
        ),
        (
            "out and back in one plan",
            page,
            TransferDirection::Offload,
            NO_READ,
            |m| {
                let back = plan(What::Pages(1), TransferDirection::Restore);
                let u = back.d.plans[back.at].units[0].clone();
                let k = back.d.contracts[u.contract.0 as usize].clone();
                let contract = ContractIxWire(m.d.contracts.len() as u64);
                m.d.contracts.push(k);
                m.d.plans[m.at].units.push(UnitWire { contract, ..u });
            },
        ),
    ];
    let mut wrong = vec![];
    for (name, what, way, cause, change) in changes {
        let mut m = plan(what, way);
        let before = causes(&m.d);
        change(&mut m);
        let new: Vec<_> = refusals::<LmLibrary>(&m.d)
            .into_iter()
            .filter(|n| !before.contains(&n.cause))
            .collect();
        println!("== {name}, {what:?} {way:?}: {new:#?}");
        if new.first().is_none_or(|n| n.cause != cause) {
            wrong.push((name, what, way, cause, new.first().map(|n| n.cause.clone())));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
