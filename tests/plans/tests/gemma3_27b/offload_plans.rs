//! **The plans of a trip to the host's memory and back, by store of pages**
//! (`OffloadPlans::pages`), of Gemma 3 27B's first two layers on two MI210s: layer 0 has the
//! window, layer 1 keeps whole texts, and each lies in halves on both GPUs. The session's order of
//! the stores is the model's, whole texts first; the plans number their tables the other way round.
//! Beside the plans as they are built stand plans that lie, each refused by the store that they lie
//! of.
use crate::copy_plans::{offload_plans, offload_plans_changed};
use coral_gemma3_mi210::kernels;
use coral_test_plans::libraries::LmLibrary;
use coral_plan_schema::data::{ArgWire, AssertWire, UnitWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans, TransferDirection};
use coral_test_plans::gemma3_27b::{plans_of, two_layers, PAGES};

/// The model's stores: that of whole texts, and that of the layers with a window.
const STORES: [u64; 2] = [0, 1];

type Offload = Result<(Vec<usize>, bool, Option<bool>), String>;

fn two_stores() -> Plans {
    plans_of(&two_layers().expect("two layers"), &kernels::text(), PAGES)
        .expect("plans")
        .built
}

/// The plans that copy pages of the model's store `store` this way.
fn copying(plans: &Plans, store: u64, way: TransferDirection) -> Vec<usize> {
    let table = plans
        .stores
        .iter()
        .position(|s| s.store == store)
        .expect("a store") as u64;
    let is = |r: &PlanRole| matches!(r, PlanRole::MovesPages { store, direction: w, .. } if *store == table && *w == way);
    let all: Vec<usize> = (0..plans.plans.len())
        .filter(|q| is(&plans.plans[*q].role))
        .collect();
    assert!(!all.is_empty(), "no plan copies store {store} {way:?}");
    all
}

/// The GPU of buffer `b` of plan `q`, where the plan copies out of it or into it, and what it is
/// for.
fn home(plans: &Plans, q: usize, b: BufferIxWire) -> Option<(u64, &Home)> {
    let of = |(rank, h, x): &'_ (u64, Home, BufferIxWire)| {
        *x == b && matches!(h, Home::Pool(_) | Home::HostCache { .. }) && *rank < 2
    };
    plans.plans[q]
        .homes
        .iter()
        .find(|x| of(x))
        .map(|(rank, h, _)| (*rank, h))
}

/// The buffer on the same GPU of the other layer, which is of the other store.
fn beside(plans: &Plans, q: usize, b: BufferIxWire) -> Option<BufferIxWire> {
    let (rank, Home::Pool(region)) = home(plans, q, b)? else {
        return None;
    };
    plans.plans[q]
        .homes
        .iter()
        .find(|(r, h, _)| *r == rank && *h == Home::Pool(1 - region))
        .map(|(_, _, x)| *x)
}

fn buffer_of(fact: &AssertWire) -> Option<BufferIxWire> {
    match fact {
        AssertWire::Stores { view, .. } => view.cells.first().map(|c| c.buffer),
        _ => None,
    }
}

/// The plan that brings a page of store `store` back says of the other store's buffers what it left
/// in its own; with `both` it says it of its own as well.
fn writes_the_other(plans: &mut Plans, store: u64, both: bool) {
    let [q] = copying(plans, store, TransferDirection::Restore)[..] else {
        panic!("one plan back")
    };
    let moved: Vec<_> = plans.deployment.plans[q]
        .exit
        .iter()
        .enumerate()
        .filter_map(|(n, fact)| {
            let to = beside(plans, q, buffer_of(fact)?)?;
            let mut fact = fact.clone();
            if let AssertWire::Stores { view, .. } = &mut fact {
                view.cells[0].buffer = to;
            }
            Some((n, fact))
        })
        .collect();
    assert!(!moved.is_empty(), "the plan says nothing of the card");
    let p = &mut plans.deployment.plans[q];
    for (n, fact) in moved {
        if both {
            p.exit_srcs.push(p.exit_srcs[n].clone());
            p.exit.push(fact);
        } else {
            p.exit[n] = fact;
        }
    }
}

/// The plans that copy store `store` this way lose all that they do and say on the second GPU.
fn leaves_a_gpu_out(plans: &mut Plans, store: u64, way: TransferDirection) {
    for q in copying(plans, store, way) {
        let there = |b: BufferIxWire| home(plans, q, b).is_some_and(|(rank, _)| rank == 1);
        let copies = |u: &UnitWire| {
            let args =
                &plans.deployment.contracts[u.contract.0 as usize].events[0].launches[0].args;
            args.iter()
                .any(|a| matches!(a, ArgWire::Ptr { buffer, .. } if there(*buffer)))
        };
        let mut p = plans.deployment.plans[q].clone();
        let (units, facts) = (p.units.len(), p.entry.len());
        p.units.retain(|u| !copies(u));
        assert_eq!(2 * p.units.len(), units, "half of the copies");
        p.entry.retain(|a| !buffer_of(a).is_some_and(there));
        assert!(p.entry.len() < facts);
        let ends = p
            .exit
            .into_iter()
            .zip(p.exit_srcs)
            .filter(|(a, _)| !buffer_of(a).is_some_and(there));
        (p.exit, p.exit_srcs) = ends.unzip();
        plans.deployment.plans[q] = p;
    }
}

/// What verified startup says where `change` was made to the plans.
fn said(change: impl Fn(&mut Plans)) -> Offload {
    offload_plans_changed::<LmLibrary>(two_stores(), &[1, 8], change)
}

/// The refusal that names what is missing and the store.
fn lacks(what: &str, store: u64) -> Offload {
    Err(format!("Offload({what} {{ store: Some({store}) }})"))
}

/// **Each store has its plans out and its plan back**, and the session's store 0 is not the plans'
/// table 0.
#[test]
fn each_store_has_its_plans_out_and_back() {
    let plans = two_stores();
    assert_eq!(
        plans.stores.iter().map(|s| s.store).collect::<Vec<_>>(),
        [STORES[1], STORES[0]],
        "the plans' own order"
    );
    assert_eq!(
        offload_plans::<LmLibrary>(plans, &[1, 8]),
        Ok((vec![1, 8, 1, 8], true, None))
    );
}

/// **Two stores of whole texts are refused**, planted: the same plans, whose second store is said
/// to have no window. Nobody would take its pages along.
#[test]
fn two_stores_of_whole_texts_are_refused() {
    let whole = |p: &mut Plans| p.stores.iter_mut().for_each(|s| s.back = None);
    assert_eq!(said(whole), Err("Offload(Stores { stores: 2 })".to_owned()));
}

/// **A plan back for one store that writes the other is refused**, of either store: alone, and
/// beside a right page of its own.
#[test]
fn a_plan_back_that_writes_another_store_is_refused() {
    for store in STORES {
        for both in [false, true] {
            assert_eq!(
                said(|p| writes_the_other(p, store, both)),
                lacks("Back", store),
                "store {store}, both: {both}"
            );
        }
    }
}

/// **A plan that copies one GPU's half of a page alone is refused**, out as well as back: a page
/// that came back would have the other half of whoever lay there before.
#[test]
fn a_plan_that_leaves_a_gpu_out_is_refused() {
    for store in STORES {
        for way in [TransferDirection::Offload, TransferDirection::Restore] {
            assert_eq!(
                said(|p| leaves_a_gpu_out(p, store, way)),
                lacks("Back", store),
                "store {store}, {way:?}"
            );
        }
    }
}

/// **A store without a plan out, or without one back, is refused**: what went out of it could not
/// come back.
#[test]
fn a_store_without_plans_is_refused() {
    for store in STORES {
        for (way, what) in [
            (TransferDirection::Offload, "Out"),
            (TransferDirection::Restore, "Back"),
        ] {
            let without = |p: &mut Plans| {
                for q in copying(p, store, way).into_iter().rev() {
                    p.deployment.plans.remove(q);
                    p.plans.remove(q);
                }
            };
            assert_eq!(said(without), lacks(what, store), "store {store}, {way:?}");
        }
    }
}
