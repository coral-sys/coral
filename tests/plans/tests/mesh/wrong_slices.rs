//! **A wrong cut of the weights is refused at the start**: the plans of the claim with one fault
//! each, the load plan among them, and the honest plans accepted beside them.
//!
//! Three checks judge the plans at a start, one behind the other, and none of them sees every
//! fault. Each case names the reason for which it has to be refused, and a refusal for another one
//! is a failure: the plan verifier's rules (`verify_plan`), then the mesh's own declarations of its
//! kernels (the second half of `verify_deployment`), then the host's own kernels as a session opens
//! (`host_units`), which alone hold the words of a host's launch to its slice.
//!
//! Not every fault gives a wrong word: some take a number from another rank that has the same one
//! (a norm, a residual). They are faults of the place, and the plan has to name the right one.
//!
//! A fault is made as a planner would make it that means to deceive: the hints are of the faulty
//! plan, and a changed unit claims to be the kernel that it was.
use crate::Of;
use crate::plans::{model, plans_of, ClonePlans, Kind, CLASSES, PLANS};
use crate::planted::*;
use coral_kernel_tpu::declared::declared;
use coral_kernel_tpu_declarations::ChipKind;
use coral_llama31_tpu::Form;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::token_step::ops;
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use std::sync::LazyLock;

/// Of the first merged unit with a layer's weights, and of the last.
const FIRST_Q: &str = "model.layers.0.self_attn.q_proj.weight";
const LAST_Q: &str = "model.layers.31.self_attn.q_proj.weight";
/// Cut by its outputs, by its inputs, by the words of the vocabulary; and what each rank has a copy
/// of.
const Q: &str = "model.layers.3.self_attn.q_proj.weight";
const DOWN: &str = "model.layers.3.mlp.down_proj.weight";
const O: &str = "model.layers.3.self_attn.o_proj.weight";
const HEAD: &str = "lm_head.weight";
const NORM: &str = "model.layers.3.input_layernorm.weight";
const OTHER_NORM: &str = "model.layers.4.input_layernorm.weight";
const EMBED: &str = "model.embed_tokens.weight";

static HONEST: LazyLock<Honest> = LazyLock::new(|| {
    let model = model();
    Honest::new(
        model,
        PLANS.clone_plans(),
        4096,
        &[Q],
        (Kind::target(), Of::merging),
    )
});

/// The faults that are made in the plan of a step, a test of their own for each step size, so that
/// a run can take one size alone, as `wrong_slices::prompts`: the test program names them. They are
/// judged beside the load and the updates of a target with that one size: a start asks each plan by
/// itself. All sizes together are asked where the fault is in what they share, the load and the
/// certificate.
macro_rules! at_each_size {
    ($($name:ident $step:literal,)*) => {
        $(mod $name {
            use super::*;

            static HONEST: LazyLock<Honest> = LazyLock::new(|| {
                Honest::new(model(), plans_of(&CLASSES[$step..=$step]), 4096, &[Q], (Kind::target(), Of::merging))
            });

            fn refused(cases: Vec<Case>) {
                all_refused(&HONEST, &cases);
            }

            #[test]
            fn a_unit_that_reads_another_ranks_part() {
                refused(reads_another_part(&HONEST));
            }

            #[test]
            fn a_unit_that_reads_another_ranks_copy() {
                refused(reads_another_copy(&HONEST));
            }

            #[test]
            fn a_wrong_join() {
                refused(wrong_joins(&HONEST));
            }

            #[test]
            fn a_rank_that_attends_to_another_ranks_pages() {
                refused(vec![attends_to_the_next(&HONEST)]);
            }

            #[test]
            fn a_rank_that_takes_another_ranks_copy() {
                refused(takes_another_copy());
            }

            #[test]
            fn a_value_handed_to_another_rank_inside_a_unit() {
                refused(handed_inside(&HONEST));
            }

            #[test]
            fn a_joined_declaration_that_is_another() {
                refused(other_joins());
            }
        })*

        #[test]
        fn every_step_size_has_its_tests() {
            assert_eq!([$($step),*], std::array::from_fn::<usize, { CLASSES.len() }, _>(|i| i));
        }
    };
}
each_size!(at_each_size);

#[test]
fn a_wrong_slice_of_a_cut_weight() {
    let cases: Vec<_> = [Q, DOWN, HEAD]
        .into_iter()
        .flat_map(|name| of_a_cut_weight(&HONEST, name))
        .collect();
    all_refused(&HONEST, &cases);
}

#[test]
fn a_copy_of_another_weight() {
    let mut cases = of_a_copied_weight(&HONEST, NORM, OTHER_NORM);
    cases.extend(of_a_copied_weight(&HONEST, EMBED, HEAD));
    all_refused(&HONEST, &cases);
}

fn reads_another_part(h: &'static Honest) -> Vec<Case> {
    let mut cases: Vec<_> = [Q, DOWN, HEAD].map(|name| names_the_next(h, name)).into();
    let reads = [Q, DOWN, HEAD, FIRST_Q, LAST_Q];
    cases.extend(reads.map(|name| reads_the_next(h, name, 0, NOT_THERE)));
    cases
}

/// **Another rank's copy has the same numbers**, so the plan verifier's rules have nothing against
/// it. The kernel's declaration has: two of its arguments are one buffer then.
fn reads_another_copy(h: &'static Honest) -> Vec<Case> {
    let of = |name| Case {
        equal_number: true,
        ..reads_the_next(h, name, 0, ONE_BUFFER)
    };
    [NORM, EMBED].map(of).into()
}

fn wrong_joins(h: &'static Honest) -> Vec<Case> {
    let all = [HEAD, DOWN, O].into_iter();
    all.flat_map(|name| of_a_join(h, name, 0)).collect()
}

#[test]
fn a_certificate_of_another_cut() {
    let cases: Vec<_> = [Q, DOWN, HEAD]
        .into_iter()
        .flat_map(|name| of_the_certificate(&HONEST, name))
        .collect();
    all_refused(&HONEST, &cases);
}

/// The buffers of a store's pages on two ranks, of the first unit of serving plan `q` that attends.
fn pages(p: &Plans, q: usize) -> (usize, BufferIxWire, BufferIxWire) {
    let ops_of = &p.deployment.policy.ops;
    let attends = |u: &usize| {
        let mut body = contract(p, q, *u).body.iter();
        body.any(|b| ops_of[b.op as usize].id == ops::ATTENTION)
    };
    let u = (0..p.deployment.plans[q].units.len()).find(attends);
    let u = u.expect("an attention");
    let on = |rank: u64| {
        let homes = p.plans[q].homes.iter();
        let mut pools = homes.filter(|(r, h, _)| *r == rank && matches!(h, Home::Pool(_)));
        let reads = |b: BufferIxWire| {
            let mut ports = contract(p, q, u).inputs.iter();
            ports.any(|i| i.view.cells[0].buffer == b)
        };
        pools.find(|h| reads(h.2)).expect("its pages").2
    };
    (u, on(RANK), on(OTHER))
}

/// A rank attends to the next rank's pages. Behind it the planner finds no hint, so the honest one
/// stays, which says that they are the rank's own. A unit that stores in these pages too, as a
/// whole step does, still stores in the rank's own: what it reads alone is wrong.
fn attends_to_the_next(h: &'static Honest) -> Case {
    // Of a layer's unit the rows that another unit of the step stored are refused first.
    let q = serving(&h.merged)[0];
    let (u, a, _) = pages(&h.merged, q);
    let mut given = contract(&h.merged, q, u).outputs.iter();
    let why = match given.any(|o| o.view.cells[0].buffer == a) {
        true => OTHER_BUFFER,
        false => OTHER_PAGES,
    };
    let what = "a rank attends to the next rank's pages";
    let mut c = case(("g", why), what, move |p| {
        let q = serving(p)[0];
        let (u, a, b) = pages(p, q);
        let c = own(p, q, u);
        let stores = c.outputs.iter().any(|o| o.view.cells[0].buffer == a);
        if stores {
            reads_renamed(c, &instead(a, b));
        } else {
            renamed(c, &instead(a, b));
        }
        (q, u)
    });
    (c.merged, c.old_hints) = (true, true);
    c
}

/// Argument `n` of a layer's first or second residual sum comes from the next rank's copy of the
/// same value: for one rank, or for the two crosswise.
///
/// Argument 0, the residual, is a value of each rank in the certificate. Argument 1 is one value
/// that all ranks have a copy of, so the plan's checks take any copy: from one buffer twice the
/// kernel is not declared, and crosswise, which changes no result, the target has no program.
fn takes_the_next_copy(second: bool, n: usize, crosswise: bool) -> Case {
    let why = match (n, crosswise) {
        (0, _) => NOT_THERE,
        (_, false) => ONE_BUFFER,
        (_, true) => NO_PROGRAM,
    };
    let what = format!(
        "a layer's {} sum: argument {n} from the next rank's copy{}",
        if second { "second" } else { "first" },
        if crosswise { ", crosswise" } else { "" }
    );
    let mut c = case(("r", why), what, move |p| {
        let q = serving(p)[0];
        let sums = |u: &usize| {
            let c = contract(p, q, *u);
            let is = |b: &BodyNodeWire| p.deployment.policy.ops[b.op as usize].id == ops::ADD;
            c.body.len() == 8 && c.body.iter().all(is)
        };
        let all: Vec<_> = (0..p.deployment.plans[q].units.len())
            .filter(sums)
            .collect();
        // Two a layer.
        let u = all[all.len() / 4 * 2 + usize::from(second)];
        let c = contract(p, q, u);
        let of = |rank: u64| match c.body[rank as usize].args[n] {
            OperandWire::Input(i) => c.inputs[i as usize].view.cells[0].buffer,
            _ => panic!("a sum of what the unit makes itself"),
        };
        let (a, b) = (of(RANK), of(OTHER));
        let to = move |x| {
            if crosswise {
                swap(a, b)(x)
            } else {
                instead(a, b)(x)
            }
        };
        renamed(own(p, q, u), &to);
        let origin = p.origins.last_mut().expect("the unit's own");
        let places = &mut origin.as_mut().expect("a kernel").places;
        places.iter_mut().for_each(|x| x.buffer = to(x.buffer));
        (q, u)
    });
    (c.harmless, c.equal_number) = (why == NO_PROGRAM, true);
    c
}

fn takes_another_copy() -> Vec<Case> {
    let sums = [(false, 0), (false, 1), (true, 0), (true, 1)];
    let both = |(second, n)| [false, true].map(|x| takes_the_next_copy(second, n, x));
    sums.into_iter().flat_map(both).collect()
}

fn handed_inside(h: &'static Honest) -> Vec<Case> {
    // What a later unit reads of a whole step is the token that the step chose, and a rule on
    // choices stands before the one on what is read. With more rows than requests the head is a
    // unit of its own: it picks the rows that give a token out of what the layers left, by an
    // index.
    let role = &h.merged.plans[serving(&h.merged)[0]].role;
    let why = match (Of::merging(role), role) {
        (Merging::WholeStep, PlanRole::Serving(size)) if size.tokens > size.requests => NOT_PICKED,
        (Merging::WholeStep, _) => CHOICE_UNSAID,
        _ => NOT_THERE,
    };
    let mut cases = vec![
        hands_on(ops::GATED_SILU),
        hands_on(ops::ADD),
        hands_on(ops::RMS_NORM),
    ];
    cases.push(by_hand(
        ("i", why),
        "a value that a later unit reads stays inside",
        |p, q, u| {
            let later = |p: &Plans, b: BufferIxWire| {
                let mut units = u + 1..p.deployment.plans[q].units.len();
                units.any(|v| {
                    contract(p, q, v)
                        .inputs
                        .iter()
                        .any(|i| i.view.cells[0].buffer == b)
                })
            };
            let mut all = contract(p, q, u).outputs.iter();
            let at = all.position(|o| later(p, o.view.cells[0].buffer));
            let at = at.expect("a value for later");
            own(p, q, u).outputs.remove(at);
            p.deployment.plans[q].units[u].binding.outputs.remove(at);
        },
    ));
    cases
}

fn other_joins() -> Vec<Case> {
    // The gate's two products: of one kernel, one behind the other, and neither takes what the
    // other gives. So the order holds in either way.
    let two_alike = |p: &mut Plans, q: usize, u: usize| {
        let all = parts(p, q, u);
        let same = |i: &usize| {
            let (a, b) = (&all[*i].origin, &all[*i + 1].origin);
            a.name == "all_products"
                && (&a.name, a.variant, &a.sizes) == (&b.name, b.variant, &b.sizes)
        };
        let i = (0..all.len() - 1).find(same);
        i.expect("two of one kernel")
    };
    let product = |p: &mut Plans, q: usize, u: usize| {
        let mut all = parts(p, q, u).iter();
        all.position(|x| x.origin.name == "all_products")
            .expect("a product")
    };
    let mut cases = of_a_joined_unit();
    cases.extend([
        by_hand(
            ("j", OTHER_LAUNCH),
            "two parts of one kernel are exchanged",
            move |p, q, u| {
                let i = two_alike(p, q, u);
                parts(p, q, u).swap(i, i + 1);
            },
        ),
        by_hand(
            ("j", OTHER_KERNEL),
            "a part says that two ranks' weights lie in each other's place",
            move |p, q, u| {
                let i = product(p, q, u);
                let places = &mut parts(p, q, u)[i].origin.places;
                let (a, b) = (8 + RANK as usize, 8 + OTHER as usize);
                assert_ne!(places[a], places[b]);
                places.swap(a, b);
            },
        ),
        by_hand(
            ("j", OTHER_KERNEL),
            "a part is of another variant",
            move |p, q, u| {
                let i = product(p, q, u);
                // Its neighbour, which has programs for the same rows.
                let o = &mut parts(p, q, u)[i].origin;
                let there = |v: u64| declared(&o.name, v, &o.sizes).is_some();
                let near = [o.variant + 1, o.variant.wrapping_sub(1)];
                o.variant = near.into_iter().find(|v| there(*v)).expect("another");
            },
        ),
        by_hand(
            ("j", NO_KERNEL),
            "a part is of a variant that the target has not",
            move |p, q, u| {
                let i = product(p, q, u);
                let o = &mut parts(p, q, u)[i].origin;
                o.variant = 1_000;
                assert!(declared(&o.name, o.variant, &o.sizes).is_none());
            },
        ),
        by_hand(
            ("j", OTHER_KERNEL),
            "a part is of other rows",
            move |p, q, u| {
                let i = product(p, q, u);
                let sizes = &mut parts(p, q, u)[i].origin.sizes;
                assert_eq!(sizes.len(), 1, "{sizes:?}");
                sizes[0] = if sizes[0] == 32 { 512 } else { 32 };
            },
        ),
        // Each part is as declared then, and the units are wired as before: only the comparison of
        // the whole sees it.
        by_hand(
            ("j", OTHER_LAUNCH),
            "the parts of two norms have each other's weights",
            |p, q, u| {
                let all = parts(p, q, u);
                let mut norms = (0..all.len()).filter(|i| all[*i].origin.name == "all_norms");
                let (Some(i), Some(j)) = (norms.next(), norms.next()) else {
                    panic!("two norms")
                };
                let weights = |i: usize| -> Vec<_> {
                    all[i].origin.places[8..16]
                        .iter()
                        .map(|x| x.buffer)
                        .collect()
                };
                let (a, b) = (weights(i), weights(j));
                for (at, from, to) in [(i, &a, &b), (j, &b, &a)] {
                    let new = |x| from.iter().position(|w| *w == x).map_or(x, |n| to[n]);
                    renamed(&mut all[at].contract, &new);
                    let places = &mut all[at].origin.places;
                    places.iter_mut().for_each(|x| x.buffer = new(x.buffer));
                }
            },
        ),
        // Each check of the declarations holds then: the program takes any buffers, and all three
        // say the same ones.
        by_hand(("j", NOT_THERE), "the unit, a part and its launch take two ranks' weights in each other's place, and all say so", move |p, q, u| {
            let i = product(p, q, u);
            let part = &mut parts(p, q, u)[i];
            let on = |rank: u64| part.origin.places[(8 + rank) as usize].buffer;
            let to = swap(on(RANK), on(OTHER));
            renamed(&mut part.contract, &to);
            let places = &mut part.origin.places;
            places.iter_mut().for_each(|x| x.buffer = to(x.buffer));
            renamed(own(p, q, u), &to);
        }),
    ]);
    cases
}
