//! **The merged Gemma 3 27B against the mesh's own declarations, as a start asks them**: all 62
//! layers over eight ranks. The table has a program for a whole step of each size, and nothing is
//! refused; and a unit that launches another text than the table has for it is refused for that.
//! The check ends at the first refusal, so each step size is asked by itself.
//!
//! The plan verifier comes before that check at a start. It has to take the merged plans, and to
//! refuse the faults that the check of declarations cannot see.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

/// The target of the shared plans, of which nothing is asked here.
type Of = coral_llama31_tpu::TpuV6e;
/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V6e;
#[path = "mesh/gemma_on_mesh.rs"]
mod gemma_on_mesh;
#[path = "mesh/planted.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod planted;
#[path = "mesh/plans.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod plans;
#[path = "whole_step/plants.rs"]
#[allow(dead_code, reason = "each target asks for its own verdict")]
mod plants;

use crate::plans::ClonePlans;
use coral_gemma3_tpu::{PARTS, STEP_SIZES};
use coral_kernel_tpu::programs::{digest_for, question_of, V6E};
use coral_kernel_tpu_declarations::{TpuKernels, V6e};
use coral_model_gemma3::graph::{gemma_ops, WHOLE_ANGLES, WINDOW_ANGLES};
use coral_plan_devices::declared::{no_program, other_launch, other_ports, reads_written};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_plan_schema::token_step::{ops, TokenModel};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::frame::{Home, Side};
use coral_planner_lm::plan::Plans;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::made_up::undeclared;
use coral_test_plans::read::checked;
use planted::{contract, each_word, joined, own, reads_renamed, renamed, serving, words_renamed};
use plants::FAULTS;

const EMBED: &str = "language_model.model.embed_tokens.weight";
/// The step of the planted faults: each row gives a token, so the head is in the one program too.
const SMALL: &[BatchBucketWire] = &[STEP_SIZES[0]];

/// What the check of declarations says of `p`: `None`, or its first refusal.
fn says(p: &Plans) -> Option<&'static str> {
    undeclared::<LmLibrary<TpuKernels<V6e>>>(&checked(&p.deployment), p.origins.clone())
}

fn whole(p: Plans) -> Plans {
    joined(p, (V6E, |_| Merging::WholeStep))
}

/// The merged units of plan `q`.
fn merged_units(p: &Plans, q: usize) -> Vec<usize> {
    let units = p.deployment.plans[q].units.iter().enumerate();
    let merged = units.filter(|(_, u)| {
        let origin = p.origins[u.contract.0 as usize].as_ref();
        origin.is_some_and(|o| o.join.is_some())
    });
    merged.map(|(u, _)| u).collect()
}

/// `of` asked of each of `all`, so many at a time.
fn side_by_side<T: Sync, R: Send>(all: &[T], hands: usize, of: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let of = &of;
    std::thread::scope(|s| {
        let some = all.chunks(all.len().div_ceil(hands));
        let asked: Vec<_> = some
            .map(|c| s.spawn(move || c.iter().map(of).collect::<Vec<_>>()))
            .collect();
        let each = asked.into_iter().map(|a| a.join().expect("a hand"));
        each.flatten().collect()
    })
}

/// The name of the table's program with the digest `digest`.
fn program(digest: &[u8]) -> String {
    let start: String = digest[..6].iter().map(|b| format!("{b:02x}")).collect();
    format!("merged_{start}")
}

/// **A start takes the whole step of each size, with the program that the table has for it.**
/// Planted at each size: the step launches another text, as if the table had lost that program, and
/// is refused for this alone.
#[test]
fn each_whole_step_is_taken_with_its_program() {
    let model = gemma_on_mesh::model();
    let said = side_by_side(STEP_SIZES, 3, |size| {
        let mut p = whole(gemma_on_mesh::plans_of(&model, &[*size]));
        let [q] = serving(&p)[..] else {
            panic!("one step size")
        };
        let merged = merged_units(&p, q);
        let [at] = merged[..] else {
            panic!("{size:?}: merged units {merged:?}")
        };
        let of = p.deployment.plans[q].units[at].contract.0 as usize;
        let join = p.origins[of].as_ref().and_then(|o| o.join.as_ref());
        let join = join.expect("parts");
        let buffers = p.deployment.plans[q].frame.buffers.len() as u64;
        let asked = question_of(join, buffers).expect("a question");
        let has = digest_for(V6E, &asked);
        let parts = join.parts.len();
        let taken = says(&p);
        let launch = &mut p.deployment.contracts[of].events[0].launches[0];
        let name = program(&launch.digest);
        assert_eq!(has.as_ref().map(|d| &d[..]), Some(&launch.digest[..]));
        launch.digest[0] ^= 1;
        let without = says(&p);
        println!(
            "START {size:?}: unit {at} of {parts} parts, program {name}: {taken:?}; without {name}: {without:?}"
        );
        (taken, without, name)
    });
    let names: std::collections::BTreeSet<_> = said.iter().map(|s| &s.2).collect();
    let taken = said.iter().filter(|s| s.0.is_none()).count();
    let refused = said.iter().filter(|s| s.1 == Some(no_program())).count();
    println!(
        "START {taken} of {} step sizes taken, {} programs asked for; {refused} refused without theirs",
        said.len(),
        names.len()
    );
    assert_eq!([taken, refused, names.len()], [STEP_SIZES.len(); 3]);
}

/// The faults of a merge that Llama and Qwen are asked for, each with its verdict there. One is not
/// for the declarations to see, and they take it.
#[test]
fn the_faults_of_a_merge_are_seen_in_gemma() {
    let right = whole(gemma_on_mesh::plans_of(&gemma_on_mesh::model(), SMALL));
    let seen = side_by_side(FAULTS, 7, |f| {
        let mut p = right.clone_plans();
        (f.plant)(&mut p.deployment);
        assert!(
            p.deployment != right.deployment,
            "{}: nothing is planted",
            f.name
        );
        let said = says(&p);
        println!("FAULT {}: {said:?}", f.name);
        // One that the declarations do not see is the plan verifier's.
        said == f.declared.map(|why| why())
    });
    let has = seen.iter().filter(|s| **s).count();
    println!("FAULT {has} of {} have their verdict", FAULTS.len());
    assert_eq!(has, FAULTS.len());
}

// ---------------------------------------------------------------- Gemma's own
type Pairs = Vec<(BufferIxWire, BufferIxWire)>;
/// A table inside a buffer: the buffer, and the table's first byte there.
type Table = (BufferIxWire, i64);

fn weight(model: &TokenModel, name: &str) -> u64 {
    let all = &model.reference.data.weights;
    let of = all.iter().find(|w| w.tensors[0].name == name);
    of.unwrap_or_else(|| panic!("no weight {name}")).node.0
}

/// Rank `rank`'s buffer on the device of the node `node`, whole or its part.
fn array(p: &Plans, q: usize, rank: usize, node: u64) -> BufferIxWire {
    let mut all = p.plans[q].homes.iter();
    let is = |h: &Home| matches!(h, Home::Value(n, _) if *n == node);
    let of = all.find(|(r, h, _)| *r == rank as u64 && is(h));
    of.unwrap_or_else(|| panic!("rank {rank} has no node {node}"))
        .2
}

fn pool(p: &Plans, q: usize, rank: usize, layer: u64) -> BufferIxWire {
    let mut all = p.plans[q].homes.iter();
    let of = all.find(|(r, h, _)| *r == rank as u64 && *h == Home::Pool(layer));
    of.expect("a pool").2
}

/// Where the table `name` is on the device: a place in an upload block, or a buffer of its own. The
/// home of a table in a block names the block's buffer and not the place.
fn table(p: &Plans, q: usize, name: &str) -> Table {
    let out = &p.plans[q];
    let named = Home::Shared(name.into());
    let mut homes = out.homes.iter();
    let (rank, _, b) = homes.find(|h| h.1 == named).expect("a table");
    for (r, home, _) in out.homes.iter().filter(|h| h.2 == *b && h.0 == *rank) {
        let Home::Block(picks, Side::Device) = home else {
            continue;
        };
        let inbox = Home::Block(*picks, Side::Inbox);
        let inbox = out.homes.iter().find(|h| h.0 == *r && h.1 == inbox);
        let inbox = inbox.expect("an inbox").2;
        let at = out.staged.iter().find(|s| s.2 == inbox && s.1 == named);
        return (*b, at.expect("a place in the block").3 as i64);
    }
    (*b, 0)
}

/// The unit of plan `q` that computes `op` with words that `is` takes and reads `node`, if one is
/// asked for.
fn computes(p: &Plans, q: usize, op: &str, is: fn(&[u64]) -> bool, node: Option<u64>) -> usize {
    let row = |b: &BodyNodeWire| &p.deployment.policy.ops[b.op as usize];
    let units = 0..p.deployment.plans[q].units.len();
    let mut of = units.filter(|u| {
        let body = contract(p, q, *u).body.iter();
        let mut reads = p.deployment.plans[q].units[*u].binding.inputs.iter();
        body.map(row).any(|o| o.id == op && is(&o.attributes))
            && node.is_none_or(|n| reads.any(|t| t.node.base.0 == n))
    });
    of.next().unwrap_or_else(|| panic!("no unit of {op}"))
}

/// The unit that stores into `pool`.
fn stores(p: &Plans, q: usize, pool: BufferIxWire) -> usize {
    let mut units = 0..p.deployment.plans[q].units.len();
    let into = |u: &usize| {
        let mut out = contract(p, q, *u).outputs.iter();
        out.any(|o| o.view.cells[0].buffer == pool)
    };
    units.find(into).expect("a store")
}

fn swap(pairs: &Pairs) -> impl Fn(BufferIxWire) -> BufferIxWire + '_ {
    |b| {
        let one = pairs.iter().find(|(x, y)| *x == b || *y == b);
        one.map_or(b, |(x, y)| if *x == b { *y } else { *x })
    }
}

/// Unit `u` runs with the buffers of each pair in each other's place, and its origin says so.
fn exchange(p: &mut Plans, q: usize, u: usize, pairs: &Pairs) {
    let to = swap(pairs);
    let c = own(p, q, u);
    renamed(c, &to);
    words_renamed(c, &to);
    let origin = p.origins.last_mut().expect("the unit's own");
    for x in origin.iter_mut().flat_map(|o| &mut o.places) {
        x.buffer = to(x.buffer);
    }
}

/// `c` takes the table `to` for the table `from` in all that it says, and nothing else. The two
/// have an entry a request.
fn other_table(c: &mut ContractWire, from: Table, to: Table) {
    let mut change = |w: &mut WordWire| {
        if (w.buffer, w.index.constant * 4) == from {
            (w.buffer, w.index.constant) = (to.0, to.1 / 4);
        }
    };
    each_word(c, &mut change);
    for e in &mut c.events {
        // `each_word` leaves the facts that two families have nothing in common.
        for a in &mut e.int_pre {
            if let AssertWire::Apart { left, right } = a {
                for f in [left, right] {
                    let terms = f.guards.iter_mut().chain([&mut f.value]);
                    let words = terms.flat_map(|t| &mut t.words);
                    words.for_each(|(_, w)| change(w));
                }
            }
        }
        for v in e.reads.iter_mut() {
            for x in v.cells.iter_mut().chain(&mut v.write_units) {
                if (x.buffer, x.offset.linear.constant) == from && x.offset.words.is_empty() {
                    (x.buffer, x.offset.linear.constant) = to;
                }
            }
        }
        for a in e.launches.iter_mut().flat_map(|l| &mut l.args) {
            if let ArgWire::Ptr { buffer, offset } = a {
                if (*buffer, offset.linear.constant) == from {
                    (*buffer, offset.linear.constant) = to;
                }
            }
        }
    }
}

fn other_place(o: &mut DeclarationOriginWire, from: Table, to: Table) {
    let mut places = o.places.iter_mut();
    let of = places.find(|x| (x.buffer, x.offset.constant) == from);
    let of = of.expect("the kernel is given the table");
    (of.buffer, of.offset.constant) = to;
}

/// The tables of the window's store that the fault about `first` exchanges.
const FIRST: &str = "first.1";
const LISTED: &str = "listed.1";

/// A fault that a planner means: planted in the plan with a unit an operator, its origins with it,
/// and then merged.
type Meant = (
    &'static str,
    fn(&mut Plans, &TokenModel, usize),
    fn() -> &'static str,
);

/// A window layer and one that sees the whole text: layers 0 and 5.
const LAYERS: [u64; 2] = [0, 5];

/// `no_program`: each kernel is what it says, so the declarations find nothing wrong but that the
/// table has no program for such a step. That a kernel is the wrong one the plan verifier has to
/// see.
const MEANT: [Meant; 5] = [
    (
        "a window layer attends to the pages of the other store, by its table",
        |p, _, q| {
            let slid: fn(&[u64]) -> bool = |w| w[5] > 0;
            let u = computes(p, q, gemma_ops::ATTENTION_SCALED, slid, None);
            let pools = |r| (pool(p, q, r, LAYERS[0]), pool(p, q, r, LAYERS[1]));
            let mut pairs: Pairs = (0..PARTS).map(pools).collect();
            let [a, b] = [0, 1].map(|s| p.stores[s].table.clone());
            pairs.push((table(p, q, &a).0, table(p, q, &b).0));
            exchange(p, q, u, &pairs);
        },
        no_program,
    ),
    (
        "a layer turns by the other table of angles",
        |p, m, q| {
            let [a, b] = [WINDOW_ANGLES, WHOLE_ANGLES].map(|n| weight(m, n));
            let u = computes(p, q, ops::LOOKUP, |_| true, Some(a));
            let pairs = (0..PARTS).map(|r| (array(p, q, r, a), array(p, q, r, b)));
            let pairs = pairs.collect();
            exchange(p, q, u, &pairs);
        },
        no_program,
    ),
    (
        "a store goes by another table `first` than the attention behind it",
        |p, _, q| {
            let u = stores(p, q, pool(p, q, 0, LAYERS[0]));
            let (from, to) = (table(p, q, FIRST), table(p, q, LISTED));
            other_table(own(p, q, u), from, to);
            let origin = p.origins.last_mut().and_then(Option::as_mut);
            other_place(origin.expect("the unit's own"), from, to);
        },
        reads_written,
    ),
    (
        "the head reads the arrays of two ranks exchanged",
        |p, m, q| {
            let node = weight(m, EMBED);
            let u = computes(p, q, ops::MATMUL, |w| w[1] == 32_776, Some(node));
            let pairs = vec![(array(p, q, 2, node), array(p, q, 3, node))];
            exchange(p, q, u, &pairs);
        },
        no_program,
    ),
    (
        "the look-up reads the arrays of two ranks exchanged",
        |p, m, q| {
            let node = weight(m, EMBED);
            let u = computes(p, q, ops::LOOKUP_ROWS, |_| true, Some(node));
            let pairs = vec![(array(p, q, 2, node), array(p, q, 3, node))];
            exchange(p, q, u, &pairs);
        },
        no_program,
    ),
];

/// A lie in the merged contract alone: its parts are right.
type Said = (
    &'static str,
    fn(&Plans, &TokenModel, usize, &mut ContractWire),
    fn() -> &'static str,
);

fn two_ranks(p: &Plans, m: &TokenModel, q: usize) -> Pairs {
    let node = weight(m, EMBED);
    vec![(array(p, q, 2, node), array(p, q, 3, node))]
}

fn two_angles(p: &Plans, m: &TokenModel, q: usize) -> Pairs {
    let [a, b] = [WINDOW_ANGLES, WHOLE_ANGLES].map(|n| weight(m, n));
    let of = |r| (array(p, q, r, a), array(p, q, r, b));
    (0..PARTS).map(of).collect()
}

fn two_pools(p: &Plans, q: usize) -> Pairs {
    let of = |r| (pool(p, q, r, LAYERS[0]), pool(p, q, r, LAYERS[1]));
    (0..PARTS).map(of).collect()
}

const SAID: [Said; 7] = [
    (
        "the pools of the two stores exchanged, the launch too",
        |p, _, q, c| renamed(c, &swap(&two_pools(p, q))),
        other_launch,
    ),
    (
        "the pools of the two stores exchanged in what is read",
        |p, _, q, c| reads_renamed(c, &swap(&two_pools(p, q))),
        other_ports,
    ),
    (
        "the two tables of angles exchanged, the launch too",
        |p, m, q, c| renamed(c, &swap(&two_angles(p, m, q))),
        other_launch,
    ),
    (
        "the two tables of angles exchanged in what is read",
        |p, m, q, c| reads_renamed(c, &swap(&two_angles(p, m, q))),
        other_ports,
    ),
    (
        "the facts of the stores by another table `first`",
        |p, _, q, c| {
            let (from, to) = (table(p, q, FIRST), table(p, q, LISTED));
            let mut other = c.clone();
            other_table(&mut other, from, to);
            let facts = other.events[0].int_pre.iter();
            for (own, of) in c.events[0].int_pre.iter_mut().zip(facts) {
                if matches!(own, AssertWire::Apart { .. }) {
                    own.clone_from(of);
                }
            }
        },
        other_ports,
    ),
    (
        "the embedding's arrays of two ranks exchanged, the launch too",
        |p, m, q, c| renamed(c, &swap(&two_ranks(p, m, q))),
        other_launch,
    ),
    (
        "the embedding's arrays of two ranks exchanged in what is read",
        |p, m, q, c| reads_renamed(c, &swap(&two_ranks(p, m, q))),
        other_ports,
    ),
];

#[test]
fn a_fault_that_the_planner_means() {
    let model = gemma_on_mesh::model();
    let right = gemma_on_mesh::plans_of(&model, SMALL);
    let q = serving(&right)[0];
    assert_eq!(says(&right), None, "the right plans, a unit an operator");
    let seen = side_by_side(&MEANT, 5, |(name, plant, why)| {
        let mut p = right.clone_plans();
        plant(&mut p, &model, q);
        // The faulty unit is declared: the lie is in the plan and not in the unit.
        let alone = says(&p);
        let p = whole(p);
        let units = merged_units(&p, q).len();
        let said = says(&p);
        println!("MEANT {name}: alone {alone:?}; {units} merged units: {said:?}");
        alone.is_none() && said == Some(why())
    });
    let has = seen.iter().filter(|s| **s).count();
    println!("MEANT {has} of {} have their verdict", MEANT.len());
    assert_eq!(has, MEANT.len());
}

#[test]
fn a_lie_in_the_merged_contract_alone() {
    let model = gemma_on_mesh::model();
    let right = whole(gemma_on_mesh::plans_of(&model, SMALL));
    let q = serving(&right)[0];
    let at = right.deployment.plans[q].units[merged_units(&right, q)[0]]
        .contract
        .0 as usize;
    let seen = side_by_side(&SAID, 7, |(name, plant, why)| {
        let mut p = right.clone_plans();
        plant(&right, &model, q, &mut p.deployment.contracts[at]);
        assert!(
            p.deployment != right.deployment,
            "{name}: nothing is planted"
        );
        let said = says(&p);
        println!("SAID {name}: {said:?}");
        said == Some(why())
    });
    let has = seen.iter().filter(|s| **s).count();
    println!("SAID {has} of {} have their verdict", SAID.len());
    assert_eq!(has, SAID.len());
}

/// What a start's check of the whole deployment says of `p`: the plan verifier first, then the
/// declarations. The refusal's rule and words, and where it is.
fn verified(model: &TokenModel, p: &Plans) -> Option<(Rule, String, String)> {
    let data = model_of(model.reference.data.clone());
    let origins = origins_of(p.origins.clone());
    let d = checked(&p.deployment);
    match verify_deployment::<LmLibrary<TpuKernels<V6e>>>(&data, &d, &origins).err()? {
        Refusal::Failed {
            rule, cause, site, ..
        } => Some((rule, cause.to_string(), format!("{site:?}"))),
        other => panic!("{other:?}"),
    }
}

/// **The plan verifier takes the merged step of Gemma**, and the declarations behind it. Planted:
/// with another text the start ends at the declarations, by the words for a program that the table
/// has not.
#[test]
fn the_plan_verifier_takes_the_merged_step() {
    let model = gemma_on_mesh::model();
    let mut p = whole(gemma_on_mesh::plans_of(&model, SMALL));
    let said = verified(&model, &p);
    println!("VERIFIED {SMALL:?}: {said:?}");
    assert_eq!(said, None);
    let q = serving(&p)[0];
    let unit = merged_units(&p, q)[0];
    let of = p.deployment.plans[q].units[unit].contract.0 as usize;
    p.deployment.contracts[of].events[0].launches[0].digest[0] ^= 1;
    let said = verified(&model, &p);
    println!("VERIFIED {SMALL:?}, another text: {said:?}");
    let lacks = |s: &(Rule, String, String)| s.0 == Rule::KernelDeclared && s.1 == no_program();
    assert!(said.as_ref().is_some_and(lacks), "{said:?}");
}

/// The faults of [`MEANT`] that the check of declarations takes are refused by the plan verifier.
#[test]
fn the_plan_verifier_refuses_what_the_declarations_take() {
    let model = gemma_on_mesh::model();
    let right = gemma_on_mesh::plans_of(&model, SMALL);
    let q = serving(&right)[0];
    let taken: Vec<&Meant> = MEANT.iter().filter(|m| (m.2)() == no_program()).collect();
    let seen = side_by_side(&taken, 4, |(name, plant, _)| {
        let mut p = right.clone_plans();
        plant(&mut p, &model, q);
        let said = verified(&model, &whole(p));
        println!("VERIFIED {name}: {said:?}");
        said.is_some_and(|(rule, ..)| rule != Rule::KernelDeclared)
    });
    let has = seen.iter().filter(|s| **s).count();
    println!(
        "VERIFIED {has} of {} are refused by the plan verifier",
        taken.len()
    );
    assert_eq!(has, taken.len());
}
