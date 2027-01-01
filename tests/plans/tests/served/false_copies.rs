//! **A weight's copy that is none, in the whole plans of a target of one GPU.** A contract may say
//! that an input has the values of another one from another copy (`mirror`). Where the contract is
//! of one device, the builder takes an equal view in another buffer for such a copy, so what is in
//! that buffer is the plan check's to ask (`check_mirrors`, `plan/units/src/mirror.rs`, and the
//! source of every value that is read). Here the plans are those that a start builds, and a unit
//! that reads two weights gets one input more, which says that it copies the first and reads the
//! second. Two things can be told of it: whose numbers it has, and then it is no copy; or that they
//! are the first one's, and then nobody has put them there.
use crate::served_plans::as_started::TARGETS;
use crate::served_plans::{started_once, the};
use coral_graph_ir::data::OpKindData;
use coral_graph_rewrites::derived::{derive_expansions, NodesData};
use coral_llama31_h100::H100;
use coral_llama31_mi210::MI210;
use coral_plan_ir::data::{
    ArgData, BufferData, DeploymentData, ProofHint, TargetData, UnitData, ViewData,
};
use coral_plan_ir::ids::{BufferIx, UnitIx};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_ir::terms::{affine_eq, linears_eq};
use coral_plan_dataflow::reach_reindex::{CAUSE_REINDEX_CELLS, CAUSE_REINDEX_TARGET};
use coral_plan_units::mirror::NAMES;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_server_startup::Application;
use coral_test_plans::libraries::LmLibrary;

/// A unit that reads two weights of one length: its plan, its place there, the two ports, and where
/// another unit of its plan reads a third weight of that length from another buffer.
#[derive(Clone, Copy, Debug)]
struct Two {
    plan: usize,
    unit: usize,
    ports: (usize, usize),
    other: Other,
}

/// Another unit's weight: the unit, its port, and the buffer.
#[derive(Clone, Copy, Debug)]
struct Other {
    unit: usize,
    port: usize,
    buffer: BufferIx,
}

/// Whether `t` names a whole weight of the graph.
fn is_weight(d: &DeploymentData, ns: &NodesData, t: &TargetData) -> bool {
    let subs = &ns.expansions[t.node.base.0 as usize].subs;
    let node = subs.get(t.node.sub).and_then(Option::as_ref);
    node.is_some_and(|n| matches!(d.reference_graph.kinds[n.op as usize], OpKindData::Weight))
}

/// Whether two weights have as many numbers, and these lie in the same way.
fn alike(v: &ViewData, w: &ViewData) -> bool {
    v.codec == w.codec && linears_eq(&v.bounds, &w.bounds)
}

/// The first unit that reads two weights of one form, each from one cell, while another unit of its
/// plan reads one of that form from another buffer.
fn two_weights(d: &DeploymentData, ns: &NodesData) -> Option<Two> {
    for (plan, p) in d.plans.iter().enumerate() {
        let of = |u: &UnitData| &d.contracts[u.contract.0 as usize];
        let weights = |u: &UnitData| -> Vec<usize> {
            let k = of(u);
            let all = (0..k.inputs.len()).filter(|i| is_weight(d, ns, &u.binding.inputs[*i]));
            all.filter(|i| k.inputs[*i].mirror.is_none() && k.inputs[*i].view.cells.len() == 1)
                .collect()
        };
        for (unit, u) in p.units.iter().enumerate() {
            let (k, mine) = (of(u), weights(u));
            for (at, a) in mine.iter().enumerate() {
                for b in &mine[at + 1..] {
                    let (x, y) = (&k.inputs[*a], &k.inputs[*b]);
                    let (m, n) = (&u.binding.inputs[*a].node, &u.binding.inputs[*b].node);
                    if (m.base.0, m.sub) == (n.base.0, n.sub)
                        || !alike(&x.view, &y.view)
                        || !affine_eq(&x.members, &y.members)
                    {
                        continue;
                    }
                    let here = x.view.cells[0].buffer;
                    let mut others =
                        p.units.iter().enumerate().flat_map(|(unit, v)| {
                            weights(v).into_iter().map(move |port| (unit, port))
                        });
                    let of_other = |(unit, port): (usize, usize)| {
                        let v = &of(&p.units[unit]).inputs[port].view;
                        let buffer = v.cells[0].buffer;
                        (alike(v, &x.view) && buffer != here).then_some(Other {
                            unit,
                            port,
                            buffer,
                        })
                    };
                    let Some(other) = others.find_map(of_other) else {
                        continue;
                    };
                    return Some(Two {
                        plan,
                        unit,
                        ports: (*a, *b),
                        other,
                    });
                }
            }
        }
    }
    None
}

/// Where the input that is added reads.
#[derive(Clone, Copy)]
enum From {
    /// Where port so and so of its own contract does.
    Port(usize),
    /// At the first port's place in this buffer, which the launch gets a pointer to. No unit of a
    /// served plan reads two weights of two buffers, so this one is made up.
    Buffer(BufferIx),
    /// The same in a buffer that the frame gets for it: nobody uploads into it.
    Empty,
}

/// `d` with one input more in the contract of `two`'s unit: it says that it copies the first port,
/// it reads `from`, and it has the name of port `name` and the hint that the unit and port `hint`
/// have, which says from where its value comes. A planner that lies writes the hint too.
fn with_a_copy(
    d: &DeploymentData,
    two: Two,
    from: From,
    name: usize,
    hint: (usize, usize),
) -> DeploymentData {
    let mut d = d.clone();
    let (at, first) = (d.plans[two.plan].units[two.unit].contract, two.ports.0);
    let was = d.contracts[at.0 as usize].inputs[first].view.cells[0].buffer;
    let buffer = match from {
        From::Port(_) => None,
        From::Buffer(b) => Some(b),
        From::Empty => {
            let f = &mut d.plans[two.plan].frame;
            let like = &f.buffers[was.0 as usize];
            let (of, first, count) = (like.alloc as usize, like.first, like.count);
            f.allocs.push(f.allocs[of].clone());
            let alloc = f.allocs.len() as u64 - 1;
            f.buffers.push(BufferData {
                alloc,
                first,
                count,
            });
            Some(BufferIx(f.buffers.len() as u64 - 1))
        }
    };
    let k = &mut d.contracts[at.0 as usize];
    let mut port = match from {
        From::Port(p) => k.inputs[p].clone(),
        From::Buffer(_) | From::Empty => k.inputs[first].clone(),
    };
    if let Some(b) = buffer {
        port.view.cells[0].buffer = b;
        let e = &mut k.events[0];
        let read = e
            .reads
            .iter()
            .find(|v| v.cells.len() == 1 && v.cells[0].buffer == was);
        let mut read = read.expect("the event reads the weight").clone();
        read.cells[0].buffer = b;
        e.reads.push(read);
        for l in &mut e.launches {
            let is = |a: &&ArgData| matches!(a, ArgData::Ptr { buffer, .. } if *buffer == was);
            let mut pointer = l.args.iter().find(is).expect("a pointer to it").clone();
            if let ArgData::Ptr { buffer, .. } = &mut pointer {
                *buffer = b;
            }
            l.args.push(pointer);
        }
    }
    port.mirror = Some(first as u64);
    let new = k.inputs.len() as u64;
    k.inputs.push(port);
    let runs: Vec<(usize, usize)> = (0..d.plans.len())
        .flat_map(|q| (0..d.plans[q].units.len()).map(move |u| (q, u)))
        .filter(|(q, u)| d.plans[*q].units[*u].contract == at)
        .collect();
    assert_eq!(
        runs,
        [(two.plan, two.unit)],
        "the contract is this unit's alone"
    );
    let p = &mut d.plans[two.plan];
    let unit = &mut p.units[two.unit];
    let as_ = unit.binding.inputs[name].clone();
    unit.binding.inputs.push(as_);
    let of = |h: &ProofHint| {
        let ProofHint::Pieces { unit, port, .. } = h;
        (*unit, *port)
    };
    let (theirs, mine) = (UnitIx(hint.0 as u64), UnitIx(two.unit as u64));
    let its = |h: &&ProofHint| of(h) == (Some(theirs), hint.1 as u64);
    let mut its = p
        .hints
        .iter()
        .find(its)
        .expect("the read has a hint")
        .clone();
    let ProofHint::Pieces { unit, port, .. } = &mut its;
    (*unit, *port) = (Some(mine), new);
    let last = p.hints.iter().rposition(|h| of(h).0 == Some(mine));
    p.hints.insert(last.expect("the unit's own hints") + 1, its);
    d
}

/// The rule and the cause of a refusal.
fn why(said: Result<(), Refusal>) -> Option<(Rule, &'static str)> {
    match said {
        Err(Refusal::Failed { rule, cause, .. }) => Some((rule, cause)),
        Err(other) => panic!("another refusal: {other:?}"),
        Ok(()) => None,
    }
}

/// What the plan check says of `target`'s plans with each false copy, and of the right ones.
fn asked(target: &Application) -> Result<(), String> {
    let (_, text) = TARGETS
        .iter()
        .find(|(t, _)| (t.name, t.config.world.devices) == (target.name, 1))
        .ok_or("no target of one GPU by that name")?;
    let of = started_once(the(target)?, text)?;
    let model: ModelData = model_of(of.model.clone());
    let d = deployment_of(of.plans.deployment.clone());
    let says = |d: &DeploymentData| why(verify_plan::<LmLibrary>(&model, d).map(|_| ()));
    assert_eq!(says(&d), None, "{}: the right plans", target.name);
    let (ns, _) = derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the graph");
    let two = two_weights(&d, &ns).ok_or("no unit reads two weights of one form")?;
    let (a, b) = two.ports;
    let (one, two_) = ((two.unit, a), (two.unit, b));
    let (other, its) = (two.other.buffer, (two.other.unit, two.other.port));
    // The cause of each refusal: two names for a copy; a place that is not the named fact's; a name
    // that is not the named fact's.
    let refused = |rule, cause| Some((rule, cause));
    let two_names = refused(Rule::Bindings, NAMES);
    let place = refused(Rule::ReachingDefs, CAUSE_REINDEX_CELLS);
    let names = refused(Rule::ReachingDefs, CAUSE_REINDEX_TARGET);
    let cases = [
        // It has to pass, or a refusal of the others says nothing: the place is looked at twice.
        ("the first weight itself", From::Port(a), a, one, None),
        (
            "another weight by its own name",
            From::Port(b),
            b,
            two_,
            two_names,
        ),
        // The lie: the first one's name, and the second one's place. The hint can say either.
        (
            "another weight, hint of the first",
            From::Port(b),
            a,
            one,
            place,
        ),
        (
            "another weight, its own hint",
            From::Port(b),
            a,
            two_,
            names,
        ),
        // The same with a place in another buffer, and in one that nobody fills.
        (
            "another buffer, hint of the first",
            From::Buffer(other),
            a,
            one,
            place,
        ),
        (
            "another buffer, its own hint",
            From::Buffer(other),
            a,
            its,
            names,
        ),
        ("a buffer that nobody fills", From::Empty, a, one, place),
    ];
    println!("FALSE COPY {}: {two:?}", target.name);
    let said = cases.map(|(what, from, name, hint, has_to)| {
        let word = says(&with_a_copy(&d, two, from, name, hint));
        println!("FALSE COPY {}, {what}: {word:?}", target.name);
        (what, word, has_to)
    });
    for (what, word, has_to) in said {
        assert_eq!(word, has_to, "{}, {what}", target.name);
    }
    Ok(())
}

#[test]
fn the_h100_s_llama_with_a_false_copy_of_a_weight_is_refused() -> Result<(), String> {
    asked(&H100)
}

#[test]
fn the_mi210_s_llama_with_a_false_copy_of_a_weight_is_refused() -> Result<(), String> {
    asked(&MI210)
}
