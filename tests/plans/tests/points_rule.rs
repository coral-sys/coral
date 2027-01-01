//! The points rule (`coral_plan_units::wanted_points`) on every port and output of every plan that
//! a target gets: each has one point for each element that is asked for, and no other. DeepSeek-V4
//! has one layer of each make.
//!
//! The rule must also refuse: the served paged read of Llama with one thing wrong, each time for
//! its own cause.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test stops where a plan has no answer"
)]
use coral_plan_ir::data::{
    AffineData, AssertData, ContractData, DeploymentData, FrameData, LinearData, OperandData,
};
use coral_plan_units::kept_points::PointsKept;
use coral_plan_units::port_points::{check_port, UnitAsked};
use coral_plan_units::wanted_points::PointsWantedData;
use coral_plan_verifier::from_wire::deployment_of;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "other programs ask the rest of it")]
mod as_started;
use as_started::{on_card, started};

/// A port (`Ok`) or an output (`Err`) of a contract, by its number.
type Side = Result<usize, usize>;

fn one() -> AffineData {
    let linear = LinearData {
        constant: 1,
        terms: vec![],
        stride_terms: vec![],
    };
    AffineData {
        linear,
        words: vec![],
    }
}

/// Whether the rule shows the points of one side. A copy's output has the members of the port that
/// it copies.
fn passes(f: &FrameData, k: &ContractData, side: Side, kept: &mut PointsKept) -> bool {
    let (one, none) = (one(), Vec::new());
    let (view, members, live, pin) = match side {
        Ok(p) => {
            let q = &k.inputs[p];
            (&q.view, &q.members, &none, &q.pin)
        }
        Err(o) => {
            let q = &k.outputs[o];
            let members = match &q.source {
                OperandData::Input(p) => &k.inputs[*p as usize].members,
                _ => &one,
            };
            (&q.view, members, &q.live, &q.pin)
        }
    };
    let Ok(len) = u64::try_from(view.bounds[2].constant) else {
        return false;
    };
    let loads = coral_plan_units::port_points::loads_of(&view.cells);
    let wanted = PointsWantedData {
        view,
        items: &k.items,
        members,
        live,
        pin,
        loads: &loads,
        len,
    };
    let given = kept.given(&f.params, &k.events[0].int_pre);
    kept.ask(&given, &wanted, &mut 0)
}

/// One question for each contract of a plan: its frame and its facts are the same at each unit that
/// runs it.
struct Question<'a> {
    plan: usize,
    contract: usize,
    f: &'a FrameData,
    k: &'a ContractData,
    units: usize,
}

fn questions(d: &DeploymentData) -> Vec<Question<'_>> {
    let mut all = Vec::new();
    for (plan, p) in d.plans.iter().enumerate() {
        let mut units: BTreeMap<usize, usize> = BTreeMap::new();
        for u in &p.units {
            *units.entry(u.contract.0 as usize).or_default() += 1;
        }
        all.extend(units.into_iter().map(|(contract, units)| Question {
            plan,
            contract,
            f: &p.frame,
            k: &d.contracts[contract],
            units,
        }));
    }
    all
}

/// What came of one start's contracts: sides that pass and all sides, by the units that have them,
/// and the first that do not pass.
#[derive(Default)]
struct Told {
    yes: usize,
    all: usize,
    refused: Vec<String>,
}

impl Told {
    fn tell(&mut self, units: usize, yes: bool, at: impl Fn() -> String) {
        self.all += units;
        if yes {
            self.yes += units;
        } else if self.refused.len() < 8 {
            self.refused.push(at());
        }
    }
}

/// Each side of each contract, as a start asks them: a question that was asked before has its
/// answer. Then the whole check of each port of each unit: its points, its pin's words, its name
/// and what the unit writes.
fn ask_all(d: &DeploymentData) -> (Told, Told) {
    let (mut kept, mut t, mut ports) = (PointsKept::new(), Told::default(), Told::default());
    for q in questions(d) {
        let sides = (0..q.k.inputs.len())
            .map(Ok)
            .chain((0..q.k.outputs.len()).map(Err));
        for side in sides {
            let at = || format!("plan {} contract {} {side:?}", q.plan, q.contract);
            t.tell(q.units, passes(q.f, q.k, side, &mut kept), at);
        }
    }
    for (plan, p) in d.plans.iter().enumerate() {
        for (unit, u) in p.units.iter().enumerate() {
            let k = &d.contracts[u.contract.0 as usize];
            let mut asked = UnitAsked::new(kept.given(&p.frame.params, &k.events[0].int_pre));
            for (n, q) in k.inputs.iter().enumerate() {
                let len = q.view.bounds[2].constant as u64;
                let said = check_port(
                    &p.frame,
                    k,
                    &u.binding,
                    (n, len),
                    &mut asked,
                    &mut kept,
                    &mut 0,
                );
                ports.tell(1, said.is_ok(), || {
                    format!("plan {plan} unit {unit} port {n}: {said:?}")
                });
            }
        }
    }
    (t, ports)
}

fn every_plan_on(card: &str) -> Result<(), String> {
    let all = on_card(card)?;
    let bad = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for (t, config) in &all {
            let bad = &bad;
            s.spawn(move || {
                let built = started(t, config).expect("the plans");
                let d = deployment_of(built.plans.deployment);
                let begun = Instant::now();
                let (told, ports) = ask_all(&d);
                println!(
                    "{} on {}: {} of {} ports and outputs, whole check {} of {} ports, in {:.1?}",
                    t.name,
                    t.config.world.devices,
                    told.yes,
                    told.all,
                    ports.yes,
                    ports.all,
                    begun.elapsed()
                );
                for told in [told, ports] {
                    if told.all == 0 || told.yes != told.all {
                        let what = format!(
                            "{}: {} of {}: {:?}",
                            t.name, told.yes, told.all, told.refused
                        );
                        bad.lock().expect("no thread stops").push(what);
                    }
                }
            });
        }
    });
    let bad = bad.into_inner().expect("no thread stops");
    if bad.is_empty() {
        Ok(())
    } else {
        Err(bad.join("\n"))
    }
}

#[test]
fn every_port_and_output_on_an_h100_has_one_point_for_each_element() -> Result<(), String> {
    every_plan_on("h100")
}

#[test]
fn every_port_and_output_on_an_mi210_has_one_point_for_each_element() -> Result<(), String> {
    every_plan_on("mi210")
}

/// Whether a fact loads a word of the table that begins at entry `at`.
fn loads(a: &AssertData, at: i64) -> bool {
    let (AssertData::AllHold {
        guards,
        conclusion: v,
        ..
    }
    | AssertData::Distinct {
        guards, value: v, ..
    }) = a
    else {
        return false;
    };
    guards
        .iter()
        .chain([v])
        .flat_map(|g| &g.words)
        .any(|w| w.1.index.constant == at)
}

/// The paged read of Llama on one MI210, and four that lie: a token has another request's row too,
/// a list of starts may fall, a page is missing, nobody wrote the lengths.
#[test]
fn a_paged_read_with_one_thing_wrong_is_refused() -> Result<(), String> {
    let all = on_card("mi210")?;
    let (t, config) = all.first().ok_or("no target")?;
    let d = deployment_of(started(t, config)?.plans.deployment);
    let (f, k, p) = questions(&d)
        .into_iter()
        .find_map(|q| {
            let p = q.k.inputs.iter().position(|q| q.pin.is_some())?;
            Some((q.f.clone(), q.k.clone(), p))
        })
        .ok_or("no paged read")?;
    let mut kept = PointsKept::new();
    if !passes(&f, &k, Ok(p), &mut kept) {
        return Err("the honest read is refused".into());
    }
    let mut lies: Vec<(&str, ContractData)> = Vec::new();
    let mut lie = k.clone();
    let taken = lie.inputs[p].view.guards.remove(1);
    let pin = lie.inputs[p].pin.as_mut().ok_or("no pin")?;
    if pin.guards.len() != 2 || taken.words.len() != 1 {
        return Err("the pin has another form".into());
    }
    pin.guards.remove(1);
    lies.push(("another request's row", lie));
    let starts = taken.words[0].1.index.constant - 1;
    let mut lie = k.clone();
    lie.events[0].int_pre.retain(|a| match a {
        AssertData::AllHold {
            guards, conclusion, ..
        } => {
            !(guards.is_empty()
                && conclusion.words.len() == 2
                && conclusion
                    .words
                    .iter()
                    .any(|w| w.1.index.constant == starts)
                && conclusion
                    .words
                    .iter()
                    .any(|w| w.1.index.constant == starts + 1))
        }
        _ => true,
    });
    lies.push(("starts that may fall", lie));
    let mut lie = k.clone();
    lie.inputs[p].view.bounds[4].constant -= 1;
    lies.push(("a page too few", lie));
    let mut lie = k.clone();
    let lengths = lie.inputs[p].members.words[0].1.index.constant;
    lie.events[0].int_pre.retain(|a| !loads(a, lengths));
    lies.push(("lengths that nobody wrote", lie));
    for (what, lie) in &lies {
        if lie.events[0].int_pre.len() == k.events[0].int_pre.len()
            && lie.inputs[p].view.guards.len() == k.inputs[p].view.guards.len()
            && lie.inputs[p].view.bounds[4].constant == k.inputs[p].view.bounds[4].constant
        {
            return Err(format!("{what}: nothing was changed"));
        }
        if passes(&f, lie, Ok(p), &mut kept) {
            return Err(format!("{what}: passes"));
        }
    }
    Ok(())
}
