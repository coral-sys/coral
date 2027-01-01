//! **Each choice of experts behind a value of DeepSeek-V4 is a number of an expert, and the plan
//! knows it**: the experts' kernels have no value for a row whose choices all name none, so each
//! unit that states a value asks the range of the launch that reads the list, and some launch in
//! front has left that very fact: the GPU's own router, or the kernel that reads the table of the
//! first layers. A drafter's plan states no value. There GPU 0 chose for all and nothing gives the
//! range of a copy; the contract asks it for the value alone, so the start has such a plan leave
//! it out. Each link is broken here by itself. DeepSeek-V4 has a layer of each make here; no GPU
//! runs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_deepseek4_h100::{H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS};
use coral_device_h100::H100Kernels;
use coral_plan_ir::data::{AssertData, DeploymentData, EventData, SrcData};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_planner_lm::plan::PlanRole;
use coral_server_startup::Application;
use coral_test_plans::libraries::V4Library;
use std::collections::BTreeMap;

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "the list of targets")]
mod as_started;

/// The contract of the experts.
const EXPERTS: &str = "sorted_fp4_experts";
/// The greatest number that names an expert.
const LAST: i64 = 255;

/// The number of the one word that `a` speaks of, its buffer, where `a` says that each word of a
/// list is `least` or more (`by` is 1) or `-least` or less (-1).
fn of_each_word(a: &AssertData, by: i64, least: i64) -> Option<u64> {
    let AssertData::AllHold {
        rank: 1,
        guards,
        conclusion,
        ..
    } = a
    else {
        return None;
    };
    let line = &conclusion.linear;
    match &conclusion.words[..] {
        [(k, w)]
            if *k == by
                && guards.is_empty()
                && line.constant == least
                && line.terms.is_empty()
                && line.stride_terms.is_empty() =>
        {
            Some(w.buffer.0)
        }
        _ => None,
    }
}

/// Who left the range of the choices, by the name of its contract, and for how many units; and how
/// many units state no value and ask nothing.
type Makers = (BTreeMap<String, usize>, usize);

/// [`Makers`] of the plans `d`.
///
/// # Errors
/// A unit that states a value and does not ask the range of its choices once, or one that states
/// none and asks: its plan, its number and the variant of the contract.
fn makers(d: &DeploymentData, names: &[Option<OriginData>]) -> Result<Makers, String> {
    let mut n = Makers::default();
    for (q, p) in d.plans.iter().enumerate() {
        for (at, u) in p.units.iter().enumerate() {
            let k = &d.contracts[u.contract.0 as usize];
            let of = |c: u64| names[c as usize].as_ref();
            let Some(own) = of(u.contract.0).filter(|o| o.name == EXPERTS) else {
                continue;
            };
            let states = !k.outputs.is_empty();
            let mut asked = 0;
            for (e, srcs) in k.events.iter().zip(&u.int_srcs) {
                let facts = || e.int_pre.iter().zip(&srcs.srcs);
                let from = facts().find_map(|(a, s)| Some((of_each_word(a, 1, 0)?, s)));
                let to = facts().find_map(|(a, s)| Some((of_each_word(a, -1, LAST)?, s)));
                let (Some((low, by)), Some((high, and))) = (from, to) else {
                    continue;
                };
                if low != high {
                    continue;
                }
                let (SrcData::Post { unit, .. }, SrcData::Post { unit: other, .. }) = (by, and)
                else {
                    return Err(format!("plan {q} unit {at}: no launch left the range"));
                };
                assert_eq!(unit, other, "two units left the range of one list");
                let maker = of(p.units[*unit as usize].contract.0).map_or("", |o| o.name.as_str());
                *n.0.entry(maker.to_string()).or_default() += 1;
                asked += 1;
            }
            if asked != usize::from(states) {
                return Err(format!(
                    "plan {q} unit {at}: variant {} {:?} states a value: {states}, asks the range {asked} times",
                    own.variant, own.args
                ));
            }
            n.1 += usize::from(!states);
        }
    }
    Ok(n)
}

fn plans(target: &Application, config: &str) -> (as_started::AsStarted, Vec<Option<OriginData>>) {
    let mut made = as_started::started(target, config).expect("the plans");
    let names = origins_of(std::mem::take(&mut made.plans.origins));
    (made, names)
}

/// The config of a listed target, with a layer of each make.
fn config(t: &Application) -> String {
    let mut all = as_started::TARGETS.iter();
    let (_, text) = all.find(|(l, _)| l.name == t.name).expect("listed");
    as_started::quick(text).expect("its config.json")
}

/// Each experts' unit of both targets, by who left the range of its choices.
#[test]
fn each_unit_with_a_value_finds_the_range_of_its_choices() {
    // Two layers of the four take a table and two a router; four GPUs; eight sizes of a step. The
    // drafter's units: every pass of every plan.
    for (t, passes) in [(&H100_DEEPSEEK4, 0), (&H100_DEEPSEEK4_DRAFTS, 1)] {
        let (made, names) = plans(t, &config(t));
        let d = deployment_of(made.plans.deployment);
        let (by, without) = makers(&d, &names).unwrap_or_else(|why| panic!("{}: {why}", t.name));
        println!("{}: {by:?}, {without} units without a value", t.name);
        let steps = [("router_by_token", 64), ("router_on_each", 64)];
        assert_eq!(
            by,
            steps.map(|(n, k)| (n.to_string(), k)).into(),
            "{}",
            t.name
        );
        assert_eq!(without > 0, passes > 0, "{}: {without}", t.name);
    }
}

/// The server's plans with the drafter, as its verified startup is given them.
struct Built {
    m: ModelData,
    d: DeploymentData,
    origins: Vec<Option<OriginData>>,
    /// The plan of the step of 48 rows.
    step: usize,
}

fn built() -> Built {
    let (made, origins) = plans(&H100_DEEPSEEK4_DRAFTS, &config(&H100_DEEPSEEK4_DRAFTS));
    let of_48 =
        |p: &PlanRole| matches!(p, PlanRole::Serving(c) if (c.requests, c.tokens) == (8, 48));
    Built {
        step: made
            .plans
            .plans
            .iter()
            .position(|p| of_48(&p.role))
            .expect("the step of 48 rows"),
        m: model_of(made.model),
        d: deployment_of(made.plans.deployment),
        origins,
    }
}

/// Changes the number of the fact "each word of `list` is 255 at the most" among `facts` to 256.
/// How many there were.
fn let_256_through<'a>(facts: impl Iterator<Item = &'a mut AssertData>, list: u64) -> usize {
    let mut changed = 0;
    for f in facts.filter(|f| of_each_word(f, -1, LAST) == Some(list)) {
        if let AssertData::AllHold { conclusion, .. } = f {
            conclusion.linear.constant = LAST + 1;
            changed += 1;
        }
    }
    changed
}

impl Built {
    /// The contract that leaves the range of a list in the step, by its name, and the list.
    fn maker(&self, name: &str) -> (usize, u64) {
        let units = &self.d.plans[self.step].units;
        let is = |c: usize| self.origins[c].as_ref().is_some_and(|o| o.name == name);
        let c = units
            .iter()
            .map(|u| u.contract.0 as usize)
            .find(|c| is(*c))
            .expect("a maker");
        let left = |e: &EventData| {
            let taken = self.lists();
            let mut all = e.int_post.iter().filter_map(|f| of_each_word(f, -1, LAST));
            all.find(|b| taken.contains(b))
        };
        let list = self.d.contracts[c].events.iter().find_map(left);
        (c, list.expect("a list that experts take"))
    }

    /// The contracts of the experts in the step.
    fn experts(&self) -> Vec<usize> {
        let units = self.d.plans[self.step]
            .units
            .iter()
            .map(|u| u.contract.0 as usize);
        units
            .filter(|c| self.origins[*c].as_ref().is_some_and(|o| o.name == EXPERTS))
            .collect()
    }

    /// The lists that they ask to hold experts' numbers.
    fn lists(&self) -> Vec<u64> {
        let of = |c: usize| {
            self.d.contracts[c].events[0]
                .int_pre
                .iter()
                .find_map(|f| of_each_word(f, -1, LAST))
        };
        self.experts().into_iter().filter_map(of).collect()
    }

    /// Why a startup refuses the plans changed by `fault`: the rule of the plan check alone, and
    /// with the kernels' declarations.
    fn refused(&self, what: &str, fault: impl FnOnce(&mut DeploymentData)) -> [Option<Rule>; 2] {
        let mut d = self.d.clone();
        fault(&mut d);
        let both = [
            verify_plan::<V4Library<H100Kernels>>(&self.m, &d).err(),
            verify_deployment::<V4Library<H100Kernels>>(&self.m, &d, &self.origins).err(),
        ];
        println!("PLANTED {what}: {both:?}");
        both.map(|r| match r {
            Some(Refusal::Failed { rule, .. }) => Some(rule),
            Some(other) => panic!("{what}: {other:?}"),
            None => None,
        })
    }
}

/// **Each link is needed**: one that lets the number 256 through is refused by the start's own
/// check, by the rule that each fact has its source.
#[test]
fn a_link_that_lets_256_through_is_refused() {
    let b = built();
    assert_eq!(
        b.refused("nothing", |_| ()),
        [None, None],
        "nothing planted"
    );
    for name in ["router_on_each", "router_by_token"] {
        let (c, list) = b.maker(name);
        let both = b.refused(name, |d| {
            let left = d.contracts[c]
                .events
                .iter_mut()
                .flat_map(|e| &mut e.int_post);
            assert_eq!(let_256_through(left, list), 1);
        });
        assert_eq!(both, [Some(Rule::ReachingDefs); 2], "{name}");
    }
    let (c, list) = (b.experts()[0], b.lists()[0]);
    let both = b.refused("the experts ask for 256 at the most", |d| {
        assert_eq!(
            let_256_through(d.contracts[c].events[0].int_pre.iter_mut(), list),
            1
        );
    });
    assert_eq!(both, [Some(Rule::ReachingDefs); 2], "the experts");
}

/// Takes the asks that `is` picks out of the contract `c` of `d`, and the source of each out of
/// every unit that runs it. How many there were.
fn drop_asks(d: &mut DeploymentData, c: usize, is: impl Fn(&AssertData) -> bool) -> usize {
    fn keep<T>(all: &mut Vec<T>, out: &[bool]) {
        assert_eq!(all.len(), out.len(), "one source for each ask");
        let mut out = out.iter();
        all.retain(|_| out.next() == Some(&false));
    }
    let events = &mut d.contracts[c].events;
    let picked: Vec<Vec<bool>> = events
        .iter()
        .map(|e| e.int_pre.iter().map(&is).collect())
        .collect();
    for (e, out) in events.iter_mut().zip(&picked) {
        keep(&mut e.int_pre, out);
    }
    let units = d.plans.iter_mut().flat_map(|p| &mut p.units);
    for u in units.filter(|u| u.contract.0 as usize == c) {
        for (s, out) in u.int_srcs.iter_mut().zip(&picked) {
            keep(&mut s.srcs, out);
        }
    }
    picked.iter().flatten().filter(|out| **out).count()
}

/// **The start itself refuses a plan that does not ask what the contract asks**: a step that states
/// a value and does not ask the range of the choices, and a pass of the drafter, which leaves that
/// out by right, without another ask. The plan check alone knows no contract and takes both.
#[test]
fn a_plan_that_leaves_an_ask_out_is_refused_by_the_start() {
    let b = built();
    let undeclared = [None, Some(Rule::KernelDeclared)];
    let (step, list) = (b.experts()[0], b.lists()[0]);
    let both = b.refused("a step that does not ask the range", |d| {
        let range = |f: &AssertData| {
            let word = of_each_word(f, -1, LAST).or(of_each_word(f, 1, 0));
            word == Some(list)
        };
        assert_eq!(drop_asks(d, step, range), 2);
    });
    assert_eq!(both, undeclared, "the step");
    // Its first launch asks that each lock is 0: at least, and at most.
    let units = b.d.plans.iter().flat_map(|p| &p.units);
    let pass = units
        .map(|u| u.contract.0 as usize)
        .find(|c| {
            let own = b.origins[*c].as_ref().is_some_and(|o| o.name == EXPERTS);
            own && b.d.contracts[*c].outputs.is_empty()
        })
        .expect("a pass of the drafter with experts");
    let both = b.refused("a pass that does not ask for free locks", |d| {
        assert!(drop_asks(d, pass, |f| of_each_word(f, -1, 0).is_some()) > 0);
    });
    assert_eq!(both, undeclared, "the pass");
}
