//! **Whether each contract on the mesh says the range of every number that it counts by**: Llama
//! 3.1 8B's plans over eight ranks, with neighbouring units merged as they
//! are served, and unit by unit. For each launch of a program: every live count of the kernels in
//! it (rows, requests, pages), and every other number of the plan that its arguments or views read,
//! has both sides of its range among the facts that the launch asks for (`int_pre`), and the upper
//! side is at most the size that the kernels were captured at. Copies between host and device,
//! and those that the host makes itself, have no program: their numbers are counted and nothing is
//! asked of them.
//!
//! Only a fact about the one number counts, with no condition on it, as `in_ranges![]` writes it.
//! The plan's own ranges (`FrameWire::params`) are not read for the answer: they are printed.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
/// The target of Llama whose programs this lowering writes.
type Of = coral_llama31_tpu::TpuV6e;
/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V6e;

#[path = "mesh/plans.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod llama_plans;

use coral_kernel_tpu::binaries::ALL;
use coral_kernel_tpu::declared::declared;
use coral_plan_schema::binary::Binary;
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::*;
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_llama31_tpu::Form;
use coral_planner_lm::merge::{merge, HowFar};
use coral_planner_lm::plan::Plans;
use llama_plans::{ClonePlans, PLANS};
use std::collections::{BTreeMap, BTreeSet};

/// The numbers of a plan, by their places in its frame.
type Params = BTreeSet<u64>;

fn in_linear(l: &LinearWire, all: &mut Params) {
    all.extend(l.terms.iter().filter_map(|(_, v)| match v {
        VarWire::Param(p) => Some(p.0),
        _ => None,
    }));
}

fn in_affine(a: &AffineWire, all: &mut Params) {
    in_linear(&a.linear, all);
    a.words.iter().for_each(|(_, w)| in_linear(&w.index, all));
}

fn in_view(v: &ViewWire, all: &mut Params) {
    v.bounds.iter().for_each(|l| in_linear(l, all));
    v.guards.iter().for_each(|a| in_affine(a, all));
    let cells = v.cells.iter().chain(&v.write_units);
    cells.for_each(|c| in_affine(&c.offset, all));
    in_linear(&v.lane, all);
}

fn in_pin(p: Option<&PinWire>, all: &mut Params) {
    if let Some(p) = p {
        p.guards.iter().for_each(|a| in_affine(a, all));
        in_linear(&p.count, all);
    }
}

fn in_operand(o: &OperandWire, all: &mut Params) {
    if let OperandWire::Carry { cont, .. } = o {
        in_affine(cont, all);
    }
}

/// The numbers that a contract counts by: in its launches, their views, its items and its ports.
/// Its facts are not looked at.
fn counted_by(k: &ContractWire) -> Params {
    let mut all = Params::new();
    let a = &mut all;
    for e in &k.events {
        e.reads.iter().chain(&e.writes).for_each(|v| in_view(v, a));
        for l in &e.launches {
            l.grid.iter().chain(&l.block).for_each(|n| in_affine(n, a));
            for arg in &l.args {
                match arg {
                    ArgWire::Ptr { offset: n, .. } | ArgWire::Scalar { value: n, .. } => {
                        in_affine(n, a);
                    }
                    ArgWire::Null => {}
                }
            }
        }
    }
    in_affine(&k.items, a);
    for p in &k.inputs {
        in_view(&p.view, a);
        in_affine(&p.members, a);
        p.zero.iter().for_each(|n| in_affine(n, a));
        in_pin(p.pin.as_ref(), a);
    }
    for b in &k.body {
        in_affine(&b.len, a);
        b.args.iter().for_each(|o| in_operand(o, a));
    }
    for o in &k.outputs {
        in_view(&o.view, a);
        in_operand(&o.source, a);
        o.live.iter().for_each(|n| in_affine(n, a));
        in_pin(o.pin.as_ref(), a);
    }
    all
}

/// One side of a number's range.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
    Least(i64),
    Most(i64),
}

/// The side that a fact says of one number: `x + c >= 0` or `c - x >= 0`, always.
fn side(f: &AssertWire) -> Option<(u64, Side)> {
    let AssertWire::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = f
    else {
        return None;
    };
    let l = &conclusion.linear;
    let plain = conclusion.words.is_empty() && l.stride_terms.is_empty();
    match &l.terms[..] {
        [(n, VarWire::Param(p))] if plain && bounds.is_empty() && guards.is_empty() => match n {
            1 => Some((p.0, Side::Least(-l.constant))),
            -1 => Some((p.0, Side::Most(l.constant))),
            _ => None,
        },
        _ => None,
    }
}

/// The sides that all facts together say of number `p`.
fn range(facts: &[(u64, Side)], p: u64) -> (Option<i64>, Option<i64>) {
    let of = || facts.iter().filter(|f| f.0 == p).map(|f| f.1);
    let least = of().filter_map(|s| match s {
        Side::Least(n) => Some(n),
        Side::Most(_) => None,
    });
    let most = of().filter_map(|s| match s {
        Side::Most(n) => Some(n),
        Side::Least(_) => None,
    });
    (least.max(), most.min())
}

/// What a contract needs a range of.
#[derive(Default, Clone, Debug)]
struct Number {
    /// Its names in the kernels of the unit.
    names: BTreeSet<&'static str>,
    /// The smallest size that one of these was captured at for it.
    captured: Option<i64>,
    /// An argument or a view reads it.
    read: bool,
}

impl Number {
    fn name(&self) -> String {
        if self.names.is_empty() {
            return "a number that no kernel names".into();
        }
        self.names.iter().copied().collect::<Vec<_>>().join("+")
    }
}

/// The names of a kernel's numbers, and its program.
type NamesAndProgram = (Vec<&'static str>, &'static Binary);

/// The declarations that were asked, each once, by the kernel's name, its variant and its sizes.
#[derive(Default)]
struct Declared(BTreeMap<(String, u64, Vec<i64>), NamesAndProgram>);

impl Declared {
    fn of(&mut self, o: &DeclarationOriginWire) -> &NamesAndProgram {
        let key = (o.name.clone(), o.variant, o.sizes.clone());
        self.0.entry(key).or_insert_with(|| {
            let d = declared(&o.name, o.variant, &o.sizes);
            let d = d.unwrap_or_else(|| panic!("{} is not declared", o.name));
            let [entry] = d.builds[..] else {
                panic!("{}: {} programs", o.name, d.builds.len())
            };
            let b = ALL.iter().flat_map(|l| l.iter()).find(|b| b.entry == entry);
            let b = b.unwrap_or_else(|| panic!("no program {entry}"));
            (d.params.iter().map(|p| p.name).collect(), b)
        })
    }
}

/// The name of the program's own size for a kernel's live count. `None`: the kernel's text does not
/// call this number a live count.
fn size_name(b: &Binary, name: &str) -> Option<&'static str> {
    let picks = b.consts.iter().any(|c| c.0 == "OF_ROWS");
    match name {
        "rows" | "tokens" if picks => Some("OF_ROWS"),
        "rows" | "tokens" | "picks" | "emitted" => Some("ROWS"),
        "requests" => Some("REQUESTS"),
        "prev" => Some("KEPT"),
        "pages" => Some("PAGES"),
        "slots" => None,
        _ => panic!("{}: what is {name}?", b.entry),
    }
}

/// The parts of a contract that has an origin: itself, or the kernels merged into it.
fn parts(o: &DeclarationOriginWire) -> Vec<&DeclarationOriginWire> {
    match &o.join {
        Some(j) => j.parts.iter().map(|p| &p.origin).collect(),
        None => vec![o],
    }
}

/// The numbers of a contract with programs that need a range, and the names of those that only its
/// facts speak of.
fn numbers(
    k: &ContractWire,
    origin: &DeclarationOriginWire,
    known: &mut Declared,
) -> (BTreeMap<u64, Number>, Vec<&'static str>) {
    let read = counted_by(k);
    let mut all: BTreeMap<u64, Number> = BTreeMap::new();
    for p in &read {
        all.entry(*p).or_default().read = true;
    }
    let mut left = vec![];
    for part in parts(origin) {
        let (names, b) = known.of(part);
        assert_eq!(names.len(), part.params.len(), "{}", part.name);
        let mut sizes = part.sizes.iter();
        for (name, p) in names.iter().zip(&part.params) {
            let Some(own) = size_name(b, name) else {
                if let Some(n) = all.get_mut(&p.0) {
                    n.names.insert(name);
                } else {
                    left.push(*name);
                }
                continue;
            };
            // A live count has the size of its place in the header; the program says the same where
            // it has that size at all: a store of rows has none for its requests.
            let size = *sizes
                .next()
                .unwrap_or_else(|| panic!("{}: no size", part.name));
            if let Some(c) = b.consts.iter().find(|c| c.0 == own) {
                assert_eq!(c.1 as i64, size, "{}: {own}", b.entry);
            } else {
                assert!(own == "REQUESTS", "{} has no {own}", b.entry);
            }
            let n = all.entry(p.0).or_default();
            n.names.insert(name);
            n.captured = Some(n.captured.map_or(size, |c| c.min(size)));
        }
        assert!(sizes.next().is_none(), "{}: a size of no count", part.name);
    }
    (all, left)
}

/// What is wrong with the range that the facts give number `p`.
fn fault(facts: &[(u64, Side)], p: u64, n: &Number) -> Option<String> {
    let why = match (range(facts, p), n.captured) {
        ((None, None), _) => "has no range".into(),
        ((None, _), _) => "has no least".into(),
        ((_, None), _) => "has no most".into(),
        ((Some(least), _), _) if least < 0 => format!("may be {least}"),
        ((_, Some(most)), Some(size)) if most > size => {
            format!("may be {most}, and a program has {size}")
        }
        _ => return None,
    };
    Some(format!("{} (number {p}) {why}", n.name()))
}

fn faults(facts: &[(u64, Side)], all: &BTreeMap<u64, Number>) -> Vec<String> {
    all.iter()
        .filter_map(|(p, n)| fault(facts, *p, n))
        .collect()
}

/// Four faults in the range of each number of a contract, each of which has to be named, by the
/// number's name and its reason, and nothing else: how many there were.
fn planted(facts: &[(u64, Side)], all: &BTreeMap<u64, Number>) -> usize {
    let without = |p: u64, least: bool, most: bool| -> Vec<(u64, Side)> {
        let stays = |f: &&(u64, Side)| {
            f.0 != p
                || match f.1 {
                    Side::Least(_) => !least,
                    Side::Most(_) => !most,
                }
        };
        facts.iter().filter(stays).copied().collect()
    };
    let mut seen = 0;
    for (p, n) in all {
        let mut wrong = vec![
            (without(*p, true, true), "has no range"),
            (without(*p, true, false), "has no least"),
            (without(*p, false, true), "has no most"),
        ];
        if let Some(size) = n.captured {
            let mut f = without(*p, false, true);
            f.push((*p, Side::Most(size + 1)));
            wrong.push((f, "and a program has"));
        }
        for (f, why) in wrong {
            let said = faults(&f, all);
            let [one] = &said[..] else {
                panic!("{} {why}: {said:?}", n.name())
            };
            let named = one.starts_with(&format!("{} (number {p}) ", n.name()));
            assert!(named && one.contains(why), "{} {why}: {one}", n.name());
            seen += 1;
        }
    }
    seen
}

/// How often a number had its range, of how often it was asked.
#[derive(Default)]
struct Tally {
    good: usize,
    all: usize,
    /// Of these, how often an argument or a view reads it.
    read: usize,
    /// The ranges that the contracts say, with the captured size and the plan's own range.
    said: BTreeSet<String>,
}

/// Asks all launches of the plans, prints what was found, and gives what is wrong.
fn asked(what: &str, plans: &Plans) -> Vec<String> {
    let d = &plans.deployment;
    let mut known = Declared::default();
    let mut by: BTreeMap<String, Tally> = BTreeMap::new();
    let mut wrong = vec![];
    let (mut launches, mut good, mut merged) = (0, 0, 0);
    let (mut copies, mut copied, mut copied_good) = (0, 0, 0);
    let (mut faults_seen, mut contracts) = (0, BTreeSet::new());
    let mut in_facts: BTreeMap<&str, usize> = BTreeMap::new();
    for (q, plan) in d.plans.iter().enumerate() {
        for (u, unit) in plan.units.iter().enumerate() {
            let at = unit.contract.0 as usize;
            let k = &d.contracts[at];
            for e in &k.events {
                let facts: Vec<_> = e.int_pre.iter().filter_map(side).collect();
                let no_program = |l: &LaunchWire| {
                    let kind = &d.devices[l.device as usize].kind;
                    l.peer.is_some() || !matches!(kind, DeviceKindWire::Device { .. })
                };
                if e.launches.iter().any(no_program) {
                    let all = counted_by(k);
                    let has = |p: &&u64| matches!(range(&facts, **p), (Some(_), Some(_)));
                    copies += e.launches.len();
                    copied += all.len();
                    copied_good += all.iter().filter(has).count();
                    continue;
                }
                assert_eq!(e.launches.len(), 1, "plan {q} unit {u}");
                let Some(origin) = plans.origins[at].as_ref() else {
                    wrong.push(format!("plan {q} unit {u}: a launch of no known kernel"));
                    continue;
                };
                merged += usize::from(origin.join.is_some());
                let (all, left) = numbers(k, origin, &mut known);
                left.iter()
                    .for_each(|n| *in_facts.entry(*n).or_default() += 1);
                launches += 1;
                let mut here = vec![];
                for (p, n) in &all {
                    let t = by.entry(n.name()).or_default();
                    let fault = fault(&facts, *p, n);
                    t.all += 1;
                    t.good += usize::from(fault.is_none());
                    t.read += usize::from(n.read);
                    let (least, most) = range(&facts, *p);
                    let (lo, hi) = plan.frame.params[*p as usize];
                    t.said.insert(format!(
                        "{least:?} to {most:?} of {:?}, plan {lo} to {hi}",
                        n.captured
                    ));
                    here.extend(fault);
                }
                if here.is_empty() && !all.is_empty() {
                    good += 1;
                    if contracts.insert(at) {
                        faults_seen += planted(&facts, &all);
                    }
                }
                let role = &plans.plans[q].role;
                wrong.extend(
                    here.iter()
                        .map(|w| format!("plan {q} {role:?} unit {u}: {w}")),
                );
            }
        }
    }
    let (n, m) = by.values().fold((0, 0), |s, t| (s.0 + t.good, s.1 + t.all));
    println!("RANGES {what}: {good} of {launches} launches ({merged} merged), {n} of {m} numbers");
    for (name, t) in &by {
        println!("  {name}: {} of {}, {} read", t.good, t.all, t.read);
        t.said.iter().for_each(|s| println!("    {s}"));
    }
    println!("  in no view, a fact alone or nothing speaks of it: {in_facts:?}");
    println!("  copies: {copies}, {copied_good} of {copied} of their numbers have both sides");
    println!(
        "  planted: {faults_seen} faults in {} contracts, each named",
        contracts.len()
    );
    if launches == 0 || m == 0 || faults_seen == 0 {
        wrong.push(format!("{what}: nothing was asked"));
    }
    for w in wrong.iter().take(40) {
        println!("  WRONG {w}");
    }
    wrong
}

/// The plans unit by unit, then with neighbouring units merged.
fn both(model: &str, plans: Plans, far: HowFar<'_>) {
    let mut wrong = asked(&format!("{model}, single"), &plans);
    let one = |all: &[LaunchWire], inside: &BTreeSet<_>| {
        as_one_launch(all, inside).expect("a unit has a launch")
    };
    let now = merge(plans, far, &one).unwrap_or_else(|e| panic!("not merged: {e:?}"));
    wrong.extend(asked(&format!("{model}, merged"), &now.plans));
    assert!(
        wrong.is_empty(),
        "{} wrong, the first: {}",
        wrong.len(),
        wrong[0]
    );
}

#[test]
fn llama_says_the_range_of_each_number() {
    both("Llama", PLANS.clone_plans(), &Of::merging);
}
