//! **What becomes of the reads and the facts of the parts in a merged unit** ([`tell`]), printed
//! for whoever judges the rule by which units are joined.
use super::stand_in::{joins, merged_as, Join};
use coral_plan_schema::data::{
    AffineWire, AssertWire, ContractWire, LinearWire, OperandWire, PortWire, VarWire, ViewWire,
};
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::Plans;
use std::collections::{BTreeMap, BTreeSet};

/// `x` in short: `d` a coordinate, `p` a parameter, `b[..]` a word of a buffer.
fn short(x: &AffineWire) -> String {
    let sum = |l: &LinearWire| {
        let mut t = vec![l.constant.to_string()];
        for (k, v) in &l.terms {
            t.push(match v {
                VarWire::Dim(d) => format!("{k}*d{d}"),
                VarWire::Param(p) => format!("{k}*p{}", p.0),
                other => format!("{k}*{other:?}"),
            });
        }
        t.join(" + ")
    };
    let words = x.words.iter();
    let words = words.map(|(k, w)| format!(" + {k}*b{}[{}]", w.buffer.0, sum(&w.index)));
    sum(&x.linear) + &words.collect::<String>()
}

/// `f` in short, each buffer by the name that `of` gives it.
fn fact(f: &AssertWire, of: &dyn Fn(u64) -> String) -> String {
    let all = |v: &[AffineWire]| v.iter().map(short).collect::<Vec<_>>().join(" and ");
    let line = |l: &LinearWire| {
        short(&AffineWire {
            linear: l.clone(),
            words: vec![],
        })
    };
    let points = |v: &[LinearWire]| v.iter().map(line).collect::<Vec<_>>().join(", ");
    let when = |v: &[AffineWire]| match v {
        [] => String::new(),
        _ => format!(" where {} >= 0", all(v)),
    };
    let mut text = match f {
        AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } => {
            let (b, g) = (points(bounds), when(guards));
            format!("for all [{b}]{g}: {} >= 0", short(conclusion))
        }
        AssertWire::Distinct {
            bounds,
            guards,
            value,
            ..
        } => {
            let (b, g) = (points(bounds), when(guards));
            format!("no two of [{b}]{g}: {}", short(value))
        }
        AssertWire::Apart { left, right } => {
            format!("apart: {} and {}", short(&left.value), short(&right.value))
        }
        AssertWire::Stores { .. } => "a value".into(),
    };
    for b in words(f) {
        text = text.replace(&format!("*b{b}["), &format!("*{}[", of(b)));
    }
    text
}

/// The buffers of whose words `f` speaks.
fn words(f: &AssertWire) -> BTreeSet<u64> {
    let of = |v: Vec<&AffineWire>| -> BTreeSet<u64> {
        let all = v.into_iter().flat_map(|a| &a.words);
        all.map(|(_, w)| w.buffer.0).collect()
    };
    match f {
        AssertWire::AllHold {
            guards,
            conclusion: a,
            ..
        }
        | AssertWire::Distinct {
            guards, value: a, ..
        } => of(guards.iter().chain([a]).collect()),
        AssertWire::Apart { left, right } => {
            let both = [left, right];
            of(both
                .into_iter()
                .flat_map(|x| x.guards.iter().chain([&x.value]))
                .collect())
        }
        AssertWire::Stores { .. } => BTreeSet::new(),
    }
}

/// `now` is port `q` with fewer members: the same cells over the same points, with another end.
fn cut(q: &PortWire, now: &PortWire) -> bool {
    q.view.cells == now.view.cells && q.view.bounds == now.view.bounds && q.members != now.members
}

/// Prints of `j`: how many ports of its parts read memory as before, go on behind the rows from
/// before the step, and are handed their value inside; the same of the read views; and each fact
/// that a part leaves or asks for and the unit does not. `op` names an operator.
pub(crate) fn tell(name: &str, j: &Join, op: &dyn Fn(u64) -> String) {
    // Who stored into a buffer, by the operators of what it stored.
    let mut stored: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
    let mut left: Vec<&AssertWire> = vec![];
    let (now, mut at) = (&j.contract, 0);
    let (mut stay, mut go_on, mut handed) = (0, 0, 0);
    let (mut views, mut made) = (0, 0);
    let mut gone: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let mut kept = [0, 0];
    let of_plan = |f: &AssertWire| words(f).iter().all(|b| *b < j.buffers);
    for k in &j.parts {
        for q in &k.inputs {
            let next = now.inputs.get(at);
            if !stored.contains_key(&q.view.cells[0].buffer.0) {
                assert_eq!(
                    next,
                    Some(q),
                    "{name}: a port that reads memory stays as it is"
                );
                (stay, at) = (stay + 1, at + 1);
            } else if next.is_some_and(|now| cut(q, now)) {
                (go_on, at) = (go_on + 1, at + 1);
            } else {
                handed += 1;
            }
        }
        for v in &k.events[0].reads {
            views += 1;
            made += usize::from(!now.events[0].reads.contains(v));
        }
        let by = |b: u64| match stored.get(&b) {
            Some(ops) => format!("<{}>", ops.iter().cloned().collect::<Vec<_>>().join("+")),
            None => format!("b{b}"),
        };
        for f in &k.events[0].int_pre {
            if now.events[0].int_pre.contains(f) {
                kept[0] += 1;
                continue;
            }
            assert!(
                left.contains(&f),
                "{name}: a demand is gone that no part meets"
            );
            *gone
                .entry(("ASKED no more, a part leaves it", fact(f, &by)))
                .or_default() += 1;
        }
        for o in &k.outputs {
            let of = match &o.source {
                OperandWire::Body(b) => op(k.body[*b as usize].op),
                _ => "a port".into(),
            };
            stored
                .entry(o.view.cells[0].buffer.0)
                .or_default()
                .insert(of);
        }
        let by = |b: u64| match stored.get(&b) {
            Some(ops) => format!("<{}>", ops.iter().cloned().collect::<Vec<_>>().join("+")),
            None => format!("b{b}"),
        };
        for f in &k.events[0].int_post {
            if now.events[0].int_post.contains(f) {
                kept[1] += 1;
                continue;
            }
            assert!(
                !of_plan(f),
                "{name}: a fact about the plan's own buffers is gone"
            );
            *gone
                .entry(("LEFT no more, with its buffer", fact(f, &by)))
                .or_default() += 1;
        }
        left.extend(&k.events[0].int_post);
    }
    assert_eq!(
        at,
        now.inputs.len(),
        "{name}: every port of the unit is one of a part"
    );
    let extended = |k: &ContractWire| {
        let args = k.body.iter().flat_map(|n| &n.args);
        args.filter(|a| matches!(a, OperandWire::Extended { .. }))
            .count()
    };
    assert_eq!(
        go_on,
        extended(now),
        "{name}: each port that goes on is one operand"
    );
    println!(
        "BECAME {name}, a unit of {} parts: {} ports: {stay} stay, {go_on} go on, {handed} handed; {views} read views, {made} of them made inside; facts asked {}, left {}",
        j.parts.len(), stay + go_on + handed, kept[0], kept[1]
    );
    for ((what, text), n) in gone {
        println!("BECAME   {n} x {what}: {text}");
    }
}

/// Whether `a` and `b` name the same bytes at each of their points.
fn same_place(a: &ViewWire, b: &ViewWire) -> bool {
    a.bounds == b.bounds && a.guards == b.guards && a.cells == b.cells
}

/// The bytes that one item of `v` names, member by member, whether or not its guards hold.
fn an_item(v: &ViewWire) -> i64 {
    let numbers: i64 = v.bounds[1..3].iter().map(|b| b.constant).product();
    numbers * v.cells.iter().map(|c| c.width as i64).sum::<i64>()
}

/// Prints of `j` what it reads and writes in one array, by who stored there: **what lay at such a
/// place before the call is held fixed for every item, unless a port shows it** (`unnamed_reads`,
/// item isolation). Arrays of one kind are one line: how many, the bytes that the call writes there
/// for an item, and what the ports in it are.
pub(crate) fn tell_held_fixed(name: &str, j: &Join, op: &dyn Fn(u64) -> String) {
    let k = &j.contract;
    let event = &k.events[0];
    let lies = |v: &ViewWire, b: u64| v.cells.iter().any(|c| c.buffer.0 == b);
    let written: BTreeSet<u64> = event
        .writes
        .iter()
        .flat_map(|v| v.cells.iter().map(|c| c.buffer.0))
        .collect();
    let args = k.body.iter().flat_map(|n| &n.args);
    let goes_on: BTreeSet<u64> = args
        .filter_map(|a| match a {
            OperandWire::Extended { init, .. } => Some(*init),
            _ => None,
        })
        .collect();
    let mut kinds: BTreeMap<String, (usize, i64)> = BTreeMap::new();
    for b in written.iter().copied() {
        let reads: Vec<&ViewWire> = event.reads.iter().filter(|v| lies(v, b)).collect();
        if reads.is_empty() {
            continue;
        }
        let writes: Vec<&ViewWire> = event.writes.iter().filter(|v| lies(v, b)).collect();
        let ports: Vec<(u64, &PortWire)> = (0..)
            .zip(&k.inputs)
            .filter(|(_, q)| lies(&q.view, b))
            .collect();
        let on = ports.iter().filter(|(p, _)| goes_on.contains(p)).count();
        let shown = |v: &&&ViewWire| ports.iter().any(|(_, q)| same_place(&q.view, v));
        let (read_shown, write_shown) = (
            reads.iter().filter(shown).count(),
            writes.iter().filter(shown).count(),
        );
        let by: BTreeSet<String> = k
            .outputs
            .iter()
            .filter(|o| lies(&o.view, b))
            .map(|o| match &o.source {
                OperandWire::Body(n) => op(k.body[*n as usize].op),
                _ => "a port".into(),
            })
            .collect();
        let bytes: i64 = writes.iter().map(|v| an_item(v)).sum();
        let by = by.into_iter().collect::<Vec<_>>().join("+");
        let view = |v: &ViewWire| {
            let g = v.guards.iter().map(short).collect::<Vec<_>>().join(" and ");
            format!("[{}] where {g}", short(&v.cells[0].offset))
        };
        let forms = if on == ports.len() {
            String::new()
        } else {
            let number = format!("*b{b}[");
            let all = [
                ("reads", reads[0]),
                ("writes", writes[0]),
                ("shows", &ports[0].1.view),
            ];
            let all = all.map(|(what, v)| format!("{what} {}", view(v)));
            format!("; {}", all.join("; ")).replace(&number, "*own[")
        };
        let kind = format!(
            "stored by {by}: {bytes} bytes an item written; {} ports in it, {on} of them end before the step's rows; read views {}, {read_shown} just as a port; write views {}, {write_shown} just as a port{forms}",
            ports.len(), reads.len(), writes.len()
        );
        let row = kinds.entry(kind).or_default();
        *row = (row.0 + 1, row.1 + bytes);
    }
    println!(
        "FIXED {name}, a unit of {} parts: {} kinds of arrays that it reads and writes",
        j.parts.len(),
        kinds.len()
    );
    for (kind, (n, bytes)) in kinds {
        println!("FIXED   {n} arrays, {bytes} bytes an item in all, each {kind}");
    }
}

/// Both of every merged unit of `plans`, each step a whole one.
pub(crate) fn of_whole_steps(name: &str, plans: Plans) {
    let old = plans.deployment.clone();
    let m = merged_as(plans, Merging::WholeStep);
    let ops = &m.plans.deployment.policy.ops;
    let all = joins(&old, &m);
    assert!(!all.is_empty(), "{name}");
    for j in &all {
        tell(name, j, &|op| ops[op as usize].id.to_string());
        tell_held_fixed(name, j, &|op| ops[op as usize].id.to_string());
    }
}
