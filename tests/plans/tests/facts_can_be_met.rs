//! **Can the facts that a served kernel promises all hold at once?** For each contract that a card
//! runs, of each served target but DeepSeek-V4's two, and that leaves integer facts: words are
//! looked for that meet what its first event asks and keep what each event leaves, where only the
//! words that the event may write can change. Asked at the least, the middle and the largest
//! numbers of a launch. A contract whose facts contradict each other would make every check that
//! goes by them say yes to anything.
//!
//! A test program, no proof (`search.rs` says how it looks). It says that a right result can be,
//! and not that the kernel gives one. A contract without an answer turns the test red as one that
//! contradicts itself does, each by its name.
//!
//! *Operators' values.* Some facts speak of a word that an operator's value stands in, as of an
//! expert's number. The words found are then none that the operator gave. So each such fact is held
//! against what the operator's definition says of its values, and one that is of no form known here
//! turns the test red.
//!
//! *Not asked:* DeepSeek-V4, whose boxes take the search far longer than a day's test may; launches
//! of the host, and copies between two GPUs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_plan_ir::data::*;
use coral_plan_verifier::from_wire::deployment_of;
use coral_spec::model::value::WordKindData;
use search::{at_numbers, facts_of, linear, Found, Way, Why, Words};
use std::collections::{BTreeMap, HashMap, HashSet};

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "one program asks each part of it")]
mod as_started;
#[path = "facts_can_be_met/search.rs"]
mod search;

/// The numbers to try: the least, the middle and the largest of each parameter, where the facts
/// that name no word allow them.
fn numbers(k: &ContractData, params: &[(i64, i64)]) -> Vec<Vec<i64>> {
    let tried: [Vec<i64>; 3] = [
        params.iter().map(|x| x.0).collect(),
        params.iter().map(|x| x.0 + (x.1 - x.0) / 2).collect(),
        params.iter().map(|x| x.1).collect(),
    ];
    let mut out: Vec<Vec<i64>> = vec![];
    for p in tried {
        let fits = k.events[0].int_pre.iter().all(|a| match a {
            AssertData::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } if bounds.is_empty() && guards.is_empty() && conclusion.words.is_empty() => {
                linear(&conclusion.linear, &p, &[]) >= 0
            }
            _ => true,
        });
        if fits && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// The contract's facts, its writes to the words that they read and its values there, with the
/// buffers numbered as they come: two contracts with one text have one answer.
struct Text {
    out: String,
    of: BTreeMap<u64, usize>,
}
impl Text {
    fn buffer(&mut self, b: u64) {
        let n = self.of.len();
        let n = *self.of.entry(b).or_insert(n);
        self.out.push_str(&format!("B{n}"));
    }
    fn linear(&mut self, l: &LinearData) {
        self.out.push_str(&format!("{}", l.constant));
        for (k, v) in &l.terms {
            let v = match v {
                VarData::Dim(d) => format!("d{d}"),
                VarData::Param(x) => format!("p{}", x.0),
                VarData::ItemDiv(m) => format!("/{m}"),
                VarData::ItemMod(m) => format!("%{m}"),
            };
            self.out.push_str(&format!("+{k}{v}"));
        }
        for (d, x) in &l.stride_terms {
            self.out.push_str(&format!("+d{d}p{x}"));
        }
        self.out.push(';');
    }
    fn term(&mut self, a: &AffineData) {
        self.linear(&a.linear);
        for (c, w) in &a.words {
            self.out
                .push_str(&format!("{c}*{:?}", search::kind_of(w.kind)));
            self.buffer(w.buffer.0);
            self.linear(&w.index);
        }
    }
    fn family(&mut self, bounds: &[LinearData], guards: &[AffineData], v: &AffineData) {
        self.out.push('[');
        for b in bounds {
            self.linear(b);
        }
        self.out.push('|');
        for g in guards {
            self.term(g);
        }
        self.out.push('|');
        self.term(v);
        self.out.push(']');
    }
    fn facts(&mut self, v: &[AssertData]) {
        for a in v {
            match a {
                AssertData::AllHold {
                    bounds,
                    guards,
                    conclusion,
                    ..
                } => {
                    self.out.push('A');
                    self.family(bounds, guards, conclusion);
                }
                AssertData::Distinct {
                    bounds,
                    guards,
                    value,
                    ..
                } => {
                    self.out.push('D');
                    self.family(bounds, guards, value);
                }
                AssertData::Apart { left, right } => {
                    self.out.push('P');
                    self.family(&left.bounds, &left.guards, &left.value);
                    self.family(&right.bounds, &right.guards, &right.value);
                }
                AssertData::Stores { .. } => self.out.push('S'),
            }
        }
        self.out.push('/');
    }
    fn view(&mut self, v: &ViewData) {
        let units: Vec<&CellData> = v
            .write_units
            .iter()
            .filter(|c| self.of.contains_key(&c.buffer.0))
            .collect();
        if units.is_empty() {
            return;
        }
        self.out.push('V');
        for b in &v.bounds {
            self.linear(b);
        }
        for g in &v.guards {
            self.term(g);
        }
        for c in units {
            self.buffer(c.buffer.0);
            self.out.push_str(&format!("w{}", c.width));
            self.term(&c.offset);
        }
    }
}
fn text_of(k: &ContractData, params: &[(i64, i64)]) -> String {
    let mut t = Text {
        out: format!("{params:?}"),
        of: BTreeMap::new(),
    };
    t.facts(&k.events[0].int_pre);
    for e in &k.events {
        t.facts(&e.int_post);
    }
    for e in &k.events {
        t.out.push('W');
        for v in &e.writes {
            t.view(v);
        }
    }
    t.out.push('O');
    for o in &k.outputs {
        if matches!(o.source, OperandData::Body(_)) {
            t.view(&o.view);
        }
    }
    t.out
}

/// Whether the operator `op` with the numbers `with` gives values of which `fact`, read at a word
/// of its result, is true: its definition is what says so. `None`: this program does not know the
/// fact's form.
fn value_keeps(op: &str, with: &[u64], fact: &AssertData) -> Option<bool> {
    // From where to where a value lies, and how many of a row's are different.
    let (least, most, different) = match (op, with) {
        // A token of the vocabulary, or -1 where the settings leave none (`Sample`).
        ("coral/sample", [vocab]) => (-1, i64::try_from(*vocab).ok()? - 1, 1),
        // Different experts below the count: proved of all that the operator accepts
        // (`lemma_choice_names_different_experts`, std/ops/dense/src/experts/choice.rs).
        ("coral/expert-choice", [experts, chosen, ..]) => (
            0,
            i64::try_from(*experts).ok()? - 1,
            i64::try_from(*chosen).ok()?,
        ),
        _ => return None,
    };
    let one = |t: &AffineData| match &t.words[..] {
        [(c, _)] => Some(*c),
        _ => None,
    };
    let is_plain = |l: &LinearData| l.terms.is_empty() && l.stride_terms.is_empty();
    match fact {
        AssertData::AllHold {
            guards,
            conclusion: t,
            ..
        } if guards.is_empty() && is_plain(&t.linear) => match one(t)? {
            1 => Some(least + t.linear.constant >= 0),
            -1 => Some(t.linear.constant - most >= 0),
            _ => None,
        },
        // Row by row `row * n + value`, over at most as many values as the operator gives a row: no
        // two alike.
        AssertData::Distinct {
            bounds,
            guards,
            value: t,
            ..
        } if guards.is_empty() && bounds.len() == 2 && one(t)? == 1 => {
            let row = |l: &LinearData| match &l.terms[..] {
                [(n, VarData::Dim(d))] if *d == 0 && l.stride_terms.is_empty() => Some(*n),
                _ => None,
            };
            let of_a_row = is_plain(&bounds[1]).then_some(bounds[1].constant)?;
            let place = |l: &LinearData| match &l.terms[..] {
                [(n, VarData::Dim(a)), (1, VarData::Dim(b))] if *a == 0 && *b == 1 => Some(*n),
                _ => None,
            };
            Some(
                row(&t.linear)? > most - least
                    && of_a_row == different
                    && place(&t.words[0].1.index)? == different,
            )
        }
        _ => None,
    }
}

/// The facts of `k` that read a word in which an operator's value may stand and that the operator
/// does not keep, or of which this program cannot tell; and how many there are in all.
fn facts_of_values(k: &ContractData, d: &DeploymentData) -> (usize, Vec<String>) {
    let (mut all, mut odd) = (0, vec![]);
    for o in &k.outputs {
        let OperandData::Body(b) = &o.source else {
            continue;
        };
        let of: HashSet<u64> = o.view.write_units.iter().map(|c| c.buffer.0).collect();
        let op = &d.policy.ops[k.body[*b as usize].op as usize];
        for a in k.events.iter().flat_map(|e| &e.int_post) {
            if search::read_by(std::slice::from_ref(a)).is_disjoint(&of) {
                continue;
            }
            all += 1;
            match value_keeps(&op.id, &op.attributes, a) {
                Some(true) => {}
                known => {
                    let mut t = Text {
                        out: String::new(),
                        of: BTreeMap::new(),
                    };
                    t.facts(std::slice::from_ref(a));
                    let word = if known.is_none() {
                        "a form that is not known here"
                    } else {
                        "not kept"
                    };
                    odd.push(format!("{} {:?}: {word}: {}", op.id, op.attributes, t.out));
                }
            }
        }
    }
    (all, odd)
}

/// Whether `p` does nothing but copy, as the plans that take pages to the host's memory and back.
fn copies_pages(p: &PlanData, d: &DeploymentData) -> bool {
    p.units.iter().all(|u| {
        d.contracts[u.contract.0 as usize]
            .events
            .iter()
            .all(|e| e.launches.iter().all(|l| l.peer.is_some()))
    })
}

/// Asks every contract of `d`, whose declarations `names` says; prints N of M, and gives what is
/// not met.
fn ask(name: &str, d: &DeploymentData, names: &[String]) -> Vec<String> {
    let host = |x: u64| matches!(d.devices[x as usize].kind, DeviceKindData::Host);
    let mut plan_of: BTreeMap<u64, usize> = BTreeMap::new();
    for (q, p) in d.plans.iter().enumerate() {
        for u in &p.units {
            plan_of.entry(u.contract.0).or_insert(q);
        }
    }
    let (mut kernels, mut asked) = (0, vec![]);
    for (c, q) in &plan_of {
        let k = &d.contracts[*c as usize];
        let copies = k
            .events
            .iter()
            .any(|e| e.launches.iter().any(|l| l.peer.is_some()));
        if copies || host(k.events[0].launches[0].device) {
            continue;
        }
        kernels += 1;
        if k.events.iter().any(|e| !e.int_post.is_empty()) {
            asked.push((*c, k, &d.plans[*q].frame.params));
        }
    }
    // Contracts with one text have one answer, so each form is asked once.
    let mut forms: BTreeMap<String, usize> = BTreeMap::new();
    let form_of: Vec<String> = asked
        .iter()
        .map(|(_, k, params)| text_of(k, params))
        .collect();
    for (n, form) in form_of.iter().enumerate() {
        forms.entry(form.clone()).or_insert(n);
    }
    let list: Vec<(&String, &usize)> = forms.iter().collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let answers: HashMap<&String, Vec<Found>> = std::thread::scope(|s| {
        let hands: Vec<_> = (0..std::thread::available_parallelism().map_or(1, |n| n.get().min(8)))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = vec![];
                    while let Some((form, n)) =
                        list.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        let (_, k, params) = &asked[**n];
                        mine.push((
                            *form,
                            numbers(k, params)
                                .iter()
                                .map(|p| at_numbers(k, p))
                                .collect(),
                        ));
                    }
                    mine
                })
            })
            .collect();
        hands
            .into_iter()
            .flat_map(|h| h.join().expect("no panic"))
            .collect()
    });
    let (mut met, mut values, mut odd) = (0, 0, BTreeMap::<String, usize>::new());
    for ((c, k, _), form) in asked.iter().zip(&form_of) {
        // Numbers at which the contract cannot be asked are no step's.
        let all: Vec<&Found> = answers[form]
            .iter()
            .filter(|f| !matches!(f, Found::NeverAsked(_)))
            .collect();
        let why = match all.iter().max() {
            None => Some("its first event can be asked at none of the numbers tried".to_string()),
            Some(Found::Met) => None,
            Some(Found::MetBesideAValue) => {
                let (n, wrong) = facts_of_values(k, d);
                values += 1;
                assert!(
                    n > 0,
                    "{name}: contract {c}: beside a value, and no fact speaks of one"
                );
                (!wrong.is_empty()).then(|| wrong.join("; "))
            }
            Some(f) => Some(format!("{f:?}")),
        };
        match why {
            None => met += 1,
            Some(why) => {
                *odd.entry(format!(
                    "{name}: {}: {}",
                    names[*c as usize],
                    why.chars().take(600).collect::<String>()
                ))
                .or_default() += 1
            }
        }
    }
    println!("FACTS {name}: {met} of {} contracts that leave integer facts have words that keep them all, {values} of them beside an operator's value; {kernels} contracts of a card's kernels, {} forms, {} plans, {} of them copies of pages", asked.len(), forms.len(), d.plans.len(), d.plans.iter().filter(|p| copies_pages(p, d)).count());
    assert!(
        !asked.is_empty(),
        "{name}: no contract leaves a fact, so nothing was asked"
    );
    odd.into_iter()
        .map(|(why, n)| format!("{n} times {why}"))
        .collect()
}

/// The targets whose names begin with `card`, one after the other, but DeepSeek-V4's.
fn on(card: &str) {
    let (mut odd, mut left_out, mut n) = (vec![], vec![], 0);
    for (t, text) in as_started::TARGETS
        .iter()
        .filter(|(t, _)| t.name.starts_with(card))
    {
        if t.name.contains("deepseek4") {
            left_out.push(t.name);
            continue;
        }
        let made = as_started::started(t, &as_started::quick(text).expect("its text"))
            .unwrap_or_else(|e| panic!("{}: {e}", t.name));
        let names: Vec<String> = made
            .plans
            .origins
            .iter()
            .map(|o| {
                o.as_ref()
                    .map_or("a contract without a declaration".into(), |o| {
                        format!("{} {}{:?}", o.name, o.variant, o.sizes)
                    })
            })
            .collect();
        odd.extend(ask(t.name, &deployment_of(made.plans.deployment), &names));
        n += 1;
    }
    println!("FACTS ASKED {n} targets on {card}; not asked: {left_out:?}");
    assert!(n > 2, "{n} targets on {card}");
    assert!(
        odd.is_empty(),
        "contracts whose facts are not shown to hold at once:\n{}",
        odd.join("\n")
    );
}

#[test]
#[ignore = "a minute and more in a release build; coral-main-daily runs it"]
fn what_a_kernel_of_an_h100_promises_can_all_be_true() {
    on("h100");
}

#[test]
#[ignore = "a minute and more in a release build; coral-main-daily runs it"]
fn what_a_kernel_of_an_mi210_promises_can_all_be_true() {
    on("mi210");
}

/// Planted: a kernel that leaves one word that is at least 5 and at most 3. And the same with 7 in
/// place of 3, which is met.
#[test]
fn two_facts_that_contradict_are_found() {
    let made = coral_test_plans::tiny::paged::build_layers(1).expect("plans");
    let d = deployment_of(made.deployment);
    let word = |c: i64, constant: i64, w: &WordData| AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: LinearData {
                constant,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![(c, w.clone())],
        },
    };
    let mut k = d
        .contracts
        .iter()
        .find(|k| {
            k.body
                .iter()
                .any(|b| d.policy.ops[b.op as usize].id == "coral/sample")
        })
        .expect("the sampler")
        .clone();
    let q = d
        .plans
        .iter()
        .position(|p| {
            p.units
                .iter()
                .any(|u| d.contracts[u.contract.0 as usize].body.len() == 1)
        })
        .expect("a plan");
    let w = WordData {
        buffer: k.outputs[0].view.cells[0].buffer,
        index: LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        kind: WordKindData::I64,
    };
    let p = numbers(&k, &d.plans[q].frame.params)
        .pop()
        .expect("numbers");
    k.events[0].int_post = vec![word(1, -5, &w), word(-1, 3, &w)];
    let no = at_numbers(&k, &p);
    assert!(
        matches!(&no, Found::No(t) if t.contains("fact 1")),
        "{no:?}"
    );
    k.events[0].int_post = vec![word(1, -5, &w), word(-1, 7, &w)];
    assert_eq!(at_numbers(&k, &p), Found::MetBesideAValue);
}

/// A small random number of one seed.
struct Dice(u64);
impl Dice {
    fn below(&mut self, n: i64) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        i64::try_from(self.0 >> 33).expect("31 bits") % n
    }
}

fn plain(constant: i64, by: &[i64]) -> LinearData {
    LinearData {
        constant,
        terms: by
            .iter()
            .enumerate()
            .filter(|x| *x.1 != 0)
            .map(|(d, k)| (*k, VarData::Dim(d as _)))
            .collect(),
        stride_terms: vec![],
    }
}

fn i32_word(buffer: u64, index: LinearData) -> WordData {
    WordData {
        buffer: coral_plan_ir::ids::BufferIx(buffer),
        index,
        kind: WordKindData::I32,
    }
}

/// **The points that a walk gives are those of the box at which every guard holds, each once**:
/// held against the box gone through whole, for random boxes of up to four coordinates, some with a
/// bound that hangs on the coordinate before it, with guards over words whose place hangs on the
/// coordinates too, and with pairs of guards that make a sum of coordinates one number.
#[test]
fn a_walk_gives_each_point_where_the_guards_hold_once() {
    let (mut given, mut boxes, mut told) = (0, 0, 0);
    for seed in 0..6_000 {
        let mut dice = Dice(seed * 7_919 + 1);
        let rank = 1 + dice.below(4) as usize;
        let mut w = Words::at(&[], Way::default());
        let bounds: Vec<LinearData> = (0..rank)
            .map(|i| {
                let mut by = vec![0; i];
                if i > 0 && dice.below(5) == 0 {
                    by[i - 1] = 1;
                }
                plain(dice.below(7), &by)
            })
            .collect();
        let mut guards = vec![];
        for _ in 0..dice.below(4) {
            let mut by = |most: i64| {
                (0..rank)
                    .map(|_| (dice.below(most) - most / 2) * [0, 1, 4][dice.below(3) as usize])
                    .collect::<Vec<i64>>()
            };
            let (linear, place) = (by(5), by(3).iter().map(|x| x.abs()).collect::<Vec<_>>());
            let words = if dice.below(3) == 0 {
                vec![]
            } else {
                vec![(
                    [-1, 1, 4][dice.below(3) as usize],
                    i32_word(1, plain(0, &place)),
                )]
            };
            let g = AffineData {
                linear: plain(dice.below(13) - 6, &linear),
                words,
            };
            if dice.below(2) == 0 {
                // The same sum from the other side: the two make it one number.
                let not = |l: &LinearData| LinearData {
                    constant: -l.constant,
                    terms: l.terms.iter().map(|(k, v)| (-k, v.clone())).collect(),
                    stride_terms: vec![],
                };
                guards.push(AffineData {
                    linear: not(&g.linear),
                    words: g.words.iter().map(|(c, w)| (-c, w.clone())).collect(),
                });
            }
            guards.push(g);
        }
        let r = w.region(&bounds, &guards);
        if !w.stores.is_empty() {
            for k in 0..80 {
                w.set((0, k), dice.below(9) - 4);
            }
        }
        let mut all = vec![vec![]];
        for b in &bounds {
            all = all
                .iter()
                .flat_map(|q: &Vec<i64>| {
                    (0..linear(b, &[], q).max(0))
                        .map(|x| [&q[..], &[x]].concat())
                        .collect::<Vec<_>>()
                })
                .collect();
        }
        boxes += all.len();
        // The points at which a term is less than 0: none is given only where there is none, and
        // each that is given is one.
        let t = {
            let by: Vec<i64> = (0..rank).map(|_| dice.below(5) - 2).collect();
            let place: Vec<i64> = (0..rank).map(|_| dice.below(2)).collect();
            w.term(
                &AffineData {
                    linear: plain(dice.below(9) - 2, &by),
                    words: vec![(1, i32_word(1, plain(0, &place)))],
                },
                rank,
            )
        };
        let is = |w: &Words<'_>, pt: &[i64]| {
            r.guards.iter().all(|g| w.value(g, pt) >= 0) && w.value(&t, pt) < 0
        };
        let wrong = w.false_at(&r, &t).expect("a small box");
        assert_eq!(
            wrong.is_empty(),
            !all.iter().any(|pt| is(&w, pt)),
            "seed {seed}"
        );
        for pt in &wrong {
            let pt: Vec<i64> = pt[..rank].iter().map(|x| i64::from(*x)).collect();
            assert!(all.contains(&pt) && is(&w, &pt), "seed {seed}: {pt:?}");
        }
        told += wrong.len();
        all.retain(|pt| r.guards.iter().all(|g| w.value(g, pt) >= 0));
        let mut got = vec![];
        w.walk(&r, &mut |pt| got.push(pt.to_vec()))
            .expect("a small box");
        got.sort();
        all.sort();
        assert_eq!(got, all, "seed {seed}");
        given += got.len();
    }
    assert!(
        told > 1_000,
        "{told} false points: too few to say something"
    );
    assert!(
        given > 10_000 && given < boxes / 2,
        "{given} of {boxes}: too few to say something"
    );
}

/// **A box of 469,762,048 places whose guards leave one place a row is gone through at once**, as
/// DeepSeek-V4's lists have it.
#[test]
fn a_box_of_millions_with_a_sum_that_is_one_number_is_short() {
    let mut w = Words::at(&[], Way::default());
    let bounds = [7, 128, 1, 4_096, 128].map(|n| plain(n, &[]));
    let sum = |sign: i64| AffineData {
        linear: plain(0, &[sign, sign, 0, -128 * sign, -sign]),
        words: vec![(sign, i32_word(1, plain(0, &[])))],
    };
    let r = w.region(&bounds, &[sum(1), sum(-1)]);
    w.set((0, 0), 1_000);
    let mut n = 0;
    w.walk(&r, &mut |pt| {
        assert_eq!(1_000 + pt[0] + pt[1], 128 * pt[3] + pt[4]);
        n += 1;
    })
    .expect("few points");
    assert_eq!(n, 7 * 128);
}

/// **Facts that ask a word to be more than itself are refused for that, whatever was chosen
/// before**: four counts of at most 6 that shall sum to 27, as at numbers that no step has; and 24
/// is met.
#[test]
fn a_ring_of_facts_that_cannot_be_is_found() {
    let start = |i: LinearData| i32_word(1, i);
    let holds = |bounds: Vec<LinearData>, linear: LinearData, words: Vec<(i64, WordData)>| {
        AssertData::AllHold {
            rank: bounds.len() as _,
            bounds,
            guards: vec![],
            conclusion: AffineData { linear, words },
        }
    };
    let ask = |rows: i64| {
        let facts = [
            holds(vec![], plain(0, &[]), vec![(-1, start(plain(0, &[])))]),
            holds(vec![], plain(0, &[]), vec![(1, start(plain(0, &[])))]),
            holds(vec![], plain(-rows, &[]), vec![(1, start(plain(4, &[])))]),
            holds(
                vec![plain(4, &[])],
                plain(6, &[0]),
                vec![(1, start(plain(0, &[1]))), (-1, start(plain(1, &[1])))],
            ),
        ];
        // As behind a choice: then only a ring says that there are none.
        let mut w = Words::at(&[], Way::default());
        w.chose = true;
        let facts = facts_of(&facts, &mut w).expect("facts of words");
        w.keep(&facts)
    };
    assert_eq!(ask(24), Ok(()));
    let no = ask(27);
    assert!(
        matches!(&no, Err(Why::Never(t)) if t.contains("more than itself")),
        "{no:?}"
    );
}

/// **A fact of an operator's value is kept only where the operator's definition says so**, each
/// planted one beside the served one: a token that may be the vocabulary's size, an expert behind
/// the last, two alike in a row, and an operator that this program does not know.
#[test]
fn a_fact_that_an_operator_does_not_keep_is_found() {
    let holds = |c: i64, constant: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![plain(4, &[])],
        guards: vec![],
        conclusion: AffineData {
            linear: plain(constant, &[0]),
            words: vec![(c, i32_word(1, plain(0, &[1])))],
        },
    };
    let apart = |of_a_row: i64, experts: i64| AssertData::Distinct {
        rank: 2,
        bounds: vec![plain(4, &[]), plain(of_a_row, &[])],
        guards: vec![],
        value: AffineData {
            linear: plain(0, &[experts]),
            words: vec![(1, i32_word(1, plain(0, &[of_a_row, 1])))],
        },
    };
    let sample = |f: &AssertData| value_keeps("coral/sample", &[100], f);
    assert_eq!(
        [sample(&holds(1, 2)), sample(&holds(-1, 99))],
        [Some(true); 2]
    );
    assert_eq!(
        [sample(&holds(1, 0)), sample(&holds(-1, 98))],
        [Some(false); 2]
    );
    let choice = |f: &AssertData| value_keeps("coral/expert-choice", &[64, 6, 0, 1, 1], f);
    assert_eq!(
        [
            choice(&holds(1, 0)),
            choice(&holds(-1, 63)),
            choice(&apart(6, 64))
        ],
        [Some(true); 3]
    );
    assert_eq!(
        [
            choice(&holds(1, -1)),
            choice(&holds(-1, 62)),
            choice(&apart(6, 63)),
            choice(&apart(7, 64))
        ],
        [Some(false); 4]
    );
    assert_eq!(
        [
            value_keeps("coral/lookup", &[1, 2, 3], &holds(1, 0)),
            choice(&holds(2, 0))
        ],
        [None; 2]
    );
}
