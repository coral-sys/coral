//! **Can the facts that a served kernel promises all hold at once?** For each contract that a card
//! runs, of each served target but DeepSeek-V4's two on GPUs, and that leaves integer facts: words
//! are looked for that meet what its first event asks and keep what each event leaves, where only
//! the words that the event may write can change. Asked at the least, the middle and the largest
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
//! *Not asked:* DeepSeek-V4 on GPUs, whose boxes take the search far longer than a day's test may;
//! launches of the host, and copies between two GPUs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_kernel_tpu::binaries::ranks::pictures_5376::BUILT_FOR_PICTURES;
use coral_kernel_tpu::binaries::ranks::width_5376::BUILT_FOR;
use coral_model_gemma3::config::Gemma3Config;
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
        // A token of the vocabulary, whatever the step before left: token 0 in the place of all
        // else (`legal_or_zero`, std/ops/dense/src/feed_token.rs).
        ("coral/feed-word", [vocab]) => (0, i64::try_from(*vocab).ok()? - 1, 1),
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

/// `k` with one fact that it leaves turned into its opposite beside it, for each such fact that has
/// no guard and reads a word: no words keep the two.
fn contradicted(k: &ContractData) -> impl Iterator<Item = (AffineData, ContractData)> + '_ {
    let of = k.events.iter().enumerate();
    let of = of.flat_map(|(e, v)| v.int_post.iter().map(move |a| (e, a)));
    of.filter_map(|(e, a)| {
        let mut opposite = a.clone();
        let AssertData::AllHold {
            guards, conclusion, ..
        } = &mut opposite
        else {
            return None;
        };
        if !guards.is_empty() || conclusion.words.is_empty() {
            return None;
        }
        // Not (t >= 0) is -t - 1 >= 0.
        let l = &mut conclusion.linear;
        l.constant = -l.constant - 1;
        l.terms.iter_mut().for_each(|x| x.0 = -x.0);
        assert!(l.stride_terms.is_empty(), "a stride in a fact");
        conclusion.words.iter_mut().for_each(|x| x.0 = -x.0);
        let term = conclusion.clone();
        let mut k = k.clone();
        k.events[e].int_post.push(opposite);
        Some((term, k))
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
    for (form, n) in &list {
        let (c, k, params) = &asked[**n];
        let facts: usize = k.events.iter().map(|e| e.int_post.len()).sum();
        let tried = numbers(k, params);
        let same = form_of.iter().filter(|f| f == form).count();
        println!("FACTS AT {name}: contract {c}, {}, and {} with the same text: {facts} facts, {tried:?} {:?}", names[*c as usize], same - 1, answers[form]);
    }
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

/// The contracts of `d` that a card runs and that leave integer facts, each with the ranges of its
/// plan's numbers.
fn with_facts(d: &DeploymentData) -> BTreeMap<u64, &[(i64, i64)]> {
    let host = |x: u64| matches!(d.devices[x as usize].kind, DeviceKindData::Host);
    let mut all: BTreeMap<u64, &[(i64, i64)]> = BTreeMap::new();
    for p in &d.plans {
        for c in p.units.iter().map(|u| u.contract.0) {
            let events = &d.contracts[c as usize].events;
            let mut launches = events.iter().flat_map(|e| &e.launches);
            let of_a_card = launches.all(|l| l.peer.is_none() && !host(l.device));
            if of_a_card && events.iter().any(|e| !e.int_post.is_empty()) {
                all.entry(c).or_insert(&p.frame.params);
            }
        }
    }
    all
}

/// Plants two contradictions in `k`, which is `what`, at its largest numbers: a fact with its
/// opposite, and an expert's number that is below their count and at least that, where there is a
/// choice of experts. `None` if the search sees both.
fn planted_in(
    d: &DeploymentData,
    k: &ContractData,
    params: &[(i64, i64)],
    what: &str,
) -> Option<String> {
    let tried = numbers(k, params);
    let most = tried.last().expect("numbers at which it can be asked");
    let seen = |k: &ContractData| match at_numbers(k, most) {
        Found::No(why) => Some(why),
        _ => None,
    };
    let Some(why) = contradicted(k).find_map(|(_, k)| seen(&k)) else {
        return Some(what.to_string());
    };
    println!("FACTS PLANTED {what}: {why}");
    let ops = k.body.iter().map(|b| &d.policy.ops[b.op as usize]);
    let op = ops.into_iter().find(|op| op.id == "coral/expert-choice")?;
    let experts = i64::try_from(op.attributes[0]).expect("a count");
    let is =
        |t: &AffineData| t.linear.constant == -experts && t.words.len() == 1 && t.words[0].0 == 1;
    let of = contradicted(k).find(|(t, _)| is(t));
    let no = of.is_some_and(|(_, k)| seen(&k).is_some());
    println!("FACTS EXPERTS {what}: below {experts} and at least {experts}, seen: {no}");
    (!no).then(|| format!("the experts of {what}"))
}

/// Plants contradictions in one contract of each text of facts ([`text_of`], [`planted_in`]), and
/// gives those in which one was not seen.
fn plant_in_each(name: &str, d: &DeploymentData, names: &[String]) -> Vec<String> {
    let with = with_facts(d);
    let mut texts = HashSet::new();
    let of_a_new_text = |(c, params): &(&u64, &&[(i64, i64)])| {
        texts.insert(text_of(&d.contracts[**c as usize], params))
    };
    let all: Vec<(u64, &[(i64, i64)])> = (with.iter().filter(of_a_new_text))
        .map(|(c, params)| (*c, *params))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let one = || {
        let mut unseen = vec![];
        while let Some((c, params)) =
            all.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
        {
            let what = format!("{name}: contract {c}, {}", names[*c as usize]);
            unseen.extend(planted_in(d, &d.contracts[*c as usize], params, &what));
        }
        unseen
    };
    let unseen: Vec<String> = std::thread::scope(|s| {
        let hands = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let hands: Vec<_> = (0..hands).map(|_| s.spawn(one)).collect();
        let said = hands.into_iter().map(|h| h.join().expect("no panic"));
        said.flatten().collect()
    });
    println!(
        "FACTS PLANTED {name}: in {} contracts, one of each text of the {} with facts; not seen: {unseen:?}",
        all.len(),
        with.len()
    );
    unseen
}

/// The targets that are not asked: DeepSeek-V4 on four GPUs, whose boxes take the search far longer
/// than a day's test may. By name, since the same model on the mesh takes it a moment: of its
/// contracts only those of the fed token and of the sampler promise whole numbers.
const TOO_LONG: [&str; 2] = ["h100-deepseek4", "h100-deepseek4-drafts"];

/// The targets whose names begin with `card`, one after the other, but [`TOO_LONG`]: each that is
/// listed (`none_left_out`).
fn on(card: &str, plants: bool) {
    let (mut odd, mut left_out, mut asked) = (vec![], vec![], vec![]);
    for (t, text) in as_started::TARGETS
        .iter()
        .filter(|(t, _)| t.name.starts_with(card))
    {
        if TOO_LONG.contains(&t.name) {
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
                        let Some(join) = &o.join else {
                            return format!("{} {}{:?}", o.name, o.variant, o.sizes);
                        };
                        // A merged unit goes by its parts.
                        let mut parts = vec![];
                        for part in &join.parts {
                            if !parts.contains(&part.origin.name.as_str()) {
                                parts.push(&part.origin.name);
                            }
                        }
                        format!("{} parts, {}", join.parts.len(), parts.join(" "))
                    })
            })
            .collect();
        let d = deployment_of(made.plans.deployment);
        if plants {
            let unseen = plant_in_each(t.name, &d, &names);
            odd.extend(
                unseen
                    .iter()
                    .map(|x| format!("no contradiction seen in {x}")),
            );
        }
        odd.extend(ask(t.name, &d, &names));
        asked.push(t.name);
    }
    println!(
        "FACTS ASKED {} targets on {card}: {asked:?}; not asked: {left_out:?}",
        asked.len()
    );
    as_started::none_left_out(card, &[&asked[..], &left_out].concat()).expect("each is asked");
    assert!(!asked.is_empty(), "nothing is asked on {card}");
    assert!(
        odd.is_empty(),
        "contracts whose facts are not shown to hold at once:\n{}",
        odd.join("\n")
    );
}

#[test]
#[ignore = "a minute and more in a release build; coral-main-daily runs it"]
fn what_a_kernel_of_an_h100_promises_can_all_be_true() {
    on("h100", false);
}

#[test]
#[ignore = "a minute and more in a release build; coral-main-daily runs it"]
fn what_a_kernel_of_an_mi210_promises_can_all_be_true() {
    on("mi210", false);
}

/// Contradictions are planted in one contract of each text of facts.
#[test]
#[ignore = "three minutes in a release build; coral-main-daily runs it"]
fn what_a_program_of_the_mesh_promises_can_all_be_true() {
    on("tpu", true);
}

/// The contracts over eight ranks of a mesh that no served target launches yet, those of Gemma 3
/// 27B, each with its row and the pages of its store: what they ask of a launch is asked here, by
/// their declarations alone.
const UNSERVED: &[(&str, u64, i64)] = &[
    ("all_embeds_by_rows", 0, 0),
    ("all_scales", 0, 0),
    ("all_norms_of_heads", 0, 0),
    ("all_norms_of_heads", 1, 0),
    ("all_gelu_gates", 0, 0),
    ("all_keep", 2, BUILT_FOR[0] as i64),
    ("all_keep", 3, BUILT_FOR_PICTURES[0] as i64),
    ("all_attend_scaled", 0, BUILT_FOR[0] as i64),
    ("all_attend_scaled", 1, BUILT_FOR_PICTURES[0] as i64),
    ("all_keep_slid", 0, BUILT_FOR[1] as i64),
    ("all_attend_slid", 0, BUILT_FOR[1] as i64),
    ("all_embeds_fed_by_rows", 0, 0),
    ("all_feeds_once", 1, 0),
];

/// Those of a step of Gemma 3 27B that holds a picture's rows, and the first operator of one that
/// holds none.
const WITH_PICTURES: &[(&str, u64, i64)] = &[
    ("all_embeds_none_auxiliary", 0, 0),
    ("all_embeds_auxiliary", 0, 0),
    ("all_keep_slid", 1, BUILT_FOR_PICTURES[0] as i64),
    ("all_attend_slid", 1, BUILT_FOR[1] as i64),
    ("all_attend_group", 0, BUILT_FOR_PICTURES[0] as i64),
    ("all_attend_group_slid", 0, BUILT_FOR[1] as i64),
];

/// Declaration `row` of the mesh's kernel `name` at a step of so many rows and requests, over a
/// store of `pages` pages.
fn of_the_mesh(
    name: &str,
    row: u64,
    pages: i64,
    (rows, requests): (i64, i64),
) -> (ContractData, Vec<(i64, i64)>) {
    use coral_kernel_tpu::declared::{declared, KERNELS};
    let kernel = KERNELS.iter().find(|k| k.text.name == name);
    let mut sizes = kernel.expect("a kernel of the mesh").most.to_vec();
    sizes[0] = rows;
    match &mut sizes[..] {
        [_, of_step, of_store] => (*of_step, *of_store) = (requests, pages),
        // The picks that a step leaves for the next one.
        [_, kept] => *kept = 64,
        _ => {}
    }
    let said = declared(name, row, &sizes).expect("its declaration");
    let kernel = coral_plan_kernel_declarations::kernel_of(said).expect("a kernel");
    (kernel.contract, kernel.params)
}

/// The least, the middle and the largest numbers of `k`. Where one of them alone does not fit, as
/// the rows of a table for a step of 32 requests, it is the largest.
fn three_numbers(k: &ContractData, params: &[(i64, i64)]) -> Vec<Vec<i64>> {
    let one = |p: Vec<i64>| {
        let fits = |p: &Vec<i64>| {
            let alone: Vec<(i64, i64)> = p.iter().map(|x| (*x, *x)).collect();
            !numbers(k, &alone).is_empty()
        };
        if fits(&p) {
            return p;
        }
        let raised = (0..p.len()).map(|i| {
            let mut p = p.clone();
            p[i] = params[i].1;
            p
        });
        let mut raised = raised.filter(fits);
        raised.next().unwrap_or_else(|| panic!("no step has {p:?}"))
    };
    let at = |of: fn(&(i64, i64)) -> i64| one(params.iter().map(of).collect());
    let mut all = vec![at(|x| x.0), at(|x| x.0 + (x.1 - x.0) / 2), at(|x| x.1)];
    all.dedup();
    all
}

/// Asks one of them at a step of so many rows and requests, as
/// [`what_an_unserved_program_of_the_mesh_asks`] says: how many opposites were planted, and how
/// many of them the search shows to be impossible.
fn asked_of_the_mesh(name: &str, row: u64, pages: i64, step: (i64, i64)) -> (usize, usize) {
    let (k, params) = of_the_mesh(name, row, pages, step);
    let tried = three_numbers(&k, &params);
    assert_eq!(tried.len(), 3, "{name} {row}: {params:?} {tried:?}");
    for p in &tried {
        // The token that a feed gives has its range from the operator, not from the search. A step
        // without a row, which the first number counts, gives none.
        let met = match k.events[0].int_post.is_empty() || p[0] == 0 {
            true => Found::Met,
            false => Found::MetBesideAValue,
        };
        assert_eq!(at_numbers(&k, p), met, "{name} {row} at {p:?}");
    }
    // `contradicted` changes what an event leaves, so what this one asks stands there.
    let mut left = k.clone();
    left.events[0].int_post = left.events[0].int_pre.clone();
    let opposites: Vec<ContractData> = contradicted(&left).map(|(_, bad)| bad).collect();
    let shown = |n: usize| -> bool {
        let mut both = k.clone();
        both.events[0].int_pre = opposites[n].events[0].int_post.clone();
        let Some(AssertData::AllHold { bounds, .. }) = both.events[0].int_pre.last() else {
            panic!("{name} {row}: opposite {n} is no such fact")
        };
        // The numbers at which it says something of a word, the shortest search first, up to one
        // that shows it to be impossible. The largest are left out: there no row is past the live
        // ones, and the search is the longest.
        let says = |p: &&Vec<i64>| bounds.iter().all(|b| linear(b, p, &[]) > 0);
        let mut said = vec![];
        for p in tried[..2].iter().filter(says) {
            said.push(at_numbers(&both, p));
            if let Some(Found::NeverAsked(_)) = said.last() {
                return true;
            }
        }
        assert!(
            !said.is_empty()
                && !said.contains(&Found::Met)
                && !said.contains(&Found::MetBesideAValue),
            "{name} {row}: a fact and its opposite, number {n}, are both met: {said:?}"
        );
        false
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let some = || {
        let take = || next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mine = std::iter::repeat_with(take).take_while(|n| *n < opposites.len());
        mine.filter(|n| shown(*n)).count()
    };
    let seen: usize = std::thread::scope(|s| {
        let hands: Vec<_> = (0..4).map(|_| s.spawn(some)).collect();
        hands.into_iter().map(|h| h.join().expect("no panic")).sum()
    });
    let planted = opposites.len();
    println!("FACTS UNSERVED {name} {row} at {step:?}: met at {tried:?}; of {planted} opposites none met, {seen} shown to be impossible");
    assert!(
        planted == 0 || seen > 0,
        "{name} {row}: no opposite is seen"
    );
    (planted, seen)
}

/// Asks each of `of` at each of `steps`, as [`asked_of_the_mesh`] does.
fn all_met(of: &'static [(&str, u64, i64)], steps: [(i64, i64); 2]) {
    let each = of.iter().flat_map(|u| steps.map(|step| (u, step)));
    let all: Vec<(usize, usize)> = std::thread::scope(|s| {
        let hands: Vec<_> = each
            .map(|((name, row, pages), step)| {
                s.spawn(move || asked_of_the_mesh(name, *row, *pages, step))
            })
            .collect();
        let said = hands.into_iter().map(|h| h.join().expect("no panic"));
        said.collect()
    });
    let planted: usize = all.iter().map(|x| x.0).sum();
    let seen: usize = all.iter().map(|x| x.1).sum();
    println!(
        "FACTS UNSERVED: {} of {} met at three numbers each; {planted} opposites planted, none met, {seen} shown to be impossible",
        all.len(),
        of.len() * 2
    );
    assert!(planted > 0, "nothing was planted");
}

/// **What each of them asks can be met**, at the least, the middle and the largest numbers of a
/// step of 32 rows and of 1,024. Planted: beside each fact without a guard its opposite. No words
/// meet the two; the search says so where it need not choose, else that it does not know.
#[test]
fn what_an_unserved_program_of_the_mesh_asks() {
    all_met(UNSERVED, [(32, 32), (1_024, 64)]);
}

/// The same of the steps with a picture, which have 512 rows or 1,024. The words that are found
/// need not hold a picture: that steps with one meet the facts too says
/// `tests/one-chip-kernels/tests/ranks_alike/pictures.rs`.
#[test]
#[ignore = "three minutes in a release build; coral-main-daily runs it"]
fn what_a_step_with_a_picture_asks() {
    all_met(WITH_PICTURES, [(512, 64), (1_024, 64)]);
}

/// The same of the encoder's programs, which are made for one picture: with none and with one.
#[test]
fn what_the_encoder_of_a_picture_asks() {
    use coral_kernel_tpu::declared::{declared, KERNELS};
    let of = |name: &str| name.starts_with("all_picture_");
    let mut asked = 0;
    for kernel in KERNELS.iter().filter(|k| of(k.text.name)) {
        let name = kernel.text.name;
        let rows = (0..).map_while(|row| declared(name, row, &[1]));
        for said in rows {
            let k = coral_plan_kernel_declarations::kernel_of(said).expect("a kernel");
            for p in three_numbers(&k.contract, &k.params) {
                assert_eq!(at_numbers(&k.contract, &p), Found::Met, "{name} at {p:?}");
                asked += 1;
            }
        }
    }
    println!("FACTS UNSERVED: {asked} of {asked} questions of the encoder met");
    assert!(asked >= 32, "{asked}");
}

/// **The scale in the kernel's row is the model's**: the root of 5,376 as `Gemma3Config` rounds it.
#[test]
fn the_scale_of_the_embedding_is_the_models() {
    use coral_plan_schema::read_config::read_config;
    let text = include_str!("../../../std/models/configs/gemma3_27b.config.json");
    let mut source = read_config(text.as_bytes()).expect("a config.json");
    let config = Gemma3Config::read(&mut source).expect("a configuration");
    let said = coral_kernel_tpu::declared::declared("all_scales", 0, &[32]).expect("a scale");
    let (numerator, denominator) = config.embed_scale();
    let (name, words) = &said.ops[0];
    assert_eq!(*name, "coral/scale");
    let bf16 = 0;
    assert_eq!(
        words[..],
        [config.hidden, numerator, denominator, bf16].map(Some)
    );
    // Planted: the scale of a model half as wide.
    let other = Gemma3Config {
        hidden: config.hidden / 2,
        ..config
    };
    assert_ne!(other.embed_scale(), (numerator, denominator));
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
    // A fed token is never below 0, where a sampler's may be.
    let fed = |f: &AssertData| value_keeps("coral/feed-word", &[100], f);
    assert_eq!([fed(&holds(1, 0)), fed(&holds(-1, 99))], [Some(true); 2]);
    assert_eq!([fed(&holds(1, -1)), fed(&holds(-1, 98))], [Some(false); 2]);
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
