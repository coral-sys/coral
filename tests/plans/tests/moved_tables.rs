//! **A kernel that is given another table of its step, or two of its own exchanged, is refused,
//! though everything that is said of it agrees**: its launch, its views, its facts, its origin, and
//! what the step's upload says of the tables. Such a launch is the card's own declaration, put at
//! another place, so the kernels' check takes it. What a table has to be is known to nobody but the
//! graph and the engine that writes it: the check of the plans asks the first, and the startup asks
//! that each fact which an upload states follows from what the engine writes there. Asked of each
//! target that is served, and of FP8, with a few layers of its model, in two steps with prompts.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_test_plans::libraries::{H100LmLibrary, Fp8Codecs, Fp8Library};
use coral_test_plans::libraries::{LmCodecs, LmLibrary};
use coral_device_h100::H100Kernels;
use coral_device_mi210::Mi210Kernels;
use coral_plan_ir::data::{AffineData, AssertData, BindingData, ContractData, DeploymentData, SrcData};
use coral_plan_ir::ids::{BufferIx, ContractIx};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_spec::model::value::WordKindData;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::moved::{binding, places};
use std::collections::{BTreeMap, BTreeSet};

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "this test asks the targets that are served")]
mod as_started;
#[path = "../support/few_layers.rs"]
mod few_layers;
#[path = "support/written.rs"]
mod written;
use as_started::{started, TARGETS};
use few_layers::few_layers;
use written::asked_by;

/// The table that begins at a byte and ends before another, and the byte that it is put on.
type Put = ((i64, i64), i64);

/// Where `x` lies once the tables are put anew.
fn along(x: i64, to: &[Put]) -> Option<i64> {
    to.iter()
        .find(|((from, end), _)| (*from..*end).contains(&x))
        .map(|((from, _), to)| x - from + to)
}

/// The bytes of a word.
fn width(kind: WordKindData) -> i64 {
    match kind {
        WordKindData::U8 => 1,
        WordKindData::I32 | WordKindData::U32 => 4,
        _ => 8,
    }
}

/// A block of tables on a card, and the blocks on the host that are copied to it and to its like: a
/// name reads its table there, for it holds before the copy too.
struct Block {
    device: u64,
    hosts: BTreeSet<u64>,
}

/// Puts tables of `block` elsewhere in all that `c` says, in what its unit names its values by and
/// in its origin. `false`: a word of a moved table would begin inside a word there, and no fact can
/// say that.
fn put(
    c: &mut ContractData,
    names: &mut BindingData,
    o: &mut DeclarationOriginWire,
    block: &Block,
    to: &[Put],
) -> bool {
    let mut said = true;
    let mut words = |s: &mut AffineData| {
        for (_, w) in &mut s.words {
            let of = width(w.kind);
            let here = w.buffer.0 == block.device || block.hosts.contains(&w.buffer.0);
            if let (true, Some(x)) = (here, along(of * w.index.constant, to)) {
                said &= x % of == 0;
                w.index.constant = x / of;
            }
        }
    };
    let at = &mut |b: &mut BufferIx, offset: &mut AffineData| {
        if let (true, Some(x)) = (b.0 == block.device, along(offset.linear.constant, to)) {
            offset.linear.constant = x;
        }
    };
    places(c, at, &mut words);
    binding(names, &mut words);
    for p in o
        .places
        .iter_mut()
        .filter(|p| p.buffer.0 == block.device && p.offset.terms.is_empty())
    {
        if let Some((_, to)) = to.iter().find(|((from, _), _)| *from == p.offset.constant) {
            p.offset.constant = *to;
        }
    }
    said
}

/// Every word that a fact reads, by its buffer and its first place.
fn words_of(f: &AssertData) -> Vec<(u64, i64)> {
    let of = |all: &[&AffineData]| {
        all.iter()
            .flat_map(|a| &a.words)
            .map(|(_, w)| (w.buffer.0, w.index.constant))
            .collect::<Vec<_>>()
    };
    let every = |guards: &[AffineData], value: &AffineData| {
        of(&guards.iter().chain([value]).collect::<Vec<_>>())
    };
    match f {
        AssertData::AllHold {
            guards, conclusion, ..
        } => every(guards, conclusion),
        AssertData::Distinct { guards, value, .. } => every(guards, value),
        AssertData::Apart { left, right } => [
            every(&left.guards, &left.value),
            every(&right.guards, &right.value),
        ]
        .concat(),
        AssertData::Stores { view, .. } => of(&view
            .guards
            .iter()
            .chain(view.cells.iter().map(|c| &c.offset))
            .collect::<Vec<_>>()),
    }
}

/// Has each fact that unit `u` asks for in a new form also said where the old one was: the unit
/// that said it says the new one beside it, and `u` names that. How many.
fn said_anew(
    was: &DeploymentData,
    d: &mut DeploymentData,
    q: usize,
    u: usize,
    host: &[bool],
) -> usize {
    let mut n = 0;
    let k = d.plans[q].units[u].contract.0 as usize;
    for e in 0..d.contracts[k].events.len() {
        for f in 0..d.contracts[k].events[e].int_pre.len() {
            let new = d.contracts[k].events[e].int_pre[f].clone();
            let same = words_of(&new) == words_of(&was.contracts[k].events[e].int_pre[f]);
            if same {
                continue;
            }
            // Only the copy that brings the tables says a fact of the other one too. A fact from
            // before the step, or of another kernel, is said of its own table alone, and stays so.
            let SrcData::Post { unit, event, .. } = d.plans[q].units[u].int_srcs[e].srcs[f] else {
                continue;
            };
            if unit as usize == u {
                continue;
            }
            let from = d.plans[q].units[unit as usize].contract.0 as usize;
            if !host[from] {
                continue;
            }
            let said = &mut d.contracts[from].events[event as usize].int_post;
            said.push(new);
            let index = said.len() as u64 - 1;
            d.plans[q].units[u].int_srcs[e].srcs[f] = SrcData::Post { unit, event, index };
            n += 1;
        }
    }
    n
}

/// **The kernels of which one move is no fault**, and why. Both hand their table of row starts to
/// one launch, which reads one word of it, the number after the last request, and ask that the
/// step's rows be no more than it. In the starts of the recurrent layers' runs the engine writes
/// the count of the rows there, so each row gets its own experts as before.
const LEGAL: &[(&str, &str)] = &[
    ("h100-qwen36 on 1", "folded_sorted_experts"),
    ("h100-qwen36-fp8 on 1", "folded_many_experts_fp8"),
];

/// **By what a moved table may be refused**, all of it about what lies at the place that is read. A
/// case that ends by anything else was not made well, or is a new one to be read before it gets its
/// line here.
const BY: &[&str] = &[
    // The graph: what the kernel reads there, no entry and no earlier unit stores as it reads it.
    "ReachingDefs: no entry fact or earlier output stores the read verbatim",
    "ReachingDefs: a unit between the source and the reader writes a buffer the read uses",
    "ReachingDefs: the read leaves its buffers",
    "ReachingDefs: a new-row piece's read, source or carried facts are not the served forms",
    "ReachingDefs: a new-row piece's name link is not shown by the names rule",
    "ReachingDefs: a read counted from a word of its row is not the read behind a window, with its three facts",
    "ReachingDefs: an alias entry does not check: no slice word has its index, its bound does not hold over the slice's box, or a step's facts are not an equal-block copy from the chain's block",
    "ReachingDefs: a source word reads no slice word under the substitution (another buffer, kind or index), or a source cell's words are not its slice cell's",
    "ReachingDefs: a word of the source's name is not the word at the same place of the read's name (another block with no alias, another kind or index), or one name has more words",
    // Another kernel says the fact, of its own table: the split of the attention is planned by one
    // launch and read by the next.
    "ReachingDefs: the fact's post source int_post is not this fact",
    // The kernel's own declaration.
    "KernelDeclared: two buffers of one kernel call lie on each other",
    // The startup: the engine writes no such fact there, or two kernels want two things of one
    // table.
    "plan : Unwritten { buffer: BufferIx(), at:  }",
    "plan : Blocks { at: , cause: Twice }",
];

/// What becomes of such a plan.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum End {
    /// The check of its plans refuses it.
    NotAPlan,
    /// It is not the declared kernel any more: two of its tables meet, or one lies where the kernel
    /// cannot read it.
    NotTheKernels,
    /// Both take it, and verified startup refuses it: a fact that the upload states does not follow
    /// from what the engine writes.
    NotWritten,
    /// All three take it, and a fact about the table that no law gives is asked of each step before
    /// it runs.
    AskedOfEachStep,
    /// All three take it, and each fact that the kernel asks of the table is one that a law gives
    /// of the other one too.
    StillTrue,
    /// All three take it, and the kernel asks nothing of the table.
    Opens,
}

/// The whole check of a deployment, and the count of facts that the startup of a plan leaves to
/// each step.
type Checks = (
    fn(&ModelData, &DeploymentData, Vec<Option<DeclarationOriginWire>>) -> Option<Refusal>,
    fn(&DeploymentData, usize) -> Result<usize, String>,
);

fn refusal<L: ServedLibrary>(
    m: &ModelData,
    d: &DeploymentData,
    o: Vec<Option<DeclarationOriginWire>>,
) -> Option<Refusal> {
    verify_deployment::<L>(m, d, &origins_of(o)).err()
}

/// A target that is asked: its name, the GPUs, and its checks.
type Asked = (&'static str, usize, Checks);

/// Each of them.
fn asked() -> Vec<Asked> {
    let lm: fn(&DeploymentData, usize) -> Result<usize, String> = asked_by::<LmLibrary, LmCodecs>;
    let mi210 = refusal::<LmLibrary<Mi210Kernels>>;
    let h100 = refusal::<H100LmLibrary<H100Kernels>>;
    vec![
        ("mi210", 1, (mi210, lm)),
        ("mi210", 2, (mi210, lm)),
        ("mi210-gemma3", 2, (mi210, lm)),
        ("mi210-gemma3-pictures", 2, (mi210, lm)),
        ("h100", 1, (h100, lm)),
        ("h100-deepseek-v2", 1, (h100, lm)),
        ("h100-qwen36", 1, (h100, lm)),
        (
            "h100-qwen36-fp8",
            1,
            (
                refusal::<Fp8Library<H100Kernels>>,
                asked_by::<Fp8Library, Fp8Codecs>,
            ),
        ),
    ]
}

/// `d` with the plans of `keep` alone and the contracts that they run, and the origins of those.
fn only_plans(
    d: &DeploymentData,
    origins: &[Option<DeclarationOriginWire>],
    keep: &[usize],
) -> (DeploymentData, Vec<Option<DeclarationOriginWire>>) {
    let runs: BTreeSet<u64> = keep
        .iter()
        .flat_map(|q| &d.plans[*q].units)
        .map(|u| u.contract.0)
        .collect();
    let new: BTreeMap<u64, u64> = runs.iter().copied().zip(0..).collect();
    let mut plans: Vec<_> = keep.iter().map(|q| d.plans[*q].clone()).collect();
    plans
        .iter_mut()
        .flat_map(|p| &mut p.units)
        .for_each(|u| u.contract = ContractIx(new[&u.contract.0]));
    let of = |c: &u64| {
        (
            d.contracts[*c as usize].clone(),
            origins[*c as usize].clone(),
        )
    };
    let (contracts, origins) = runs.iter().map(of).unzip();
    let one = DeploymentData {
        policy: d.policy.clone(),
        devices: d.devices.clone(),
        reference_graph: d.reference_graph.clone(),
        cert: d.cert.clone(),
        contracts,
        plans,
    };
    (one, origins)
}

/// One kernel of the step with some of its tables elsewhere.
struct Case {
    unit: usize,
    name: String,
    block: usize,
    to: Vec<Put>,
}

/// How many cases came to an end, by the end, the kernel and whether two tables were exchanged, and
/// the first of them in words; of those that open each.
type Sums = BTreeMap<(End, String, String, bool), (usize, String)>;

/// By what a case came to its end: the rule of a refusal and its cause, or the words of the startup
/// without their numbers.
fn by(end: End, why: &str) -> String {
    let part = |from: &str, to: char| {
        why.split_once(from)
            .map_or("", |(_, x)| x.split(to).next().unwrap_or_default())
    };
    match end {
        End::NotAPlan | End::NotTheKernels if why.starts_with("Failed") => {
            format!("{}: {}", part("rule: ", ','), part("cause: \"", '"'))
        }
        End::NotAPlan | End::NotTheKernels | End::NotWritten => why
            .replace(|c: char| c.is_ascii_digit(), "")
            .chars()
            .take(200)
            .collect(),
        _ => String::new(),
    }
}

/// The steps of a target that were asked, a line about each and its sums; or why it was not.
type Steps = Result<Vec<(String, Sums)>, String>;

/// Asks a target in its narrowest step with prompts and in the narrowest of 512 rows or more: of
/// each step a line about it, and its sums.
fn asked_of(name: &str, gpus: usize, checks: Checks) -> Steps {
    let (target, config) = TARGETS
        .iter()
        .find(|(t, _)| t.name == name && t.config.world.devices == gpus)
        .ok_or("no such target on so many GPUs")?;
    let built = started(target, &few_layers(config)?)?;
    let model = model_of(built.model);
    let all = deployment_of(built.plans.deployment);
    let class = |r: &PlanRole| {
        if let PlanRole::Serving(c) = r {
            Some((c.requests, c.tokens))
        } else {
            None
        }
    };
    let roles: Vec<_> = built.plans.plans.iter().map(|p| class(&p.role)).collect();
    let with_prompts = |least: u64| {
        let all = roles.iter().enumerate().filter_map(|(q, r)| {
            r.filter(|(n, rows)| rows > n && *rows >= least)
                .map(|r| (r.1, q))
        });
        all.min()
            .ok_or_else(|| format!("no step with prompts of {least} rows"))
    };
    let steps: BTreeSet<(u64, usize)> =
        [with_prompts(1)?, with_prompts(512)?].into_iter().collect();
    let model = &model;
    let one = |(rows, q)| {
        asked_in(
            model,
            (&all, &built.plans.origins, &roles),
            (rows, q),
            checks,
        )
    };
    steps.into_iter().map(one).collect()
}

/// The plans of a target with the origins of their contracts, and the class of each plan that
/// serves a step.
type Built<'a> = (
    &'a DeploymentData,
    &'a [Option<DeclarationOriginWire>],
    &'a [Option<(u64, u64)>],
);

/// The same in the step of `rows` rows, which plan `q` serves.
fn asked_in(
    model: &ModelData,
    (all, origins, roles): Built<'_>,
    (rows, q): (u64, usize),
    (opens, left): Checks,
) -> Result<(String, Sums), String> {
    // That plan alone, or with those that serve no step, or all: the least that opens. A copy of
    // the whole for each case costs more than the checks.
    let aside = |keep: &usize| *keep == q || roles[*keep].is_none();
    let every = 0..all.plans.len();
    let cuts = [
        vec![q],
        every.clone().filter(aside).collect(),
        every.collect::<Vec<_>>(),
    ];
    let mut why = None;
    let opened = cuts.iter().find_map(|keep| {
        let (d, o) = only_plans(all, origins, keep);
        why = opens(model, &d, o.clone());
        why.is_none()
            .then(|| (d, o, keep.iter().position(|k| *k == q)))
    });
    let (whole, origins, at) =
        opened.ok_or_else(|| format!("the right plan is refused: {why:?}"))?;
    let (plans, q) = (whole.plans.len(), at.ok_or("the plan was cut away")?);
    let right = left(&whole, q)?;
    let of_unit = |u: usize| origins[whole.plans[q].units[u].contract.0 as usize].as_ref();
    let mut starts: BTreeMap<u64, BTreeSet<i64>> = BTreeMap::new();
    for p in (0..whole.plans[q].units.len())
        .filter_map(of_unit)
        .flat_map(|o| &o.places)
    {
        if p.offset.terms.is_empty() {
            starts
                .entry(p.buffer.0)
                .or_default()
                .insert(p.offset.constant);
        }
    }
    // A card's block of tables: a buffer in which the kernels are given several.
    starts.retain(|_, s| s.len() > 3);
    // The host's block from which each is copied, by the unit that copies it: one that is no
    // kernel, reads one buffer and writes the block.
    let host: Vec<bool> = origins.iter().map(Option::is_none).collect();
    let copied = |to: u64| -> Result<u64, String> {
        let from = whole.plans[q]
            .units
            .iter()
            .map(|u| u.contract.0 as usize)
            .filter(|k| host[*k]);
        let events = from.flat_map(|k| &whole.contracts[k].events);
        let into = events.filter(|e| {
            e.writes
                .iter()
                .flat_map(|v| &v.cells)
                .any(|c| c.buffer.0 == to)
        });
        let read: BTreeSet<u64> = into
            .flat_map(|e| &e.reads)
            .flat_map(|v| &v.cells)
            .map(|c| c.buffer.0)
            .collect();
        match read.into_iter().collect::<Vec<_>>()[..] {
            [one] => Ok(one),
            ref all => Err(format!("block {to} is copied from {all:?}")),
        }
    };
    let mut blocks = vec![];
    for (device, tables) in &starts {
        let like = starts
            .iter()
            .filter(|(_, t)| *t == tables)
            .map(|(b, _)| copied(*b));
        blocks.push((
            Block {
                device: *device,
                hosts: like.collect::<Result<_, _>>()?,
            },
            tables,
        ));
    }
    let (mut cases, mut kinds) = (vec![], BTreeSet::new());
    for u in 0..whole.plans[q].units.len() {
        let Some(o) = of_unit(u) else { continue };
        for (block, (b, tables)) in blocks.iter().enumerate() {
            let here = o
                .places
                .iter()
                .filter(|p| p.buffer.0 == b.device && p.offset.terms.is_empty());
            let own: BTreeSet<i64> = here.map(|p| p.offset.constant).collect();
            if own.is_empty() || !kinds.insert((o.name.clone(), o.variant, block)) {
                continue;
            }
            let span = |from: i64| {
                (
                    from,
                    tables.range(from + 1..).next().copied().unwrap_or(i64::MAX),
                )
            };
            let case = |to: Vec<Put>| Case {
                unit: u,
                name: o.name.clone(),
                block,
                to,
            };
            for from in &own {
                cases.extend(
                    tables
                        .iter()
                        .filter(|t| *t != from)
                        .map(|to| case(vec![(span(*from), *to)])),
                );
                cases.extend(
                    own.range(from + 1..)
                        .map(|to| case(vec![(span(*from), *to), (span(*to), *from)])),
                );
            }
        }
    }
    let (mut sums, mut unsaid) = (Sums::new(), 0);
    for c in &cases {
        let (mut d, mut o) = (whole.clone(), origins.clone());
        let k = d.plans[q].units[c.unit].contract.0 as usize;
        let names = &mut d.plans[q].units[c.unit].binding;
        if !put(
            &mut d.contracts[k],
            names,
            o[k].as_mut().ok_or("no origin")?,
            &blocks[c.block].0,
            &c.to,
        ) {
            unsaid += 1;
            continue;
        }
        let asks = said_anew(&whole, &mut d, q, c.unit, &host);
        let (end, why) = match opens(model, &d, o) {
            Some(
                why @ Refusal::Failed {
                    rule: Rule::KernelDeclared,
                    ..
                },
            ) => (End::NotTheKernels, format!("{why:?}")),
            Some(why) => (End::NotAPlan, format!("{why:?}")),
            None => match left(&d, q) {
                Err(why) => (End::NotWritten, why),
                Ok(n) if n > right => (End::AskedOfEachStep, format!("{n} facts")),
                Ok(_) if asks > 0 => (End::StillTrue, format!("{asks} facts")),
                Ok(_) => (End::Opens, String::new()),
            },
        };
        let moves: Vec<_> =
            c.to.iter()
                .map(|((from, _), to)| format!("{from} on {to}"))
                .collect();
        let first = format!(
            "{}: {}",
            moves.join(", "),
            why.chars().take(260).collect::<String>()
        );
        let by = by(end, &why);
        let one = sums
            .entry((end, by, c.name.clone(), c.to.len() > 1))
            .or_insert((0, String::new()));
        one.0 += 1;
        // Of those that open each is told.
        if one.1.is_empty() {
            one.1 = first;
        } else if end >= End::StillTrue {
            one.1 += &format!("; {first}");
        }
    }
    let head = format!(
        "plan {q} of {plans}, a step of {rows} rows, {} kinds of kernel, {} cases, {unsaid} more that no fact can say, {right} facts asked of each step",
        kinds.len(),
        cases.len() - unsaid
    );
    Ok((head, sums))
}

#[test]
fn a_kernel_on_other_tables_of_its_step_is_refused() -> Result<(), String> {
    let all: Vec<(String, Steps)> = std::thread::scope(|s| {
        let each: Vec<_> = asked()
            .into_iter()
            .map(|(name, gpus, checks)| {
                s.spawn(move || (format!("{name} on {gpus}"), asked_of(name, gpus, checks)))
            })
            .collect();
        each.into_iter()
            .map(|t| t.join().expect("a target panicked"))
            .collect()
    });
    let (mut wrong, mut found, mut ends) = (vec![], vec![], BTreeSet::new());
    for (name, steps) in all {
        for (head, sums) in steps.map_err(|why| format!("{name}: {why}"))? {
            println!("{name}: {head}");
            for ((end, by, kernel, two), (n, first)) in &sums {
                let line = format!(
                    "{name}|{end:?}|{by}|{kernel}|{}|{n}|{first}",
                    if *two { "exchanged" } else { "moved" }
                );
                println!("{line}");
                ends.insert(*end);
                let legal = *end == End::StillTrue
                    && !two
                    && *n == 1
                    && LEGAL.contains(&(name.as_str(), kernel.as_str()));
                if legal {
                    found.push((name.clone(), kernel.clone()));
                } else if *end >= End::StillTrue
                    || (*two && *end == End::AskedOfEachStep)
                    || (!by.is_empty() && !BY.contains(&by.as_str()))
                {
                    wrong.push(line);
                }
            }
        }
    }
    // Read what a kernel reads of the other table before it gets a name in `LEGAL`.
    assert!(
        wrong.is_empty(),
        "these open, or are refused by something else: {wrong:#?}"
    );
    assert_eq!(
        found
            .iter()
            .map(|(t, k)| (t.as_str(), k.as_str()))
            .collect::<Vec<_>>(),
        LEGAL,
        "a legal move that is asked no more"
    );
    let all = [
        End::NotAPlan,
        End::NotTheKernels,
        End::NotWritten,
        End::AskedOfEachStep,
        End::StillTrue,
    ];
    assert_eq!(
        ends.into_iter().collect::<Vec<_>>(),
        all,
        "one of the checks was asked of nothing"
    );
    Ok(())
}
