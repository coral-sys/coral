//! **One contract of a plan, alone, asked by `qualify`'s own check of the values, with no card and
//! no kernel**: for whoever writes a kernel's contract or an operator's inputs, before a target
//! runs it.
//!
//! The check (`graph_order/engine/values.rs`) is the one that asks a card. Here it finds host
//! memory, and no kernel runs: it lays the right results itself, plants each listed mistake in
//! them, and says which rows refuse it. So a run says of a contract:
//! - whether the plan verifier takes its launches and their arguments, one step of what it asks of
//!   a plan (`check_contract` and `launch_args::check_args`);
//! - which listed mistakes its inputs show (`caught`) and which they hide (`missed`);
//! - which rows of numbers do not reach its ports (`left_out`), and by name what is not asked at
//!   all: an operator that nobody wrote inputs for, a format that is not judged.
//!
//! **It says nothing of a kernel**, and no server or check reads its answer. Refused by name: a
//! contract that finds its cells by index words, one on two GPUs, and one whose output some items
//! alone store.
//!
//! A large table or matrix takes minutes on a CPU, so a run asks a few small contracts ([`SMALL`]).
//! `ONE_UNIT=<a part of an entry's name>` asks the contracts with it instead, and `ONE_UNIT=` all
//! of them.
//!
//! A contract that no target serves yet is asked in a plan of its own model beside stand-ins. Run
//! it with `cargo test -p coral-fake-driver --test one_unit -- --nocapture`.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

#[path = "graph_order/engine/coded.rs"]
#[allow(dead_code, reason = "codes with scales are tested in engine_coded.rs")]
mod coded;
#[path = "graph_order/engine/largest.rs"]
mod largest;
#[path = "graph_order/engine/ranges.rs"]
#[allow(
    dead_code,
    reason = "the sorting of a unit's bytes is tested in engine_ranges.rs"
)]
mod ranges;
#[path = "graph_order/engine/tied.rs"]
#[allow(
    dead_code,
    reason = "a word that goes with another table's is tested in engine_tied.rs"
)]
mod tied;
#[path = "graph_order/engine/values.rs"]
#[allow(
    dead_code,
    reason = "what a card's units need is tested in engine_values.rs"
)]
mod values;

use coral_kernel_h100::catalog::by_vocab::vocab_102400;
use coral_planner_lm::plan::PlanRole;
use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg;
use coral_oracle::views::{never_has_a_member, same_for_every_item, view_runs};
use coral_plan_ir::data::{
    AssertData, BodyNodeData, ContractData, DeploymentData, DeviceKindData, OperandData,
    OutputData, PortData, ViewData,
};
use coral_plan_ir::ids::{PlanIx, UnitIx};
use coral_plan_ir::refusal::Site;
use coral_plan_analysis::args::{affine_at, DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_analysis::contract_check::check_contract;
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_plan_devices::launch_args::check_args;
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_test_plans::contracts::runs_kernel;
use coral_test_plans::deepseek_h100::{plans_in_halves, PAGES, WITHOUT_A_MASK};
use coral_test_plans::read::ReadPlans;
use largest::largest;
use ranges::Span;
use std::collections::{BTreeMap, BTreeSet};
use values::{check, Out, Port, Said, Shape, Stop, Unit, R};

/// The first buffer's address, and what each begins at a multiple of.
const BASE: u64 = 0x1_0000;

fn to_usize(x: u64) -> R<usize> {
    usize::try_from(x).map_err(|e| e.to_string())
}

/// **One unit of a plan on host memory**, every parameter at the most that the plan allows. Each
/// buffer that its contract names has memory of its own.
struct Alone<'a> {
    d: &'a DeploymentData,
    plan: usize,
    contract: &'a ContractData,
    args: RealArgs,
    bytes: Vec<Vec<u8>>,
    items: usize,
    /// The card that its launches run on, as the plan names it.
    target: String,
}

impl<'a> Alone<'a> {
    /// Unit `u` of plan `q`, which the plan verifier takes.
    fn of(d: &'a DeploymentData, q: usize, u: usize) -> R<Alone<'a>> {
        let plan = d.plans.get(q).ok_or("no such plan")?;
        let contract = d
            .contracts
            .get(to_usize(
                plan.units.get(u).ok_or("no such unit")?.contract.0,
            )?)
            .ok_or("no contract")?;
        let on: BTreeSet<u64> = contract
            .events
            .iter()
            .flat_map(|e| &e.launches)
            .map(|l| l.device)
            .collect();
        let [device] = on.iter().copied().collect::<Vec<_>>()[..] else {
            return Err(format!(
                "its launches run on {} devices, and one is asked here",
                on.len()
            ));
        };
        let of = d
            .devices
            .get(to_usize(device)?)
            .ok_or("a device that the plan does not have")?;
        let DeviceKindData::Device { backend: target } = &of.kind else {
            return Err("its launches run on the host".into());
        };
        let mut steps: u64 = 0;
        let c = plan.units[u].contract;
        let site = Site {
            plan: Some(q as u64),
            unit: Some(UnitIx(u as u64)),
            contract: Some(c),
            ..Site::none()
        };
        check_contract(d, PlanIx(q as u64), UnitIx(u as u64), &mut steps)
            .map_err(|why| format!("the plan verifier refuses it: {why:?}"))?;
        check_args(&d.devices, &plan.frame, contract, site, &mut steps)
            .map_err(|why| format!("the plan verifier refuses it: {why:?}"))?;
        let ints: Vec<i64> = plan.frame.params.iter().map(|(_, most)| *most).collect();
        let sizes =
            frame_sizes(&plan.frame, &ints).map_err(|why| format!("the plan's frame: {why:?}"))?;
        let views = contract
            .inputs
            .iter()
            .map(|p| &p.view)
            .chain(contract.outputs.iter().map(|o| &o.view));
        let named: BTreeSet<u64> = views.flat_map(|v| &v.cells).map(|c| c.buffer.0).collect();
        let (mut at, mut base, mut bytes) = (BASE, vec![], vec![]);
        for (b, (from, end)) in (0u64..).zip(&sizes.spans) {
            let size = u64::try_from(end - from).map_err(|e| e.to_string())?;
            base.push(DeviceAddr { device, offset: at });
            at += size.next_multiple_of(BASE) + BASE;
            bytes.push(vec![
                0;
                if named.contains(&b) {
                    to_usize(size)?
                } else {
                    0
                }
            ]);
        }
        let args = RealArgs { ints, base };
        let items = affine_at(&ByteMemory::empty(), &args, &[], &contract.items)
            .ok_or("its items have no number")?;
        let items = usize::try_from(items).map_err(|e| e.to_string())?;
        let mut unit = Alone {
            d,
            plan: q,
            contract,
            args,
            bytes,
            items,
            target: target.clone(),
        };
        unit.fill()?;
        Ok(unit)
    }

    /// Numbers for what the check leaves as it finds it, such as a weight: multiples of `2^-7` in
    /// `[-1, 1)`.
    fn fill(&mut self) -> R<()> {
        for (p, port) in self.shape()?.ports.iter().enumerate() {
            for (item, place) in port.places.iter().enumerate() {
                let n =
                    place.iter().map(|s| s.bytes).sum::<u64>() / port.elem.bytes().max(1) as u64;
                if port.elem == Elem::Scaled {
                    continue;
                }
                let x = coral_oracle::inputs::plain(item, p, to_usize(n)?);
                let mut new = x.iter().flat_map(|x| port.elem.encode(*x));
                for s in place {
                    let own: Vec<u8> = new.by_ref().take(to_usize(s.bytes)?).collect();
                    self.put(*s, &own)?;
                }
            }
        }
        Ok(())
    }

    fn elem(&self, v: &ViewData) -> R<Elem> {
        let spec = self
            .d
            .policy
            .codecs
            .get(to_usize(v.codec)?)
            .ok_or("a view without a format")?;
        match (spec.id.as_str(), spec.attributes.as_slice()) {
            ("coral/fp8-e4m3-blk", [0]) => Ok(Elem::Scaled),
            (id, words) => Elem::of_codec(id, words),
        }
    }

    /// The bytes of view `v` by item, in the order in which the operator reads them; with `shared`
    /// those that every item reads, once.
    fn places(&self, v: &ViewData, shared: bool) -> R<Vec<Vec<Span>>> {
        let scaled = self.elem(v)? == Elem::Scaled;
        let n = if shared { 1 } else { self.items };
        let (mut first, mut second) = (vec![vec![]; n], vec![vec![]; n]);
        let runs = view_runs(
            &self.d.plans[self.plan].frame,
            v,
            &self.args,
            &ByteMemory::empty(),
            shared,
        )
        .map_err(|why| {
            format!("a view that this check does not walk (index words are not asked here): {why}")
        })?;
        for run in runs {
            let item = if shared {
                0
            } else {
                usize::try_from(*run.at.x.first().ok_or("a view without an item")?)
                    .map_err(|e| e.to_string())?
            };
            // A view of one number an item runs along the items.
            let along = if run.at.x.len() == 1 && !shared {
                run.n
            } else {
                1
            };
            for (k, cell) in run.cells.iter().enumerate() {
                let to = match k {
                    0 => &mut first,
                    1 if scaled => &mut second,
                    _ => return Err("numbers of several cells".into()),
                };
                let size = (cell.end - cell.start) / along as u64;
                for i in 0..along {
                    let at = self.args.base[to_usize(cell.buffer.0)?].offset
                        + cell.start
                        + size * i as u64;
                    let own: &mut Vec<Span> = to
                        .get_mut(item + i)
                        .ok_or_else(|| format!("item {} of {n}", item + i))?;
                    match own.last_mut() {
                        Some(last) if !scaled && last.end() == at => last.bytes += size,
                        _ => own.push(Span {
                            gpu: 0,
                            at,
                            bytes: size,
                        }),
                    }
                }
            }
        }
        if scaled {
            return first
                .into_iter()
                .zip(second)
                .map(|(codes, scales)| coded::place(codes, scales))
                .collect();
        }
        Ok(first)
    }

    /// The buffer that has `s`, and where in it.
    fn within(&self, s: Span) -> R<(usize, std::ops::Range<usize>)> {
        let b = self
            .args
            .base
            .partition_point(|b| b.offset <= s.at)
            .checked_sub(1)
            .ok_or("before every buffer")?;
        let from = to_usize(s.at - self.args.base[b].offset)?;
        let to = from + to_usize(s.bytes)?;
        if to > self.bytes[b].len() {
            return Err(format!("{s:?} leaves buffer {b}"));
        }
        Ok((b, from..to))
    }
}

fn arg(a: &OperandData) -> R<OpArg> {
    match a {
        OperandData::Input(p) => Ok(OpArg::Input(to_usize(*p)?)),
        OperandData::Body(j) => Ok(OpArg::Body(to_usize(*j)?)),
        OperandData::Carry { .. } => {
            Err("a unit whose items go on from one another is not asked here".into())
        }
    }
}

impl Unit for Alone<'_> {
    fn shape(&self) -> R<Shape> {
        let c = self.contract;
        let step = |n: &BodyNodeData| -> R<UnitStep> {
            let spec = self
                .d
                .policy
                .ops
                .get(to_usize(n.op)?)
                .ok_or("an operator without a row")?;
            let args = n.args.iter().map(arg).collect::<R<_>>()?;
            Ok(UnitStep {
                id: spec.id.clone(),
                words: spec.attributes.clone(),
                args,
            })
        };
        let port = |p: &PortData| -> R<Port> {
            if !p.zero.is_empty() || p.mirror.is_some() {
                return Err("a port with zero points or a copy on another GPU".into());
            }
            // A port without a member names a cell all the same, and no item reads it: nothing is
            // laid there, and nothing is asked of its numbers.
            if never_has_a_member(p) {
                let places = vec![vec![]; self.items];
                return Ok(Port {
                    elem: self.elem(&p.view)?,
                    shared: false,
                    still: false,
                    places: values::places::own(places),
                    largest: None,
                });
            }
            let shared = same_for_every_item(p);
            // Without a word by which a view finds bytes, only a number that nobody knows the
            // largest of stays as it is.
            let param = |n: u64| self.args.ints.get(usize::try_from(n).ok()?).copied();
            let at = tied::Step {
                items: i64::try_from(self.items).map_err(|e| e.to_string())?,
                param: &param,
            };
            let (largest, unknown) = largest(&at, c, p);
            Ok(Port {
                elem: self.elem(&p.view)?,
                shared,
                still: unknown,
                places: values::places::own(self.places(&p.view, shared)?),
                largest,
            })
        };
        let out = |o: &OutputData| -> R<Out> {
            if !o.live.is_empty() {
                return Err("an output that some items alone store".into());
            }
            Ok(Out {
                of: arg(&o.source)?,
                elem: self.elem(&o.view)?,
                places: self.places(&o.view, false)?,
            })
        };
        let named = |what: &str, n: usize, why: String| format!("{what} {n}: {why}");
        Ok(Shape {
            steps: c.body.iter().map(step).collect::<R<_>>()?,
            ports: c
                .inputs
                .iter()
                .enumerate()
                .map(|(n, p)| port(p).map_err(|e| named("port", n, e)))
                .collect::<R<_>>()?,
            outputs: c
                .outputs
                .iter()
                .enumerate()
                .map(|(n, o)| out(o).map_err(|e| named("output", n, e)))
                .collect::<R<_>>()?,
            items: self.items,
            requests: vec![],
            carried: None,
            absent: c.inputs.iter().map(never_has_a_member).collect(),
            target: self.target.clone(),
        })
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        of.iter()
            .map(|s| self.within(*s).map(|(b, at)| self.bytes[b][at].to_vec()))
            .collect()
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        let (b, at) = self.within(at)?;
        self.bytes[b][at].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        false
    }
}

/// What the check says of `unit`, printed whole under the name `name`.
fn said(name: &str, unit: R<Alone<'_>>) -> Result<Said, Stop> {
    let said = check(&mut unit?)?;
    println!("{name}: {} numbers compared", said.compared);
    for (what, all) in [
        ("FAULT", &said.faults),
        ("caught", &said.caught),
        ("MISSED", &said.missed),
        ("left out", &said.left_out),
        ("open", &said.open),
        ("idle", &said.idle),
    ] {
        all.iter().for_each(|x| println!("  {what}: {x}"));
    }
    Ok(said)
}

/// What a run asks where nobody names a contract: a norm, a product with a small matrix, one with
/// two weights, and a sum with its norm.
const SMALL: [&str; 4] = [
    "ind_7f95a79b_sm90",
    "lt_dsv2_router_f32",
    "lt_dsv2_q_kv_cat",
    "ind_d10fad7b_sm90",
];

/// The contract of a unit.
fn contract(d: &DeploymentData, q: usize, u: usize) -> &ContractData {
    let at = to_usize(d.plans[q].units[u].contract.0).expect("a contract's number");
    &d.contracts[at]
}

/// The operator of the first node of `c`: its row in the plan's table.
fn first_operator(c: &ContractData) -> usize {
    to_usize(c.body[0].op).expect("an operator's number")
}

/// The kernels of the plans that serve steps, each once for each size of step: the plan, the unit,
/// the entry that the builder chose for it, and the rows.
fn kernels(p: &ReadPlans) -> Vec<(usize, usize, &str, u64)> {
    let (d, mut seen, mut out) = (&p.deployment, BTreeSet::new(), vec![]);
    for (q, (built, plan)) in p.plans.iter().zip(&d.plans).enumerate() {
        let PlanRole::Serving(class) = built.role else {
            continue;
        };
        let kernels = (0..plan.units.len()).filter(|u| runs_kernel(d, contract(d, q, *u)));
        for (u, by) in kernels.zip(&built.kernels) {
            if seen.insert((class.tokens, by)) {
                out.push((q, u, by.as_str(), class.tokens));
            }
        }
    }
    out
}

/// What the check says of the contracts of `of` that this run asks.
#[derive(Default)]
struct Answers {
    /// Asked whole: numbers were compared, and no question stayed open.
    asked: BTreeSet<String>,
    /// Asked in part: the questions that stayed open, each with its reason.
    partly: BTreeMap<String, Vec<String>>,
    /// Not asked, with the reason.
    not_asked: BTreeMap<String, String>,
    /// Each fault, and each mistake whose rows ran and let it pass.
    wrong: Vec<String>,
}

/// The part of a name by which `ONE_UNIT` asks.
fn asked_for() -> Option<String> {
    std::env::var("ONE_UNIT").ok()
}

/// Asks those of `of` whose entry has `named` in its name, or [`SMALL`].
fn answers(p: &ReadPlans, of: &[(usize, usize, &str, u64)], named: Option<&str>) -> Answers {
    let (mut out, d) = (Answers::default(), &p.deployment);
    for (q, u, by, rows) in of {
        let left_out = match named {
            Some(part) => !by.contains(part),
            None => !SMALL.iter().any(|small| by.contains(small)),
        };
        if left_out {
            println!("LEFT OUT {by} at {rows} rows: ONE_UNIT asks it by name");
            continue;
        }
        let name = format!("{by} at {rows} rows");
        match said(&name, Alone::of(d, *q, *u)) {
            Ok(s) if s.compared == 0 => {
                println!("NOT ASKED {name}: no number was compared");
                out.not_asked.insert(name, "no number was compared".into());
            }
            Ok(s) => {
                let how = if s.open.is_empty() {
                    "ASKED"
                } else {
                    "ASKED IN PART"
                };
                let (caught, missed, idle) = (s.caught.len(), s.missed.len(), s.idle.len());
                println!(
                    "{how} {name}: {caught} caught, {missed} missed, {} open, {idle} idle",
                    s.open.len()
                );
                out.wrong
                    .extend(s.faults.iter().map(|x| format!("{name}: {x}")));
                out.wrong
                    .extend(s.missed.iter().map(|x| format!("{name}: no row shows {x}")));
                if s.open.is_empty() {
                    out.asked.insert(name);
                } else {
                    out.partly.insert(name, s.open);
                }
            }
            Err(why) => {
                println!("NOT ASKED {name}: {why:?}");
                out.not_asked.insert(name, format!("{why:?}"));
            }
        }
    }
    let (asked, partly, not) = (out.asked.len(), out.partly.len(), out.not_asked.len());
    println!(
        "{asked} asked whole, {partly} in part, {not} not asked, of {}",
        of.len()
    );
    // A name that no entry has would ask nothing and be green.
    assert!(
        asked + partly + not > 0,
        "no contract of the plans is asked by ONE_UNIT={named:?}"
    );
    out
}

/// The plans of DeepSeek-V2-Lite on one H100 for steps of 8 rows.
fn served() -> ReadPlans {
    let catalog = vocab_102400::catalog_for(KernelChoice {
        classes: &[BatchBucketWire {
            requests: 8,
            tokens: 8,
        }],
        preferences: WITHOUT_A_MASK,
    });
    plans_in_halves(&catalog, PAGES).expect("the plans")
}

/// **A contract that is asked refuses each listed mistake of its operators whose rows ran, and what
/// stays open or is not asked is told with its reason.** Of [`SMALL`], which a run without a name
/// asks, nothing stays open.
#[test]
fn each_contract_of_a_plan_shows_its_mistakes_or_is_named() {
    let p = served();
    let named = asked_for();
    let said = answers(&p, &kernels(&p), named.as_deref());
    assert!(said.wrong.is_empty(), "{}", said.wrong.join("\n"));
    if named.is_none() {
        for small in SMALL {
            let whole = said
                .asked
                .iter()
                .filter(|name| name.contains(small))
                .count();
            assert_eq!(
                whole, 1,
                "{small}: in part {:?}, not asked {:?}",
                said.partly, said.not_asked
            );
        }
    }
}

/// **What is not asked is told by its operator's name**: the norm with an operator in its place
/// that nobody wrote inputs for.
#[test]
fn an_operator_without_inputs_is_named() {
    let mut p = served();
    let d = &p.deployment;
    let is_norm = |c: &ContractData| {
        c.body.len() == 1 && d.policy.ops[first_operator(c)].id == "coral/rms-norm"
    };
    let all = kernels(&p);
    let norm = all.iter().find(|(q, u, ..)| is_norm(contract(d, *q, *u)));
    let (q, u) = norm.map(|(q, u, ..)| (*q, *u)).expect("a norm");
    let op = first_operator(contract(d, q, u));
    p.deployment.policy.ops[op].id = "coral/of-nobody".into();
    let mut unit = Alone::of(&p.deployment, q, u).expect("a unit");
    let Err(why) = check(&mut unit) else {
        panic!("asked")
    };
    assert!(format!("{why:?}").contains("coral/of-nobody"), "{why:?}");
}

/// Planted: a name that no entry has. Such a run asks nothing, and it is not green.
#[test]
#[should_panic(expected = "no contract of the plans is asked")]
fn a_name_that_no_entry_has_is_refused() {
    let p = served();
    answers(&p, &kernels(&p), Some("of-nobody"));
}

/// Planted: a rotation without the facts that bound its positions. Its rows can not be made then,
/// so it is asked in part, and the open question says why. The launch has it beside a store that
/// some rows alone have, which is not asked here: the contract is without that one.
#[test]
fn a_contract_with_an_open_question_is_not_asked_whole() {
    let mut p = served();
    let rotation = "ds_latent_in";
    let (q, u) = kernels(&p)
        .iter()
        .find(|k| k.2.contains(rotation))
        .map(|k| (k.0, k.1))
        .expect("a rotation");
    let d = &mut p.deployment;
    let at = to_usize(d.plans[q].units[u].contract.0).expect("a contract's number");
    let is_turn = |n: &&BodyNodeData| {
        usize::try_from(n.op).is_ok_and(|op| d.policy.ops[op].id == "coral/turn-cos")
    };
    let turn = d.contracts[at].body.iter().find(is_turn).expect("a turn");
    let Ok(OpArg::Input(port)) = arg(&turn.args[0]) else {
        panic!("a position that is no input")
    };
    let c = &mut d.contracts[at];
    let position = c.inputs[port].view.cells[0].buffer;
    let all = c.outputs.len();
    c.outputs.retain(|o| o.live.is_empty());
    assert!(!c.outputs.is_empty() && c.outputs.len() < all, "a store");
    let bounds = |f: &AssertData| {
        matches!(f, AssertData::AllHold { conclusion, .. }
            if matches!(&conclusion.words[..], [(-1, word)] if word.buffer == position))
    };
    let mut bounded = 0;
    for e in &mut c.events {
        let facts = e.int_pre.len();
        e.int_pre.retain(|f| !bounds(f));
        bounded += facts - e.int_pre.len();
    }
    assert!(bounded > 0, "a fact that bounds a position");
    let said = answers(&p, &kernels(&p), Some(rotation));
    let open: Vec<&String> = said.partly.values().flatten().collect();
    assert!(
        said.asked.is_empty() && open.iter().any(|why| why.contains("no largest position")),
        "{open:?} {:?}",
        said.not_asked
    );
}

/// What the stand-in for a kernel does wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// Each item takes the next one's row, and the last one the first's: another request's numbers.
    NextRow,
    /// Of the item in the middle the last number is half of what it has to be. All others are
    /// right.
    OneNumber,
}

/// **A norm of a served plan with a kernel that runs**: a stand-in on the processor, right or
/// broken. The check finds its results as it finds those of a card.
struct Norm<'a> {
    of: Alone<'a>,
    wrong: Wrong,
    /// The epsilon, and for each item where its row and its result lie; where the scales lie, which
    /// every item reads.
    eps: f64,
    rows: Vec<Vec<Span>>,
    scales: Vec<Span>,
    results: Vec<Vec<Span>>,
    elem: [Elem; 3],
}

impl<'a> Norm<'a> {
    fn of(of: Alone<'a>, wrong: Wrong) -> R<Norm<'a>> {
        let shape = of.shape()?;
        let words = shape
            .steps
            .first()
            .map(|s| s.words.clone())
            .unwrap_or_default();
        let ([1, _, num, den, 0], [x, w], [y]) = (&words[..], &shape.ports[..], &shape.outputs[..])
        else {
            return Err(format!("no norm of whole rows: {words:?}"));
        };
        Ok(Norm {
            wrong,
            eps: *num as f64 / *den as f64,
            rows: x.places.iter().map(|x| x.to_vec()).collect(),
            scales: w.places.first().ok_or("no scales")?.to_vec(),
            results: y.places.clone(),
            elem: [x.elem, w.elem, y.elem],
            of,
        })
    }

    fn numbers(&mut self, elem: Elem, at: &[Span]) -> R<Vec<f64>> {
        Ok(elem.values(&self.of.get(at)?.concat()))
    }
}

impl Unit for Norm<'_> {
    fn shape(&self) -> R<Shape> {
        self.of.shape()
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.of.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.of.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        let [x, w, y] = self.elem;
        let scales = self.scales.clone();
        let scales = self.numbers(w, &scales)?;
        let items = self.rows.len();
        for item in 0..items {
            let from = if self.wrong == Wrong::NextRow {
                (item + 1) % items
            } else {
                item
            };
            let (row, result) = (self.rows[from].clone(), self.results[item].clone());
            let row = self.numbers(x, &row)?;
            let mean = row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64;
            let by = (mean + self.eps).sqrt();
            let mut out: Vec<f64> = row.iter().zip(&scales).map(|(x, s)| s * x / by).collect();
            if let (Wrong::OneNumber, true, Some(last)) =
                (self.wrong, item == items / 2, out.last_mut())
            {
                *last /= 2.0;
            }
            let mut bytes = out.iter().flat_map(|n| y.encode(*n));
            for s in result {
                let own: Vec<u8> = bytes.by_ref().take(to_usize(s.bytes)?).collect();
                self.of.put(s, &own)?;
            }
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

/// **A broken kernel is told by its row, item, output and number, with what it stored and what is
/// right**, and a right one of the same contract passes. The contract is one that a served plan
/// runs, named by its operator. Nothing else is asked: no list of contracts, no permission for an
/// open question, no file of a run.
#[test]
fn a_broken_kernel_of_one_contract_is_told_with_its_place() {
    let p = served();
    let d = &p.deployment;
    let is_norm = |c: &ContractData| {
        c.body.len() == 1 && d.policy.ops[first_operator(c)].id == "coral/rms-norm"
    };
    let (q, u) = kernels(&p)
        .iter()
        .find(|k| is_norm(contract(d, k.0, k.1)))
        .map(|k| (k.0, k.1))
        .expect("a norm");
    let asked = |wrong: Wrong| {
        let unit = Alone::of(d, q, u).expect("a unit");
        let (items, width) = (unit.items, numbers_an_item(&unit));
        let said = check(&mut Norm::of(unit, wrong).expect("a norm")).expect("asked");
        println!(
            "{wrong:?}: {} numbers compared, {} faults, the first: {:?}",
            said.compared,
            said.faults.len(),
            said.faults.first()
        );
        (said, items, width)
    };
    let (right, items, width) = asked(Wrong::Nothing);
    assert!(
        right.faults.is_empty() && right.missed.is_empty(),
        "{:?} {:?}",
        right.faults,
        right.missed
    );
    assert!(
        right.compared >= (items * width) as u64,
        "{} numbers",
        right.compared
    );
    let (next, ..) = asked(Wrong::NextRow);
    let (one, ..) = asked(Wrong::OneNumber);
    for told in [&next, &one] {
        let first = told.faults.first().expect("a broken kernel is refused");
        for part in [
            "item ",
            "output 0 (coral/rms-norm)",
            "the worst is element ",
            " is stored, ",
            " is right, ",
        ] {
            assert!(first.contains(part), "{part:?} is not in: {first}");
        }
    }
    let place = [
        format!("item {}, ", items / 2),
        format!("the worst is element {}: ", width - 1),
    ];
    assert!(
        one.faults
            .iter()
            .all(|f| place.iter().all(|x| f.contains(x))),
        "{place:?}: {:?}",
        one.faults
    );
}

/// How many numbers an item of `unit` stores.
fn numbers_an_item(unit: &Alone<'_>) -> usize {
    let shape = unit.shape().expect("a shape");
    let of: u64 = shape.outputs[0].places[0].iter().map(|s| s.bytes).sum();
    to_usize(of).expect("a size") / shape.outputs[0].elem.bytes()
}
