//! **Each launch of a mesh's plans against the data of its program**, as a start asks it
//! (`coral_backend_compiled_fit::plans`). Every program is the one that the lowering emitted for
//! the launch, and its data is read from the head of its text.
//!
//! The kernel library's digests are of the texts that a server was built with. So each launch here
//! gets the digest of the text that was emitted for it.
#[path = "mesh_array_faults.rs"]
mod mesh_array_faults;
#[path = "mesh_two_plans.rs"]
mod mesh_two_plans;

use coral_backend_compiled::start_check::program_refusal;
use coral_backend_compiled_fit::{bytes, chips, copies, formats, plans};
use coral_plan_ir::data::{
    AffineData, ArgData, CellData, ContractData, DeploymentData, OperandData, OutputData, ViewData,
    WordData,
};
use coral_plan_ir::ids::BufferIx;
use coral_test_plans::moved::renamed;
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire, ProgramWire,
};
use mesh_array_faults::{
    another_shape, exchange_lists, leave_out_the_last, lie_otherwise, new_as_in_place,
    one_on_a_chip, one_row_less,
};
use mesh_two_plans::{guides_alone, wrong_between_plans};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// How many cases of one kind are asked at one time.
const THREADS: usize = 8;

/// The answers to `cases`, in their order, [`THREADS`] of them asked at one time. A free thread
/// takes the next case, so a long one holds nobody up.
fn side_by_side<C: Sync, A: Send>(cases: &[C], ask: impl Fn(&C) -> A + Sync) -> Vec<A> {
    let next = AtomicUsize::new(0);
    let own = || {
        let mut said = vec![];
        while let Some((at, case)) = {
            let at = next.fetch_add(1, Ordering::Relaxed);
            cases.get(at).map(|c| (at, c))
        } {
            said.push((at, ask(case)));
        }
        said
    };
    let mut all: Vec<(usize, A)> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..THREADS.min(cases.len()))
            .map(|_| s.spawn(own))
            .collect();
        let said = threads
            .into_iter()
            .map(|t| t.join().expect("a thread's answers"));
        said.flatten().collect()
    });
    all.sort_by_key(|(at, _)| *at);
    all.into_iter().map(|(_, a)| a).collect()
}

/// The plans of a server, and the programs of their launches.
pub struct Fit {
    plans: DeploymentData,
    programs: BTreeMap<[u8; 32], ProgramWire>,
    /// The programs of merged units.
    merged: BTreeSet<[u8; 32]>,
    launches: usize,
    /// How many launches of each plan.
    of_plan: BTreeMap<usize, usize>,
}

/// A weight that a program takes: the program, the argument, and the buffers under it, each with
/// its plan.
type WeightTaken = (usize, usize, BTreeSet<(usize, u64)>);

impl Fit {
    /// No launch has its program yet.
    pub fn of(plans: DeploymentData) -> Fit {
        Fit {
            plans,
            programs: BTreeMap::new(),
            merged: BTreeSet::new(),
            launches: 0,
            of_plan: BTreeMap::new(),
        }
    }

    /// `program` is that of the launch of unit `unit` of plan `plan`.
    pub fn launches(&mut self, plan: usize, unit: usize, program: ProgramWire) {
        let contract = self.plans.plans[plan].units[unit].contract.0 as usize;
        let launch = &mut self.plans.contracts[contract].events[0].launches[0];
        launch.digest = program.text_sha256.to_vec();
        self.programs.insert(program.text_sha256, program);
        self.launches += 1;
        *self.of_plan.entry(plan).or_default() += 1;
    }

    /// As [`Fit::launches`], of a unit that several were merged into.
    #[allow(dead_code, reason = "each target asks its own part of it")]
    pub fn launches_merged(&mut self, plan: usize, unit: usize, program: ProgramWire) {
        self.merged.insert(program.text_sha256);
        self.launches(plan, unit, program);
    }

    /// Asks all launches: what is wrong, if anything is, and a line with their number and the time.
    pub fn verdict(&mut self) -> (String, Vec<String>) {
        let programs: Vec<ProgramWire> = self.programs.values().cloned().collect();
        let mut wrong: Vec<String> = programs.iter().filter_map(program_refusal).collect();
        wrong.extend(self.asked_with_faults(&programs));
        let (n, many) = (self.launches, programs.len());
        (
            format!(
                "FIT {n} launches ({:?} by plan), {many} programs, {} of them merged",
                self.of_plan,
                self.merged.len()
            ),
            wrong,
        )
    }

    /// What the start says of the plans ([`said_of`]).
    fn ask(&self, programs: &[ProgramWire], ranks: bool) -> Said {
        said_of(&self.plans, programs, ranks)
    }

    /// The ports and outputs of a unit whose format is not shown, each asked alone.
    fn formats_of(&self, q: usize, c: &ContractData, w: &ProgramWire) -> String {
        let (mut one, mut said) = (c.clone(), vec![]);
        let holds = |one: &ContractData| formats::check_formats(&self.plans, q, one, w).is_ok();
        let seen = |v: &ViewData| {
            let cells: Vec<_> = (v.cells.iter())
                .map(|c| {
                    let words: Vec<_> = (c.offset.words.iter())
                        .map(|(n, w)| (*n, w.buffer.0))
                        .collect();
                    (c.buffer.0, c.offset.linear.constant, words, c.width)
                })
                .collect();
            let guards: Vec<_> = (v.guards.iter())
                .map(|g| {
                    let words: Vec<_> = g.words.iter().map(|(n, w)| (*n, w.buffer.0)).collect();
                    (g.linear.constant, g.linear.terms.len(), words)
                })
                .collect();
            let codec = &self.plans.policy.codecs[v.codec as usize].id;
            format!("format {codec}, cells (buffer, first byte, words, width) {cells:?}, conditions (number, terms, words) {guards:?}")
        };
        one.outputs.clear();
        for (i, port) in c.inputs.iter().enumerate() {
            one.inputs = vec![port.clone()];
            if !holds(&one) {
                said.push(format!("port {i}: {}", seen(&port.view)));
            }
        }
        one.inputs.clear();
        for (i, output) in c.outputs.iter().enumerate() {
            one.outputs = vec![output.clone()];
            if !holds(&one) {
                said.push(format!("output {i}: {}", seen(&output.view)));
            }
        }
        one.outputs.clear();
        let rest = if holds(&one) {
            ""
        } else {
            ", and the event's own words"
        };
        let all: Vec<String> = said
            .iter()
            .map(|x| x.chars().take(1500).collect())
            .collect();
        format!(
            "{} of them: {}{rest}",
            all.len(),
            all[..all.len().min(3)].join(" ; ")
        )
    }

    /// Every unit of the right plans that one of the clauses refuses, with the clause's word and
    /// the unit's operators.
    fn refused_units(&self, programs: &[ProgramWire]) -> Vec<String> {
        let mut out = vec![];
        for (q, p) in self.plans.plans.iter().enumerate() {
            for (u, unit) in p.units.iter().enumerate() {
                let c = &self.plans.contracts[unit.contract.0 as usize];
                let Some(e) = c.events.first() else { continue };
                let Some(l) = e.launches.first() else {
                    continue;
                };
                let Some(w) = programs.iter().find(|w| w.text_sha256[..] == l.digest[..]) else {
                    continue;
                };
                let moved = copies::check_moved_whole(&self.plans, w, l, c);
                let said = [
                    bytes::check_bytes(&self.plans, q, e, w).err(),
                    copies::check_copies(w, l, c).err(),
                    (!moved).then_some(coral_backend_compiled_fit::ProgramMisfit::FloatsMoved),
                    chips::check_chips(&self.plans, &p.frame, w, l, c).err(),
                ];
                if let Err(why) = formats::check_formats(&self.plans, q, c, w) {
                    out.push(format!(
                        "plan {q} unit {u}: {why:?}: {}",
                        self.formats_of(q, c, w)
                    ));
                }
                let mut ops: Vec<&str> = vec![];
                for n in &c.body {
                    ops.push(&self.plans.policy.ops[n.op as usize].id);
                }
                ops.dedup();
                for no in said.into_iter().flatten() {
                    out.push(format!("plan {q} unit {u}: {no:?}, {ops:?}"));
                }
            }
        }
        out
    }

    /// **What the start says of the right programs, and of every fault in every program that can
    /// have it.** Gives what is wrong: a right unit that is refused, a fault that is taken or
    /// refused by another word than its own, and a list of which nothing was asked.
    fn asked_with_faults(&self, programs: &[ProgramWire]) -> Vec<String> {
        let ranks = over_ranks(programs);
        let mut wrong = vec![];
        let units: usize = self.plans.plans.iter().map(|p| p.units.len()).sum();
        let began = Instant::now();
        let said = self.ask(programs, ranks);
        let took = began.elapsed();
        let all: Vec<&ProgramWire> = programs.iter().collect();
        let cut = plans::is_cut_inside(&all);
        let moves = plans::check_moves(&self.plans, &all);
        println!(
            "  CHECKED {said:?} of {} launches, {units} units of {} plans, in {took:?}; cut inside {cut}, floats handed on {}",
            self.launches,
            self.plans.plans.len(),
            moves.as_ref().err().map_or("none".into(), |e| format!("{e:?}")),
        );
        if said != Ok(self.launches) || self.launches == 0 {
            wrong.push(format!(
                "the right plans are refused: {said:?} of {}",
                self.launches
            ));
            let refused = self.refused_units(programs);
            println!("  REFUSED {} right units", refused.len());
            for unit in refused.iter().take(12) {
                println!("  REFUSED {unit}");
            }
            return wrong;
        }
        // The two words that tell an older plan from the claim's. On one chip nothing is cut.
        let many_chips = programs.iter().any(|p| p.mesh > 1);
        // A merged unit hands on no floats, cut or not.
        let hands_on = !ranks && self.merged.is_empty();
        if many_chips && (cut, moves.is_err()) != (!ranks, hands_on) {
            wrong.push(format!(
                "cut inside {cut} and floats handed on {}, in plans {} ranks",
                moves.is_err(),
                if ranks { "with" } else { "without" }
            ));
        }
        let alone = guides_alone(&self.plans);
        if !alone.is_empty() {
            wrong.push(format!(
                "nothing shows one address for the kept buffers {alone:?}"
            ));
        }
        let faults = if ranks { RANK_FAULTS } else { FAULTS };
        let each = side_by_side(faults, |(fault, name)| {
            self.planted(programs, ranks, *fault, name)
        });
        wrong.extend(each.into_iter().flatten());
        if ranks {
            wrong.extend(self.every_pair_of_ranks(programs, "weights", exchange_weights_of));
            wrong.extend(
                self.every_pair_of_ranks(programs, STATES, |p, a, b| {
                    exchange_kept_of(p, STATE, a, b)
                }),
            );
            wrong.extend(
                self.every_pair_of_ranks(programs, "pools", |p, a, b| {
                    exchange_kept_of(p, POOL, a, b)
                }),
            );
            wrong.extend(self.whole_ranks_in_all(programs));
            wrong.extend(self.in_all_programs(programs));
            wrong.extend(wrong_between_plans(&self.plans, programs));
            wrong.extend(self.weights_for_good(programs));
        }
        println!(
            "  NUMBERS {} arguments of the launches of programs are no pointers",
            self.no_pointers(programs)
        );
        let each = side_by_side(CONTRACT_FAULTS, |(fault, name)| {
            match ranks || !fault.of_ranks {
                true => self.planted_in_contracts(programs, ranks, *fault, name),
                false => vec![],
            }
        });
        wrong.extend(each.into_iter().flatten());
        wrong.extend(self.in_an_allocation_that_is_not_there(programs, ranks));
        wrong
    }

    /// Faults that all programs have alike, so that no two of them say different things of one
    /// array.
    fn in_all_programs(&self, programs: &[ProgramWire]) -> Vec<String> {
        let asked = side_by_side(IN_ALL, |(on, name, words)| {
            let mut all = programs.to_vec();
            let had = all.iter_mut().map(on).filter(|had| *had).count();
            let said = self.ask(&all, true);
            // The backend asks this of each program by itself as it opens, whatever the others say.
            let alone: Vec<String> = all.iter().filter_map(program_refusal).collect();
            println!(
                "  IN ALL {name}: {had} of {} programs have it; {said:?}; {} refused by itself: {:?}",
                programs.len(),
                alone.len(),
                alone.first()
            );
            let own = said.as_ref().is_err_and(|c| words.contains(&&c.1[..]));
            let right = if *name == TABLE_OF_FLOATS
                && !programs.iter().any(|p| self.gives_a_row_of_a_table(p))
            {
                // Rows of a table that go into sums and products alone may be floats.
                said.is_ok()
            } else {
                own && (*name != POOL_OF_FLOATS || each_pool_refused(&all, &alone))
            };
            if had == 0 {
                if let Some(why) = self.why_none(name, programs, false) {
                    println!("  NONE {name}: {why}");
                    return None;
                }
            }
            (had == 0 || !right).then(|| {
                format!(
                    "IN ALL {name}, {had} programs, has to be one of {words:?}: {said:?}, by itself {alone:?}"
                )
            })
        });
        asked.into_iter().flatten().collect()
    }

    /// Which weights each program takes. A weight has 16-bit numbers, and no program gives any of
    /// these buffers.
    fn weights(&self, programs: &[ProgramWire]) -> Vec<WeightTaken> {
        let mut under: BTreeMap<(usize, usize), BTreeSet<(usize, u64)>> = BTreeMap::new();
        let mut given = BTreeSet::new();
        for (q, plan) in self.plans.plans.iter().enumerate() {
            for unit in &plan.units {
                let c = &self.plans.contracts[unit.contract.0 as usize];
                for l in c.events.iter().flat_map(|e| &e.launches) {
                    let runs = |p: &ProgramWire| p.text_sha256[..] == l.digest[..];
                    let Some(at) = programs.iter().position(runs) else {
                        continue;
                    };
                    let buffer = |slot: u32| match &l.args[slot as usize] {
                        ArgData::Ptr { buffer, .. } => (q, buffer.0),
                        _ => panic!("slot {slot} is no pointer"),
                    };
                    for (t, takes) in programs[at].takes.iter().enumerate() {
                        under.entry((at, t)).or_default().insert(buffer(takes.slot));
                    }
                    for gives in &programs[at].gives {
                        given.insert(buffer(match gives.into {
                            ProgramResultWire::Fresh(slot) => slot,
                            ProgramResultWire::InPlace(t) => programs[at].takes[t as usize].slot,
                        }));
                    }
                }
            }
        }
        let mut all = vec![];
        for ((at, t), buffers) in under {
            let takes = &programs[at].takes[t];
            let numbers = matches!(takes.array.element, ElementWire::Bf16 | ElementWire::U16);
            if numbers && !takes.donated && buffers.is_disjoint(&given) {
                all.push((at, t, buffers));
            }
        }
        all
    }

    /// **A weight that programs take for good and give back**, as whole numbers, in every program
    /// that names it, though the contract only reads it: one weight of each program, and then all
    /// weights at once. The programs agree with one another, and each one by itself is right to the
    /// backend, so only the contract tells.
    fn weights_for_good(&self, programs: &[ProgramWire]) -> Vec<String> {
        let weights = self.weights(programs);
        let mut cases = vec![];
        for at in 0..programs.len() {
            let Some(first) = weights.iter().position(|w| w.0 == at) else {
                println!("  FOR GOOD program {at} takes no weight");
                continue;
            };
            // Whoever names one of its buffers has it too.
            let (mut has, mut buffers) = (BTreeSet::from([first]), weights[first].2.clone());
            while let Some(more) = (0..weights.len())
                .find(|n| !has.contains(n) && !weights[*n].2.is_disjoint(&buffers))
            {
                has.insert(more);
                buffers.extend(&weights[more].2);
            }
            cases.push((format!("one weight of program {at}"), has));
        }
        cases.push(("every weight".into(), (0..weights.len()).collect()));
        let asked = side_by_side(&cases, |(name, has): &(String, BTreeSet<usize>)| {
            let mut all = programs.to_vec();
            for n in has {
                let (at, t, _) = &weights[*n];
                let takes = &mut all[*at].takes[*t];
                takes.donated = true;
                takes.array.element = ElementWire::U16;
                let array = takes.array.clone();
                all[*at].gives.push(ProgramGivesWire {
                    array,
                    into: ProgramResultWire::InPlace(*t as u32),
                });
            }
            let alone: Vec<String> = all.iter().filter_map(program_refusal).collect();
            let said = self.ask(&all, true);
            let changed: BTreeSet<usize> = has.iter().map(|n| weights[*n].0).collect();
            let under: BTreeSet<_> = has.iter().flat_map(|n| &weights[*n].2).collect();
            println!(
                "  FOR GOOD {name}: {} arguments of {} programs, {} buffers; {said:?}, by itself {alone:?}",
                BTreeSet::len(has),
                changed.len(),
                BTreeSet::len(&under)
            );
            let own = said.is_err_and(|c| c.1 == "TakenUnwritten");
            (!own || !alone.is_empty()).then(|| {
                format!(
                    "{WEIGHT_FOR_GOOD}, {name}: the start has to refuse it by the contract, and no program by itself"
                )
            })
        });
        let mut wrong: Vec<String> = asked.into_iter().flatten().collect();
        if cases.len() < 2 {
            wrong.push(format!("{WEIGHT_FOR_GOOD}: no program takes a weight"));
        }
        wrong
    }

    /// How many arguments of the launches of `programs` are a number or an empty place. With none,
    /// no launch can leave out one of two equal numbers.
    fn no_pointers(&self, programs: &[ProgramWire]) -> usize {
        let events = self.plans.contracts.iter().flat_map(|c| &c.events);
        let all = events.flat_map(|e| &e.launches);
        let runs = |digest: &[u8]| programs.iter().any(|p| p.text_sha256[..] == *digest);
        let args = all.filter(|l| runs(&l.digest)).flat_map(|l| &l.args);
        args.filter(|a| !matches!(a, ArgData::Ptr { .. })).count()
    }

    /// Asks of `fault` in each contract that can have it and whose launch runs a program: of a
    /// merged plan in those of merged units alone.
    fn planted_in_contracts(
        &self,
        programs: &[ProgramWire],
        ranks: bool,
        fault: ContractFault,
        name: &str,
    ) -> Vec<String> {
        let mut wrong = vec![];
        let mut plans = self.plans.clone();
        let (mut had, mut refused) = (0, 0);
        let mut words: BTreeMap<String, usize> = BTreeMap::new();
        // Equal contracts have equal answers, but for the numbers of their buffers: a few of each
        // program are enough.
        let mut asked: BTreeMap<[u8; 32], usize> = BTreeMap::new();
        for at in 0..self.plans.contracts.len() {
            let right = &self.plans.contracts[at];
            let launches = || right.events.iter().flat_map(|e| &e.launches);
            let its = |p: &&ProgramWire| launches().any(|l| l.digest[..] == p.text_sha256[..]);
            let Some(p) = programs.iter().find(its) else {
                continue;
            };
            if !self.merged.is_empty() && !self.merged.contains(&p.text_sha256) {
                continue;
            }
            let many = asked.entry(p.text_sha256).or_default();
            let mut bad = right.clone();
            if *many == 2 || !(fault.on)(&mut bad, p, &self.plans) {
                continue;
            }
            *many += 1;
            had += 1;
            plans.contracts[at] = bad;
            let said = said_of(&plans, programs, ranks);
            plans.contracts[at].clone_from(right);
            let word = said.map_or_else(|c| c.1, |_| "takes it".into());
            if fault.words.contains(&word.as_str()) {
                refused += 1;
            } else {
                wrong.push(format!("{name}, contract {at}: {word}"));
            }
            *words.entry(word).or_default() += 1;
        }
        let having = asked.values().filter(|n| **n > 0).count();
        let (all, kind) = match self.merged.len() {
            0 => (programs.len(), "programs"),
            n => (n, "merged programs"),
        };
        println!("  FAULT {name}: {having} of {all} {kind} can have it, {had} contracts asked, {refused} refused: {words:?}");
        // Of a form whose tokens come back in place no new result is one kind of array with an
        // argument that is only read: before it the token was, with the positions.
        let in_place = || programs.iter().any(|p| p.takes.iter().any(has_kept_tokens));
        if had == 0 && name == OVER_AN_ARGUMENT && in_place() {
            println!("  NONE {name}: new results that are one kind of array with an argument that is only read: 0 of {all} {kind}");
            return wrong;
        }
        if had == 0 || refused != had {
            wrong.push(format!("{name}: {refused} refused of {had}"));
        }
        wrong
    }

    /// The contract of the first launch that runs `p`.
    fn contract_of(&self, p: &ProgramWire) -> Option<&ContractData> {
        let runs = |c: &&ContractData| {
            let mut launches = c.events.iter().flat_map(|e| &e.launches);
            launches.any(|l| l.digest[..] == p.text_sha256[..])
        };
        self.plans.contracts.iter().find(runs)
    }

    /// Whether `p` is a program that the fault `name` is about: by its contract, where its data
    /// alone does not tell.
    fn is_about(&self, name: &str, p: &ProgramWire) -> bool {
        let Some(c) = self.contract_of(p) else {
            return false;
        };
        match name {
            RANKS_WITH_JOIN => join_of(c, &self.plans).is_some(),
            RANKS_WITHOUT_JOIN => join_of(c, &self.plans).is_none(),
            RESULTS_EXCHANGED => makes_a_result_on_one_chip(c, p),
            _ => true,
        }
    }

    /// Whether a result of the program is a row of a table, or a slice of one, as the table has it.
    fn gives_a_row_of_a_table(&self, p: &ProgramWire) -> bool {
        self.contract_of(p).is_some_and(|c| {
            c.outputs
                .iter()
                .any(|o| self.is_a_row_of_a_table(c, &o.source))
        })
    }

    /// Whether a value of the contract is a row that was looked up, or a slice of one.
    fn is_a_row_of_a_table(&self, c: &ContractData, of: &OperandData) -> bool {
        let OperandData::Body(b) = of else {
            return false;
        };
        let node = &c.body[*b as usize];
        match &self.plans.policy.ops[node.op as usize].id[..] {
            LOOKUP => true,
            SLICE => node.args.iter().any(|a| self.is_a_row_of_a_table(c, a)),
            _ => false,
        }
    }

    /// Takes the first array of 16-bit whole numbers that the contract copies into an output as
    /// numbers of the format `element`.
    fn copied_port_as(&self, p: &mut ProgramWire, element: ElementWire) -> bool {
        let Some(c) = self.contract_of(p) else {
            return false;
        };
        let args = &c.events[0].launches[0].args;
        for (n, o) in c.outputs.iter().enumerate() {
            let OperandData::Input(at) = o.source else {
                continue;
            };
            let cells: &[CellData] = &c.inputs[at as usize].view.cells;
            for t in &mut p.takes {
                let ArgData::Ptr { buffer, .. } = &args[t.slot as usize] else {
                    continue;
                };
                if !t.donated
                    && t.array.element == ElementWire::U16
                    && cells.iter().any(|cell| cell.buffer == *buffer)
                {
                    println!("  COPIED by program {:02x}{:02x}{:02x}{:02x}: output {n} of {} is its argument in slot {}, {:?}, as it was", p.text_sha256[0], p.text_sha256[1], p.text_sha256[2], p.text_sha256[3], c.outputs.len(), t.slot, t.array.shape);
                    t.array.element = element;
                    return true;
                }
            }
        }
        false
    }

    /// Takes a table of signed words as unsigned ones, or the other way about: an array of which
    /// the contract reads words that say where numbers lie, and no number.
    fn table_word_as_another(&self, p: &mut ProgramWire) -> bool {
        let Some(c) = self.contract_of(p) else {
            return false;
        };
        let e = &c.events[0];
        let words: BTreeSet<u64> = e
            .reads
            .iter()
            .flat_map(words_of)
            .map(|w| w.buffer.0)
            .collect();
        let numbers = c.inputs.iter().flat_map(|i| &i.view.cells);
        let numbers: BTreeSet<u64> = numbers.map(|cell| cell.buffer.0).collect();
        for t in &mut p.takes {
            let ArgData::Ptr { buffer, .. } = &e.launches[0].args[t.slot as usize] else {
                continue;
            };
            if !words.contains(&buffer.0) || numbers.contains(&buffer.0) {
                continue;
            }
            t.array.element = match t.array.element {
                ElementWire::I32 => ElementWire::U32,
                ElementWire::U32 => ElementWire::I32,
                _ => continue,
            };
            return true;
        }
        false
    }

    /// **A plan whose buffer lies in an allocation that its frame has not**, asked once a plan: the
    /// first buffer that a launch of a program points to.
    fn in_an_allocation_that_is_not_there(
        &self,
        programs: &[ProgramWire],
        ranks: bool,
    ) -> Vec<String> {
        let (mut asked, mut wrong) = (0, vec![]);
        for (q, p) in self.plans.plans.iter().enumerate() {
            let contracts = p
                .units
                .iter()
                .map(|u| &self.plans.contracts[u.contract.0 as usize]);
            let launches = contracts.flat_map(|c| &c.events).flat_map(|e| &e.launches);
            let mut of_programs =
                launches.filter(|l| programs.iter().any(|w| w.text_sha256[..] == l.digest[..]));
            let first = of_programs.find_map(|l| {
                l.args.iter().find_map(|a| match a {
                    ArgData::Ptr { buffer, .. } => Some(buffer.0 as usize),
                    _ => None,
                })
            });
            let Some(b) = first else { continue };
            let mut plans = self.plans.clone();
            plans.plans[q].frame.buffers[b].alloc = p.frame.allocs.len() as u64;
            asked += 1;
            let said = said_of(&plans, programs, ranks);
            if said.as_ref().err().is_none_or(|c| c.1 != NO_PLACE) {
                wrong.push(format!("{NOT_THERE}, plan {q}: {said:?}"));
            }
        }
        println!(
            "  FAULT {NOT_THERE}: {} refused of {asked} plans",
            asked - wrong.len()
        );
        if asked == 0 {
            wrong.push(format!("{NOT_THERE}: asked of no plan"));
        }
        wrong
    }

    /// How many outputs of the contracts whose launches run a program copy a port as it is, and of
    /// how many. `merged`: of merged units alone.
    fn copied_ports(&self, merged: bool) -> (usize, usize) {
        let mut all = (0, 0);
        for c in &self.plans.contracts {
            let mut launches = c.events.iter().flat_map(|e| &e.launches);
            let is = |digest: &[u8]| {
                self.programs.contains_key(digest) && (!merged || self.merged.contains(digest))
            };
            if launches.any(|l| is(&l.digest)) {
                let copies = |o: &&OutputData| matches!(o.source, OperandData::Input(_));
                all.0 += c.outputs.iter().filter(copies).count();
                all.1 += c.outputs.len();
            }
        }
        all
    }

    /// Why no program can have the fault `name`, or with `merged` no merged one, with a count; none
    /// where the test has to plant it.
    fn why_none(&self, name: &str, programs: &[ProgramWire], merged: bool) -> Option<String> {
        let (copies, all) = self.copied_ports(merged);
        let of = if merged { " of merged units" } else { "" };
        match name {
            FLOATS_COPIED | HALF_FLOATS_COPIED if copies == 0 => {
                Some(format!("outputs{of} that copy a port: 0 of {all}"))
            }
            STATES | STATES_EXCHANGED
                if !programs
                    .iter()
                    .any(|p| p.takes.iter().any(|t| is_kept(t, STATE))) =>
            {
                Some(format!(
                    "programs that keep a state: 0 of {}",
                    programs.len()
                ))
            }
            RANKS_WITHOUT_JOIN if !programs.iter().any(|p| self.is_about(name, p)) => {
                Some(format!("programs without a join: 0 of {}", programs.len()))
            }
            RESULTS_EXCHANGED if !programs.iter().any(|p| self.is_about(name, p)) => Some(format!(
                "programs with a new result that one chip alone makes: 0 of {}",
                programs.len()
            )),
            ON_ONE_CHIP if programs.iter().all(|p| p.mesh == 1) => Some(format!(
                "programs for more than one chip: 0 of {}",
                programs.len()
            )),
            _ => None,
        }
    }

    /// Whether `now` says something else than `was` of new results alone, and no other launch of a
    /// plan names one of them. Then there is nobody to agree with, and its bytes are as many.
    fn nobody_else_names(&self, was: &ProgramWire, now: &ProgramWire) -> bool {
        // An argument was made by somebody, if only for another plan, and what comes back in place
        // was there before.
        if was
            .takes
            .iter()
            .zip(&now.takes)
            .any(|(a, b)| a.array != b.array)
        {
            return false;
        }
        let mut slots = BTreeSet::new();
        for (a, b) in was.gives.iter().zip(&now.gives) {
            if a.array != b.array {
                let ProgramResultWire::Fresh(slot) = b.into else {
                    return false;
                };
                slots.insert(slot);
            }
        }
        !self.another_names(was, &slots)
    }

    /// Whether another launch of a plan names an array that a launch of `was` has in one of
    /// `slots`.
    fn another_names(&self, was: &ProgramWire, slots: &BTreeSet<u32>) -> bool {
        for plan in &self.plans.plans {
            let launch = |u: usize| {
                let c = &self.plans.contracts[plan.units[u].contract.0 as usize];
                let l = c.events.first()?.launches.first()?;
                self.programs.contains_key(&l.digest[..]).then_some(l)
            };
            let all: Vec<_> = (0..plan.units.len()).filter_map(launch).collect();
            for (u, own) in all.iter().enumerate() {
                if own.digest[..] != was.text_sha256[..] {
                    continue;
                }
                for slot in slots {
                    let ArgData::Ptr { buffer, .. } = &own.args[*slot as usize] else {
                        continue;
                    };
                    let names =
                        |a: &ArgData| matches!(a, ArgData::Ptr { buffer: b, .. } if b == buffer);
                    let mut others = all.iter().enumerate().filter(|(v, _)| *v != u);
                    if others.any(|(_, l)| l.args.iter().any(names)) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Asks of `fault` in each program that can have it, and holds the answer to its words.
    fn planted(
        &self,
        programs: &[ProgramWire],
        ranks: bool,
        fault: Fault,
        name: &str,
    ) -> Vec<String> {
        let mut wrong = vec![];
        let (mut had, mut in_merged, mut no_fault, mut as_said) = (0, 0, 0, 0);
        let mut words: BTreeMap<String, usize> = BTreeMap::new();
        for at in 0..programs.len() {
            if !self.is_about(name, &programs[at]) {
                continue;
            }
            let mut all = programs.to_vec();
            let made = match fault.on {
                Make::Data(on) => on(&mut all[at]),
                Make::CopiedPort(as_) => self.copied_port_as(&mut all[at], as_),
                Make::TableWord => self.table_word_as_another(&mut all[at]),
            };
            if !made {
                continue;
            }
            if name == OTHER_PLACE {
                let pairs = programs[at].takes.iter().zip(&all[at].takes);
                let changed = pairs.filter(|(a, b)| a.array != b.array);
                let slots: BTreeSet<u32> = changed.map(|(_, b)| b.slot).collect();
                if !self.another_names(&programs[at], &slots) {
                    println!("  NOT PLANTED {name}, program {at} of {}: no other launch of its plan names the argument, and across two plans only what is kept is asked", programs.len());
                    continue;
                }
            }
            had += 1;
            in_merged += usize::from(self.merged.contains(&programs[at].text_sha256));
            let said = self.ask(&all, ranks);
            let word = said.as_ref().map_or_else(|c| c.1.as_str(), |_| "takes it");
            *words.entry(word.to_string()).or_default() += 1;
            // A table whose rows go into sums and products alone may be of floats; one that another
            // program names too, of its own plan or of the other, has two elements then.
            if name == TABLE_OF_FLOATS && !self.gives_a_row_of_a_table(&programs[at]) {
                if said.is_ok() || matches!(word, "OtherArray" | "OtherPlan") {
                    no_fault += 1;
                    println!("  NO FAULT {name}, program {at} of {}: no result is a row of a table; {word}", programs.len());
                } else {
                    wrong.push(format!(
                        "{name}, program {at}: no result is a row of a table, and yet {word}"
                    ));
                }
                continue;
            }
            if fault.words.contains(&word) {
                as_said += 1;
            } else if BETWEEN.contains(&name)
                && said.is_ok()
                && self.nobody_else_names(&programs[at], &all[at])
            {
                no_fault += 1;
                let shapes: Vec<_> = programs[at].gives.iter().map(|g| &g.array.shape).collect();
                println!("  NO FAULT {name}, program {at} of {}: no other launch of a plan names the array, so there is nobody to agree with; its bytes are as many; results {:?}", programs.len(), shapes.first());
            } else {
                wrong.push(format!(
                    "{name}, program {at} of {}, has to be one of {:?}: {said:?}",
                    programs.len(),
                    fault.words
                ));
            }
            if name == POOL_OF_FLOATS {
                let alone = program_refusal(&all[at]).unwrap_or_default();
                if !alone.contains(POOL_REFUSED) {
                    wrong.push(format!("{name}, program {at}, by itself: {alone:?}"));
                }
            }
        }
        println!("  FAULT {name}: {as_said} refused of {had} programs, {in_merged} of them merged, {no_fault} no fault: {words:?}");
        if had == 0 || (!self.merged.is_empty() && in_merged == 0) {
            match self.why_none(name, programs, had > 0) {
                Some(why) => println!("  NONE {name}: {why}"),
                None => wrong.push(format!(
                    "{name}: planted in {had} programs, {in_merged} of them merged, and no reason why"
                )),
            }
        }
        wrong
    }

    /// Any two chips in each other's place, with all that lies on them, in every program alike: 28
    /// pairs. No two programs disagree, and each rank finds its own weights, pools and rows on one
    /// chip. The joins' order of the parts tells. In a pair with chip 0 another thing may tell
    /// first: a result that chip 0 alone makes lies on the other chip then.
    fn whole_ranks_in_all(&self, programs: &[ProgramWire]) -> Vec<String> {
        let mut wrong = vec![];
        let pairs = (0..8).flat_map(|a| (a + 1..8).map(move |b| (a, b)));
        for (a, b) in pairs.clone() {
            let mut all = programs.to_vec();
            let had = all
                .iter_mut()
                .map(|p| exchange_all_of(p, a, b))
                .filter(|had| *had)
                .count();
            let said = self.ask(&all, true);
            let refused = matches!(&said, Err((_, c))
                if c == "SeveralChips" || a == 0 && c == "OtherChip");
            if had == 0 || !refused {
                wrong.push(format!(
                    "ranks {a} and {b} exchanged in {had} programs alike: {said:?}"
                ));
            }
        }
        let asked = pairs.count();
        println!(
            "  FAULT any two whole ranks exchanged in all programs alike: {} refused of {asked}",
            asked - wrong.len()
        );
        wrong
    }

    /// What any two ranks have, exchanged in one program: 28 pairs, in each program that has it of
    /// each rank.
    fn every_pair_of_ranks(
        &self,
        programs: &[ProgramWire],
        what: &str,
        exchange: fn(&mut ProgramWire, u32, u32) -> bool,
    ) -> Vec<String> {
        let of = |at: usize| (0..8).flat_map(move |a| (a + 1..8).map(move |b| (at, a, b)));
        let pairs: Vec<(usize, u32, u32)> = (0..programs.len()).flat_map(of).collect();
        // Each case asks the whole plan, and no case needs another. None: the program has nothing
        // of the two.
        let said = side_by_side(&pairs, |(at, a, b)| {
            let mut all = programs.to_vec();
            let said = exchange(&mut all[*at], *a, *b).then(|| self.ask(&all, true))?;
            let refused = matches!(&said, Err((_, c)) if c == "SeveralChips" || c == "OtherChip");
            Some((!refused).then(|| format!("{what} of ranks {a} and {b}, program {at}: {said:?}")))
        });
        let cases: Vec<Option<String>> = said.into_iter().flatten().collect();
        let mut wrong: Vec<String> = cases.iter().flatten().cloned().collect();
        let (asked, refused) = (cases.len(), cases.len() - wrong.len());
        println!("  FAULT the {what} of any two ranks exchanged: {refused} refused of {asked}");
        if refused == 0 && self.why_none(what, programs, false).is_none() {
            wrong.push("no pair of ranks was asked".into());
        }
        wrong
    }
}

/// What the start says of the plans `d`: every program fits its launch, and with a rank for each
/// chip also that no program cuts a value itself and none hands on floats.
fn said_of(d: &DeploymentData, programs: &[ProgramWire], ranks: bool) -> Said {
    let all: Vec<&ProgramWire> = programs.iter().collect();
    let at = |e: plans::ProgramMisfitAt| (Some((e.plan, e.unit)), format!("{:?}", e.why));
    let units = plans::check_plans(d, &all).map_err(at)?;
    if ranks && plans::is_cut_inside(&all) {
        return Err((None, "cut inside".into()));
    }
    if ranks {
        plans::check_moves(d, &all).map_err(at)?;
    }
    Ok(units)
}

/// How many launches the start holds; or its word, and the unit where it has one.
type Said = Result<usize, (Option<(usize, usize)>, String)>;

const F16_WEIGHT: &str = "a weight taken as F16 where the contract says coral/bf16";
const WEIGHT_FOR_GOOD: &str = "a weight that is taken for good and given back";
const OTHER_SHAPE: &str = "a new result in another shape of as many bytes";
const OTHER_PLACE: &str = "an array that lies otherwise than it was given";
const FEWER_PAGES: &str = "pools of 1,536 pages where the plan has 2,048";
const RANKS_WITH_JOIN: &str = "two whole ranks exchanged in a program with a join";
const RANKS_WITHOUT_JOIN: &str = "two whole ranks exchanged in a program without a join";
const SLOTS_EXCHANGED: &str = "two slots exchanged";
const POOL_OF_FLOATS: &str = "a pool of floats that comes back in place";
/// The operator that gives a row of a table as it stands there.
const LOOKUP: &str = "coral/lookup";
/// The one that gives a part of a row, as the angles' program does with the cosines and the sines,
/// which lie in one row.
const SLICE: &str = "coral/repeat-slice";
const TABLE_OF_FLOATS: &str = "a looked-up table as floats";

/// The faults that lie between two programs.
const BETWEEN: [&str; 3] = [OTHER_SHAPE, OTHER_PLACE, RANKS_WITHOUT_JOIN];

/// What `program_refusal` says of a pool of floats.
const POOL_REFUSED: &str = "comes back in place as Bf16";

/// Whether each program that gives a pool or a store back in place is refused by itself
/// (`program_refusal`), `alone` being those refusals.
fn each_pool_refused(all: &[ProgramWire], alone: &[String]) -> bool {
    // The picks of a step come back in place too, and are whole numbers in any case.
    let whole = |e| matches!(e, ElementWire::I32 | ElementWire::I64);
    let keeps = |p: &&ProgramWire| {
        let mut gives = p.gives.iter();
        gives.any(|g| matches!(g.into, ProgramResultWire::InPlace(_)) && !whole(g.array.element))
    };
    let keep = all.iter().filter(keeps).count();
    keep > 0 && alone.len() == keep && alone.iter().all(|a| a.contains(POOL_REFUSED))
}

/// A fault made in every program that can have it, its name, and the words that the start may have
/// for it.
type InAll = (
    fn(&mut ProgramWire) -> bool,
    &'static str,
    &'static [&'static str],
);

/// What no comparison of two programs can see.
const IN_ALL: &[InAll] = &[
    (pools_of_floats, POOL_OF_FLOATS, &["InPlace"]),
    (table_of_floats, TABLE_OF_FLOATS, &["FloatsMoved"]),
    (weight_as_half_floats, F16_WEIGHT, &["OtherFormat"]),
    (exchange_all, RANKS_WITH_JOIN, &["SeveralChips"]),
    // Every program says the same wrong thing of the store, so that no two of them disagree: the
    // contract alone tells.
    (
        |p| exchange_kept_of(p, STATE, 2, 3),
        STATES_EXCHANGED,
        &["SeveralChips"],
    ),
    (
        |p| exchange_kept_of(p, POOL, 2, 3),
        POOLS_EXCHANGED,
        &["SeveralChips", "OtherChip"],
    ),
    (fewer_pages, FEWER_PAGES, &["ReadNotTaken", "WriteNotGiven"]),
];

/// The first node of the body that is a sum or a row of eight parts.
fn join_of(c: &ContractData, d: &DeploymentData) -> Option<usize> {
    c.body.iter().position(|n| {
        let op = d.policy.ops[n.op as usize].id.as_str();
        let parts = n.args.iter().all(|a| matches!(a, OperandData::Body(_)));
        n.args.len() == 8 && parts && matches!(op, "coral/add" | "coral/concat")
    })
}

/// Whether the plans have a rank for each chip: an array of theirs lies on one chip.
fn over_ranks(programs: &[ProgramWire]) -> bool {
    for p in programs {
        for t in &p.takes {
            if matches!(t.array.place, ProgramPlaceWire::OnChip(_)) {
                return true;
            }
        }
    }
    false
}

/// How a fault is made.
#[derive(Clone, Copy)]
enum Make {
    /// The program's data tell where.
    Data(fn(&mut ProgramWire) -> bool),
    /// An array of whole numbers that the contract hands on as it is, taken as numbers of this
    /// format.
    CopiedPort(ElementWire),
    /// A table whose words the contract reads, taken as words of the other kind of the same width.
    TableWord,
}

/// A change of a program's data that a start has to see, and what it has to say.
#[derive(Clone, Copy)]
struct Fault {
    /// Makes it, if the program can have it.
    on: Make,
    /// The words that the start may have for it.
    words: &'static [&'static str],
}

/// The words for a program whose arrays are not those of its contract.
const ANY: &[&str] = &[
    "ReadNotTaken",
    "WriteNotGiven",
    "NewNotWritten",
    "NoPlace",
    "Slots",
];

/// Those of a plan without ranks.
const FAULTS: &[(Fault, &str)] = &[
    (
        Fault {
            on: Make::TableWord,
            words: &["OtherWords"],
        },
        TABLE_WORD,
    ),
    (
        Fault {
            on: Make::Data(weight_as_half_floats),
            words: &["OtherFormat"],
        },
        F16_WEIGHT,
    ),
    (
        Fault {
            on: Make::Data(exchange),
            words: &[
                "ReadNotTaken",
                "NoPlace",
                "Slots",
                "OtherFormat",
                "OtherArray",
                "OtherWords",
                "OverArgument",
            ],
        },
        SLOTS_EXCHANGED,
    ),
    (
        Fault {
            on: Make::Data(shorten),
            words: &["ReadNotTaken"],
        },
        "an argument short by one element",
    ),
    (
        Fault {
            on: Make::Data(over_another),
            words: &["ReadNotTaken", "WriteNotGiven", "NewNotWritten", "NoPlace"],
        },
        "a new result over a buffer that is read",
    ),
    (
        Fault {
            on: Make::Data(new_as_in_place),
            words: &["Slots", "InPlace"],
        },
        "a new result named in place",
    ),
    (
        Fault {
            on: Make::Data(lie_otherwise),
            words: &["OtherArray", "SeveralChips", "OtherChip"],
        },
        OTHER_PLACE,
    ),
    (
        Fault {
            on: Make::Data(one_on_a_chip),
            words: &["SeveralChips", "OtherChip", "OtherArray"],
        },
        ON_ONE_CHIP,
    ),
    (
        Fault {
            on: Make::Data(leave_out_the_last),
            words: &["Slots", "ReadNotTaken"],
        },
        "a read that the data does not name",
    ),
    (
        Fault {
            on: Make::CopiedPort(ElementWire::Bf16),
            words: &["FloatsCopied"],
        },
        FLOATS_COPIED,
    ),
    (
        Fault {
            on: Make::Data(one_row_less),
            words: ANY,
        },
        "a new result with one row less than its contract",
    ),
    (
        Fault {
            on: Make::Data(another_shape),
            words: &["OtherArray"],
        },
        OTHER_SHAPE,
    ),
    (
        Fault {
            on: Make::Data(exchange_lists),
            words: ANY,
        },
        "the two lists of an attention exchanged",
    ),
];

/// Those of a plan with a rank for each chip.
const RANK_FAULTS: &[(Fault, &str)] = &[
    (
        Fault {
            on: Make::TableWord,
            words: &["OtherWords"],
        },
        TABLE_WORD,
    ),
    (
        Fault {
            on: Make::Data(table_of_floats),
            words: &["FloatsCopied", "FloatsMoved", "OtherPlan"],
        },
        TABLE_OF_FLOATS,
    ),
    (
        Fault {
            on: Make::Data(another_shape),
            words: &["OtherArray"],
        },
        OTHER_SHAPE,
    ),
    (
        Fault {
            on: Make::Data(exchange_all),
            words: &["OtherArray"],
        },
        RANKS_WITHOUT_JOIN,
    ),
    (
        Fault {
            on: Make::Data(weight_as_half_floats),
            words: &["OtherFormat"],
        },
        F16_WEIGHT,
    ),
    (
        Fault {
            on: Make::Data(exchange_weights),
            words: &["SeveralChips", "OtherChip"],
        },
        "two ranks' weights exchanged",
    ),
    (
        Fault {
            on: Make::Data(|p| exchange_kept_of(p, POOL, 2, 3)),
            // Of a program that only stores into the pool the rows lie on the old chip and the pool
            // on another.
            words: &["SeveralChips", "OtherChip"],
        },
        POOLS_EXCHANGED,
    ),
    (
        Fault {
            on: Make::Data(fewer_pages),
            words: &["ReadNotTaken", "WriteNotGiven"],
        },
        FEWER_PAGES,
    ),
    // The launch names the text of the right program, and the start has another text.
    (
        Fault {
            on: Make::Data(|p| {
                p.text_sha256[0] ^= 1;
                true
            }),
            words: &["NoProgram"],
        },
        "a program of another text than the launch names",
    ),
    (
        Fault {
            on: Make::Data(|p| exchange_kept_of(p, STATE, 2, 3)),
            words: &["SeveralChips", "OtherChip"],
        },
        STATES_EXCHANGED,
    ),
    (
        Fault {
            on: Make::Data(exchange_all),
            words: &["SeveralChips"],
        },
        RANKS_WITH_JOIN,
    ),
    (
        Fault {
            on: Make::Data(exchange_results),
            words: &["OtherChip"],
        },
        RESULTS_EXCHANGED,
    ),
    (
        Fault {
            on: Make::Data(cut_one),
            words: &["cut inside", "SeveralChips", "OtherChip", "OtherArray"],
        },
        "a cut array",
    ),
    (
        Fault {
            on: Make::Data(give_to_all),
            words: &["cut inside", "OtherChip", "SeveralChips", "OtherArray"],
        },
        "a result that is whole on all chips",
    ),
    (
        Fault {
            on: Make::CopiedPort(ElementWire::Bf16),
            words: &["FloatsCopied"],
        },
        FLOATS_COPIED,
    ),
    (
        Fault {
            on: Make::Data(shorten),
            words: &["ReadNotTaken"],
        },
        "an argument short by one element",
    ),
    (
        Fault {
            on: Make::Data(over_another),
            words: &["ReadNotTaken", "WriteNotGiven", "NewNotWritten", "NoPlace"],
        },
        "a new result over a buffer that is read",
    ),
    (
        Fault {
            on: Make::Data(leave_out_the_last),
            words: &["Slots", "ReadNotTaken"],
        },
        "a read that the data does not name",
    ),
    (
        Fault {
            on: Make::Data(lay_one_weight_elsewhere),
            words: &["SeveralChips", "OtherChip"],
        },
        "one rank's weight on another chip",
    ),
    (
        Fault {
            on: Make::Data(name_a_slot_twice),
            words: &["Slots"],
        },
        "a slot named twice",
    ),
    (
        Fault {
            on: Make::CopiedPort(ElementWire::F16),
            words: &["FloatsCopied"],
        },
        HALF_FLOATS_COPIED,
    ),
    (
        Fault {
            on: Make::Data(keep_floats_in_place),
            words: &["InPlace"],
        },
        POOL_OF_FLOATS,
    ),
];

const STATES: &str = "states";
/// How many states a store of a recurrent layer has, by which an array is known for one. No plan
/// of this tree has such a store on these chips.
const STATES_OF_A_STORE: usize = 512;
const POOLS_EXCHANGED: &str = "two ranks' pools exchanged";
const STATES_EXCHANGED: &str = "two ranks' states exchanged";
const RESULTS_EXCHANGED: &str = "the results of two ranks exchanged";
const OVER_AN_ARGUMENT: &str = "a result over an argument, by the contract too";
const ON_ONE_CHIP: &str = "an array on one chip in a plan without ranks";
const FLOATS_COPIED: &str = "16-bit floats handed on by a copy";
const HALF_FLOATS_COPIED: &str = "half floats handed on by a copy";
const TABLE_WORD: &str = "a table's words taken as another kind of the same width";
const NOT_THERE: &str = "a buffer in an allocation that the plan has not";
const NO_PLACE: &str = "NoPlace";

/// The words of memory that say where the numbers of `v` lie and which of them are read.
fn words_of(v: &ViewData) -> impl Iterator<Item = &WordData> {
    let cells = v.cells.iter().chain(&v.write_units);
    let all = cells.map(|c| &c.offset).chain(&v.guards);
    all.flat_map(|a| a.words.iter().map(|w| &w.1))
}

/// A change of a contract or of its launch, with a program that is right for the one before.
#[derive(Clone, Copy)]
struct ContractFault {
    /// Makes it, if the contract can have it.
    on: fn(&mut ContractData, &ProgramWire, &DeploymentData) -> bool,
    /// It says something only of a plan with a rank for each chip.
    of_ranks: bool,
    /// The words that the start may have for it.
    words: &'static [&'static str],
}

/// What a value between two ranks does inside a program stands in no program's data, which list
/// arguments and results alone. So these two are planted in the contract's body, where the start
/// follows the chips. That the TEXT hands on each value as the body says is believed of the emitted
/// text.
const CONTRACT_FAULTS: &[(ContractFault, &str)] = &[
    (
        ContractFault {
            on: name_a_buffer_that_is_not_there,
            of_ranks: false,
            words: &[NO_PLACE],
        },
        "a pointer to a buffer that the plan has not",
    ),
    (
        ContractFault {
            on: launch_a_pointer_twice,
            of_ranks: false,
            words: &["Slots"],
        },
        "a pointer twice in the launch",
    ),
    (
        ContractFault {
            on: launch_without_a_pointer,
            of_ranks: false,
            words: &["Slots"],
        },
        "a pointer left out of the launch",
    ),
    (
        ContractFault {
            on: lay_two_results_in_one,
            of_ranks: false,
            words: &["OverResult"],
        },
        "two results in one buffer, by the contract too",
    ),
    (
        ContractFault {
            on: lay_a_result_over_an_argument,
            of_ranks: false,
            words: &["OverArgument", "OtherArray"],
        },
        OVER_AN_ARGUMENT,
    ),
    (
        ContractFault {
            on: read_no_more,
            of_ranks: false,
            words: &["TakenUnread"],
        },
        "an argument that the contract no longer reads",
    ),
    (
        ContractFault {
            on: exchange_parts,
            of_ranks: true,
            words: &["SeveralChips"],
        },
        "two parts of a join exchanged in the body",
    ),
    (
        ContractFault {
            on: give_to_the_next_rank,
            of_ranks: true,
            words: &["SeveralChips", "OtherChip"],
        },
        "a rank's value given to the next rank's part in the body",
    ),
];

/// The launch's first pointer goes to a buffer behind the last that any plan has.
fn name_a_buffer_that_is_not_there(
    c: &mut ContractData,
    _: &ProgramWire,
    d: &DeploymentData,
) -> bool {
    let most = d.plans.iter().map(|p| p.frame.buffers.len()).max();
    for a in &mut c.events[0].launches[0].args {
        if let ArgData::Ptr { buffer, .. } = a {
            *buffer = BufferIx(most.unwrap_or(0) as u64);
            return true;
        }
    }
    false
}

/// The launch names its first pointer once more, behind the others.
fn launch_a_pointer_twice(c: &mut ContractData, _: &ProgramWire, _: &DeploymentData) -> bool {
    let args = &mut c.events[0].launches[0].args;
    let pointer = |a: &&ArgData| matches!(a, ArgData::Ptr { .. });
    let Some(first) = args.iter().find(pointer).cloned() else {
        return false;
    };
    args.push(first);
    true
}

/// The buffer of the argument or new result in slot `slot` of the contract's launch.
fn buffer_in(c: &ContractData, slot: u32) -> Option<BufferIx> {
    match &c.events[0].launches[0].args[slot as usize] {
        ArgData::Ptr { buffer, .. } => Some(*buffer),
        _ => None,
    }
}

/// The buffers of the program's new results, with their arrays.
fn new_results<'a>(c: &ContractData, p: &'a ProgramWire) -> Vec<(BufferIx, &'a ProgramArrayWire)> {
    let mut all = vec![];
    for g in &p.gives {
        if let ProgramResultWire::Fresh(slot) = g.into {
            all.extend(buffer_in(c, slot).map(|b| (b, &g.array)));
        }
    }
    all
}

/// Two new results that are one kind of array lie in one buffer, by the launch and by all that the
/// contract says.
fn lay_two_results_in_one(c: &mut ContractData, p: &ProgramWire, _: &DeploymentData) -> bool {
    let all = new_results(c, p);
    for (i, (a, own)) in all.iter().enumerate() {
        for (b, other) in &all[i + 1..] {
            if a != b && own.shape == other.shape && own.element == other.element {
                let (a, b) = (*a, *b);
                *c = renamed(c, &|x| if x == b { a } else { x });
                return true;
            }
        }
    }
    false
}

/// A new result in the place of an argument that stays: one of its own form if the program has
/// one, else any that is as long. A step whose layers are one program gives rows and takes none.
///
/// It begins where the argument's buffer does. A block of tables is one buffer, so there the result
/// may lie before the argument and over the table of another unit, which is refused as such.
fn lay_a_result_over_an_argument(
    c: &mut ContractData,
    p: &ProgramWire,
    _: &DeploymentData,
) -> bool {
    let bytes = |a: &ProgramArrayWire| a.shape.iter().product::<u64>() * a.element.bytes();
    let alike =
        |a: &ProgramArrayWire, b: &ProgramArrayWire| a.shape == b.shape && a.element == b.element;
    let stays = || p.takes.iter().filter(|t| !t.donated);
    for (b, own) in new_results(c, p) {
        let like = stays().find(|t| alike(&t.array, own));
        let long = || stays().find(|t| bytes(&t.array) >= bytes(own));
        if let Some(a) = like.or_else(long).and_then(|t| buffer_in(c, t.slot)) {
            *c = renamed(c, &|x| if x == b { a } else { x });
            return true;
        }
    }
    false
}

/// The contract reads nothing of the last argument that it only reads by its cells: the launch
/// still names it, and every other byte still has its place.
fn read_no_more(c: &mut ContractData, p: &ProgramWire, _: &DeploymentData) -> bool {
    let of_word = |b: BufferIx, a: &AffineData| a.words.iter().any(|(_, w)| w.buffer == b);
    let event = &c.events[0];
    let by_cells_alone = |b: BufferIx| {
        let own = |v: &ViewData| v.cells.iter().any(|x| x.buffer == b);
        let by_word = |v: &ViewData| {
            let units = v.cells.iter().chain(&v.write_units);
            v.guards.iter().any(|g| of_word(b, g))
                || units.into_iter().any(|x| of_word(b, &x.offset))
        };
        let views = || event.reads.iter().chain(&event.writes);
        event.reads.iter().any(own)
            && !views().any(by_word)
            && !event
                .writes
                .iter()
                .any(|v| v.write_units.iter().any(|x| x.buffer == b))
    };
    let taken = p.takes.iter().rev().filter(|t| !t.donated);
    let Some(b) = taken
        .filter_map(|t| buffer_in(c, t.slot))
        .find(|b| by_cells_alone(*b))
    else {
        return false;
    };
    c.events[0]
        .reads
        .retain(|v| v.cells.iter().all(|x| x.buffer != b));
    true
}

/// The launch does not name its last pointer.
fn launch_without_a_pointer(c: &mut ContractData, _: &ProgramWire, _: &DeploymentData) -> bool {
    let args = &mut c.events[0].launches[0].args;
    let pointer = |a: &ArgData| matches!(a, ArgData::Ptr { .. });
    let Some(last) = args.iter().rposition(pointer) else {
        return false;
    };
    args.remove(last);
    true
}

/// Exchanges parts 2 and 3 of the first sum or row of eight parts.
fn exchange_parts(c: &mut ContractData, _: &ProgramWire, d: &DeploymentData) -> bool {
    let Some(at) = join_of(c, d) else {
        return false;
    };
    c.body[at].args.swap(2, 3);
    true
}

/// The chip of port `at`; none: every chip has it. Of a pool that is dealt to the chips each has a
/// part in the one buffer, and what reads the pool is every chip's; and so is a token that the
/// first chip kept.
fn chip_of_port(c: &ContractData, p: &ProgramWire, at: u64) -> Option<u32> {
    let cells: &[CellData] = &c.inputs[at as usize].view.cells;
    let of = cells.first()?.buffer;
    let args = &c.events[0].launches[0].args;
    let lies = |t: &&ProgramTakesWire| matches!(&args[t.slot as usize], ArgData::Ptr { buffer, .. } if *buffer == of);
    let mut arrays = p.takes.iter().filter(lies);
    let first = arrays.next().filter(|t| !has_kept_tokens(t))?;
    match (first.array.place, arrays.next()) {
        (ProgramPlaceWire::OnChip(chip), None) => Some(chip),
        _ => None,
    }
}

/// The chip of each value of the body; none: every chip has it.
fn chips_of_body(c: &ContractData, p: &ProgramWire) -> Vec<Option<u32>> {
    let mut all: Vec<Option<u32>> = vec![];
    for n in &c.body {
        let mut own = BTreeSet::new();
        for a in &n.args {
            if let OperandData::Extended { body, .. } = a {
                own.extend(all[*body as usize]);
            }
            own.extend(match a {
                OperandData::Input(at)
                | OperandData::Carry { init: at, .. }
                | OperandData::Extended { init: at, .. } => chip_of_port(c, p, *at),
                OperandData::Body(b) => all[*b as usize],
            });
        }
        all.push((own.len() == 1).then(|| own.first().copied()).flatten());
    }
    all
}

/// Whether a new result of rank 2 or 3 is a value that its chip alone has. One behind a sum of all
/// ranks is on every chip, and its place is asked by the next program alone.
fn makes_a_result_on_one_chip(c: &ContractData, p: &ProgramWire) -> bool {
    let chips = chips_of_body(c, p);
    let args = &c.events[0].launches[0].args;
    let mut new = vec![];
    for g in &p.gives {
        if let ProgramResultWire::Fresh(slot) = g.into {
            if let ArgData::Ptr { buffer, .. } = &args[slot as usize] {
                new.push(*buffer);
            }
        }
    }
    c.outputs.iter().any(|o| {
        let chip = match &o.source {
            OperandData::Input(at) => chip_of_port(c, p, *at),
            OperandData::Body(b)
            | OperandData::Carry { body: b, .. }
            | OperandData::Extended { body: b, .. } => chips[*b as usize],
        };
        let mut cells = o.view.write_units.iter().chain(&o.view.cells);
        matches!(chip, Some(2 | 3)) && cells.any(|cell| new.contains(&cell.buffer))
    })
}

/// The first part of rank 3 that takes a value of the body from its own chip takes that of rank 2.
fn give_to_the_next_rank(c: &mut ContractData, p: &ProgramWire, _: &DeploymentData) -> bool {
    let chips = chips_of_body(c, p);
    for at in 0..c.body.len() {
        if chips[at] != Some(3) {
            continue;
        }
        for a in 0..c.body[at].args.len() {
            let OperandData::Body(own) = c.body[at].args[a] else {
                continue;
            };
            let own = own as usize;
            let like = |b: &usize| chips[*b] == Some(2) && c.body[*b].op == c.body[own].op;
            if chips[own] != Some(3) {
                continue;
            }
            if let Some(other) = (0..at).rev().find(like) {
                c.body[at].args[a] = OperandData::Body(other as u64);
                return true;
            }
        }
    }
    false
}

/// Chip 2 for chip 3, and chip 3 for chip 2.
fn exchanged(place: ProgramPlaceWire) -> ProgramPlaceWire {
    exchanged_of(place, 2, 3)
}

/// Chip `a` for chip `b`, and chip `b` for chip `a`.
fn exchanged_of(place: ProgramPlaceWire, a: u32, b: u32) -> ProgramPlaceWire {
    match place {
        ProgramPlaceWire::OnChip(c) if c == a => ProgramPlaceWire::OnChip(b),
        ProgramPlaceWire::OnChip(c) if c == b => ProgramPlaceWire::OnChip(a),
        other => other,
    }
}

/// Whether an argument is a weight of a product: floats of two lengths, and with a length for the
/// experts of a mixture of more.
fn is_weight(t: &ProgramTakesWire) -> bool {
    rank(t) >= 2 && t.array.element == ElementWire::Bf16
}

/// An array that a program takes for good and gives back in place.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Store {
    /// The pages of a layer.
    Pool,
    /// The recurrent states of one: so many units as every server of such a model has.
    State,
}
use Store::{Pool as POOL, State as STATE};

/// Whether an argument has the tokens that a chip keeps for the next step, 64-bit words that no
/// store has. The first chip's are given to all by the text, and nobody reads another one's.
fn has_kept_tokens(t: &ProgramTakesWire) -> bool {
    t.donated && t.array.element == ElementWire::I64
}

/// Whether an argument is such a store.
fn is_kept(t: &ProgramTakesWire, store: Store) -> bool {
    if has_kept_tokens(t) {
        return false;
    }
    let states = t.array.shape.first() == Some(&(STATES_OF_A_STORE as u64));
    t.donated && states == (store == STATE)
}

/// How many lengths a pool of keys and values has: pages, rows, keys or values, heads, numbers; and
/// one of latents, whose rows lie in pairs.
const LENGTHS_OF_PAGES: usize = 5;
const LENGTHS_OF_LATENTS: usize = 4;

/// The program as it would be made for a pool of three quarters of the pages, as the pinned
/// attention once was: its data say so, under the digest that the launch names.
fn fewer_pages(p: &mut ProgramWire) -> bool {
    // So many lengths has an array of experts too: a pool of latents is known by being kept.
    let latents = p.takes.iter().filter(|t| is_kept(t, POOL));
    let latents = latents.map(|t| t.array.shape.clone());
    let latents: BTreeSet<Vec<u64>> = latents.filter(|s| s.len() == LENGTHS_OF_LATENTS).collect();
    let arrays = p.takes.iter_mut().map(|t| &mut t.array);
    let arrays = arrays.chain(p.gives.iter_mut().map(|g| &mut g.array));
    let mut changed = false;
    for a in arrays.filter(|a| a.shape.len() == LENGTHS_OF_PAGES || latents.contains(&a.shape)) {
        assert!(a.shape[0].is_multiple_of(4), "the pages of a pool");
        a.shape[0] = a.shape[0] / 4 * 3;
        changed = true;
    }
    changed
}

/// Lays the stores of the ranks `a` and `b` on each other's chips, going in and coming out.
fn exchange_kept_of(p: &mut ProgramWire, store: Store, a: u32, b: u32) -> bool {
    let (a, b) = (ProgramPlaceWire::OnChip(a), ProgramPlaceWire::OnChip(b));
    let mut changed = 0;
    for (at, t) in (0..).zip(&mut p.takes) {
        let to = match t.array.place {
            place if place == a => b,
            place if place == b => a,
            _ => continue,
        };
        if !is_kept(t, store) {
            continue;
        }
        t.array.place = to;
        for g in &mut p.gives {
            if g.into == ProgramResultWire::InPlace(at) {
                g.array.place = to;
            }
        }
        changed += 1;
    }
    changed >= 2
}

/// Lays the weights of the ranks `a` and `b` on each other's chips.
fn exchange_weights_of(p: &mut ProgramWire, a: u32, b: u32) -> bool {
    let (a, b) = (ProgramPlaceWire::OnChip(a), ProgramPlaceWire::OnChip(b));
    let mut changed = 0;
    for t in &mut p.takes {
        if !is_weight(t) {
            continue;
        }
        if t.array.place == a {
            t.array.place = b;
            changed += 1;
        } else if t.array.place == b {
            t.array.place = a;
            changed += 1;
        }
    }
    changed >= 2
}

/// Takes a weight in the other format of 16 bits: as many bytes, read as other numbers.
fn weight_as_half_floats(p: &mut ProgramWire) -> bool {
    for t in &mut p.takes {
        if is_weight(t) {
            t.array.element = ElementWire::F16;
            return true;
        }
    }
    false
}

/// Lays the weight of rank 2 alone on chip 3.
fn lay_one_weight_elsewhere(p: &mut ProgramWire) -> bool {
    for t in &mut p.takes {
        if is_weight(t) && t.array.place == ProgramPlaceWire::OnChip(2) {
            t.array.place = ProgramPlaceWire::OnChip(3);
            return true;
        }
    }
    false
}

/// Names the slot of the first argument for the second one too.
fn name_a_slot_twice(p: &mut ProgramWire) -> bool {
    let takes: &mut [ProgramTakesWire] = &mut p.takes;
    let [one, two, ..] = takes else {
        return false;
    };
    two.slot = one.slot;
    true
}

/// Says of every pool that it is of floats, whether the program stores into it or reads it alone.
/// No other array of whole numbers has three lengths or more.
fn pools_of_floats(p: &mut ProgramWire) -> bool {
    let mut changed = keep_floats_in_place(p);
    for t in &mut p.takes {
        if rank(t) >= 3 && t.array.element == ElementWire::U16 {
            t.array.element = ElementWire::Bf16;
            changed = true;
        }
    }
    changed
}

/// Says of the arrays that come back in place that they are floats, going in and coming out.
fn keep_floats_in_place(p: &mut ProgramWire) -> bool {
    let mut changed = false;
    for g in &mut p.gives {
        let ProgramResultWire::InPlace(at) = g.into else {
            continue;
        };
        let t = &mut p.takes[at as usize];
        if t.array.element == ElementWire::U16 {
            t.array.element = ElementWire::Bf16;
            g.array.element = ElementWire::Bf16;
            changed = true;
        }
    }
    changed
}

/// Of a program that gives arrays to all eight chips: lays the weights of two ranks on each other's
/// chips.
fn exchange_weights(p: &mut ProgramWire) -> bool {
    let mut changed = false;
    for t in &mut p.takes {
        if is_weight(t) {
            let now = exchanged(t.array.place);
            changed |= now != t.array.place;
            t.array.place = now;
        }
    }
    changed
}

/// Lays all arrays of two ranks on each other's chips.
fn exchange_all(p: &mut ProgramWire) -> bool {
    exchange_all_of(p, 2, 3)
}

/// Lays all arrays of the ranks `a` and `b` on each other's chips.
fn exchange_all_of(p: &mut ProgramWire, a: u32, b: u32) -> bool {
    let mut changed = false;
    for t in &mut p.takes {
        let now = exchanged_of(t.array.place, a, b);
        changed |= now != t.array.place;
        t.array.place = now;
    }
    for g in &mut p.gives {
        g.array.place = exchanged_of(g.array.place, a, b);
    }
    changed
}

/// Lays the new results of two ranks on each other's chips. Which programs make one on one chip
/// alone, their contracts say.
fn exchange_results(p: &mut ProgramWire) -> bool {
    let mut changed = false;
    for g in &mut p.gives {
        if matches!(g.into, ProgramResultWire::Fresh(_)) {
            let now = exchanged(g.array.place);
            changed |= now != g.array.place;
            g.array.place = now;
        }
    }
    changed
}

/// Cuts an argument over the chips.
fn cut_one(p: &mut ProgramWire) -> bool {
    let parts = p.mesh;
    for t in &mut p.takes {
        if !t.donated {
            t.array.place = ProgramPlaceWire::Cut { axis: 0, parts };
            return true;
        }
    }
    false
}

/// The tables that are only looked up, as floats: more rows than any weight has.
fn table_of_floats(p: &mut ProgramWire) -> bool {
    let mut changed = false;
    for t in &mut p.takes {
        let long = rank(t) == 2 && t.array.shape[0] > 100_000;
        if long && !t.donated && t.array.element == ElementWire::U16 {
            t.array.element = ElementWire::Bf16;
            changed = true;
        }
    }
    changed
}

/// Gives the first result to all chips.
fn give_to_all(p: &mut ProgramWire) -> bool {
    for g in &mut p.gives {
        if matches!(g.into, ProgramResultWire::Fresh(_)) {
            g.array.place = ProgramPlaceWire::Whole;
            return true;
        }
    }
    false
}

/// How many lengths an array has.
fn rank(t: &ProgramTakesWire) -> usize {
    let shape: &[u64] = &t.array.shape;
    shape.len()
}

/// Exchanges the slots of two arguments that are only read and have other elements.
fn exchange(p: &mut ProgramWire) -> bool {
    let takes: &mut [ProgramTakesWire] = &mut p.takes;
    for b in 1..takes.len() {
        let (before, rest) = takes.split_at_mut(b);
        let two = &mut rest[0];
        for one in before {
            let differ = one.array.element != two.array.element;
            if differ && !one.donated && !two.donated {
                std::mem::swap(&mut one.slot, &mut two.slot);
                return true;
            }
        }
    }
    false
}

/// Takes an element from the first list that is only read.
fn shorten(p: &mut ProgramWire) -> bool {
    for t in &mut p.takes {
        if !t.donated && rank(t) == 1 {
            t.array.shape[0] -= 1;
            return true;
        }
    }
    false
}

/// Exchanges the slot of a new result with that of an argument that is only read.
fn over_another(p: &mut ProgramWire) -> bool {
    for g in &mut p.gives {
        let ProgramResultWire::Fresh(new) = &mut g.into else {
            continue;
        };
        for t in &mut p.takes {
            if !t.donated {
                std::mem::swap(new, &mut t.slot);
                return true;
            }
        }
    }
    false
}
