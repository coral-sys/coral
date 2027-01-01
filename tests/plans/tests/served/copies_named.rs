//! **Every served plan of compiled programs passes the start's check of its copies**
//! (`check_copies_named`): what a program's unit copies lies inside what its event names. One unit
//! of each copies, the one that samples, and a planted fault in it is refused by its own reason.
use crate::served_plans::as_started::{none_left_out, TARGETS};
use crate::served_plans::{started_once, the};
use coral_backend_compiled_fit::named::check_copies_named;
use coral_backend_compiled_fit::plans::is_running_program;
use coral_backend_compiled_fit::ProgramMisfit;
use coral_plan_ir::data::{
    DeploymentData, EventData, LinearData, OperandData, VarData, ViewData, WordData,
};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::program::ProgramWire;
use coral_plan_verifier::from_wire::deployment_of;
use std::collections::BTreeSet;

/// The target of which `v4_start_data.rs` asks the start's check, with the arrays of its programs.
const WITH_ARRAYS: &str = "tpu-deepseek4";

/// A program for each text that the plans launch on a chip. The check asks its text alone.
fn programs_of(d: &DeploymentData) -> Vec<ProgramWire> {
    let launches = d
        .contracts
        .iter()
        .flat_map(|c| c.events.iter().flat_map(|e| &e.launches));
    let texts: BTreeSet<[u8; 32]> = launches
        .filter(|l| is_running_program(&d.devices, l))
        .filter_map(|l| l.digest.as_slice().try_into().ok())
        .collect();
    let program = |text_sha256| ProgramWire {
        text_sha256,
        mesh: 1,
        takes: vec![],
        gives: vec![],
    };
    texts.into_iter().map(program).collect()
}

/// A copied port of a unit that runs a program: the plan, the contract, the output and the port.
type Copied = (usize, usize, usize, usize);

fn copied_by_programs(d: &DeploymentData) -> Vec<Copied> {
    let mut all = vec![];
    for (q, plan) in d.plans.iter().enumerate() {
        for unit in &plan.units {
            let at = unit.contract.0 as usize;
            let c = &d.contracts[at];
            let mut launches = c.events.iter().flat_map(|e| &e.launches);
            if !launches.any(|l| is_running_program(&d.devices, l)) {
                continue;
            }
            for (o, output) in c.outputs.iter().enumerate() {
                if let OperandData::Input(p) = output.source {
                    all.push((q, at, o, p as usize));
                }
            }
        }
    }
    all
}

/// The read of the event that has the buffer of the copied port.
fn read_of(d: &DeploymentData, (_, c, _, p): Copied) -> usize {
    let c = &d.contracts[c];
    let from = c.inputs[p].view.cells[0].buffer.0;
    let is = |v: &ViewData| v.cells.iter().any(|x| x.buffer.0 == from);
    let mut reads = c.events[0].reads.iter();
    reads.position(is).expect("the port's buffer is read")
}

/// The parameter that a guard of the port holds the picked row below.
fn param_of(d: &DeploymentData, (_, c, _, p): Copied) -> usize {
    let guards = &d.contracts[c].inputs[p].view.guards;
    let of = guards.iter().find_map(|g| match g.linear.terms.as_slice() {
        [(1, VarData::Param(p))] => Some(p.0 as usize),
        _ => None,
    });
    of.expect("a guard with a parameter")
}

/// `l` at point `pt`, with every parameter as large as the plan lets it grow.
fn value(l: &LinearData, pt: &[i64], params: &[(i64, i64)]) -> i64 {
    assert!(l.stride_terms.is_empty(), "a runtime stride");
    let of = |v: &VarData| match v {
        VarData::Dim(d) => pt[*d as usize],
        VarData::Param(p) => params[p.0 as usize].1,
        VarData::ItemDiv(_) | VarData::ItemMod(_) => panic!("a place by a part of an item"),
    };
    let terms: i64 = l.terms.iter().map(|(k, v)| k * of(v)).sum();
    l.constant + terms
}

/// The points of `v` in its box, all parameters as large as they get, for the coordinates that
/// `uses` reads. The others stay 0.
fn points(v: &ViewData, uses: &LinearData, params: &[(i64, i64)]) -> Vec<Vec<i64>> {
    let mut all = vec![vec![0; v.bounds.len()]];
    for k in 0..v.bounds.len() {
        let read = |(_, x): &(i64, VarData)| matches!(x, VarData::Dim(d) if *d as usize == k);
        if !uses.terms.iter().any(read) {
            continue;
        }
        let many = value(&v.bounds[k], &all[0], params);
        let at = |pt: &Vec<i64>, x| {
            let mut pt = pt.clone();
            pt[k] = x;
            pt
        };
        all = all
            .iter()
            .flat_map(|pt| (0..many).map(move |x| at(pt, x)))
            .collect();
    }
    all
}

fn bytes_of(kind: &WordKindData) -> i64 {
    match kind {
        WordKindData::U8 => 1,
        WordKindData::U32 | WordKindData::I32 => 4,
        WordKindData::U64 | WordKindData::I64 => 8,
    }
}

/// Every byte of `buffer` that the event reads in cells without a word, at points without a guard.
fn plainly_read(e: &EventData, buffer: u64, params: &[(i64, i64)]) -> BTreeSet<i64> {
    let mut all = BTreeSet::new();
    for v in e.reads.iter().filter(|v| v.guards.is_empty()) {
        for c in &v.cells {
            if c.buffer.0 != buffer || !c.offset.words.is_empty() {
                continue;
            }
            for pt in points(v, &c.offset.linear, params) {
                let at = value(&c.offset.linear, &pt, params);
                all.extend(at..at + c.width as i64);
            }
        }
    }
    all
}

/// The words that say which cells of `v` there are, and where.
fn words_of(v: &ViewData) -> Vec<&WordData> {
    let guards = v.guards.iter().flat_map(|g| &g.words);
    let cells = v.cells.iter().chain(&v.write_units);
    let cells = cells.flat_map(|c| &c.offset.words);
    guards.chain(cells).map(|(_, w)| w).collect()
}

/// How many words `v` has, and those with a byte that the event does not read.
fn unnamed<'a>(
    v: &'a ViewData,
    e: &EventData,
    params: &[(i64, i64)],
) -> (usize, Vec<&'a WordData>) {
    let all = words_of(v);
    let named = |w: &&WordData| {
        let (read, wide) = (plainly_read(e, w.buffer.0, params), bytes_of(&w.kind));
        let points = points(v, &w.index, params);
        assert!(!points.is_empty(), "no point asked");
        points.iter().all(|pt| {
            let at = wide * value(&w.index, pt, params);
            (at..at + wide).all(|b| read.contains(&b))
        })
    };
    (
        all.len(),
        all.iter().copied().filter(|w| !named(w)).collect(),
    )
}

/// **The event reads every word that says which cells a copy has**, at both of its ends: counted
/// byte by byte, and not by the start's check.
#[test]
fn the_words_that_pick_a_copys_rows_are_read_by_the_event() {
    for (target, config) in TARGETS.iter().filter(|(t, _)| t.name.contains("tpu")) {
        let built = started_once(the(target).expect("a target"), config);
        let built = built.unwrap_or_else(|why| panic!("{}: {why}", target.name));
        let mut d = deployment_of(built.plans.deployment.clone());
        let copied = copied_by_programs(&d);
        let ask = |d: &DeploymentData| {
            let (mut words, mut wrong) = ([0, 0], vec![]);
            let mut counts = BTreeSet::new();
            for (q, c, o, p) in &copied {
                let (c, params) = (&d.contracts[*c], &d.plans[*q].frame.params);
                let port = &c.inputs[*p];
                let zero = port.zero.iter().map(|g| g.words.len()).sum::<usize>();
                let beside = [port.members.words.len(), zero, c.items.words.len()];
                counts.insert((beside, port.pin.is_some()));
                let ends = [&c.inputs[*p].view, &c.outputs[*o].view];
                for (end, v) in ends.into_iter().enumerate() {
                    let (many, not) = unnamed(v, &c.events[0], params);
                    words[end] += many;
                    if !not.is_empty() {
                        wrong.push((*q, *o, end, not.len()));
                    }
                }
            }
            println!("BESIDE: words of the member count, the zero guards and the items, and a pin: {counts:?}");
            (words, wrong)
        };
        let (words, wrong) = ask(&d);
        println!(
            "WORDS {}: {} of {} copied ports have every index word read by their event; {words:?} words at the two ends; not read: {wrong:?}",
            target.name,
            copied.len() - wrong.len(),
            copied.len()
        );
        let (_, c, _, p) = copied[0];
        let word = words_of(&d.contracts[c].inputs[p].view)[0].clone();
        println!(
            "WORD {}: buffer {}, {} + {} terms",
            target.name,
            word.buffer.0,
            word.index.constant,
            word.index.terms.len()
        );
        let reads = &mut d.contracts[c].events[0].reads;
        let table = |v: &ViewData| v.cells.iter().any(|x| x.buffer.0 == word.buffer.0);
        for r in reads.iter().filter(|r| table(r)) {
            let bounds: Vec<_> = r
                .bounds
                .iter()
                .map(|b| (b.constant, b.terms.len()))
                .collect();
            for x in r.cells.iter().filter(|x| x.buffer.0 == word.buffer.0) {
                println!(
                    "READ {}: bounds {bounds:?}, {} guards, {} + {} terms (first by {:?}) of {} bytes, {} words",
                    target.name,
                    r.guards.len(),
                    x.offset.linear.constant,
                    x.offset.linear.terms.len(),
                    x.offset.linear.terms.first().map(|t| t.0),
                    x.width,
                    x.offset.words.len()
                );
            }
        }
        // Without the table among the event's reads the count says so.
        reads.retain(|v| !table(v));
        let planted = ask(&d).1;
        println!(
            "PLANTED {}: without the table {} are not read",
            target.name,
            planted.len()
        );
        assert!(!planted.is_empty(), "the count sees nothing");
        assert!(wrong.is_empty() && words[0] > 0, "{wrong:?}");
    }
}

type Change = fn(&mut DeploymentData, Copied);

/// The six faults that the check was signed with, each with the first word of its reason.
const FAULTS: [(&str, Change, &str); 6] = [
    (
        "the plan lets the picked rows go one past the read",
        |d, at| {
            let (read, param) = (read_of(d, at), param_of(d, at));
            let rows = d.contracts[at.1].events[0].reads[read].bounds[0].constant;
            d.plans[at.0].frame.params[param].1 = rows + 1;
        },
        "CopyPastRead",
    ),
    (
        "no guard holds the picked row below a parameter",
        |d, at| {
            let guards = &mut d.contracts[at.1].inputs[at.3].view.guards;
            guards.retain(|g| g.linear.terms.is_empty());
        },
        "CopyRowUnguarded",
    ),
    (
        "the event reads fewer rows than the plan serves",
        |d, at| {
            let (read, param) = (read_of(d, at), param_of(d, at));
            let most = d.plans[at.0].frame.params[param].1;
            d.contracts[at.1].events[0].reads[read].bounds[0].constant = most - 1;
        },
        "CopyPastRead",
    ),
    (
        "the event reads another buffer of the same shape",
        |d, at| {
            let read = read_of(d, at);
            let other = d.plans[at.0].frame.buffers.len() as u64;
            d.contracts[at.1].events[0].reads[read].cells[0].buffer = BufferIx(other);
        },
        "CopyOtherBuffer",
    ),
    (
        "a row of the port is as long as two of the read",
        |d, at| {
            let cell = &mut d.contracts[at.1].inputs[at.3].view.cells[0];
            cell.offset.words[0].0 *= 2;
        },
        "CopyOtherCell",
    ),
    (
        "the event does not read the table that picks the rows",
        |d, at| {
            let c = &mut d.contracts[at.1];
            let table = words_of(&c.inputs[at.3].view)[0].buffer.0;
            let is = |v: &ViewData| v.cells.iter().any(|x| x.buffer.0 == table);
            c.events[0].reads.retain(|v| !is(v));
        },
        "CopyWordUnread",
    ),
];

fn said(d: &DeploymentData, programs: &[ProgramWire]) -> Result<(), ProgramMisfit> {
    let all: Vec<&ProgramWire> = programs.iter().collect();
    check_copies_named(d, &all).map_err(|at| at.why)
}

#[test]
fn what_the_served_programs_copy_is_named_by_their_events() {
    let mut asked = vec![];
    for (target, config) in TARGETS.iter().filter(|(t, _)| t.name.starts_with("tpu")) {
        // This test gives the check the programs without their arrays. DeepSeek-V4's is asked with
        // them, by `v4_start_data.rs`.
        if target.name == WITH_ARRAYS {
            asked.push(target.name);
            continue;
        }
        let built = started_once(the(target).expect("a target"), config);
        let built = built.unwrap_or_else(|why| panic!("{}: {why}", target.name));
        let mut d = deployment_of(built.plans.deployment.clone());
        let programs = programs_of(&d);
        let copied = copied_by_programs(&d);
        println!(
            "{}: {} programs, {} copied ports of theirs",
            target.name,
            programs.len(),
            copied.len()
        );
        assert!(!programs.is_empty() && !copied.is_empty(), "nothing asked");
        assert_eq!(said(&d, &programs), Ok(()), "{}", target.name);
        let at = copied[0];
        for (fault, plant, reason) in FAULTS {
            let kept = (d.contracts[at.1].clone(), d.plans[at.0].frame.clone());
            plant(&mut d, at);
            let why = said(&d, &programs).expect_err(fault);
            println!("PLANTED in {}: {fault}: {why:?}", target.name);
            assert!(format!("{why:?}").starts_with(reason), "{fault}: {why:?}");
            (d.contracts[at.1], d.plans[at.0].frame) = kept;
        }
        assert_eq!(said(&d, &programs), Ok(()), "every plant was taken back");
        asked.push(target.name);
    }
    none_left_out("tpu", &asked).expect("each listed target on a TPU is asked");
}
