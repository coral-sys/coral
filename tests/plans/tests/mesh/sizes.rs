//! **Each step size has programs of its own, and a start takes no other**: the merged plans of the
//! served Llama, all sizes at once, with the data of their own programs, through the start's data
//! check. The block table has a row for each request that the server holds, and a program takes the
//! first rows of it, as many as its step has requests. The picks that a fed step leaves for the
//! next one come back in the place where they went in, at each size: a step writes the first of
//! them.
//!
//! Planted: a program of another size, the head that picks out of another step's rows, a table one
//! row short or longer than its buffer, and pools of one page more or less.
use crate::Of;
use crate::facts::{bytes_of, place, written};
use crate::merged::{programs_of, JOINED};
use crate::plans::CLASSES;
use crate::start::declared;
use coral_backend_compiled_fit::plans::{check_moves, check_plans};
use coral_llama31_tpu::Form;
use coral_plan_devices::declared::{no_program, DeclaredVerdict};
use coral_plan_ir::data::{ArgData, DeploymentData, PlanData};
use coral_plan_schema::data::{ContractWire, ViewWire};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramResultWire, ProgramTakesWire,
    ProgramWire,
};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanOut, PlanRole};
use coral_test_plans::read::checked;
use std::collections::{BTreeMap, BTreeSet};

type Text = [u8; 32];

/// The programs that the units of a plan run, in the order in which they first come, each with the
/// contracts that run it: the first of a step, a layer, the last, and where a step has more rows
/// than requests the head behind it.
type Programs = Vec<(Text, Vec<usize>)>;

struct Steps {
    d: DeploymentData,
    programs: BTreeMap<Text, ProgramWire>,
    steps: Vec<(BatchBucketWire, Programs)>,
}

fn steps() -> Steps {
    let data = coral_cli::LLAMA_ON_TPU.card.chips.expect("chips").program;
    let d = checked(&JOINED.deployment);
    let (mut programs, mut steps) = (BTreeMap::new(), vec![]);
    for (plan, out) in d.plans.iter().zip(&JOINED.plans) {
        let PlanRole::Serving(size) = out.role else {
            continue;
        };
        let mut own: Programs = vec![];
        for c in plan.units.iter().map(|u| u.contract.0 as usize) {
            let launches = d.contracts[c].events.iter().flat_map(|e| &e.launches);
            for text in launches.filter_map(|l| Text::try_from(&l.digest[..]).ok()) {
                let Some(p) = data(&text) else { continue };
                programs.insert(text, p);
                match own.iter_mut().find(|(t, _)| *t == text) {
                    Some((_, all)) => all.push(c),
                    None => own.push((text, vec![c])),
                }
            }
        }
        steps.push((size, own));
    }
    Steps { d, programs, steps }
}

/// What the start's data check says of the plans with these programs: the units, or the reason.
fn said(d: &DeploymentData, programs: &BTreeMap<Text, ProgramWire>) -> Result<usize, String> {
    let all: Vec<&ProgramWire> = programs.values().collect();
    let units = check_plans(d, &all).map_err(|e| format!("{:?}", e.why))?;
    check_moves(d, &all).map_err(|e| format!("moves {:?}", e.why))?;
    Ok(units)
}

/// How many cases each reason refused.
fn told(what: &str, why: Vec<Result<usize, String>>) {
    let mut by: BTreeMap<String, usize> = BTreeMap::new();
    let n = why.len();
    for said in why {
        *by.entry(said.map_or_else(|e| e, |_| "TAKEN".into()))
            .or_default() += 1;
    }
    eprintln!("SIZES {what}: {n} asked, {by:?}");
    assert!(n > 0, "{what}: none was asked");
    assert!(!by.contains_key("TAKEN"), "{what}: {by:?}");
}

#[test]
fn every_step_runs_programs_of_its_own_size() {
    let s = steps();
    let sizes: Vec<BatchBucketWire> = s.steps.iter().map(|x| x.0).collect();
    assert_eq!(sizes, CLASSES);
    let mut all = BTreeSet::new();
    for (size, own) in &s.steps {
        let runs: Vec<usize> = own.iter().map(|x| x.1.len()).collect();
        eprintln!("SIZES {size:?}: programs run {runs:?} times");
        assert_eq!(own.len(), programs_of(size));
        assert!(
            own.iter().all(|x| all.insert(x.0)),
            "a program of two steps"
        );
    }
    assert_eq!(all.len(), CLASSES.iter().map(programs_of).sum::<usize>());
    let units = said(&s.d, &s.programs).unwrap_or_else(|e| panic!("{e}"));
    let runs = s.steps.iter().flat_map(|x| &x.1).map(|x| x.1.len());
    assert_eq!(units, runs.sum::<usize>());
}

/// Each program of a step in the place of that of each other step, in one of its units. The data
/// check refuses all but one kind: the layers of a step with as many rows, but for more requests.
/// Such a program takes the whole block table where the step names the first lists of it, and
/// besides that its arrays are the step's own. The check of declarations refuses that kind, since
/// the target has another program for these parts.
#[test]
fn a_program_of_another_size_is_refused() {
    let s = steps();
    let (mut why, mut by_name) = (vec![], vec![]);
    for (at, (size, own)) in s.steps.iter().enumerate() {
        for (n, (_, units)) in own.iter().enumerate() {
            let others = s.steps.iter().enumerate().filter(|(o, _)| *o != at);
            for (other, text) in others.filter_map(|(_, x)| Some((x.0, x.1.get(n)?.0))) {
                let c = units[0];
                let mut d = s.d.clone();
                d.contracts[c].events[0].launches[0].digest = text.to_vec();
                let mut said = said(&d, &s.programs);
                let more_lists = other.tokens == size.tokens && other.requests > size.requests;
                if n == 0 && more_lists {
                    assert!(said.is_ok(), "{size:?} by {other:?}: {said:?}");
                    let runs = |p: &PlanData| p.units.iter().any(|u| u.contract.0 as usize == c);
                    let q = d.plans.iter().position(runs).expect("a plan that runs it");
                    let verdict = declared(&d, &JOINED.origins, (q, c));
                    assert_eq!(verdict, DeclaredVerdict::Lacks(no_program()), "{size:?}");
                    said = Err("no program for its parts".into());
                    by_name.push(*size);
                }
                why.push(said);
            }
        }
    }
    // Each size that is there for few requests too, by the program for many.
    let few = |a: &&BatchBucketWire| {
        (CLASSES.iter()).any(|b| b.tokens == a.tokens && b.requests > a.requests)
    };
    assert_eq!(
        by_name,
        CLASSES.iter().filter(few).copied().collect::<Vec<_>>()
    );
    // Each step against each other one, as far as both have programs.
    let n: Vec<usize> = CLASSES.iter().map(programs_of).collect();
    let pairs =
        (0..n.len()).flat_map(|a| (0..n.len()).filter(move |b| *b != a).map(move |b| (a, b)));
    assert_eq!(why.len(), pairs.map(|(a, b)| n[a].min(n[b])).sum::<usize>());
    told("a program of another size", why);
}

/// Changes the first side of the arrays of this shape in one program at a time.
fn with_first_side(s: &Steps, is: impl Fn(&[u64]) -> bool, to: u64) -> Vec<Result<usize, String>> {
    let mut why = vec![];
    for text in s.programs.keys() {
        let mut programs = s.programs.clone();
        let p = programs.get_mut(text).expect("it");
        let takes = p.takes.iter_mut().map(|t| &mut t.array.shape);
        let gives = p.gives.iter_mut().map(|g| &mut g.array.shape);
        let mut had = false;
        for shape in takes.chain(gives).filter(|s| is(s)) {
            (shape[0], had) = (to, true);
        }
        if had {
            why.push(said(&s.d, &programs));
        }
    }
    why
}

/// Whether an array is the block table of a step of so many requests: whole numbers, a list each.
fn is_table(a: &ProgramArrayWire, requests: u64) -> bool {
    a.element == ElementWire::I32 && matches!(&a.shape[..], [lists, _] if *lists == requests)
}

/// One row less than the step has requests is too few; as many
/// rows as the buffer has are not wrong, and one more is.
#[test]
fn a_table_of_too_few_or_too_many_rows_is_refused() {
    let s = steps();
    for (size, own) in &s.steps {
        let mine = |t: &Text| own.iter().any(|x| x.0 == *t);
        let with = |to: u64| -> Vec<Result<usize, String>> {
            let mut why = vec![];
            for text in s.programs.keys().filter(|t| mine(t)) {
                let mut programs = s.programs.clone();
                let takes = &mut programs.get_mut(text).expect("it").takes;
                let mut tables = takes
                    .iter_mut()
                    .filter(|t| is_table(&t.array, size.requests));
                let Some(t) = tables.next() else { continue };
                t.array.shape[0] = to;
                why.push(said(&s.d, &programs));
            }
            why
        };
        told(
            &format!("a table one row short of {}", size.requests),
            with(size.requests - 1),
        );
        told(
            &format!("a table longer than its buffer, {size:?}"),
            with(Of::REQUESTS + 1),
        );
        let whole = with(Of::REQUESTS);
        assert!(whole.iter().all(Result::is_ok), "{size:?}: {whole:?}");
    }
}

/// Every pool of one program with a page more than there are, and with one less.
#[test]
fn pools_of_other_pages_are_refused() {
    let s = steps();
    let pool = |shape: &[u64]| shape.len() == 5 && shape[0] == Of::PAGES;
    told(
        "pools of a page too many",
        with_first_side(&s, pool, Of::PAGES + 1),
    );
    told(
        "pools of a page too few",
        with_first_side(&s, pool, Of::PAGES - 1),
    );
}

/// The buffers that a well-told lie puts in the place of chip 2's array beside the picks `here`:
/// of that chip the first and the last pool, and the first and the last value or weight, so one
/// that the program of the lie has itself and one that only another has; a table or another buffer
/// that the ranks share; chip 0's picks; the next chip's array.
fn somebodys(out: &PlanOut) -> Vec<(&'static str, u64)> {
    let of = |is: &dyn Fn(u64, &Home) -> bool| -> Vec<u64> {
        let homes = out.homes.iter().filter(|(rank, h, _)| is(*rank, h));
        homes.map(|(_, _, b)| b.0).collect()
    };
    let named = |h: &Home, start: &str| matches!(h, Home::Shared(n) if n.starts_with(start));
    let pools = of(&|rank, h| rank == 2 && matches!(h, Home::Pool(_)));
    let values = of(&|rank, h| rank == 2 && matches!(h, Home::Value(..)));
    let shared =
        of(&|_, h| matches!(h, Home::Shared(_)) && !named(h, "beside") && !named(h, "last_picks"));
    let picks = of(&|_, h| named(h, "last_picks"));
    let next = of(&|rank, h| rank == 3 && named(h, "beside"));
    let ends = |all: &[u64]| (all[0], all[all.len() - 1]);
    vec![
        ("the first pool", ends(&pools).0),
        ("the last pool", ends(&pools).1),
        ("the first value", ends(&values).0),
        ("the last value", ends(&values).1),
        ("a shared buffer", ends(&shared).0),
        ("chip 0's picks", ends(&picks).0),
        ("the next chip's array", ends(&next).0),
    ]
}

/// **What a program is handed for nothing is the array that is there for it**: something else in
/// the place of chip 2's array beside the picks is refused by the start, at each step size and in
/// each program that takes the array. The lie is told well: the contract too says of that buffer
/// that it is read, and shows it at no port for that. A program that leaves picks gives these
/// arrays back, so there the lie is seen whatever it names, and one is planted.
#[test]
fn what_is_handed_for_nothing_is_the_array_that_is_there_for_it() {
    if !Of::FED {
        return;
    }
    let s = steps();
    let serving = (JOINED.plans.iter()).filter(|p| matches!(p.role, PlanRole::Serving(_)));
    let mut why: BTreeMap<&str, Vec<Result<usize, String>>> = BTreeMap::new();
    let mut programs = [0, 0];
    for ((_, own), out) in s.steps.iter().zip(serving) {
        let is = |h: &Home| matches!(h, Home::Shared(n) if n.starts_with("beside"));
        let here = (out.homes.iter()).find(|(rank, h, _)| *rank == 2 && is(h));
        let here = here.expect("chip 2 has its own").2 .0;
        let others = somebodys(out);
        for c in own.iter().flat_map(|(_, units)| units) {
            let e = &s.d.contracts[*c].events[0];
            let is = |a: &ArgData| matches!(a, ArgData::Ptr { buffer, .. } if buffer.0 == here);
            let Some(at) = e.launches[0].args.iter().position(is) else {
                continue;
            };
            let mut writes = e.writes.iter().flat_map(|v| &v.write_units);
            let gives_back = writes.any(|x| x.buffer.0 == here);
            programs[usize::from(gives_back)] += 1;
            for (what, b) in &others[..if gives_back { 1 } else { others.len() }] {
                let mut d = s.d.clone();
                let e = &mut d.contracts[*c].events[0];
                let cells = e.reads.iter_mut().flat_map(|v| &mut v.cells);
                for cell in cells.filter(|x| x.buffer.0 == here) {
                    cell.buffer.0 = *b;
                }
                let ArgData::Ptr { buffer, .. } = &mut e.launches[0].args[at] else {
                    panic!("no pointer");
                };
                buffer.0 = *b;
                why.entry(*what).or_default().push(said(&d, &s.programs));
            }
        }
    }
    eprintln!("IDLE programs that only take the arrays, and that give them back too: {programs:?}");
    assert!(programs[0] > 0 && programs[1] > 0 && why.len() == 7);
    for (what, why) in why {
        told(&format!("in the place of chip 2's array, {what}"), why);
    }
}

/// Which argument of a step's sampler is the picks that stay: the program, where it takes them, and
/// which of its results they are.
fn picks_of(s: &Steps, at: usize) -> (Text, usize, Option<usize>) {
    let is = |h: &Home| matches!(h, Home::Shared(n) if n == "last_picks");
    let serving = JOINED
        .plans
        .iter()
        .filter(|p| matches!(p.role, PlanRole::Serving(_)));
    let homes = &serving.clone().nth(at).expect("a step").homes;
    let picks = homes.iter().find(|h| is(&h.1)).expect("the picks").2;
    let mut all = s.steps[at]
        .1
        .iter()
        .flat_map(|(text, units)| units.iter().map(move |c| (text, c)));
    let left = all.find_map(|(text, c)| {
        let c = &s.d.contracts[*c];
        let writes = c.events[0].writes.iter().flat_map(|v| &v.write_units);
        if !writes.into_iter().any(|x| x.buffer.0 == picks.0) {
            return None;
        }
        let of = |a: &ArgData| matches!(a, ArgData::Ptr { buffer, .. } if buffer.0 == picks.0);
        let slot = c.events[0].launches[0].args.iter().position(of)?;
        let p = &s.programs[text];
        let takes = p.takes.iter().position(|t| t.slot as usize == slot)?;
        let back = |g: &ProgramGivesWire| g.into == ProgramResultWire::InPlace(takes as u32);
        Some((*text, takes, p.gives.iter().position(back)))
    });
    left.expect("a program that leaves the picks and takes them")
}

/// **The picks go in for good and come back in their place**, at each step size of a target that
/// has them: a step with fewer requests than there are picks writes the first of them, and the
/// others stay only in an array that stays. Planted: the same program with the picks as a new
/// array. The start refuses it at every size, since one place can not be an argument that the
/// program is lent and a new result.
#[test]
fn the_picks_that_stay_come_back_in_their_place() {
    if !Of::FED {
        return;
    }
    let s = steps();
    let mut why = vec![];
    for (at, (size, _)) in s.steps.iter().enumerate() {
        let (text, takes, gives) = picks_of(&s, at);
        let p = &s.programs[&text];
        let (taken, gives) = (
            &p.takes[takes],
            gives.expect("they come back in their place"),
        );
        eprintln!(
            "PICKS {size:?}: {taken:?} comes back as {:?}",
            p.gives[gives]
        );
        assert!(taken.donated, "{size:?}");
        assert_eq!(taken.array.shape, [Of::REQUESTS], "{size:?}");
        assert_eq!(taken.array, p.gives[gives].array, "{size:?}");
        let mut programs = s.programs.clone();
        let p = programs.get_mut(&text).expect("it");
        let slot = p.takes[takes].slot;
        p.takes[takes].donated = false;
        p.gives[gives].into = ProgramResultWire::Fresh(slot);
        let refused = said(&s.d, &programs);
        eprintln!("PICKS {size:?}, as a new array: {refused:?}");
        why.push(refused);
    }
    assert_eq!(why, vec![Err("Slots".to_string()); CLASSES.len()]);
}

/// Of a unit that runs a program: each result that the program gives, and whether the unit's event
/// writes the buffer in which it lies.
fn results_written(c: &ContractWire, w: &ProgramWire) -> Vec<(String, bool)> {
    let e = &c.events[0];
    let (l, writes) = (&e.launches[0], written(e));
    let slot = |g: &ProgramGivesWire| match g.into {
        ProgramResultWire::InPlace(at) => w.takes[at as usize].slot,
        ProgramResultWire::Fresh(slot) => slot,
    };
    let lies = |g: &ProgramGivesWire| {
        let (buffer, _) = place(&l.args[slot(g) as usize]).expect("an address");
        let what = format!("{:?} in buffer {}", g.array, buffer.0);
        (what, writes.contains(&buffer))
    };
    w.gives.iter().map(lies).collect()
}

/// **What a program gives back lies where its unit says that it writes**, each result of each
/// program of every step, also the arrays beside the picks, which the chips 1 to 7 hand in and get
/// back: else the sentence that every other byte stays as it was would be false of the step.
/// Printed: of a program that gives the picks back, what its event reads and writes of the eight
/// arrays. Planted: the unit does not say that it writes the array of one result.
#[test]
fn every_result_lies_where_its_unit_writes() {
    let s = steps();
    let (p, mut seen, mut asked, mut planted) = (&*JOINED, BTreeSet::new(), 0, 0);
    let serving = p.deployment.plans.iter().zip(&p.plans);
    for (plan, out) in serving.filter(|(_, o)| matches!(o.role, PlanRole::Serving(_))) {
        let most: Vec<i64> = plan.frame.params.iter().map(|x| x.1).collect();
        for u in &plan.units {
            let c = &p.deployment.contracts[u.contract.0 as usize];
            let text = Text::try_from(&c.events[0].launches[0].digest[..]).expect("a digest");
            let Some(w) = s.programs.get(&text) else {
                continue;
            };
            let all = results_written(c, w);
            let not: Vec<&String> = all.iter().filter(|x| !x.1).map(|x| &x.0).collect();
            assert!(not.is_empty(), "{:?}: {not:?}", out.role);
            asked += all.len();
            if !seen.insert(text) {
                continue;
            }
            told_of_the_picks(&format!("{:?}", out.role), c, w, &most);
            for at in 0..all.len() {
                let mut wrong = c.clone();
                let slot = match w.gives[at].into {
                    ProgramResultWire::InPlace(at) => w.takes[at as usize].slot,
                    ProgramResultWire::Fresh(slot) => slot,
                };
                let (gone, _) = place(&c.events[0].launches[0].args[slot as usize]).expect("one");
                let writes = &mut wrong.events[0].writes;
                writes.retain(|v| {
                    v.write_units
                        .iter()
                        .chain(&v.cells)
                        .all(|x| x.buffer != gone)
                });
                let still = results_written(&wrong, w);
                assert!(!still[at].1, "{:?}: result {at} is not missed", out.role);
                planted += 1;
            }
        }
    }
    eprintln!(
        "RESULTS {asked} of {asked} lie where their unit writes, of {} programs; {planted} of {planted} planted faults seen",
        seen.len()
    );
    assert!(asked > 0 && planted > 0);
}

/// Prints what the event reads and writes of the picks and the arrays beside them, if the program
/// has any.
fn told_of_the_picks(step: &str, c: &ContractWire, w: &ProgramWire, most: &[i64]) {
    let e = &c.events[0];
    let is = |t: &&ProgramTakesWire| {
        t.array.element == ElementWire::I64 && t.array.shape == [Of::REQUESTS] && t.donated
    };
    for t in w.takes.iter().filter(is) {
        let (b, _) = place(&e.launches[0].args[t.slot as usize]).expect("an address");
        let bytes = |views: &[ViewWire]| -> Vec<String> {
            let of = views
                .iter()
                .filter(|v| v.cells.iter().chain(&v.write_units).any(|x| x.buffer == b));
            let said = |v: &ViewWire| {
                let cells = if v.write_units.is_empty() {
                    &v.cells
                } else {
                    &v.write_units
                };
                match bytes_of(v, cells, b, most) {
                    Some(all) => format!("bytes {all:?}"),
                    None => "the places that a table names".into(),
                }
            };
            of.map(said).collect()
        };
        eprintln!(
            "ACCESS {step}, {} arguments, buffer {} on {:?}: reads {:?}, writes {:?}",
            w.takes.len(),
            b.0,
            t.array.place,
            bytes(&e.reads),
            bytes(&e.writes)
        );
    }
}
