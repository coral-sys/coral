//! **Two plans of one server, held against each other** (`one_array_in_both` of the start's check).
//! The pages are kept from one record to the next, so the programs of the second plan have to name
//! them as the first plan's do. Each lie here is one that the second plan alone tells without a
//! contradiction.
use coral_backend_compiled_fit::plans::check_plans;
use coral_plan_ir::data::{AffineData, ArgData, AssertData, DeploymentData, FrameData, LaunchData};
use coral_plan_ir::terms::linears_eq;
use coral_plan_schema::program::{ProgramArrayWire, ProgramResultWire, ProgramWire};
use std::collections::{BTreeMap, BTreeSet};

/// The launches of plan `plan`.
fn launches_of(d: &DeploymentData, plan: usize) -> Vec<&LaunchData> {
    let units = d.plans[plan].units.iter();
    let events = units.filter_map(|u| d.contracts[u.contract.0 as usize].events.first());
    events.filter_map(|e| e.launches.first()).collect()
}

/// The buffers that the launches of `w` have under pointer `slot`.
fn buffers_under(launches: &[&LaunchData], w: &ProgramWire, slot: u32) -> BTreeSet<u64> {
    let own = launches
        .iter()
        .filter(|l| l.digest[..] == w.text_sha256[..]);
    own.filter_map(|l| match &l.args[slot as usize] {
        ArgData::Ptr { buffer, .. } => Some(buffer.0),
        ArgData::Scalar { .. } | ArgData::Null => None,
    })
    .collect()
}

/// The same bytes in another shape, if the shape can be halved.
fn lay_out_anew(a: &mut ProgramArrayWire) -> bool {
    let [rows, columns, ..] = a.shape.as_mut_slice() else {
        return false;
    };
    if *columns % 2 != 0 {
        return false;
    }
    (*rows, *columns) = (*rows * 2, *columns / 2);
    true
}

/// The programs, where those with a text of `own` have every array in the buffers `pools` in
/// another shape.
fn with_another_shape(
    programs: &[ProgramWire],
    launches: &[&LaunchData],
    own: &BTreeSet<&[u8]>,
    pools: &BTreeSet<u64>,
) -> Vec<ProgramWire> {
    let mut all = programs.to_vec();
    for (w, was) in all.iter_mut().zip(programs) {
        if !own.contains(&was.text_sha256[..]) {
            continue;
        }
        let mut changed = BTreeSet::new();
        for (at, t) in (0u32..).zip(&mut w.takes) {
            let is_pool = !buffers_under(launches, was, t.slot).is_disjoint(pools);
            if is_pool && lay_out_anew(&mut t.array) {
                changed.insert(at);
            }
        }
        for g in &mut w.gives {
            if matches!(g.into, ProgramResultWire::InPlace(at) if changed.contains(&at)) {
                lay_out_anew(&mut g.array);
            }
        }
    }
    all
}

/// The buffers of a term's words.
fn words_of(term: &AffineData) -> impl Iterator<Item = u64> + '_ {
    term.words.iter().map(|(_, word)| word.buffer.0)
}

/// The buffers that a fact reads or stores, and those whose words only say where its value lies or
/// whether it counts.
fn shown_and_guides(fact: &AssertData) -> (Vec<u64>, Vec<u64>) {
    match fact {
        AssertData::Stores { view, .. } => {
            let offsets = view.cells.iter().map(|c| &c.offset);
            (
                view.cells.iter().map(|c| c.buffer.0).collect(),
                offsets.chain(&view.guards).flat_map(words_of).collect(),
            )
        }
        AssertData::AllHold {
            guards,
            conclusion: value,
            ..
        }
        | AssertData::Distinct { guards, value, .. } => {
            let all = guards.iter().chain([value]);
            (all.flat_map(words_of).collect(), vec![])
        }
        AssertData::Apart { left, right } => {
            let sides = [left, right].into_iter();
            let all = sides.flat_map(|s| s.guards.iter().chain([&s.value]));
            (all.flat_map(words_of).collect(), vec![])
        }
    }
}

/// Whether two frames have one buffer under number `b`, as the plan verifier compares them.
fn is_same_buffer(f: &FrameData, g: &FrameData, b: u64) -> bool {
    let own = |f: &FrameData| {
        f.buffers
            .get(b as usize)
            .map(|x| (x.alloc, x.first, x.count))
    };
    let (Some(x), Some(y)) = (own(f), own(g)) else {
        return false;
    };
    let (s, t) = (&f.allocs[x.0 as usize], &g.allocs[x.0 as usize]);
    x == y && s.device == t.device && linears_eq(&s.tiles, &t.tiles)
}

/// **The kept buffers of the two plans of which only the words of a stored fact speak**. No value
/// lies there and no other fact reads them, so the engine shows nothing of their address.
pub fn guides_alone(d: &DeploymentData) -> BTreeSet<(usize, u64)> {
    let mut all = BTreeSet::new();
    for q in 0..2 {
        let (mut shown, mut guides) = (BTreeSet::new(), BTreeSet::new());
        for plan in &d.plans {
            for fact in &plan.entry {
                let (values, words) = shown_and_guides(fact);
                let same = |b: &u64| is_same_buffer(&plan.frame, &d.plans[q].frame, *b);
                shown.extend(values.into_iter().filter(same));
                guides.extend(words.into_iter().filter(same));
            }
        }
        let alone: BTreeSet<u64> = guides.difference(&shown).copied().collect();
        println!(
            "  KEPT plan {q}: {} buffers; {} guide a stored fact, {} of them alone: {alone:?}",
            shown.union(&guides).count(),
            guides.len(),
            alone.len()
        );
        all.extend(alone.into_iter().map(|b| (q, b)));
    }
    all
}

/// Asks each lie, and gives what is wrong: one that the start takes, or one that is refused by
/// another word.
pub fn wrong_between_plans(d: &DeploymentData, programs: &[ProgramWire]) -> Vec<String> {
    let launches = launches_of(d, 1);
    let texts = |all: &[&LaunchData]| -> BTreeSet<Vec<u8>> {
        all.iter().map(|l| l.digest.clone()).collect()
    };
    let (first, second) = (texts(&launches_of(d, 0)), texts(&launches));
    let own: BTreeSet<&[u8]> = second.difference(&first).map(Vec::as_slice).collect();
    let nothing = || "two plans: no kept array could be asked".to_string();
    // Of some steps alone: the first plan has to contradict the second, and its program is not
    // here.
    if !programs.iter().any(|w| first.contains(&w.text_sha256[..])) {
        return vec![nothing()];
    }
    // The buffers of the arrays that are taken for good, by their shape.
    let mut pools: BTreeMap<&Vec<u64>, BTreeSet<u64>> = BTreeMap::new();
    for w in programs {
        for t in w.takes.iter().filter(|t| t.donated) {
            let under = buffers_under(&launches, w, t.slot);
            pools.entry(&t.array.shape).or_default().extend(under);
        }
    }
    let mut alone = d.clone();
    alone.plans = vec![d.plans[1].clone()];
    let (mut asked, mut wrong) = (0, vec![]);
    for (shape, pools) in &pools {
        let all = with_another_shape(programs, &launches, &own, pools);
        if all == programs {
            continue;
        }
        let all: Vec<&ProgramWire> = all.iter().collect();
        if let Err(why) = check_plans(&alone, &all) {
            wrong.push(format!(
                "kept {shape:?} anew: the second plan alone: {why:?}"
            ));
            continue;
        }
        asked += 1;
        let said = check_plans(d, &all).map_err(|e| (e.plan, format!("{:?}", e.why)));
        println!("  TWO PLANS kept {shape:?} in another shape in the second plan: {said:?}");
        if said != Err((1, "OtherPlan".into())) {
            wrong.push(format!("kept {shape:?} anew in the second plan: {said:?}"));
        }
    }
    if asked == 0 {
        wrong.push(nothing());
    }
    wrong
}
