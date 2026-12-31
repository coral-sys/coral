//! The plans of a model with a value that each step makes from the last step's
//! (`coral_test_plans::tiny::carried`): where the builder puts it, what the plans say of it, what
//! the builder refuses, and that `verify_plan` accepts such a plan.
mod draft_writes;
mod draft_tokens;
mod kernel;
mod library_facts;
pub(crate) mod program;
mod prompts;

use coral_test_plans::libraries::LmLibrary;
use coral_runtime_table_checks::staged_facts::{facts_hold, FactScratch, StagedTable, Upload};
use coral_planner_lm::plan::halves::{plans_on_gpus, plans_on_gpus_with_steps_kept, Parallelism};
use coral_planner_lm::plan::frame::{Home, Side};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::{BuildError, PlanRole, Plans};
use coral_plan_ir::data::{AffineData, AssertData, ContractData, OperandData, WordData};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::verify_plan;
use coral_plan_units::unit::{CARRY, GRAPH};
use coral_plan_schema::data::{
    AffineWire, AssertWire, ProofHintWire, LinearWire, LiveWire, OperandWire, PieceWire, PlanWire,
    SrcWire, TargetWire, UnitWire, ValSrcWire, VarWire, ViewWire, WordWire,
};
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire, UnitIxWire};
use coral_plan_schema::kernel::{
    KernelBuild, BuiltWire, KernelCatalogWire, KernelEntryWire, NeedWire, BatchBucketWire,
    StateShapeWire,
};
use coral_plan_schema::select::SelectError;
use coral_plan_schema::token_step::{PromptForm, TokenModel};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::carried::{kernels, model, placement, CHANNELS, CLASSES, SLOTS, TAPS};
use coral_test_plans::tiny::paged::state_ranges;
use vstd::prelude::Ghost;
use std::collections::BTreeSet;

/// A rule that keeps [`kernel::KEPT`] steps of a request in a record, and a store where each
/// request held has as many units beside its own.
const KEEPS: StepsKept = StepsKept {
    width: std::num::NonZeroU64::new(kernel::KEPT).expect("more than none"),
    fresh: Some(SLOTS * kernel::KEPT),
};
/// The units of the store: 1 that is nobody's, one for each request held and one for each row of
/// the one record on its way.
const UNITS: u64 = 1 + SLOTS + 4;
/// The made-up kernel's name.
const MADE_UP: &str = "test/last-step";
/// What makes a kernel.
type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;
/// The bytes of a cell.
const CELL: u64 = 4 * CHANNELS * TAPS;

/// The CPU's kernels for `classes`, with `build` in the place of the convolution's two, for one row
/// a request and for several.
fn with(
    classes: &[BatchBucketWire],
    build: fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>,
) -> KernelCatalogWire {
    let mut all = kernels(classes);
    for e in all
        .entries
        .iter_mut()
        .filter(|e| e.id.starts_with("coral.cpu/short-conv-"))
    {
        *e = KernelEntryWire {
            id: MADE_UP.to_string(),
            build: KernelBuild::Whole(build),
            ..e.clone()
        };
    }
    all
}

fn plans(m: &TokenModel, catalog: &KernelCatalogWire) -> Result<Plans, BuildError> {
    plans_on_gpus(m, &Parallelism::ONE, catalog, &placement())
}

fn built() -> (Plans, NodeIxWire) {
    let (m, state) = model(false).expect("a model");
    (
        plans(&m, &with(&CLASSES, kernel::build)).expect("plans"),
        state,
    )
}

/// The buffer of `home` in plan `q`.
fn home_of(p: &Plans, q: usize, home: &Home) -> BufferIxWire {
    p.plans[q]
        .homes
        .iter()
        .find(|(_, h, _)| h == home)
        .map(|(_, _, b)| *b)
        .expect("the home")
}

/// The stored-value facts of `facts` about node `n`.
fn about<'a>(facts: &'a [AssertWire], n: NodeIxWire) -> Vec<(&'a ViewWire, &'a TargetWire)> {
    let of = |a: &'a AssertWire| {
        if let AssertWire::Stores { view, target } = a {
            Some((view, target))
        } else {
            None
        }
    };
    facts
        .iter()
        .filter_map(of)
        .filter(|(_, t)| t.node.base == n)
        .collect()
}

/// One buffer in every plan, as long as its units, and the pages where they were. A serving plan
/// says at its start that the last step's value lies there, and at its end that its own does.
#[test]
fn the_value_of_the_last_step_has_a_buffer_that_outlives_the_record() {
    let (p, state) = built();
    let home = |q: usize, h: &Home| {
        p.plans[q]
            .homes
            .iter()
            .find(|(_, x, _)| x == h)
            .map(|(_, _, b)| b.0)
    };
    let (store, pages) = (
        home(0, &Home::Pool(2)).expect("the store"),
        home(0, &Home::Pool(1)).expect("the pages"),
    );
    for (q, (plan, out)) in p.deployment.plans.iter().zip(&p.plans).enumerate() {
        assert_eq!(
            (home(q, &Home::Pool(2)), home(q, &Home::Pool(1))),
            (Some(store), Some(pages)),
            "plan {q}"
        );
        let alloc = plan.frame.buffers[store as usize].alloc;
        let tiles = &plan.frame.allocs[alloc as usize].tiles;
        assert_eq!(
            (tiles.len(), tiles[0].constant),
            (1, (UNITS * CELL) as i64),
            "plan {q}"
        );
        assert_eq!(
            plan.frame
                .buffers
                .iter()
                .filter(|b| b.alloc == alloc)
                .count(),
            1,
            "plan {q}: nothing else is there"
        );
        let (entry, exit) = (about(&plan.entry, state), about(&plan.exit, state));
        if !matches!(out.role, PlanRole::Serving(_)) {
            assert_eq!((entry.len(), exit.len()), (0, 0), "plan {q}");
            continue;
        }
        let ([(old, last)], [(new, own)]) = (&entry[..], &exit[..]) else {
            panic!("plan {q}: {entry:?} {exit:?}")
        };
        assert_eq!(
            (old.cells[0].buffer.0, last.group.linear.constant),
            (store, -3),
            "plan {q}"
        );
        assert_eq!(
            (new.cells[0].buffer.0, own.group.linear.constant),
            (store, -2),
            "plan {q}"
        );
    }
}

/// The hints of the port that reads the value of the last step.
fn hints(plan: &PlanWire, state: NodeIxWire) -> Vec<&ProofHintWire> {
    let old = |t: &TargetWire| t.node.base == state && t.group.linear.constant == -3;
    let read = |(u, unit): (u64, &UnitWire)| {
        unit.binding
            .inputs
            .iter()
            .position(old)
            .map(|p| (UnitIxWire(u), p as u64))
    };
    let (reader, at) = (0..)
        .zip(&plan.units)
        .find_map(read)
        .expect("a unit that reads the state");
    let own = |h: &&ProofHintWire| {
        let ProofHintWire::Pieces { unit, port, .. } = h;
        (*unit, *port) == (Some(reader), at)
    };
    plan.hints.iter().filter(own).collect()
}

/// **The plan says where the value of the last step comes from**: whole, from the fact at the
/// record's start. That fact reads the row's words where they are staged and the kernel reads them
/// on the device, so the hint carries the facts that say that the two blocks are equal.
#[test]
fn the_value_of_the_last_step_comes_from_the_records_start() {
    let (p, state) = built();
    for (q, plan) in p.deployment.plans[..CLASSES.len()].iter().enumerate() {
        let rows = hints(plan, state);
        let [ProofHintWire::Pieces { guards, pieces, .. }] = rows[..] else {
            panic!("plan {q}: {rows:?}")
        };
        assert!(guards.is_empty(), "one piece");
        let [PieceWire {
            src: ValSrcWire::Entry(fact),
            facts,
            alias,
            ..
        }] = &pieces[..]
        else {
            panic!("plan {q}: {pieces:?}")
        };
        let AssertWire::Stores { target, .. } = &plan.entry[*fact as usize] else {
            panic!("plan {q}: no stored value")
        };
        assert_eq!(
            (target.node.base, target.group.linear.constant),
            (state, -3),
            "plan {q}"
        );
        assert!(
            !facts.is_empty() && !alias.is_empty(),
            "plan {q}: {facts:?} {alias:?}"
        );
    }
}

/// The same in a class of pieces, whose kernel names the state by the uploaded word of the piece's
/// first row and the fact by the word in the inbox.
#[test]
fn a_pieces_old_state_comes_from_the_records_start() {
    let (m, state) = model(false).expect("a model");
    let p = plans(&m, &with(&[CLASSES[0], PIECES], kernel::build)).expect("plans");
    let rows = hints(&p.deployment.plans[1], state);
    let [ProofHintWire::Pieces { guards, pieces, .. }] = rows[..] else {
        panic!("{rows:?}")
    };
    assert!(guards.is_empty(), "one piece");
    let [PieceWire {
        src: ValSrcWire::Entry(_),
        alias,
        ..
    }] = &pieces[..]
    else {
        panic!("{pieces:?}")
    };
    // The unit, the flag and the first row: three words, each with its equal one.
    assert_eq!(alias.len(), 3, "{alias:?}");
}

/// **What a piece leaves comes from the kernel that stored it row by row**: the source's row is the
/// word in the fact's name, less 1. The words are i32, and the check counts from the least one.
#[test]
fn a_pieces_new_state_comes_from_its_last_row() {
    let (m, state) = model(false).expect("a model");
    let p = plans(&m, &with(&[CLASSES[0], PIECES], kernel::build)).expect("plans");
    let plan = &p.deployment.plans[1];
    let left = |h: &&ProofHintWire| {
        let ProofHintWire::Pieces { unit, port, .. } = h;
        let of = |a: &AssertWire| matches!(a, AssertWire::Stores { target, .. } if target.node.base == state);
        unit.is_none() && of(&plan.exit[*port as usize])
    };
    let rows: Vec<_> = plan.hints.iter().filter(left).collect();
    let [ProofHintWire::Pieces {
        guards,
        pieces,
        port: exit,
        ..
    }] = rows[..]
    else {
        panic!("{rows:?}")
    };
    assert!(guards.is_empty(), "one piece");
    let [PieceWire {
        src: ValSrcWire::Out { .. },
        reindex,
        live,
        alias,
        facts,
    }] = &pieces[..]
    else {
        panic!("{pieces:?}")
    };
    let row = &reindex.sig[0];
    assert_eq!(
        (row.constant, &row.terms[..]),
        (-(1 << 31) - 1, &[(1, VarWire::Dim(3))][..]),
        "the word is the coordinate behind the fact's three"
    );
    // The conclusions of the facts that the hint carries.
    let conclusion = |src: &SrcWire| {
        let SrcWire::Post { unit, event, index } = src else {
            panic!("{src:?}")
        };
        let k = &p.deployment.contracts[plan.units[*unit as usize].contract.0 as usize];
        let AssertWire::AllHold { conclusion, .. } =
            &k.events[*event as usize].int_post[*index as usize]
        else {
            panic!("no fact of words")
        };
        conclusion
    };
    let told: Vec<&AffineWire> = facts.iter().map(conclusion).collect();
    // **The unit's own range, from below and from above**: the kernel reads the table by its fourth
    // coordinate and the fact by its first, and other tables lie in the same block.
    let AssertWire::Stores { view, target } = &plan.exit[*exit as usize] else {
        panic!("no stored value")
    };
    let ranged = |w: &WordWire, sign: i64| told.iter().any(|f| f.words == [(sign, w.clone())]);
    let unit = &view.cells[0].offset.words[0].1;
    assert!(ranged(unit, 1) && ranged(unit, -1), "{unit:?}: {told:?}");
    // Each word of the name is in a fact at the request itself; and both sides read the copy, so no
    // equal words are named.
    let at_own: Vec<&AffineWire> = live.iter().map(|l| told[l.fact as usize]).collect();
    assert!(
        at_own
            .iter()
            .any(|f| f.words.contains(&(1, target.index.words[0].1.clone()))),
        "{at_own:?}"
    );
    let own = |l: &LiveWire| {
        l.map.sig.len() == 1
            && l.map.sig[0].terms == [(1, VarWire::Dim(0))]
            && l.map.sig[0].constant == 0
    };
    assert!(
        live.iter().all(own) && alias.is_empty(),
        "{live:?} {alias:?}"
    );
}

/// The kernel with two more facts of its rows, both true: one that only two requests are in, and
/// one with more coordinates than the fact at the end has.
fn more(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = kernel::build(need)?;
    let facts = &mut b.contract.events[0].int_pre;
    let has_a_row = |a: &&AssertWire| matches!(a, AssertWire::AllHold { conclusion, .. } if conclusion.words.len() == 2 && conclusion.linear.constant == -1);
    let Some(AssertWire::AllHold {
        bounds, conclusion, ..
    }) = facts.iter().find(has_a_row).cloned()
    else {
        return Ok(b);
    };
    let one = |constant| LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    let weaker = |constant, bounds: Vec<LinearWire>| AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards: vec![],
        conclusion: AffineWire {
            linear: one(constant),
            ..conclusion.clone()
        },
    };
    facts.extend([
        weaker(1, vec![one(2)]),
        weaker(2, vec![bounds[0].clone(), one(1), one(1), one(1)]),
    ]);
    Ok(b)
}

/// The kernel without the facts that read where the next piece starts.
fn fewer(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = kernel::build(need)?;
    let next = |a: &AssertWire| matches!(a, AssertWire::AllHold { conclusion, .. } if conclusion.words.iter().any(|(_, w)| w.index.constant == 1));
    b.contract.events[0].int_pre.retain(|a| !next(a));
    Ok(b)
}

/// **A fact that the hint cannot use is left out, and does not cost the hint**; and where no fact
/// reads the word in the name, nothing says that it has a value, and there is no hint.
#[test]
fn a_new_states_hint_takes_the_facts_that_hold_at_the_request() {
    let (m, state) = model(false).expect("a model");
    let live = |build: Build| -> Vec<usize> {
        let p = plans(&m, &with(&[CLASSES[0], PIECES], build)).expect("plans");
        let plan = &p.deployment.plans[1];
        let of = |a: &AssertWire| matches!(a, AssertWire::Stores { target, .. } if target.node.base == state);
        let left = |h: &ProofHintWire| {
            let ProofHintWire::Pieces {
                unit, port, pieces, ..
            } = h;
            (unit.is_none() && of(&plan.exit[*port as usize])).then(|| pieces[0].live.len())
        };
        plan.hints.iter().filter_map(left).collect()
    };
    let honest = live(kernel::build);
    assert_eq!(
        (honest.len(), live(more), live(fewer)),
        (1, honest.clone(), vec![])
    );
}

/// Planted: a port that does not say that the unit it reads is one of the store's, or not from
/// which end on. Nothing else says it at the record's start, so the plan check could not take a
/// hint, and the plan has none.
#[test]
fn a_port_without_its_units_range_gets_no_hint() {
    let (m, state) = model(false).expect("a model");
    let guards = |n: usize| -> Vec<usize> {
        let build: Build = match n {
            1 => |need| cut(need, 1),
            2 => |need| cut(need, 2),
            _ => kernel::build,
        };
        let p = plans(&m, &with(&CLASSES, build)).expect("plans");
        p.deployment.plans[..CLASSES.len()]
            .iter()
            .map(|plan| hints(plan, state).len())
            .collect()
    };
    assert_eq!(
        [guards(3), guards(2), guards(1)],
        [vec![1; 2], vec![0; 2], vec![0; 2]]
    );
}

/// The made-up kernel, whose port of the old value keeps its first `n` guards.
fn cut(need: &NeedWire<'_>, n: usize) -> Result<BuiltWire, &'static str> {
    let mut b = kernel::build(need)?;
    b.contract.inputs[0].view.guards.truncate(n);
    Ok(b)
}

/// **A plan with such a value is accepted**, as a kept state of the library's kind `KeptStates`: a
/// word of the batched request alone finds the value, so it is no value in a page. No other kernel
/// of the plans writes such a value. A port that leaves out one of its guards says something else,
/// and the plans are refused.
#[test]
fn verify_plan_accepts_the_value_of_the_last_step() {
    let (m, _) = model(false).expect("a model");
    let of = |build: Build| -> ReadPlans {
        let mut p: ReadPlans = plans(&m, &with(&CLASSES, build)).expect("plans").into();
        state_ranges(&mut p.deployment);
        p
    };
    let refused = |p: &ReadPlans| {
        verify_plan::<LmLibrary>(&model_of(m.reference.data.clone()), &p.deployment).err()
    };
    let p = of(kernel::build);
    let by_word = |c: &&ContractData| {
        c.outputs
            .iter()
            .flat_map(|o| &o.view.cells)
            .any(|x| !x.offset.words.is_empty())
    };
    let writers: Vec<_> = p
        .deployment
        .contracts
        .iter()
        .filter(by_word)
        .map(|c| c.events[0].launches[0].digest[0])
        .collect();
    assert_eq!(
        writers,
        vec![kernel::DIGEST; CLASSES.len()],
        "the made-up kernel, once a class"
    );
    assert!(refused(&p).is_none(), "{:?}", refused(&p));
    let guards: [Build; 2] = [|need| cut(need, 1), |need| cut(need, 2)];
    for (n, build) in guards.into_iter().enumerate() {
        let why = refused(&of(build));
        assert!(
            matches!(
                why,
                Some(Refusal::Failed {
                    rule: Rule::ReachingDefs,
                    ..
                })
            ),
            "{} guards: {why:?}",
            n + 1
        );
    }
}

/// **A target that keeps more states has the same plans with a longer store**, and `verify_plan`
/// accepts them: 65 units where the records need fewer.
#[test]
fn a_store_with_more_states_than_the_records_need_is_accepted() {
    let (m, _) = model(false).expect("a model");
    let all = with(&CLASSES, kernel::build);
    let [few, many] = [None, Some(65)].map(|recurrent_states| {
        plans_on_gpus(
            &m,
            &Parallelism::ONE,
            &all,
            &Placement {
                recurrent_states,
                ..placement()
            },
        )
        .expect("plans")
    });
    let store = |p: &Plans, q: usize| {
        let frame = &p.deployment.plans[q].frame;
        let of = home_of(p, q, &Home::Pool(2));
        frame.allocs[frame.buffers[of.0 as usize].alloc as usize].tiles[0].constant as u64
    };
    for q in 0..CLASSES.len() {
        assert_eq!(
            (store(&few, q), store(&many, q)),
            (UNITS * CELL, 65 * CELL),
            "plan {q}"
        );
        // What they say differs in one number alone: the last unit that a row may name.
        let [a, b] = [&few, &many].map(|p| {
            let plan = &p.deployment.plans[q];
            let said = format!("{:?}", (&plan.units, &plan.entry, &plan.exit));
            said.split([' ', ','])
                .map(str::to_string)
                .collect::<Vec<_>>()
        });
        assert_eq!(a.len(), b.len(), "plan {q}");
        let other: BTreeSet<_> = a.iter().zip(&b).filter(|(a, b)| a != b).collect();
        assert_eq!(
            other,
            BTreeSet::from([(&(UNITS - 1).to_string(), &64.to_string())]),
            "plan {q}"
        );
    }
    let mut read: ReadPlans = many.into();
    state_ranges(&mut read.deployment);
    let why = verify_plan::<LmLibrary>(&model_of(m.reference.data.clone()), &read.deployment).err();
    assert!(why.is_none(), "{why:?}");
}

/// A class of 4 requests with 8 rows: a prompt's piece beside others.
const PIECES: BatchBucketWire = BatchBucketWire {
    requests: 4,
    tokens: 8,
};

/// **A class with several rows a request has a plan where the kernel's rows go on from each
/// other.** What it says of the state is the same as in the class of one row each, one fact a
/// batched request, but for the name: the piece's first row at the start and its last one at the
/// end.
#[test]
fn a_piece_of_each_request_has_one_fact_a_batched_request() {
    let (m, state) = model(false).expect("a model");
    let p = plans(&m, &with(&[CLASSES[1], PIECES], kernel::build)).expect("plans");
    let [one, piece] = [0, 1].map(|q| {
        let plan = &p.deployment.plans[q];
        let ([(old, first)], [(new, last)]) = (
            &about(&plan.entry, state)[..],
            &about(&plan.exit, state)[..],
        ) else {
            panic!("plan {q}: {:?}", plan.entry)
        };
        (
            (*old).clone(),
            (*first).clone(),
            (*new).clone(),
            (*last).clone(),
        )
    });
    let requests = VarWire::Param(ParamIxWire(2));
    for (v, was, guards) in [(&piece.0, &one.0, 3), (&piece.2, &one.2, 0)] {
        assert_eq!(
            (v.rank, &v.bounds[0].terms[..], v.guards.len()),
            (3, &[(1, requests.clone())][..], guards)
        );
        assert_eq!(
            (v.rank, &v.bounds[1..], v.guards.len()),
            (was.rank, &was.bounds[1..], was.guards.len())
        );
        assert_eq!(
            (v.cells[0].buffer, v.cells[0].width),
            (was.cells[0].buffer, was.cells[0].width)
        );
        // The table lies at another entry of each plan's upload block.
        let by = |v: &ViewWire| v.cells[0].offset.words[0].1.index.terms.clone();
        assert_eq!(
            (by(v), by(was)),
            (vec![(1, VarWire::Dim(0))], vec![(1, VarWire::Dim(0))]),
            "the batched request's word"
        );
    }
    // The copy on the device has the last record's words until the upload.
    let named = |t: &TargetWire, side| {
        let [(1, w)] = &t.index.words[..] else {
            panic!("{t:?}")
        };
        assert_eq!(
            w.buffer,
            home_of(&p, 1, &Home::Block(false, side)),
            "the inbox at the start, the copy at the end"
        );
        assert!(
            t.index.linear.terms.is_empty()
                && t.pin.is_none()
                && w.index.terms == [(1, VarWire::Dim(0))]
        );
        (
            t.group.linear.constant,
            t.index.linear.constant,
            w.index.constant,
        )
    };
    // Entry r of the table at the start, and entry r + 1 at the end.
    let ((from, first, at), (to, last, next)) =
        (named(&piece.1, Side::Inbox), named(&piece.3, Side::Device));
    assert_eq!((from, first, to, last, next - at), (-3, 0, -2, -1, 1));
}

/// **Whether a decode step has a table of picks**: none where prompts go in by pieces, for then
/// each of its rows gives a token. Where a prompt goes in token by token a row may give none.
#[test]
fn a_decode_step_has_picks_where_a_prompt_goes_in_token_by_token() {
    let (m, _) = model(false).expect("a model");
    let classes = [CLASSES[0], CLASSES[1], PIECES];
    let picks = |prompt| -> Vec<bool> {
        let p = plans(
            &TokenModel {
                prompt,
                ..m.clone()
            },
            &with(&classes, kernel::build),
        )
        .expect("plans");
        p.plans[..classes.len()]
            .iter()
            .map(|p| p.has_pick_table)
            .collect()
    };
    assert_eq!(
        (picks(PromptForm::Pieces), picks(PromptForm::OneToken)),
        (vec![false, false, true], vec![true; 3])
    );
}

/// **A rule that keeps up to 4 steps of a request in a record**: a table names the rows that give a
/// token, up to all of them, each request held has five units, and the plan says where the state
/// after each row lies, and which output it comes from. The words of the last three rows start
/// inside the table, not at its start.
#[test]
fn a_state_kept_after_every_row_has_a_fact_and_a_source_for_each() {
    let (m, state) = model(false).expect("a model");
    let class = BatchBucketWire {
        requests: 4,
        tokens: 4 * kernel::KEPT,
    };
    let p = plans_on_gpus_with_steps_kept(
        &m,
        &Parallelism::ONE,
        &with(&[class], kernel::each_row),
        &placement(),
        KEEPS,
    )
    .expect("plans");
    let most = (0, class.tokens as i64);
    assert_eq!(
        (
            p.plans[0].has_pick_table,
            p.deployment.plans[0].frame.params[3]
        ),
        (true, most),
        "every row may give a word"
    );
    let plan = &p.deployment.plans[0];
    let store = home_of(&p, 0, &Home::Pool(2));
    let alloc = plan.frame.buffers[store.0 as usize].alloc;
    let units = 1 + SLOTS * (1 + kernel::KEPT);
    assert_eq!(
        plan.frame.allocs[alloc as usize].tiles[0].constant,
        (units * CELL) as i64
    );
    let left = about(&plan.exit, state);
    let rows: Vec<i64> = left.iter().map(|(_, t)| t.index.linear.constant).collect();
    assert_eq!(rows, [0, 1, 2, 3]);
    let sourced = |i: usize| {
        plan.hints.iter().any(
            |ProofHintWire::Pieces {
                 unit, port, pieces, ..
             }| {
                unit.is_none()
                    && *port == i as u64
                    && matches!(
                        &pieces[..],
                        [PieceWire {
                            src: ValSrcWire::Out { .. },
                            ..
                        }]
                    )
            },
        )
    };
    let of_state = |a: &AssertWire| matches!(a, AssertWire::Stores { target, .. } if target.node.base == state);
    let at: Vec<usize> = (0..plan.exit.len())
        .filter(|i| of_state(&plan.exit[*i]))
        .collect();
    assert_eq!(
        at.iter().map(|i| sourced(*i)).collect::<Vec<_>>(),
        vec![true; 4]
    );
}

type Fault = (i64, Vec<i64>, Vec<i64>);

/// What the engine's check of a record says of a batch in the class of pieces: `starts` are the
/// first rows of its requests, then the row count for those that are not there. It asks each fact
/// that the plan's upload states of these words alone. A refused fact is said by its number and the
/// factors of its words, with the point.
fn judged(starts: [i32; 5], requests: i64) -> Result<(), Fault> {
    let (m, _) = model(false).expect("a model");
    let p: ReadPlans = plans(&m, &with(&[CLASSES[0], PIECES], kernel::build))
        .expect("plans")
        .into();
    let (d, out) = (&p.deployment, &p.plans[1]);
    // The state store's own copy: the attention has another, in the store of pages.
    let table = Home::Shared("starts.1".to_string());
    let (_, _, _, at) = out
        .staged
        .iter()
        .find(|(_, h, _, _)| *h == table)
        .expect("the host stages the starts");
    let (_, _, block) = out
        .homes
        .iter()
        .find(|(_, h, _)| *h == Home::Block(false, Side::Device))
        .expect("the rows' block");
    // The table's own entries of the block.
    let own = |w: &WordData| {
        w.buffer == *block && (*at / 4..*at / 4 + 5).contains(&(w.index.constant as u64))
    };
    let about = |a: &&AssertData| matches!(a, AssertData::AllHold { conclusion, .. } if !conclusion.words.is_empty() && conclusion.words.iter().all(|(_, w)| own(w)));
    let events = d.plans[1]
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let facts: Vec<AssertData> = events
        .flat_map(|e| &e.int_post)
        .filter(about)
        .cloned()
        .collect();
    assert_eq!(
        facts.len(),
        6,
        "each fact that the kernel states of the starts"
    );
    let bytes: Vec<u8> = std::iter::repeat_n(0, *at as usize)
        .chain(starts.iter().flat_map(|w| w.to_le_bytes()))
        .collect();
    let rows = i64::from(starts[4]);
    let params = [
        d.plans[1].frame.params[0].1,
        rows,
        requests,
        0,
        SLOTS as i64,
    ];
    let up = Upload {
        params: &params,
        tables: &[StagedTable {
            buffer: *block,
            offset: 0,
            bytes: &bytes,
        }],
        before: &[],
        needs_proof: &[],
        start: Ghost::assume_new(),
        end: Ghost::assume_new(),
        args: Ghost::assume_new(),
    };
    facts_hold(&facts, &up, &mut FactScratch::new()).map_err(|e| {
        let AssertData::AllHold { conclusion, .. } = &facts[e.fact] else {
            panic!("{e:?}")
        };
        (
            conclusion.linear.constant,
            conclusion.words.iter().map(|(k, _)| *k).collect(),
            e.point,
        )
    })
}

/// **Each live request has a row, or the record is refused.** A request without one would leave no
/// state, and its next step would read an old one. The plan's upload states it, so the engine's
/// check of the record judges the batch. Planted: two requests with starts 0, 1, 1, so the second
/// has none.
#[test]
fn a_batch_with_a_request_without_a_row_is_refused() {
    assert_eq!(judged([0, 1, 2, 2, 2], 2), Ok(()));
    assert_eq!(judged([0, 3, 4, 6, 8], 4), Ok(()));
    // next - own - 1 >= 0, at request 1.
    assert_eq!(judged([0, 1, 1, 1, 1], 2), Err((-1, vec![1, -1], vec![1])));
    // The same words are right for the one request that has a row.
    assert_eq!(judged([0, 1, 1, 1, 1], 1), Ok(()));
    // Rows of nobody, in front and after.
    assert_eq!(judged([1, 2, 3, 3, 3], 2), Err((0, vec![-1], vec![])));
    assert_eq!(judged([0, 1, 2, 3, 3], 2), Err((0, vec![1], vec![])));
}

/// A planted change of such an operand: of its term, or of the body node.
type Change = fn(&mut AffineData, &mut u64);

/// The operands of `p` that go on from the row ahead: the term that says where, and the body node
/// whose value they take.
fn goes_on(p: &mut ReadPlans) -> impl Iterator<Item = (&mut AffineData, &mut u64)> {
    let args = p
        .deployment
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.body)
        .flat_map(|n| &mut n.args);
    args.filter_map(|a| {
        if let OperandData::Carry { cont, body, .. } = a {
            Some((cont, body))
        } else {
            None
        }
    })
}

/// **A plan whose rows go on from each other is accepted**: a record of several requests' pieces,
/// each request from its own old state. Planted: rows that go on from another place. In the first a
/// request's first row takes the state that the last row of the request before it left.
#[test]
fn verify_plan_accepts_a_piece_whose_rows_go_on_in_their_own_request() {
    let (m, _) = model(false).expect("a model");
    let why = |plant: Change| {
        let mut p: ReadPlans = plans(&m, &with(&[CLASSES[0], PIECES], kernel::build))
            .expect("plans")
            .into();
        state_ranges(&mut p.deployment);
        assert_eq!(
            goes_on(&mut p).count(),
            2,
            "the made-up kernel's two operators"
        );
        goes_on(&mut p).for_each(|(cont, body)| plant(cont, body));
        verify_plan::<LmLibrary>(&model_of(m.reference.data.clone()), &p.deployment).err()
    };
    assert_eq!(why(|_, _| {}), None);
    let table: [(&str, Change, &str); 4] = [
        (
            "every row but the first of the call",
            |cont, _| cont.words.clear(),
            CARRY,
        ),
        (
            "a request's first row too",
            |cont, _| cont.linear.constant = 0,
            CARRY,
        ),
        (
            "from the next request's first row on",
            |cont, _| cont.words[0].1.index.constant += 1,
            CARRY,
        ),
        (
            "with the operator's result in place of the state",
            |_, body| *body = 1,
            GRAPH,
        ),
    ];
    for (what, plant, name) in table {
        let why = why(plant);
        assert!(
            matches!(why, Some(Refusal::Failed { rule: Rule::Bindings, cause, .. }) if cause == name),
            "{what}: {why:?}"
        );
    }
}

/// Planted in the kernel of a class of pieces: an operator that reads the store in every row (each
/// of the two), and a state named by the row that the next piece starts with, at the start and at
/// the end.
#[test]
fn a_kernel_whose_rows_do_not_go_on_from_each_other_is_refused() {
    let (m, state) = model(false).expect("a model");
    let why = |build: Build| plans(&m, &with(&[CLASSES[0], PIECES], build)).err();
    let (entry, node) = (MADE_UP.to_string(), state.0);
    let restarts = Some(BuildError::RecurrentWithoutCarry {
        entry: entry.clone(),
        node,
        rows: PIECES,
    });
    let plants: [Build; 2] = [|need| restart(need, 0), |need| restart(need, 1)];
    assert_eq!(plants.map(why), [restarts.clone(), restarts]);
    let misnamed: [Build; 2] = [
        |need| {
            in_pieces(need, |b| {
                b.binding.inputs[0].index.words[0].1.index.constant = 1
            })
        },
        |need| in_pieces(need, |b| b.contract.outputs[0].live[0].linear.constant = 2),
    ];
    let slot = Some(BuildError::SlotKey { entry, node });
    assert_eq!(misnamed.map(why), [slot.clone(), slot]);
}

/// The made-up kernel, with `plant` where the class has pieces.
fn in_pieces(need: &NeedWire<'_>, plant: fn(&mut BuiltWire)) -> Result<BuiltWire, &'static str> {
    let mut b = kernel::build(need)?;
    if need.bucket.tokens > need.bucket.requests {
        plant(&mut b);
    }
    Ok(b)
}

/// The same, whose operator `at` reads the port in every row.
fn restart(need: &NeedWire<'_>, at: usize) -> Result<BuiltWire, &'static str> {
    let plant: fn(&mut BuiltWire) = match at {
        0 => |b| b.contract.body[0].args[0] = OperandWire::Input(0),
        _ => |b| b.contract.body[1].args[0] = OperandWire::Input(0),
    };
    in_pieces(need, plant)
}

/// Planted: a kernel whose store is one number too short.
#[test]
fn buffers_that_do_not_fit_the_store_are_refused() {
    let (m, state) = model(false).expect("a model");
    // One number too short, and no length at all.
    let short = with(&CLASSES, |need| {
        let mut b = kernel::build(need)?;
        b.buffers[0].bytes = b.buffers[0].bytes.map(|n| n - 4);
        Ok(b)
    });
    let silent = with(&CLASSES, |need| {
        let mut b = kernel::build(need)?;
        b.buffers[0].bytes = None;
        Ok(b)
    });
    let store = UNITS * CELL;
    for (kernels, bytes) in [(short, Some(store - 4)), (silent, None)] {
        let entry = MADE_UP.to_string();
        assert_eq!(
            plans(&m, &kernels).err(),
            Some(BuildError::SlotBuffer {
                entry,
                node: state.0,
                bytes,
                region: store
            })
        );
    }
}

/// **A kernel that only reads the value, in the step that made it, is told of its store.** It
/// stands apart from the kernel that makes the value, and the operators after it in the need read
/// pages or nothing.
#[test]
fn a_reader_with_a_kernel_of_its_own_is_told_of_the_store() {
    const READER: &str = "test/reader";
    let (m, _) = model(true).expect("a model");
    let mut all = with(&CLASSES, kernel::build);
    for e in all
        .entries
        .iter_mut()
        .filter(|e| e.id == "coral.cpu/slice-f32")
    {
        let build = |need: &NeedWire<'_>| {
            let store = StateShapeWire {
                unit_stride_bytes: CELL,
                cells_per_unit: 1,
                layer: 0,
                max_requests: SLOTS,
                store: 1,
                units: Some(UNITS),
                steps_read: Some(1),
            };
            Err(if need.state_layout == Some(store) {
                "told of the store"
            } else {
                "told of another store, or of none"
            })
        };
        *e = KernelEntryWire {
            id: READER.to_string(),
            build: KernelBuild::Whole(build),
            ..e.clone()
        };
    }
    let why = plans(&m, &all).err();
    let Some(BuildError::Select { error, .. }) = why else {
        panic!("{why:?}")
    };
    assert_eq!(
        error,
        SelectError::NotBuilt(READER.to_string(), "told of the store")
    );
}

/// Planted: the state of the last step named by the number 0 as "the one row", which is another
/// name than the row's own.
#[test]
fn a_state_named_by_another_index_than_its_row_is_refused() {
    let (m, state) = model(false).expect("a model");
    let folded = with(&CLASSES, |need| {
        let mut b = kernel::build(need)?;
        b.binding.inputs[0].index.linear.terms.clear();
        Ok(b)
    });
    assert_eq!(
        plans(&m, &folded).err(),
        Some(BuildError::SlotKey {
            entry: MADE_UP.to_string(),
            node: state.0
        })
    );
}

/// Planted in the model: a state and a page one number too short, and two layers' values exchanged.
#[test]
fn a_model_whose_regions_are_too_short_or_exchanged_has_no_plan() {
    let (m, _) = model(false).expect("a model");
    let refused = |change: &dyn Fn(&mut TokenModel)| {
        let mut m = m.clone();
        change(&mut m);
        plans(&m, &with(&CLASSES, kernel::build)).err()
    };
    assert_eq!(refused(&|_| {}), None);
    // Each kernel knows its numbers from its operators' words, and finds a unit or a page that is
    // too short for them.
    let why = |r: Option<BuildError>| {
        if let Some(BuildError::Select { error, .. }) = r {
            Some(error)
        } else {
            None
        }
    };
    let unit = why(refused(&|m| m.regions[2].cell_bytes -= 4));
    assert_eq!(
        unit,
        Some(SelectError::NotBuilt(
            MADE_UP.to_string(),
            "a unit of the store is not one value"
        ))
    );
    let page = why(refused(&|m| m.regions[0].cell_bytes -= 4));
    let small = "a page is too small for its rows of keys and values";
    assert_eq!(
        page,
        Some(SelectError::NotBuilt(
            "coral.cpu/keep-rows-f32".to_string(),
            small
        ))
    );
    // The values of the two layers, each with the other's keys, and the attentions as they are:
    // they read another region.
    let kept = m.graph.nodes_read_over_steps();
    let last = |region| {
        *kept
            .iter()
            .rev()
            .find(|n| m.region_of[n.0 as usize] == Some(region))
            .expect("a kept value")
    };
    let (a, b) = (last(0), last(1));
    let exchanged = refused(&|m| m.region_of.swap(a.0 as usize, b.0 as usize));
    assert!(
        matches!(exchanged, Some(BuildError::ReadsAnotherLayer { source, .. }) if source == a.0),
        "{exchanged:?}"
    );
}
