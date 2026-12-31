//! A plan that keeps the state after each row of a request, through `verify_plan`: the made-up
//! kernel says of its table what the kernel library's contracts over draft tokens say, and the plan
//! is accepted. Two faults that the check of a unit alone does not see are refused by the checks
//! after it: a write that is not held to the rows that a request has, and a state that no output
//! stores.
use super::*;
use coral_plan_ir::data::{ProofHint, OutputData, ValSrcData, ViewData};
use coral_plan_ir::ids::UnitIx;
use coral_plan_ir::refusal::Site;
use coral_plan_dataflow::kept_states::CAUSE_STATE_WRITE;
use coral_plan_dataflow::reindex_words_x::CAUSE_WORDS_UNMATCHED;
use coral_plan_dataflow::values_src::CAUSE_WORD_READ;
use coral_plan_schema::data::{CellWire, FamilyWire, OutputWire, WordKindWire};

fn lin(constant: i64, terms: &[(i64, VarWire)]) -> LinearWire {
    LinearWire {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

fn dim(d: u64) -> VarWire {
    VarWire::Dim(d)
}

/// The buffer of `b` with this role.
fn role(b: &BuiltWire, name: &str) -> BufferIxWire {
    b.buffers
        .iter()
        .find(|r| r.role == name)
        .map(|r| r.buffer)
        .expect("the made-up kernel's table")
}

fn word(buffer: BufferIxWire, index: LinearWire) -> WordWire {
    WordWire {
        buffer,
        index,
        kind: WordKindWire::I32,
    }
}

/// `STEP` words a request in the kernel's table; row `j` of a request has its state at the place
/// that word `STEP r + j` names.
const STEP: i64 = kernel::KEPT as i64;

/// [`kernel::each_row`] in the form of the library's contracts: a row that a request has, has a
/// place of 1 or more; no two places of 1 or more are one; a request has [`STEP`] rows at most; and
/// write `j` is of the requests that have a row `j`.
pub(super) fn in_form(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = kernel::each_row(need)?;
    let (to, starts) = (role(&b, "to"), role(&b, "starts"));
    let start = |more, d| word(starts, lin(more, &[(1, dim(d))]));
    // `starts[r + 1] - starts[r]` and a linear part.
    let rows = |linear| AffineWire {
        linear,
        words: vec![(1, start(1, 0)), (-1, start(0, 0))],
    };
    let each = |constant| {
        let index = lin(0, &[(STEP, dim(0)), (1, dim(1))]);
        AffineWire {
            linear: lin(constant, &[]),
            words: vec![(1, word(to, index))],
        }
    };
    let event = &mut b.contract.events[0];
    let old = event
        .int_pre
        .iter()
        .find_map(|a| {
            if let AssertWire::Apart { right, .. } = a {
                Some(right.clone())
            } else {
                None
            }
        })
        .ok_or("no fact on the old states")?;
    let requests = old.bounds[0].clone();
    event
        .int_pre
        .retain(|a| !matches!(a, AssertWire::Distinct { .. } | AssertWire::Apart { .. }));
    let all = || vec![requests.clone(), lin(STEP, &[])];
    let given = AssertWire::AllHold {
        rank: 2,
        bounds: all(),
        guards: vec![rows(lin(-1, &[(-1, dim(1))]))],
        conclusion: each(-1),
    };
    let differ = AssertWire::Distinct {
        rank: 2,
        bounds: all(),
        guards: vec![each(-1)],
        value: each(0),
    };
    let most = AffineWire {
        linear: lin(STEP, &[]),
        words: vec![(-1, start(1, 0)), (1, start(0, 0))],
    };
    let most = AssertWire::AllHold {
        rank: 1,
        bounds: vec![requests.clone()],
        guards: vec![],
        conclusion: most,
    };
    event.int_pre.extend([given, differ, most]);
    // No state goes to a place that a request starts from: one fact for each of a request's words,
    // since a side has one coordinate.
    event.int_pre.extend((0..STEP).map(|j| {
        let of = |constant| AffineWire {
            linear: lin(constant, &[]),
            words: vec![(1, word(to, lin(j, &[(STEP, dim(0))])))],
        };
        let left = FamilyWire {
            rank: 1,
            bounds: vec![requests.clone()],
            guards: vec![of(-1)],
            value: of(0),
        };
        AssertWire::Apart {
            left,
            right: old.clone(),
        }
    }));
    for w in event.writes.iter_mut() {
        let names = |c: &CellWire| c.offset.words.iter().find(|(_, w)| w.buffer == to).cloned();
        if let Some((_, place)) = w.write_units.first().and_then(names) {
            w.guards.push(rows(lin(-1 - place.index.constant, &[])));
        }
    }
    Ok(b)
}

/// Changes the read plans, and says a `T` of what it changed.
type Plant<T> = fn(&mut ReadPlans) -> T;

/// What `verify_plan` says of the plan over `build`, one record of 4 requests with up to 4 rows
/// each, after `plant`; and what `plant` says, which is where the plan is wrong.
fn verdict<T>(build: Build, plant: Plant<T>) -> Result<(Option<Refusal>, T), BuildError> {
    let (m, _) = model(false).expect("a model");
    let class = BatchBucketWire {
        requests: 4,
        tokens: 4 * kernel::KEPT,
    };
    let mut p: ReadPlans = plans_on_gpus_with_steps_kept(
        &m,
        &Parallelism::ONE,
        &with(&[class], build),
        &placement(),
        KEEPS,
    )?
    .into();
    state_ranges(&mut p.deployment);
    let place = plant(&mut p);
    Ok((
        verify_plan::<LmLibrary>(&model_of(m.reference.data.clone()), &p.deployment).err(),
        place,
    ))
}

/// The refusal of the value rule at `site`.
fn refused(cause: &'static str, site: Site, values: Vec<i64>) -> Option<Refusal> {
    Some(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

/// The made-up kernel's contract in the read plans, and its number.
fn made_up(p: &mut ReadPlans) -> (usize, &mut ContractData) {
    let mine = |c: &ContractData| c.events[0].launches[0].digest[0] == kernel::DIGEST;
    p.deployment
        .contracts
        .iter_mut()
        .enumerate()
        .find(|(_, c)| mine(c))
        .expect("the made-up kernel")
}

/// The one unit that runs the made-up kernel.
fn its_unit(p: &mut ReadPlans) -> Site {
    let (n, _) = made_up(p);
    let mut all = (0..).zip(&p.deployment.plans).flat_map(|(q, plan)| {
        let runs = (0..)
            .zip(&plan.units)
            .filter(move |(_, u)| u.contract.0 as usize == n);
        runs.map(move |(u, _)| Site {
            plan: Some(q),
            unit: Some(UnitIx(u)),
            ..Site::none()
        })
    });
    let (Some(site), None) = (all.next(), all.next()) else {
        panic!("not one unit of the made-up kernel")
    };
    site
}

/// The write of the state after row `j` without its guard: a request with fewer rows would store by
/// a word that names no place of its own. A plan has its writes in an order of its own, so the
/// write is found by its word, `STEP r + j` after the first of the four. Says the unit that writes.
fn unguarded(p: &mut ReadPlans, j: i64) -> Site {
    let (_, c) = made_up(p);
    let word = |v: &ViewData| {
        Some(
            v.write_units
                .first()?
                .offset
                .words
                .first()?
                .1
                .index
                .constant,
        )
    };
    let first = c.events[0]
        .writes
        .iter()
        .filter_map(word)
        .min()
        .expect("a write by a word");
    let mut mine = c.events[0]
        .writes
        .iter_mut()
        .filter(|v| word(v) == Some(first + j));
    let (Some(write), None) = (mine.next(), mine.next()) else {
        panic!("not one write of row {j}")
    };
    assert_eq!(write.guards.len(), 1, "a guard to take away");
    write.guards.clear();
    its_unit(p)
}

#[test]
fn verify_plan_accepts_a_state_kept_after_each_row() {
    assert_eq!(verdict(in_form, |_| {}), Ok((None, ())));
}

/// **A write that does not say that the request has the row is refused**, for each of the four
/// rows, by the check of the states' writes, at event 0 of the unit that writes: the check of the
/// unit takes it.
#[test]
fn a_write_for_a_row_that_a_request_may_not_have_is_refused() {
    let plants: [Plant<Site>; 4] = [
        |p| unguarded(p, 0),
        |p| unguarded(p, 1),
        |p| unguarded(p, 2),
        |p| unguarded(p, 3),
    ];
    for (row, plant) in plants.into_iter().enumerate() {
        let (why, unit) = verdict(in_form, plant).expect("a plan");
        assert_eq!(why, refused(CAUSE_STATE_WRITE, unit, vec![0]), "row {row}");
    }
}

/// The kernel without the output of the state after row `gone`, and with all four writes.
fn three(need: &NeedWire<'_>, gone: i64) -> Result<BuiltWire, &'static str> {
    let mut b = in_form(need)?;
    let of = |o: &OutputWire| o.live.last().map(|a| a.linear.constant);
    let at = b
        .contract
        .outputs
        .iter()
        .position(|o| of(o) == Some(gone))
        .ok_or("no output of that row")?;
    b.contract.outputs.remove(at);
    b.binding.outputs.remove(at);
    Ok(b)
}

/// Takes the output of the state after row `gone` out of the kernel in a plan that goes on to say
/// all four states at its end. The hint of that state's fact goes, or names the output `to`. Says
/// the fact.
fn lost(p: &mut ReadPlans, gone: i64, to: Option<u64>) -> Site {
    let (n, c) = made_up(p);
    let of = |o: &OutputData| (o.live.len() == 2).then(|| o.live[1].linear.constant);
    let at = c
        .outputs
        .iter()
        .position(|o| of(o) == Some(gone))
        .expect("the output of that row");
    c.outputs.remove(at);
    let mut facts = vec![];
    for (q, plan) in (0..).zip(&mut p.deployment.plans) {
        let mine: Vec<u64> = (0..)
            .zip(&plan.units)
            .filter(|(_, u)| u.contract.0 as usize == n)
            .map(|(i, _)| i)
            .collect();
        plan.units
            .iter_mut()
            .filter(|u| u.contract.0 as usize == n)
            .for_each(|u| drop(u.binding.outputs.remove(at)));
        plan.hints.retain_mut(
            |ProofHint::Pieces {
                 unit: reader,
                 port,
                 pieces,
                 ..
             }| {
                let mut stays = true;
                for piece in pieces {
                    let ValSrcData::Out { unit, output } = &mut piece.src else {
                        continue;
                    };
                    if !mine.contains(&unit.0) || *output < at as u64 {
                        continue;
                    }
                    if *output > at as u64 {
                        *output -= 1;
                        continue;
                    }
                    facts.push(Site {
                        plan: Some(q),
                        unit: *reader,
                        port: Some(*port),
                        ..Site::none()
                    });
                    match to {
                        Some(to) => *output = to,
                        None => stays = false,
                    }
                }
                stays
            },
        );
    }
    let [fact] = facts[..] else {
        panic!("not one read of that output: {facts:?}")
    };
    assert_eq!(fact.unit, None, "a fact of the plan's end");
    fact
}

/// **A state that no output stores is refused.** The unit's check takes a kernel with three outputs
/// of the four. A plan that says three states at its end does not fit the kernel's four words a
/// request; and one that says all four has one without a source, also where its hint names the
/// output of another row.
#[test]
fn a_state_that_no_output_stores_is_refused() {
    let builds: [Build; 2] = [|n| three(n, 0), |n| three(n, 3)];
    for (n, build) in builds.into_iter().enumerate() {
        let (why, unit) = verdict(build, its_unit).expect("a plan");
        assert_eq!(why, refused(CAUSE_STATE_WRITE, unit, vec![0]), "{n}");
    }
    // The check of a hint's piece says which piece, the first; the check of a fact without a hint
    // has none to say.
    let plants: [(Plant<Site>, &'static str, Vec<i64>); 4] = [
        (|p| lost(p, 0, None), CAUSE_WORD_READ, vec![]),
        (|p| lost(p, 3, None), CAUSE_WORD_READ, vec![]),
        (|p| lost(p, 0, Some(1)), CAUSE_WORDS_UNMATCHED, vec![0]),
        (|p| lost(p, 3, Some(0)), CAUSE_WORDS_UNMATCHED, vec![0]),
    ];
    for (n, (plant, cause, values)) in plants.into_iter().enumerate() {
        let (why, fact) = verdict(in_form, plant).expect("a plan");
        assert_eq!(
            why,
            refused(cause, fact, values),
            "{n}: at the fact of that state"
        );
    }
}
