//! A GPU's read of the step's tokens (`card_rows`): the plans of the parent file, whose reading
//! unit has tokens `C` to `C + own` of the step. Its read is said as the step's, so the honest plan
//! gets as far as the step's own does, and each lying one is refused.
use super::*;
use coral_plan_ir::terms::view_eq;
use coral_plan_dataflow::card_rows::found::{CardTokensData, CAUSE_CARD_COUNT, CAUSE_CARD_READ};
use coral_plan_dataflow::card_rows::unit::say_unit;
use coral_plan_dataflow::fact_spans::build_card_spans;

/// The reading unit's first token of the step.
const C: i64 = 2;
/// The parameter that says how many tokens it has.
const OWN: u64 = 3;

/// Unit 1 said as the step's, by the spans that a check builds once a plan.
fn said(d: &DeploymentData) -> Option<(ContractData, BindingData, CardTokensData)> {
    say_unit(d, 0, 1, &build_card_spans(d, 0, &mut 0), &mut 0)
}

/// `l` with `t + by` for the token `t`.
fn from_token(l: &mut LinearData, by: i64) {
    l.constant += by
        * l.terms
            .iter()
            .filter(|(_, v)| matches!(v, D(0)))
            .map(|(k, _)| *k)
            .sum::<i64>();
}

/// `a` with `t + by` for the token, in the places of its table words too.
fn moved(a: &mut AffineData, by: i64) {
    from_token(&mut a.linear, by);
    for (_, w) in &mut a.words {
        from_token(&mut w.index, by);
    }
}

fn read_of(d: &mut DeploymentData) -> &mut ViewData {
    &mut d.contracts[1].inputs[0].view
}

/// That tokens `c` to `c + own` are tokens of the step.
fn rows_fact(c: i64) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(lin(-c, vec![(1, P(N)), (-1, P(OWN))]), vec![]),
    }
}

/// `d`, whose reading unit has the tokens of one GPU. It states the facts that are of requests
/// alone; those of the step's tokens it finds where the plan starts.
fn of_a_card(d: DeploymentData) -> DeploymentData {
    from_token_on(d, C)
}

/// The same, from token `c` on.
fn from_token_on(mut d: DeploymentData, c: i64) -> DeploymentData {
    let k = &mut d.contracts[1];
    let v = &mut k.inputs[0].view;
    v.bounds[0] = lin(0, vec![(1, P(OWN))]);
    v.guards.iter_mut().for_each(|g| moved(g, c));
    v.cells.iter_mut().for_each(|x| moved(&mut x.offset, c));
    k.items = aff(lin(0, vec![(1, P(OWN))]), vec![]);
    let of_requests = |f: &AssertData| !matches!(f, AssertData::AllHold { bounds, .. } if linear_eq(&bounds[0], &lin(0, vec![(1, P(N))])));
    let stated = std::mem::take(&mut k.events[0].int_pre);
    let p = &mut d.plans[0];
    p.frame.params.push((0, 6));
    p.entry.push(rows_fact(c));
    let u = &mut p.units[1];
    let from = u.int_srcs.pop().map_or(vec![], |e| e.srcs);
    let (facts, srcs) = stated
        .into_iter()
        .zip(from)
        .filter(|(f, _)| of_requests(f))
        .unzip();
    k.events[0].int_pre = facts;
    u.int_srcs = vec![EventFactSourcesData { srcs }];
    u.binding.item_group = aff(lin(-2, vec![]), vec![]);
    u.binding.item_index = aff(lin(c, vec![(1, D(0))]), vec![]);
    let t = &mut u.binding.inputs[0];
    for a in [&mut t.group, &mut t.index, &mut t.element] {
        moved(a, c);
    }
    d
}

fn plain(g: Geo) -> DeploymentData {
    of_a_card(plan_with(g, read_view(g), write_view(g), served_facts()))
}

/// The GPU's own table of how many blocks of `k` places are closed at each of its tokens.
const OWN_CLOSED: u64 = 6;

/// The plan of `packed`, whose reading unit counts the closed blocks in a table of its own:
/// `changed` says how the unit states the two facts by which the count is taken out.
fn counted(g: Geo, k: i64, changed: fn(&mut Vec<AssertData>)) -> DeploymentData {
    let mut d = of_a_card(packed(g, k));
    // The step's read has no count: the place of a member is up to the token's own.
    carried(&mut d).truncate(5);
    let own = || word(OWN_CLOSED, 0, 0, WordKindData::I32);
    read_of(&mut d).guards[2] = aff(lin(-1, vec![(-1, D(1))]), vec![(1, own())]);
    let rows = lin(0, vec![(1, P(OWN))]);
    let AssertData::AllHold {
        rank,
        mut bounds,
        mut guards,
        mut conclusion,
    } = closed_fact(k)
    else {
        unreachable!("a fact over all")
    };
    bounds[0] = rows.clone();
    guards.iter_mut().for_each(|g| moved(g, C));
    moved(&mut conclusion, C);
    conclusion.words[2].1 = own();
    let mut facts = vec![
        each(rows, aff(lin(0, vec![]), vec![(1, own())])),
        AssertData::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        },
    ];
    changed(&mut facts);
    let p = &mut d.plans[0];
    p.frame.allocs.push(AllocData {
        device: 0,
        tiles: vec![lin(64, vec![])],
    });
    p.frame.buffers.push(BufferData {
        alloc: OWN_CLOSED,
        first: 0,
        count: 1,
    });
    let first = p.entry.len() as u64;
    p.units[1].int_srcs = vec![EventFactSourcesData {
        srcs: (first..first + facts.len() as u64)
            .map(SrcData::Entry)
            .collect(),
    }];
    p.entry.extend(facts.iter().cloned());
    d.contracts[1].events[0].int_pre = facts;
    d
}

#[test]
fn a_gpus_reads_reach_the_link_check_as_the_steps_do() {
    for g in BOTH {
        assert_eq!(check(&plain(g)), failed(CAUSE_LINK_UNSHOWN));
        assert_eq!(
            check(&of_a_card(windowed(g))),
            failed(CAUSE_LINK_UNSHOWN),
            "behind a window"
        );
        for k in PACKED {
            assert_eq!(
                check(&counted(g, k, |_| ())),
                failed(CAUSE_LINK_UNSHOWN),
                "a count of its own, k = {k}"
            );
        }
    }
}

/// Planted: the unit counts blocks in a table of its own, and one of the two facts that tie it to
/// the step's tables is not stated, or speaks of other requests.
#[test]
fn a_count_that_no_fact_ties_to_the_step_is_refused() {
    let without: [fn(&mut Vec<AssertData>); 4] = [
        |f| f.clear(),
        |f| drop(f.remove(0)),
        |f| drop(f.remove(1)),
        |f| {
            let AssertData::AllHold { bounds, .. } = &mut f[1] else {
                unreachable!("a fact over all")
            };
            bounds[1] = lin(1, vec![]);
        },
    ];
    for g in BOTH {
        for (n, one) in without.into_iter().enumerate() {
            assert_eq!(
                check(&counted(g, 4, one)),
                refused(CAUSE_CARD_COUNT, vec![C]),
                "{n}"
            );
        }
    }
}

/// Planted: a bound of another coordinate counts the unit's tokens, so the read has no form with
/// the token moved.
#[test]
fn a_read_whose_token_cannot_be_moved_is_refused() {
    for g in BOTH {
        let mut d = plain(g);
        read_of(&mut d).bounds[1].terms.push((1, D(0)));
        assert_eq!(check(&d), refused(CAUSE_CARD_READ, vec![C]));
    }
}

/// **The lying servers** of the attention by rows: each reads other places than its name says, or
/// tokens that nobody says are the step's.
#[test]
fn a_lying_gpus_read_is_refused() {
    type Lie = fn(&mut DeploymentData);
    let lies: [(&str, Lie); 5] = [
        ("the pages of the text of one token further", |d| {
            for g in &mut read_of(d).guards[..2] {
                moved(g, 1);
            }
        }),
        ("one position more of the text", |d| {
            read_of(d).guards[2].linear.constant += 1;
        }),
        ("all tokens that it has room for, live or not", |d| {
            read_of(d).bounds[0] = lin(6, vec![]);
        }),
        ("one token more than are the step's", |d| {
            *d.plans[0].entry.last_mut().expect("the fact") = rows_fact(C - 1);
        }),
        ("tokens that nobody says are the step's", |d| {
            drop(d.plans[0].entry.pop());
        }),
    ];
    for g in BOTH {
        for (what, lie) in lies {
            let mut d = plain(g);
            lie(&mut d);
            assert_eq!(check(&d), failed(CAUSE_NEW_ROWS_FORM), "{what}");
        }
        let mut first = of_a_card(windowed(g));
        for g in &mut read_of(&mut first).guards {
            for (_, w) in g.words.iter_mut().filter(|(_, w)| w.buffer.0 == LOW) {
                w.index.constant += 1;
            }
        }
        assert_eq!(
            check(&first),
            refused(CAUSE_WINDOW_READ_FORM, vec![]),
            "the first position of one token further"
        );
        let high = counted(g, 4, |f| {
            let AssertData::AllHold { conclusion, .. } = &mut f[1] else {
                unreachable!("a fact over all")
            };
            conclusion.linear.constant += 4;
        });
        assert_eq!(
            check(&high),
            failed(CAUSE_NEW_ROWS_FORM),
            "a count that may be one too high"
        );
    }
}

/// **A GPU's unit, said as the step's, reads and names what the step's own unit does**, over all
/// tokens of the step.
#[test]
fn a_gpus_unit_is_said_as_the_steps() {
    for g in BOTH {
        for step in [
            plan_with(g, read_view(g), write_view(g), served_facts()),
            windowed(g),
        ] {
            let (k, b, x) = said(&of_a_card(step.clone())).expect("a unit");
            assert_eq!((x.c, x.own.0, x.step.0), (C, OWN, N));
            assert!(view_eq(
                &k.inputs[0].view,
                &step.contracts[1].inputs[0].view
            ));
            let (name, own) = (&b.inputs[0], &step.plans[0].units[1].binding.inputs[0]);
            for (a, b) in [
                (&name.group, &own.group),
                (&name.index, &own.index),
                (&name.element, &own.element),
                (&b.item_index, &aff(lin(0, vec![(1, D(0))]), vec![])),
                (&k.items, &aff(lin(0, vec![(1, P(N))]), vec![])),
            ] {
                assert!(affine_eq(a, b));
            }
        }
    }
}

/// A port that is no read of the unit's own tokens stays as it is, and only if its name does: so a
/// unit with such a port is not said as the step's, and is asked as it stands.
#[test]
fn a_unit_with_a_port_of_other_tokens_is_not_said_as_the_steps() {
    for g in BOTH {
        let mut first = from_token_on(windowed(g), 0);
        assert!(said(&first).is_some(), "the first GPU");
        read_of(&mut first).bounds[0] = lin(0, vec![(1, P(N))]);
        assert!(said(&first).is_none(), "the first GPU, over all tokens");
        let mut d = of_a_card(windowed(g));
        read_of(&mut d).bounds[0] = lin(6, vec![]);
        assert!(
            said(&d).is_none(),
            "a view that stays beside a name that is moved"
        );
        let mut whole = plan_with(g, read_view(g), write_view(g), served_facts());
        whole.plans[0].frame.params.push((0, 6));
        assert!(said(&whole).is_none(), "a unit with all tokens");
    }
}
