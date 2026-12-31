//! What a step that keeps a state after each proposed token asks of the units that its requests
//! write is a law of its writer, and a fact that asks a little more is not. The numbers are those
//! of Qwen3.6's convolution over proposed tokens on an H100, in its plan for 8 requests.
use super::super::record_check::InboxPart;
use super::super::record_uploads::BlockUpload;
use super::super::record_write_states::StateWritePlan;
use super::apart_laws::is_apart;
use super::guarded::is_guarded;
use super::list_laws::StartsAt;
use super::many::ManyPlan;
use super::many_laws::{many_aparts, many_guarded, many_pairs};
use super::pairs_laws::is_pairs;
use super::state_laws::StatePlan;
use coral_plan_ir::data::{AffineData, AssertData, FamilyData, LinearData, VarData, WordData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData::I32;

const DEV: BufferIx = BufferIx(1);
/// The batched requests of the class, and the units that each may write.
const REQUESTS: u32 = 8;
const KEEPS: i64 = 4;
/// The parameter that says how many batched requests run.
const LIVE: u64 = 2;
/// Each table's first word: the units that are read, those that are written, and the starts.
const FROM: i64 = 256;
const TO: i64 = 320;
const STARTS: i64 = 448;

/// The first of the words that say whether a request has a state before it.
const HAS: i64 = 384;

/// Whether one of the store's laws gives the fact.
fn is_law(a: &AssertData) -> bool {
    law_with(a, false)
}

/// The same, for a plan that also takes pieces of prompts (`pieces`) beside requests with proposed
/// tokens.
fn law_with(a: &AssertData, pieces: bool) -> bool {
    let at = |word: i64| 4 * word as usize;
    let w = StateWritePlan {
        store: 0,
        from_at: at(FROM),
        to_at: at(TO),
        cell_at: None,
        kind: I32,
        has_at: at(HAS),
        has_kind: I32,
        starts_at: Some((at(STARTS), I32)),
        cut_at: None,
        requests: REQUESTS,
        keeps: KEEPS as u32,
    };
    let of = StatePlan {
        w,
        params: 4,
        live: LIVE,
        most: 176,
        had: true,
        still: false,
    };
    let k = ManyPlan {
        of,
        starts: StartsAt {
            at: at(STARTS),
            kind: I32,
            requests: REQUESTS,
        },
        pieces,
    };
    let part = InboxPart {
        buffer: BufferIx(9),
        start: 0,
        end: 4 * 640,
    };
    let u = BlockUpload {
        unit: 0,
        contract: 0,
        part,
        slot: BufferIx(2),
        dev: DEV,
        from: vec![],
        like: None,
    };
    many_guarded(&k).iter().any(|l| is_guarded(a, l, &u))
        || many_pairs(&k).iter().any(|l| is_pairs(a, l, &u))
        || many_aparts(&k).iter().any(|l| is_apart(a, l, &u))
}

fn linear(constant: i64, terms: &[(i64, VarData)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

/// As many batched requests as run.
fn live() -> LinearData {
    linear(0, &[(1, VarData::Param(ParamIx(LIVE)))])
}

/// `sum` plus the words `of`, each given by its weight and its index.
fn words(sum: LinearData, of: &[(i64, LinearData)]) -> AffineData {
    let word = |(k, index): &(i64, LinearData)| {
        (
            *k,
            WordData {
                buffer: DEV,
                index: index.clone(),
                kind: I32,
            },
        )
    };
    AffineData {
        linear: sum,
        words: of.iter().map(word).collect(),
    }
}

/// Word `d1` of request `d0` in the table of written units, plus `less`.
fn unit(less: i64) -> AffineData {
    words(
        linear(less, &[]),
        &[(
            1,
            linear(TO, &[(KEEPS, VarData::Dim(0)), (1, VarData::Dim(1))]),
        )],
    )
}

/// Request `d0` runs a step `d1 + beside`: not below 0 where it does.
fn step(beside: i64) -> AffineData {
    let start = |next| linear(STARTS + next, &[(1, VarData::Dim(0))]);
    words(
        linear(-1 - beside, &[(-1, VarData::Dim(1))]),
        &[(1, start(1)), (-1, start(0))],
    )
}

fn holds(guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 2,
        bounds: vec![live(), linear(KEEPS, &[])],
        guards,
        conclusion,
    }
}

fn once(bound: LinearData, each: i64, guards: Vec<AffineData>) -> AssertData {
    AssertData::Distinct {
        rank: 2,
        bounds: vec![bound, linear(each, &[])],
        guards,
        value: unit(0),
    }
}

/// Word `j` of each request that runs, plus `less`.
fn word_of(j: i64, less: i64) -> AffineData {
    words(
        linear(less, &[]),
        &[(1, linear(TO + j, &[(KEEPS, VarData::Dim(0))]))],
    )
}

fn read(less: i64) -> AffineData {
    words(
        linear(less, &[]),
        &[(1, linear(FROM, &[(1, VarData::Dim(0))]))],
    )
}

fn family(guards: Vec<AffineData>, value: AffineData) -> FamilyData {
    FamilyData {
        rank: 1,
        bounds: vec![live()],
        guards,
        value,
    }
}

/// No request's word `j` is a unit that a request reads.
fn apart(j: i64) -> AssertData {
    AssertData::Apart {
        left: family(vec![word_of(j, -1)], word_of(j, 0)),
        right: family(vec![], read(0)),
    }
}

#[test]
fn what_a_step_over_proposed_tokens_asks_is_a_law() {
    let mut facts = vec![
        holds(vec![unit(-1)], step(0)),
        holds(vec![step(0)], unit(-1)),
        once(live(), KEEPS, vec![unit(-1)]),
        once(live(), KEEPS - 1, vec![unit(-1)]),
    ];
    facts.extend((0..KEEPS).map(apart));
    let AssertData::Apart { left, right } = apart(0) else {
        unreachable!("two families")
    };
    facts.push(AssertData::Apart {
        left: right,
        right: left,
    });
    for (i, a) in facts.iter().enumerate() {
        assert!(is_law(a), "fact {i}");
    }
}

#[test]
fn a_fact_of_several_units_a_row_that_asks_more_is_none() {
    let facts = [
        ("each word is a unit", holds(vec![], unit(-1))),
        (
            "a unit for the step behind the last",
            holds(vec![step(-1)], unit(-1)),
        ),
        (
            "a unit has the step after its own",
            holds(vec![unit(-1)], step(1)),
        ),
        (
            "a word that is none has its step",
            holds(vec![unit(0)], step(0)),
        ),
        ("a unit past the first", holds(vec![step(0)], unit(-2))),
        ("two empty words differ", once(live(), KEEPS, vec![])),
        (
            "so do they under a guard that they pass",
            once(live(), KEEPS, vec![unit(0)]),
        ),
        ("a word more a row", once(live(), KEEPS + 1, vec![unit(-1)])),
        (
            "rows that do not run",
            once(linear(i64::from(REQUESTS), &[]), KEEPS, vec![unit(-1)]),
        ),
        (
            "a word more a row, against the units that are read",
            apart(KEEPS),
        ),
        (
            "an empty word is no unit that is read",
            AssertData::Apart {
                left: family(vec![], word_of(0, 0)),
                right: family(vec![], read(0)),
            },
        ),
        (
            "the guard on the unit that is read",
            AssertData::Apart {
                left: family(vec![], word_of(0, 0)),
                right: family(vec![read(-1)], read(0)),
            },
        ),
        (
            "nobody writes the unit behind one that is read",
            AssertData::Apart {
                left: family(vec![word_of(0, -1)], word_of(0, 0)),
                right: family(vec![], read(1)),
            },
        ),
    ];
    for (why, a) in &facts {
        assert!(!is_law(a), "{why}");
    }
}

/// Compares the steps of request `d0 + next` with `times` places, or with none if it has no state
/// before it. With `short` the term is the places less the steps, otherwise the steps less the
/// places, and `less` is taken off either. The words are in the order of the contract's text.
fn counts(next: i64, short: bool, times: i64, less: i64) -> AffineData {
    let start = |more: i64| linear(STARTS + next + more, &[(1, VarData::Dim(0))]);
    let has = linear(HAS + next, &[(1, VarData::Dim(0))]);
    let of = if short {
        [(1, start(0)), (times, has), (-1, start(1))]
    } else {
        [(1, start(1)), (-1, start(0)), (-times, has)]
    };
    words(linear(-less, &[]), &of)
}

/// Over all requests that run except the last `behind` of them.
fn over_requests(behind: i64, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    let bound = linear(-behind, &[(1, VarData::Param(ParamIx(LIVE)))]);
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards,
        conclusion,
    }
}

/// Over each request's words except the last.
fn before_last(guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 2,
        bounds: vec![live(), linear(KEEPS - 1, &[])],
        guards,
        conclusion,
    }
}

#[test]
fn what_a_step_with_pieces_beside_proposed_tokens_asks_is_a_law_of_such_a_plan_alone() {
    let (short, last) = (
        || counts(0, true, KEEPS, 0),
        || counts(0, false, KEEPS - 1, 1),
    );
    let facts = [
        before_last(vec![step(0), short()], unit(-1)),
        before_last(vec![unit(-1)], short()),
        over_requests(0, vec![last()], word_of(KEEPS - 1, -1)),
        over_requests(0, vec![word_of(KEEPS - 1, -1)], last()),
        over_requests(
            1,
            vec![counts(0, false, KEEPS, 1)],
            counts(1, false, KEEPS, 1),
        ),
    ];
    for (i, a) in facts.iter().enumerate() {
        assert!(law_with(a, true), "fact {i}");
        assert!(!is_law(a), "fact {i}, of a plan without pieces");
    }
    // Facts of a plan without pieces that do not hold in one with pieces.
    assert!(!law_with(&holds(vec![step(0)], unit(-1)), true));
    assert!(
        law_with(&before_last(vec![unit(-1)], step(0)), true)
            && !law_with(&holds(vec![unit(-1)], step(0)), true)
    );
}

#[test]
fn a_fact_of_pieces_that_asks_more_is_none() {
    let last = || counts(0, false, KEEPS - 1, 1);
    let facts = [
        (
            "a unit for each step of a piece too",
            before_last(vec![step(0)], unit(-1)),
        ),
        (
            "a row with a step more is short",
            before_last(vec![unit(-1)], counts(0, true, KEEPS - 1, 0)),
        ),
        (
            "each row has a unit in its last place",
            over_requests(0, vec![], word_of(KEEPS - 1, -1)),
        ),
        (
            "so does one with a step less",
            over_requests(
                0,
                vec![counts(0, false, KEEPS - 2, 1)],
                word_of(KEEPS - 1, -1),
            ),
        ),
        (
            "the last place is of longer rows alone",
            over_requests(0, vec![word_of(KEEPS - 1, -1)], counts(0, false, KEEPS, 1)),
        ),
        (
            "behind the last row stands a piece",
            over_requests(
                0,
                vec![counts(0, false, KEEPS, 1)],
                counts(1, false, KEEPS, 1),
            ),
        ),
        (
            "behind a row with as many steps as places stands a piece",
            over_requests(1, vec![last()], counts(1, false, KEEPS, 1)),
        ),
    ];
    for (why, a) in &facts {
        assert!(!law_with(a, true), "{why}");
    }
}
