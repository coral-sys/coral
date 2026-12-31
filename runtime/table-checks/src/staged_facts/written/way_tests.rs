//! Each fact that a plan with mid-prompt states asks of its tables is a law of their writer, and a
//! fact that asks a little more is none. The facts are those of the kernel that keeps such a state,
//! without the ones of its list of pages, for 8 batched requests and pages of 64 tokens.
use super::super::record_check::InboxPart;
use super::super::record_states::{RequestStateRead, UnitWordsByStore};
use super::super::record_uploads::BlockUpload;
use super::super::record_write_states::StateWritePlan;
use super::apart_laws::is_apart;
use super::guarded::is_guarded;
use super::laws::is_fact;
use super::list_laws::StartsAt;
use super::pairs_laws::is_pairs;
use super::rows_give::way_give;
use super::state_laws::StatePlan;
use super::recurrent_store_laws::{way_aparts, way_guarded, way_lines, way_pairs};
use super::ways::IntermediateStatePlan;
use coral_plan_ir::data::{AffineData, AssertData, FamilyData, LinearData, VarData, WordData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData::I32;
use vstd::prelude::Ghost;

const DEV: BufferIx = BufferIx(1);
/// The batched requests that the class has room for.
const REQUESTS: i64 = 8;
/// The units of the store, unit 0 included.
const STORE: i64 = 177;
/// The parameters that count the batch tokens and the live batched requests.
const TOKENS: u64 = 1;
const LIVE: u64 = 2;
/// The first word of each table.
const FROM: i64 = 256;
const HAS: i64 = 264;
const TO: i64 = 272;
const STARTS: i64 = 288;
const CUT: i64 = 297;

/// What verified startup knows of the store.
fn plan() -> IntermediateStatePlan {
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
        cut_at: Some((at(CUT), I32)),
        requests: REQUESTS as u32,
        keeps: 2,
    };
    let of = StatePlan {
        w,
        params: 4,
        live: LIVE,
        most: STORE as u32 - 1,
        had: true,
        still: false,
    };
    let starts = StartsAt {
        at: at(STARTS),
        kind: I32,
        requests: REQUESTS as u32,
    };
    IntermediateStatePlan {
        of,
        starts,
        cut: (at(CUT), I32),
        steps: TOKENS,
    }
}

/// Whether one of the store's laws is the fact.
fn is_law(a: &AssertData) -> bool {
    let k = plan();
    let part = InboxPart {
        buffer: BufferIx(9),
        start: 0,
        end: 4 * 1024,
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
    way_lines(&k).iter().any(|l| is_fact(a, l, &u))
        || way_guarded(&k).iter().any(|l| is_guarded(a, l, &u))
        || way_pairs(&k).iter().any(|l| is_pairs(a, l, &u))
        || way_aparts(&k).iter().any(|l| is_apart(a, l, &u))
}

fn linear(constant: i64, terms: &[(i64, VarData)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

fn count(n: i64) -> LinearData {
    linear(n, &[])
}

/// The number of live batched requests.
fn live() -> LinearData {
    linear(0, &[(1, VarData::Param(ParamIx(LIVE)))])
}

fn idle_requests() -> LinearData {
    linear(REQUESTS, &[(-1, VarData::Param(ParamIx(LIVE)))])
}

/// A term: `times` times the word that stands `at + by * d` words after the start `table` of a
/// table, where `d` is the coordinate.
fn word(times: i64, table: i64, at: i64, by: i64) -> (i64, LinearData) {
    (times, linear(table + at, &[(by, VarData::Dim(0))]))
}

/// The same for the places after the live batched requests.
fn idle_word(times: i64, table: i64, at: i64) -> (i64, LinearData) {
    (
        times,
        linear(
            table + at,
            &[(1, VarData::Dim(0)), (1, VarData::Param(ParamIx(LIVE)))],
        ),
    )
}

fn sum(of: LinearData, words: &[(i64, LinearData)]) -> AffineData {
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
        linear: of,
        words: words.iter().map(word).collect(),
    }
}

fn holds(bound: LinearData, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards,
        conclusion,
    }
}

/// The sum of `c` and `words` is not below 0, at each of `rows`.
fn plain(bound: LinearData, c: i64, words: &[(i64, LinearData)]) -> AssertData {
    holds(bound, vec![], sum(count(c), words))
}

/// `times` times the first word of the table of cuts is not below 0.
fn first(times: i64) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: sum(count(0), &[(times, count(CUT))]),
    }
}

/// The cut of a batched request lies after its first step: the difference, plus `less`.
fn cut_after_first_step(less: i64) -> AffineData {
    sum(count(less), &[word(1, CUT, 1, 1), word(-1, STARTS, 0, 1)])
}

/// A batched request has a unit for its mid-prompt state: the unit's number, plus `less`.
fn kept(less: i64) -> AffineData {
    sum(count(less), &[word(1, TO, 0, 1)])
}

/// No two of the units that the batched requests write are the same.
fn once(guards: bool) -> AssertData {
    let unit = |less| {
        sum(
            count(less),
            &[(
                1,
                linear(TO, &[(1, VarData::Dim(0)), (REQUESTS, VarData::Dim(1))]),
            )],
        )
    };
    let guards = if guards { vec![unit(-1)] } else { vec![] };
    AssertData::Distinct {
        rank: 2,
        bounds: vec![live(), count(2)],
        guards,
        value: unit(0),
    }
}

fn family(guards: Vec<AffineData>, table: i64, at: i64) -> FamilyData {
    FamilyData {
        rank: 1,
        bounds: vec![live()],
        guards,
        value: sum(count(0), &[word(1, table, at, 1)]),
    }
}

/// The unit that a batched request starts from is not the unit of its last state: its number is
/// lower (`up`), or higher.
fn moves(up: bool) -> AffineData {
    let (last, from) = ((TO, REQUESTS), (FROM, 0));
    let (a, b) = if up { (last, from) } else { (from, last) };
    sum(count(-1), &[word(1, a.0, a.1, 1), word(-1, b.0, b.1, 1)])
}

#[test]
fn what_a_step_that_keeps_a_state_on_the_way_asks_is_a_law() {
    let all = || count(REQUESTS);
    let units = || count(2 * REQUESTS);
    let steps = linear(0, &[(1, VarData::Param(ParamIx(TOKENS)))]);
    let facts = vec![
        plain(units(), 0, &[word(1, TO, 0, 1)]),
        plain(units(), STORE - 1, &[word(-1, TO, 0, 1)]),
        plain(live(), -1, &[word(1, TO, REQUESTS, 1)]),
        once(true),
        plain(idle_requests(), 0, &[idle_word(1, TO, 0)]),
        plain(idle_requests(), 0, &[idle_word(-1, TO, 0)]),
        plain(idle_requests(), 0, &[idle_word(1, TO, REQUESTS)]),
        plain(idle_requests(), 0, &[idle_word(-1, TO, REQUESTS)]),
        plain(all(), 0, &[word(1, HAS, 0, 1)]),
        plain(all(), 1, &[word(-1, HAS, 0, 1)]),
        plain(all(), 0, &[word(1, FROM, 0, 1)]),
        plain(all(), STORE - 1, &[word(-1, FROM, 0, 1)]),
        plain(live(), -1, &[word(1, FROM, 0, 1)]),
        plain(idle_requests(), 0, &[idle_word(1, FROM, 0)]),
        plain(idle_requests(), 0, &[idle_word(-1, FROM, 0)]),
        AssertData::Apart {
            left: family(vec![], TO, REQUESTS),
            right: family(vec![moves(true)], FROM, 0),
        },
        AssertData::Apart {
            left: family(vec![], TO, REQUESTS),
            right: family(vec![moves(false)], FROM, 0),
        },
        AssertData::Apart {
            left: family(vec![kept(-1)], TO, 0),
            right: family(vec![], FROM, 0),
        },
        first(1),
        first(-1),
        plain(all(), 0, &[word(1, CUT, 1, 1)]),
        holds(all(), vec![], sum(steps.clone(), &[word(-1, CUT, 1, 1)])),
        plain(count(REQUESTS + 1), 0, &[word(1, CUT, 0, 1)]),
        holds(
            count(REQUESTS + 1),
            vec![],
            sum(steps, &[word(-1, CUT, 0, 1)]),
        ),
        plain(live(), -1, &[word(1, STARTS, 1, 1), word(-1, CUT, 1, 1)]),
        holds(all(), vec![], cut_after_first_step(0)),
        holds(live(), vec![cut_after_first_step(-1)], kept(-1)),
        holds(live(), vec![kept(-1)], cut_after_first_step(-1)),
    ];
    for (i, a) in facts.iter().enumerate() {
        assert!(is_law(a), "fact {i}");
    }
}

#[test]
fn a_fact_of_a_kept_state_that_asks_more_is_none() {
    let facts = [
        (
            "every row has a unit for one",
            holds(live(), vec![], kept(-1)),
        ),
        (
            "a unit where the cut is the first step",
            holds(live(), vec![cut_after_first_step(0)], kept(-1)),
        ),
        (
            "a cut without a unit",
            holds(live(), vec![kept(0)], cut_after_first_step(-1)),
        ),
        (
            "two steps behind the cut",
            plain(live(), -2, &[word(1, STARTS, 1, 1), word(-1, CUT, 1, 1)]),
        ),
        (
            "a step behind it for rows that do not run",
            plain(
                count(REQUESTS),
                -1,
                &[word(1, STARTS, 1, 1), word(-1, CUT, 1, 1)],
            ),
        ),
        ("two empty words differ", once(false)),
        (
            "a cut more than there are",
            plain(count(REQUESTS + 2), 0, &[word(1, CUT, 0, 1)]),
        ),
        (
            "a last state may stay where its row starts",
            AssertData::Apart {
                left: family(vec![], TO, REQUESTS),
                right: family(vec![], FROM, 0),
            },
        ),
        (
            "an empty word is no unit that a row starts from",
            AssertData::Apart {
                left: family(vec![], TO, 0),
                right: family(vec![], FROM, 0),
            },
        ),
        (
            "a unit less",
            plain(count(2 * REQUESTS), STORE - 2, &[word(-1, TO, 0, 1)]),
        ),
    ];
    for (why, a) in &facts {
        assert!(!is_law(a), "{why}");
    }
}

/// What the check still asks of a record: the store has the units that the plan was made for, and
/// the numbers of batched requests and of steps are those of the record. The owner of the units
/// promises (`owned_rows::ways_owned`) that each unit is free or the batched request's own, and
/// where each state stands. No word is looked at for that.
#[test]
fn numbers_of_another_plan_are_refused() {
    let taken = |units: usize, cuts: usize, params: [i64; 4]| {
        let mut words = UnitWordsByStore::new();
        words.push(
            vec![RequestStateRead {
                from: 1,
                cell: 0,
                has: false,
            }],
            vec![5, 1],
            vec![0; cuts],
        );
        way_give(
            &plan(),
            &words,
            units,
            &params,
            (1, 67),
            Ghost::assume_new(),
        )
    };
    let (store, class) = (STORE as usize, REQUESTS as usize + 1);
    assert!(taken(store, class, [0, 67, 1, 0]));
    // Refused: a store that promises nothing, a store with one unit more, the table of another
    // class, no table, and other numbers of steps or of batched requests.
    assert!(!taken(0, class, [0, 67, 1, 0]) && !taken(store + 1, class, [0, 67, 1, 0]));
    assert!(!taken(store, class + 1, [0, 67, 1, 0]) && !taken(store, 0, [0, 67, 1, 0]));
    assert!(!taken(store, class, [0, 66, 1, 0]) && !taken(store, class, [0, 67, 2, 0]));
}

/// The list of cuts has no line for a store without a table of cuts, if no store after it has one.
/// A store that has such a table is still found under its own number.
#[test]
fn a_store_without_cuts_costs_no_line() {
    let mut words = UnitWordsByStore::new();
    words.push(vec![], vec![4], vec![]);
    words.push(vec![], vec![5], vec![]);
    assert_eq!((words.count(), words.cuts.rows()), (2, 0));
    words.push(vec![], vec![6, 1], vec![0, 3]);
    words.push(vec![], vec![7], vec![]);
    assert_eq!((words.count(), words.cuts.rows()), (4, 3));
    assert_eq!(
        [0, 1, 2, 3].map(|g| words.cuts_table(g).to_vec()),
        [vec![], vec![], vec![0, 3], vec![]]
    );
}
