//! A fact over batch tokens and requests, checked by requests first: the answers are those at every
//! point in the fact's own order, and only a request's own batch tokens are visited.
use super::exchange_coordinates;
use crate::staged_facts::eval::{evaluate_affine, evaluate_guards};
use crate::staged_facts::{fact_holds, FactCause, FactScratch, FactBox, StagedTable};
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData::I32;

const TOKENS: i64 = 7;
const REQS: i64 = 4;
/// The first word of each table: where the requests start, their lengths, where each batch token's
/// group ends, and each batch token's request.
const STARTS: i64 = 0;
const LENS: i64 = 5;
const HIGH: i64 = 9;
const REQ: i64 = 16;
/// Four requests with 2, 0, 3 and 2 batch tokens, at positions 2 and 3, 6 to 8, and 0 and 1.
const WORDS: [i32; 23] = [
    0, 2, 2, 5, 7, 4, 1, 9, 2, 4, 4, 9, 9, 9, 1, 2, 0, 0, 2, 2, 2, 3, 3,
];

/// `constant + sum(c * dim(d)) + sum(c * word(at + dim(d)))`.
type Term<'a> = (i64, &'a [(i64, u64)], &'a [(i64, i64, u64)]);

fn linear(constant: i64, dims: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: dims.iter().map(|&(c, d)| (c, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

fn affine(&(constant, dims, words): &Term<'_>) -> AffineData {
    let word = |&(c, at, d): &(i64, i64, u64)| {
        (
            c,
            WordData {
                buffer: BufferIx(1),
                index: linear(at, &[(1, d)]),
                kind: I32,
            },
        )
    };
    AffineData {
        linear: linear(constant, dims),
        words: words.iter().map(word).collect(),
    }
}

/// `starts[r] <= t && t < starts[r + 1]`, for batch token `t`, coordinate 0, and request `r`,
/// coordinate 1.
fn own() -> Vec<AffineData> {
    vec![
        affine(&(0, &[(1, 0)], &[(-1, STARTS, 1)])),
        affine(&(-1, &[(-1, 0)], &[(1, STARTS + 1, 1)])),
    ]
}

fn fact(guards: Vec<AffineData>, term: &Term<'_>) -> AssertData {
    let bounds = vec![linear(TOKENS, &[]), linear(REQS, &[])];
    AssertData::AllHold {
        rank: 2,
        bounds,
        guards,
        conclusion: affine(term),
    }
}

/// What a kernel that reads groups asks of each batch token; the table in which a planted fault
/// changes a word, and by how much.
const ASKED: [(&str, Term<'_>, i64, i32); 4] = [
    (
        "the group ends behind the row",
        (
            -1,
            &[(-1, 0)],
            &[(1, HIGH, 0), (-1, LENS, 1), (1, STARTS + 1, 1)],
        ),
        HIGH,
        -9,
    ),
    (
        "the group ends within the request",
        (0, &[], &[(1, LENS, 1), (-1, HIGH, 0)]),
        HIGH,
        9,
    ),
    (
        "the row's request, at least",
        (0, &[(-1, 1)], &[(1, REQ, 0)]),
        REQ,
        -1,
    ),
    (
        "the row's request, at most",
        (0, &[(1, 1)], &[(-1, REQ, 0)]),
        REQ,
        1,
    ),
];

/// A change of a fact's bounds, guards and conclusion.
type Change<'a> = &'a dyn Fn(&mut Vec<LinearData>, &mut Vec<AffineData>, &mut AffineData);

fn bytes(words: &[i32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn table(bytes: &[u8]) -> [StagedTable<'_>; 1] {
    [StagedTable {
        buffer: BufferIx(1),
        offset: 0,
        bytes,
    }]
}

/// The points where the fact does not hold, found by trying each batch token with each request.
fn wrong(f: &AssertData, tables: &[StagedTable<'_>]) -> Result<Vec<Vec<i64>>, FactCause> {
    let AssertData::AllHold {
        guards, conclusion, ..
    } = f
    else {
        return Err(FactCause::NotInteger);
    };
    let mut found = vec![];
    for pt in (0..TOKENS).flat_map(|t| (0..REQS).map(move |r| vec![t, r])) {
        if evaluate_guards(guards, &[], &pt, tables)?
            && evaluate_affine(conclusion, &[], &pt, tables)? < 0
        {
            found.push(pt);
        }
    }
    Ok(found)
}

/// **Each fact is exchanged and holds. A word that is wrong for one batch token refuses the fact at
/// that batch token and its request**, with the point in the fact's own order.
#[test]
fn an_exchanged_fact_has_the_answers_of_its_own_order() {
    for (what, term, at, by) in &ASKED {
        let f = fact(own(), term);
        assert!(exchange_coordinates(&f).is_some(), "{what}: not exchanged");
        let right = bytes(&WORDS);
        assert_eq!(wrong(&f, &table(&right)), Ok(vec![]), "{what}");
        assert_eq!(
            fact_holds(&f, &[], &table(&right), &mut FactScratch::new()),
            Ok(()),
            "{what}"
        );
        for (t, r) in [0, 0, 2, 2, 2, 3, 3].into_iter().enumerate() {
            let mut words = WORDS;
            words[*at as usize + t] += by;
            let bad = bytes(&words);
            assert_eq!(
                wrong(&f, &table(&bad)),
                Ok(vec![vec![t as i64, r]]),
                "{what}, row {t}"
            );
            let mut scratch = FactScratch::new();
            assert_eq!(
                fact_holds(&f, &[], &table(&bad), &mut scratch),
                Err(FactCause::False),
                "{what}, row {t}"
            );
            assert_eq!(scratch.point, [t as i64, r], "{what}, row {t}");
        }
    }
}

/// **For a request only its own batch tokens are visited.** In the fact's own order each batch
/// token is checked against every request.
#[test]
fn a_request_walks_its_own_rows() {
    let right = bytes(&WORDS);
    let tables = table(&right);
    let f = fact(own(), &ASKED[0].1);
    let rooms = |f: &AssertData| {
        let AssertData::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = f
        else {
            return vec![];
        };
        let range = FactBox {
            bounds,
            guards,
            term: conclusion,
            params: &[],
            tables: &tables,
        };
        let (n, b) = (bounds[0].constant, bounds[1].constant);
        (0..n).map(|x| range.room(&mut vec![x], b)).collect()
    };
    assert_eq!(rooms(&f), [(0, REQS); TOKENS as usize]);
    assert_eq!(
        exchange_coordinates(&f).map(|x| rooms(&x)),
        Some(vec![(0, 2), (2, 2), (2, 5), (5, 7)])
    );
}

/// **A guard that reads by the row and by its request stands in nobody's way**: it narrows neither
/// coordinate, and the two that say whose row it is still narrow the row. Its answers are those of
/// the fact's own order.
#[test]
fn a_guard_by_both_leaves_the_exchange() {
    let mut guards = own();
    // Where the group ends within the request, it ends behind the row.
    guards.push(affine(&(0, &[], &[(1, LENS, 1), (-1, HIGH, 0)])));
    let f = fact(guards, &ASKED[0].1);
    assert!(exchange_coordinates(&f).is_some());
    let ask = |words: &[i32]| {
        let bytes = bytes(words);
        fact_holds(&f, &[], &table(&bytes), &mut FactScratch::new())
    };
    assert_eq!(ask(&WORDS), Ok(()));
    let mut wrong = WORDS;
    wrong[HIGH as usize] -= 9;
    assert_eq!(ask(&wrong), Err(FactCause::False));
}

/// **A fact that cannot be exchanged, or gains nothing by it, is checked as it is** and gets its
/// answer.
#[test]
fn every_other_fact_keeps_its_order() {
    let right = bytes(&WORDS);
    let ask = |f: &AssertData| fact_holds(f, &[], &table(&right), &mut FactScratch::new());
    let edit = |change: Change<'_>| {
        let mut f = fact(own(), &ASKED[0].1);
        if let AssertData::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = &mut f
        {
            change(bounds, guards, conclusion);
        }
        f
    };
    let by_token = affine(&(0, &[(1, 1)], &[(-1, REQ, 0)]));
    let cases = [
        (
            "the second bound names the first coordinate",
            edit(&|b, _, _| b[1] = linear(1, &[(1, 0)])),
            None,
        ),
        (
            "a guard loads by the row too",
            edit(&|_, g, _| g.push(by_token.clone())),
            Some(Ok(())),
        ),
        (
            "no guard loads by the request",
            edit(&|_, g, _| *g = vec![by_token.clone()]),
            None,
        ),
        ("no guard", edit(&|_, g, _| g.clear()), None),
        (
            "a term names the item",
            edit(&|_, _, x| x.linear.terms.push((0, VarData::ItemMod(8)))),
            Some(Ok(())),
        ),
        (
            "a term has a stride",
            edit(&|_, _, x| x.linear.stride_terms.push((0, 0))),
            Some(Err(FactCause::NoValue)),
        ),
        (
            "a term names a third coordinate",
            edit(&|_, _, x| x.linear.terms.push((1, VarData::Dim(2)))),
            Some(Err(FactCause::NoValue)),
        ),
    ];
    for (what, f, answer) in &cases {
        assert!(exchange_coordinates(f).is_none(), "{what}: exchanged");
        if let Some(want) = answer {
            assert_eq!(ask(f), *want, "{what}");
        }
    }
    // A box whose rank is not its number of bounds is refused, exchanged or not.
    let AssertData::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = fact(own(), &ASKED[0].1)
    else {
        return;
    };
    let f = AssertData::AllHold {
        rank: 3,
        bounds,
        guards,
        conclusion,
    };
    assert_eq!(
        (exchange_coordinates(&f).is_none(), ask(&f)),
        (true, Err(FactCause::NoValue))
    );
}
