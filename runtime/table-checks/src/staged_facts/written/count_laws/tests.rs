//! The two facts of a GPU's own count are found by their law, and nothing beside them is.
use super::*;

/// `c` and the parameters `terms`, each so many times.
fn aff(c: i64, terms: &[(i64, u64)]) -> AffineData {
    let terms = terms
        .iter()
        .map(|&(k, p)| (k, VarData::Param(ParamIx(p))))
        .collect();
    AffineData {
        linear: LinearData {
            constant: c,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// Where `guard` is 0 or more, so is `conclusion`.
fn fact(guard: AffineData, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![guard],
        conclusion,
    }
}

/// GPU 2 of four, each with 128 rows at the most, whose counts are the parameters 4 to 7 behind the
/// record's rows, 0.
const THIRD: CountLaw = CountLaw {
    tokens_param: 0,
    count_param: 6,
    from: 256,
    each: 128,
};

#[test]
fn both_facts_of_a_count_are_its_laws() {
    assert!(is_count(
        &fact(aff(-1, &[(1, 6)]), aff(-256, &[(1, 0), (-1, 6)])),
        &THIRD
    ));
    assert!(is_count(
        &fact(aff(-257, &[(1, 0), (-1, 6)]), aff(-128, &[(1, 6)])),
        &THIRD
    ));
}

#[test]
fn a_fact_that_says_more_is_none() {
    let refused = [
        (
            "a row less in front",
            fact(aff(-1, &[(1, 6)]), aff(-257, &[(1, 0), (-1, 6)])),
        ),
        (
            "asked of no row too",
            fact(aff(0, &[(1, 6)]), aff(-256, &[(1, 0), (-1, 6)])),
        ),
        (
            "the neighbour's count",
            fact(aff(-1, &[(1, 5)]), aff(-256, &[(1, 0), (-1, 5)])),
        ),
        (
            "full where none is behind",
            fact(aff(-256, &[(1, 0), (-1, 6)]), aff(-128, &[(1, 6)])),
        ),
        (
            "a row more than it can have",
            fact(aff(-257, &[(1, 0), (-1, 6)]), aff(-129, &[(1, 6)])),
        ),
        (
            "without a guard",
            AssertData::AllHold {
                rank: 0,
                bounds: vec![],
                guards: vec![],
                conclusion: aff(-256, &[(1, 0), (-1, 6)]),
            },
        ),
    ];
    for (why, a) in &refused {
        assert!(!is_count(a, &THIRD), "{why}");
    }
}

#[test]
fn each_gpu_has_its_law() {
    const NONE: u64 = u64::MAX;
    let names = ParamNames {
        steps: 0,
        picks: 1,
        batched_requests: NONE,
        input: NONE,
        back: NONE,
        buffer_part: NONE,
        prev: NONE,
        per_gpu_counts: (4, 4),
        each: 128,
    };
    let laws: Vec<_> = count_laws(&names, 8)
        .iter()
        .map(|l| (l.tokens_param, l.count_param, l.from, l.each))
        .collect();
    assert_eq!(
        laws,
        [
            (0, 4, 0, 128),
            (0, 5, 128, 128),
            (0, 6, 256, 128),
            (0, 7, 384, 128)
        ]
    );
    assert!(
        count_laws(
            &ParamNames {
                per_gpu_counts: (NONE, 0),
                each: 0,
                ..names
            },
            8
        )
        .is_empty(),
        "no GPU has rows of its own"
    );
}
