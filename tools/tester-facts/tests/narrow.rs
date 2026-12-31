//! `narrow`, the guarded walk's interval of the next coordinate: its ends, negative coefficients,
//! stride terms, parameters and index words below the prefix, the refusals (a word with no value, a
//! value that leaves `i64`), and a fact over 2,048 rows accepted through `ints_ok` within the time
//! limit.
use coral_plan_analysis::args::*;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_tester_facts::int_facts::ints_ok;
use coral_tester_facts::ints_refusal::IntsCause;
use coral_tester_facts::narrow::next_interval;
use coral_spec::model::value::WordKindData;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// `constant + sum coef * var`, reading no word.
fn aff(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: lin(constant, terms),
        words: vec![],
    }
}

/// `constant + sum pt[d] * args[p]` over the stride terms `(d, p)`.
fn strided(constant: i64, stride_terms: Vec<(u64, u64)>) -> AffineData {
    AffineData {
        linear: LinearData {
            constant,
            terms: vec![],
            stride_terms,
        },
        words: vec![],
    }
}

fn dim(d: u64) -> VarData {
    VarData::Dim(d)
}

/// `i32` words from address 0 on; a byte past them is not known.
fn words(w: &[i32]) -> ByteMemory {
    let mut m = ByteMemory::empty();
    assert!(m.put(
        DeviceAddr {
            device: 0,
            offset: 0
        },
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    ));
    m
}

fn args(ints: Vec<i64>) -> RealArgs {
    RealArgs {
        ints,
        base: vec![DeviceAddr {
            device: 0,
            offset: 0,
        }],
    }
}

/// `word[pt[d]] + linear`: the `i32` word whose index is coordinate `d`.
fn word_plus(d: u64, linear: LinearData) -> AffineData {
    let w = WordData {
        buffer: BufferIx(0),
        index: lin(0, vec![(1, dim(d))]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear,
        words: vec![(1, w)],
    }
}

fn interval(q: &[i64], bs: &[i64], gs: &[AffineData]) -> Result<(i64, i64), IntsCause> {
    next_interval(&words(&[]), &args(vec![]), q, bs, gs)
}

/// Every point of the box `bounds` where the guards hold meets the conclusion.
fn all_hold(
    m: &ByteMemory,
    a: &RealArgs,
    bounds: &[i64],
    guards: Vec<AffineData>,
    conclusion: AffineData,
) -> Result<(), IntsCause> {
    let fact = AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds: bounds.iter().map(|&b| lin(b, vec![])).collect(),
        guards,
        conclusion,
    };
    ints_ok(&[fact], m, a).map_err(|e| e.cause)
}

/// `3 <= y <= 8`.
fn three_to_eight() -> Vec<AffineData> {
    vec![aff(-3, vec![(1, dim(0))]), aff(8, vec![(-1, dim(0))])]
}

/// The interval is exact at both ends, and a conclusion broken at `lo` or at `hi - 1` is found.
#[test]
fn ends_of_the_interval() {
    assert_eq!(interval(&[], &[10], &three_to_eight()), Ok((3, 9)));
    let (m, a) = (words(&[]), args(vec![]));
    let check = |c: AffineData| all_hold(&m, &a, &[10], three_to_eight(), c);
    assert_eq!(check(aff(-3, vec![(1, dim(0))])), Ok(()));
    assert_eq!(check(aff(8, vec![(-1, dim(0))])), Ok(()));
    assert_eq!(check(aff(-4, vec![(1, dim(0))])), Err(IntsCause::Negative)); // broken at y = lo = 3
    assert_eq!(check(aff(7, vec![(-1, dim(0))])), Err(IntsCause::Negative)); // broken at y = hi - 1 = 8
}

/// Negative coefficients: on the next coordinate (an upper end), on a later one (bounded by 0), and
/// a guard negative everywhere (an empty interval).
#[test]
fn negative_coefficients() {
    // 5 - y - z >= 0, z in [0, 4): the later term is at most 0, so y <= 5.
    assert_eq!(
        interval(&[], &[10, 4], &[aff(5, vec![(-1, dim(0)), (-1, dim(1))])]),
        Ok((0, 6))
    );
    // y + 2 z - 10 >= 0: the later term is at most 6, so y >= 4.
    assert_eq!(
        interval(&[], &[10, 4], &[aff(-10, vec![(1, dim(0)), (2, dim(1))])]),
        Ok((4, 10))
    );
    // At prefix [5], 7 - x0 - z >= 0: z <= 2.
    assert_eq!(
        interval(&[5], &[10, 4], &[aff(7, vec![(-1, dim(0)), (-1, dim(1))])]),
        Ok((0, 3))
    );
    // -1 - y >= 0 holds nowhere.
    assert_eq!(
        interval(&[], &[10], &[aff(-1, vec![(-1, dim(0))])]),
        Ok((0, 0))
    );
}

/// Stride terms `pt[d] * args[p]`, with a positive and a negative parameter, on the next and on a
/// later coordinate.
#[test]
fn stride_terms() {
    let at = |ints: Vec<i64>, bs: &[i64], g: AffineData| {
        next_interval(&words(&[]), &args(ints), &[], bs, &[g])
    };
    assert_eq!(at(vec![3], &[10], strided(-7, vec![(0, 0)])), Ok((3, 10))); // 3 y >= 7
    assert_eq!(at(vec![-2], &[10], strided(9, vec![(0, 0)])), Ok((0, 5))); // 9 - 2 y >= 0
                                                                           // y - 12 + 3 z >= 0, z
                                                                           // in [0, 4): the later
                                                                           // term is at most 9, so
                                                                           // y >= 3.
    let mut g = strided(-12, vec![(1, 0)]);
    g.linear.terms.push((1, dim(0)));
    assert_eq!(at(vec![3], &[10, 4], g), Ok((3, 10)));
}

/// A parameter term: `N - 1 - y >= 0` with `N = 6`.
#[test]
fn parameter_term() {
    let g = aff(-1, vec![(1, VarData::Param(ParamIx(0))), (-1, dim(0))]);
    assert_eq!(
        next_interval(&words(&[]), &args(vec![6]), &[], &[10], &[g]),
        Ok((0, 6))
    );
}

/// `word[x0] - 1 - y >= 0`: a word read at the prefix bounds the next coordinate.
#[test]
fn words_below_the_prefix() {
    let g = word_plus(0, lin(-1, vec![(-1, dim(1))]));
    let (m, a) = (words(&[5, 2]), args(vec![]));
    assert_eq!(
        next_interval(&m, &a, &[0], &[2, 100], std::slice::from_ref(&g)),
        Ok((0, 5))
    );
    assert_eq!(next_interval(&m, &a, &[1], &[2, 100], &[g]), Ok((0, 2)));
}

/// A guard whose word has no value at one prefix is refused there, and by `ints_ok`.
#[test]
fn word_out_of_range_refused() {
    let g = word_plus(0, lin(-1, vec![(-1, dim(1))]));
    let (m, a) = (words(&[5]), args(vec![]));
    assert_eq!(
        next_interval(&m, &a, &[0], &[2, 100], std::slice::from_ref(&g)),
        Ok((0, 5))
    );
    assert_eq!(
        next_interval(&m, &a, &[1], &[2, 100], std::slice::from_ref(&g)),
        Err(IntsCause::GuardUndefined)
    );
    assert_eq!(
        all_hold(&m, &a, &[2, 100], vec![g], aff(0, vec![])),
        Err(IntsCause::GuardUndefined)
    );
}

/// A guard whose word reads the next coordinate narrows nothing (the walk checks it at each child).
#[test]
fn word_of_the_next_coordinate_narrows_nothing() {
    let g = word_plus(0, lin(-100, vec![]));
    assert_eq!(
        next_interval(&words(&[0; 10]), &args(vec![]), &[], &[10], &[g]),
        Ok((0, 10))
    );
}

/// A bound that leaves `i64` is a refusal.
#[test]
fn overflow_refused() {
    // i64::MAX plus the later term's 3.
    assert_eq!(
        interval(&[], &[10, 4], &[aff(i64::MAX, vec![(1, dim(1))])]),
        Err(IntsCause::GuardUndefined)
    );
    // The coefficient i64::MIN has no negation.
    assert_eq!(
        interval(&[], &[10], &[aff(0, vec![(i64::MIN, dim(0))])]),
        Err(IntsCause::GuardUndefined)
    );
}

/// 2,048 rows in a box of 32 x 2^40 points: 32 requests of 64 live rows (`word[r]`), and one
/// request of 2,048. The walk tries only the live rows; without the narrowing it would try 2^40
/// rows per request and never end, so passing within the test's time limit is the check. One row
/// more breaks the fact, at `hi - 1`.
#[test]
fn rows_2048_within_the_time_limit() {
    let live = word_plus(0, lin(-1, vec![(-1, dim(1))])); // y < word[r]
    let a = args(vec![]);
    let at_most = |k: i64| aff(k, vec![(-1, dim(1))]);
    assert_eq!(
        all_hold(
            &words(&[64; 32]),
            &a,
            &[32, 1 << 40],
            vec![live.clone()],
            at_most(63)
        ),
        Ok(())
    );
    assert_eq!(
        all_hold(
            &words(&[2048]),
            &a,
            &[1, 1 << 40],
            vec![live.clone()],
            at_most(2047)
        ),
        Ok(())
    );
    assert_eq!(
        all_hold(
            &words(&[2049]),
            &a,
            &[1, 1 << 40],
            vec![live],
            at_most(2047)
        ),
        Err(IntsCause::Negative)
    );
}
