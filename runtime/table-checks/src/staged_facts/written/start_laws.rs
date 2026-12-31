//! **The laws of the table of starts that a store of states has for itself** ([`start_laws`]). It
//! has the same words as the starts of a store of pages (`cell_laws`), at another place: the first
//! is 0, they never decrease, and the last is the number of the record's steps. Two more laws ask
//! something of the batch: that each batched request runs a step, and that none runs more than a
//! given number.
use super::super::record_params::ParamNames;
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{lemma_next_tokens, lemma_no_more_tokens, tokens_before};
use super::laws::{IndexedWordSum, IndexedLaw, WordPlace};
#[cfg(verus_keep_ghost)]
use super::laws::{names_param_of, law_holds, line_true, place_fits, place_word, sum_value, IndexSum};
use super::cell_laws::{just, request_and, times};
#[cfg(verus_keep_ghost)]
use super::{
    cell_laws::{counted, lemma_line, lemma_sum},
    cells::lemma_starts_rise,
    list_laws::starts_are,
    word_at,
};
use super::list_laws::StartsAt;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use vstd::prelude::*;

verus! {

/// What verified startup knows of the table.
#[derive(Clone, Copy)]
pub struct StartsPlan {
    /// Where it goes.
    pub at: StartsAt,
    /// Which parameter is which count.
    pub names: ParamNames,
    /// How many parameters the plan has.
    pub params: usize,
    /// Each batched request has to run a step.
    pub all_run: bool,
    /// The most steps that a batched request may run, where the plan has a word for each of them.
    pub short: Option<u32>,
}

/// Each batched request runs a step.
#[verifier::opaque]
pub open spec fn requests_run(batch: Batch) -> bool {
    forall|s: int| 0 <= s < batch.requests@.len() ==> (#[trigger] batch.requests@[s]).count >= 1
}

/// No batched request runs more than `most` steps.
#[verifier::opaque]
pub open spec fn requests_short(batch: Batch, most: u32) -> bool {
    forall|s: int| 0 <= s < batch.requests@.len() ==> (#[trigger] batch.requests@[s]).count <= most
}

/// **What a record wrote into the table**, for a batch that the table has room for and that the
/// parameters count.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn starts_known(k: StartsPlan, b: Seq<u8>, params: Seq<i64>, batch: Batch) -> bool {
    &&& starts_are(b, k.at, batch) && counted(params, k.names, batch) && params.len() == k.params
    &&& batch.requests@.len() <= k.at.requests && (k.all_run ==> requests_run(batch))
    &&& k.short matches Some(m) ==> requests_short(batch, m)
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn start_law_of(k: StartsPlan, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
        starts_known(k, b, params, batch) ==> law_holds(b, params, l)
}

/// Which law of the table it is. `S`: the starts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StartLaw {
    /// `S[d] >= 0`.
    Each,
    /// `S[d + 1] - S[d] >= 0`.
    Rises,
    /// `S[d + 1] - S[d] - 1 >= 0`, for the live batched requests alone.
    Runs,
    /// `short - S[d + 1] + S[d] >= 0`.
    Short,
    /// `steps - S[d + 1] >= 0`.
    Below,
    /// `S[0] >= 0`.
    First,
    /// `-S[0] >= 0`.
    FirstNotPositive,
    /// The start after the last batched request, or the last start of the table, is not below the
    /// record's steps.
    Last,
    /// The start after the last batched request, or the last start of the table, is not above the
    /// record's steps.
    LastMost,
}

/// The start with index `at`.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn start_place(k: StartsPlan, at: IndexSum) -> WordPlace {
    WordPlace { from: k.at.at, kind: k.at.kind, room: (k.at.requests + 1) as u32, at }
}

/// The start with index `x`, up to the one after the table's last batched request.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_start_at(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    x: (IndexSum, int),
)
    requires
        starts_known(k, b, params, batch),
        names_param_of(params, x.0.by) && 0 <= sum_value(x.0, params, x.1) <= k.at.requests
            < u32::MAX,
    ensures
        place_fits(params, start_place(k, x.0), x.1),
        place_word(b, params, start_place(k, x.0), x.1) == tokens_before(
            batch,
            sum_value(x.0, params, x.1),
        ),
{
    reveal(starts_known);
    reveal(starts_are);
    let s = sum_value(x.0, params, x.1);
    assert(word_at(b, k.at.at as int, k.at.kind, s) == tokens_before(batch, s));
}

/// The starts never decrease. A batched request that runs a step raises the next one, and after the
/// last batched request all are the number of all steps.
proof fn lemma_request_adds(batch: Batch, d: int)
    requires
        0 <= d,
    ensures
        tokens_before(batch, 0) == 0 <= tokens_before(batch, d) <= tokens_before(batch, d + 1)
            <= tokens_before(batch, batch.requests@.len() as int),
        requests_run(batch) && d < batch.requests@.len() ==> tokens_before(batch, d) + 1
            <= tokens_before(batch, d + 1),
        d >= batch.requests@.len() ==> tokens_before(batch, d) == tokens_before(
            batch,
            batch.requests@.len() as int,
        ),
{
    let n = batch.requests@.len() as int;
    if d < n {
        lemma_next_tokens(batch, d);
        lemma_starts_rise(batch, 0, d);
        lemma_starts_rise(batch, d + 1, n);
        reveal(requests_run);
        assert(requests_run(batch) ==> batch.requests@[d].count >= 1);
    } else {
        lemma_no_more_tokens(batch, d);
        lemma_no_more_tokens(batch, d + 1);
        lemma_starts_rise(batch, 0, n);
    }
}

/// `l` has the rows and the line of the law `x`. `live`: for the live batched requests, or at the
/// start after them. Otherwise for all that the table has room for, or at its last start.
#[verifier::opaque]
pub open spec fn start_line(k: StartsPlan, x: StartLaw, live: bool, l: IndexedLaw) -> bool {
    let (zero, here, next) = (
        IndexSum { c: 0, d: 0, by: None },
        IndexSum { c: 0, d: 1, by: None },
        IndexSum { c: 1, d: 1, by: None },
    );
    let (count, steps) = (
        IndexSum { by: Some((1i64, k.names.batched_requests)), ..zero },
        IndexSum { by: Some((1i64, k.names.steps)), ..zero },
    );
    let (every, one) = (
        if live {
            count
        } else {
            IndexSum { c: k.at.requests as i64, ..zero }
        },
        IndexSum { c: 1, ..zero },
    );
    let two = seq![(1i64, start_place(k, next)), (-1i64, start_place(k, here))];
    let ws = l.line.words@;
    match x {
        StartLaw::Each => l.count == every && l.line.sum == zero && ws =~= seq![
            (1i64, start_place(k, here)),
        ],
        StartLaw::Rises => l.count == every && l.line.sum == zero && ws =~= two,
        StartLaw::Runs => live && k.all_run && l.count == every && l.line.sum == (IndexSum {
            c: -1i64,
            ..zero
        }) && ws =~= two,
        StartLaw::Short => k.short matches Some(m) && l.count == every && l.line.sum == (IndexSum {
            c: m as i64,
            ..zero
        }) && ws =~= seq![(-1i64, start_place(k, next)), (1i64, start_place(k, here))],
        StartLaw::Below => l.count == every && l.line.sum == steps && ws =~= seq![
            (-1i64, start_place(k, next)),
        ],
        StartLaw::First => l.count == one && l.line.sum == zero && ws =~= seq![
            (1i64, start_place(k, zero)),
        ],
        StartLaw::FirstNotPositive => l.count == one && l.line.sum == zero && ws =~= seq![
            (-1i64, start_place(k, zero)),
        ],
        StartLaw::Last => l.count == one && l.line.sum == (IndexSum {
            by: Some((-1i64, k.names.steps)),
            ..zero
        }) && ws =~= seq![(1i64, start_place(k, every))],
        StartLaw::LastMost => l.count == one && l.line.sum == steps && ws =~= seq![
            (-1i64, start_place(k, every)),
        ],
    }
}

/// The parameters have the number of the steps and of the batched requests, and the table has room
/// for the batch. Each batched request runs a step if the plan asks it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_counts(k: StartsPlan, b: Seq<u8>, params: Seq<i64>, batch: Batch)
    requires
        starts_known(k, b, params, batch) && k.names.steps < k.params && k.names.batched_requests
            < k.params,
    ensures
        params.len() == k.params && batch.requests@.len() <= k.at.requests && (k.all_run
            ==> requests_run(batch)),
        params[k.names.steps as int] == tokens_before(batch, batch.requests@.len() as int)
            && params[k.names.batched_requests as int] == batch.requests@.len(),
{
    reveal(starts_known);
    reveal(counted);
}

/// A law of two neighbouring starts is true at row `d`: the next start is not below this one, or is
/// above it where each batched request runs a step.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_two_starts(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    x: (IndexedWordSum, bool),
    d: int,
)
    requires
        starts_known(k, b, params, batch) && 0 <= d < k.at.requests < u32::MAX,
        x.1 ==> requests_run(batch) && d < batch.requests@.len(),
        x.0.sum == (IndexSum {
            c: if x.1 {
                -1i64
            } else {
                0
            },
            d: 0,
            by: None,
        }),
        x.0.words@ =~= seq![
            (1i64, start_place(k, IndexSum { c: 1, d: 1, by: None })),
            (-1i64, start_place(k, IndexSum { c: 0, d: 1, by: None })),
        ],
    ensures
        line_true(b, params, x.0, d),
{
    let (here, next) = (IndexSum { c: 0, d: 1, by: None }, IndexSum { c: 1, d: 1, by: None });
    lemma_request_adds(batch, d);
    lemma_sum(x.0.sum, params, d);
    lemma_sum(here, params, d);
    lemma_sum(next, params, d);
    lemma_start_at(k, b, params, batch, (here, d));
    lemma_start_at(k, b, params, batch, (next, d));
    lemma_line(b, params, x.0, d);
}

/// The law that no batched request runs more than `short` steps is true at row `d`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_short_request(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    l: IndexedLaw,
    live: bool,
    d: int,
)
    requires
        starts_known(k, b, params, batch) && start_line(k, StartLaw::Short, live, l),
        k.at.requests < u32::MAX && k.names.steps < k.params && k.names.batched_requests < k.params,
        0 <= d < sum_value(l.count, params, 0),
    ensures
        line_true(b, params, l.line, d),
{
    lemma_counts(k, b, params, batch);
    lemma_sum(l.count, params, 0);
    let (here, next) = (IndexSum { c: 0, d: 1, by: None }, IndexSum { c: 1, d: 1, by: None });
    let m = k.short->Some_0;
    assert(d < k.at.requests && k.short is Some && l.line.sum == (IndexSum {
        c: m as i64,
        d: 0,
        by: None,
    }) && l.line.words@ =~= seq![(-1i64, start_place(k, next)), (1i64, start_place(k, here))]) by {
        reveal(start_line);
    }
    assert(tokens_before(batch, d + 1) <= tokens_before(batch, d) + m) by {
        if d < batch.requests@.len() {
            lemma_next_tokens(batch, d);
            reveal(starts_known);
            reveal(requests_short);
            assert(batch.requests@[d].count <= m);
        } else {
            lemma_request_adds(batch, d);
            lemma_request_adds(batch, d + 1);
        }
    }
    lemma_sum(l.line.sum, params, d);
    lemma_sum(here, params, d);
    lemma_sum(next, params, d);
    lemma_start_at(k, b, params, batch, (here, d));
    lemma_start_at(k, b, params, batch, (next, d));
    lemma_line(b, params, l.line, d);
}

/// A line that is a sum plus one start, or a sum less one start, is true at row `d` if that number
/// is not below 0. `x.1`: the index of the start.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_one_start(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    x: (IndexedWordSum, IndexSum),
    d: int,
)
    requires
        starts_known(k, b, params, batch) && k.at.requests < u32::MAX,
        x.0.words@.len() == 1 && (x.0.words@[0].0 == 1 || x.0.words@[0].0 == -1) && x.0.words@[0].1
            == start_place(k, x.1),
        names_param_of(params, x.0.sum.by) && names_param_of(params, x.1.by) && 0 <= sum_value(
            x.1,
            params,
            d,
        ) <= k.at.requests,
        ({
            let (t, c) = (
                tokens_before(batch, sum_value(x.1, params, d)),
                sum_value(x.0.sum, params, d),
            );
            if x.0.words@[0].0 == 1 {
                c + t >= 0
            } else {
                c - t >= 0
            }
        }),
    ensures
        line_true(b, params, x.0, d),
{
    lemma_start_at(k, b, params, batch, (x.1, d));
    lemma_line(b, params, x.0, d);
}

/// A law of the start of each batched request, or of the start after it, is true at row `d`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_start_law_true(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    x: (StartLaw, bool, IndexedLaw),
    d: int,
)
    requires
        starts_known(k, b, params, batch) && start_line(k, x.0, x.1, x.2),
        k.at.requests < u32::MAX && k.names.steps < k.params && k.names.batched_requests < k.params,
        0 <= d < sum_value(x.2.count, params, 0),
        x.0 is Each || x.0 is Below,
    ensures
        line_true(b, params, x.2.line, d),
{
    let l = x.2;
    lemma_counts(k, b, params, batch);
    lemma_sum(l.count, params, 0);
    let at = if x.0 is Each {
        IndexSum { c: 0, d: 1, by: None }
    } else {
        IndexSum { c: 1, d: 1, by: None }
    };
    assert(d < k.at.requests && l.line.words@.len() == 1 && l.line.words@[0] == (
        if x.0 is Each {
            1i64
        } else {
            -1i64
        },
        start_place(k, at),
    ) && l.line.sum.d == 0 && (if x.0 is Each {
        l.line.sum.c == 0 && l.line.sum.by is None
    } else {
        l.line.sum.c == 0 && l.line.sum.by == Some((1i64, k.names.steps))
    })) by {
        reveal(start_line);
    }
    lemma_sum(l.line.sum, params, d);
    lemma_sum(at, params, d);
    lemma_request_adds(batch, d);
    lemma_one_start(k, b, params, batch, (l.line, at), d);
}

/// A law of the first start, or of the one after the last batched request, is true.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_end_start(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    x: (StartLaw, bool, IndexedLaw),
    d: int,
)
    requires
        starts_known(k, b, params, batch) && start_line(k, x.0, x.1, x.2),
        k.at.requests < u32::MAX && k.names.steps < k.params && k.names.batched_requests < k.params,
        0 <= d < sum_value(x.2.count, params, 0),
        x.0 is First || x.0 is FirstNotPositive || x.0 is Last || x.0 is LastMost,
    ensures
        line_true(b, params, x.2.line, d),
{
    let l = x.2;
    lemma_counts(k, b, params, batch);
    lemma_sum(l.count, params, 0);
    reveal(start_line);
    let at = l.line.words@[0].1.at;
    lemma_sum(l.line.sum, params, d);
    lemma_sum(at, params, d);
    lemma_request_adds(batch, 0);
    lemma_request_adds(batch, k.at.requests as int);
    lemma_one_start(k, b, params, batch, (l.line, at), d);
}

/// A law of two neighbouring starts is true at row `d`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_pair_start(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    x: (StartLaw, bool, IndexedLaw),
    d: int,
)
    requires
        starts_known(k, b, params, batch) && start_line(k, x.0, x.1, x.2),
        k.at.requests < u32::MAX && k.names.steps < k.params && k.names.batched_requests < k.params,
        0 <= d < sum_value(x.2.count, params, 0),
        x.0 is Rises || x.0 is Runs,
    ensures
        line_true(b, params, x.2.line, d),
{
    let l = x.2;
    lemma_counts(k, b, params, batch);
    lemma_sum(l.count, params, 0);
    reveal(start_line);
    lemma_two_starts(k, b, params, batch, (l.line, x.0 is Runs), d);
}

/// The law `x` is true at row `d`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_start_law_at(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    x: (StartLaw, bool, IndexedLaw),
    d: int,
)
    requires
        starts_known(k, b, params, batch) && start_line(k, x.0, x.1, x.2),
        k.at.requests < u32::MAX && k.names.steps < k.params && k.names.batched_requests < k.params,
        0 <= d < sum_value(x.2.count, params, 0),
    ensures
        line_true(b, params, x.2.line, d),
{
    match x.0 {
        StartLaw::Each | StartLaw::Below => lemma_start_law_true(k, b, params, batch, x, d),
        StartLaw::Rises | StartLaw::Runs => lemma_pair_start(k, b, params, batch, x, d),
        StartLaw::Short => lemma_short_request(k, b, params, batch, x.2, x.1, d),
        _ => lemma_end_start(k, b, params, batch, x, d),
    }
}

/// The law `x` is true at all its rows.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_start_law(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    x: (StartLaw, bool, IndexedLaw),
)
    requires
        starts_known(k, b, params, batch) && start_line(k, x.0, x.1, x.2),
        k.at.requests < u32::MAX && k.names.steps < k.params && k.names.batched_requests < k.params,
    ensures
        law_holds(b, params, x.2),
{
    lemma_counts(k, b, params, batch);
    assert(names_param_of(params, x.2.count.by)) by {
        reveal(start_line);
    }
    reveal(law_holds);
    assert forall|d: int| 0 <= d < sum_value(x.2.count, params, 0) implies #[trigger] line_true(
        b,
        params,
        x.2.line,
        d,
    ) by {
        lemma_start_law_at(k, b, params, batch, x, d);
    }
}

/// The law `x`.
pub fn start_law(k: &StartsPlan, x: StartLaw, live: bool) -> (l: IndexedLaw)
    requires
        k.at.requests < u32::MAX && k.names.steps < k.params && k.names.batched_requests < k.params,
        x is Runs ==> live && k.all_run,
        x is Short ==> k.short is Some,
    ensures
        start_law_of(*k, l),
{
    let (steps, count) = (k.names.steps, k.names.batched_requests);
    let start = |at: super::laws::IndexSum| -> (p: WordPlace)
        ensures
            p == start_place(*k, at),
        { WordPlace { from: k.at.at, kind: k.at.kind, room: k.at.requests + 1, at } };
    let every = if live {
        times(0, 1, count)
    } else {
        just(k.at.requests as i64)
    };
    let (bound, sum, words) = match x {
        StartLaw::Each => (every, just(0), vec![(1, start(request_and(0)))]),
        StartLaw::Rises => (
            every,
            just(0),
            vec![(1, start(request_and(1))), (-1, start(request_and(0)))],
        ),
        StartLaw::Runs => (
            every,
            just(-1),
            vec![(1, start(request_and(1))), (-1, start(request_and(0)))],
        ),
        StartLaw::Short => (
            every,
            just(
                match k.short {
                    Some(m) => m as i64,
                    None => 0,
                },
            ),
            vec![(-1, start(request_and(1))), (1, start(request_and(0)))],
        ),
        StartLaw::Below => (every, times(0, 1, steps), vec![(-1, start(request_and(1)))]),
        StartLaw::First => (just(1), just(0), vec![(1, start(just(0)))]),
        StartLaw::FirstNotPositive => (just(1), just(0), vec![(-1, start(just(0)))]),
        StartLaw::Last => (just(1), times(0, -1, steps), vec![(1, start(every))]),
        StartLaw::LastMost => (just(1), times(0, 1, steps), vec![(-1, start(every))]),
    };
    let l = IndexedLaw { count: bound, line: IndexedWordSum { sum, words } };
    proof {
        assert(start_line(*k, x, live, l)) by {
            reveal(start_line);
        }
        reveal(start_law_of);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            starts_known(*k, b, params, batch) implies law_holds(b, params, l) by {
            lemma_start_law(*k, b, params, batch, (x, live, l));
        }
    }
    l
}

/// **Every law of the table**, among which verified startup looks for a fact. A plan without a
/// parameter for its steps or for its batched requests has none.
pub fn start_laws(k: &StartsPlan) -> (r: Vec<IndexedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] start_law_of(*k, r@[i]),
{
    let mut laws: Vec<IndexedLaw> = Vec::new();
    if k.at.requests == u32::MAX || k.names.steps >= k.params as u64 || k.names.batched_requests
        >= k.params as u64 {
        return laws;
    }
    laws.push(start_law(k, StartLaw::Each, true));
    laws.push(start_law(k, StartLaw::Each, false));
    laws.push(start_law(k, StartLaw::First, true));
    laws.push(start_law(k, StartLaw::FirstNotPositive, true));
    laws.push(start_law(k, StartLaw::Rises, true));
    laws.push(start_law(k, StartLaw::Rises, false));
    laws.push(start_law(k, StartLaw::Below, true));
    laws.push(start_law(k, StartLaw::Below, false));
    laws.push(start_law(k, StartLaw::Last, true));
    laws.push(start_law(k, StartLaw::Last, false));
    laws.push(start_law(k, StartLaw::LastMost, true));
    laws.push(start_law(k, StartLaw::LastMost, false));
    if k.short.is_some() {
        laws.push(start_law(k, StartLaw::Short, true));
        laws.push(start_law(k, StartLaw::Short, false));
    }
    if k.all_run {
        laws.push(start_law(k, StartLaw::Runs, true));
    }
    laws
}

} // verus!
