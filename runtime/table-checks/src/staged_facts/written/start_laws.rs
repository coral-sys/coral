//! **The laws of a table of starts** ([`start_law`], [`start_laws`]), wherever it lies
//! ([`StartsAt`]): the starts of a store of pages (`cell_laws` reads them here) and the table that
//! a store of states has for itself. The first start is 0, they never decrease, and the start after
//! the last batched request is the number of the record's steps. Two more laws ask something of the
//! batch: that each batched request runs a step, and that none runs more than a given number.
use super::super::record_params::ParamNames;
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{lemma_next_tokens, lemma_no_more_tokens, tokens_before};
#[cfg(verus_keep_ghost)]
use super::super::record_states::starts_say;
use super::laws::{IndexedWordSum, IndexedLaw, WordPlace};
#[cfg(verus_keep_ghost)]
use super::laws::{names_param_of, law_holds, line_true, place_fits, place_word, sum_value, IndexSum};
use super::cell_laws::{just, request_and, times};
#[cfg(verus_keep_ghost)]
use super::{
    cell_laws::{counted, lemma_line, lemma_sum},
    cells::lemma_starts_rise,
    list_laws::{lemma_starts_word, starts_words},
};
use super::list_laws::StartsAt;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, word_of};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use vstd::prelude::*;

verus! {

/// What verified startup knows of a table of starts.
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
    &&& starts_say(starts_words(b, k.at), batch.den(), k.at.requests as int)
    &&& counted(params, k.names, batch) && params.len() == k.params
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
pub(super) proof fn lemma_start_at(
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
    lemma_starts_word(b, k.at, batch);
    let s = sum_value(x.0, params, x.1);
    assert(word_of(b, column_at(k.at.at, k.at.kind, k.at.requests + 1), s) == tokens_before(
        batch,
        s,
    ));
}

/// The starts never decrease: from one to the next there are the steps of that batched request, and
/// none after the last one.
pub(super) proof fn lemma_request_adds(batch: Batch, d: int)
    requires
        0 <= d,
    ensures
        tokens_before(batch, 0) == 0 <= tokens_before(batch, d) <= tokens_before(batch, d + 1)
            <= tokens_before(batch, batch.requests@.len() as int),
        tokens_before(batch, d + 1) - tokens_before(batch, d) == if d < batch.requests@.len() {
            batch.requests@[d].count as int
        } else {
            0
        },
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
    } else {
        lemma_no_more_tokens(batch, d);
        lemma_no_more_tokens(batch, d + 1);
        lemma_starts_rise(batch, 0, n);
    }
}

/// `l` has the rows and the line of the law `x`, and the parameters that it reads are there.
/// `live`: for the live batched requests, or at the start after them. Otherwise for all that the
/// table has room for, or at its last start.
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
    &&& live ==> k.names.batched_requests < k.params
    &&& (x is Below || x is Last || x is LastMost) ==> k.names.steps < k.params
    &&& match x {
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

/// The parameters have the number of the steps and of the batched requests where the plan has them,
/// and the table has room for the batch.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_counts(k: StartsPlan, b: Seq<u8>, params: Seq<i64>, batch: Batch)
    requires
        starts_known(k, b, params, batch),
    ensures
        params.len() == k.params && batch.requests@.len() <= k.at.requests,
        k.names.steps < k.params ==> params[k.names.steps as int] == tokens_before(
            batch,
            batch.requests@.len() as int,
        ),
        k.names.batched_requests < k.params ==> params[k.names.batched_requests as int]
            == batch.requests@.len(),
{
    reveal(starts_known);
    reveal(counted);
}

/// A law of two neighbouring starts is true at row `d`: the next start is not below this one, not
/// above it by more than `short`, or above it where each batched request runs a step.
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
        starts_known(k, b, params, batch) && start_line(k, x.0, x.1, x.2) && k.at.requests
            < u32::MAX,
        0 <= d < sum_value(x.2.count, params, 0),
        x.0 is Rises || x.0 is Runs || x.0 is Short,
    ensures
        line_true(b, params, x.2.line, d),
{
    let (l, n) = (x.2, batch.requests@.len() as int);
    let (here, next) = (IndexSum { c: 0, d: 1, by: None }, IndexSum { c: 1, d: 1, by: None });
    lemma_counts(k, b, params, batch);
    lemma_sum(l.count, params, 0);
    reveal(start_line);
    assert(d < n ==> (k.all_run ==> batch.requests@[d].count >= 1) && (k.short matches Some(m)
        ==> batch.requests@[d].count <= m)) by {
        reveal(starts_known);
        reveal(requests_run);
        reveal(requests_short);
    }
    lemma_sum(l.line.sum, params, d);
    lemma_sum(here, params, d);
    lemma_sum(next, params, d);
    lemma_request_adds(batch, d);
    lemma_start_at(k, b, params, batch, (here, d));
    lemma_start_at(k, b, params, batch, (next, d));
    lemma_line(b, params, l.line, d);
}

/// A law of the start of row `d`, or of the next one, is true at row `d`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_row_start(
    k: StartsPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    batch: Batch,
    x: (StartLaw, bool, IndexedLaw),
    d: int,
)
    requires
        starts_known(k, b, params, batch) && start_line(k, x.0, x.1, x.2) && k.at.requests
            < u32::MAX,
        0 <= d < sum_value(x.2.count, params, 0),
        x.0 is Each || x.0 is Below,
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
    lemma_request_adds(batch, d);
    lemma_start_at(k, b, params, batch, (at, d));
    lemma_line(b, params, l.line, d);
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
        starts_known(k, b, params, batch) && start_line(k, x.0, x.1, x.2) && k.at.requests
            < u32::MAX,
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
    lemma_start_at(k, b, params, batch, (at, d));
    lemma_line(b, params, l.line, d);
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
        starts_known(k, b, params, batch) && start_line(k, x.0, x.1, x.2) && k.at.requests
            < u32::MAX,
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
        if x.0 is Rises || x.0 is Runs || x.0 is Short {
            lemma_pair_start(k, b, params, batch, x, d);
        } else if x.0 is Each || x.0 is Below {
            lemma_row_start(k, b, params, batch, x, d);
        } else {
            lemma_end_start(k, b, params, batch, x, d);
        }
    }
}

/// The law `x`.
pub fn start_law(k: &StartsPlan, x: StartLaw, live: bool) -> (l: IndexedLaw)
    requires
        k.at.requests < u32::MAX,
        live ==> k.names.batched_requests < k.params,
        (x is Below || x is Last || x is LastMost) ==> k.names.steps < k.params,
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
