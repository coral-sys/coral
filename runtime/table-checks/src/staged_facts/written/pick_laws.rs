//! **The laws of the pick table** ([`pick_laws`], [`pick_once`]): an entry is the token index of an
//! output, so it is one of the record's batch tokens, and no two entries in use are the same. An
//! entry after the last output is 0, which is a batch token of every record too.
use super::super::record_params::ParamNames;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::tokens_before,
    record_picks::{
        output_count_before, gives, lemma_emitting, lemma_nth_output, lemma_output_runs,
        lemma_starts_between, output_token, pick_entry, picks_match, picks_of_request, picks_rest,
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of, word_of};
use super::super::record_writer::PicksWritePlan;
#[cfg(verus_keep_ghost)]
use super::{
    cell_laws::counted,
    laws::{counts, law_holds, line_fits, line_value, once_holds, place_word, sum_value},
    picks::pick_words,
    word_laws::{
        spec_word_per_index, keeps, lemma_each, lemma_line_is, lemma_word_law, line_is, word_keeps,
    },
};
use super::laws::{IndexedLaw, DistinctLaw, IndexSum};
use super::word_laws::{all_of_class, below, each, least, line_of, live_of_class, WordBound};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use vstd::prelude::*;

verus! {

/// What verified startup knows of a plan's pick table.
#[derive(Clone, Copy)]
pub struct PickPlan {
    /// Where it goes.
    pub w: PicksWritePlan,
    /// Which parameter is which count.
    pub names: ParamNames,
    /// How many parameters the plan has.
    pub params: usize,
}

/// **What a record wrote into the table**: the token indexes of its outputs (`picks_match` of the
/// table's words), for a batch that has a step, under parameters that count it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn picks_known(k: PickPlan, b: Seq<u8>, params: Seq<i64>, batch: Batch) -> bool {
    &&& picks_match(pick_words(b, k.w), batch) && batch.wf() && counted(params, k.names, batch)
    &&& params.len() == k.params && tokens_before(batch, batch.requests@.len() as int) > 0
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn pick_law(k: PickPlan, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
        picks_known(k, b, params, batch) ==> law_holds(b, params, l)
}

/// `o` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn pick_once_law(k: PickPlan, o: DistinctLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
        picks_known(k, b, params, batch) ==> once_holds(b, params, o)
}

/// Entry `d` of the table.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills
pub open spec fn entry(b: Seq<u8>, k: PickPlan, d: int) -> int {
    word_of(b, column_at(k.w.at, k.w.kind, k.w.entries as int), d)
}

/// Entry `d` of the table is word `d` of its words, and the table has `entries` words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_entry_word(k: PickPlan, b: Seq<u8>, d: int)
    requires
        0 <= d < k.w.entries,
    ensures
        pick_words(b, k.w).len() == k.w.entries,
        entry(b, k, d) == pick_words(b, k.w)[d],
{
    lemma_words_of(b, column_at(k.w.at, k.w.kind, k.w.entries as int));
}

/// The outputs of the record fit the table.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_outputs_fit(k: PickPlan, b: Seq<u8>, params: Seq<i64>, batch: Batch)
    requires
        picks_known(k, b, params, batch),
    ensures
        output_count_before(batch, batch.requests@.len() as int) <= k.w.entries,
{
    reveal(picks_known);
    reveal(picks_match);
    lemma_words_of(b, column_at(k.w.at, k.w.kind, k.w.entries as int));
}

/// An entry in use is the token index of output `at.1` of batched request `at.0`, a batch token of
/// the record.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_used(k: PickPlan, b: Seq<u8>, params: Seq<i64>, batch: Batch, d: int) -> (at: (
    int,
    int,
))
    requires
        picks_known(k, b, params, batch),
        0 <= d < output_count_before(batch, batch.requests@.len() as int),
    ensures
        gives(batch, at.0, at.1) && output_count_before(batch, at.0) + at.1 == d,
        entry(b, k, d) == output_token(batch, at.0, at.1),
        0 <= output_token(batch, at.0, at.1) < tokens_before(batch, batch.requests@.len() as int),
{
    let ws = pick_words(b, k.w);
    lemma_outputs_fit(k, b, params, batch);
    reveal(picks_known);
    reveal(picks_match);
    let at = lemma_nth_output(batch, d, batch.requests@.len() as int);
    assert(picks_of_request(ws, batch, at.0));
    reveal(picks_of_request);
    assert(pick_entry(ws, batch, at.0, at.1));
    lemma_entry_word(k, b, d);
    lemma_output_runs(batch, at.0, at.1);
    batch.lemma_batch();
    at
}

/// Every entry, in use or not, is a batch token of the record.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_entry(k: PickPlan, b: Seq<u8>, params: Seq<i64>, batch: Batch, d: int)
    requires
        picks_known(k, b, params, batch),
        0 <= d < k.w.entries,
    ensures
        0 <= entry(b, k, d) < tokens_before(batch, batch.requests@.len() as int),
{
    if d < output_count_before(batch, batch.requests@.len() as int) {
        let at = lemma_used(k, b, params, batch, d);
    } else {
        reveal(picks_known);
        reveal(picks_match);
        reveal(picks_rest);
        lemma_emitting(batch, 0, batch.requests@.len() as int);
        lemma_entry_word(k, b, d);
    }
}

/// Later outputs have larger token indexes.
proof fn lemma_outputs_rise(batch: Batch, x: (int, int), y: (int, int))
    requires
        batch.wf() && gives(batch, x.0, x.1) && gives(batch, y.0, y.1),
        output_count_before(batch, x.0) + x.1 < output_count_before(batch, y.0) + y.1,
    ensures
        output_token(batch, x.0, x.1) < output_token(batch, y.0, y.1),
{
    lemma_output_runs(batch, x.0, x.1);
    lemma_output_runs(batch, y.0, y.1);
    if y.0 < x.0 {
        lemma_emitting(batch, y.0, x.0);
    } else if x.0 < y.0 {
        lemma_starts_between(batch, x.0 + 1, y.0);
    }
}

/// The law that the entries keep a bound that every token index of the record keeps: all entries of
/// the table, or those in use (`live`).
fn entry_law(k: &PickPlan, s: WordBound, live: bool) -> (l: IndexedLaw)
    requires
        s.sum.d == 0 && (s.sum.by matches Some(p) ==> p.1 < k.params) && (live ==> k.names.picks
            < k.params),
        forall|b: Seq<u8>, params: Seq<i64>, batch: Batch, x: int| #[trigger]
            picks_known(*k, b, params, batch) && 0 <= x < tokens_before(
                batch,
                batch.requests@.len() as int,
            ) ==> #[trigger] keeps(params, s, x),
    ensures
        pick_law(*k, l),
{
    let bound = if live {
        live_of_class(k.names.picks)
    } else {
        all_of_class(k.w.entries)
    };
    let p = each(k.w.at, k.w.kind, k.w.entries);
    let l = IndexedLaw { count: bound, line: line_of(p, s) };
    proof {
        reveal(pick_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            picks_known(*k, b, params, batch) implies law_holds(b, params, l) by {
            assert(params.len() == k.params && sum_value(bound, params, 0) <= k.w.entries) by {
                lemma_outputs_fit(*k, b, params, batch);
                reveal(picks_known);
                reveal(counted);
            }
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] word_keeps(
                b,
                params,
                (p, s),
                d,
            ) by {
                lemma_each(b, params, p, d);
                lemma_entry(*k, b, params, batch, d);
            }
            lemma_word_law(b, params, l, (p, s));
        }
    }
    l
}

/// **Every law of a single entry**, among which verified startup looks for a fact: at least 0, and
/// below the number of the record's steps. A plan without a parameter for that number has no law
/// that needs it.
pub fn pick_laws(k: &PickPlan) -> (r: Vec<IndexedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] pick_law(*k, r@[i]),
{
    let mut laws: Vec<IndexedLaw> = Vec::new();
    if let Some(low) = least(0) {
        laws.push(entry_law(k, low, false));
        if k.names.picks < k.params as u64 {
            laws.push(entry_law(k, low, true));
        }
    }
    if k.names.steps < k.params as u64 {
        let high = below(k.names.steps);
        proof {
            assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch, x: int| #[trigger]
                picks_known(*k, b, params, batch) && 0 <= x < tokens_before(
                    batch,
                    batch.requests@.len() as int,
                ) implies #[trigger] keeps(params, high, x) by {
                reveal(picks_known);
                reveal(counted);
            }
        }
        laws.push(entry_law(k, high, false));
        if k.names.picks < k.params as u64 {
            laws.push(entry_law(k, high, true));
        }
    }
    laws
}

/// **No two outputs of a record have the same entry.**
pub fn pick_once(k: &PickPlan) -> (o: DistinctLaw)
    requires
        k.names.picks < k.params,
    ensures
        pick_once_law(*k, o),
{
    let p = each(k.w.at, k.w.kind, k.w.entries);
    let s = WordBound { up: true, sum: IndexSum { c: 0, d: 0, by: None } };
    let o = DistinctLaw { count: live_of_class(k.names.picks), line: line_of(p, s), live: false };
    proof {
        reveal(pick_once_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            picks_known(*k, b, params, batch) implies once_holds(b, params, o) by {
            lemma_once(*k, b, params, batch, o);
        }
    }
    o
}

/// Two entries in use are different.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_once(k: PickPlan, b: Seq<u8>, params: Seq<i64>, batch: Batch, o: DistinctLaw)
    requires
        picks_known(k, b, params, batch) && k.names.picks < k.params,
        o.count == (IndexSum { c: 0, d: 0, by: Some((1i64, k.names.picks)) }) && sum_value(
            o.count,
            params,
            0,
        ) == params[k.names.picks as int],
        line_is(
            o.line,
            spec_word_per_index(k.w.at, k.w.kind, k.w.entries),
            WordBound { up: true, sum: IndexSum { c: 0, d: 0, by: None } },
        ),
    ensures
        once_holds(b, params, o),
{
    let (p, s) = (
        spec_word_per_index(k.w.at, k.w.kind, k.w.entries),
        WordBound { up: true, sum: IndexSum { c: 0, d: 0, by: None } },
    );
    let n = output_count_before(batch, batch.requests@.len() as int);
    assert(batch.wf() && params.len() == k.params && params[k.names.picks as int] == n && n
        <= k.w.entries) by {
        lemma_outputs_fit(k, b, params, batch);
        reveal(picks_known);
        reveal(counted);
    }
    reveal(once_holds);
    assert forall|d: int| 0 <= d < n implies #[trigger] line_fits(params, o.line, d) && line_value(
        b,
        params,
        o.line,
        d,
    ) == entry(b, k, d) by {
        lemma_each(b, params, p, d);
        lemma_line_is(b, params, o.line, (p, s), d);
        super::word_laws::lemma_plain_line(b, params, o.line, p, d);
    }
    assert forall|d: int, x: int| #[trigger]
        counts(b, params, o, d) && #[trigger] counts(b, params, o, x) && d != x implies line_value(
        b,
        params,
        o.line,
        d,
    ) != line_value(b, params, o.line, x) by {
        assert(line_fits(params, o.line, d) && line_fits(params, o.line, x));
        let (at, to) = (lemma_used(k, b, params, batch, d), lemma_used(k, b, params, batch, x));
        if d < x {
            lemma_outputs_rise(batch, at, to);
        } else {
            lemma_outputs_rise(batch, to, at);
        }
    }
}

} // verus!
