//! **Where the reads of a group start, right as the window writer writes them**
//! (`lemma_starts_said`, in the block's words). For a store that is read through a window the block
//! has the first position of each step's read, by the batch's own positions (`window_written`). A
//! plan whose batch tokens are computed in groups names the same words in its tables of groups
//! (`GroupTables::near`, `whole`), where they must be what the session told of the batch token.
//! This holds if
//!
//! - verified startup finds a window writer that writes the plan's words, with the same number of
//!   positions (`lows_placed`);
//! - the session tells of each step at the batch's position, no group begins before the window of
//!   its last token, and no read of a whole request is longer than the plan's number
//!   (`token_aux_inputs_match_batch`). Each step checks this (`token_aux_inputs_match_batch_x`).
use super::super::record_aux_inputs::{TokenAuxiliaryInput, GroupTables};
#[cfg(verus_keep_ghost)]
use super::super::record_aux_inputs::{first_of, starts_say, AuxiliaryInputTables};
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{lemma_next_tokens, tokens_before};
#[cfg(verus_keep_ghost)]
use super::super::record_check::{parts_apart, InboxPart};
use super::super::record_check::InvocationPlaces;
#[cfg(verus_keep_ghost)]
use super::super::record_writer::placed;
use super::super::record_writer::{place, PlanBlockWriter};
#[cfg(verus_keep_ghost)]
use super::{
    cell_laws::runs,
    cells::lemma_starts_rise,
    placed_words::{block_words, lemma_block_words, lemma_placed_fits},
    plan::{block_written, window_there, StepGives},
    window_laws::{lowest, window_written},
};
use crate::batch::Batch;
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of, word_of, words_of};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Once a plan
/// The `i`-th window writer writes table `x.0`, `n` words of it, for reads of `x.1` positions.
spec fn low_there(
    w: PlanBlockWriter,
    parts: Seq<InboxPart>,
    n: int,
    x: (TableAt, u32),
    i: int,
) -> bool {
    let v = w.windows_plan@[i];
    &&& v.back == x.1 && v.low.1 == WordKindData::I32 && placed(
        parts,
        x.0,
        WordKindData::I32,
        n,
        v.low.0 as int,
    )
    &&& v.store < w.cells_plans@.len() && n <= w.cells_plans@[v.store as int].tokens
}

/// Some window writer writes table `x.0`, for reads of `x.1` positions.
#[verifier::opaque]
spec fn low_placed(w: PlanBlockWriter, parts: Seq<InboxPart>, n: int, x: (TableAt, u32)) -> bool {
    exists|i: int| 0 <= i < w.windows_plan@.len() && #[trigger] low_there(w, parts, n, x, i)
}

/// **A window writer writes each table of first positions that the plan's groups have.**
pub closed spec fn lows_placed(w: PlanBlockWriter, t: InvocationPlaces) -> bool {
    t.aux_inputs matches Some(f) ==> (f.groups matches Some(g) ==> {
        &&& g.near matches Some(x) ==> low_placed(w, t.parts@, f.tokens as int, x)
        &&& g.whole matches Some(x) ==> low_placed(w, t.parts@, f.tokens as int, x)
    })
}

/// `low_placed`, decided.
fn check_low_placed(w: &PlanBlockWriter, t: &InvocationPlaces, n: u32, x: &(TableAt, u32)) -> (r:
    bool)
    ensures
        r ==> low_placed(*w, t.parts@, n as int, *x),
{
    let Ok(at) = place(t.parts.as_slice(), x.0, WordKindData::I32, n as u64) else {
        return false;
    };
    let mut i: usize = 0;
    while i < w.windows_plan.len()
        invariant
            placed(t.parts@, x.0, WordKindData::I32, n as int, at as int),
        decreases w.windows_plan@.len() - i,
    {
        let v = &w.windows_plan[i];
        if v.low.0 == at && v.back == x.1 && matches!(v.low.1, WordKindData::I32) && v.store
            < w.cells_plans.len() && n <= w.cells_plans[v.store].tokens {
            proof {
                reveal(low_placed);
                assert(low_there(*w, t.parts@, n as int, *x, i as int));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// `lows_placed`, decided.
pub fn check_lows_placed(w: &PlanBlockWriter, t: &InvocationPlaces) -> (r: bool)
    ensures
        r ==> lows_placed(*w, *t),
{
    let Some(f) = &t.aux_inputs else {
        return true;
    };
    let Some(g) = &f.groups else {
        return true;
    };
    let near = match &g.near {
        Some(x) => check_low_placed(w, t, f.tokens, x),
        None => true,
    };
    let whole = match &g.whole {
        Some(x) => check_low_placed(w, t, f.tokens, x),
        None => true,
    };
    near && whole
}

// ---------------------------------------------------------------- A step
/// The session tells of the batch token at position `pos`, its group begins no earlier than its
/// window, and the plan's number allows a read of its whole request.
// verus-lint: allow(no-new-open-spec): the term that `token_aux_inputs_match_batch` is matched on
pub open spec fn aux_input_at(r: TokenAuxiliaryInput, pos: int, g: GroupTables) -> bool {
    &&& r.pos == pos
    &&& g.near matches Some(x) ==> pos < r.first + x.1
    &&& g.whole matches Some(x) ==> pos < x.1
}

/// **The session tells of each step of the batch, in the batch's order and at the batch's own
/// positions.**
#[verifier::opaque]
pub open spec fn token_aux_inputs_match_batch(
    batch: Batch,
    token_aux_inputs: Seq<TokenAuxiliaryInput>,
    g: GroupTables,
) -> bool {
    &&& token_aux_inputs.len() == tokens_before(batch, batch.requests@.len() as int)
    &&& forall|s: int, i: int| #[trigger]
        runs(batch, s, i) ==> aux_input_at(
            token_aux_inputs[tokens_before(batch, s) + i],
            batch.requests@[s].old + i,
            g,
        )
}

/// `aux_input_at`, decided.
fn check_aux_input_at_position(r: &TokenAuxiliaryInput, pos: usize, g: &GroupTables) -> (ok: bool)
    ensures
        ok ==> aux_input_at(*r, pos as int, *g),
{
    let near = match &g.near {
        Some(x) => (pos as u64) < r.first as u64 + x.1 as u64,
        None => true,
    };
    let whole = match &g.whole {
        Some(x) => (pos as u64) < x.1 as u64,
        None => true,
    };
    r.pos as usize == pos && near && whole
}

/// `token_aux_inputs_match_batch`, decided.
pub fn token_aux_inputs_match_batch_x(
    batch: &Batch,
    token_aux_inputs: &[TokenAuxiliaryInput],
    g: &GroupTables,
) -> (r: bool)
    requires
        batch.wf(),
    ensures
        r ==> token_aux_inputs_match_batch(*batch, token_aux_inputs@, *g),
{
    let requests = batch.requests.len();
    let (mut at, mut s): (usize, usize) = (0, 0);
    proof {
        lemma_starts_rise(*batch, 0, 0);
    }
    while s < requests
        invariant
            requests == batch.requests@.len() && s <= requests && at == tokens_before(
                *batch,
                s as int,
            ) && at <= token_aux_inputs@.len(),
            forall|x: int, i: int|
                x < s && #[trigger] runs(*batch, x, i) ==> aux_input_at(
                    token_aux_inputs@[tokens_before(*batch, x) + i],
                    batch.requests@[x].old + i,
                    *g,
                ),
        decreases requests - s,
    {
        let request = &batch.requests[s];
        let (old, count) = (request.old, request.count);
        if count > token_aux_inputs.len() - at {
            return false;
        }
        let mut i: usize = 0;
        while i < count
            invariant
                s < requests == batch.requests@.len() && old == batch.requests@[s as int].old
                    && count == batch.requests@[s as int].count && i <= count && at + count
                    <= token_aux_inputs@.len() && at + count <= usize::MAX,
                at == tokens_before(*batch, s as int),
                forall|j: int|
                    0 <= j < i ==> aux_input_at(#[trigger] token_aux_inputs@[at + j], old + j, *g),
            decreases count - i,
        {
            if old > usize::MAX - i || !check_aux_input_at_position(
                &token_aux_inputs[at + i],
                old + i,
                g,
            ) {
                return false;
            }
            i += 1;
        }
        proof {
            lemma_next_tokens(*batch, s as int);
            assert forall|x: int, i: int|
                x < s + 1 && #[trigger] runs(*batch, x, i) implies aux_input_at(
                token_aux_inputs@[tokens_before(*batch, x) + i],
                batch.requests@[x].old + i,
                *g,
            ) by {
                if x == s {
                    assert(aux_input_at(token_aux_inputs@[at + i], old + i, *g));
                }
            }
        }
        at += count;
        s += 1;
    }
    proof {
        reveal(token_aux_inputs_match_batch);
    }
    at == token_aux_inputs.len()
}

// ---------------------------------------------------------------- The words
/// Batch token `t` is step `at.1` of batched request `at.0`.
proof fn lemma_step_of(batch: Batch, n: int, t: int) -> (at: (int, int))
    requires
        0 <= n <= batch.requests@.len() && 0 <= t < tokens_before(batch, n),
    ensures
        runs(batch, at.0, at.1) && t == tokens_before(batch, at.0) + at.1,
    decreases n,
{
    lemma_starts_rise(batch, 0, n);
    if n == 0 {
        (0, 0)
    } else {
        lemma_next_tokens(batch, n - 1);
        if t < tokens_before(batch, n - 1) {
            lemma_step_of(batch, n - 1, t)
        } else {
            (n - 1, t - tokens_before(batch, n - 1))
        }
    }
}

/// The block's words of table `x.0` are the first positions of windows of `x.1` positions, by
/// where the session told of the batch tokens. `at`: the block's parts and its bytes.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_low_words(
    at: (Seq<InboxPart>, Seq<u8>),
    w: PlanBlockWriter,
    r: StepGives,
    g: GroupTables,
    n: int,
    x: (TableAt, u32),
)
    requires
        parts_apart(at.0) && 0 <= n,
        block_written(at.1, w, r) && low_placed(w, at.0, n, x) && token_aux_inputs_match_batch(
            r.batch,
            r.token_aux_inputs,
            g,
        ),
    ensures
        block_words(at.0, at.1, x.0, WordKindData::I32, n as nat) matches Some(ws) && ws.len() == n
            && forall|t: int|
            0 <= t < n ==> #[trigger] ws[t] == if t < r.token_aux_inputs.len() {
                lowest(r.token_aux_inputs[t].pos as int, x.1 as int)
            } else {
                0int
            },
{
    let (parts, b) = at;
    reveal(low_placed);
    let i = choose|i: int|
        0 <= i < w.windows_plan@.len() && #[trigger] low_there(w, parts, n, x, i);
    let v = w.windows_plan@[i];
    assert(window_there(b, w, r, i)) by {
        reveal(block_written);
    }
    let requests = r.batch.requests@.len() as int;
    let c = column_at(v.low.0, WordKindData::I32, n);
    lemma_placed_fits(parts, x.0, WordKindData::I32, n, v.low.0 as int);
    lemma_block_words(parts, b, x.0, WordKindData::I32, n as nat, v.low.0 as int);
    lemma_words_of(b, c);
    assert forall|t: int| 0 <= t < n implies #[trigger] words_of(b, c)[t] == if t
        < r.token_aux_inputs.len() {
        lowest(r.token_aux_inputs[t].pos as int, x.1 as int)
    } else {
        0int
    } by {
        reveal(token_aux_inputs_match_batch);
        reveal(window_written);
        if t < r.token_aux_inputs.len() {
            let (s, j) = lemma_step_of(r.batch, requests, t);
            assert(runs(r.batch, s, j));
            assert(aux_input_at(r.token_aux_inputs[t], r.batch.requests@[s].old + j, g));
        }
        let tokens = w.cells_plans@[v.store as int].tokens as int;
        assert(word_of(b, column_at(v.low.0, v.low.1, tokens), t) == if t
            < r.token_aux_inputs.len() {
            lowest(r.token_aux_inputs[t].pos as int, x.1 as int)
        } else {
            0int
        });
        reveal(word_of);
    }
}

/// **A block that its writers filled says where the reads of each batch token of a group start**,
/// in its words of the plan's tables of first positions.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_starts_said(
    b: Seq<u8>,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    r: StepGives,
    f: AuxiliaryInputTables,
    g: GroupTables,
)
    requires
        parts_apart(t.parts@),
        block_written(b, w, r) && lows_placed(w, t) && token_aux_inputs_match_batch(
            r.batch,
            r.token_aux_inputs,
            g,
        ),
        t.aux_inputs == Some(f) && f.groups == Some(g),
    ensures
        g.near matches Some(x) ==> block_words(
            t.parts@,
            b,
            x.0,
            WordKindData::I32,
            f.tokens as nat,
        ) matches Some(s) && starts_say(s, f.tokens as int, r.token_aux_inputs, Some(x.1 as int)),
        g.whole matches Some(x) ==> block_words(
            t.parts@,
            b,
            x.0,
            WordKindData::I32,
            f.tokens as nat,
        ) matches Some(s) && starts_say(s, f.tokens as int, r.token_aux_inputs, None),
{
    let n = f.tokens as int;
    assert forall|k: int| 0 <= k < r.token_aux_inputs.len() implies ({
        let x = #[trigger] r.token_aux_inputs[k];
        &&& g.near matches Some(y) ==> first_of(x, y.1 as int) == lowest(x.pos as int, y.1 as int)
        &&& g.whole matches Some(y) ==> lowest(x.pos as int, y.1 as int) == 0
    }) by {
        reveal(token_aux_inputs_match_batch);
        let (s, j) = lemma_step_of(r.batch, r.batch.requests@.len() as int, k);
        assert(runs(r.batch, s, j));
        assert(aux_input_at(r.token_aux_inputs[k], r.batch.requests@[s].old + j, g));
    }
    if let Some(x) = g.near {
        lemma_low_words((t.parts@, b), w, r, g, n, x);
        reveal(starts_say);
    }
    if let Some(x) = g.whole {
        lemma_low_words((t.parts@, b), w, r, g, n, x);
        reveal(starts_say);
    }
}

/// Case: a batch token that the session tells of one position too far is refused before a word is
/// written. Its first position would be another token's.
proof fn control_aux_input_wrong_position(
    batch: Batch,
    token_aux_inputs: Seq<TokenAuxiliaryInput>,
    g: GroupTables,
    s: int,
    i: int,
)
    requires
        runs(batch, s, i) && token_aux_inputs[tokens_before(batch, s) + i].pos
            == batch.requests@[s].old + i + 1,
    ensures
        !token_aux_inputs_match_batch(batch, token_aux_inputs, g),
{
    reveal(token_aux_inputs_match_batch);
    if token_aux_inputs_match_batch(batch, token_aux_inputs, g) {
        assert(aux_input_at(
            token_aux_inputs[tokens_before(batch, s) + i],
            batch.requests@[s].old + i,
            g,
        ));
    }
}

} // verus!
