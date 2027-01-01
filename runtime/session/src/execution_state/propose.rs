//! **A pass goes out** (`ExecutionState::propose`): one record of a plan that only proposes, such
//! as a small model that proposes a request's next tokens. It runs no step of a request and brings
//! back no output. Nothing is said of the words that it leaves for the host
//! ([`super::passes::PassLeft`]).
//!
//! **Its caller names tokens and sees none.** The proposing model goes on from tokens: those of the
//! prompt, and the last one that a request was given. The caller says which token stands where
//! ([`AskedWord`]), and the session puts it there. A request's own token is one that was delivered.
//! An output that waits for its delivery is refused, so no token leaves the session before its gate
//! lets it out.
use super::*;
use super::names::{InvocationId, StepName};
use super::open::{pass_number, pass_store};
use super::record_kinds::Noted;
use super::runs::stopped_by;
#[cfg(verus_keep_ghost)]
use super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::proved::{
    kept_outputs::lemma_kind_proposes,
    passed::{lemma_passed, lemma_passed_holds},
    pass_names::names_beside,
};
#[cfg(verus_keep_ghost)]
use super::steps::{
    propose::{
        restore_submitted_right, copy_ready, library_stores_after_pass, pass_sent,
        engine_after_pass, passed_out,
    },
    quiet::engine_same,
    run::SessionTransition,
};
// A type that `send_built` names in what it returns, so plain cargo reads it too.
use super::steps::propose::Passing;
#[cfg(verus_keep_ghost)]
use super::submit::send::noted;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    each_table::pass_table_index,
    groups::lemma_state,
    outs::steps_in_flight,
    submit::copy::copy_gives,
    submit::pass::{lemma_pass_listed, pass_gives, pass_made},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::notes::{owed_reqs, InFlight};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{last_run_batched_requests, same_requests};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_check::{
        plain::{plain_checked, PlainCheckInputs},
        plain_pages::{passes_given, RequestsOfPass},
    },
    record_writer::plain::{runs_inside, words_placed},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::inbox_given;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{records_longer, skipped};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use coral_runtime_execution::session::control::{CallErr, OpList, CallRefusal};
use coral_runtime_execution::session::path::submit::pass::PassCacheInput;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::record_check::plain::PlainBlock;
use coral_plan_ir::data::kind_width;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::PassPositions;
use coral_runtime_table_checks::staged_facts::FactScratch;
use coral_runtime_table_checks::staged_facts::record_writer::plain::PlainRun;
use coral_collections::ragged::Ragged;
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::tensor::TensorRef;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorCodec, TensorDataV};
use coral_spec::model::value::WordKindData;

pub use asked::AskedWord;

mod held;
use held::slices_of;

/// What stands at one place of a pass's block, in a module of its own: Verus generates accessors
/// for its data variants, which carry no documentation.
mod asked {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::super::names::StepName;
    use vstd::prelude::*;

    #[cfg(verus_keep_ghost)]
    use coral_runtime_session_tables::origins::CellContents;

    verus! {

/// One word of a pass's block, given as a number or by a name.
#[derive(Clone, Copy)]
pub enum AskedWord {
    /// The caller's own number: a length, a position, a page.
    Number(i64),
    /// Token `row` of the input of the request that `root` names.
    Input {
        /// The request's root.
        root: StepName,
        /// The token's place in the input.
        row: u32,
    },
    /// The token that was delivered at this step, which its request goes on from.
    Delivered(StepName),
    /// The cached position where place `at` of batched request `row` lies, by the engine's own
    /// block table.
    Cell {
        /// The batch index, in the last submitted step.
        row: u32,
        /// The place in its request.
        at: u32,
    },
    /// The positions of batched request `row` up to `to`, counted from the first page that the last
    /// submitted step lists for it.
    HeldLength {
        /// The batch index, in the last submitted step.
        row: u32,
        /// The end, counted from the start of its request.
        to: u32,
    },
    /// The first position of batched request `row` from which the plan's own cache may be read,
    /// by the session's own number, counted as in `HeldLength`.
    OwnFirst {
        /// The batch index, in the last submitted step.
        row: u32,
    },
}

} // verus!
}

verus! {

/// **What stands for the next token at the last position of a page**, whoever writes that position:
/// token 0, which every vocabulary has. The next token lies in the next page, so the cached
/// position would keep something of a text that another request which goes on from this page need
/// not have.
pub const BEHIND_A_PAGE: i64 = 0;

/// Words of one kind that follow one another in a pass's block, in the part that goes to `buffer`.
pub struct AskedRun {
    /// The buffer of the plan.
    pub buffer: u64,
    /// The kind of its words.
    pub kind: WordKindData,
    /// The words.
    pub words: Vec<AskedWord>,
}

/// One pass of the record: what it does in the plan's own cache for each batched request of the
/// last submitted step.
pub struct AskedStage {
    /// The positions that are there and those that it adds, one pair for each batched request.
    pub requests: Vec<PassPositions>,
    /// How many positions of a request it looks back over at most, those that the record adds
    /// included; 0: as many as there are.
    pub reach: u32,
}

/// The one word of `t`, if it has exactly one.
// verus-lint: allow(no-new-open-spec): three facts of one tensor
pub open spec fn only_word(t: TensorDataV) -> Option<int> {
    if t.wf() && t.codec is Int && t.words().len() == 1 {
        Some(t.words()[0])
    } else {
        None
    }
}

/// The one word of `t`, read.
fn one_word(t: &TensorRef<'_>) -> (w: Option<i64>)
    ensures
        w matches Some(w) ==> only_word(t@) == Some(w as int),
{
    let words = t.words()?;
    if words.len() != 1 {
        return None;
    }
    let w = words.word(0)?;
    if w < i64::MIN as i128 || w > i64::MAX as i128 {
        return None;
    }
    Some(w as i64)
}

/// `b` is `a` with one more record in flight, a pass that owes no output.
#[verifier::opaque]
pub(super) open spec fn pass_flight(a: Readouts, b: Readouts, plan: usize, ran: u64) -> bool {
    &&& readouts_holds(b) && b.flights() == a.flights().push(
        InFlight { output_count: 0, plan: Some(plan), steps_through: ran },
    ) && b.next_record() == a.next_record() + 1
    &&& b.owed() == a.owed() && b.waits() == a.waits() && b.notes() == a.notes() && b.collected()
        == a.collected() && b.ready() == a.ready()
    &&& b.emitted() == a.emitted() && b.next_number() == a.next_number()
    &&& forall|x: u64| #[trigger] b.output(x) == a.output(x)
    &&& forall|x: u64| #[trigger] b.given(x) == a.given(x)
    &&& forall|k: u64, n: nat| #[trigger] b.number_at_place(k, n) == a.number_at_place(k, n)
}

/// A record that owes no output leaves what was owed as it was.
pub(super) proof fn lemma_owes_none(a: Readouts, b: Readouts, plan: usize, ran: u64)
    requires
        readouts_holds(b),
        noted(a, b, Some(plan), ran, Seq::empty()),
    ensures
        pass_flight(a, b, plan, ran),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    reveal(pass_flight);
    let new = b.owed().skip(a.owed().len() as int);
    assert(b.owed() =~= a.owed()) by {
        assert(b.owed().subrange(0, a.owed().len() as int) == a.owed());
    }
    assert(owed_reqs(new) =~= Multiset::empty()) by {
        assert(Seq::new(new.len(), |i: int| new[i].note.req).to_multiset().len() == 0);
    }
    assert(b.waits() =~= a.waits());
    assert(b.notes() =~= a.notes());
}

/// How many positions of a request the passes `stages` look back over at most, for they all begin
/// to read at one position: the largest number among them, and 0 as soon as one of them has no
/// bound.
fn widest(stages: &[AskedStage]) -> u32 {
    let mut most: u32 = 0;
    let mut x: usize = 0;
    while x < stages.len()
        invariant
            x <= stages@.len(),
        decreases stages@.len() - x,
    {
        let reach = stages[x].reach;
        if reach == 0 {
            return 0;
        }
        if reach > most {
            most = reach;
        }
        x += 1;
    }
    most
}

/// How many positions batched request `s` has before the first pass of one row that has a row of
/// it, among the passes `stages`, and its largest length after one of them. The first pass has
/// every step of the record. **Without a later pass for the request it is its length**: no pass of
/// one row reads for it, so its window begins as near its end as another's. A prompt that ends
/// where a page ends is such a request, and where the record began it had no position at all.
fn ends_of(stages: &[AskedStage], s: usize) -> (r: (u32, u64)) {
    let (mut old, mut found, mut last): (u32, bool, u64) = (0, false, 0);
    let mut x: usize = 0;
    while x < stages.len()
        invariant
            x <= stages@.len(),
        decreases stages@.len() - x,
    {
        if s < stages[x].requests.len() {
            let row = stages[x].requests[s];
            let end = row.old as u64 + row.count as u64;
            if end > last {
                last = end;
            }
            if x == 0 {
                old = row.old;
            } else if !found && row.count > 0 {
                old = row.old;
                found = true;
            }
        }
        x += 1;
    }
    if !found && last <= u32::MAX as u64 {
        old = last as u32;
    }
    (old, last)
}

/// **Where a batched request begins to read that looks back over at most `reach` positions**, those
/// that the passes make included: at the first start of a page of `c` positions from which its
/// largest length `ends.1` is no further away than that, and at or after `first`, before which it
/// may read nothing. If no page starts there up to `ends.0`, where its first pass of one row has
/// that row, it is `first` itself. `reach` 0: always `first`. Without such a row `ends.0` is its
/// length: a request that ends where a page ends then reads nothing if `reach` is less than a page.
fn begins_at(first: u32, ends: (u32, u64), reach: u32, c: u32) -> (f: u32)
    ensures
        first <= f,
        f <= ends.0 || f == first,
        reach == 0 ==> f == first,
{
    if reach == 0 || c == 0 {
        return first;
    }
    let (first_, reach_, c_) = (first as u64, reach as u64, c as u64);
    let from = if ends.1 > reach_ && ends.1 - reach_ > first_ {
        ends.1 - reach_
    } else {
        first_
    };
    let rest = from % c_;
    let page = if rest == 0 {
        Some(from)
    } else {
        from.checked_add(c_ - rest)
    };
    match page {
        Some(p) if first_ <= p && p <= ends.0 as u64 => p as u32,
        _ => first,
    }
}

/// The positions of the stages, one list for each stage.
fn rows_as_given(stages: &[AskedStage]) -> (requests: Vec<&[PassPositions]>)
    ensures
        requests@.len() == stages@.len() && forall|y: int|
            0 <= y < requests@.len() ==> (#[trigger] requests@[y])@ == stages@[y].requests@,
{
    let mut requests: Vec<&[PassPositions]> = Vec::with_capacity(stages.len());
    let mut x: usize = 0;
    while x < stages.len()
        invariant
            x <= stages@.len() && requests@.len() == x,
            forall|y: int| 0 <= y < x ==> (#[trigger] requests@[y])@ == stages@[y].requests@,
        decreases stages@.len() - x,
    {
        requests.push(stages[x].requests.as_slice());
        x += 1;
    }
    requests
}

/// The runs with the numbers `words`, one list for each run, as the path takes them.
fn runs_of<'r>(runs: &[AskedRun], words: &'r Ragged<i64>) -> (plain: Vec<PlainRun<'r>>)
    requires
        words@.len() == runs@.len(),
    ensures
        plain@.len() == runs@.len(),
        forall|j: int|
            0 <= j < runs@.len() ==> (#[trigger] plain@[j]).buffer.0 == runs@[j].buffer
                && plain@[j].kind == runs@[j].kind && plain@[j].words@ == words@[j],
{
    let mut plain: Vec<PlainRun<'r>> = Vec::with_capacity(runs.len());
    let mut i: usize = 0;
    while i < runs.len()
        invariant
            i <= runs@.len() && words@.len() == runs@.len() && plain@.len() == i,
            forall|j: int|
                0 <= j < i ==> (#[trigger] plain@[j]).buffer.0 == runs@[j].buffer && plain@[j].kind
                    == runs@[j].kind && plain@[j].words@ == words@[j],
        decreases runs@.len() - i,
    {
        plain.push(
            PlainRun { buffer: BufferIx(runs[i].buffer), kind: runs[i].kind, words: words.row(i) },
        );
        i += 1;
    }
    plain
}

/// `w` is a token given by a name.
spec fn by_name(w: AskedWord) -> bool {
    w is Input || w is Delivered
}

/// No word of `words` is a token given by a name.
spec fn no_token_names(words: Seq<AskedWord>) -> bool {
    forall|i: int| 0 <= i < words.len() ==> !by_name(#[trigger] words[i])
}

/// `no_token_names`, decided.
fn check_no_token_names(words: &[AskedWord]) -> (b: bool)
    ensures
        b == no_token_names(words@),
{
    let mut i: usize = 0;
    while i < words.len()
        invariant
            i <= words@.len() && forall|x: int| 0 <= x < i ==> !by_name(#[trigger] words@[x]),
        decreases words@.len() - i,
    {
        if matches!(words[i], AskedWord::Input { .. } | AskedWord::Delivered(_)) {
            assert(by_name(words@[i as int]));
            return false;
        }
        i += 1;
    }
    true
}

/// The bytes of the first `n` runs of a block.
spec fn bytes_before(runs: Seq<AskedRun>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        bytes_before(runs, n - 1) + runs[n - 1].words@.len() * word_width(runs[n - 1].kind.den())
    }
}

/// The run of `runs` whose words begin at byte `byte` of the block, and which has some. `None`:
/// there is none.
fn run_at(runs: &[AskedRun], byte: usize) -> (k: Option<usize>)
    ensures
        k matches Some(k) ==> k < runs@.len() && bytes_before(runs@, k as int) == byte
            && runs@[k as int].words@.len() > 0,
{
    let (mut k, mut at): (usize, usize) = (0, 0);
    while k < runs.len()
        invariant
            k <= runs@.len() && at == bytes_before(runs@, k as int),
        decreases runs@.len() - k,
    {
        if at == byte && !runs[k].words.is_empty() {
            return Some(k);
        }
        at = at.checked_add(runs[k].words.len().checked_mul(kind_width(&runs[k].kind) as usize)?)?;
        k += 1;
    }
    None
}

/// `w` may stand for the token after a position, which is token `behind` of its request's text, in
/// pages of `c` positions. **Where a page begins there it is [`BEHIND_A_PAGE`], whoever writes
/// it.** Otherwise it is that very token by its name, or one that was delivered, or a number: which
/// token these two are is for the caller to say, since a token that no client has yet has no name.
// verus-lint: allow(no-new-open-spec): what stands behind one row of a network's cache
pub open spec fn may_follow_position(c: int, w: AskedWord, behind: int) -> bool {
    match w {
        AskedWord::Number(n) => behind % c == 0 ==> n == BEHIND_A_PAGE,
        AskedWord::Delivered(_) => behind % c != 0,
        AskedWord::Input { row: token_index, .. } => behind % c != 0 && token_index == behind,
        _ => false,
    }
}

/// `may_follow_position`, decided.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn check_may_follow_position(c: u32, w: &AskedWord, behind: u64) -> (b: bool)
    requires
        c > 0,
    ensures
        b == may_follow_position(c as int, *w, behind as int),
{
    if behind % c as u64 == 0 {
        match w {
            AskedWord::Number(w) => *w == BEHIND_A_PAGE,
            _ => false,
        }
    } else {
        match w {
            AskedWord::Number(_) | AskedWord::Delivered(_) => true,
            AskedWord::Input { row: token_index, .. } => *token_index as u64 == behind,
            _ => false,
        }
    }
}

/// How many positions the batched requests before `s` get.
// verus-lint: allow(no-new-open-spec): a sum of the rows that the caller said
pub open spec fn rows_before(requests: Seq<PassPositions>, s: int) -> int
    decreases s,
{
    if s <= 0 {
        0
    } else {
        rows_before(requests, s - 1) + requests[s - 1].count
    }
}

/// Position `i` that batched request `s` gets has its word among `words`, which come in the order
/// of the positions, and that word may stand for the token after it.
// verus-lint: allow(no-new-open-spec): the word of one row
pub open spec fn stands_at(
    c: int,
    words: Seq<AskedWord>,
    requests: Seq<PassPositions>,
    s: int,
    i: int,
) -> bool {
    rows_before(requests, s) + i < words.len() && may_follow_position(
        c,
        words[rows_before(requests, s) + i],
        requests[s].old + i + 1,
    )
}

/// The words `words` stand for the tokens after the positions `requests` of a pass's first stage,
/// one for each, in their order (`may_follow_position`).
#[verifier::opaque]
pub open spec fn stand_behind(c: int, words: Seq<AskedWord>, requests: Seq<PassPositions>) -> bool {
    forall|s: int, i: int|
        0 <= s < requests.len() && 0 <= i < requests[s].count ==> #[trigger] stands_at(
            c,
            words,
            requests,
            s,
            i,
        )
}

/// Checks `stands_at` for each position of batched request `s`, whose words begin at `n`. Returns
/// where the next batched request's words begin.
fn check_row(c: u32, words: &[AskedWord], requests: &[PassPositions], s: usize, n: usize) -> (r:
    Result<usize, CallRefusal>)
    requires
        c > 0 && s < requests@.len() && n == rows_before(requests@, s as int) && n <= words@.len(),
    ensures
        r matches Ok(m) ==> m == rows_before(requests@, s + 1) && m <= words@.len() && forall|
            i: int,
        |
            0 <= i < requests@[s as int].count ==> #[trigger] stands_at(
                c as int,
                words@,
                requests@,
                s as int,
                i,
            ),
{
    let len = words.len();
    let mut i: u32 = 0;
    while i < requests[s].count
        invariant
            c > 0 && s < requests@.len() && n == rows_before(requests@, s as int) && i
                <= requests@[s as int].count && n + i <= len && len == words@.len(),
            forall|y: int|
                0 <= y < i ==> #[trigger] stands_at(c as int, words@, requests@, s as int, y),
        decreases requests@[s as int].count - i,
    {
        let at = n + i as usize;
        if at >= len {
            return Err(CallRefusal::OutOfRange);
        }
        if !check_may_follow_position(c, &words[at], requests[s].old as u64 + i as u64 + 1) {
            return Err(CallRefusal::BadBinding);
        }
        assert(stands_at(c as int, words@, requests@, s as int, i as int));
        i += 1;
    }
    Ok(n + requests[s].count as usize)
}

/// **The tokens of a pass whose plan has a table of first positions and pages of `c` positions, and
/// looks its tokens up at byte `byte` of the block**: they stand in the run that begins there, as
/// the 32-bit words that a table of tokens has, each for the token after its own position, and no
/// other run names a token. So no cached position at the end of a page is made from the token after
/// it: that token lies in the next page, and another request which goes on from this page need not
/// have it.
pub closed spec fn tokens_right(
    c: int,
    byte: int,
    runs: Seq<AskedRun>,
    stages: Seq<AskedStage>,
) -> bool {
    stages.len() > 0 ==> exists|k: int|
        0 <= k < runs.len() && #[trigger] bytes_before(runs, k) == byte && runs[k].kind is I32
            && stand_behind(c, runs[k].words@, stages[0].requests@) && (forall|x: int|
            0 <= x < runs.len() && x != k ==> no_token_names((#[trigger] runs[x]).words@))
}

/// `tokens_right`, decided. It refuses words of another width than the table's, another word than
/// the fixed one at a page's last position, a token by name that is of another place or in another
/// run, and a position without a word.
fn check_tokens(c: u32, byte: usize, runs: &[AskedRun], stages: &[AskedStage]) -> (r: Result<
    (),
    CallRefusal,
>)
    requires
        c > 0,
    ensures
        r is Ok ==> tokens_right(c as int, byte as int, runs@, stages@),
{
    if stages.is_empty() {
        return Ok(());
    }
    let k = match run_at(runs, byte) {
        Some(k) => k,
        None => return Err(CallRefusal::BadBinding),
    };
    // The kernels read word `n` of the table at byte `4 n` of it: words of another width would put
    // another word in its place.
    if !matches!(runs[k].kind, WordKindData::I32) {
        return Err(CallRefusal::BadBinding);
    }
    let mut x: usize = 0;
    while x < runs.len()
        invariant
            x <= runs@.len() && forall|y: int|
                0 <= y < x && y != k ==> no_token_names((#[trigger] runs@[y]).words@),
        decreases runs@.len() - x,
    {
        if x != k && !check_no_token_names(runs[x].words.as_slice()) {
            return Err(CallRefusal::BadBinding);
        }
        x += 1;
    }
    let (requests, words) = (stages[0].requests.as_slice(), runs[k].words.as_slice());
    let (mut n, mut s): (usize, usize) = (0, 0);
    while s < requests.len()
        invariant
            s <= requests@.len() && n <= words@.len() && c > 0 && n == rows_before(
                requests@,
                s as int,
            ),
            forall|z: int, i: int|
                0 <= z < s && 0 <= i < requests@[z].count ==> #[trigger] stands_at(
                    c as int,
                    words@,
                    requests@,
                    z,
                    i,
                ),
        decreases requests@.len() - s,
    {
        n = check_row(c, words, requests, s, n)?;
        s += 1;
    }
    proof {
        reveal(stand_behind);
        assert(bytes_before(runs@, k as int) == byte && stand_behind(
            c as int,
            runs@[k as int].words@,
            stages@[0].requests@,
        ));
    }
    Ok(())
}

/// Tells the engine of the pass that was submitted as record `record`, by the pools' numbers, with
/// the stages `stages`: its positions name it, and nothing else changes.
fn note_submitted_pass<O: OpList, R: StepRule<O>>(
    h: &mut EngineHandle<O, R>,
    stages: &[AskedStage],
    Ghost(record): Ghost<nat>,
)
    requires
        old(h).inv() && record > old(h).pages().stores().last_invocations().0,
    ensures
        final(h).inv() && engine_same(*old(h), *final(h)) && final(h).broken() == old(h).broken(),
        super::proved::pass_names::pages_beside(*old(h), *final(h)) && names_beside(
            *old(h),
            *final(h),
            Some(record),
        ),
{
    let ghost was = *h;
    let requests = rows_as_given(stages);
    let store = pass_number(h.chain_stores_ref());
    h.record_pass_positions(store, requests.as_slice(), Ghost(record));
    proof {
        super::proved::pass_names::lemma_pages_beside(was, *h);
        super::proved::pass_names::lemma_names_own(
            was,
            *h,
            store as int,
            requests@,
            if requests@.len() > 0 {
                requests@[0]@.len() as int
            } else {
                0
            },
            record,
        );
    }
}

/// The position after the last one that the first `n` stages of a pass, one or more, have made for
/// batched request `s`, or that they give as its length.
spec fn pass_end_position(stages: Seq<AskedStage>, s: int, n: int) -> int
    decreases n,
{
    if n <= 1 {
        stages[0].requests@[s].old + stages[0].requests@[s].count
    } else {
        let (to, requests) = (pass_end_position(stages, s, n - 1), stages[n - 1].requests@);
        if s < requests.len() && requests[s].old + requests[s].count > to {
            requests[s].old + requests[s].count
        } else {
            to
        }
    }
}

/// In stage `x`, batched request `s` begins at or before the end of what the stages before it made,
/// and writes over no position that was there before the pass.
spec fn stage_in_order(stages: Seq<AskedStage>, s: int, x: int) -> bool {
    stages[x].requests@[s].old <= pass_end_position(stages, s, x) && (stages[x].requests@[s].count
        > 0 ==> stages[0].requests@[s].old <= stages[x].requests@[s].old)
}

/// **Every position that a stage finds was there before the pass or was made by an earlier stage**:
/// the stage begins at or before the end of those. And it writes over none that was there before
/// (`stage_in_order`).
#[verifier::opaque]
pub closed spec fn in_order(stages: Seq<AskedStage>) -> bool {
    forall|s: int, x: int|
        0 <= s < stages[0].requests@.len() && 1 <= x < stages.len() && s < stages[x].requests@.len()
            ==> #[trigger] stage_in_order(stages, s, x)
}

/// **What a later stage writes hides no position that counts and leaves none out**: for each
/// batched request it begins no earlier than the first stage did, since other passes made the
/// positions before that, and no later than right after the last position that this pass has made
/// by then. The length that it gives for a batched request without a position there is no larger
/// either. It may begin inside the first stage's positions, as it does after a proposed token that
/// was refused.
fn check_order(stages: &[AskedStage]) -> (r: Result<(), CallRefusal>)
    ensures
        r is Ok ==> (stages@.len() > 0 ==> in_order(stages@)),
{
    if stages.is_empty() {
        return Ok(());
    }
    let mut s: usize = 0;
    while s < stages[0].requests.len()
        invariant
            s <= stages@[0].requests@.len() && stages@.len() > 0,
            forall|z: int, x: int|
                0 <= z < s && 1 <= x < stages@.len() && z < stages@[x].requests@.len()
                    ==> #[trigger] stage_in_order(stages@, z, x),
        decreases stages@[0].requests@.len() - s,
    {
        check_row_order(stages, s)?;
        s += 1;
    }
    proof {
        reveal(in_order);
    }
    Ok(())
}

/// `check_order`, for batched request `s`.
fn check_row_order(stages: &[AskedStage], s: usize) -> (r: Result<(), CallRefusal>)
    requires
        stages@.len() > 0 && s < stages@[0].requests@.len(),
    ensures
        r is Ok ==> forall|x: int|
            1 <= x < stages@.len() && s < stages@[x].requests@.len() ==> #[trigger] stage_in_order(
                stages@,
                s as int,
                x,
            ),
{
    let first = stages[0].requests[s];
    let mut end = first.old as u64 + first.count as u64;
    let mut x: usize = 1;
    while x < stages.len()
        invariant
            1 <= x <= stages@.len() && s < stages@[0].requests@.len() && first
                == stages@[0].requests@[s as int] && end <= 2 * u32::MAX as u64 && end
                == pass_end_position(stages@, s as int, x as int),
            forall|y: int|
                1 <= y < x && s < stages@[y].requests@.len() ==> #[trigger] stage_in_order(
                    stages@,
                    s as int,
                    y,
                ),
        decreases stages@.len() - x,
    {
        if s < stages[x].requests.len() {
            let request = stages[x].requests[s];
            // This also holds for a request without a position here: its length, by which the
            // kernels read, does not go past the positions that there are.
            if request.old as u64 > end || (request.count > 0 && request.old < first.old) {
                return Err(CallRefusal::OutOfRange);
            }
            assert(stage_in_order(stages@, s as int, x as int));
            let to = request.old as u64 + request.count as u64;
            if to > end {
                end = to;
            }
        }
        assert(end == pass_end_position(stages@, s as int, x + 1));
        x += 1;
    }
    Ok(())
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// Token `token_index` of the input `input`, as a tensor in the session's form of an input
    /// token.
    // verus-lint: allow(bytes): the request's input, of which it names one row
    // verus-lint: allow(no-new-open-spec): one row of an input as a tensor
    pub open(super) spec fn input_token_tensor(
        &self,
        input: Seq<u8>,
        token_index: int,
    ) -> TensorDataV {
        let f = self.engine().steps().schema().input_form;
        TensorDataV {
            codec: f.codec,
            shape: nats(f.shape@),
            bytes: input.subrange(token_index * f.width, (token_index + 1) * f.width),
        }
    }

    /// The number of positions in a page of the cache that plan `plan` keeps for itself; `None` for
    /// a plan that keeps nothing.
    pub closed spec fn page_size(&self, plan: int) -> Option<u32> {
        let cells = self.path.view().opened.0.spec_plans()[plan].spec_table_places().cells@;
        if cells.len() > 0 {
            Some(cells[0].at.cells)
        } else {
            None
        }
    }

    /// The words of a pass of plan `plan` are right. This asks something only of a plan that reads
    /// cached positions by a table of first positions, or keeps some that a later plan may read
    /// (`page_size`): its stages follow one another (`in_order`), and, where its first pass makes
    /// positions from the tokens after them, those stand where they have to (`tokens_right`).
    #[verifier::opaque]
    pub closed spec fn pass_words_right(
        &self,
        plan: int,
        runs: Seq<AskedRun>,
        stages: Seq<AskedStage>,
    ) -> bool {
        self.path.view().opened.0.spec_plans()[plan].spec_plain_writer() matches Some(w) ==> (
        w.first@.len() > 0 || self.page_size(plan) is Some ==> {
            &&& stages.len() > 0 ==> in_order(stages)
            &&& w.first_pass_tokens matches Some(t) ==> (self.page_size(plan) matches Some(c) && c
                > 0 && tokens_right(c as int, t.byte as int, runs, stages))
        })
    }

    /// **No pass goes past the pages that the last submitted step lists for a request**: neither
    /// the positions that it finds there nor those that it adds. And it adds none before them.
    /// **And its first stage has the batched requests of that step, one by one** (`same_requests`):
    /// by their counts it finds the outputs that the model left, so what it computes for a request
    /// is made from what the model computed for that same request.
    // verus-lint: allow(no-new-open-spec): what the call that sends a pass promises of its rows
    #[verifier::opaque]
    pub open(super) spec fn stages_fit(&self, c: Option<u32>, stages: Seq<AskedStage>) -> bool {
        &&& stages.len() > 0 ==> same_requests(
            stages[0].requests@,
            last_run_batched_requests(self.handle.taken()),
        )
        &&& forall|x: int, s: int|
            0 <= x < stages.len() && 0 <= s < stages[x].requests@.len() ==> {
                let r = #[trigger] stages[x].requests@[s];
                r.old + r.count <= self.room(c, s) && (r.count > 0 ==> self.held_from(c, s)
                    <= r.old)
            }
    }

    /// The number of the store that has the passes' positions.
    // verus-lint: allow(no-new-open-spec): one lookup
    pub open(super) spec fn passes_in(&self) -> int {
        pass_store_number(self.handle.chain_stores())
    }

    /// **`first` gives the positions from which a pass with the stages `stages` reads**, one for
    /// each batched request, the same for every stage. Each position of the network's cache from
    /// there up to those of its first stage is one that the first stage of a pass on this session's
    /// list was given to store, since its page was given to the request that holds it or to the one
    /// that it is shared with, or came back from the host's memory.
    ///
    /// So no position that some earlier holder of the page left is read. It does not say that the
    /// kernel stored it, which only the kernel's contract says, nor that its content is right, nor
    /// from which tokens it was made.
    #[verifier::opaque]
    pub closed spec fn reads_own(&self, stages: Seq<AskedStage>, first: Seq<u32>) -> bool {
        &&& first.len() == if stages.len() > 0 {
            stages[0].requests@.len()
        } else {
            0
        }
        &&& forall|s: int, j: int|
            0 <= s < first.len() && first[s] <= j < stages[0].requests@[s].old
                ==> self.handle.pass_that_made(self.passes_in(), s, j) is Some && is_listed_pass(
                self.kinds@,
                #[trigger] self.handle.pass_that_made(self.passes_in(), s, j),
            )
    }

    /// **The number that `a` names**: the caller's own, a token of the named request's input, the
    /// token that was **delivered** at the named step (the engine's `outputs`, which only a
    /// delivery fills), the cached position of a place, a length, or the first position that the
    /// pass reads for a batched request, from `first`. The last two are counted from the first page
    /// that the last submitted step lists (`held_place`). An output that still waits gives none,
    /// and neither does a name of another session.
    // verus-lint: allow(no-new-open-spec): what the call that sends a pass promises of each word
    #[verifier::opaque]
    pub open(super) spec fn word_named(
        &self,
        c: Option<u32>,
        first: Seq<u32>,
        a: AskedWord,
    ) -> Option<int> {
        match a {
            AskedWord::Number(n) => Some(n as int),
            AskedWord::Input { root, row: token_index } => match self.step(root) {
                Some(f) if f.step is None && (token_index + 1)
                    * self.engine().steps().schema().input_form.width <= f.input.len() => only_word(
                    self.input_token_tensor(f.input, token_index as int),
                ),
                _ => None,
            },
            AskedWord::Delivered(n) => match self.step(n) {
                Some(f) if f.step is Some => match self.engine().outputs().of_step(
                    self.engine().outputs().client(f.req),
                    f.step->0,
                ) {
                    Some(t) => only_word(t),
                    None => None,
                },
                _ => None,
            },
            AskedWord::Cell { row: batch_index, at } => self.cell_named(
                c,
                batch_index as int,
                at as int,
            ),
            AskedWord::HeldLength { row: batch_index, to } => Some(
                self.held_place(c, batch_index as int, to as int),
            ),
            AskedWord::OwnFirst { row: batch_index } => if batch_index < first.len() {
                Some(self.held_place(c, batch_index as int, first[batch_index as int] as int))
            } else {
                None
            },
        }
    }

    /// Every word of run `x` is there.
    // verus-lint: allow(no-new-open-spec): one line a word
    #[verifier::opaque]
    pub open(super) spec fn run_there(&self, c: Option<u32>, first: Seq<u32>, x: AskedRun) -> bool {
        forall|i: int|
            0 <= i < x.words@.len() ==> self.word_named(c, first, #[trigger] x.words@[i]) is Some
    }

    /// Every word of every run is there: a number, a token of an input, a token that was delivered,
    /// the cached position of a place, or a first position. This says nothing of a word's size: the
    /// call refuses one that does not fit in 64 bits, but this does not promise it.
    // verus-lint: allow(no-new-open-spec): one line a run
    #[verifier::opaque]
    pub open(super) spec fn runs_there(
        &self,
        c: Option<u32>,
        first: Seq<u32>,
        runs: Seq<AskedRun>,
    ) -> bool {
        forall|i: int| 0 <= i < runs.len() ==> #[trigger] self.run_there(c, first, runs[i])
    }

    /// Run `x` was filled with `ws`: each the number that its word names.
    #[verifier::opaque]
    spec fn run_named(&self, c: Option<u32>, first: Seq<u32>, x: AskedRun, ws: Seq<i64>) -> bool {
        ws.len() == x.words@.len() && forall|i: int|
            0 <= i < ws.len() ==> self.word_named(c, first, #[trigger] x.words@[i]) == Some(
                ws[i] as int,
            )
    }

    /// The runs `pr` are `runs`, each filled with the numbers that its words name.
    #[verifier::opaque]
    spec fn runs_filled(
        &self,
        c: Option<u32>,
        first: Seq<u32>,
        runs: Seq<AskedRun>,
        pr: Seq<PlainRun<'_>>,
    ) -> bool {
        &&& pr.len() == runs.len()
        &&& forall|i: int|
            0 <= i < runs.len() ==> (#[trigger] pr[i]).buffer.0 == runs[i].buffer && pr[i].kind
                == runs[i].kind && self.run_named(c, first, runs[i], pr[i].words@)
    }

    /// **Block `b`, checked for `m`, carries the words that were asked for**: the number that each
    /// names, in its place and its buffer.
    // verus-lint: allow(bytes): the block's bytes, which the check judged
    #[verifier::opaque]
    pub closed spec fn carries(
        &self,
        c: Option<u32>,
        first: Seq<u32>,
        runs: Seq<AskedRun>,
        m: PlainCheckInputs,
        b: Seq<u8>,
    ) -> bool {
        exists|pr: Seq<PlainRun<'static>>| #[trigger]
            words_placed(b, pr) && runs_inside(m.plan.places.parts@, pr) && self.runs_filled(
                c,
                first,
                runs,
                pr,
            )
    }

    /// **Record `k` runs with the parameters `params`, and was submitted with a block that was
    /// checked for plan `plan`, these parameters and the block table of the state `old`, that was
    /// judged with the positions of `stages`, and that carries the words asked of it.** So the
    /// tables of its cache writes have these very positions (`plain_pages::passes_hold`), each
    /// counted from the first page that this table lists for its request (`held_rows`). Without a
    /// block table the plan has no cache of its own, and this says nothing of the stages.
    pub closed spec fn went_out(
        &self,
        old: &Self,
        k: u64,
        plan: u32,
        params: Seq<i64>,
        runs: Seq<AskedRun>,
        stages: Seq<AskedStage>,
        first: Seq<u32>,
    ) -> bool {
        let (l, x) = (self.path.view().lists.0, self.path.view().lists.0[k as int]);
        k < l.len() && self.path.view().lists.2[k as int].args.ints == ints_den(params) && exists|
            m: PlainCheckInputs,
            b: Seq<u8>,
        | #[trigger]
            plain_checked(b, m) && pass_made(old.path.view(), plan as int, m) && m.params == params
                && (old.path.view().tables.len() > 0 ==> m.passes == old.held_rows(
                old.page_size(plan as int),
                stages,
            ) && m.first == old.held_firsts(old.page_size(plan as int), first)) && inbox_given(
                x.frame,
                x.ws,
                m.plan.places.parts@,
                b,
            ) && old.carries(old.page_size(plan as int), first, runs, m, b)
    }

    /// A run that was filled has all its words.
    proof fn lemma_filled(&self, c: Option<u32>, first: Seq<u32>, x: AskedRun, ws: Seq<i64>)
        requires
            self.run_named(c, first, x, ws),
        ensures
            self.run_there(c, first, x),
    {
        reveal(ExecutionState::run_named);
        reveal(ExecutionState::run_there);
    }

    /// The steps of the run, what each was given and what it took in are the same as in `old`.
    // verus-lint: allow(no-new-open-spec): a view of the session's state, which the contract below is written in
    pub open(super) spec fn same_steps(&self, old: &Self) -> bool {
        self.handle.steps() == old.handle.steps() && self.table == old.table && self.took
            == old.took
    }

    /// **What a pass reads of record `record` beside its block does not change**: that record is a
    /// step that computes tokens, whose outputs a pass reads, and no record was submitted after it,
    /// or only copies, in a session whose copies have a queue of their own. For such a deployment
    /// verified startup knows that a plan which copies names only whole pages and states of the
    /// caches, and that one which only proposes names no page of theirs (`copy_stream_eligible`),
    /// so the two share no byte. Where copies share one queue with the steps nothing is asked of
    /// the plans, and no copy may stand between.
    pub closed spec fn stands_since(&self, record: u64) -> bool {
        &&& record < self.next_record() && self.kinds@[record as int] is Tokens
        &&& record + 1 == self.next_record() || self.path.view().opened.0.spec_uses_copy_stream()
            && forall|k: int|
            record < k < self.next_record() ==> (#[trigger] self.kinds@[k]) is Copies
    }

    /// **What `propose` promises** from the state `old`. A pass changes nothing of the steps, the
    /// stores and the readings of any request: one more record is in flight, and nobody waits for
    /// more than before.
    #[verifier::opaque]
    pub open spec fn propose_right(
        &self,
        old: &Self,
        plan: u32,
        previous_record: InvocationId,
        params: Seq<i64>,
        runs: Seq<AskedRun>,
        stages: Seq<AskedStage>,
        r: Result<InvocationId, CallErr>,
    ) -> bool {
        &&& self.holds() && self.grew(old) && self.same_clients(old)
        &&& match r {
            Ok(k) => {
                &&& old.stands_since(previous_record.0)
                &&& self.running() && k.0 == old.next_record() && self.next_record() == k.0 + 1
                    && self.in_flight() == old.in_flight() + 1
                &&& self.same_steps(old)
                &&& forall|n: super::names::HostOutputName| #[trigger]
                    self.waiting(n) == old.waiting(n)
                &&& forall|p: super::names::PendingOutputName| #[trigger]
                    self.named(p) == old.named(p)
                &&& old.stages_fit(
                    old.page_size(plan as int),
                    stages,
                )
                // What its first stage leaves in a page is not made from the token after that
                // page's end (`tokens_right`).
                &&& old.pass_words_right(
                    plan as int,
                    runs,
                    stages,
                )
                // It is a record of the plan that was asked for, and that plan only proposes.
                &&& self.is_pass_of(
                    k.0,
                    plan,
                )
                // Its block is the one that carries these words, and it was checked with these
                // parameters and positions. The positions of the plan's own cache that its kernels
                // read are none that an earlier holder of the page left (`reads_own`): a table of
                // these numbers (`first_hold`) bounds them.
                &&& exists|first: Seq<u32>| #[trigger]
                    old.reads_own(stages, first) && old.runs_there(
                        old.page_size(plan as int),
                        first,
                        runs,
                    ) && self.went_out(old, k.0, plan, params, runs, stages, first)
            },
            Err(CallErr::Refused(_)) => *self == *old,
            Err(CallErr::Stopped(why)) => !self.running() && self.stopped_for() == Some(why),
        }
    }

    /// The number that `a` names. `first`: the first position of each batched request, by the
    /// engine's own number (`EngineHandle::first_readable_positions`).
    fn word_of(&self, c: Option<u32>, first: &[u32], a: &AskedWord) -> (w: Result<i64, CallRefusal>)
        requires
            self.holds(),
        ensures
            w matches Ok(w) ==> self.word_named(c, first@, *a) == Some(w as int),
    {
        proof {
            self.lemma_engine_inv();
            reveal(ExecutionState::word_named);
        }
        match a {
            AskedWord::Number(n) => Ok(*n),
            AskedWord::Input { root, row: token_index } => {
                let t = match self.token_of(*root) {
                    Some(t) => t,
                    None => return Err(CallRefusal::NotLive),
                };
                proof {
                    self.lemma_step_of(*root, t);
                }
                let input = match self.handle.input_token_ids(&t) {
                    Some(w) => w,
                    None => return Err(CallRefusal::BadBinding),
                };
                let f = self.handle.step_input_form();
                let (from, to) = match (*token_index as usize).checked_mul(f.width) {
                    Some(from) if from <= input.len() && f.width <= input.len() - from => (
                        from,
                        from + f.width,
                    ),
                    _ => return Err(CallRefusal::OutOfRange),
                };
                proof {
                    lemma_mul_is_distributive_add_other_way(f.width as int, *token_index as int, 1);
                }
                let r = TensorRef {
                    codec: f.codec,
                    shape: f.shape.as_slice(),
                    bytes: vstd::slice::slice_subrange(input, from, to),
                };
                match one_word(&r) {
                    Some(w) => Ok(w),
                    None => Err(CallRefusal::Unsupported),
                }
            },
            AskedWord::Delivered(n) => {
                let t = match self.token_of(*n) {
                    Some(t) => t,
                    None => return Err(CallRefusal::NotLive),
                };
                proof {
                    self.lemma_step_of(*n, t);
                }
                match self.handle.output_of_step(&t) {
                    Some(out) => match one_word(&out) {
                        Some(w) => Ok(w),
                        None => Err(CallRefusal::Unsupported),
                    },
                    // It still waits for its delivery, or its request has already gone on from it.
                    None => Err(CallRefusal::NotCompleted),
                }
            },
            AskedWord::Cell { row: batch_index, at } => self.cell_of(c, *batch_index, *at),
            AskedWord::HeldLength { row: batch_index, to } => Ok(
                self.held(c, *batch_index as usize, *to) as i64,
            ),
            AskedWord::OwnFirst { row: batch_index } => if (*batch_index as usize) < first.len() {
                Ok(self.held(c, *batch_index as usize, first[*batch_index as usize]) as i64)
            } else {
                Err(CallRefusal::OutOfRange)
            },
        }
    }

    /// `stages_fit`, checked before a word of the pass is looked up.
    fn check_stages(&self, c: Option<u32>, stages: &[AskedStage]) -> (r: Result<(), CallRefusal>)
        requires
            self.holds(),
        ensures
            r is Ok ==> self.stages_fit(c, stages@),
    {
        proof {
            self.lemma_engine_inv();
        }
        // Otherwise another request's positions would stand where this one's are looked for.
        if !stages.is_empty() && !self.handle.ran_batched_requests(stages[0].requests.as_slice()) {
            return Err(CallRefusal::BadBinding);
        }
        let mut x: usize = 0;
        while x < stages.len()
            invariant
                self.holds() && x <= stages@.len() && (stages@.len() > 0 ==> same_requests(
                    stages@[0].requests@,
                    last_run_batched_requests(self.handle.taken()),
                )),
                forall|y: int, s: int|
                    0 <= y < x && 0 <= s < stages@[y].requests@.len() ==> {
                        let r = #[trigger] stages@[y].requests@[s];
                        r.old + r.count <= self.room(c, s) && (r.count > 0 ==> self.held_from(c, s)
                            <= r.old)
                    },
            decreases stages@.len() - x,
        {
            let requests = stages[x].requests.as_slice();
            let mut s: usize = 0;
            while s < requests.len()
                invariant
                    self.holds() && x < stages@.len() && s <= requests@.len() && requests@
                        == stages@[x as int].requests@,
                    forall|y: int, i: int|
                        (0 <= y < x || (y == x && i < s)) && 0 <= i < stages@[y].requests@.len()
                            ==> {
                            let r = #[trigger] stages@[y].requests@[i];
                            r.old + r.count <= self.room(c, i) && (r.count > 0 ==> self.held_from(
                                c,
                                i,
                            ) <= r.old)
                        },
                decreases requests@.len() - s,
            {
                let past = requests[s].old as u64 + requests[s].count as u64 > self.room_of_row(
                    c,
                    s,
                );
                let before = requests[s].count > 0 && (requests[s].old as u64) < self.held_start(
                    c,
                    s,
                );
                if past || before {
                    return Err(CallRefusal::OutOfRange);
                }
                s += 1;
            }
            x += 1;
        }
        proof {
            reveal(ExecutionState::stages_fit);
        }
        Ok(())
    }

    /// The number of positions in a page of plan `q`'s own cache.
    fn page_of(&self, q: usize) -> (c: Option<u32>)
        requires
            self.holds() && q < self.path.view().opened.0.spec_plans().len(),
        ensures
            c == self.page_size(q as int),
    {
        proof {
            self.lemma_plans();
        }
        let cells = self.path.startup_ref().plans().plan(q).table_places().cells.as_slice();
        if cells.is_empty() {
            None
        } else {
            Some(cells[0].at.cells)
        }
    }

    /// Writes the numbers of a run into `ws`, in place of what it had.
    fn run_block_words(&self, c: Option<u32>, first: &[u32], x: &AskedRun, ws: &mut Vec<i64>) -> (r:
        Result<(), CallRefusal>)
        requires
            self.holds(),
        ensures
            r is Ok ==> self.run_named(c, first@, *x, final(ws)@),
    {
        ws.clear();
        let mut i: usize = 0;
        while i < x.words.len()
            invariant
                self.holds() && i <= x.words@.len() && ws@.len() == i,
                forall|j: int|
                    0 <= j < i ==> self.word_named(c, first@, #[trigger] x.words@[j]) == Some(
                        ws@[j] as int,
                    ),
            decreases x.words@.len() - i,
        {
            ws.push(self.word_of(c, first, &x.words[i])?);
            i += 1;
        }
        proof {
            reveal(ExecutionState::run_named);
        }
        Ok(())
    }

    /// The numbers of every run.
    fn block_words_of_runs(&self, c: Option<u32>, first: &[u32], runs: &[AskedRun]) -> (r: Result<
        Ragged<i64>,
        CallRefusal,
    >)
        requires
            self.holds(),
        ensures
            r matches Ok(ws) ==> ws@.len() == runs@.len() && self.runs_there(c, first@, runs@)
                && forall|i: int|
                0 <= i < runs@.len() ==> #[trigger] self.run_named(c, first@, runs@[i], ws@[i]),
    {
        // Room for all of them at once, and one list, as long as the longest run, which each run
        // fills in turn.
        let (mut total, mut longest): (usize, usize) = (0, 0);
        let mut n: usize = 0;
        while n < runs.len()
            decreases runs@.len() - n,
        {
            let len = runs[n].words.len();
            total = total.saturating_add(len);
            if len > longest {
                longest = len;
            }
            n += 1;
        }
        let mut all: Ragged<i64> = Ragged::with_capacity(runs.len(), total);
        let mut ws: Vec<i64> = Vec::with_capacity(longest);
        let mut k: usize = 0;
        while k < runs.len()
            invariant
                self.holds() && k <= runs@.len() && all@.len() == k,
                forall|i: int|
                    0 <= i < k ==> #[trigger] self.run_named(c, first@, runs@[i], all@[i]),
            decreases runs@.len() - k,
        {
            self.run_block_words(c, first, &runs[k], &mut ws)?;
            all.move_row(&mut ws);
            k += 1;
        }
        proof {
            assert forall|i: int| 0 <= i < runs@.len() implies #[trigger] self.run_there(
                c,
                first@,
                runs@[i],
            ) by {
                self.lemma_filled(c, first@, runs@[i], all@[i]);
            }
            reveal(ExecutionState::runs_there);
        }
        Ok(all)
    }

    /// Plan `plan`, if it only proposes. Refused: a plan that does not exist, and one of another
    /// kind.
    fn proposing(&self, plan: u32) -> (r: Result<usize, CallRefusal>)
        requires
            self.holds(),
        ensures
            r matches Ok(q) ==> q == plan && q < self.path.view().opened.0.spec_plans().len()
                && self.path.view().opened.0.spec_plans()[q as int].spec_plan_invocation_kind() is Proposes,
    {
        proof {
            self.lemma_plans();
            reveal(coral_runtime_execution::session::startup::step_facts::StepFacts::right);
        }
        let q = plan as usize;
        if q >= self.path.startup_ref().step_facts().plan_count() {
            return Err(CallRefusal::OutOfRange);
        }
        match self.path.startup_ref().plans().plan(q).plan_invocation_kind() {
            InvocationKind::Proposes => Ok(q),
            _ => Err(CallRefusal::BadBinding),
        }
    }

    /// What the engine said of each batched request (`EngineHandle::first_right`), stated by the
    /// session's own list of records.
    proof fn lemma_reads_own(
        &self,
        stages: Seq<AskedStage>,
        requests: Seq<&[PassPositions]>,
        first: Seq<u32>,
    )
        requires
            self.holds() && requests.len() == stages.len() && (forall|y: int|
                0 <= y < requests.len() ==> (#[trigger] requests[y])@ == stages[y].requests@),
            first.len() == if requests.len() > 0 {
                requests[0]@.len()
            } else {
                0
            },
            forall|s: int|
                0 <= s < first.len() ==> self.handle.first_right(
                    self.passes_in(),
                    s,
                    requests[0]@[s].old as int,
                    #[trigger] first[s] as int,
                ),
        ensures
            self.reads_own(stages, first),
    {
        self.lemma_engine_inv();
        reveal(ExecutionState::reads_own);
        assert(pass_positions_by_passes(self.handle, self.kinds@)) by {
            self.lemma_pass_positions_by_passes();
        }
        reveal(pass_positions_by_passes);
        assert forall|s: int, j: int|
            0 <= s < first.len() && first[s] <= j
                < stages[0].requests@[s].old implies self.handle.pass_that_made(
            self.passes_in(),
            s,
            j,
        ) is Some && is_listed_pass(
            self.kinds@,
            #[trigger] self.handle.pass_that_made(self.passes_in(), s, j),
        ) by {
            assert(requests[0]@ == stages[0].requests@);
            assert(self.handle.first_right(
                self.passes_in(),
                s,
                requests[0]@[s].old as int,
                first[s] as int,
            ));
            reveal(EngineHandle::first_right);
            let p = self.handle.lemma_row_made(self.passes_in(), s, j);
            let e = choose|e: int|
                0 <= e < self.handle.chain_stores().len() && (
                #[trigger] self.handle.chain_stores()[e]).store.0 == self.passes_in() && p
                    < self.handle.chain_stores()[e].units;
            assert(is_listed_pass(
                self.kinds@,
                self.handle.pages().stores().pass_that_made_position(
                    self.handle.chain_stores()[e].store.0 as int,
                    p,
                    j % self.handle.pages().cells_of(self.passes_in()),
                ),
            ));
        }
    }

    /// `pass_words_right`, checked before a word of the pass is looked up. `c`: the number of
    /// positions in a page of the plan's own cache.
    fn check_pass_words(
        &self,
        q: usize,
        c: Option<u32>,
        runs: &[AskedRun],
        stages: &[AskedStage],
    ) -> (r: Result<(), CallRefusal>)
        requires
            self.holds() && q < self.path.view().opened.0.spec_plans().len() && c == self.page_size(
                q as int,
            ),
        ensures
            r is Ok ==> self.pass_words_right(q as int, runs@, stages@),
    {
        proof {
            self.lemma_plans();
            reveal(ExecutionState::pass_words_right);
        }
        // A plan that neither reads cached positions nor keeps any leaves nothing for a later pass,
        // so nothing depends on its words.
        if let Some(w) = self.path.startup_ref().plans().plan(q).plain_writer() {
            if !w.first.is_empty() || c.is_some() {
                check_order(stages)?;
                // Where the first pass's positions are written before any token is looked up, they
                // contain no token.
                match (&w.first_pass_tokens, c) {
                    (Some(t), Some(c)) if c > 0 => check_tokens(c, t.byte, runs, stages)?,
                    (Some(_), _) => return Err(CallRefusal::BadBinding),
                    (None, _) => {},
                }
            }
        }
        Ok(())
    }

    /// The first position that a pass with the stages `stages` reads, for each batched request
    /// (`reads_own`), in pages of `c` each, if it looks back no further than its stages say
    /// (`begins_at`). The network's cached positions lie in the pages of one store (`pass_place`),
    /// and the pools are asked by its number, not by its place in the session's own list.
    fn first_read_positions(&self, stages: &[AskedStage], c: Option<u32>) -> (first: Vec<u32>)
        requires
            self.holds(),
        ensures
            self.reads_own(stages@, first@),
    {
        let requests = rows_as_given(stages);
        proof {
            self.lemma_engine_inv();
        }
        let store = pass_number(self.handle.chain_stores_ref());
        let mut first = self.handle.first_readable_positions(store, requests.as_slice());
        proof {
            self.lemma_reads_own(stages@, requests@, first@);
        }
        let (reach, c) = (widest(stages), c.unwrap_or(0));
        let ghost made = first@;
        let mut s: usize = 0;
        while s < first.len()
            invariant
                s <= first@.len() && first@.len() == made.len(),
                forall|z: int| 0 <= z < made.len() ==> made[z] <= #[trigger] first@[z],
            decreases first@.len() - s,
        {
            let f = begins_at(first[s], ends_of(stages, s), reach, c);
            first.set(s, f);
            s += 1;
        }
        proof {
            // It reads fewer of the positions that passes made.
            reveal(ExecutionState::reads_own);
        }
        first
    }

    /// The store that holds a pass's cached positions is the same one for the engine and for the
    /// path.
    proof fn lemma_pass_store(&self, q: int)
        requires
            self.holds() && 0 <= q < self.path.view().opened.0.spec_plans().len()
                && self.path.view().opened.0.spec_plans()[q].spec_plan_invocation_kind() is Proposes,
        ensures
            self.path.inv() && self.handle.inv() && pass_place(self.handle.chain_stores())
                == pass_table_index(self.path.view().stores.0),
    {
        self.lemma_engine_inv();
        self.lemma_path_inv();
        self.lemma_stores_right();
        reveal(stores_right);
        reveal(pass_cells_match_store);
        assert(plan_cells_match_kind(
            self.handle.chain_stores(),
            self.path.view().stores.0,
            self.path.view().opened.0.spec_plans()[q],
        ));
    }

    /// A block that holds the runs `x.2`, each with the numbers `x.1` that the words of `x.0` name,
    /// carries what was asked.
    proof fn lemma_carries(
        &self,
        c: Option<u32>,
        first: Seq<u32>,
        x: (Seq<AskedRun>, Ragged<i64>, Seq<PlainRun<'_>>),
        m: PlainCheckInputs,
        b: Seq<u8>,
    )
        requires
            x.1@.len() == x.0.len() && x.2.len() == x.0.len() && forall|i: int|
                0 <= i < x.0.len() ==> #[trigger] self.run_named(c, first, x.0[i], x.1@[i]),
            forall|j: int|
                0 <= j < x.0.len() ==> (#[trigger] x.2[j]).buffer.0 == x.0[j].buffer && x.2[j].kind
                    == x.0[j].kind && x.2[j].words@ == x.1@[j],
            words_placed(b, x.2) && runs_inside(m.plan.places.parts@, x.2),
        ensures
            self.carries(c, first, x.0, m, b),
    {
        assert(self.runs_filled(c, first, x.0, x.2)) by {
            reveal(ExecutionState::runs_filled);
            assert forall|i: int| 0 <= i < x.0.len() implies self.run_named(
                c,
                first,
                x.0[i],
                (#[trigger] x.2[i]).words@,
            ) by {
                assert(self.run_named(c, first, x.0[i], x.1@[i]));
            }
        }
        reveal(ExecutionState::carries);
    }

    /// **The block of a pass of plan `q`**, from the words that `runs` name, checked by the plan's
    /// own facts and, for its own cache, by `stages` and the engine's block table. Refused: a
    /// position past the pages that its request has, a word that is not there, and a block that a
    /// fact refuses.
    fn block_asked(
        &self,
        q: usize,
        params: &[i64],
        runs: &[AskedRun],
        stages: &[AskedStage],
        scratch: &mut FactScratch,
    ) -> (r: Result<(PlainBlock, Ghost<Seq<u32>>), CallRefusal>)
        requires
            self.holds() && q < self.path.view().opened.0.spec_plans().len()
                && self.path.view().opened.0.spec_plans()[q as int].spec_plan_invocation_kind() is Proposes,
        ensures
            r matches Ok((b, first)) ==> {
                &&& self.stages_fit(self.page_size(q as int), stages@) && self.pass_words_right(
                    q as int,
                    runs@,
                    stages@,
                ) && self.reads_own(stages@, first@) && self.runs_there(
                    self.page_size(q as int),
                    first@,
                    runs@,
                )
                &&& b.made().params == params@ && pass_made(self.path.view(), q as int, b.made())
                    && plain_checked(b.block(), b.made())
                &&& self.carries(self.page_size(q as int), first@, runs@, b.made(), b.block())
                &&& self.path.view().tables.len() > 0 ==> b.made().passes == self.held_rows(
                    self.page_size(q as int),
                    stages@,
                ) && b.made().first == self.held_firsts(self.page_size(q as int), first@)
            },
    {
        // Nothing here uses what `pass_made` says of a block.
        hide(pass_made);
        let c = self.page_of(q);
        self.check_stages(c, stages)?;
        self.check_pass_words(q, c, runs, stages)?;
        let first = self.first_read_positions(stages, c);
        let words = self.block_words_of_runs(c, first.as_slice(), runs)?;
        let plain = runs_of(runs, &words);
        // The kernels find a page by its place in the table's list, so what the block says of the
        // positions is checked as it counts them.
        let (held, held_first) = (
            self.held_stages(c, stages),
            self.held_first(c, first.as_slice()),
        );
        let requests = slices_of(&held);
        proof {
            self.lemma_pass_store(q as int);
        }
        let b = match self.path.build_pass(
            q,
            params,
            plain.as_slice(),
            &PassCacheInput { requests: requests.as_slice(), first: held_first.as_slice() },
            pass_store(self.handle.chain_stores_ref()),
            scratch,
        ) {
            Some(b) => b,
            None => return Err(CallRefusal::BadBinding),
        };
        // What the block was checked for (no runtime effect).
        let _checked = b.bytes();
        proof {
            self.lemma_carries(c, first@, (runs@, words, plain@), b.made(), b.block());
            assert(passes_given(requests@) =~= self.held_rows(c, stages@));
        }
        let ghost of = first@;
        Ok((b, Ghost(of)))
    }

    /// Whether a pass of plan `plan` may go now, after record `previous_record` with at most copies
    /// in between: the plan's place, and how many steps the records run. Refused, by name: a
    /// session that stopped; a plan that does not propose; a record that is no step of batch
    /// tokens, or after which a record other than a copy was submitted; and a session with no room
    /// for one more.
    fn may_go(&self, plan: u32, previous_record: InvocationId) -> (r: Result<(usize, u64), CallErr>)
        requires
            self.holds(),
        ensures
            r matches Ok(x) ==> {
                let v = self.path.view();
                &&& x.0 == plan && x.0 < v.opened.0.spec_plans().len()
                    && v.opened.0.spec_plans()[x.0 as int].spec_plan_invocation_kind() is Proposes
                &&& self.running() && self.stands_since(previous_record.0) && v.next < u64::MAX - 1
                    && steps_in_flight(v.in_flight) < v.depth && x.1 as nat == self.ran()
            },
            r matches Err(e) ==> e is Refused,
    {
        self.check_runs()?;
        let q = match self.proposing(plan) {
            Ok(q) => q,
            Err(why) => return Err(CallErr::Refused(why)),
        };
        proof {
            self.lemma_at_hand();
        }
        // What the pass reads beside its block is good only while no other record was submitted
        // since, except copies on a queue of their own (`stands_since`). A refusal tells the caller
        // so.
        let next = self.path.next_record();
        let stands = match self.kinds.copies() {
            Some(n) => previous_record.0 < next && next - previous_record.0 - 1 == n && (n == 0
                || self.path.uses_copy_stream()),
            None => false,
        };
        if !stands {
            return Err(CallErr::Refused(CallRefusal::NotLive));
        }
        if self.path.step_submissions_in_flight() >= self.path.depth() || self.path.next_record()
            >= u64::MAX - 1 {
            return Err(CallErr::Refused(CallRefusal::Full));
        }
        match self.steps_ran_now() {
            Some(n) => Ok((q, n)),
            None => Err(CallErr::Refused(CallRefusal::Full)),
        }
    }

    /// **Sends a pass of plan `plan`** after record `previous_record`, with the parameters `params`
    /// and the words that `runs` name, in the order of its block. `stages` says what each pass does
    /// in the plan's own cache; none goes past the pages that its request has. What it reads on the
    /// GPU beside its block is what `previous_record` left there. So it is refused once another
    /// record was submitted since, unless that one only copies on a queue of its own
    /// (`stands_since`).
    ///
    /// **Its block is the one that was asked for** (`went_out`): it holds the number that each word
    /// names, in its place, and it was checked with these very `params` and `stages`.
    ///
    /// `scratch` is memory of the check, which the caller keeps from pass to pass: no answer goes
    /// by what it had.
    pub(super) fn propose(
        &mut self,
        plan: u32,
        previous_record: InvocationId,
        params: &[i64],
        runs: &[AskedRun],
        stages: &[AskedStage],
        scratch: &mut FactScratch,
    ) -> (r: Result<InvocationId, CallErr>)
        requires
            old(self).holds(),
        ensures
            final(self).propose_right(
                &*old(self),
                plan,
                previous_record,
                params@,
                runs@,
                stages@,
                r,
            ),
    {
        proof {
            reveal(ExecutionState::propose_right);
            super::grown::lemma_grew_same(*self);
        }
        let (q, ran) = self.may_go(plan, previous_record)?;
        let (b, Ghost(first)) = match self.block_asked(q, params, runs, stages, scratch) {
            Ok(b) => b,
            Err(why) => return Err(CallErr::Refused(why)),
        };
        self.send_asked(q, ran, &b, stages, Ghost((plan, previous_record)), Ghost((runs@, first)))
    }

    /// `propose`, of block `b` that was built for plan `q` and these stages (`block_asked`), after
    /// records that run `ran` steps. `at`: the plan and the record before, as the caller named
    /// them. `asked`: the runs, and the first position that the pass reads of each batched request.
    fn send_asked(
        &mut self,
        q: usize,
        ran: u64,
        b: &PlainBlock,
        stages: &[AskedStage],
        Ghost(at): Ghost<(u32, InvocationId)>,
        Ghost(asked): Ghost<(Seq<AskedRun>, Seq<u32>)>,
    ) -> (r: Result<InvocationId, CallErr>)
        requires
            old(self).holds() && old(self).running(),
            ({
                let v = old(self).path.view();
                &&& at.0 == q && q < v.opened.0.spec_plans().len()
                    && v.opened.0.spec_plans()[q as int].spec_plan_invocation_kind() is Proposes
                &&& old(self).stands_since(at.1.0) && v.next < u64::MAX - 1 && steps_in_flight(
                    v.in_flight,
                ) < v.depth && ran as nat == old(self).ran()
                &&& v.tables.len() > 0 ==> b.made().passes == old(self).held_rows(
                    old(self).page_size(q as int),
                    stages@,
                ) && b.made().first == old(self).held_firsts(old(self).page_size(q as int), asked.1)
            }),
            pass_made(old(self).path.view(), q as int, b.made()) && plain_checked(
                b.block(),
                b.made(),
            ),
            old(self).stages_fit(old(self).page_size(q as int), stages@) && old(
                self,
            ).pass_words_right(q as int, asked.0, stages@),
            old(self).reads_own(stages@, asked.1) && old(self).runs_there(
                old(self).page_size(q as int),
                asked.1,
                asked.0,
            ),
            old(self).carries(old(self).page_size(q as int), asked.1, asked.0, b.made(), b.block()),
        ensures
            final(self).propose_right(
                &*old(self),
                at.0,
                at.1,
                b.made().params,
                asked.0,
                stages@,
                r,
            ),
    {
        hide(pass_made);
        let ghost old = *self;
        let (r, sent) = self.send_built(q, ran, b, stages);
        let ghost (w, s) = sent@;
        proof {
            self.lemma_asked_right(old, w, s, (at, asked, stages@), r);
        }
        r
    }

    /// **Block `b` goes as a pass of plan `q`**, or the session stops: which of the two the answer
    /// says, and the state shows the pass as sent (`passed_out`). Whether it is what somebody asked
    /// for, its caller says (`send_asked`).
    fn send_built(&mut self, q: usize, ran: u64, b: &PlainBlock, stages: &[AskedStage]) -> (o: (
        Result<InvocationId, CallErr>,
        Ghost<(Served, Passing)>,
    ))
        requires
            old(self).holds() && old(self).running(),
            ({
                let v = old(self).path.view();
                &&& q < v.opened.0.spec_plans().len()
                    && v.opened.0.spec_plans()[q as int].spec_plan_invocation_kind() is Proposes
                &&& v.next < u64::MAX - 1 && steps_in_flight(v.in_flight) < v.depth && ran as nat
                    == old(self).ran()
            }),
            pass_made(old(self).path.view(), q as int, b.made()) && plain_checked(
                b.block(),
                b.made(),
            ),
        ensures
            ({
                let (w, s) = o.1@;
                &&& old(self).is_run(w) && passed_out(
                    SessionTransition { old: *old(self), new: *final(self), w, w2: w },
                    s,
                )
                &&& s.copy is None && s.plan == q && s.made == b.made() && s.block == b.block()
                &&& match o.0 {
                    Ok(k) => s.r is Ok && k.0 == old(self).path.view().next,
                    Err(CallErr::Stopped(why)) => s.r is Err && final(self).fault == Some(why),
                    Err(CallErr::Refused(_)) => false,
                }
            }),
    {
        hide(pass_made);
        let ghost old = *self;
        let ghost w = self.lemma_a_run();
        proof {
            self.lemma_engine_inv();
            self.lemma_said_len();
            self.lemma_at_hand();
        }
        let k = self.path.next_record();
        let sent = self.path.send_pass(q, b);
        self.own.skip(Ghost(1nat));
        let ghost listed = self.path.view().lists.2.len() == old.path.view().lists.2.len() + 1;
        self.kinds.note(
            Ghost(
                if listed {
                    old.kinds@.push(SubmittedAs::Proposes)
                } else {
                    old.kinds@
                },
            ),
            Noted::Other,
        );
        let ghost s = Passing {
            plan: q,
            made: b.made(),
            ran,
            block: b.block(),
            tables: (old.path.table(), self.path.table()),
            r: sent,
            copy: None,
        };
        if let Err(ended) = sent {
            let why = stopped_by(ended);
            self.stop(why);
            proof {
                super::proved::pass_names::lemma_names_same(old.handle, self.handle);
                self.lemma_sent_out(old, w, s);
            }
            return (Err(CallErr::Stopped(why)), Ghost((w, s)));
        }
        proof {
            old.lemma_records_below(k);
        }
        // The pools count records from 1.
        note_submitted_pass(&mut self.handle, stages, Ghost((k + 1) as nat));
        let none: Vec<(coral_runtime_execution::session::control::deliver::StepNote, u32)> =
            Vec::new();
        self.reads.note(Some(q), ran, none);
        proof {
            lemma_owes_none(old.reads, self.reads, q, ran);
            self.lemma_sent_out(old, w, s);
        }
        (Ok(InvocationId(k)), Ghost((w, s)))
    }

    /// What `propose` promises, of a pass that the state shows as sent (`passed_out`), or that
    /// stopped the session. `x`: the plan and the record before, as the caller named them; the runs
    /// and the first positions; and the stages.
    proof fn lemma_asked_right(
        &self,
        old: Self,
        w: Served,
        s: Passing,
        x: ((u32, InvocationId), (Seq<AskedRun>, Seq<u32>), Seq<AskedStage>),
        r: Result<InvocationId, CallErr>,
    )
        requires
            old.holds() && old.is_run(w) && old.running() && old.path.view().next < u64::MAX,
            passed_out(SessionTransition { old, new: *self, w, w2: w }, s) && s.copy is None,
            x.0.0 == s.plan && old.stands_since(x.0.1.0),
            pass_made(old.path.view(), s.plan as int, s.made) && plain_checked(s.block, s.made),
            old.path.view().tables.len() > 0 ==> s.made.passes == old.held_rows(
                old.page_size(s.plan as int),
                x.2,
            ) && s.made.first == old.held_firsts(old.page_size(s.plan as int), x.1.1),
            old.stages_fit(old.page_size(s.plan as int), x.2) && old.pass_words_right(
                s.plan as int,
                x.1.0,
                x.2,
            ),
            old.reads_own(x.2, x.1.1) && old.runs_there(old.page_size(s.plan as int), x.1.1, x.1.0),
            old.carries(old.page_size(s.plan as int), x.1.1, x.1.0, s.made, s.block),
            match r {
                Ok(k) => s.r is Ok && k.0 == old.path.view().next,
                Err(CallErr::Stopped(why)) => s.r is Err && self.fault == Some(why),
                Err(CallErr::Refused(_)) => false,
            },
        ensures
            self.propose_right(&old, x.0.0, x.0.1, s.made.params, x.1.0, x.2, r),
    {
        hide(pass_made);
        reveal(ExecutionState::propose_right);
        self.lemma_proposed(old, w, s);
        if let Ok(k) = r {
            assert(plain_checked(s.block, s.made) && old.reads_own(x.2, x.1.1) && self.went_out(
                &old,
                k.0,
                x.0.0,
                s.made.params,
                x.1.0,
                x.2,
                x.1.1,
            ));
        }
    }

    /// How many steps the records run. `None`: more than the number type can hold.
    pub(super) fn steps_ran_now(&self) -> (n: Option<u64>)
        requires
            self.holds() && self.fault is None,
        ensures
            n matches Some(n) ==> n as nat == self.ran(),
    {
        proof {
            self.lemma_engine_inv();
            self.lemma_caught_up();
            reveal(caught_up);
        }
        let n = self.handle.steps_made()?;
        Some(n as u64)
    }

    /// **What the call did is a pass, or a record that copies**: what its parts left, put together.
    /// For a copy that brings something back this includes what the pools and the policy took
    /// (`engine_after_pass`), and what it says of itself (`restore_submitted_right`), which the
    /// call shows beforehand.
    pub(super) proof fn lemma_sent_out(&self, old: Self, w: Served, s: Passing)
        requires
            old.state_holds() && old.fault is None && old.handle.inv() && !old.handle.broken(),
            s.plan < old.path.view().opened.0.spec_plans().len(),
            match s.copy {
                None => {
                    &&& old.path.view().opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() is Proposes
                        && plain_checked(s.block, s.made) && pass_made(
                        old.path.view(),
                        s.plan as int,
                        s.made,
                    )
                    &&& pass_gives(
                        (old.path.view(), self.path.view()),
                        s.tables,
                        (s.plan as int, s.made.params, (s.made.plan.places.parts@, s.block)),
                        s.r,
                    )
                },
                Some(c) => {
                    &&& old.path.view().opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() is Copies
                    &&& if c.back is None {
                        copy_ready(old, s.plan as int, c)
                    } else {
                        restore_submitted_right(
                            SessionTransition { old, new: *self, w, w2: w },
                            s.plan as int,
                            c,
                        )
                    }
                    &&& copy_gives(
                        (old.path.view(), self.path.view()),
                        s.tables,
                        (s.plan as int, c.ints, c.steps()),
                        s.r,
                    )
                },
            },
            self.path.inv() && self.path.startup() == old.path.startup() && s.tables == (
                old.path.table(),
                self.path.table(),
            ),
            *self == (ExecutionState {
                path: self.path,
                reads: self.reads,
                handle: self.handle,
                own: self.own,
                kinds: self.kinds,
                fault: self.fault,
                policy: self.policy,
                recurrent_states: self.recurrent_states,
                ..old
            }),
            self.fault is Some == (s.r is Err),
            self.handle.inv() && engine_same(old.handle, self.handle) && engine_after_pass(
                SessionTransition { old, new: *self, w, w2: w },
                s.back(),
            ) && self.handle.broken() == (s.r is Err),
            self.kinds@ == if self.path.view().lists.2.len() == old.path.view().lists.2.len() + 1 {
                old.kinds@.push(s.kind())
            } else {
                old.kinds@
            },
            // A copy that brings something back shows what the library's own stores took by it; any
            // other record leaves nothing there.
            s.back() is Some ==> library_stores_after_pass(
                SessionTransition { old, new: *self, w, w2: w },
                s.back(),
            ),
            // The positions that a pass made name its record; no other record is named so.
            s.back() is None ==> names_beside(
                old.handle,
                self.handle,
                if s.copy is None && s.r is Ok {
                    Some((old.kinds@.len() + 1) as nat)
                } else {
                    None
                },
            ),
            s.back() is None ==> {
                &&& self.own.right() && self.own.plans() == old.own.plans() && self.own.drivers()
                    == old.own.drivers()
                &&& self.own.recorded_actions() == old.own.recorded_actions() + skipped::<
                    DriverListOf<L>,
                >(1) && records_longer(old.own.records(), self.own.records())
                &&& forall|x: CellContents| #[trigger] old.own.follows(x) ==> self.own.follows(x)
            },
            s.r is Ok ==> pass_flight(old.reads, self.reads, s.plan, s.ran) && s.ran as nat
                == old.ran(),
            s.r is Err ==> self.reads == old.reads,
        ensures
            passed_out(SessionTransition { old, new: *self, w, w2: w }, s),
    {
        let t = SessionTransition { old, new: *self, w, w2: w };
        self.path.lemma_inv_state();
        assert(readouts_holds(old.reads)) by {
            old.lemma_readouts_holds();
            old.lemma_numbers_right();
            reveal(numbers_right);
        }
        assert(pass_sent(t, s)) by {
            reveal(pass_sent);
        }
        if s.back() is Some {
            super::proved::pass_names::lemma_names_stay(old.handle, self.handle);
        }
        reveal(pass_flight);
        reveal(passed_out);
    }

    /// What the call promises, after an `Ok` and after a failure.
    pub(super) proof fn lemma_proposed(&self, old: Self, w: Served, s: Passing)
        requires
            old.holds() && old.is_run(w) && old.fault is None,
            passed_out(SessionTransition { old, new: *self, w, w2: w }, s),
            old.path.view().next < u64::MAX,
        ensures
            self.holds() && self.grew(&old) && self.same_clients(&old),
            self.handle.steps() == old.handle.steps() && self.table == old.table && self.took
                == old.took,
            forall|n: super::names::HostOutputName| #[trigger] self.waiting(n) == old.waiting(n),
            forall|p: super::names::PendingOutputName| #[trigger] self.named(p) == old.named(p),
            self.fault is Some == (s.r is Err),
            s.r is Ok ==> self.next_record() == old.next_record() + 1 && self.in_flight()
                == old.in_flight() + 1 && old.next_record() == old.path.view().next,
            s.r is Ok ==> self.path.view().lists.2[old.next_record() as int].plan == s.plan,
            s.r is Ok && s.copy is None ==> only_proposes(
                self.path.view().lists.2,
                self.path.startup().served().raw(),
                old.next_record() as int,
            ),
            s.r is Ok && s.copy is None ==> {
                let (l, k) = (self.path.view().lists.0, old.next_record() as int);
                k < l.len() && inbox_given(l[k].frame, l[k].ws, s.made.plan.places.parts@, s.block)
                    && self.path.view().lists.2[k].args.ints == ints_den(s.made.params)
            },
    {
        let t = SessionTransition { old, new: *self, w, w2: w };
        lemma_passed_holds(t, s);
        reveal(passed_out);
        assert forall|q: ReqId| #[trigger] self.live(q) == old.live(q) by {}
        if s.r is Ok {
            lemma_passed(t, s);
            assert(old.next_record() == old.path.view().next) by {
                old.lemma_numbers_right();
                reveal(numbers_right);
            }
            let (p, l) = (old.path.view(), self.path.view().lists.2);
            assert(l[p.next as int] == l.last());
            if s.copy is Some {
                return;
            }
            reveal(pass_sent);
            lemma_state(p, old.path.startup().served().d());
            lemma_kind_proposes::<B, K>(p.opened.0, p.opened.1, p.host.0, s.plan as int);
            old.path.lemma_view_opened();
            lemma_pass_listed(
                (p, self.path.view()),
                s.tables,
                (s.plan as int, s.made.params, (s.made.plan.places.parts@, s.block)),
                s.r,
                old.path.startup().served().d(),
            );
        }
    }
}

} // verus!
#[cfg(test)]
#[path = "propose_tests.rs"]
mod tests;
