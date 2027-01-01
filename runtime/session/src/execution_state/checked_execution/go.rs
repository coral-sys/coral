//! **A record goes** (`CheckedExecution::go`): the caller says how many steps each batched request
//! makes, and nothing else. What a batched request takes in, whether it gives a token and which
//! steps are at the end of a page follow from its request slot ([`ActiveRequest`]).
//!
//! The caller is not proved. So the call compares what it needs before it changes anything, and
//! says which batched request cannot go ([`SubmitRefusal`]).
//!
//! It is [`CheckedExecution::submit_plan`] of the batched requests that the request slots name
//! (`asked_of`), looked up before, and it promises what that promises.
use super::super::names::{AddedSteps, InvocationId, BlockOrigin};
#[cfg(verus_keep_ghost)]
use super::super::rows_ahead::asked;
use super::super::rows_ahead::UpcomingBatchedRequest;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::grown::lemma_grew_same;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::request_slots::flights::{
    has_batched_request, in_turn, distinct_request_slots_in_batch_order, outputs_of_first,
};
use coral_runtime_session_tables::request_slots::flights::{
    UnfinishedInvocations, LaunchedBatchedRequest,
};
use coral_runtime_session_tables::request_slots::rows::{RequestSlotEntry, RequestSlotTable, StepForm};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::request_slots::rows::{made, slot_entry_right};

#[cfg(verus_keep_ghost)]
use super::super::submit::early::tokens_named;
use super::super::submit::early::Early;
#[cfg(verus_keep_ghost)]
use super::super::steps::observe::waited;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::apart_rows::lemma_pages_same;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::lemma_stores_same;

mod lent;
mod named;
mod noted;
mod sent;

use lent::lent_batched_requests;
use named::name_tokens;
use noted::note_batched_requests;
use sent::rows_there;
#[cfg(verus_keep_ghost)]
use sent::lemma_lent_asked;

mod ledger_kept;
mod asked_rows;
mod steps_noted;
#[cfg(verus_keep_ghost)]
use ledger_kept::{lemma_ledger_kept, lemma_running};
#[cfg(verus_keep_ghost)]
pub(super) use ledger_kept::{lemma_ledger_same, lemma_lent_submitted, lemma_nothing_new};
#[cfg(verus_keep_ghost)]
use asked_rows::{
    lemma_batched_request_written, lemma_batched_requests_asked, lemma_batched_requests_in_order,
    lemma_batched_requests_looked, lemma_few_each, lemma_on_same, lemma_tokens_named,
};
#[cfg(verus_keep_ghost)]
pub(super) use asked_rows::lemma_batched_requests_stand;
#[cfg(verus_keep_ghost)]
use steps_noted::{lemma_not_yet, lemma_runs_directly_after, lemma_stepped, lemma_still_right};

verus! {

/// What a step has of a request beside the numbers and the tokens in the request slot table
/// ([`RequestSlotTable`]): the names that the session gave.
pub struct ActiveRequest {
    /// The request.
    pub who: ReqName,
    /// Its root.
    pub root: StepName,
    /// **How many of the tokens before its answer are its own prompt.** Those after them were
    /// delivered to its client by an earlier run of this text. The table counts both as its prompt,
    /// and only their source differs.
    pub own_prompt_len: u32,
    /// The step that its next one follows. The root, as long as it has run none.
    pub step: StepName,
    /// The request slot lets that step go once the next one is there. Not the root, and not a step
    /// at the end of a page, whose name the record gave out ([`PageEnd`]).
    pub own: bool,
    /// **The last step of its prompt**, where the rule's rounds follow it beside the round before
    /// them ([`StepForm::apart`]). It is that step from the prompt's last piece on. Before that it
    /// is the root, and so it stays where one edge serves for both.
    pub input: StepName,
    /// The request slot lets `input` go as the request leaves. No round lets it go.
    pub input_own: bool,
    /// The name of the output that gave its last token.
    pub last_token: Option<HostOutputName>,
    /// **The steps before its last one that wait for a token to be read.** Its last step took its
    /// token on the device, and the host has not read that token yet: then the first is the last
    /// step whose text is known, and each after it took a token that is not read either. Empty: the
    /// text of its last step is known. The step after the first learns its token as soon as the
    /// host has read it (`CheckedExecution::learns_read_token`), and the first is let go.
    pub unread: Vec<KeptStep>,
    /// A step of it never learned its token. From there on no page goes to the prefix cache: the
    /// session has no text that says what the page was made from.
    pub text_lost: bool,
    /// The tokens that its client can still take, with those in flight subtracted.
    pub room: u32,
    /// Proposed tokens to follow its last token, for its next record alone.
    pub proposed_tokens: Vec<u32>,
    /// **The steps of a batched request with proposed tokens that is in flight**, in their order.
    /// The request stays where it was until the output tokens say how many of them stay, and no
    /// other batched request of it is submitted until then.
    pub open: Vec<StepName>,
    /// Its batched request in the next record.
    pub upcoming: UpcomingBatchedRequest,
}

/// A step that a request keeps until the step after it knows its token.
#[derive(Clone, Copy)]
pub struct KeptStep {
    /// The step.
    pub step: StepName,
    /// The request slot lets it go. Else it is the step at the end of a page, which waits for the
    /// cache or belongs to it.
    pub own: bool,
}

impl ActiveRequest {
    /// `take_from_last_token`.
    fn goes_on_from(&self) -> (t: InputSource)
        ensures
            t == take_from_last_token(*self),
    {
        match self.last_token {
            Some(readout) => InputSource::Fed { readout, lo: 0, hi: 1 },
            None => InputSource::FromStep { parent: self.step },
        }
    }

    /// A request slot that nobody has.
    pub(super) fn nobody() -> (s: Self)
        ensures
            !s.own && !s.input_own && s.open@.len() == 0 && s.unread@.len() == 0,
    {
        let none = StepName { session: 0, slot: 0, generation: 0 };
        ActiveRequest {
            who: ReqName { session: 0, number: 0 },
            root: none,
            own_prompt_len: u32::MAX,
            step: none,
            own: false,
            input: none,
            input_own: false,
            last_token: None,
            unread: Vec::new(),
            text_lost: false,
            room: 0,
            proposed_tokens: Vec::new(),
            open: Vec::new(),
            upcoming: UpcomingBatchedRequest::blank(),
        }
    }

    /// The request can make these `n` steps: a piece of its prompt, or its last token with all its
    /// proposed tokens. `r`: its table entry. `token_count`: how many tokens it has. Steps that
    /// take in the last token of a prompt give one, and its client needs room for that. A round
    /// takes no token in: it goes alone, once the output of the one before was judged.
    pub(super) open spec fn may(
        &self,
        r: RequestSlotEntry,
        token_count: nat,
        n: u32,
        form: StepForm,
    ) -> bool {
        &&& self.open@.len() == 0 && r.old + n <= u32::MAX
        &&& if r.old < r.prompt {
            r.old + n <= r.prompt && (0 < n && r.old + n >= r.prompt ==> self.room > 0) && (r.old
                < self.own_prompt_len ==> r.old + n <= self.own_prompt_len)
        } else if !form.words {
            n == 1 && self.proposed_tokens@.len() == 0 && self.room > 0 && made(r, form.first)
                == r.got
        } else {
            &&& n == 1 + self.proposed_tokens@.len() && n <= u16::MAX && n <= self.room
            &&& if self.last_token is Some {
                r.old < token_count
            } else {
                // Only the GPU has the token. No more steps go out than tokens may still be given.
                n == 1 && token_count <= r.old && r.old + 1 < token_count + r.left
            }
        }
    }
}

/// What the active request `s` goes on from after its prompt: the token of its last step, by its
/// name if the host has read it. If not, the GPU gives the token, and the batched request names the
/// step.
pub(super) open spec fn take_from_last_token(s: ActiveRequest) -> InputSource {
    match s.last_token {
        Some(readout) => InputSource::Fed { readout, lo: 0, hi: 1 },
        None => InputSource::FromStep { parent: s.step },
    }
}

/// The batched request of `r` takes in proposed tokens with its `n` steps, so its request does not
/// move before the tokens are back.
pub(super) open spec fn has_proposed_tokens(r: RequestSlotEntry, n: u32) -> bool {
    r.old >= r.prompt && n > 1
}

/// No live request is over: the call that takes in a request's last token also takes the request
/// out of the record.
pub(super) open spec fn none_over(lines: RequestSlotTable<()>) -> bool {
    forall|s: int|
        0 <= s < lines.request_slots() && (#[trigger] lines.row(s)).live ==> !lines.row(s).over
}

/// Each batched request that is to run something can (`ActiveRequest::may`).
pub(super) open spec fn all_may(
    active_requests: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    upto: int,
) -> bool {
    forall|p: int|
        0 <= p < upto && #[trigger] takes[p] > 0 ==> active_requests[lines.order()[p] as int].may(
            lines.row(lines.order()[p] as int),
            lines.tokens_of_slot(lines.order()[p] as int).len(),
            takes[p],
            lines.form(),
        )
}

/// The step at the end of a page that a record filled. From then on the caller decides whether to
/// keep the page by it or to release it.
#[derive(Clone, Copy)]
pub struct PageEnd {
    /// The request slot.
    pub request_slot: u16,
    /// How many steps its request had there.
    pub len: u32,
    /// The step.
    pub step: StepName,
}

/// Which step a new step follows on a parent edge of the graph.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EdgeStep {
    /// The step before it.
    Before,
    /// The step before it, if the GPU passes that step's token to it; otherwise the root. The graph
    /// has at most one such edge.
    Fed,
    /// The root.
    Root,
    /// The step that gave the output before: the round before it, or the root where there is none.
    Output,
    /// The last step of its prompt. Inside the prompt the step before it.
    Prompt,
}

/// The step that a step of request slot `s` follows on an edge. `r`: its table entry. `gpu`: the
/// GPU gives it its token.
pub(super) open spec fn parent_on(
    s: ActiveRequest,
    r: RequestSlotEntry,
    by: EdgeStep,
    gpu: bool,
) -> StepName {
    one_of((s.step, s.root, s.input), (r.old, r.prompt), by, gpu)
}

/// `parent_on`, by the step before, the root and the prompt's last step (`names`), and by the steps
/// so far and the length of the prompt (`at`).
pub(super) open spec fn one_of(
    names: (StepName, StepName, StepName),
    at: (u32, u32),
    by: EdgeStep,
    gpu: bool,
) -> StepName {
    let (step, root, input) = names;
    match by {
        EdgeStep::Before => step,
        EdgeStep::Fed => if gpu {
            step
        } else {
            root
        },
        EdgeStep::Root => root,
        // The first round follows no round.
        EdgeStep::Output => if at.0 <= at.1 {
            root
        } else {
            step
        },
        EdgeStep::Prompt => if at.0 < at.1 {
            step
        } else {
            input
        },
    }
}

/// The next step of request slot `s` takes in a token that only the GPU has.
pub(super) open spec fn gpu_fed(s: ActiveRequest, r: RequestSlotEntry, words: bool) -> bool {
    words && r.old >= r.prompt && s.last_token is None
}

/// What a record needs to know of the graph and the pages, worked out at verified startup.
pub struct StepEdges {
    /// The parent edges, each with the step that a new step follows on it.
    pub edges: Vec<(u64, EdgeStep)>,
    /// How many cells a page has.
    pub page: u32,
    /// How the steps of a request follow each other, as the rule's links say. The request slot
    /// table has the same.
    pub form: StepForm,
}

/// **The batched request that request slot `s` asks for with `n` steps**, at batch index `p` of the
/// record. `r`: its table entry. The batch indices have no gap: a contract that keeps states wants
/// a step of each batched request up to the last.
pub(super) open spec fn asks(
    s: ActiveRequest,
    r: RequestSlotEntry,
    n: u32,
    p: int,
    c: StepEdges,
    x: NamedBatchedRequest,
) -> bool {
    asks_with(
        s,
        r,
        n,
        p,
        c,
        x,
        (
            gpu_fed(s, r, c.form.words),
            if c.form.words {
                take_from_last_token(s)
            } else {
                InputSource::Parent
            },
        ),
    )
}

/// `asks`, where a batched request after its prompt takes in `w.1`. `w.0`: the GPU gives it, not
/// the host.
pub(super) open spec fn asks_with(
    s: ActiveRequest,
    r: RequestSlotEntry,
    n: u32,
    p: int,
    c: StepEdges,
    x: NamedBatchedRequest,
    w: (bool, InputSource),
) -> bool {
    &&& x.batch_index == p && if r.old < r.prompt {
        x.proposed_tokens@.len() == 0
    } else {
        x.proposed_tokens@ == s.proposed_tokens@
    }
    &&& x.parents@.len() == c.edges@.len() && forall|k: int|
        0 <= k < c.edges@.len() ==> #[trigger] x.parents@[k] == (
            c.edges@[k].0,
            parent_on(s, r, c.edges@[k].1, w.0),
        )
    &&& x.take == if r.old < r.prompt {
        front_of(s.root, s.own_prompt_len, r.old, n)
    } else {
        w.1
    }
}

/// What a batched request before its answer takes in with `n` steps, after `old` steps: tokens of
/// the request's own prompt, or after these the tokens delivered to its client before.
pub(super) open spec fn front_of(root: StepName, asked: u32, old: u32, n: u32) -> InputSource {
    if old < asked {
        InputSource::Input { root, lo: old, hi: (old + n) as u32 }
    } else {
        InputSource::Delivered { root, lo: (old - asked) as u32, hi: (old - asked + n) as u32 }
    }
}

/// `asks`, but for the token of a batched request that goes on from one, which the host will give:
/// which token it takes in is said once it is there. A round takes none in, and that is said.
pub(super) open spec fn asks_but_token(
    s: ActiveRequest,
    r: RequestSlotEntry,
    n: u32,
    p: int,
    c: StepEdges,
    x: NamedBatchedRequest,
) -> bool {
    asks_with(
        s,
        r,
        n,
        p,
        c,
        x,
        (
            false,
            if c.form.words {
                x.take
            } else {
                InputSource::Parent
            },
        ),
    )
}

/// Each batched request that is to run something after its prompt has a token that the host has
/// read.
pub(super) open spec fn last_tokens_known(
    active_requests: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    upto: int,
) -> bool {
    forall|p: int|
        0 <= p < upto && #[trigger] takes[p] > 0 ==> !gpu_fed(
            active_requests[lines.order()[p] as int],
            lines.row(lines.order()[p] as int),
            lines.form().words,
        )
}

/// **The batched requests `requests` were written and looked up before their tokens were there**
/// (`e`), and the request slots have them still: batched request `p` of the order, if it runs, is
/// the batched request of its request slot.
#[verifier::opaque]
pub(super) open spec fn batched_requests_stand(
    active_requests: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    requests: Seq<NamedBatchedRequest>,
    fed: Seq<bool>,
) -> bool {
    &&& takes.len() == lines.order().len() && requests.len() == running(takes, takes.len() as int)
        && fed.len() == requests.len()
    &&& forall|p: int|
        0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> {
            let (s, k) = (lines.order()[p] as int, running(takes, p));
            &&& active_requests[s].upcoming.row() == requests[k] && asks_but_token(
                active_requests[s],
                lines.row(s),
                takes[p],
                k,
                c,
                requests[k],
            )
            &&& fed[k] == continues_from_token(lines, p)
        }
}

/// The list `on` has the request slot of each batched request that runs, in batch order.
#[verifier::opaque]
pub(super) open spec fn on_stand(order: Seq<u16>, takes: Seq<u32>, on: Seq<u16>) -> bool {
    &&& takes.len() == order.len() && on.len() == running(takes, takes.len() as int)
    &&& forall|p: int|
        0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> on[running(takes, p)] == order[p]
}

/// How many of the first `p` batched requests run something. Opaque: many facts say
/// `running(takes, q)` for each `takes[q]`, and with its body in sight each of them names
/// `takes[q - 1]`, which can wake the same fact again. `lemma_running_next` counts on.
#[verifier::opaque]
pub(super) open spec fn running(takes: Seq<u32>, p: int) -> int
    decreases p,
{
    if p <= 0 {
        0
    } else {
        running(takes, p - 1) + if takes[p - 1] > 0 {
            1int
        } else {
            0
        }
    }
}

/// **The batched requests of the record**: for each that runs something, what its request slot asks
/// for, in batch order.
#[verifier::opaque]
pub(super) open spec fn asked_of(
    active_requests: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    asked: Seq<NamedBatchedRequest>,
) -> bool {
    &&& asked.len() == running(takes, takes.len() as int)
    &&& forall|p: int|
        0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> asks(
            active_requests[lines.order()[p] as int],
            lines.row(lines.order()[p] as int),
            takes[p],
            running(takes, p),
            c,
            asked[running(takes, p)],
        )
}

/// The entries of the record: one for each batched request that runs something, with its request
/// slot, its batch index, the steps before it, its own steps and how many outputs it gives. `x`:
/// the record, as the engine named it.
#[verifier::opaque]
pub(super) open spec fn went_of(
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
    requests: Seq<LaunchedBatchedRequest>,
) -> bool {
    &&& requests.len() == running(takes, takes.len() as int) && requests.len() == x.steps@.len()
    &&& forall|p: int|
        0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> {
            let (w, s) = (requests[running(takes, p)], lines.order()[p]);
            w.request_slot == s && w.batch_index == running(takes, p) && w.old == lines.row(
                s as int,
            ).old && w.steps == takes[p] && w.gives == x.steps@[running(takes, p)].reads@.len()
        }
}

/// **The request slot `x` has each step that it is to let go only once** ([`ActiveRequest::own`],
/// [`ActiveRequest::input_own`]), where the rule's rounds follow the prompt's last step. `r`: its
/// table entry.
pub(super) open spec fn names_once(x: ActiveRequest, r: RequestSlotEntry) -> bool {
    &&& x.own && x.input_own ==> x.step
        != x.input
    // It has no batched request with proposed tokens in flight.
    &&& x.open@.len()
        == 0
    // No step of it waits for a token: a round takes none on the device.
    &&& x.unread@.len()
        == 0
    // Within its prompt it does not have the prompt's last step.
    &&& r.live && r.old < r.prompt ==> !x.input_own
}

/// `names_once` holds of each request slot.
pub(super) open spec fn ledger(xs: Seq<ActiveRequest>, lines: RequestSlotTable<()>) -> bool {
    forall|s: int| 0 <= s < xs.len() ==> names_once(#[trigger] xs[s], lines.row(s))
}

/// On one of the edges a step follows the last step of its prompt.
#[verifier::opaque]
pub open(super) spec fn names_prompt(edges: Seq<(u64, EdgeStep)>) -> bool {
    exists|k: int| 0 <= k < edges.len() && (#[trigger] edges[k]).1 is Prompt
}

/// The `n` steps that a batched request makes in a record end its prompt, and the rule's rounds
/// follow that end. `r`: its table entry.
pub(super) open spec fn ends_prompt(r: RequestSlotEntry, n: u32, form: StepForm) -> bool {
    form.apart && r.old < r.prompt && r.old + n == r.prompt
}

/// What a record that went leaves in the request slot `s`, whose new steps are `new`: `t`. It goes
/// on from the last of them, or holds them all until the tokens are back (`holds`). `ends`: they
/// end its prompt (`ends_prompt`), and from then on only `input` has the last one.
pub(super) open spec fn moved(
    s: ActiveRequest,
    t: ActiveRequest,
    holds: bool,
    new: AddedSteps,
    ends: bool,
    form: StepForm,
) -> bool {
    &&& if holds {
        t.step == s.step && t.own == s.own && t.open@ == new.steps@
    } else {
        (if new.steps@.len() > 0 {
            t.step == new.steps@.last()
        } else {
            t.step == s.step && t.own == s.own
        }) && t.open@.len() == 0
    }
    &&& if form.apart && !holds && new.steps@.len() > 0 {
        t.own == !ends && if ends {
            t.input == new.steps@.last() && t.input_own
        } else {
            t.input == s.input && t.input_own == s.input_own
        }
    } else {
        t.input == s.input && t.input_own == s.input_own
    }
    // A round takes no token on the device, so no step of it waits for one.
    &&& form.apart ==> t.unread@
        == s.unread@
    // The token that it went on from belongs to none of the new steps.
    &&& t.who == s.who && t.root == s.root && t.last_token == (if holds {
        s.last_token
    } else {
        None
    }) && t.proposed_tokens@.len() == 0
    &&& t.room == if new.reads@.len() <= s.room {
        s.room - new.reads@.len()
    } else {
        0
    }
}

/// The table `b` is right, and has the order, the free request slots and the live ones of `a`.
#[verifier::opaque]
pub(super) open spec fn still_right(a: RequestSlotTable<()>, b: RequestSlotTable<()>) -> bool {
    &&& b.inv() && none_over(b) && b.order() == a.order() && b.free() == a.free()
        && b.request_slots() == a.request_slots() && b.sizes() == a.sizes() && b.form() == a.form()
    &&& forall|s: int| 0 <= s < a.request_slots() ==> (#[trigger] b.row(s)).live == a.row(s).live
}

/// The active requests after the record (`moved`).
#[verifier::opaque]
pub(super) open spec fn active_requests_advanced(
    a: Seq<ActiveRequest>,
    b: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
) -> bool {
    &&& b.len() == a.len()
    &&& forall|p: int|
        0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> {
            let s = lines.order()[p] as int;
            moved(
                a[s],
                b[s],
                has_proposed_tokens(lines.row(s), takes[p]),
                x.steps@[running(takes, p)],
                ends_prompt(lines.row(s), takes[p], lines.form()),
                lines.form(),
            )
        }
    &&& forall|i: int|
        0 <= i < a.len() && !runs(lines.order(), takes, i) ==> same_active_request(
            a[i],
            #[trigger] b[i],
        )
}

/// `t` is the table entry `r` after a record in which it made `n` steps. A request with proposed
/// tokens stays where it was until the tokens are back.
pub(super) open spec fn stepped(r: RequestSlotEntry, t: RequestSlotEntry, n: u32) -> bool {
    if has_proposed_tokens(r, n) {
        t == r
    } else {
        t == (RequestSlotEntry { old: (r.old + n) as u32, at: t.at, ..r })
    }
}

/// The entries of the request slots after the record (`stepped`), for those before place `upto` of
/// the order. Their tokens, their order and which are live stay as they were.
#[verifier::opaque]
pub(super) open spec fn lines_went(
    a: RequestSlotTable<()>,
    b: RequestSlotTable<()>,
    takes: Seq<u32>,
    upto: int,
) -> bool {
    &&& b.order() == a.order() && b.free() == a.free() && b.request_slots() == a.request_slots()
        && b.sizes() == a.sizes() && b.form() == a.form()
    &&& forall|s: int|
        0 <= s < a.request_slots() ==> #[trigger] b.tokens_of_slot(s) == a.tokens_of_slot(s)
    &&& forall|p: int|
        0 <= p < upto && #[trigger] takes[p] > 0 ==> stepped(
            a.row(a.order()[p] as int),
            b.row(a.order()[p] as int),
            takes[p],
        )
    &&& forall|s: int|
        0 <= s < a.request_slots() && !runs(a.order(), takes.take(upto), s) ==> #[trigger] b.row(s)
            == a.row(s)
}

/// **From `a` to `b` only step names were released**: the clients and the number of records in
/// flight are the same.
// verus-lint: allow(no-new-open-spec): one line, opaque, which the promises of the public calls name
#[verifier::opaque]
pub open spec fn steps_let_go<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(a: ExecutionState<'a, P, L, R, F, B, K, W>, b: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    b.holds() && b.grew(&a) && b.same_clients(&a) && b.in_flight() == a.in_flight() && b.running()
        == a.running()
}

/// **From `a` to `b` copies between the GPU and the host's memory were submitted or ended**, and
/// step names were released. No client got anything. A copying record may have been submitted or
/// have ended, but no step. A copy that the driver refuses, or that fails, stops the session.
// verus-lint: allow(no-new-open-spec): one line, opaque, which the promises of the public calls name
#[verifier::opaque]
pub open spec fn copies_went<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(a: ExecutionState<'a, P, L, R, F, B, K, W>, b: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    b.holds() && b.grew(&a) && b.same_clients(&a) && (b.running() ==> a.running())
}

/// **Nothing that a reader can see is different.** At most a plan's block differs, which a record
/// that was prepared ahead had borrowed.
// verus-lint: allow(no-new-open-spec): one line, opaque, which the promises of the public calls name
#[verifier::opaque]
pub open spec fn nothing_new<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(a: ExecutionState<'a, P, L, R, F, B, K, W>, b: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    b.holds() && b.grew(&a) && b.unchanged(&a) && b.same_clients(&a) && b.submitted()
        == a.submitted()
}

/// Request slot `s` has a batched request that runs something.
pub(super) open spec fn runs(order: Seq<u16>, takes: Seq<u32>, s: int) -> bool {
    exists|p: int| 0 <= p < takes.len() && #[trigger] takes[p] > 0 && order[p] == s
}

/// The lists that a record is written in, allocated at verified startup.
pub struct GoRoom {
    /// The batched requests of the next record.
    pub requests: Vec<LaunchedBatchedRequest>,
    /// The new steps of the batched request being written whose names are asked for beside the last
    /// one's: those at the end of a page, or all of them where proposed tokens are taken in.
    pub marks: Vec<u32>,
    /// The steps at the ends of the pages that the last record filled, in batch order.
    pub ends: Vec<PageEnd>,
    /// The steps that its batched requests went on from and that nobody else has.
    pub gone: Vec<StepName>,
    /// The request slot of each of its batched requests.
    pub on: Vec<u16>,
    /// How the block of the last submitted record was made.
    pub made: BlockOrigin,
    /// Whether a record that was not read is in flight.
    pub flies: bool,
}

/// No request slot is in the order twice, and each one exists.
pub(super) open spec fn order_right(order: Seq<u16>, request_slots: nat) -> bool {
    &&& order.len() <= u16::MAX && forall|p: int|
        0 <= p < order.len() ==> (#[trigger] order[p]) < request_slots
    &&& forall|p: int, q: int|
        0 <= p < q < order.len() ==> (#[trigger] order[p]) != (#[trigger] order[q])
}

/// Request slot `s` is in the order.
pub(super) open spec fn in_order(order: Seq<u16>, s: int) -> bool {
    exists|p: int| 0 <= p < order.len() && #[trigger] order[p] == s
}

/// `b` is `a` except for the buffers that the batched requests are written in.
pub(super) open spec fn same_active_requests(a: Seq<ActiveRequest>, b: Seq<ActiveRequest>) -> bool {
    &&& b.len() == a.len()
    &&& forall|i: int| 0 <= i < a.len() ==> same_active_request(a[i], #[trigger] b[i])
}

/// The two are of one request at one step.
pub(super) open spec fn same_active_request(a: ActiveRequest, b: ActiveRequest) -> bool {
    &&& b.who == a.who && b.root == a.root && b.own_prompt_len == a.own_prompt_len && b.step
        == a.step && b.own == a.own && b.input == a.input && b.input_own == a.input_own
        && b.last_token == a.last_token && b.room == a.room
    &&& b.proposed_tokens@ == a.proposed_tokens@ && b.open@ == a.open@
    &&& b.unread@ == a.unread@ && b.text_lost == a.text_lost
}

/// The first batched request that cannot make its steps. `None`: each can, and at least one runs.
/// `flies`: a record that was not read is in flight. The GPU keeps the tokens of the last submitted
/// record, so only a request slot with a batched request in that record takes its token there; any
/// other waits until the host has it.
fn first_no(
    takes: &[u32],
    lines: &RequestSlotTable<()>,
    active_requests: &[ActiveRequest],
    flights: &UnfinishedInvocations,
    flies: bool,
) -> (r: Option<SubmitRefusal>)
    requires
        lines.inv() && order_right(lines.order(), active_requests@.len()) && lines.request_slots()
            == active_requests@.len(),
        flights.inv() && flights.request_slots() >= active_requests@.len(),
    ensures
        r is None ==> takes@.len() == lines.order().len() && running(takes@, takes@.len() as int)
            > 0 && all_may(active_requests@, *lines, takes@, takes@.len() as int),
        r is None && !flies ==> last_tokens_known(
            active_requests@,
            *lines,
            takes@,
            takes@.len() as int,
        ),
        r matches Some(no) ==> !(no is Engine),
{
    let order = lines.request_slots_in_order();
    if takes.len() != order.len() {
        return Some(SubmitRefusal::Takes);
    }
    let mut p: usize = 0;
    let mut any = false;
    proof {
        lemma_running_next(takes@, 0);
    }
    while p < takes.len()
        invariant
            p <= takes@.len() == order@.len() && order_right(order@, active_requests@.len())
                && order@ == lines.order() && lines.inv() && lines.request_slots()
                == active_requests@.len(),
            flights.inv() && flights.request_slots() >= active_requests@.len(),
            any == (running(takes@, p as int) > 0) && running(takes@, p as int) >= 0,
            all_may(active_requests@, *lines, takes@, p as int) && (!flies ==> last_tokens_known(
                active_requests@,
                *lines,
                takes@,
                p as int,
            )),
        decreases takes@.len() - p,
    {
        let n = takes[p];
        proof {
            lemma_running_next(takes@, p as int);
        }
        if n > 0 {
            let s = &active_requests[order[p] as usize];
            proof {
                lines.lemma_order();
            }
            let r = lines.request_slot_entry(order[p]);
            let Some(end) = r.old.checked_add(n) else {
                return Some(SubmitRefusal::Row(p));
            };
            let can = if r.old < r.prompt {
                end <= r.prompt && (end < r.prompt || s.room > 0) && (r.old >= s.own_prompt_len
                    || end <= s.own_prompt_len)
            } else if !lines.step_form().words {
                // One round at a time, and only once the one before was judged.
                n == 1 && s.proposed_tokens.is_empty() && s.room > 0 && lines.made(order[p])
                    == r.got
            } else {
                let token_count = lines.token_count(order[p]);
                n as usize - 1 == s.proposed_tokens.len() && n <= u16::MAX as u32 && n <= s.room
                    && if s.last_token.is_some() {
                    r.old < token_count
                } else {
                    flies && flights.is_in_newest_record(order[p]) && n == 1 && token_count <= r.old
                        && end - token_count < r.left
                }
            };
            if !can || !s.open.is_empty() {
                return Some(SubmitRefusal::Row(p));
            }
            any = true;
        }
        p += 1;
    }
    if any {
        None
    } else {
        Some(SubmitRefusal::Takes)
    }
}

/// `running` counts from 0, and the batched request at place `p` adds one if it runs.
proof fn lemma_running_next(takes: Seq<u32>, p: int)
    ensures
        running(takes, 0) == 0,
        0 <= p ==> running(takes, p + 1) == running(takes, p) + if takes[p] > 0 {
            1int
        } else {
            0
        },
{
    reveal(running);
}

/// The batched requests before place `upto` are written in the request slots `b` as the request
/// slots `a` ask for them (`asks`).
pub(super) open spec fn all_asked(
    a: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    b: Seq<ActiveRequest>,
    upto: int,
) -> bool {
    forall|p: int|
        0 <= p < upto && #[trigger] takes[p] > 0 ==> {
            let s = lines.order()[p] as int;
            asks(a[s], lines.row(s), takes[p], running(takes, p), c, b[s].upcoming.row())
        }
}

/// The batched requests before place `upto` are written in the request slots `b` as the request
/// slots `a` ask for them. With `late`, the tokens that they wait for are left open.
pub(super) open spec fn all_written(
    late: bool,
    a: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    b: Seq<ActiveRequest>,
    upto: int,
) -> bool {
    forall|p: int|
        0 <= p < upto && #[trigger] takes[p] > 0 ==> {
            let s = lines.order()[p] as int;
            if late {
                asks_but_token(
                    a[s],
                    lines.row(s),
                    takes[p],
                    running(takes, p),
                    c,
                    b[s].upcoming.row(),
                )
            } else {
                asks(a[s], lines.row(s), takes[p], running(takes, p), c, b[s].upcoming.row())
            }
        }
}

/// The step count of each batched request that is to run fits in 32 bits.
pub(super) open spec fn all_count(lines: RequestSlotTable<()>, takes: Seq<u32>, upto: int) -> bool {
    forall|p: int|
        0 <= p < upto && #[trigger] takes[p] > 0 ==> lines.row(lines.order()[p] as int).old
            + takes[p] <= u32::MAX
}

/// Each request slot of `b`, with the table `bl`, stands where it stood in `a`, with the table
/// `al`, but for the token that it goes on from.
pub(super) open spec fn all_wait(
    a: Seq<ActiveRequest>,
    al: RequestSlotTable<()>,
    b: Seq<ActiveRequest>,
    bl: RequestSlotTable<()>,
) -> bool {
    forall|s: int|
        0 <= s < a.len() ==> waits_as_before(a[s], #[trigger] b[s]) && bl.row(s).old == al.row(
            s,
        ).old && bl.row(s).prompt == al.row(s).prompt && bl.form() == al.form()
}

/// The request slot `b` is `a`, but for the token that it goes on from.
pub(super) open spec fn waits_as_before(a: ActiveRequest, b: ActiveRequest) -> bool {
    b.who == a.who && b.root == a.root && b.own_prompt_len == a.own_prompt_len && b.step == a.step
        && b.input == a.input && b.proposed_tokens == a.proposed_tokens && b.upcoming == a.upcoming
}

/// The request slots while the batched requests of a record are written.
ghost struct ActiveRequestsWritten {
    /// Before the first batched request.
    was: Seq<ActiveRequest>,
    /// Before the one that is being written.
    a: Seq<ActiveRequest>,
    /// After it.
    now: Seq<ActiveRequest>,
}

/// Writes the batched request of request slot `s` in place. `r`: its numbers. `at`: its steps so
/// far, the tokens of its prompt, the steps that it is to make, and its batch index.
fn write_batched_request(
    s: &mut ActiveRequest,
    Ghost(r): Ghost<RequestSlotEntry>,
    at: (u32, u32, u32, u32),
    marks: &mut Vec<u32>,
    c: &StepEdges,
    late: bool,
)
    requires
        r.old == at.0 && r.prompt == at.1 && 0 < at.2 && at.0 + at.2 <= u32::MAX && c.page > 0,
    ensures
        same_active_request(*old(s), *final(s)),
        if late {
            asks_but_token(*old(s), r, at.2, at.3 as int, *c, final(s).upcoming.row())
        } else {
            asks(*old(s), r, at.2, at.3 as int, *c, final(s).upcoming.row())
        },
{
    let (old, prompt, n, batch_index) = at;
    let (root, asked, step, input) = (s.root, s.own_prompt_len, s.step, s.input);
    marks.clear();
    // The proposed tokens leave the active request while its batched request is written.
    let mut g: Vec<u32> = Vec::new();
    core::mem::swap(&mut s.proposed_tokens, &mut g);
    let said: &[u32] = if old < prompt {
        &[]
    } else {
        g.as_slice()
    };
    let take = if old < prompt {
        // The last step of a prompt that rounds follow is given out to nobody.
        if !c.form.apart {
            page_ends(old, n, c.page, marks);
        }
        if old < asked {
            InputSource::Input { root, lo: old, hi: old + n }
        } else {
            InputSource::Delivered { root, lo: old - asked, hi: old - asked + n }
        }
    } else {
        all_but_last(n, marks);
        if c.form.words {
            s.goes_on_from()
        } else {
            InputSource::Parent
        }
    };
    let gpu = !late && c.form.words && old >= prompt && s.last_token.is_none();
    let f = |e: (u64, EdgeStep)| -> (x: (u64, StepName))
        ensures
            x == (e.0, one_of((step, root, input), (at.0, at.1), e.1, gpu)),
        {
            let t = match e.1 {
                EdgeStep::Before => step,
                EdgeStep::Fed => if gpu {
                    step
                } else {
                    root
                },
                EdgeStep::Root => root,
                EdgeStep::Output => if at.0 <= at.1 {
                    root
                } else {
                    step
                },
                EdgeStep::Prompt => if at.0 < at.1 {
                    step
                } else {
                    input
                },
            };
            (e.0, t)
        };
    s.upcoming.set(batch_index, (c.edges.as_slice(), f), take, said, marks.as_slice());
    core::mem::swap(&mut s.proposed_tokens, &mut g);
}

/// The batched requests of the record, each written over the last one of its request slot. A
/// batched request that goes on from a token that the host has not read names the step that gives
/// it, or waits for it (`late`): then the host will have read it before the record goes.
#[allow(clippy::ptr_arg, reason = "the active requests are a Vec, whose view the statements speak of")]
fn write_batched_requests(
    takes: &[u32],
    lines: &RequestSlotTable<()>,
    active_requests: &mut Vec<ActiveRequest>,
    marks: &mut Vec<u32>,
    c: &StepEdges,
    late: bool,
)
    requires
        order_right(lines.order(), old(active_requests)@.len()) && takes@.len()
            == lines.order().len() && lines.request_slots() == old(active_requests)@.len() && c.page
            > 0,
        all_count(*lines, takes@, takes@.len() as int),
    ensures
        same_active_requests(old(active_requests)@, final(active_requests)@),
        all_written(
            late,
            old(active_requests)@,
            *lines,
            takes@,
            *c,
            final(active_requests)@,
            takes@.len() as int,
        ),
{
    let order = lines.request_slots_in_order();
    let ghost was = active_requests@;
    // `batch_index`: how many of the batched requests before `p` run something.
    let (mut p, mut batch_index): (usize, usize) = (0, 0);
    proof {
        lemma_running_next(takes@, 0);
    }
    while p < takes.len()
        invariant
            batch_index <= p <= takes@.len() == order@.len() && c.page > 0 && order_right(
                order@,
                was.len(),
            ) && batch_index == running(takes@, p as int),
            order@ == lines.order() && lines.request_slots() == was.len(),
            all_count(*lines, takes@, takes@.len() as int),
            same_active_requests(was, active_requests@),
            all_written(late, was, *lines, takes@, *c, active_requests@, p as int),
        decreases takes@.len() - p,
    {
        let n = takes[p];
        proof {
            lemma_running_next(takes@, p as int);
        }
        if n > 0 {
            let i = order[p] as usize;
            let ghost a = active_requests@;
            let line = lines.request_slot_entry(order[p]);
            write_batched_request(
                &mut active_requests[i],
                Ghost(lines.row(i as int)),
                (line.old, line.prompt, n, batch_index as u32),
                marks,
                c,
                late,
            );
            proof {
                lemma_batched_request_written(
                    late,
                    ActiveRequestsWritten { was, a, now: active_requests@ },
                    *lines,
                    takes@,
                    *c,
                    p as int,
                );
            }
            batch_index += 1;
        }
        p += 1;
    }
}

/// Marks each of `n` steps but the last one.
fn all_but_last(n: u32, marks: &mut Vec<u32>) {
    let mut j: u32 = 1;
    while j < n
        invariant
            1 <= j,
        decreases n - j,
    {
        marks.push(j - 1);
        j += 1;
    }
}

/// Lists which of the `n` steps from position `old` on are the last of a page of `page` cells. The
/// last step is left out, since its name is asked for anyway.
fn page_ends(old: u32, n: u32, page: u32, marks: &mut Vec<u32>)
    requires
        page > 0 && old + n <= u32::MAX,
{
    if n == 0 {
        return;
    }
    let mut j = page - 1 - old % page;
    while j < n - 1
        invariant
            page > 0 && n > 0,
        decreases
                (if j < n {
                    n - j
                } else {
                    0
                }),
    {
        marks.push(j);
        let Some(next) = j.checked_add(page) else {
            return;
        };
        j = next;
    }
}

/// The batched request takes in at most one token of an output, and few enough proposed tokens to
/// be counted in 16 bits.
spec fn few_tokens(x: NamedBatchedRequest) -> bool {
    x.proposed_tokens@.len() < u16::MAX && (x.take matches InputSource::Fed { lo, hi, .. } ==> lo
        == 0 && hi == 1)
}

/// The batched request at place `p` of the order goes on from a token, and neither from its prompt
/// nor from a round.
pub(super) open spec fn continues_from_token(lines: RequestSlotTable<()>, p: int) -> bool {
    lines.form().words && lines.row(lines.order()[p] as int).old >= lines.row(
        lines.order()[p] as int,
    ).prompt
}

/// For each batched request before place `upto` that runs something: whether it goes on from a
/// token.
spec fn fed_rows(lines: RequestSlotTable<()>, takes: Seq<u32>, upto: int) -> Seq<bool>
    decreases upto,
{
    if upto <= 0 {
        Seq::empty()
    } else if takes[upto - 1] > 0 {
        fed_rows(lines, takes, upto - 1).push(continues_from_token(lines, upto - 1))
    } else {
        fed_rows(lines, takes, upto - 1)
    }
}

/// Which of the batched requests go on from a token. `None`: one of them cannot be looked up before
/// the tokens are back.
#[allow(clippy::ptr_arg, reason = "the active requests are a Vec, whose view the statements speak of")]
fn find_token_fed_requests(
    takes: &[u32],
    lines: &RequestSlotTable<()>,
    active_requests: &Vec<ActiveRequest>,
) -> (r: Option<Vec<bool>>)
    requires
        lines.request_slots() == active_requests@.len() && order_right(
            lines.order(),
            active_requests@.len(),
        ),
    ensures
        r matches Some(fed) ==> takes@.len() == lines.order().len() && all_count(
            *lines,
            takes@,
            takes@.len() as int,
        ) && fed@ == fed_rows(*lines, takes@, takes@.len() as int),
{
    let order = lines.request_slots_in_order();
    if takes.len() != order.len() {
        return None;
    }
    let mut fed: Vec<bool> = Vec::with_capacity(takes.len());
    let mut p: usize = 0;
    while p < takes.len()
        invariant
            order_right(order@, active_requests@.len()) && order@ == lines.order()
                && lines.request_slots() == active_requests@.len() && p <= takes@.len()
                == order@.len(),
            all_count(*lines, takes@, p as int) && fed@ == fed_rows(*lines, takes@, p as int),
        decreases takes@.len() - p,
    {
        if takes[p] > 0 {
            let line = lines.request_slot_entry(order[p]);
            let s = &active_requests[order[p] as usize];
            if line.old.checked_add(takes[p]).is_none() || !s.open.is_empty()
                || !s.proposed_tokens.is_empty() {
                return None;
            }
            fed.push(lines.step_form().words && line.old >= line.prompt);
        }
        p += 1;
    }
    Some(fed)
}

/// Entry `k` of the page ends of a batched request whose request had `had` steps before it: there
/// the request has the steps up to the end of the `k`-th page after them.
spec fn ends_page(e: PageEnd, request_slot: u16, had: u32, page: u32, k: int) -> bool {
    let len = had - had as int % page as int + (k + 1) * page;
    e.request_slot == request_slot && e.len as int % page as int == 0 && (len <= u32::MAX ==> e.len
        == len)
}

/// **The page ends `b` are `a` and those of one batched request**, whose request had `had` steps
/// and made `n` more: `steps` are its marked new steps, each at the end of the next page, and then
/// the last, which has an entry only where it ends a page itself.
#[verifier::opaque]
spec fn ends_noted(
    a: Seq<PageEnd>,
    b: Seq<PageEnd>,
    steps: Seq<StepName>,
    request_slot: u16,
    had: u32,
    n: u32,
    page: u32,
) -> bool {
    let (marked, last) = (steps.len() - 1, (had + n) % page as int == 0);
    &&& a.is_prefix_of(b) && b.len() == a.len() + marked + if last {
        1int
    } else {
        0
    }
    &&& forall|k: int|
        0 <= k < marked ==> ends_page(#[trigger] b[a.len() + k], request_slot, had, page, k)
            && b[a.len() + k].step == steps[k]
    &&& last ==> b.last().request_slot == request_slot && b.last().len == had + n && b.last().step
        == steps.last()
}

/// Gives out the names of those of a batched request's new steps that end a page: `steps` are the
/// marked ones and then the last. Returns whether the last ends one too.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn note_ends(
    steps: &[StepName],
    request_slot: u16,
    had: u32,
    n: u32,
    page: u32,
    ends: &mut Vec<PageEnd>,
) -> (last: bool)
    requires
        page > 0 && steps@.len() > 0 && had + n <= u32::MAX,
    ensures
        ends_noted(old(ends)@, final(ends)@, steps@, request_slot, had, n, page),
        last == ((had + n) % page as int == 0),
{
    let ghost was = ends@;
    let ghost first = had - had as int % page as int;
    proof {
        vstd::arithmetic::div_mod::lemma_mod_decreases(had as nat, page as nat);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(had as int, page as int);
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(had as int / page as int, page as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(page as int, had as int / page as int);
        vstd::arithmetic::mul::lemma_mul_basics(page as int);
    }
    let mut len = had - had % page;
    let mut k: usize = 0;
    while k < steps.len() - 1
        invariant
            page > 0 && steps@.len() > 0 && k <= steps@.len() - 1,
            was.is_prefix_of(ends@) && ends@.len() == was.len() + k,
            len as int % page as int == 0 && (first + k * page <= u32::MAX ==> len == first + k
                * page),
            forall|j: int|
                0 <= j < k ==> ends_page(
                    #[trigger] ends@[was.len() + j],
                    request_slot,
                    had,
                    page,
                    j,
                ) && ends@[was.len() + j].step == steps@[j],
            first == had - had as int % page as int,
        decreases steps@.len() - k,
    {
        proof {
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                page as int,
                k as int,
                1,
            );
            vstd::arithmetic::mul::lemma_mul_basics(page as int);
            vstd::arithmetic::div_mod::lemma_mod_add_multiples_vanish(len as int, page as int);
        }
        len =
        match len.checked_add(page) {
            Some(x) => x,
            None => len,
        };
        ends.push(PageEnd { request_slot, len, step: steps[k] });
        k += 1;
    }
    let last = (had + n) % page == 0;
    if last {
        ends.push(PageEnd { request_slot, len: had + n, step: steps[steps.len() - 1] });
    }
    proof {
        reveal(ends_noted);
    }
    last
}

/// Makes the list hold these steps and no others, reusing its memory.
fn replace_steps(l: &mut Vec<StepName>, steps: &[StepName])
    ensures
        final(l)@ == steps@,
{
    l.clear();
    let mut i: usize = 0;
    while i < steps.len()
        invariant
            i <= steps@.len() && l@ == steps@.take(i as int),
        decreases steps@.len() - i,
    {
        l.push(steps[i]);
        i += 1;
        assert(l@ =~= steps@.take(i as int));
    }
    assert(l@ =~= steps@);
}

/// The page ends `b` are `a` and those of the batched request that `w` says ran for `x`: none where
/// it took in proposed tokens, made no step, or takes its token on the GPU. Opaque, since the
/// function that writes down all batched requests has no use for it.
#[verifier::opaque]
spec fn row_ends_noted(
    x: ActiveRequest,
    new: AddedSteps,
    w: LaunchedBatchedRequest,
    holds: bool,
    page: u32,
    a: Seq<PageEnd>,
    b: Seq<PageEnd>,
) -> bool {
    if holds || new.steps@.len() == 0 || x.text_lost {
        b == a
    } else {
        ends_noted(a, b, new.steps@, w.request_slot, w.old, w.steps, page)
    }
}

/// Writes down what a record that went leaves in one active request: the steps that `w` says ran,
/// which the engine named `new`. `how.0`: they took in proposed tokens. `how.1`: they end its
/// prompt, and its rounds follow that end (`ends_prompt`). `how.2`: the step takes its token on the
/// device, so the step before stays until the host has read that token.
fn note_one(
    x: &mut ActiveRequest,
    new: &AddedSteps,
    w: &LaunchedBatchedRequest,
    how: (bool, bool, bool),
    c: &StepEdges,
    gone: &mut Vec<StepName>,
    ends: &mut Vec<PageEnd>,
)
    requires
        old(x).open@.len() == 0 && w.old + w.steps <= u32::MAX && c.page > 0 && new.reads@.len()
            <= u16::MAX,
        // No round takes a token on the device.
        c.form.apart ==> !how.2,
    ensures
        moved(*old(x), *final(x), how.0, *new, how.1, c.form),
        c.form.apart ==> final(ends)@ == old(ends)@,
        !c.form.apart ==> row_ends_noted(
            *old(x),
            *new,
            *w,
            how.0,
            c.page,
            old(ends)@,
            final(ends)@,
        ),
        // It lets go the step that it went on from, if that was its own, and nothing else: never
        // the prompt's last step.
        if old(x).own && !how.0 && new.steps@.len() > 0 && !(how.2 && !old(x).text_lost) {
            final(gone)@ == old(gone)@.push(old(x).step)
        } else {
            final(gone)@ == old(gone)@
        },
{
    let (holds, last_of_prompt, on_device) = how;
    let (steps, gives) = (new.steps.as_slice(), new.reads.as_slice().len() as u32);
    if holds {
        replace_steps(&mut x.open, steps);
    } else if !steps.is_empty() {
        if on_device && !x.text_lost {
            x.unread.push(KeptStep { step: x.step, own: x.own });
        } else if x.own {
            gone.push(x.step);
        }
        let last = steps[steps.len() - 1];
        if c.form.apart {
            // The prompt's last step stays to the end, so no round lets it go, and no page end is
            // told of it.
            x.own = !last_of_prompt;
            if last_of_prompt {
                x.input = last;
                x.input_own = true;
            }
        } else {
            let ended = if x.text_lost {
                false
            } else {
                note_ends(steps, w.request_slot, w.old, w.steps, c.page, ends)
            };
            x.own = !ended;
        }
        x.step = last;
    }
    if !holds {
        x.last_token = None;
    }
    x.proposed_tokens.clear();
    x.room = x.room.saturating_sub(gives);
    proof {
        reveal(row_ends_noted);
    }
}

/// **Moves the entries of the request slots past the record**: each that ran is as many steps
/// further, but for one with proposed tokens.
fn note_steps(
    takes: &[u32],
    lines: &mut RequestSlotTable<()>,
    Ghost(active_requests): Ghost<Seq<ActiveRequest>>,
)
    requires
        old(lines).inv() && none_over(*old(lines)) && takes@.len() == old(lines).order().len()
            && order_right(old(lines).order(), old(lines).request_slots()),
        all_may(active_requests, *old(lines), takes@, takes@.len() as int),
    ensures
        still_right(*old(lines), *final(lines)) && lines_went(
            *old(lines),
            *final(lines),
            takes@,
            takes@.len() as int,
        ),
{
    let ghost was = *lines;
    let mut p: usize = 0;
    proof {
        was.lemma_order();
        reveal(lines_went);
        reveal(RequestSlotTable::but);
    }
    while p < takes.len()
        invariant
            p <= takes@.len() == was.order().len() && order_right(was.order(), was.request_slots()),
            lines.inv() && was.inv() && none_over(was) && all_may(
                active_requests,
                was,
                takes@,
                takes@.len() as int,
            ),
            forall|p: int|
                0 <= p < was.order().len() ==> was.row((#[trigger] was.order()[p]) as int).live,
            lines_went(was, *lines, takes@, p as int),
        decreases takes@.len() - p,
    {
        let n = takes[p];
        proof {
            lemma_runs_directly_after(was.order(), takes@, p as int);
        }
        let ghost a = *lines;
        if n > 0 {
            proof {
                reveal(lines_went);
                reveal(RequestSlotTable::but);
                lemma_not_yet(was.order(), takes@, p as int);
            }
            let s = lines.request_slots_in_order()[p];
            let r = lines.request_slot_entry(s);
            if !(n > 1 && r.old >= r.prompt) {
                proof {
                    was.lemma_live(s as int);
                    reveal(slot_entry_right);
                }
                let _full = if r.old >= r.prompt && !lines.step_form().words {
                    lines.went_round(s)
                } else if r.old >= r.prompt && lines.token_count(s) <= r.old {
                    lines.went_ahead(s)
                } else {
                    lines.note_launched_steps(s, n)
                };
            }
        }
        proof {
            lemma_stepped(was, a, *lines, takes@, p as int);
        }
        p += 1;
    }
    proof {
        lemma_still_right(was, *lines, takes@);
    }
}

/// What the batched request at place `q` of the order left: its entry, and its request slot.
#[verifier::opaque]
spec fn went_one(
    a: Seq<ActiveRequest>,
    b: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
    requests: Seq<LaunchedBatchedRequest>,
    q: int,
) -> bool {
    let (i, s) = (running(takes, q), lines.order()[q] as int);
    let (n, w) = (x.steps@[i], requests[i]);
    &&& 0 <= i < requests.len()
    &&& w.request_slot == s && w.batch_index == i && w.old == lines.row(s).old && w.steps
        == takes[q] && w.gives == n.reads@.len()
    &&& moved(
        a[s],
        b[s],
        has_proposed_tokens(lines.row(s), takes[q]),
        n,
        ends_prompt(lines.row(s), takes[q], lines.form()),
        lines.form(),
    )
}

/// **Writes down the record `x` that went**: its entries, the step that each request slot goes on
/// from, where the request slots stand, and the record among those in flight. `of`: its plan, the
/// steps of each batched request, and what the graph and the pages are.
fn note_record(
    of: (u32, &[u32], &StepEdges),
    lines: &mut RequestSlotTable<()>,
    active_requests: &mut Vec<ActiveRequest>,
    x: &SentInvocation,
    flights: &mut UnfinishedInvocations,
    room: &mut GoRoom,
    Ghost(before): Ghost<Seq<ActiveRequest>>,
)
    requires
        old(lines).inv() && none_over(*old(lines)) && old(lines).request_slots() == old(
            active_requests,
        )@.len() && order_right(old(lines).order(), old(active_requests)@.len()) && of.1@.len()
            == old(lines).order().len(),
        same_active_requests(before, old(active_requests)@) && old(room).requests@.len() == 0
            && of.2.page > 0 && of.2.form == old(lines).form(),
        all_may(before, *old(lines), of.1@, of.1@.len() as int),
        x.steps@.len() == running(of.1@, of.1@.len() as int),
        forall|i: int|
            0 <= i < x.steps@.len() ==> (#[trigger] x.steps@[i]).reads@.len() <= u16::MAX,
        old(flights).inv() && old(flights).request_slots() >= old(active_requests)@.len() && old(
            flights,
        ).records_in_flight() < old(flights).depth() && old(flights).next() < u64::MAX,
    ensures
        still_right(*old(lines), *final(lines)) && final(room).requests@.len() == 0
            && final(active_requests)@.len() == old(active_requests)@.len(),
        active_requests_advanced(before, final(active_requests)@, *old(lines), of.1@, *x)
            && lines_went(*old(lines), *final(lines), of.1@, of.1@.len() as int),
        final(flights).inv() && final(flights).request_slots() == old(flights).request_slots()
            && final(flights).depth() == old(flights).depth(),
        of.2.form.apart ==> final(room).ends@.len() == 0,
        ({
            let n = old(flights).records_in_flight() as int;
            &&& final(flights).records_in_flight() == n + 1 && forall|k: int|
                0 <= k < n ==> #[trigger] final(flights).flight(k) == old(flights).flight(k)
            &&& final(flights).flight(n).record == x.invocation.0 && final(flights).flight(n).plan
                == of.0
            &&& went_of(*old(lines), of.1@, *x, final(flights).flight(n).requests@)
            &&& final(flights).oldest() == old(flights).oldest()
                && distinct_request_slots_in_batch_order(
                final(flights).flight(n).requests@,
                old(active_requests)@.len(),
            )
            &&& forall|s: int|
                0 <= s < old(flights).request_slots() && !in_order(old(lines).order(), s)
                    ==> #[trigger] final(flights).last(s) == old(flights).last(s)
        }),
{
    let (plan, takes, c) = of;
    note_batched_requests(takes, &*lines, active_requests, x, room, c, Ghost(before));
    note_steps(takes, lines, Ghost(before));
    let ghost them = room.requests@;
    assert(distinct_request_slots_in_batch_order(them, flights.request_slots())) by {
        reveal(distinct_request_slots_in_batch_order);
    }
    flights.push_launched_record(x.invocation.0, plan, &mut room.requests);
    proof {
        lemma_batched_requests_in_order(them, old(lines).order());
    }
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
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **Sends a record** on plan `of.0`: it runs `of.1[p]` steps of the request whose request slot
    /// stands at place `p` of the order, and 0 means that the request sits out. Returns the
    /// record's number once it went.
    #[allow(clippy::type_complexity, reason = "for the proof: the session and the rows when they were looked up")]
    pub(super) fn go(
        self,
        of: (u32, &[u32], &StepEdges),
        lines: &mut RequestSlotTable<()>,
        active_requests: &mut Vec<ActiveRequest>,
        flights: &mut UnfinishedInvocations,
        room: &mut GoRoom,
        ahead: (
            Option<Early<L>>,
            Ghost<(ExecutionState<'a, P, L, R, F, B, K, W>, Seq<NamedBatchedRequest>)>,
        ),
    ) -> (o: (Self, Result<InvocationId, SubmitRefusal>))
        requires
            ahead.0 matches Some(e) ==> ahead.1@.0.holds() && ahead.1@.0.early_right(
                ahead.1@.1,
                old(room).on@,
                e,
            ) && waited(ahead.1@.0, self.execution_state()) && no_request_slot_twice(old(room).on@)
                && batched_requests_stand(
                old(active_requests)@,
                *old(lines),
                of.1@,
                *of.2,
                ahead.1@.1,
                e.fed@,
            ) && on_stand(old(lines).order(), of.1@, old(room).on@),
            old(lines).inv() && none_over(*old(lines)) && old(lines).request_slots() == old(
                active_requests,
            )@.len() && order_right(old(lines).order(), old(active_requests)@.len()),
            old(flights).inv() && old(flights).request_slots() >= old(active_requests)@.len(),
            old(room).requests@.len() == 0 && of.2.page > 0 && of.2.form == old(lines).form(),
            // Batched requests that were looked up wait for the host's tokens.
            ahead.0 is Some ==> !old(room).flies,
        ensures
            still_right(*old(lines), *final(lines)),
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().grew(&self.execution_state()) && o.0.execution_state().submitted()
                == self.execution_state().submitted(),
            o.0.execution_state().history() == self.execution_state().history(),
            final(flights).inv() && final(flights).request_slots() == old(flights).request_slots()
                && final(flights).depth() == old(flights).depth() && final(room).requests@.len()
                == 0,
            of.2.form.apart && !of.2.form.words && names_prompt(of.2.edges@) && ledger(
                old(active_requests)@,
                *old(lines),
            ) && old(room).ends@.len() == 0 ==> ledger(final(active_requests)@, *final(lines))
                && final(room).ends@.len() == 0,
            match o.1 {
                Ok(record) => exists|
                    mid: ExecutionState<'a, P, L, R, F, B, K, W>,
                    asked: Seq<NamedBatchedRequest>,
                    x: SentInvocation,
                | #[trigger]
                    mid.submit_plan_right(&self.execution_state(), of.0, asked, Ok(x))
                        && steps_let_go(mid, o.0.execution_state()) && record == x.invocation
                        && asked_of(old(active_requests)@, *old(lines), of.1@, *of.2, asked) && {
                        let n = old(flights).records_in_flight() as int;
                        &&& final(flights).records_in_flight() == n + 1 && forall|k: int|
                            0 <= k < n ==> #[trigger] final(flights).flight(k) == old(
                                flights,
                            ).flight(k)
                        &&& final(flights).flight(n).record == record.0 && final(flights).flight(
                            n,
                        ).plan
                            == of.0
                        // Nothing else in flight speaks of another request slot than before.
                        &&& final(flights).oldest() == old(flights).oldest()
                            && distinct_request_slots_in_batch_order(
                            final(flights).flight(n).requests@,
                            old(active_requests)@.len(),
                        )
                        &&& forall|s: int|
                            0 <= s < old(flights).request_slots() && !in_order(
                                old(lines).order(),
                                s,
                            ) ==> #[trigger] final(flights).last(s) == old(flights).last(s)
                        &&& final(active_requests)@.len() == old(active_requests)@.len()
                    },
                Err(no) => {
                    &&& same_active_requests(old(active_requests)@, final(active_requests)@)
                        && *final(flights) == *old(flights) && *final(lines) == *old(lines)
                    &&& match no {
                        SubmitRefusal::Engine(e) => exists|asked: Seq<NamedBatchedRequest>|
                         #[trigger]
                            o.0.execution_state().submit_plan_right(
                                &self.execution_state(),
                                of.0,
                                asked,
                                Err(e),
                            ) && asked_of(old(active_requests)@, *old(lines), of.1@, *of.2, asked),
                        _ => nothing_new(self.execution_state(), o.0.execution_state()) && (
                        ahead.0 is None ==> o.0.execution_state() == self.execution_state()),
                    }
                },
            },
    {
        let (plan, takes, c) = of;
        let (early, look) = ahead;
        let ghost look = look@;
        proof {
            use_type_invariant(&self);
            lemma_grew_same(self.execution_state());
            look.0.lemma_early_block_on_side(self.execution_state(), look.1, room.on@, early);
            assert(still_right(*lines, *lines)) by {
                reveal(still_right);
            }
        }
        if flights.is_full() {
            proof {
                reveal(nothing_new);
            }
            return (self.gives_back(early), Err(SubmitRefusal::Full));
        }
        if let Some(no) = first_no(
            takes,
            &*lines,
            active_requests.as_slice(),
            &*flights,
            room.flies,
        ) {
            proof {
                reveal(nothing_new);
            }
            return (self.gives_back(early), Err(no));
        }
        let ghost before = active_requests@;
        let ghost on0 = room.on@;
        rows_there(takes, &*lines, active_requests, &mut room.marks, c, &early, Ghost(look.1));
        let lent = lent_batched_requests(takes, &*lines, &*active_requests, &mut room.on);
        let ghost asked = asked(lent@);
        proof {
            lemma_lent_asked(
                (self.execution_state(), look.0, look.1),
                (before, active_requests@),
                *lines,
                takes@,
                *c,
                (lent@, on0, room.on@),
                early,
            );
        }
        let ghost was = self.execution_state();
        let (owner, r) = self.submit_at(plan, lent.as_slice(), room.on.as_slice(), early);
        match r {
            Err(e) => {
                proof {
                    reveal(ExecutionState::submit_plan_right);
                    if ledger(before, *lines) {
                        lemma_ledger_same(before, active_requests@, *lines);
                    }
                }
                (owner, Err(SubmitRefusal::Engine(e)))
            },
            Ok(x) => {
                let record = x.invocation;
                assert(owner.execution_state().submit_plan_right(&was, plan, asked, Ok(x)));
                (
                    owner.went(
                        (plan, takes, c),
                        lines,
                        active_requests,
                        (x, Ghost((was, before, asked))),
                        flights,
                        room,
                    ),
                    Ok(record),
                )
            },
        }
    }

    /// **Writes and looks up, while the devices work, the batched requests that the request slots
    /// will ask for once their tokens are back.** `None`: something of it is refused, or a batched
    /// request has steps that wait for a verdict; then `go` does all of it. The batched requests as
    /// they were looked up are returned for the proof. Where the plan `plan` takes its tokens late,
    /// the record itself is prepared too.
    pub(super) fn look_rows(
        self,
        plan: u32,
        takes: &[u32],
        lines: &RequestSlotTable<()>,
        active_requests: &mut Vec<ActiveRequest>,
        room: &mut GoRoom,
        c: &StepEdges,
    ) -> (o: (Self, Option<Early<L>>, Ghost<Seq<NamedBatchedRequest>>))
        requires
            lines.inv() && lines.request_slots() == old(active_requests)@.len() && order_right(
                lines.order(),
                old(active_requests)@.len(),
            ) && c.page > 0 && c.form == lines.form(),
        ensures
            same_active_requests(old(active_requests)@, final(active_requests)@)
                && final(room).requests == old(room).requests && final(room).ends == old(room).ends,
            o.0.gate() == self.gate() && o.0.execution_state().only_lent(self.execution_state()),
            o.1 matches Some(e) ==> o.0.execution_state().early_right(o.2@, final(room).on@, e)
                && no_request_slot_twice(final(room).on@) && batched_requests_stand(
                final(active_requests)@,
                *lines,
                takes@,
                *c,
                o.2@,
                e.fed@,
            ) && on_stand(lines.order(), takes@, final(room).on@),
    {
        proof {
            use_type_invariant(&self);
            self.execution_state().lemma_lent_none();
        }
        let Some(fed) = find_token_fed_requests(takes, lines, &*active_requests) else {
            return (self, None, Ghost(Seq::empty()));
        };
        let ghost feeds = fed@;
        let ghost before = active_requests@;
        write_batched_requests(takes, lines, active_requests, &mut room.marks, c, true);
        let lent = lent_batched_requests(takes, lines, &*active_requests, &mut room.on);
        let ghost asked = asked(lent@);
        let (owner, early) = self.looks(plan, lent.as_slice(), fed, room.on.as_slice());
        proof {
            lemma_batched_requests_looked(
                before,
                *lines,
                takes@,
                *c,
                active_requests@,
                asked,
                feeds,
            );
        }
        (owner, early, Ghost(asked))
    }

    /// Looks up the batched requests `lent`, whose request slots are `on`, and prepares the record
    /// of plan `plan` where it can. `fed`: which of them wait for a token.
    fn looks(self, plan: u32, lent: &[&NamedBatchedRequest], fed: Vec<bool>, on: &[u16]) -> (o: (
        Self,
        Option<Early<L>>,
    ))
        requires
            no_request_slot_twice(on@),
        ensures
            o.0.gate() == self.gate() && o.0.execution_state().only_lent(self.execution_state()),
            o.1 matches Some(e) ==> o.0.execution_state().early_right(asked(lent@), on@, e)
                && e.fed@ == fed@,
    {
        let ghost was = self.execution_state();
        let (mut state, gate) = self.apart();
        let early = state.look_early(Some(plan), lent, fed, on);
        proof {
            lemma_lent_submitted(was, *state);
        }
        (CheckedExecution::again(state, gate, Ghost(was)), early)
    }

    /// Drops a record that was prepared ahead and is not submitted: its plan gets its block back.
    pub(super) fn gives_back(self, early: Option<Early<L>>) -> (o: Self)
        requires
            self.execution_state().half_block_on_side(early),
        ensures
            o.gate() == self.gate() && nothing_new(self.execution_state(), o.execution_state()),
            early is None ==> o.execution_state() == self.execution_state(),
    {
        let ghost was = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_nothing_new(was);
        }
        match early {
            Some(Early { half: Some((_, half)), .. }) => {
                let (mut state, gate) = self.apart();
                proof {
                    state.lemma_path_stands();
                }
                state.discard_opened_record(half);
                proof {
                    state.lemma_lent(was);
                    lemma_lent_submitted(was, *state);
                    reveal(nothing_new);
                }
                CheckedExecution::again(state, gate, Ghost(was))
            },
            _ => self,
        }
    }

    /// Releases the steps `gone`. A name that is no live step any more is skipped.
    pub(super) fn lets_go(self, gone: &[StepName]) -> (o: Self)
        ensures
            steps_let_go(self.execution_state(), o.execution_state()),
            o.gate() == self.gate(),
    {
        let ghost a = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_grew_same(a);
        }
        let mut owner = self;
        let mut i: usize = 0;
        while i < gone.len()
            invariant
                i <= gone@.len(),
                owner.execution_state().holds() && owner.execution_state().grew(&a)
                    && owner.execution_state().same_clients(&a)
                    && owner.execution_state().in_flight() == a.in_flight()
                    && owner.execution_state().running() == a.running(),
                owner.gate() == self.gate(),
            decreases gone@.len() - i,
        {
            let ghost before = owner.execution_state();
            let (next, _r) = owner.drop_step(gone[i]);
            owner = next;
            proof {
                reveal(ExecutionState::drop_step_right);
                lemma_grew_trans(a, before, owner.execution_state());
                owner.execution_state().lemma_clients_kept(&before);
                assert(owner.execution_state().same_clients(&a)) by {
                    assert forall|q: ReqId| #[trigger]
                        owner.execution_state().live(q) == a.live(q) by {
                        assert(before.live(q) == a.live(q));
                    }
                }
            }
            i += 1;
        }
        proof {
            reveal(steps_let_go);
        }
        owner
    }
}

} // verus!
pub use refusals::{SubmitRefusal, BatchRefusal};

/// Why a record was not submitted.
mod refusals {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_runtime_execution::session::control::CallErr;
    use vstd::prelude::*;

    verus! {

/// Why no record was submitted. Nothing changed except the lists that the batched requests are
/// written in.
pub enum SubmitRefusal {
    /// As many records are in flight as are allowed.
    Full,
    /// There is not one entry for each batched request, or none runs anything.
    Takes,
    /// This batched request cannot make that many steps: it has too few tokens, its last token is
    /// not here, or its client has no room.
    Row(usize),
    /// The engine's own answer.
    Engine(CallErr),
}

/// Why a batch was not submitted.
pub enum BatchRefusal {
    /// The request slots are gone: a call before this one panicked.
    Gone,
    /// The record was not submitted.
    Row(SubmitRefusal),
}

} // verus!
}

#[cfg(test)]
mod delivered_tokens_tests;
