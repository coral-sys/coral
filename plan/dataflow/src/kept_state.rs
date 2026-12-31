//! **A recurrent state, by the words of a record** (`state_kept`): the plans keep it as any value
//! in a unit of its own (`kept_unit_kind`), and they say it with three words a batched request.
//! `from` names the unit with the state before, `to` the unit for the state after, and `has`
//! whether there is a state before. The store gives the three; one table of each serves every state
//! of the model.
//!
//! A plan leaves the state after a batched request's last step, or the state after each of its
//! steps (`StateWords::keeps` above 1): then `to` has a word for each step, and an exit fact speaks
//! of each.
//!
//! Or it leaves two (`StateWords::cut`): the state in front of the token row that a table of its
//! own names, where that lies after the batched request's first, and the one after its last step.
//! Then `to` has a part for each, the first ones' words in front.
#[cfg(verus_keep_ghost)]
use crate::kept_cells_page::number;
use crate::kept_unit::UnitFact;
use crate::kept_unit_kind::{RowUnit, UnitFacts, UnitWrites};
#[cfg(verus_keep_ghost)]
use crate::kept_unit_kind::unit_kept;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_units::paged_read::TableAt;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The plans' words are the tables'
/// **Where a plan with a store of states has its words**: `from` and `has` have one a batched
/// request, `to` has `keeps`, row after row. The host's inbox has them from the record's start, the
/// copy on the GPU from the upload on. So the entry facts read the inbox, and the kernels and the
/// exit facts the copy. A plan that has states on several GPUs has a copy on each (`StateCopy`).
#[derive(Clone, Copy)]
pub struct StateWords {
    /// The unit of the state before, in the inbox.
    pub from: TableAt,
    /// The unit for the state after; where a batched request leaves several, its first word of
    /// `keeps`, one after the other.
    pub to: TableAt,
    /// 1 where there is a state before, else 0.
    pub has: TableAt,
    /// The same three in the GPU's copy.
    pub copy: (TableAt, TableAt, TableAt),
    /// The kind of the words that name units.
    pub kind: WordKindData,
    /// The kind of `has`.
    pub has_kind: WordKindData,
    /// The batched requests that the tables have room for.
    pub rows: u32,
    /// The event that uploads the copy: its unit, and its place there.
    pub upload: (u32, u32),
    /// The parameter that counts the batched requests.
    pub live: u64,
    /// How many states a batched request leaves: 1, the one after its last step, or one after each
    /// of at most so many steps.
    pub keeps: u32,
    /// The plan takes pieces of prompts beside rows with proposed tokens: a batched request with
    /// more than `keeps` steps, or with none before it, leaves the state after its last step alone,
    /// in the last of its places.
    pub pieces: bool,
    /// The last unit that the plan's facts speak of.
    pub last: i64,
    /// The first token row of each batched request, and after the last one the number of token
    /// rows, in the inbox. `None`: each batched request runs one step.
    pub starts: RowStarts,
    /// For each batched request and one entry after it, as the row starts have the next row's
    /// first: the token row in front of which it leaves a state on the way, in the inbox. `None`:
    /// it leaves none there. Then `keeps` is 2, and `to` has the words of the states on the way in
    /// front, a part as long as the batched requests that it has room for, and after them those of
    /// the last ones.
    pub cut: RowStarts,
}

/// Word `step * r + next` of table `t`, for batched request `r`.
// verus-lint: allow(no-new-open-spec): one word, which a kind's check compares whole
pub open spec fn step_word(t: TableAt, kind: WordKindData, step: int, next: int) -> Word {
    Word {
        buffer: BufferId(t.buf as nat),
        index: Linear {
            constant: t.at + next,
            terms: seq![(step, Var::Dim(DimId(0)))],
            stride_terms: seq![],
        },
        kind: kind.den(),
    }
}

/// Word `next + r` of table `t`, for batched request `r`.
// verus-lint: allow(no-new-open-spec): one word, which a kind's check compares whole
pub open spec fn row_word(t: TableAt, kind: WordKindData, next: int) -> Word {
    step_word(t, kind, 1, next)
}

/// A number, as a term with words.
// verus-lint: allow(no-new-open-spec): one constant term
pub open spec fn plain(c: int) -> Affine {
    Affine { linear: number(c), words: seq![] }
}

/// The batched request, as a term.
// verus-lint: allow(no-new-open-spec): one coordinate
pub open spec fn row_term() -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(0)))],
            stride_terms: seq![],
        },
        words: seq![],
    }
}

/// A table of row starts: its place and the kind of its words. `None`: each batched request runs
/// one step.
pub type RowStarts = Option<(TableAt, WordKindData)>;

/// The row starts in the GPU's copy, at the inbox's place there: the block goes up whole.
// verus-lint: allow(no-new-open-spec): one place, in another buffer
pub open spec fn sent_starts(t: StateWords) -> RowStarts {
    match t.starts {
        Some(s) => Some((TableAt { buf: t.copy.1.buf, at: s.0.at }, s.1)),
        None => None,
    }
}

/// The table of the states on the way in the GPU's copy, as `sent_starts`.
// verus-lint: allow(no-new-open-spec): one place, in another buffer
pub open spec fn sent_cut(t: StateWords) -> RowStarts {
    match t.cut {
        Some(s) => Some((TableAt { buf: t.copy.1.buf, at: s.0.at }, s.1)),
        None => None,
    }
}

/// The first token row of the batched request.
// verus-lint: allow(no-new-open-spec): one term, which a kind's check compares whole
pub open spec fn first_token(starts: RowStarts) -> Affine {
    match starts {
        Some(s) => Affine { linear: number(0), words: seq![(1int, row_word(s.0, s.1, 0))] },
        None => row_term(),
    }
}

/// The last one: the one before the next row's first.
// verus-lint: allow(no-new-open-spec): one term, which a kind's check compares whole
pub open spec fn last_token(starts: RowStarts) -> Affine {
    match starts {
        Some(s) => Affine { linear: number(-1), words: seq![(1int, row_word(s.0, s.1, 1))] },
        None => row_term(),
    }
}

/// Step `j` of the batched request, by its token row.
// verus-lint: allow(no-new-open-spec): one term, which a kind's check compares whole
pub open spec fn step_token(starts: RowStarts, j: int) -> Affine {
    Affine {
        linear: Linear {
            constant: first_token(starts).linear.constant + j,
            ..first_token(starts).linear
        },
        words: first_token(starts).words,
    }
}

/// The batched request runs its step `j`: `starts[r + 1] - starts[r] - j - 1` is at least 0.
/// Without a table of row starts each batched request runs one step.
// verus-lint: allow(no-new-open-spec): one guard
pub open spec fn runs_step(starts: RowStarts, j: int) -> Affine {
    match starts {
        Some(s) => Affine {
            linear: number(-j - 1),
            words: seq![(1int, row_word(s.0, s.1, 1)), (-1int, row_word(s.0, s.1, 0))],
        },
        None => plain(-j),
    }
}

/// The batched request leaves a state on the way: `cut[r + 1] - starts[r] - 1` is at least 0.
// verus-lint: allow(no-new-open-spec): one guard
pub open spec fn mid_prompt_state_guard(cut: RowStarts, starts: RowStarts) -> Affine {
    match (cut, starts) {
        (Some(c), Some(s)) => Affine {
            linear: number(-1),
            words: seq![(1int, row_word(c.0, c.1, 1)), (-1int, row_word(s.0, s.1, 0))],
        },
        _ => plain(-1),
    }
}

/// Its word names a unit for that state: `to[r] - 1` is at least 0. The word is 0 where the row
/// leaves none.
// verus-lint: allow(no-new-open-spec): one guard
pub open spec fn names_unit(t: StateWords) -> Affine {
    Affine { linear: number(-1), words: seq![(1int, state_after_word(t, 0))] }
}

/// `has` is at least 1.
// verus-lint: allow(no-new-open-spec): one guard
pub open spec fn has_guard(t: StateWords) -> Affine {
    Affine { linear: number(-1), words: seq![(1int, row_word(t.has, t.has_kind, 0))] }
}

/// The word that names a batched request's state before.
// verus-lint: allow(no-new-open-spec): one word
pub open spec fn state_before_word(t: StateWords) -> Word {
    row_word(t.from, t.kind, 0)
}

/// The word in the GPU's copy that names the unit of its state `j` after.
// verus-lint: allow(no-new-open-spec): one word
pub open spec fn state_after_word(t: StateWords, j: int) -> Word {
    if t.cut is Some {
        row_word(t.copy.1, t.kind, j * t.rows)
    } else {
        step_word(t.copy.1, t.kind, t.keeps as int, j)
    }
}

/// The unit of the state before is one of the store's: at least 0, and at most the last. An entry
/// fact may say it beside `has`, since it has the text of a kernel's port.
// verus-lint: allow(no-new-open-spec): two guards
pub open spec fn unit_guards(t: StateWords) -> Seq<Affine> {
    seq![
        Affine { linear: number(0), words: seq![(1int, state_before_word(t))] },
        Affine { linear: number(t.last as int), words: seq![(-1int, state_before_word(t))] },
    ]
}

/// **The entry fact reads the state before**: of each batched request that has one, in the unit
/// that `from` names, under the name `(-3, its first token row)`.
#[verifier::opaque]
pub open spec fn reads_by_tables(f: UnitFact, t: StateWords) -> bool {
    f.a matches MemAssert::Stores { view, target } && {
        &&& f.reqs == ParamId(t.live as nat) && f.unit == state_before_word(t)
        &&& view.guards == seq![has_guard(t)] || view.guards == seq![has_guard(t)] + unit_guards(t)
        &&& target.group == plain(-3) && target.index == first_token(t.starts)
    }
}

/// The word `has` in the GPU's copy.
// verus-lint: allow(no-new-open-spec): one word
pub open spec fn copied_has_word(t: StateWords) -> Word {
    row_word(t.copy.2, t.has_kind, 0)
}

/// The batched request runs at most `keeps` steps, and one before them has left a state:
/// `starts[r] + keeps * has[r] - starts[r + 1]` is at least 0.
// verus-lint: allow(no-new-open-spec): one guard
pub open spec fn runs_few(t: StateWords) -> Affine {
    match sent_starts(t) {
        Some(s) => Affine {
            linear: number(0),
            words: seq![
                (1int, row_word(s.0, s.1, 0)),
                (t.keeps as int, copied_has_word(t)),
                (-1int, row_word(s.0, s.1, 1)),
            ],
        },
        None => plain(-1),
    }
}

/// It runs at least `keeps` steps, or none before them has left a state:
/// `starts[r + 1] - starts[r] - (keeps - 1) * has[r] - 1` is at least 0.
// verus-lint: allow(no-new-open-spec): one guard
pub open spec fn runs_many(t: StateWords) -> Affine {
    match sent_starts(t) {
        Some(s) => Affine {
            linear: number(-1),
            words: seq![
                (1int, row_word(s.0, s.1, 1)),
                (-1int, row_word(s.0, s.1, 0)),
                (1 - t.keeps, copied_has_word(t)),
            ],
        },
        None => plain(-1),
    }
}

/// Exit fact `j` speaks of the state after a batched request's last step, whichever that is.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn of_the_last(t: StateWords, j: int) -> bool {
    t.keeps == 1 || t.pieces && j == t.keeps - 1
}

/// The guards of exit fact `j` where a batched request leaves several states and none on the way.
// verus-lint: allow(no-new-open-spec): one guard, or two
pub open spec fn step_guards(t: StateWords, j: int) -> Seq<Affine> {
    if !t.pieces {
        seq![runs_step(sent_starts(t), j)]
    } else if j == t.keeps - 1 {
        seq![runs_many(t)]
    } else {
        seq![runs_step(sent_starts(t), j), runs_few(t)]
    }
}

/// Which batched requests exit fact `j` speaks of: each, where a batched request leaves one state,
/// else those that run a step `j`. Of a plan that takes pieces the last fact speaks of pieces and
/// of rows with `keeps` steps, and the others of the rows behind a state with at most so many.
// verus-lint: allow(no-new-open-spec): no guard, one or two
pub open spec fn left_guards(t: StateWords, j: int) -> Seq<Affine> {
    if t.cut is Some && j == 0 {
        seq![names_unit(t), mid_prompt_state_guard(sent_cut(t), sent_starts(t))]
    } else if t.cut is Some || t.keeps == 1 {
        Seq::empty()
    } else {
        step_guards(t, j)
    }
}

/// For which batched requests the kernels write by word `j`: those of which exit fact `j` speaks.
/// For the states on the way the word alone says it, since not each kernel's launch is given the
/// table of the cuts.
// verus-lint: allow(no-new-open-spec): no guard, or one
pub open spec fn write_guards(t: StateWords, j: int) -> Seq<Affine> {
    if t.cut is Some && j == 0 {
        seq![names_unit(t)]
    } else {
        left_guards(t, j)
    }
}

/// The token row by which it names the state: the batched request's last, or its step `j`, or the
/// one in front of the row that the table on the way names.
// verus-lint: allow(no-new-open-spec): one of three terms
pub open spec fn left_token(t: StateWords, j: int) -> Affine {
    if t.cut is Some {
        last_token(
            if j == 0 {
                sent_cut(t)
            } else {
                sent_starts(t)
            },
        )
    } else if of_the_last(t, j) {
        last_token(sent_starts(t))
    } else {
        step_token(sent_starts(t), j)
    }
}

/// **Exit fact `j` speaks of a state after**: in the unit that word `j` of `to` names. Where a
/// batched request leaves one state, of each batched request, under the name
/// `(-2, its last token row)`; where it leaves one after each step, of each batched request with a
/// step `j`, under the name `(-2, the token row of that step)`. With a state on the way that is
/// fact 0, and fact 1 is of the last ones.
#[verifier::opaque]
pub open spec fn leaves_by_tables(f: UnitFact, t: StateWords, j: int) -> bool {
    f.a matches MemAssert::Stores { view, target } && {
        &&& f.reqs == ParamId(t.live as nat) && f.unit == state_after_word(t, j)
        &&& view.guards == left_guards(t, j) && target.group == plain(-2) && target.index
            == left_token(t, j)
    }
}

/// The kernels write where the GPU's copy of `to` says, by its `keeps` words of a batched request:
/// by word `j` for the rows of which exit fact `j` speaks.
// verus-lint: allow(no-new-open-spec): three fields, which a kind's check compares whole
pub open spec fn writes_by_tables(t: StateWords) -> UnitWrites {
    UnitWrites {
        units: Seq::new(
            t.keeps as nat,
            |j: int| RowUnit { unit: state_after_word(t, j), guards: write_guards(t, j) },
        ),
        reqs: ParamId(t.live as nat),
        by: (t.upload.0 as int, t.upload.1 as int),
    }
}

/// The tables of each plan, with its first copy; `None`: it does not have the store.
pub type PlanTables = spec_fn(int) -> Option<StateWords>;

/// **A GPU's copy of the words**: the inbox's block in a buffer of that GPU, sent by an upload of
/// its own.
#[derive(Clone, Copy)]
pub struct StateCopy {
    /// The buffer.
    pub buf: u64,
    /// The event that uploads it: its unit, and its place there.
    pub upload: (u32, u32),
}

/// The copies of each plan, one for each GPU that has states.
pub type PlanCopies = spec_fn(int) -> Seq<StateCopy>;

/// The plan's words by copy `c`: each table stands there where the inbox has it.
// verus-lint: allow(no-new-open-spec): the same tables in another buffer
pub open spec fn by_copy(t: StateWords, c: StateCopy) -> StateWords {
    StateWords {
        copy: (
            TableAt { buf: c.buf, at: t.copy.0.at },
            TableAt { buf: c.buf, at: t.copy.1.at },
            TableAt { buf: c.buf, at: t.copy.2.at },
        ),
        upload: c.upload,
        ..t
    }
}

/// The exit facts and the kernels of plan `p` go by the words `t`.
#[verifier::opaque]
pub open spec fn plan_by_copy(f: UnitFacts, p: int, t: StateWords) -> bool {
    exits_by_tables((f.exits)(p), Some(t)) && f.writes[p] == Some(writes_by_tables(t))
}

/// `es` are the exit facts that the tables ask for: one for each state that a batched request
/// leaves, in the order of its words. `None`: the plan does not have the store, and no such fact.
#[verifier::opaque]
pub open spec fn exits_by_tables(es: Seq<UnitFact>, t: Option<StateWords>) -> bool {
    match t {
        Some(t) => {
            &&& 0 < t.keeps && es.len() == t.keeps && (t.cut is Some ==> t.keeps == 2
                && t.starts is Some)
            &&& forall|j: int| 0 <= j < es.len() ==> leaves_by_tables(#[trigger] es[j], t, j)
        },
        None => es.len() == 0,
    }
}

/// Plan `p`'s part: with the store it has the exit facts and the kernels by its tables, all of them
/// by ONE of its copies and after that copy's own upload; without it neither.
#[verifier::opaque]
pub open spec fn plan_by_tables(f: UnitFacts, p: int, ts: PlanTables, cs: PlanCopies) -> bool {
    match ts(p) {
        Some(t) => exists|c: int|
            0 <= c < cs(p).len() && plan_by_copy(f, p, by_copy(t, #[trigger] cs(p)[c])),
        None => (f.exits)(p).len() == 0 && f.writes[p] is None,
    }
}

/// **The plans keep the state that entry fact `a` of plan `q` reads, and say it by the store's
/// tables.**
#[verifier::opaque]
pub open spec fn state_kept(
    d: DeploymentData,
    q: int,
    a: AssertData,
    f: UnitFacts,
    ts: PlanTables,
    cs: PlanCopies,
) -> bool {
    &&& unit_kept(d, q, a, f) && ts(q) is Some && reads_by_tables(f.entry, ts(q)->Some_0)
    &&& forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] plan_by_tables(f, p, ts, cs)
}

} // verus!
