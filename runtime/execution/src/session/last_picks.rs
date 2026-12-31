//! **Whose output each entry of the kept outputs holds** ([`LastPicks`]). A record that gives
//! outputs leaves them in a buffer on the GPU (`last_picks`), and a batched request of a later
//! record may take one of them in there. The buffer has no names in it, so the session keeps the
//! list: entry `i` is the output of the `i`-th batched request that emits in the last record that
//! wrote the buffer.
//!
//! [`LastPicks::wrote`] is called for every submitted record whose plan writes the buffer
//! (`PlanOpened::keeps`), also for one that failed, with what the record leaves there
//! ([`steps_left`]). A record in which no batched request emits leaves the list empty: the older
//! outputs are still in memory, but have no name. So does a record of one request, whose names have
//! no key for a kept output. A record whose plan does not write the buffer (a load, or an update of
//! a table) leaves the list as it is. So the list follows from the records in their order: it is
//! `kept_before` of all of them (`kept_right`, a clause of the session).
//!
//! [`LastPicks::check_kept`] runs before a record's check gets its [`TokenFeed`]. It refuses, by
//! name and before anything changes, a batched request that takes in the output of a step that is
//! not in the list. The caller then waits until the host has that output, and gives the token
//! itself.
//!
//! What an entry names: `lemma_entry_named` shows that it is one step under the writer's key and
//! the reader's, and `lemma_entry_tied` shows the same of two facts at a point.
//! `sources::lemma_outputs_sourced` uses that for each entry.
use crate::session::control::rows::{InvocationPart, BatchedRequestNumbers};
use crate::session::control::{FedToken, StepsToLink, LinkInputs, CallRefusal};
#[cfg(verus_keep_ghost)]
use crate::session::names::kept_before::{keeps_at, kept_before, left_by, lemma_kept_same, prev_in};
#[cfg(verus_keep_ghost)]
use crate::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use crate::session::names::step_across::{batch_over, lemma_over_keys};
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::record_feed::TokenFeed;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::batch::BatchEntry,
    coral_runtime_table_checks::frame_names::{
        frame_names, kept_names, lemma_kept_names, lemma_batch_token_names, first_token_index,
    },
    coral_runtime_table_checks::staged_facts::record_feed::FeedGiven,
    coral_runtime_table_checks::staged_facts::record_picks::{
        output_count_before, gives, lemma_nth_output, lemma_one_output, lemma_output_runs,
        output_token,
    },
    coral_plan_units::key_forms::{is_const, is_var},
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::written::SubmittedInvocation,
};

verus! {

/// The list of the kept outputs.
pub struct LastPicks {
    /// The step of each entry in use.
    steps: Vec<usize>,
}

/// Each step that `ups` names is in the list `prev`.
#[verifier::opaque]
pub open spec fn fed_steps_kept(ups: Seq<Option<usize>>, prev: Seq<usize>) -> bool {
    forall|t: int| 0 <= t < ups.len() ==> ((#[trigger] ups[t]) matches Some(p) ==> prev.contains(p))
}

/// The steps with the numbers `s`.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn numbered(s: Seq<usize>) -> Seq<StepId> {
    s.map_values(|x: usize| StepId(x as nat))
}

/// If the plan writes the buffer (`keeps`), `left` is what the record noted as `kind` leaves there.
/// If not, `left` is `None`.
#[verifier::opaque]
pub open spec fn leaves_right(left: Option<Vec<usize>>, keeps: bool, kind: SubmittedAs) -> bool {
    &&& left is Some == keeps
    &&& left matches Some(x) ==> numbered(x@) == left_by(kind)
}

/// What the record of `keys` leaves in the buffer.
pub fn steps_left(keys: &InvocationKeys<'_>) -> (r: Vec<usize>)
    requires
        keys matches InvocationKeys::Tokens(b) ==> b.wf(),
    ensures
        numbered(r@) == match *keys {
            InvocationKeys::Tokens(b) => b.output_steps_before(b.requests@.len() as int),
            InvocationKeys::Last(_) => Seq::empty(),
        },
{
    match keys {
        InvocationKeys::Tokens(b) => b.picked_steps(),
        InvocationKeys::Last(_) => {
            let r: Vec<usize> = Vec::new();
            assert(numbered(r@) =~= Seq::<StepId>::empty());
            r
        },
    }
}

// ---------------------------------------------------------------- The rows that take their token
// in on the GPU
/// The step whose output link `l` takes in on the GPU. `None` if the host gives the token.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn up_of_link(l: StepsToLink<'_>) -> Option<usize> {
    match l.take {
        LinkInputs::Fed { token_id: FedToken::FromStep(n), .. } => Some(n),
        _ => None,
    }
}

/// `up_of_link` for each batch token of the first `n` batched requests of a record, one after
/// another.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn fed_steps_below(
    parts: Seq<InvocationPart<'_>>,
    xs: Seq<BatchedRequestNumbers>,
    n: int,
) -> Seq<Option<usize>>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        fed_steps_below(parts, xs, n - 1) + Seq::new(
            xs[n - 1].steps.count as nat,
            |j: int| up_of_link(parts[n - 1].link),
        )
    }
}

/// `up_of_link`, computed.
fn find_fed_step(l: &StepsToLink<'_>) -> (r: Option<usize>)
    ensures
        r == up_of_link(*l),
{
    match &l.take {
        LinkInputs::Fed { token_id: FedToken::FromStep(n), .. } => Some(*n),
        _ => None,
    }
}

/// **The step whose output each batch token takes in on the GPU**, for a plan with a feed table
/// (`table`). A plan without one cannot express this: the answer is empty, and a batched request
/// that takes in such an output is refused with `Unsupported`.
pub fn find_fed_steps(
    parts: &[InvocationPart<'_>],
    xs: &[BatchedRequestNumbers],
    table: bool,
) -> (r: Result<Vec<Option<usize>>, CallRefusal>)
    requires
        parts@.len() == xs@.len(),
    ensures
        r matches Ok(u) ==> if table {
            u@ == fed_steps_below(parts@, xs@, parts@.len() as int)
        } else {
            u@.len() == 0 && forall|i: int|
                0 <= i < parts@.len() ==> up_of_link((#[trigger] parts@[i]).link) is None
        },
        r matches Err(why) ==> why is Unsupported && !table,
{
    let mut ups: Vec<Option<usize>> = Vec::new();
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len() == xs@.len(),
            table ==> ups@ == fed_steps_below(parts@, xs@, i as int),
            !table ==> ups@.len() == 0 && forall|j: int|
                0 <= j < i ==> up_of_link((#[trigger] parts@[j]).link) is None,
        decreases parts@.len() - i,
    {
        let up = find_fed_step(&parts[i].link);
        if table {
            let ghost before = ups@;
            let mut j: u32 = 0;
            while j < xs[i].steps.count
                invariant
                    i < xs@.len(),
                    j <= xs@[i as int].steps.count,
                    ups@ =~= before + Seq::new(j as nat, |j: int| up),
                decreases xs@[i as int].steps.count - j,
            {
                ups.push(up);
                j += 1;
            }
            assert(ups@ =~= fed_steps_below(parts@, xs@, i + 1));
        } else {
            let lost = up.is_some();
            if lost {
                return Err(CallRefusal::Unsupported);
            }
        }
        i += 1;
    }
    Ok(ups)
}

impl LastPicks {
    /// The number of each entry's step.
    pub closed spec fn steps(self) -> Seq<usize> {
        self.steps@
    }

    /// The step of each entry, as a record's names use it.
    pub closed spec fn named(self) -> Seq<StepId> {
        numbered(self.steps@)
    }

    /// Entry `i` is one step in both forms of the list.
    pub proof fn lemma_named(self)
        ensures
            self.named().len() == self.steps().len(),
            forall|i: int|
                0 <= i < self.steps().len() ==> #[trigger] self.named()[i] == StepId(
                    self.steps()[i] as nat,
                ),
    {
    }

    /// The list before any record has written the buffer.
    pub fn none() -> (r: Self)
        ensures
            r.steps() == Seq::<usize>::empty() && r.named() == Seq::<StepId>::empty(),
    {
        let r = LastPicks { steps: Vec::new() };
        assert(r.named() =~= Seq::<StepId>::empty());
        r
    }

    /// The last record that wrote the buffer left the outputs of `steps` there.
    pub fn wrote(&mut self, steps: Vec<usize>)
        ensures
            final(self).steps() == steps@ && final(self).named() == numbered(steps@),
    {
        self.steps = steps;
    }

    /// **What a record's check is given of its fed tokens**: `ups`, for each batch token the step
    /// whose output it takes in on the GPU, and the list.
    pub fn feed_rows<'a>(&'a self, ups: &'a [Option<usize>]) -> (f: TokenFeed<'a>)
        ensures
            f.given() == (FeedGiven { ups: ups@, prev: self.steps() }),
    {
        TokenFeed { ups, prev: self.steps.as_slice() }
    }

    /// **Checks that each step that `ups` names is in the list.** Refused with `NotCompleted`: a
    /// batch token that takes in the output of a step that is not in the list.
    pub fn check_kept(&self, ups: &[Option<usize>]) -> (r: Result<(), CallRefusal>)
        ensures
            r is Ok ==> fed_steps_kept(ups@, self.steps()),
            r matches Err(why) ==> why is NotCompleted && !fed_steps_kept(ups@, self.steps()),
    {
        let prev = self.steps.as_slice();
        // Batched requests usually continue in the order of the entries, so the search starts after
        // the entry found last. In the ordinary case that is one pass over the list.
        let n = prev.len();
        let mut next: usize = 0;
        let mut t: usize = 0;
        while t < ups.len()
            invariant
                prev@ == self.steps() && n == prev@.len(),
                next <= n,
                t <= ups@.len(),
                forall|x: int|
                    0 <= x < t ==> ((#[trigger] ups@[x]) matches Some(p) ==> prev@.contains(p)),
            decreases ups@.len() - t,
        {
            if let Some(p) = ups[t] {
                let found = entry_from(prev, p, next);
                let Some(i) = found else {
                    proof {
                        reveal(fed_steps_kept);
                        assert(ups@[t as int] == Some(p));
                    }
                    return Err(CallRefusal::NotCompleted);
                };
                assert(prev@[i as int] == p);
                next = i + 1;
            }
            t += 1;
        }
        proof {
            reveal(fed_steps_kept);
        }
        Ok(())
    }
}

/// The first of the entries `lo..hi` that names step `p`.
fn entry_in(prev: &[usize], p: usize, lo: usize, hi: usize) -> (r: Option<usize>)
    requires
        lo <= hi <= prev@.len(),
    ensures
        r matches Some(i) ==> lo <= i < hi && prev@[i as int] == p,
        r is None ==> forall|k: int| lo <= k < hi ==> #[trigger] prev@[k] != p,
{
    let mut i = lo;
    while i < hi
        invariant
            lo <= i <= hi <= prev@.len(),
            forall|k: int| lo <= k < i ==> #[trigger] prev@[k] != p,
        decreases hi - i,
    {
        if prev[i] == p {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// An entry that names step `p`. The search starts at entry `next` and then covers the entries
/// before it.
fn entry_from(prev: &[usize], p: usize, next: usize) -> (r: Option<usize>)
    requires
        next <= prev@.len(),
    ensures
        r matches Some(i) ==> i < prev@.len() && prev@[i as int] == p,
        r is None ==> !prev@.contains(p),
{
    match entry_in(prev, p, next, prev.len()) {
        Some(i) => Some(i),
        None => entry_in(prev, p, 0, next),
    }
}

// ---------------------------------------------------------------- The list and the records
/// **The session's list is what the records on the path's list left**: the picks of the last one
/// whose plan writes the buffer. This covers every record on that list, also one that failed half
/// way. After such a failure the session has stopped, and nothing reads the list.
#[verifier::opaque]
pub open spec fn kept_right<U>(
    l: LastPicks,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
) -> bool {
    l.named() == prev_in(kinds, records, opened, kinds.len() as int)
}

/// **At verified startup** the load record is the only one, and it leaves an empty list, whatever
/// its plan writes.
pub proof fn lemma_kept_open<U>(
    l: LastPicks,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
)
    requires
        l.named() == Seq::<StepId>::empty(),
    ensures
        kept_right(l, seq![SubmittedAs::Load], records, opened),
{
    reveal(kept_right);
    reveal_with_fuel(kept_before, 2);
}

/// Records whose plans do not write the buffer leave the list as it is.
pub proof fn lemma_kept_over(kinds: Seq<SubmittedAs>, writes: spec_fn(int) -> bool, n: int, q: int)
    requires
        0 <= n <= q,
        forall|i: int| n <= i < q ==> !#[trigger] writes(i),
    ensures
        kept_before(kinds, writes, q) == kept_before(kinds, writes, n),
    decreases q,
{
    if n < q {
        assert(!writes(q - 1));
        lemma_kept_over(kinds, writes, n, q - 1);
    }
}

/// **The list after a submission**: `u` records that update block tables, whose plans leave the
/// buffer alone, and the record of tokens noted as `kind`, as far as they are on the path's list.
/// `new` is what the record of tokens left if it is there and its plan writes the buffer, and the
/// old list otherwise.
pub proof fn lemma_kept_after<U>(
    l: (LastPicks, LastPicks),
    kinds: (Seq<SubmittedAs>, Seq<SubmittedAs>),
    records: (Seq<SubmittedInvocation>, Seq<SubmittedInvocation>),
    opened: Seq<PlanOpened<U>>,
    u: nat,
    kind: SubmittedAs,
)
    requires
        kept_right(l.0, kinds.0, records.0, opened),
        kinds.0.len() == records.0.len() && kinds.1.len() == records.1.len()
            && kinds.0.is_prefix_of(kinds.1) && records.0.is_prefix_of(records.1),
        records.1.len() <= records.0.len() + u + 1,
        forall|q: int|
            records.0.len() <= q < records.1.len() && q < records.0.len() + u ==> !opened[(
            #[trigger] records.1[q]).plan as int].spec_writes_kept_outputs(),
        records.1.len() == records.0.len() + u + 1 ==> kinds.1.last() == kind,
        l.1.named() == if records.1.len() == records.0.len() + u + 1
            && opened[records.1.last().plan as int].spec_writes_kept_outputs() {
            left_by(kind)
        } else {
            l.0.named()
        },
    ensures
        kept_right(l.1, kinds.1, records.1, opened),
{
    reveal(kept_right);
    let (n, m) = (records.0.len() as int, records.1.len() as int);
    let (w0, w1) = (keeps_at(records.0, opened), keeps_at(records.1, opened));
    assert forall|i: int| 0 <= i < n implies #[trigger] kinds.0[i] == kinds.1[i] && w0(i) == w1(
        i,
    ) by {
        assert(kinds.0[i] == kinds.1.subrange(0, n)[i] && records.0[i] == records.1.subrange(
            0,
            n,
        )[i]);
    }
    lemma_kept_same((kinds.0, w0), (kinds.1, w1), n);
    let end = if m == n + u + 1 {
        m - 1
    } else {
        m
    };
    assert forall|i: int| n <= i < end implies !#[trigger] w1(i) by {
        assert(!opened[records.1[i].plan as int].spec_writes_kept_outputs());
    }
    lemma_kept_over(kinds.1, w1, n, end);
}

// ---------------------------------------------------------------- What an entry names
/// The list of picks has as many entries as there are outputs.
pub(crate) proof fn lemma_picked_len(b: Batch, s: int)
    requires
        0 <= s <= b.requests@.len(),
    ensures
        b.output_steps_before(s).len() == output_count_before(b, s),
    decreases s,
{
    if s > 0 {
        lemma_picked_len(b, s - 1);
        b.lemma_given_len(s - 1);
    }
}

/// **Entry `i` is one step under two keys**: `(-4, i)` in the names of a record that reads the kept
/// outputs, and `(-2, t)` in those of the record that wrote them. `t` is the batch token of output
/// `i`, which is output `o.1` of batched request `o.0`. `names` are the reader's own names.
pub(crate) proof fn lemma_entry_named(b: Batch, names: Names, i: int) -> (o: (int, int))
    requires
        b.wf(),
        0 <= i < b.output_steps_before(b.requests@.len() as int).len(),
    ensures
        gives(b, o.0, o.1) && output_count_before(b, o.0) + o.1 == i,
        ({
            let (new, old) = (
                kept_names(names, b.output_steps_before(b.requests@.len() as int)),
                b.names(),
            );
            let (at, by) = (
                ItemKey { group: -4, index: i },
                ItemKey { group: -2, index: output_token(b, o.0, o.1) },
            );
            new.contains_key(at) && old.contains_key(by) && new[at] == old[by]
        }),
{
    let n = b.requests@.len() as int;
    lemma_picked_len(b, n);
    let o = lemma_nth_output(b, i, n);
    lemma_picked_len(b, o.0);
    b.lemma_kept_is_given(names, o.0, o.1);
    o
}

/// **The two facts about entry `pt[0]` name one element of one value.** `new` is the reader's
/// memory, arguments and target, and `old` the writer's. `o` is the output whose batch token the
/// writer's index is (`record_picks::lemma_pick_output`, from the record's checked pick table).
/// `bs`: the reader's batch and the writer's; `names`: the names of the two records. `older`: the
/// list by which the writer's own names have kept outputs, which no key of its batch tokens reads.
/// Neither key names an auxiliary input that the units held, or the step before a batch token.
pub(crate) proof fn lemma_entry_tied(
    bs: (Batch, Batch),
    names: (Names, Names),
    older: Seq<StepId>,
    new: (Mem, Args, TargetName),
    old: (Mem, Args, TargetName),
    pt: Point,
    o: (int, int),
)
    requires
        bs.1.wf(),
        batch_over(
            names.0,
            bs.0,
            frame_names(bs.0.den(), StepId(0)),
            bs.1.output_steps_before(bs.1.requests@.len() as int),
        ),
        batch_over(names.1, bs.1, frame_names(bs.1.den(), StepId(0)), older),
        pt.len() > 0 && 0 <= pt[0] < bs.1.output_steps_before(bs.1.requests@.len() as int).len(),
        is_const(new.2.group, -4) && is_var(new.2.index, Var::Dim(DimId(0))) && is_const(
            old.2.group,
            -2,
        ),
        gives(bs.1, o.0, o.1) && output_count_before(bs.1, o.0) + o.1 == pt[0],
        eval_affine(old.0, old.1, pt, old.2.index) == Some(output_token(bs.1, o.0, o.1)),
        new.2.node == old.2.node,
        eval_affine(new.0, new.1, pt, new.2.element) is Some,
        eval_affine(new.0, new.1, pt, new.2.element) == eval_affine(
            old.0,
            old.1,
            pt,
            old.2.element,
        ),
    ensures
        target_id(old.0, old.1, names.1, old.2, pt) is Some,
        target_id(new.0, new.1, names.0, new.2, pt) == target_id(old.0, old.1, names.1, old.2, pt),
{
    let b = bs.1;
    let prev = b.output_steps_before(b.requests@.len() as int);
    let first = frame_names(bs.0.den(), StepId(0));
    let u = lemma_entry_named(b, first, pt[0]);
    lemma_one_output(b, u, o);
    lemma_number(new.0, new.1, pt, new.2.group, -4);
    lemma_number(old.0, old.1, pt, old.2.group, -2);
    lemma_first(new.0, new.1, pt, new.2.index);
    lemma_kept_names(first, prev);
    lemma_over_keys(names.0, bs.0, first, prev);
    lemma_over_keys(names.1, b, frame_names(b.den(), StepId(0)), older);
    lemma_own_step(b, o);
    assert(names.0[(ItemKey { group: -4, index: pt[0] })] == prev[pt[0]]);
}

/// The key of an output names one step, whichever step the batch says loaded the weights.
proof fn lemma_own_step(b: Batch, o: (int, int))
    requires
        b.wf() && gives(b, o.0, o.1),
    ensures
        ({
            let (own, by) = (
                frame_names(b.den(), StepId(0)),
                ItemKey { group: -2, index: output_token(b, o.0, o.1) },
            );
            own.contains_key(by) && own[by] == b.names()[by]
        }),
{
    b.lemma_batch();
    lemma_output_runs(b, o.0, o.1);
    lemma_batch_token_names(b.den(), b.load@, o.0, b.requests@[o.0].emit_first() + o.1);
    lemma_batch_token_names(b.den(), StepId(0), o.0, b.requests@[o.0].emit_first() + o.1);
}

/// A term that is a number has it as its value.
proof fn lemma_number(m: Mem, args: Args, pt: Point, a: Affine, c: int)
    requires
        is_const(a, c),
    ensures
        eval_affine(m, args, pt, a) == Some(c),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// The term for the first coordinate has the value of that coordinate.
proof fn lemma_first(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        is_var(a, Var::Dim(DimId(0))),
        pt.len() > 0,
    ensures
        eval_affine(m, args, pt, a) == Some(pt[0]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(a.linear.terms[0] == (1int, Var::Dim(DimId(0))));
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{find_fed_steps, LastPicks};
    use crate::session::control::rows::{
        InvocationPart, BatchedRequestNumbers, BatchedRequestSteps, StepBefore,
    };
    use crate::session::control::{FedToken, StepsToLink, LinkInputs, CallRefusal};
    use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
    use coral_spec::serving::request::ReqId;
    use vstd::prelude::Ghost;

    /// A record of batched requests, each given as `(first step, steps, emits)`.
    fn batch(rows: &[(usize, usize, bool)]) -> Batch {
        let row = |&(first, count, emits): &(usize, usize, bool)| BatchEntry {
            first,
            count,
            old: 0,
            gives: OutputSteps::last(count, emits),
            way: None,
            chain: Ghost::assume_new(),
        };
        Batch {
            requests: rows.iter().map(row).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        }
    }

    fn list(rows: &[(usize, usize, bool)]) -> LastPicks {
        let mut l = LastPicks::none();
        l.wrote(batch(rows).picked_steps());
        l
    }

    /// Entries 0 to 2 are the outputs of steps 11, 14 and 15. An unused batch index and a batched
    /// request that emits nothing have no entry.
    const ROWS: [(usize, usize, bool); 5] = [
        (10, 2, true),
        (0, 0, false),
        (12, 2, false),
        (14, 1, true),
        (15, 1, true),
    ];

    #[test]
    fn a_row_that_follows_a_kept_step_passes_in_any_order() {
        let l = list(&ROWS);
        for ups in [
            &[Some(11), Some(14), Some(15)][..],
            &[Some(15), None, Some(11)],
            &[Some(14), Some(14)],
            &[None, None],
            &[],
        ] {
            assert!(l.check_kept(ups).is_ok());
            let f = l.feed_rows(ups);
            assert_eq!((f.ups, f.prev), (ups, &[11, 14, 15][..]));
        }
    }

    #[test]
    fn a_step_that_is_not_kept_is_refused_by_name() {
        let l = list(&ROWS);
        // Two steps that gave no output, a step of no record, and a step that is refused after one
        // that passes.
        for ups in [
            &[Some(10)][..],
            &[Some(13)],
            &[Some(99)],
            &[Some(15), Some(12)],
        ] {
            assert!(matches!(l.check_kept(ups), Err(CallRefusal::NotCompleted)));
        }
        assert!(matches!(
            LastPicks::none().check_kept(&[Some(0)]),
            Err(CallRefusal::NotCompleted)
        ));
    }

    #[test]
    fn a_later_record_takes_the_entries_and_one_without_an_output_leaves_none() {
        let mut l = list(&ROWS);
        l.wrote(batch(&[(16, 1, true)]).picked_steps());
        assert!(l.check_kept(&[Some(16)]).is_ok() && l.check_kept(&[Some(11)]).is_err());
        l.wrote(batch(&[(17, 4, false)]).picked_steps());
        assert!(l.check_kept(&[Some(16)]).is_err());
        assert!(l.check_kept(&[None]).is_ok() && l.feed_rows(&[None]).prev.is_empty());
    }

    /// Batched requests that run 2, 1 and 1 steps. The third takes in the output of step 15 on the
    /// GPU.
    #[test]
    fn a_row_fed_on_the_gpu_needs_a_plan_with_a_feed_table() {
        let row = |take| InvocationPart {
            batch_index: 0,
            link: StepsToLink {
                parents: &[],
                take,
                marks: &[],
            },
        };
        let fed = |token_id| LinkInputs::Fed {
            token_count: 1,
            token_id,
        };
        let parts = [
            row(LinkInputs::Parent),
            row(fed(FedToken::Known(&[7, 0, 0, 0]))),
            row(fed(FedToken::FromStep(15))),
        ];
        let xs = [2, 1, 1].map(|count| BatchedRequestNumbers {
            steps: BatchedRequestSteps {
                req: ReqId(1),
                first: 16,
                count,
                previous_step_count: 1,
                before: None,
                step_before: StepBefore::Shared,
            },
            batch_index: 0,
            steps_before_state: None,
        });
        assert_eq!(
            find_fed_steps(&parts, &xs, true).ok(),
            Some(vec![None, None, None, Some(15)])
        );
        assert!(matches!(
            find_fed_steps(&parts, &xs, false),
            Err(CallRefusal::Unsupported)
        ));
        assert_eq!(
            find_fed_steps(&parts[..2], &xs[..2], false).ok(),
            Some(vec![])
        );
    }
}
