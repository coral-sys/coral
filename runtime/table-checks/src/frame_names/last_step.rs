//! The names of the records of a request that takes in its input with a record of its own, and then
//! runs one step a record. The keys of its plans mean
//!
//! - `(0, j)`: the step that took in position `j` of the request's input;
//! - `(-2, 0)`: the one step of a record after the input, the only one that gives an output;
//! - `(-3, 0)`: that step of the request's previous record, if there is one;
//! - `(-1, 0)`: the load step.
//!
//! In a record of batch tokens, `(-2, t)` counts the steps that the record runs (`frame_names`).
//! Here an input record has no `(-2, _)`: its steps are named by position only.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::elem_affine;

pub use rows::InvocationBatch;

mod rows {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::*;

    verus! {

/// What an invocation runs: batch tokens, or one request's input or one step of it. `kind` says
/// which a plan needs.
pub ghost enum InvocationBatch {
    /// Batched requests, with the names of `frame_names`.
    Tokens(Seq<BatchedRequest>),
    /// One request's input, or one step of it after its input.
    Last(OneRequestInvocation),
}

} // verus!
}

verus! {

/// An invocation of one request: the one that takes in its input, or one that runs a single step
/// after it.
pub ghost struct OneRequestInvocation {
    /// The steps that took in the request's input, one a position. The request's first record ran
    /// all of them.
    pub input: Seq<StepId>,
    /// The step whose output this record gives. `None`: it is the record that takes in the input.
    pub last: Option<StepId>,
    /// That step of the request's previous record. `None`: there is none, or the previous record
    /// took in the input.
    pub back: Option<StepId>,
}

impl OneRequestInvocation {
    /// The steps the record runs, in order.
    // verus-lint: allow(no-new-open-spec): the submission builds the record's steps from it
    pub open spec fn steps(self) -> Seq<StepId> {
        match self.last {
            None => self.input,
            Some(s) => seq![s],
        }
    }

    /// One record runs all input steps of the request, so no request shares input steps with
    /// another: a cache of shared input would need another form.
    ///
    /// The numbers of the input steps go up, the record's one step comes after them, and the step
    /// before it lies in between. `load` ran before all of them. An input record has no step
    /// before.
    #[verifier::opaque]
    pub open spec fn wf(self, load: StepId) -> bool {
        &&& self.input.len() > 0
        &&& forall|i: int, j: int|
            0 <= i < j < self.input.len() ==> (#[trigger] self.input[i]).0 < (
            #[trigger] self.input[j]).0
        &&& load.0 < self.input[0].0
        &&& self.last matches Some(s) ==> self.input.last().0 < s.0
        &&& self.back matches Some(b) ==> self.input.last().0 < b.0 && (self.last matches Some(s)
            && b.0 < s.0)
    }
}

/// The step that a key stands for in the record `r`, in a run whose weights the step `load` put in
/// memory.
spec fn last_step_key(r: OneRequestInvocation, load: StepId, k: ItemKey) -> Option<StepId> {
    let last = r.last;
    if k == (ItemKey { group: -2, index: 0 }) {
        last
    } else if k == (ItemKey { group: -3, index: 0 }) {
        r.back
    } else if k == (ItemKey { group: -1, index: 0 }) {
        Some(load)
    } else if k.group == 0 && 0 <= k.index < r.input.len() {
        Some(r.input[k.index])
    } else {
        None
    }
}

/// **The record's names.**
pub closed spec fn last_step_names(r: OneRequestInvocation, load: StepId) -> Names {
    IMap::new(
        |k: ItemKey| last_step_key(r, load, k) is Some,
        |k: ItemKey| last_step_key(r, load, k).unwrap(),
    )
}

impl InvocationBatch {
    /// The names of a record with these batched requests.
    // verus-lint: allow(no-new-open-spec): a choice between two closed maps
    pub open spec fn names(self, load: StepId) -> Names {
        match self {
            InvocationBatch::Tokens(b) => frame_names(b, load),
            InvocationBatch::Last(r) => last_step_names(r, load),
        }
    }

    /// The steps the record runs, in order.
    // verus-lint: allow(no-new-open-spec): the submission builds the record's steps from it
    pub open spec fn steps(self) -> Seq<StepId> {
        match self {
            InvocationBatch::Tokens(b) => batch_steps(b, b.len() as int),
            InvocationBatch::Last(r) => r.steps(),
        }
    }
}

/// **Which step each key names, and that no other key has a name.**
pub proof fn lemma_last_step_names(r: OneRequestInvocation, load: StepId)
    ensures
        ({
            let n = last_step_names(r, load);
            let key = |g: int, x: int| ItemKey { group: g, index: x };
            &&& n.contains_key(key(-2, 0)) <==> r.last is Some
            &&& r.last matches Some(s) ==> n[key(-2, 0)] == s
            &&& n.contains_key(key(-1, 0)) && n[key(-1, 0)] == load
            &&& n.contains_key(key(-3, 0)) <==> r.back is Some
            &&& r.back matches Some(b) ==> n[key(-3, 0)] == b
            &&& forall|j: int|
                #![trigger r.input[j]]
                0 <= j < r.input.len() ==> n.contains_key(key(0, j)) && n[key(0, j)] == r.input[j]
            &&& forall|k: ItemKey| #[trigger]
                n.contains_key(k) ==> k == key(-2, 0) || k == key(-1, 0) || k == key(-3, 0) || (
                k.group == 0 && 0 <= k.index < r.input.len())
        }),
{
    let n = last_step_names(r, load);
    assert forall|j: int| #![trigger r.input[j]] 0 <= j < r.input.len() implies n.contains_key(
        ItemKey { group: 0, index: j },
    ) && n[ItemKey { group: 0, index: j }] == r.input[j] by {
        assert(last_step_key(r, load, ItemKey { group: 0, index: j }) == Some(r.input[j]));
    }
    assert(last_step_key(r, load, ItemKey { group: -2, index: 0 }) == r.last);
    assert(last_step_key(r, load, ItemKey { group: -1, index: 0 }) == Some(load));
    assert(last_step_key(r, load, ItemKey { group: -3, index: 0 }) == r.back);
}

/// An input step is after the load step and not after the last input step.
proof fn lemma_input_between(r: OneRequestInvocation, load: StepId, i: int)
    requires
        r.wf(load),
        0 <= i < r.input.len(),
    ensures
        load.0 < r.input[i].0 <= r.input.last().0,
{
    reveal(OneRequestInvocation::wf);
    if i > 0 {
        assert(r.input[0].0 < r.input[i].0);
    }
    if i < r.input.len() - 1 {
        assert(r.input[i].0 < r.input[r.input.len() - 1].0);
    }
}

/// **No two keys name one step.**
pub proof fn lemma_last_step_apart(r: OneRequestInvocation, load: StepId, a: ItemKey, b: ItemKey)
    requires
        r.wf(load),
        last_step_names(r, load).contains_key(a),
        last_step_names(r, load).contains_key(b),
        last_step_names(r, load)[a] == last_step_names(r, load)[b],
    ensures
        a == b,
{
    reveal(OneRequestInvocation::wf);
    lemma_last_step_names(r, load);
    if a.group == 0 {
        lemma_input_between(r, load, a.index);
    }
    if b.group == 0 {
        lemma_input_between(r, load, b.index);
    }
    if a.group == 0 && b.group == 0 {
        assert(r.input[a.index] == r.input[b.index]);
    }
}

/// **Every step the record names is one it runs, or an earlier one**, and it runs exactly the step
/// under `(-2, 0)` or, if it has none, the steps under each `(0, j)`.
pub proof fn lemma_last_step_runs(r: OneRequestInvocation, load: StepId)
    requires
        r.wf(load),
    ensures
        r.steps().no_duplicates(),
        forall|k: ItemKey| #[trigger]
            last_step_names(r, load).contains_key(k) ==> r.steps().contains(
                last_step_names(r, load)[k],
            ) || forall|i: int|
                0 <= i < r.steps().len() ==> last_step_names(r, load)[k].0 < (
                #[trigger] r.steps()[i]).0,
{
    reveal(OneRequestInvocation::wf);
    lemma_last_step_names(r, load);
    let s = r.steps();
    if r.last is None {
        assert forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < s.len() && i != j implies s[i]
            != s[j] by {
            if i < j {
                assert(r.input[i].0 < r.input[j].0);
            } else {
                assert(r.input[j].0 < r.input[i].0);
            }
        }
    }
    assert forall|k: ItemKey| #[trigger]
        last_step_names(r, load).contains_key(k) implies s.contains(last_step_names(r, load)[k])
        || forall|i: int|
        0 <= i < s.len() ==> last_step_names(r, load)[k].0 < (#[trigger] s[i]).0 by {
        let x = last_step_names(r, load)[k];
        if k.group == 0 {
            lemma_input_between(r, load, k.index);
            if r.last is None {
                assert(s[k.index] == x);
            }
        } else if k.group == -2 {
            assert(s[0] == x);
        } else {
            assert forall|i: int| 0 <= i < s.len() implies x.0 < (#[trigger] s[i]).0 by {
                if r.last is None {
                    lemma_input_between(r, load, i);
                    assert(s[i] == r.input[i]);
                }
            }
        }
    }
}

/// **A fact's target names the step of its key**: if its group and index have the values of `k` and
/// its element is the view's, the value named is that of step `n[k]`.
pub proof fn lemma_target_of_key(m: Mem, args: Args, n: Names, t: TargetName, pt: Point, k: ItemKey)
    requires
        pt.len() > 2,
        t.element == elem_affine(),
        eval_affine(m, args, pt, t.group) == Some(k.group),
        eval_affine(m, args, pt, t.index) == Some(k.index),
        n.contains_key(k),
    ensures
        target_id(m, args, n, t, pt) == Some((ValueId { step: n[k], node: t.node }, pt[2])),
{
    lemma_element(m, args, pt, t.element);
}

} // verus!
