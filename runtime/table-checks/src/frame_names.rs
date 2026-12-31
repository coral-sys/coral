//! Which step each key of a record names. Every contract keys a value by a group and an index:
//! `(-2, t)` is batch token `t` of the record, `(-3, t)` is the step before that one in its
//! request's chain, `(s, j)` is position `j` of the request in batched request `s`, and `(-1, 0)`
//! is the load step, whose values are the weights. A record's `names` map is built here from its
//! batched requests, so a fact about entry `t` of a buffer is a fact about the step that the
//! session put there. A record may also read outputs that an earlier record left on the GPU:
//! `(-4, i)` is the step of pick `i` of the last record that wrote them (`kept_names`).
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::value_group;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

pub mod kind;
pub mod last_step;
pub mod told;

verus! {

/// One batched request of a record, which is one request's part of its batch: the request's steps
/// up to the record's last one, and how many of the last ones the record runs, numbered from
/// `first` on. An entry of the batch without a request runs none and has an empty chain.
pub ghost struct BatchedRequest {
    /// The request's chain, this record's steps included.
    pub chain: Seq<StepId>,
    /// The number of the first step the record runs.
    pub first: nat,
    /// How many it runs.
    pub count: nat,
    /// How many of these come before the state that the batched request leaves on the way, before
    /// its last step. It is fewer than all, and 0 if this batched request leaves no such state.
    /// `None`: the plan's kernels never leave one.
    pub way: Option<nat>,
}

impl BatchedRequest {
    /// The chain ends with the record's steps, numbered one after the other. Opaque: reveal it to
    /// prove it of a batched request.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& self.count <= self.chain.len()
        &&& forall|i: int|
            0 <= i < self.count ==> #[trigger] self.chain[self.chain.len() - self.count + i]
                == StepId((self.first + i) as nat)
    }

    /// The steps the record runs, in order.
    // verus-lint: allow(no-new-open-spec): the submission builds the record's steps from it
    pub open spec fn steps(self) -> Seq<StepId> {
        Seq::new(self.count, |i: int| StepId((self.first + i) as nat))
    }

    /// **The step before the first one that the record runs for the request**, or none if the
    /// request has run none. This is the one place that says which step that is: every statement
    /// about it asks here and reads no chain.
    // verus-lint: allow(no-new-open-spec): the one definition, which each statement about a step before unfolds
    pub open spec fn before(self) -> Option<StepId> {
        let older = self.chain.len() - self.count;
        if older > 0 {
            Some(self.chain[older - 1])
        } else {
            None
        }
    }

    /// The step before each step that the record runs, in order: `before` for the first of them,
    /// and the step ahead of it for each later one.
    // verus-lint: allow(no-new-open-spec): the names proof compares each batch token's flag with it
    pub open spec fn previous_steps(self) -> Seq<Option<StepId>> {
        Seq::new(
            self.count,
            |i: int|
                if i > 0 {
                    Some(self.chain[self.chain.len() - self.count + i - 1])
                } else {
                    self.before()
                },
        )
    }
}

/// The step with number `n`, if there is a number.
// verus-lint: allow(no-new-open-spec): one constructor under an option
pub open spec fn step_numbered(n: Option<nat>) -> Option<StepId> {
    match n {
        Some(n) => Some(StepId(n)),
        None => None,
    }
}

/// The number of batch tokens before batched request `s`, which is the token index of its first
/// one: what entry `s` of the table of first token indexes holds.
// verus-lint: allow(no-new-open-spec): the submission computes the row starts and the pick table with it
pub open spec fn first_token_index(b: Seq<BatchedRequest>, s: int) -> int
    decreases s,
{
    if s <= 0 {
        0
    } else {
        first_token_index(b, s - 1) + b[s - 1].count
    }
}

/// The steps that the first `n` batched requests run, one request after the other. With all of them
/// it is the record's `steps`.
// verus-lint: allow(no-new-open-spec): the submission builds the record's steps from it
pub open spec fn batch_steps(b: Seq<BatchedRequest>, n: int) -> Seq<StepId>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        batch_steps(b, n - 1) + b[n - 1].steps()
    }
}

/// The step before each step that the first `n` batched requests run, one request after the other:
/// entry `t` belongs to entry `t` of `batch_steps`.
spec fn batch_backs(b: Seq<BatchedRequest>, n: int) -> Seq<Option<StepId>>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        batch_backs(b, n - 1) + b[n - 1].previous_steps()
    }
}

/// The step that a key stands for in a record of batched requests `b`, in a run whose weights the
/// step `load` put in memory. A record that runs one step of one request also names the step before
/// it under group -3, by a map of its own (`last_step`); `kind` tells the two apart.
spec fn key_step(b: Seq<BatchedRequest>, load: StepId, k: ItemKey) -> Option<StepId> {
    let steps = batch_steps(b, b.len() as int);
    if k.group == -2 && 0 <= k.index < steps.len() {
        Some(steps[k.index])
    } else if k.group == -3 && 0 <= k.index < steps.len() {
        batch_backs(b, b.len() as int)[k.index]
    } else if k.group == -1 && k.index == 0 {
        Some(load)
    } else if 0 <= k.group < b.len() && 0 <= k.index < b[k.group].chain.len() {
        Some(b[k.group].chain[k.index])
    } else {
        None
    }
}

/// **The record's names.**
pub closed spec fn frame_names(b: Seq<BatchedRequest>, load: StepId) -> Names {
    IMap::new(|k: ItemKey| key_step(b, load, k) is Some, |k: ItemKey| key_step(b, load, k).unwrap())
}

/// The target names a batch token of the record, at its element: group -2, element `pt[2]`. Its
/// index may be the token index itself or a word in memory, such as an entry of the pick table.
// verus-lint: allow(no-new-open-spec): the plan verifier shows it of the exit fact of the output node
pub open spec fn names_batch_token(t: TargetName) -> bool {
    let g = t.group.linear.constant;
    &&& g == -2 && t.group.linear.terms.len() == 0 && t.group.linear.stride_terms.len() == 0
        && t.group.words.len() == 0
    &&& t.element.linear.constant == 0 && t.element.linear.terms =~= seq![
        (1int, Var::Dim(DimId(2))),
    ]
    &&& t.element.linear.stride_terms.len() == 0 && t.element.words.len() == 0
}

/// **The names of a record that also reads outputs kept on the GPU**: those of its batched
/// requests, `n`, and `(-4, i)` for entry `i` of `prev`. `prev` are the steps of the live picks of
/// the last record that wrote the buffers of kept outputs, in the order of its picks, and is empty
/// before there is one. One list serves every such buffer, the model's own outputs and those of
/// each proposer pass: a key names a step, and the node comes from the target that has the key. An
/// entry past `prev` has no name: an older record left it.
///
/// This says which step an entry stands for, not what lies in memory. That entry `i` holds that
/// step's output is a fact at the record's entry, which the session shows.
pub closed spec fn kept_names(n: Names, prev: Seq<StepId>) -> Names {
    IMap::new(
        |k: ItemKey| kept_step(n, prev, k) is Some,
        |k: ItemKey| kept_step(n, prev, k).unwrap(),
    )
}

/// The step that a key stands for in `kept_names`.
spec fn kept_step(n: Names, prev: Seq<StepId>, k: ItemKey) -> Option<StepId> {
    let held = 0 <= k.index < prev.len();
    if k.group == -4 {
        if held {
            Some(prev[k.index])
        } else {
            None
        }
    } else if n.contains_key(k) {
        Some(n[k])
    } else {
        None
    }
}

/// **Batch token `first_token_index(b, s) + i` of the record is step `first + i` of batched request
/// `s`**, among the steps of the first `n` batched requests.
pub proof fn lemma_batch_steps(b: Seq<BatchedRequest>, n: int, s: int, i: int)
    requires
        0 <= s < n <= b.len(),
        0 <= i < b[s].count,
    ensures
        batch_steps(b, n).len() == first_token_index(b, n),
        0 <= first_token_index(b, s) && first_token_index(b, s) + i < first_token_index(b, n),
        batch_steps(b, n)[first_token_index(b, s) + i] == StepId((b[s].first + i) as nat),
    decreases n,
{
    lemma_batch_len(b, n - 1);
    lemma_batch_len(b, s);
    if s < n - 1 {
        lemma_batch_steps(b, n - 1, s, i);
    }
}

/// Entry `i` of batched request `s` in `batch_backs`.
proof fn lemma_batch_backs(b: Seq<BatchedRequest>, n: int, s: int, i: int)
    requires
        0 <= s < n <= b.len(),
        0 <= i < b[s].count,
    ensures
        batch_backs(b, n)[first_token_index(b, s) + i] == b[s].previous_steps()[i],
    decreases n,
{
    lemma_backs_len(b, n - 1);
    lemma_batch_len(b, n - 1);
    lemma_batch_len(b, s);
    if s < n - 1 {
        lemma_batch_backs(b, n - 1, s, i);
        lemma_batch_steps(b, n - 1, s, i);
    }
}

/// `batch_backs` has an entry for each step.
proof fn lemma_backs_len(b: Seq<BatchedRequest>, n: int)
    requires
        0 <= n <= b.len(),
    ensures
        batch_backs(b, n).len() == batch_steps(b, n).len(),
    decreases n,
{
    if n > 0 {
        lemma_backs_len(b, n - 1);
    }
}

/// The batched request of batch token `t`, and which of that request's steps it is.
pub proof fn lemma_batch_token_at(b: Seq<BatchedRequest>, n: int, t: int) -> (at: (int, int))
    requires
        0 <= n <= b.len(),
        0 <= t < first_token_index(b, n),
    ensures
        0 <= at.0 < n,
        0 <= at.1 < b[at.0].count,
        first_token_index(b, at.0) + at.1 == t,
    decreases n,
{
    if t >= first_token_index(b, n - 1) {
        (n - 1, t - first_token_index(b, n - 1))
    } else {
        lemma_batch_token_at(b, n - 1, t)
    }
}

/// The first `n` batched requests run as many steps as the token index says where batched request
/// `n` starts.
pub proof fn lemma_batch_len(b: Seq<BatchedRequest>, n: int)
    requires
        0 <= n <= b.len(),
    ensures
        batch_steps(b, n).len() == first_token_index(b, n) >= 0,
    decreases n,
{
    if n > 0 {
        lemma_batch_len(b, n - 1);
    }
}

/// **Batch token `t` of the record names the step that the session put there.** If the target's
/// index evaluates to the `i`-th batch token of batched request `s` (`at` is `(s, i)`), the value
/// named is that of step `first + i` of `s`, and the record runs that step. If only the last step
/// gives an output, `i` is `count - 1` for it, and the index is an entry of the pick table,
/// `first_token_index(b, s + 1) - 1`.
pub proof fn lemma_batch_token_names_step(
    m: Mem,
    args: Args,
    b: Seq<BatchedRequest>,
    load: StepId,
    t: TargetName,
    pt: Point,
    at: (int, int),
)
    requires
        names_batch_token(t),
        pt.len() > 2,
        0 <= at.0 < b.len(),
        0 <= at.1 < b[at.0].count,
        eval_affine(m, args, pt, t.index) == Some(first_token_index(b, at.0) + at.1),
    ensures
        target_id(m, args, frame_names(b, load), t, pt) == Some(
            (ValueId { step: StepId((b[at.0].first + at.1) as nat), node: t.node }, pt[2]),
        ),
        batch_steps(b, b.len() as int).contains(StepId((b[at.0].first + at.1) as nat)),
{
    let (s, i) = at;
    let n = b.len() as int;
    let token = first_token_index(b, s) + i;
    lemma_batch_steps(b, n, s, i);
    assert(batch_steps(b, n)[token] == StepId((b[s].first + i) as nat));
    lemma_const(m, args, pt, t.group);
    lemma_element(m, args, pt, t.element);
    let k = ItemKey { group: -2, index: token };
    assert(key_step(b, load, k) == Some(StepId((b[s].first + i) as nat)));
    assert(frame_names(b, load).contains_key(k) && frame_names(b, load)[k] == StepId(
        (b[s].first + i) as nat,
    ));
}

/// **Batch token `first_token_index(b, s) + i` names step `first + i` of batched request `s`**,
/// which the record runs. This is about the key alone, for a check that evaluates a target's group
/// and index itself.
pub proof fn lemma_batch_token_names(b: Seq<BatchedRequest>, load: StepId, s: int, i: int)
    requires
        0 <= s < b.len(),
        0 <= i < b[s].count,
    ensures
        frame_names(b, load).contains_key(
            ItemKey { group: -2, index: first_token_index(b, s) + i },
        ),
        frame_names(b, load)[(ItemKey { group: -2, index: first_token_index(b, s) + i })] == StepId(
            (b[s].first + i) as nat,
        ),
        batch_steps(b, b.len() as int).contains(StepId((b[s].first + i) as nat)),
{
    let n = b.len() as int;
    let token = first_token_index(b, s) + i;
    lemma_batch_steps(b, n, s, i);
    assert(batch_steps(b, n)[token] == StepId((b[s].first + i) as nat));
    assert(key_step(b, load, ItemKey { group: -2, index: token }) == Some(
        StepId((b[s].first + i) as nat),
    ));
}

/// **`(-3, t)` names the step before batch token `t` in its request's chain**, where `t` is the
/// `i`-th batch token of batched request `s`. It has no name if the request has no step before,
/// which is so only for its first step. For the first batch token of a batched request it is the
/// last step before the record; for a later one it is the batch token before it, a step of this
/// record. It is said of the chain itself, so it holds `BatchedRequest::before` to it.
pub proof fn lemma_back_name(b: Seq<BatchedRequest>, load: StepId, s: int, i: int)
    requires
        0 <= s < b.len(),
        0 <= i < b[s].count,
        b[s].wf(),
    ensures
        ({
            let (k, old) = (
                ItemKey { group: -3, index: first_token_index(b, s) + i },
                b[s].chain.len() - b[s].count,
            );
            let names = frame_names(b, load);
            &&& names.contains_key(k) <==> old + i > 0
            &&& old + i > 0 ==> names[k] == b[s].chain[old + i - 1]
            &&& i > 0 ==> names[k] == StepId((b[s].first + i - 1) as nat)
        }),
{
    reveal(BatchedRequest::wf);
    let n = b.len() as int;
    let k = ItemKey { group: -3, index: first_token_index(b, s) + i };
    lemma_batch_steps(b, n, s, i);
    lemma_batch_backs(b, n, s, i);
    assert(key_step(b, load, k) == b[s].previous_steps()[i]);
    if i > 0 {
        let old = b[s].chain.len() - b[s].count;
        assert(b[s].chain[old + (i - 1)] == StepId((b[s].first + (i - 1)) as nat));
    }
}

/// **Batch token `t` of the record names its step**: `(-2, t)` is a key for every batch token, and
/// names step `t` of the steps that the record runs.
pub proof fn lemma_token_names(b: Seq<BatchedRequest>, load: StepId, t: int)
    requires
        0 <= t < batch_steps(b, b.len() as int).len(),
    ensures
        frame_names(b, load).contains_key(ItemKey { group: -2, index: t }),
        frame_names(b, load)[(ItemKey { group: -2, index: t })] == batch_steps(
            b,
            b.len() as int,
        )[t],
{
    assert(key_step(b, load, ItemKey { group: -2, index: t }) == Some(
        batch_steps(b, b.len() as int)[t],
    ));
}

/// **Which keys have a name in a record of batched requests**: its batch tokens, the step before
/// one of them, the load step, and each position of a batched request.
pub proof fn lemma_frame_key(b: Seq<BatchedRequest>, load: StepId, k: ItemKey)
    requires
        frame_names(b, load).contains_key(k),
    ensures
        ({
            ||| k.group == -2 && 0 <= k.index < batch_steps(b, b.len() as int).len()
            ||| k.group == -3 && 0 <= k.index < batch_steps(b, b.len() as int).len()
            ||| k.group == -1 && k.index == 0
            ||| 0 <= k.group < b.len() && 0 <= k.index < b[k.group].chain.len()
        }),
{
}

/// **A key of group -2 that has a name is a batch token of the record**: there is no such key past
/// the last batch token.
pub proof fn lemma_batch_token_in(b: Seq<BatchedRequest>, load: StepId, t: int)
    requires
        frame_names(b, load).contains_key(ItemKey { group: -2, index: t }),
    ensures
        0 <= t < batch_steps(b, b.len() as int).len(),
{
}

/// **The load key names the load step**: `(-1, 0)` is a key of every such record, and names `load`.
pub proof fn lemma_load_name(b: Seq<BatchedRequest>, load: StepId)
    ensures
        frame_names(b, load).contains_key(ItemKey { group: -1, index: 0 }),
        frame_names(b, load)[(ItemKey { group: -1, index: 0 })] == load,
{
    assert(key_step(b, load, ItemKey { group: -1, index: 0 }) == Some(load));
}

/// **A record names only steps below `n`** if the load step and every step of its batched requests'
/// chains are below `n`. A batched request's own steps are the last of its chain.
pub proof fn lemma_names_below(b: Seq<BatchedRequest>, load: StepId, n: nat)
    requires
        load.0 < n,
        forall|s: int| 0 <= s < b.len() ==> (#[trigger] b[s]).wf(),
        forall|s: int, j: int|
            0 <= s < b.len() && 0 <= j < b[s].chain.len() ==> (#[trigger] b[s].chain[j]).0 < n,
    ensures
        forall|k: ItemKey| #[trigger]
            frame_names(b, load).contains_key(k) ==> frame_names(b, load)[k].0 < n,
{
    lemma_steps_below(b, b.len() as int, n);
    assert forall|k: ItemKey| #[trigger] frame_names(b, load).contains_key(k) implies frame_names(
        b,
        load,
    )[k].0 < n by {
        let steps = batch_steps(b, b.len() as int);
        if k.group == -2 && 0 <= k.index < steps.len() {
            assert(steps[k.index].0 < n);
        } else if k.group == -3 && 0 <= k.index < steps.len() {
            lemma_batch_len(b, b.len() as int);
            let (s, i) = lemma_batch_token_at(b, b.len() as int, k.index);
            assert(b[s].wf());
            lemma_back_name(b, load, s, i);
            assert(b[s].chain[b[s].chain.len() - b[s].count + i - 1].0 < n) by {
                reveal(BatchedRequest::wf);
            }
        } else if 0 <= k.group < b.len() && 0 <= k.index < b[k.group].chain.len() {
            assert(b[k.group].chain[k.index].0 < n);
        }
    }
}

/// The steps that the first `m` batched requests run are below `n`.
proof fn lemma_steps_below(b: Seq<BatchedRequest>, m: int, n: nat)
    requires
        0 <= m <= b.len(),
        forall|s: int| 0 <= s < b.len() ==> (#[trigger] b[s]).wf(),
        forall|s: int, j: int|
            0 <= s < b.len() && 0 <= j < b[s].chain.len() ==> (#[trigger] b[s].chain[j]).0 < n,
    ensures
        forall|i: int| 0 <= i < batch_steps(b, m).len() ==> (#[trigger] batch_steps(b, m)[i]).0 < n,
    decreases m,
{
    if m > 0 {
        lemma_steps_below(b, m - 1, n);
        let request = b[m - 1];
        assert(request.wf());
        reveal(BatchedRequest::wf);
        let before = batch_steps(b, m - 1);
        assert forall|i: int| 0 <= i < batch_steps(b, m).len() implies (#[trigger] batch_steps(
            b,
            m,
        )[i]).0 < n by {
            if i < before.len() {
                assert(batch_steps(b, m)[i] == before[i]);
            } else {
                let x = i - before.len();
                assert(batch_steps(b, m)[i] == request.steps()[x]);
                assert(b[m - 1].chain[request.chain.len() - request.count + x] == StepId(
                    (request.first + x) as nat,
                ));
            }
        }
    }
}

/// **A position of a request names its step**, in the facts about kept keys and values: position
/// `j` of batched request `s` is step `j` of its chain. A position that the record itself fills is
/// also a batch token, and both keys name one step.
pub proof fn lemma_position_names_step(b: Seq<BatchedRequest>, load: StepId, s: int, j: int)
    requires
        0 <= s < b.len(),
        b[s].wf(),
        0 <= j < b[s].chain.len(),
    ensures
        frame_names(b, load).contains_key(ItemKey { group: s, index: j }),
        frame_names(b, load)[(ItemKey { group: s, index: j })] == b[s].chain[j],
        j >= b[s].chain.len() - b[s].count ==> {
            let t = ItemKey {
                group: -2,
                index: first_token_index(b, s) + j - (b[s].chain.len() - b[s].count),
            };
            frame_names(b, load).contains_key(t) && frame_names(b, load)[t] == b[s].chain[j]
        },
{
    reveal(BatchedRequest::wf);
    let old = b[s].chain.len() - b[s].count;
    assert(key_step(b, load, ItemKey { group: s, index: j }) == Some(b[s].chain[j]));
    if j >= old {
        lemma_batch_steps(b, b.len() as int, s, j - old);
        assert(b[s].chain[old + (j - old)] == StepId((b[s].first + (j - old)) as nat));
        assert(key_step(b, load, ItemKey { group: -2, index: first_token_index(b, s) + j - old })
            == Some(b[s].chain[j]));
    }
}

/// **What each key names in a record that reads kept outputs**: `(-4, i)` names step `prev[i]`, no
/// other key of group -4 has a name, and every other key is as in `n`. So each fact about `n` holds
/// here too.
pub proof fn lemma_kept_names(n: Names, prev: Seq<StepId>)
    ensures
        forall|i: int|
            #![trigger prev[i]]
            0 <= i < prev.len() ==> kept_names(n, prev).contains_key(
                ItemKey { group: -4, index: i },
            ) && kept_names(n, prev)[(ItemKey { group: -4, index: i })] == prev[i],
        forall|k: ItemKey| #[trigger]
            kept_names(n, prev).contains_key(k) && k.group == -4 ==> 0 <= k.index < prev.len(),
        forall|k: ItemKey|
            k.group != -4 ==> (#[trigger] kept_names(n, prev).contains_key(k) <==> n.contains_key(
                k,
            )),
        forall|k: ItemKey|
            k.group != -4 && n.contains_key(k) ==> #[trigger] kept_names(n, prev)[k] == n[k],
{
}

/// **The names of a record that may read kept values**: those of `n`, and for each unit `u` of kind
/// `k` that holds a value when the record starts (`held`), the key (`value_group(k)`, `u`), which
/// names the step whose value it is. While no unit holds one they are `n`.
pub closed spec fn value_names(n: Names, held: Map<(nat, nat), StepId>) -> Names {
    if held == Map::<(nat, nat), StepId>::empty() {
        n
    } else {
        IMap::new(|k: ItemKey| held_step(n, held, k) is Some, |k: ItemKey| held_step(n, held, k)->0)
    }
}

/// The step that a key stands for in `value_names`. The groups of kept values lie below those of
/// every other key.
spec fn held_step(n: Names, held: Map<(nat, nat), StepId>, k: ItemKey) -> Option<StepId> {
    if k.group <= value_group(0) {
        let at = ((value_group(0) - k.group) as nat, k.index as nat);
        if k.index >= 0 && held.contains_key(at) {
            Some(held[at])
        } else {
            None
        }
    } else if n.contains_key(k) {
        Some(n[k])
    } else {
        None
    }
}

/// **What each key names there**: unit `u` of kind `k` the step whose value it holds, and every key
/// of another group what it names in `n`.
pub proof fn lemma_value_names(n: Names, held: Map<(nat, nat), StepId>)
    ensures
        forall|k: u64, u: nat| #[trigger]
            held.contains_key((k as nat, u)) ==> ({
                let key = ItemKey { group: value_group(k), index: u as int };
                value_names(n, held).contains_key(key) && value_names(n, held)[key] == held[(
                    k as nat,
                    u,
                )]
            }),
        forall|k: ItemKey|
            k.group > value_group(0) ==> (#[trigger] value_names(n, held).contains_key(k)
                <==> n.contains_key(k)),
        forall|k: ItemKey|
            k.group > value_group(0) && n.contains_key(k) ==> #[trigger] value_names(n, held)[k]
                == n[k],
{
}

/// While no unit holds a value, `value_names` adds nothing.
pub proof fn lemma_no_values_named(n: Names)
    ensures
        value_names(n, Map::empty()) == n,
{
}

/// `value_names` names only steps below `m` if `n` does and the held values are of steps below `m`.
pub proof fn lemma_value_below(n: Names, held: Map<(nat, nat), StepId>, m: nat)
    requires
        forall|k: ItemKey| #[trigger] n.contains_key(k) ==> n[k].0 < m,
        forall|at: (nat, nat)| #[trigger] held.contains_key(at) ==> held[at].0 < m,
    ensures
        forall|k: ItemKey| #[trigger]
            value_names(n, held).contains_key(k) ==> value_names(n, held)[k].0 < m,
{
}

/// **A record that reads no kept output has exactly the names of its batched requests.**
pub proof fn lemma_none_kept(b: Seq<BatchedRequest>, load: StepId)
    ensures
        kept_names(frame_names(b, load), Seq::empty()) == frame_names(b, load),
{
    assert(kept_names(frame_names(b, load), Seq::empty()) =~= frame_names(b, load));
}

/// **`kept_names` names only steps below `n`** if the record's own names do and the kept outputs
/// are of steps below `n`.
pub proof fn lemma_kept_below(names: Names, prev: Seq<StepId>, n: nat)
    requires
        forall|k: ItemKey| #[trigger] names.contains_key(k) ==> names[k].0 < n,
        forall|i: int| 0 <= i < prev.len() ==> (#[trigger] prev[i]).0 < n,
    ensures
        forall|k: ItemKey| #[trigger]
            kept_names(names, prev).contains_key(k) ==> kept_names(names, prev)[k].0 < n,
{
}

proof fn lemma_const(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0 && a.words.len() == 0,
    ensures
        eval_affine(m, args, pt, a) == Some(a.linear.constant),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

proof fn lemma_element(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        pt.len() > 2,
        a.linear.constant == 0 && a.linear.terms == seq![(1int, Var::Dim(DimId(2)))]
            && a.linear.stride_terms.len() == 0 && a.words.len() == 0,
    ensures
        eval_affine(m, args, pt, a) == Some(pt[2]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

} // verus!
