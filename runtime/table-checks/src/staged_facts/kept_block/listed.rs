//! **The batched requests as a step gives them** ([`ListedBatch`]): a batch, the pages of each
//! store, and one borrowed run of numbers for each batched request and each client input, in the
//! order of the request's tokens ([`RequestInputWords`]). Nobody builds a list of single values,
//! and nobody searches for one. The run of batched request `s` and input `x` has the number
//! `s * inputs + x`, and number `i` of the run belongs to the `i`-th token.
//!
//! What the numbers mean is stated by an environment that exists only in the proofs
//! (`input_runs_right`). The caller that gives the runs proves that they agree with it, and no step
//! checks it.
use super::super::record_aux_inputs::TokenAuxiliaryInput;
use super::super::record_cells::BatchPages;
use super::super::record_feed::TokenFeed;
#[cfg(verus_keep_ghost)]
use super::super::record_feed::FeedGiven;
#[cfg(verus_keep_ghost)]
use super::super::written::block::{env_grows, feed_said};
#[cfg(verus_keep_ghost)]
use super::super::record_states::SpecUnitWords;
use super::super::record_states::{RequestStateRead, UnitWordsByStore};
use super::super::record_writer::LeafWriteSpec;
use super::rows::{RequestInputWords, BatchSource};
#[cfg(verus_keep_ghost)]
use super::{super::record_cells::tokens_before, rows::gpu_feeds};
#[cfg(verus_keep_ghost)]
use super::{
    block::{input_alike, batches_alike},
    leaf::{first_of, lemma_first_next, steps_of},
    tables_written::{value_is, values_are},
};
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use coral_plan_ir::terms::kind_eq;
use coral_spec::model::value::WordKindData;
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepId, ValueId};
use vstd::prelude::*;

#[allow(
    missing_docs,
    reason = "verus! makes methods for the fields of the cases, without docs"
)]
mod late_tokens {
    use super::RequestInputWords;
    use vstd::prelude::*;
    verus! {

/// Where the runs of the input are whose tokens come late.
#[derive(Clone, Copy)]
pub enum LateTokens<'a> {
    /// No input has late tokens: every run is with the others.
    WithTheOthers,
    /// The tokens of this input are not there yet.
    Wait(usize),
    /// They came: one run for each batched request.
    Came(usize, &'a [RequestInputWords<'a>]),
}

} // verus!
}
pub use late_tokens::LateTokens;

verus! {

/// Input `x` is the late one.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn is_late(late: Option<usize>, x: int) -> bool {
    late matches Some(y) && y == x
}

/// The batched requests of one step, with their pages and the runs of their inputs (see the
/// module).
pub struct ListedBatch<'a> {
    batch: &'a Batch,
    pages: &'a [BatchPages<'a>],
    words: &'a UnitWordsByStore,
    feed: Option<TokenFeed<'a>>,
    token_aux_inputs: &'a [TokenAuxiliaryInput],
    inputs: &'a [LeafWriteSpec],
    /// The numbers of each batched request, by request and input.
    runs: &'a [RequestInputWords<'a>],
    late: LateTokens<'a>,
}

/// Number `i` of the run is what `env` says. It belongs to the `i`-th of those tokens of batched
/// request `r` for which input `s` has a value.
#[verifier::opaque]
pub open spec fn number_right(
    batch: Batch,
    s: LeafWriteSpec,
    env: Env,
    run: RequestInputWords<'_>,
    r: int,
    i: int,
) -> bool {
    let id = ValueId {
        step: StepId((batch.requests@[r].first + steps_of(batch, s.picked_only, r).0 + i) as nat),
        node: s.node.den(),
    };
    &&& env.contains_key(id) && env[id] is Ok && env[id]->Ok_0.len() >= s.elem_count
    &&& forall|j: int| 0 <= j < s.elem_count ==> #[trigger] run.at(i, j) as real == env[id]->Ok_0[j]
}

/// **`run` is the run of batched request `r` for input `s`**: it has a number for each token for
/// which the input has a value, each fits the input's column, and each is what `env` says of that
/// token.
#[verifier::opaque]
pub open spec fn run_right(
    batch: Batch,
    s: LeafWriteSpec,
    env: Env,
    run: RequestInputWords<'_>,
    r: int,
) -> bool {
    let n = steps_of(batch, s.picked_only, r).1;
    &&& run.covers(n, s.elem_count as int) && run.numbers_fit_kind(s.kind, n, s.elem_count as int)
    &&& forall|i: int| 0 <= i < n ==> #[trigger] number_right(batch, s, env, run, r, i)
}

/// The run of batched request `r` for input `x`, of `inputs` inputs.
// verus-lint: allow(no-new-open-spec): one place of a list
pub open spec fn input_run_at<'a>(
    runs: Seq<RequestInputWords<'a>>,
    inputs: int,
    x: int,
    r: int,
) -> RequestInputWords<'a> {
    runs[r * inputs + x]
}

/// **What the caller that gives the runs shows of them**: there is one for each batched request and
/// input, and each is right, except those of input `late`.
#[verifier::opaque]
pub open spec fn input_runs_right(
    batch: Batch,
    inputs: Seq<LeafWriteSpec>,
    late: Option<usize>,
    env: Env,
    runs: Seq<RequestInputWords<'_>>,
) -> bool {
    &&& runs.len() == batch.requests@.len() * inputs.len()
    &&& forall|r: int, x: int|
        0 <= r < batch.requests@.len() && 0 <= x < inputs.len() && !is_late(late, x)
            ==> #[trigger] run_right(
            batch,
            inputs[x],
            env,
            input_run_at(runs, inputs.len() as int, x, r),
            r,
        )
}

/// The late tokens of the one input `s`, a run for each batched request, are right.
#[verifier::opaque]
pub open spec fn late_tokens_right(
    batch: Batch,
    s: LeafWriteSpec,
    env: Env,
    words: Seq<RequestInputWords<'_>>,
) -> bool {
    words.len() == batch.requests@.len() && forall|r: int|
        0 <= r < words.len() ==> #[trigger] run_right(batch, s, env, words[r], r)
}

/// Runs that agree with an environment also agree with one that has more values, such as that of
/// the same step with its late tokens.
pub proof fn lemma_runs_grow(
    batch: Batch,
    inputs: Seq<LeafWriteSpec>,
    late: Option<usize>,
    envs: (Env, Env),
    runs: Seq<RequestInputWords<'_>>,
)
    requires
        input_runs_right(batch, inputs, late, envs.0, runs) && env_grows(envs.0, envs.1),
    ensures
        input_runs_right(batch, inputs, late, envs.1, runs),
{
    reveal(input_runs_right);
    reveal(env_grows);
    assert forall|r: int, x: int|
        0 <= r < batch.requests@.len() && 0 <= x < inputs.len() && !is_late(
            late,
            x,
        ) implies #[trigger] run_right(
        batch,
        inputs[x],
        envs.1,
        input_run_at(runs, inputs.len() as int, x, r),
        r,
    ) by {
        let run = input_run_at(runs, inputs.len() as int, x, r);
        assert(run_right(batch, inputs[x], envs.0, run, r));
        reveal(run_right);
        assert forall|i: int|
            0 <= i < steps_of(batch, inputs[x].picked_only, r).1 implies #[trigger] number_right(
            batch,
            inputs[x],
            envs.1,
            run,
            r,
            i,
        ) by {
            assert(number_right(batch, inputs[x], envs.0, run, r, i));
            reveal(number_right);
        }
    }
}

/// **The place of the run of batched request `r` for input `x`** lies inside the list of `rows`
/// batched requests, and no other request and input have it.
pub proof fn lemma_run_there(
    inputs: Seq<LeafWriteSpec>,
    runs: Seq<RequestInputWords<'_>>,
    requests: int,
    x: int,
    r: int,
)
    requires
        runs.len() == requests * inputs.len() && 0 <= r < requests && 0 <= x < inputs.len(),
    ensures
        0 <= r * inputs.len() <= r * inputs.len() + x < runs.len(),
        (r * inputs.len() + x) / (inputs.len() as int) == r && (r * inputs.len() + x) % (
        inputs.len() as int) == x,
{
    let n = inputs.len() as int;
    lemma_mul_nonnegative(r, n);
    lemma_mul_inequality(r + 1, requests, n);
    lemma_mul_is_distributive_add_other_way(n, r, 1);
    lemma_fundamental_div_mod_converse(r * n + x, n, r, x);
}

impl<'a> ListedBatch<'a> {
    /// **The batched requests of a step**, for a plan whose client inputs are written as `inputs`
    /// says. `own`: what the feed gives them, and what is known of the values that they read. `x`:
    /// the runs, and the late input, whose runs nobody reads yet. `env`: what the runs say.
    pub fn of(
        batch: &'a Batch,
        pages: &'a [BatchPages<'a>],
        words: &'a UnitWordsByStore,
        own: (Option<TokenFeed<'a>>, &'a [TokenAuxiliaryInput]),
        inputs: &'a [LeafWriteSpec],
        x: (&'a [RequestInputWords<'a>], Option<usize>),
        Ghost(env): Ghost<Env>,
    ) -> (l: ListedBatch<'a>)
        requires
            batch.wf() && input_runs_right(*batch, inputs@, x.1, env, x.0@),
        ensures
            l.wf() && l.batch() == *batch && l.stores() == pages@.len() && l.input_list() == inputs@
                && l.fed() == feed_said(own.0) && l.token_aux_inputs() == own.1@ && l.late_input()
                == x.1 && (x.1 is None ==> l.is_of(x.0@)),
            forall|e: int| 0 <= e < pages@.len() ==> #[trigger] l.pages(e) == pages@[e],
            l.unit_stores() == words.den().len() && forall|g: int|
                0 <= g < words.den().len() ==> #[trigger] l.said(g) == words.den()[g],
            forall|k: int|
                0 <= k < inputs@.len() && !is_late(x.1, k) ==> #[trigger] values_are(
                    &l,
                    k,
                    inputs@[k],
                    env,
                ) && l.leaf_fits(k, inputs@[k].kind) && l.has_input(k, inputs@[k].picked_only),
    {
        let (runs, wait) = x;
        let (feed, token_aux_inputs) = own;
        let late = match wait {
            Some(x) => LateTokens::Wait(x),
            None => LateTokens::WithTheOthers,
        };
        let l = ListedBatch { batch, pages, words, feed, token_aux_inputs, inputs, runs, late };
        proof {
            reveal(input_runs_right);
            assert forall|x: int, r: int|
                0 <= x < inputs@.len() && !is_late(wait, x) && 0 <= r
                    < batch.requests@.len() implies l.run_fits_column(
                x,
                #[trigger] l.run_of(x, r),
                r,
            ) by {
                assert(run_right(
                    *batch,
                    inputs@[x],
                    env,
                    input_run_at(runs@, inputs@.len() as int, x, r),
                    r,
                ));
                reveal(run_right);
            }
            assert forall|x: int|
                0 <= x < inputs@.len() && !is_late(wait, x) implies #[trigger] values_are(
                &l,
                x,
                inputs@[x],
                env,
            ) && l.leaf_fits(x, inputs@[x].kind) by {
                assert forall|r: int| 0 <= r < batch.requests@.len() implies #[trigger] run_right(
                    *batch,
                    inputs@[x],
                    env,
                    l.run_of(x, r),
                    r,
                ) by {
                    assert(run_right(
                        *batch,
                        inputs@[x],
                        env,
                        input_run_at(runs@, inputs@.len() as int, x, r),
                        r,
                    ));
                }
                l.lemma_values(x, env);
            }
        }
        l
    }

    /// The input whose values are not there yet.
    pub closed spec fn late_input(&self) -> Option<usize> {
        match self.late {
            LateTokens::Wait(x) => Some(x),
            _ => None,
        }
    }

    /// The run of batched request `r` for input `x`.
    spec fn run_of(&self, x: int, r: int) -> RequestInputWords<'a> {
        match self.late {
            LateTokens::Came(y, words) if y == x => words@[r],
            _ => input_run_at(self.runs@, self.inputs@.len() as int, x, r),
        }
    }

    /// `run` has a number for each token of batched request `r` for which input `x` has a value,
    /// and each fits the input's column.
    spec fn run_fits_column(&self, x: int, run: RequestInputWords<'_>, r: int) -> bool {
        let (s, n) = (self.inputs@[x], steps_of(*self.batch, self.inputs@[x].picked_only, r).1);
        run.covers(n, s.elem_count as int) && run.numbers_fit_kind(s.kind, n, s.elem_count as int)
    }

    /// `run_of`, computed.
    fn run(&self, x: usize, r: usize) -> (l: RequestInputWords<'a>)
        requires
            self.wf() && x < self.inputs@.len() && r < self.batch.requests@.len(),
        ensures
            l == self.run_of(x as int, r as int),
    {
        if let LateTokens::Came(y, words) = self.late {
            if y == x {
                return words[r];
            }
        }
        proof {
            lemma_run_there(
                self.inputs@,
                self.runs@,
                self.batch.requests@.len() as int,
                x as int,
                r as int,
            );
            lemma_mul_nonnegative(r as int, self.inputs@.len() as int);
            assert(self.runs@.len() == vstd::slice::spec_slice_len(self.runs));
        }
        self.runs[r * self.inputs.len() + x]
    }

    /// Whether the values of input `x` are not there yet.
    fn waits(&self, x: usize) -> (r: bool)
        ensures
            r == is_late(self.late_input(), x as int),
    {
        match self.late {
            LateTokens::Wait(y) => y == x,
            _ => false,
        }
    }

    /// **The batched requests of the open block together with the late tokens**, a run for each.
    pub closed spec fn with_tokens(self, words: &'a [RequestInputWords<'a>]) -> ListedBatch<'a> {
        ListedBatch { late: LateTokens::Came(self.late_input()->Some_0, words), ..self }
    }

    /// How the plan writes each input.
    pub closed spec fn input_list(&self) -> Seq<LeafWriteSpec> {
        self.inputs@
    }

    /// The numbers of input `x` are what `env` says.
    proof fn lemma_values(&self, x: int, env: Env)
        requires
            0 <= x < self.inputs@.len(),
            forall|r: int|
                0 <= r < self.batch.requests@.len() ==> #[trigger] run_right(
                    *self.batch,
                    self.inputs@[x],
                    env,
                    self.run_of(x, r),
                    r,
                ),
        ensures
            values_are(self, x, self.inputs@[x], env),
            self.leaf_fits(x, self.inputs@[x].kind),
    {
        reveal(values_are);
        reveal(value_is);
        let (s, batch) = (self.inputs@[x], *self.batch);
        assert forall|r: int, i: int|
            0 <= r < batch.requests@.len() && steps_of(batch, s.picked_only, r).0 <= i < steps_of(
                batch,
                s.picked_only,
                r,
            ).0 + steps_of(batch, s.picked_only, r).1 implies #[trigger] value_is(
            self,
            x,
            s,
            env,
            r,
            i,
        ) by {
            let d = i - steps_of(batch, s.picked_only, r).0;
            assert(run_right(batch, s, env, self.run_of(x, r), r));
            reveal(run_right);
            assert(number_right(batch, s, env, self.run_of(x, r), r, d));
            reveal(number_right);
            assert forall|j: int| 0 <= j < s.elem_count implies #[trigger] self.leaf_at(
                x,
                r,
                i,
                j,
            ) as real == env[ValueId {
                step: StepId((batch.requests@[r].first + i) as nat),
                node: s.node.den(),
            }]->Ok_0[j] by {
                assert(self.leaf_at(x, r, i, j) == self.run_of(x, r).at(d, j));
            }
        }
    }
}

impl<'a> BatchSource for ListedBatch<'a> {
    closed spec fn batch(&self) -> Batch {
        *self.batch
    }

    closed spec fn pages(&self, e: int) -> BatchPages<'_> {
        self.pages@[e]
    }

    closed spec fn stores(&self) -> int {
        self.pages@.len() as int
    }

    closed spec fn said(&self, g: int) -> SpecUnitWords {
        self.words.den()[g]
    }

    closed spec fn unit_stores(&self) -> int {
        self.words.den().len() as int
    }

    closed spec fn fed(&self) -> Option<FeedGiven> {
        feed_said(self.feed)
    }

    closed spec fn token_aux_inputs(&self) -> Seq<TokenAuxiliaryInput> {
        self.token_aux_inputs@
    }

    closed spec fn wf(&self) -> bool {
        &&& self.batch.wf() && self.runs@.len() == self.batch.requests@.len() * self.inputs@.len()
        &&& self.late matches LateTokens::Came(_, words) ==> words@.len()
            == self.batch.requests@.len()
        &&& forall|x: int, r: int|
            0 <= x < self.inputs@.len() && !is_late(self.late_input(), x) && 0 <= r
                < self.batch.requests@.len() ==> self.run_fits_column(
                x,
                #[trigger] self.run_of(x, r),
                r,
            )
    }

    closed spec fn leaf_at(&self, x: int, s: int, i: int, j: int) -> int {
        self.run_of(x, s).at(i - steps_of(*self.batch, self.inputs@[x].picked_only, s).0, j)
    }

    closed spec fn leaf_elems(&self, x: int) -> int {
        self.inputs@[x].elem_count as int
    }

    closed spec fn leaf_fits(&self, x: int, k: WordKindData) -> bool {
        k == self.inputs@[x].kind
    }

    closed spec fn has_input(&self, x: int, picked: bool) -> bool {
        0 <= x < self.inputs@.len() && picked == self.inputs@[x].picked_only && !is_late(
            self.late_input(),
            x,
        )
    }

    proof fn lemma_batch_right(&self) {
    }

    fn store_count(&self) -> usize {
        self.pages.len()
    }

    fn lists_of_store(&self, e: usize) -> usize {
        self.pages[e].units.lists()
    }

    fn unit_store_count(&self) -> usize {
        self.words.count()
    }

    fn gives_input(&self, x: usize, picked: bool, j: usize, k: WordKindData) -> bool {
        x < self.inputs.len() && !self.waits(x) && self.inputs[x].picked_only == picked && j
            < self.inputs[x].elem_count && kind_eq(&self.inputs[x].kind, &k)
    }

    fn values_between(
        &self,
        x: usize,
        picked: bool,
        j: usize,
        range: (i64, i64),
        but_fed: bool,
    ) -> Result<(), Option<usize>> {
        let (lo, hi) = range;
        if x >= self.inputs.len() || self.waits(x) || j >= self.inputs[x].elem_count
            || self.inputs[x].picked_only != picked {
            return Err(None);
        }
        let ghost (batch, elems) = (*self.batch, self.inputs@[x as int].elem_count as int);
        let mut at: usize = 0;
        let mut r: usize = 0;
        proof {
            lemma_first_next(batch, picked, 0, batch.requests@.len() as int);
        }
        while r < self.batch.requests.len()
            invariant
                self.wf() && batch == *self.batch && r <= batch.requests@.len() && x
                    < self.inputs@.len() && j < elems && elems == self.inputs@[x as int].elem_count,
                picked == self.inputs@[x as int].picked_only && !is_late(
                    self.late_input(),
                    x as int,
                ) && at == first_of(batch, picked, r as int),
                forall|s: int, i: int|
                    0 <= s < r && steps_of(batch, picked, s).0 <= i < steps_of(batch, picked, s).0
                        + steps_of(batch, picked, s).1 ==> (but_fed && !picked && gpu_feeds(
                        self.fed(),
                        tokens_before(batch, s) + i,
                    )) || lo <= #[trigger] self.leaf_at(x as int, s, i, j as int) <= hi,
            decreases batch.requests@.len() - r,
        {
            let request = &self.batch.requests[r];
            proof {
                batch.lemma_batched_request_fits(r as int);
                lemma_first_next(batch, picked, r as int, batch.requests@.len() as int);
                assert(self.run_fits_column(x as int, self.run_of(x as int, r as int), r as int));
            }
            let many = if picked {
                request.outputs().1
            } else {
                request.count
            };
            let Some(end) = at.checked_add(many) else { return Err(Some(r)) };
            let run = self.run(x, r);
            let mut i: usize = if run.within(many, j, lo, hi, Ghost(elems)) {
                many
            } else {
                0
            };
            while i < many
                invariant
                    self.wf() && batch == *self.batch && i <= many && many == steps_of(
                        batch,
                        picked,
                        r as int,
                    ).1 && r < batch.requests@.len() && j < elems && run == self.run_of(
                        x as int,
                        r as int,
                    ),
                    run.covers(many as int, elems) && at == first_of(batch, picked, r as int) && at
                        + many <= usize::MAX && picked == self.inputs@[x as int].picked_only,
                    forall|k: int|
                        0 <= k < i ==> (but_fed && !picked && gpu_feeds(self.fed(), at + k)) || lo
                            <= #[trigger] run.at(k, j as int) <= hi,
                decreases many - i,
            {
                let v = run.number(i, j, Ghost(many as int), Ghost(elems));
                let of_gpu = but_fed && !picked && match &self.feed {
                    Some(f) => at + i < f.ups.len() && f.ups[at + i].is_some(),
                    None => false,
                };
                if !of_gpu && (v < lo || v > hi) {
                    return Err(Some(r));
                }
                i += 1;
            }
            proof {
                assert forall|s: int, i: int|
                    0 <= s < r + 1 && steps_of(batch, picked, s).0 <= i < steps_of(
                        batch,
                        picked,
                        s,
                    ).0 + steps_of(batch, picked, s).1 implies (but_fed && !picked && gpu_feeds(
                    self.fed(),
                    tokens_before(batch, s) + i,
                )) || lo <= #[trigger] self.leaf_at(x as int, s, i, j as int) <= hi by {
                    if s == r {
                        let k = i - steps_of(batch, picked, s).0;
                        assert(self.leaf_at(x as int, s, i, j as int) == run.at(k, j as int));
                    }
                }
            }
            at = end;
            r += 1;
        }
        Ok(())
    }

    fn request_count(&self) -> usize {
        self.batch.requests.len()
    }

    fn steps(&self, s: usize) -> (usize, usize) {
        let r = &self.batch.requests[s];
        (r.old, r.count)
    }

    fn outputs(&self, s: usize) -> (usize, usize) {
        self.batch.requests[s].outputs()
    }

    fn first_page(&self, e: usize, s: usize) -> u32 {
        let first = &self.pages[e].first;
        if s < first.len() {
            first[s]
        } else {
            0
        }
    }

    fn place(&self, e: usize, s: usize, cells: u32) -> (usize, u32) {
        let (old, c) = (self.batch.requests[s].old, cells as usize);
        let first = self.first_page(e, s) as usize;
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(old as int, c as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(c as int, first as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(c as int, old as int / c as int);
            vstd::arithmetic::div_mod::lemma_div_is_ordered(first * c, old as int, c as int);
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(first as int, c as int);
        }
        (old / c - first, (old % c) as u32)
    }

    fn units(&self, e: usize, s: usize) -> &[u32] {
        let u = &self.pages[e].units;
        if s < u.lists() {
            u.list(s)
        } else {
            &[]
        }
    }

    fn feed(&self) -> Option<TokenFeed<'_>> {
        self.feed
    }

    fn token_aux_inputs_exec(&self) -> &[TokenAuxiliaryInput] {
        self.token_aux_inputs
    }

    fn reads_of(&self, g: usize) -> &[RequestStateRead] {
        self.words.reads.row(g)
    }

    fn units_written_in(&self, g: usize) -> &[usize] {
        self.words.writes.row(g)
    }

    fn way(&self, s: usize) -> Option<usize> {
        self.batch.requests[s].way
    }

    fn request_cuts(&self, g: usize) -> &[usize] {
        self.words.cuts_table(g)
    }

    fn input_words(&self, x: usize, picked: bool, s: usize, at: usize) -> RequestInputWords<'_> {
        proof {
            assert(self.run_fits_column(x as int, self.run_of(x as int, s as int), s as int));
        }
        self.run(x, s)
    }
}

// ---------------------------------------------------------------- When the words come
/// **With the late tokens, the batched requests are still those of the open block**: they say the
/// same of every input but the late one, whose numbers are those of `words`.
pub proof fn lemma_tokens_came<'a>(
    batch: ListedBatch<'a>,
    x: usize,
    words: &'a [RequestInputWords<'a>],
    env: Env,
)
    requires
        batch.wf() && batch.late_input() == Some(x) && x < batch.input_list().len()
            && late_tokens_right(batch.batch(), batch.input_list()[x as int], env, words@),
    ensures
        ({
            let r = batch.with_tokens(words);
            &&& r.wf() && r.late_input() is None && r.input_list() == batch.input_list()
                && batches_alike(&batch, &r, x as int)
            &&& values_are(&r, x as int, batch.input_list()[x as int], env)
        }),
{
    let r = batch.with_tokens(words);
    reveal(late_tokens_right);
    assert forall|y: int, k: int|
        0 <= y < r.inputs@.len() && !is_late(r.late_input(), y) && 0 <= k
            < r.batch.requests@.len() implies r.run_fits_column(
        y,
        #[trigger] r.run_of(y, k),
        k,
    ) by {
        if y == x {
            assert(run_right(*r.batch, r.inputs@[y], env, words@[k], k));
            reveal(run_right);
        } else {
            assert(batch.run_fits_column(y, batch.run_of(y, k), k));
        }
    }
    r.lemma_values(x as int, env);
    assert(batches_alike(&batch, &r, x as int)) by {
        reveal(batches_alike);
        assert forall|y: int| y != x implies #[trigger] input_alike(&batch, &r, (y, y)) by {
            reveal(input_alike);
            assert forall|k: int| #[trigger] r.run_of(y, k) == batch.run_of(y, k) by {}
        }
    }
}

/// The late tokens are the runs of a batch with one input.
pub proof fn lemma_late_tokens_one_input(
    batch: Batch,
    inputs: Seq<LeafWriteSpec>,
    env: Env,
    words: Seq<RequestInputWords<'_>>,
)
    requires
        inputs.len() == 1 && late_tokens_right(batch, inputs[0], env, words),
    ensures
        input_runs_right(batch, inputs, None, env, words),
{
    reveal(late_tokens_right);
    reveal(input_runs_right);
    assert forall|r: int, x: int|
        0 <= r < batch.requests@.len() && 0 <= x < 1 implies #[trigger] run_right(
        batch,
        inputs[x],
        env,
        input_run_at(words, 1, x, r),
        r,
    ) by {
        assert(run_right(batch, inputs[0], env, words[r], r));
    }
}

/// **The late tokens alone, as a batch with one input**: what it says of that input, at place 0, is
/// what the open block's batch says of input `x` once it has the tokens.
pub proof fn lemma_late_tokens_alone<'a>(
    alone: ListedBatch<'a>,
    batch: ListedBatch<'a>,
    x: usize,
    words: &'a [RequestInputWords<'a>],
)
    requires
        alone.wf() && batch.wf() && batch.late_input() == Some(x) && x < batch.input_list().len()
            && alone.batch() == batch.batch(),
        alone.input_list() == seq![batch.input_list()[x as int]] && alone.is_of(words@),
    ensures
        input_alike(&alone, &batch.with_tokens(words), (0, x as int)),
{
    reveal(input_alike);
    let r = batch.with_tokens(words);
    assert forall|k: int| #[trigger] r.run_of(x as int, k) == alone.run_of(0, k) by {}
}

impl<'a> ListedBatch<'a> {
    /// Its runs are `runs`, and no input's tokens come late.
    pub closed spec fn is_of(&self, runs: Seq<RequestInputWords<'a>>) -> bool {
        self.runs@ == runs && self.late is WithTheOthers
    }
}

} // verus!
