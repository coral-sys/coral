//! **A record's integer parameters, all set by one function** ([`InvocationParams::of`]). The
//! plan's keys and facts count with them: how many batch tokens the record has, how many outputs it
//! gives, how many steps of its request come before it. With a count that is too small, a fact says
//! nothing of what lies past it. A count that is too large names steps that do not exist. So each
//! is read off the record itself.
//!
//! The plan verifier and verified startup find once for each plan which parameter is which count
//! ([`ParamNames`]). A parameter that is no count must have one value only, such as the number of
//! pages. Any other is refused at open by its number.
use super::record_keys::InvocationKeys;
#[cfg(verus_keep_ghost)]
use super::record_picks::output_count_before;
#[cfg(verus_keep_ghost)]
use super::rows_most::most_of;
use super::rows_most::BatchNumbers;
#[cfg(verus_keep_ghost)]
use crate::frame_names::last_step::InvocationBatch;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use crate::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{
    per_gpu_counts_hold, per_gpu_count_is, most_shard_tokens_in, shard_tokens,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ParamId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_nonnegative, lemma_mul_upper_bound};
use vstd::prelude::*;

pub use fault::ParamFault;

mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why a plan has no parameters for its records, or a record has none.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParamFault {
    /// This parameter may have several values, and it is no count that the engine knows for the
    /// plan's records.
    Unnamed(u64),
    /// This parameter cannot hold its count: the count is too large, or the parameter is also
    /// another count, with another value.
    Count(u64),
    /// The record is not of the plan's kind
    /// ([`InvocationKind`](crate::frame_names::kind::InvocationKind)).
    Kind,
}

} // verus!
}

verus! {

/// Which parameter of a plan is which count. A number past the plan's last parameter means that no
/// key or fact counts that.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ParamNames {
    /// The batch tokens, which are the steps of the record.
    pub steps: u64,
    /// The outputs that the batched requests give.
    pub picks: u64,
    /// The batched requests.
    pub batched_requests: u64,
    /// The steps of a request's input, for the step after it.
    pub input: u64,
    /// Whether there is a step before, on the edge between records: 1 or 0.
    pub back: u64,
    /// The request's buffer part, which is no count. No key of the plan names it, so verified
    /// startup's choice of it is no fact of the plan. A proof that a record keeps to its buffer
    /// part takes the parameter from the plan's own facts and compares it with this one. A plan
    /// with one buffer part may name none here.
    pub buffer_part: u64,
    /// The outputs that an earlier record left on the GPU for this one, on a plan with a feed
    /// table.
    pub prev: u64,
    /// The GPUs' own counts of tokens, where each GPU works on its own tokens of a record: the
    /// first parameter, and how many GPUs (`KeyParts::per_gpu_counts`).
    pub per_gpu_counts: (u64, u64),
    /// The most tokens that one GPU has of a record of this plan.
    pub each: i64,
}

/// If the parameters `ints` have `p`, its value is `x`.
// verus-lint: allow(no-new-open-spec): one entry of a map
pub open spec fn param_is(ints: IMap<ParamId, int>, p: u64, x: int) -> bool {
    ints.contains_key(ParamId(p as nat)) ==> ints[ParamId(p as nat)] == x
}

/// **The parameters `ints` count what the record of `batch` has.** For a record of a batch: its
/// steps, its batched requests and its outputs, which are `picks`; each GPU's own batch tokens, if
/// GPUs have some; and if it computes a value, the unit in which it leaves the value, which is then
/// `buffer_part`. For a record of one request: its
/// one step, the steps of the request's input, the step before, and the buffer part. A record that
/// takes the input in reads none of these steps, and its count of steps is the plan's own.
///
/// A count for which `n` has no parameter is compared with nothing, even if the plan has a
/// parameter for it with only one value. So a reader of a fact that a parameter bounds needs that
/// parameter's name in `n`.
#[verifier::opaque]
pub open spec fn rows_counted(
    n: ParamNames,
    ints: IMap<ParamId, int>,
    batch: InvocationBatch,
    picks: int,
    buffer_part: u32,
) -> bool {
    match batch {
        InvocationBatch::Tokens(b) => {
            &&& param_is(ints, n.steps, batch.steps().len() as int)
            &&& param_is(ints, n.batched_requests, b.len() as int)
            &&& param_is(ints, n.picks, picks)
            &&& param_is(ints, n.buffer_part, buffer_part as int)
            &&& per_gpu_counts_hold(
                n.per_gpu_counts,
                n.each as int,
                ints,
                batch.steps().len() as int,
            )
        },
        InvocationBatch::Last(r) => {
            &&& r.last is Some ==> param_is(ints, n.steps, 1)
            &&& param_is(ints, n.input, r.input.len() as int)
            &&& param_is(
                ints,
                n.back,
                if r.back is Some {
                    1
                } else {
                    0
                },
            )
            &&& param_is(ints, n.buffer_part, buffer_part as int)
        },
    }
}

/// How many outputs the record gives; 0 for a record of one request, whose plans count no outputs.
// verus-lint: allow(no-new-open-spec): a choice between a count and 0
pub open spec fn picks_of(keys: InvocationKeys<'_>) -> int {
    match keys {
        InvocationKeys::Tokens(b) => output_count_before(*b, b.requests@.len() as int),
        InvocationKeys::Last(_) => 0,
    }
}

/// `rows_counted` for a record that the engine holds as `keys`.
// verus-lint: allow(no-new-open-spec): rows_counted at the keys' rows
pub open spec fn counts_ok(
    n: ParamNames,
    ints: IMap<ParamId, int>,
    keys: InvocationKeys<'_>,
    buffer_part: u32,
) -> bool {
    rows_counted(n, ints, keys.den(), picks_of(keys), buffer_part)
}

impl ParamNames {
    /// **The parameters that the plans' keys `n` count with**, in a plan whose parameters have the
    /// ranges `params`: the most rows of one GPU is a number of the plan. No key counts the batched
    /// requests, the buffer part or the kept outputs, so those have none here.
    // verus-lint: allow(no-new-open-spec): one constructor
    pub open spec fn of_keys(n: KeyParts, params: Seq<(i64, i64)>) -> ParamNames {
        let (none, each) = (u64::MAX, most_shard_tokens_in(params, n.per_gpu_counts));
        ParamNames {
            steps: n.token_count_param,
            picks: n.picks,
            batched_requests: none,
            input: n.past.count,
            back: n.back.count,
            buffer_part: none,
            prev: none,
            per_gpu_counts: n.per_gpu_counts,
            each,
        }
    }

    /// The four counts that a key can have are in the parameters that the keys `n` count with.
    /// Giver: [`ParamNames::new`].
    // verus-lint: allow(no-new-open-spec): four comparisons
    pub open spec fn counts_keys(self, n: KeyParts) -> bool {
        self.steps == n.token_count_param && self.picks == n.picks && self.input == n.past.count
            && self.back == n.back.count
    }

    /// What the plan verifier found (`KeyParts`), with what verified startup found beside it: the
    /// parameter that bounds the batched request in the plan's facts, the one of the request's
    /// buffer part, and the one that counts the kept outputs (`FeedAt::prev`).
    pub fn new(
        parts: &KeyParts,
        batched_requests: Option<u64>,
        buffer_part: Option<u64>,
        prev: Option<u64>,
    ) -> (n: ParamNames)
        ensures
            n.counts_keys(*parts),
            batched_requests matches Some(p) ==> n.batched_requests == p,
            buffer_part matches Some(p) ==> n.buffer_part == p,
            buffer_part is None ==> n.buffer_part == u64::MAX,
            prev matches Some(p) ==> n.prev == p,
            n.per_gpu_counts == parts.per_gpu_counts && n.each == 0,
    {
        ParamNames {
            steps: parts.token_count_param,
            picks: parts.picks,
            batched_requests: batched_requests.unwrap_or(u64::MAX),
            input: parts.past.count,
            back: parts.back.count,
            buffer_part: buffer_part.unwrap_or(u64::MAX),
            prev: prev.unwrap_or(u64::MAX),
            per_gpu_counts: parts.per_gpu_counts,
            each: 0,
        }
    }

    /// These names in a plan whose parameters have the ranges `params`: the most rows that one GPU
    /// has is the most that the first GPU's own count may be.
    pub fn in_plan(self, params: &[(i64, i64)]) -> (n: ParamNames)
        ensures
            n == (ParamNames { each: most_shard_tokens_in(params@, self.per_gpu_counts), ..self }),
    {
        let own = self.per_gpu_counts.1 > 0 && self.per_gpu_counts.0 < params.len() as u64;
        ParamNames {
            each: if own {
                params[self.per_gpu_counts.0 as usize].1
            } else {
                0
            },
            ..self
        }
    }

    /// Whether each record of kind `kind` sets parameter `p`. A record that computes a value sets
    /// one number beside its counts: the unit in which it leaves the value.
    fn sets(&self, kind: InvocationKind, p: u64) -> bool {
        let own = p >= self.per_gpu_counts.0 && p - self.per_gpu_counts.0 < self.per_gpu_counts.1;
        let counts = p == self.steps || p == self.picks || p == self.batched_requests || p
            == self.prev || own;
        match kind {
            InvocationKind::TakesInput | InvocationKind::RunsStep => p == self.input || p
                == self.back || p == self.buffer_part,
            InvocationKind::TakesValue => counts || p == self.buffer_part,
            _ => counts,
        }
    }
}

/// The parameter of the request's buffer part, in a plan whose records run one request each: the
/// first that is no count and may have several values. A second such parameter is refused by
/// [`InvocationParams::open`].
pub fn buffer_part_param(ranges: &[(i64, i64)], names: &ParamNames) -> (p: Option<u64>) {
    let mut p: usize = 0;
    while p < ranges.len()
        decreases ranges@.len() - p,
    {
        let (lo, hi) = ranges[p];
        if lo != hi && !names.sets(InvocationKind::RunsStep, p as u64) {
            return Some(p as u64);
        }
        p += 1;
    }
    None
}

/// The record of `keys` is of kind `k`. The load record and a table update have no keys here.
// verus-lint: allow(no-new-open-spec): three cases of the keys
pub open spec fn of_kind(k: InvocationKind, keys: InvocationKeys<'_>) -> bool {
    match (k, keys) {
        (InvocationKind::Tokens | InvocationKind::TakesValue, InvocationKeys::Tokens(_)) => true,
        (InvocationKind::TakesInput, InvocationKeys::Last(e)) => e.den().last is None,
        (InvocationKind::RunsStep, InvocationKeys::Last(e)) => e.den().last is Some,
        _ => false,
    }
}

/// The parameters of a plan's invocations.
pub struct InvocationParams {
    /// Which parameter is which count.
    pub names: ParamNames,
    /// What the records are.
    pub kind: InvocationKind,
    /// The value of each parameter that no record sets, and the least one of the others.
    pub base: Vec<i64>,
}

/// Sets parameter `p` to the count `x`, if there is such a parameter.
fn put(v: &mut Vec<i64>, p: u64, x: usize)
    ensures
        final(v)@.len() == old(v)@.len(),
        forall|k: int| 0 <= k < old(v)@.len() && k != p ==> #[trigger] final(v)@[k] == old(v)@[k],
{
    if p < v.len() as u64 && x as u64 <= i64::MAX as u64 {
        v.set(p as usize, x as i64);
    }
}

/// Checks that parameter `p` is the count `x`, if there is such a parameter.
fn check(v: &[i64], p: u64, x: usize) -> (r: Result<(), ParamFault>)
    ensures
        r is Ok ==> param_is(ints_den(v@), p, x as int),
{
    if p < v.len() as u64 && (x as u64 > i64::MAX as u64 || v[p as usize] != x as i64) {
        return Err(ParamFault::Count(p));
    }
    Ok(())
}

/// `shard_tokens`: how many of `tokens` tokens GPU `q` has, with at most `each` a GPU.
fn compute_shard_tokens(tokens: usize, q: u64, each: i64) -> (r: usize)
    requires
        each >= 0,
    ensures
        r == shard_tokens(tokens as int, q as int, each as int),
{
    proof {
        lemma_mul_upper_bound(q as int, u64::MAX as int, each as int, i64::MAX as int);
        lemma_mul_nonnegative(q as int, each as int);
    }
    let from = q as i128 * each as i128;
    let left = tokens as i128 - from;
    if left <= 0 {
        0
    } else if left < each as i128 {
        left as usize
    } else {
        each as usize
    }
}

/// Puts each GPU's own count of `tokens` tokens at its parameter.
fn put_own(v: &mut Vec<i64>, n: &ParamNames, tokens: usize)
    requires
        n.each >= 0,
    ensures
        final(v)@.len() == old(v)@.len(),
{
    let mut q: u64 = 0;
    while q < n.per_gpu_counts.1 && n.per_gpu_counts.0 <= u64::MAX - q && n.per_gpu_counts.0 + q
        < v.len() as u64
        invariant
            n.each >= 0,
            v@.len() == old(v)@.len(),
        decreases n.per_gpu_counts.1 - q,
    {
        put(v, n.per_gpu_counts.0 + q, compute_shard_tokens(tokens, q, n.each));
        q += 1;
    }
}

/// Each GPU's own count is the one of `tokens` tokens.
fn check_own(v: &[i64], n: &ParamNames, tokens: usize) -> (r: Result<(), ParamFault>)
    requires
        n.each >= 0,
    ensures
        r is Ok ==> per_gpu_counts_hold(
            n.per_gpu_counts,
            n.each as int,
            ints_den(v@),
            tokens as int,
        ),
{
    let mut q: u64 = 0;
    while q < n.per_gpu_counts.1 && n.per_gpu_counts.0 <= u64::MAX - q && n.per_gpu_counts.0 + q
        < v.len() as u64
        invariant
            n.each >= 0,
            q <= n.per_gpu_counts.1,
            forall|x: int|
                0 <= x < q ==> #[trigger] per_gpu_count_is(
                    n.per_gpu_counts,
                    n.each as int,
                    ints_den(v@),
                    tokens as int,
                    x,
                ),
        decreases n.per_gpu_counts.1 - q,
    {
        check(v, n.per_gpu_counts.0 + q, compute_shard_tokens(tokens, q, n.each))?;
        q += 1;
    }
    proof {
        reveal(per_gpu_counts_hold);
    }
    Ok(())
}

impl InvocationParams {
    /// Reads the parameters of a plan off its frame, where parameter `p` may be from `ranges[p].0`
    /// to `ranges[p].1`. A parameter that is no count and has more than one value is refused.
    pub fn open(ranges: &[(i64, i64)], names: ParamNames, kind: InvocationKind) -> (r: Result<
        InvocationParams,
        ParamFault,
    >)
        ensures
            r matches Ok(x) ==> x.names == names && x.kind == kind && x.base@.len() == ranges@.len()
                && forall|p: int| 0 <= p < ranges@.len() ==> #[trigger] x.base@[p] == ranges@[p].0,
    {
        let mut base: Vec<i64> = Vec::with_capacity(ranges.len());
        let mut p: usize = 0;
        while p < ranges.len()
            invariant
                p <= ranges@.len(),
                base@.len() == p,
                forall|k: int| 0 <= k < p ==> #[trigger] base@[k] == ranges@[k].0,
            decreases ranges@.len() - p,
        {
            let (lo, hi) = ranges[p];
            if lo != hi && !names.sets(kind, p as u64) {
                return Err(ParamFault::Unnamed(p as u64));
            }
            base.push(lo);
            p += 1;
        }
        Ok(InvocationParams { names, kind, base })
    }

    /// **The parameters of the record of `keys`**. Its request has buffer part `buffer_part`, if
    /// the plan has a parameter for that, and the record finds `kept` outputs on the GPU. `most`
    /// has the totals of a batch. Each count is put in its place, and all are compared at the end,
    /// so a parameter that is two counts is refused where they differ. Whether each value is in the
    /// plan's range is the frame's check (`frame_of`).
    pub fn of(
        &self,
        keys: &InvocationKeys<'_>,
        most: &BatchNumbers,
        buffer_part: u32,
        kept: usize,
    ) -> (r: Result<Vec<i64>, ParamFault>)
        requires
            keys.wf() && (*keys matches InvocationKeys::Tokens(b) ==> most_of(*most, *b)),
        ensures
            r matches Ok(v) ==> v@.len() == self.base@.len() && of_kind(self.kind, *keys)
                && counts_ok(self.names, ints_den(v@), *keys, buffer_part),
            r matches Ok(v) ==> *keys is Tokens ==> param_is(
                ints_den(v@),
                self.names.prev,
                kept as int,
            ),
    {
        let n = &self.names;
        let mut v: Vec<i64> = Vec::with_capacity(self.base.len());
        let mut p: usize = 0;
        while p < self.base.len()
            invariant
                p <= self.base@.len(),
                v@.len() == p,
            decreases self.base@.len() - p,
        {
            v.push(self.base[p]);
            p += 1;
        }
        match keys {
            InvocationKeys::Tokens(_) => {
                if !matches!(self.kind, InvocationKind::Tokens | InvocationKind::TakesValue) {
                    return Err(ParamFault::Kind);
                }
                if n.each < 0 {
                    return Err(ParamFault::Count(n.per_gpu_counts.0));
                }
                let (steps, requests, picks) = (most.steps, most.requests, most.outputs);
                put_own(&mut v, n, steps);
                put(&mut v, n.steps, steps);
                put(&mut v, n.batched_requests, requests);
                put(&mut v, n.picks, picks);
                put(&mut v, n.prev, kept);
                put(&mut v, n.buffer_part, buffer_part as usize);
                check(v.as_slice(), n.buffer_part, buffer_part as usize)?;
                check(v.as_slice(), n.steps, steps)?;
                check(v.as_slice(), n.batched_requests, requests)?;
                check(v.as_slice(), n.picks, picks)?;
                check(v.as_slice(), n.prev, kept)?;
                check_own(v.as_slice(), n, steps)?;
                proof {
                    reveal(most_of);
                    lemma_steps_counted(*keys->Tokens_0);
                }
            },
            InvocationKeys::Last(e) => {
                let right = match self.kind {
                    InvocationKind::TakesInput => e.takes_input,
                    InvocationKind::RunsStep => !e.takes_input,
                    _ => false,
                };
                if !right {
                    return Err(ParamFault::Kind);
                }
                let back: usize = if e.back.is_some() {
                    1
                } else {
                    0
                };
                put(&mut v, n.input, e.input_tokens);
                put(&mut v, n.back, back);
                put(&mut v, n.buffer_part, buffer_part as usize);
                check(v.as_slice(), n.input, e.input_tokens)?;
                check(v.as_slice(), n.back, back)?;
                check(v.as_slice(), n.buffer_part, buffer_part as usize)?;
                if !e.takes_input {
                    check(v.as_slice(), n.steps, 1)?;
                }
                proof {
                    reveal(super::record_keys::OneRequestEntry::wf);
                }
            },
        }
        proof {
            reveal(rows_counted);
        }
        Ok(v)
    }
}

/// A batch runs as many steps as it has tokens.
proof fn lemma_steps_counted(b: Batch)
    ensures
        InvocationKeys::Tokens(&b).steps().len() == crate::frame_names::first_token_index(
            b.den(),
            b.requests@.len() as int,
        ),
        b.den().len() == b.requests@.len(),
{
    b.lemma_batch();
    crate::frame_names::lemma_batch_len(b.den(), b.requests@.len() as int);
}

} // verus!
/// The parameters of a plan that runs batches, for a test that has no plan.
#[cfg(test)]
pub(super) fn token_params(ranges: &[(i64, i64)], names: ParamNames) -> InvocationParams {
    InvocationParams::open(ranges, names, InvocationKind::Tokens)
        .unwrap_or_else(|e| panic!("{e:?}"))
}

#[cfg(test)]
mod tests {
    use super::super::record_keys::OneRequestEntry;
    use super::super::rows_most::counted;
    use super::*;
    use crate::batch::{Batch, BatchEntry, OutputSteps};

    const NONE: u64 = u64::MAX;

    /// Parameters: 0 the pages, 1 the batch tokens, 2 the batched requests, 3 the outputs.
    const TOKENS: ParamNames = ParamNames {
        steps: 1,
        picks: 3,
        batched_requests: 2,
        input: NONE,
        back: NONE,
        buffer_part: NONE,
        prev: NONE,
        per_gpu_counts: (NONE, 0),
        each: 0,
    };
    const RANGES: [(i64, i64); 4] = [(64, 64), (1, 32), (1, 8), (0, 8)];

    /// Parameters: 0 the steps of the record, always 1; 1 the input's steps; 2 the step before; 3
    /// the buffer part.
    const ONE: ParamNames = ParamNames {
        steps: 0,
        picks: NONE,
        batched_requests: NONE,
        input: 1,
        back: 2,
        buffer_part: 3,
        prev: NONE,
        per_gpu_counts: (NONE, 0),
        each: 0,
    };

    /// A batch from pairs: how many steps each batched request runs, and whether it gives an
    /// output.
    fn batch(requests: &[(usize, bool)]) -> Batch {
        let request = |(count, emits): &(usize, bool)| BatchEntry {
            old: 0,
            first: 1,
            count: *count,
            gives: OutputSteps::last(*count, *emits),
            way: None,
            chain: Ghost::assume_new(),
        };
        Batch {
            requests: requests.iter().map(request).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        }
    }

    fn one(takes_input: bool, back: Option<usize>) -> OneRequestEntry {
        OneRequestEntry {
            first: 9,
            input_tokens: 5,
            takes_input,
            back,
            den: Ghost::assume_new(),
            load: Ghost::assume_new(),
        }
    }

    /// The parameters of a record of the batch `b`, with the totals counted from it.
    fn of_token_record(p: &InvocationParams, b: &Batch) -> Result<Vec<i64>, ParamFault> {
        p.of(&InvocationKeys::Tokens(b), &counted(&b.requests), 0, 0)
    }

    #[test]
    fn a_batch_sets_its_three_counts() {
        let p = InvocationParams::open(&RANGES, TOKENS, InvocationKind::Tokens)
            .ok()
            .unwrap();
        let b = batch(&[(4, true), (3, false), (1, true)]);
        assert_eq!(of_token_record(&p, &b), Ok(vec![64, 8, 3, 2]));
        assert_eq!(
            p.of(
                &InvocationKeys::Last(&one(false, None)),
                &BatchNumbers::none(),
                0,
                0
            ),
            Err(ParamFault::Kind)
        );
    }

    #[test]
    fn each_gpu_counts_its_own_rows() {
        // Four GPUs of 128 tokens each, whose counts are the parameters from 4 on.
        let ranges: Vec<(i64, i64)> = [(64, 64), (1, 512), (1, 512), (0, 512)]
            .into_iter()
            .chain([(0, 128); 4])
            .collect();
        let names = ParamNames {
            per_gpu_counts: (4, 4),
            each: 128,
            ..TOKENS
        };
        let p = InvocationParams::open(&ranges, names, InvocationKind::Tokens)
            .ok()
            .unwrap();
        let own =
            |tokens: usize| of_token_record(&p, &batch(&[(tokens, true)])).map(|v| v[4..].to_vec());
        assert_eq!(own(300), Ok(vec![128, 128, 44, 0]));
        assert_eq!(own(128), Ok(vec![128, 0, 0, 0]));
        assert_eq!(own(1), Ok(vec![1, 0, 0, 0]));
        assert_eq!(own(512), Ok(vec![128, 128, 128, 128]));
        // A count that is the picks' too, which differ from the first GPU's tokens.
        let ranges = [&ranges[..3], &[(0, 0)], &ranges[4..]].concat();
        let twice = ParamNames { picks: 4, ..names };
        let p = InvocationParams::open(&ranges, twice, InvocationKind::Tokens)
            .ok()
            .unwrap();
        assert_eq!(
            of_token_record(&p, &batch(&[(300, true)])),
            Err(ParamFault::Count(4))
        );
    }

    #[test]
    fn a_record_of_one_request_sets_its_own() {
        let ranges = [(1, 1), (1, 9), (0, 1), (0, 2)];
        let p = InvocationParams::open(&ranges, ONE, InvocationKind::TakesInput)
            .ok()
            .unwrap();
        assert_eq!(
            p.of(
                &InvocationKeys::Last(&one(true, None)),
                &BatchNumbers::none(),
                2,
                0
            ),
            Ok(vec![1, 5, 0, 2])
        );
        // A step on the plan for the input, and below the input on the plan for the step.
        assert_eq!(
            p.of(
                &InvocationKeys::Last(&one(false, None)),
                &BatchNumbers::none(),
                2,
                0
            ),
            Err(ParamFault::Kind)
        );
        let p = InvocationParams::open(&ranges, ONE, InvocationKind::RunsStep)
            .ok()
            .unwrap();
        assert_eq!(
            p.of(
                &InvocationKeys::Last(&one(true, None)),
                &BatchNumbers::none(),
                2,
                0
            ),
            Err(ParamFault::Kind)
        );
        assert_eq!(
            p.of(
                &InvocationKeys::Last(&one(false, None)),
                &BatchNumbers::none(),
                2,
                0
            ),
            Ok(vec![1, 5, 0, 2])
        );
        assert_eq!(
            p.of(
                &InvocationKeys::Last(&one(false, Some(8))),
                &BatchNumbers::none(),
                2,
                0
            ),
            Ok(vec![1, 5, 1, 2])
        );
        assert_eq!(
            of_token_record(&p, &batch(&[(1, true)])),
            Err(ParamFault::Kind)
        );
        // A plan for records of two steps: its count of steps is not the record's one step.
        let p = InvocationParams::open(
            &[(2, 2), (1, 9), (0, 1), (0, 2)],
            ONE,
            InvocationKind::RunsStep,
        )
        .ok()
        .unwrap();
        assert_eq!(
            p.of(
                &InvocationKeys::Last(&one(false, None)),
                &BatchNumbers::none(),
                2,
                0
            ),
            Err(ParamFault::Count(0))
        );
    }

    #[test]
    fn the_buffer_part_is_the_one_parameter_that_is_no_count() {
        let unknown = ParamNames {
            buffer_part: NONE,
            ..ONE
        };
        assert_eq!(
            buffer_part_param(&[(1, 1), (1, 9), (0, 1), (0, 2)], &unknown),
            Some(3)
        );
        // One buffer part only: its parameter has one value.
        assert_eq!(
            buffer_part_param(&[(1, 1), (1, 9), (0, 1), (0, 0)], &unknown),
            None
        );
        // A fifth parameter with several values is not the buffer part, and is refused.
        let ranges = [(1, 1), (1, 9), (0, 1), (0, 2), (0, 7)];
        assert_eq!(
            InvocationParams::open(&ranges, ONE, InvocationKind::RunsStep).err(),
            Some(ParamFault::Unnamed(4))
        );
    }

    #[test]
    fn a_parameter_that_is_no_count_has_one_value() {
        let mut ranges = RANGES;
        ranges[0] = (1, 64);
        assert_eq!(
            InvocationParams::open(&ranges, TOKENS, InvocationKind::Tokens).err(),
            Some(ParamFault::Unnamed(0))
        );
        // The names do not say which parameter is the buffer part.
        let ranges = [(1, 1), (1, 9), (0, 1), (0, 2)];
        assert_eq!(
            InvocationParams::open(
                &ranges,
                ParamNames {
                    buffer_part: NONE,
                    ..ONE
                },
                InvocationKind::RunsStep
            )
            .err(),
            Some(ParamFault::Unnamed(3))
        );
    }

    #[test]
    fn a_parameter_that_is_two_counts_is_refused_where_they_differ() {
        let p = InvocationParams::open(
            &RANGES[..3],
            ParamNames {
                batched_requests: 1,
                picks: 2,
                ..TOKENS
            },
            InvocationKind::Tokens,
        )
        .ok()
        .unwrap();
        assert_eq!(
            of_token_record(&p, &batch(&[(1, true), (1, true)])),
            Ok(vec![64, 2, 2])
        );
        assert_eq!(
            of_token_record(&p, &batch(&[(2, true)])),
            Err(ParamFault::Count(1))
        );
    }
}
