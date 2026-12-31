//! **Which outputs of requests that are over are no fault** ([`Readouts::valid_ended_outputs`]).
//! `observe` drops these outputs, since nobody waits for them. It checks each one first, so that
//! whoever keeps the pages that such a request read knows whether the output speaks against them.
use super::*;
use crate::session::control::OpList;
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;

verus! {

/// Output `place` of record `record` waits in `x`, its request is over, and its value is one of
/// `valid`.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn good_over(
    x: Readouts,
    live: spec_fn(ReqId) -> bool,
    valid: ISet<TensorDataV>,
    record: u64,
    place: u64,
) -> bool {
    &&& x.number_at_place(record, place as nat) matches Some(n)
    &&& x.output(n) matches Some(o) && !live(o.note.req) && valid.contains(o.out@)
}

impl Readouts {
    /// **The outputs that wait for a request that is over and that the step rule accepts**
    /// (`StepRule::valid`), each by its record and its place in it. An output whose name `readback`
    /// used up is not listed.
    pub fn valid_ended_outputs<O: OpList, R: StepRule<O>, W>(
        &self,
        emit: &Emitter<R::ReqState, W>,
        rule: &R,
    ) -> (v: Vec<(u64, u64)>)
        requires
            readouts_holds(*self),
            forall|i: int| 0 <= i < self.ready().len() ==> (#[trigger] self.ready()[i]).out@.wf(),
        ensures
            forall|i: int|
                0 <= i < v@.len() ==> good_over(
                    *self,
                    |q: ReqId| emit.request_is_served(q),
                    rule.valid_set(),
                    (#[trigger] v@[i]).0,
                    v@[i].1,
                ),
    {
        let mut v: Vec<(u64, u64)> = Vec::new();
        let ghost live = |q: ReqId| emit.request_is_served(q);
        let mut i: usize = 0;
        while i < self.pending.len()
            invariant
                readouts_holds(*self) && live == (|q: ReqId| emit.request_is_served(q)),
                forall|j: int|
                    0 <= j < self.ready().len() ==> (#[trigger] self.ready()[j]).out@.wf(),
                i <= self.pending@.len(),
                forall|j: int|
                    0 <= j < v@.len() ==> good_over(
                        *self,
                        live,
                        rule.valid_set(),
                        (#[trigger] v@[j]).0,
                        v@[j].1,
                    ),
            decreases self.pending@.len() - i,
        {
            let mut k: usize = 0;
            while k < self.pending[i].numbers.len()
                invariant
                    readouts_holds(*self) && live == (|q: ReqId| emit.request_is_served(q)),
                    forall|j: int|
                        0 <= j < self.ready().len() ==> (#[trigger] self.ready()[j]).out@.wf(),
                    i < self.pending@.len() && k <= self.pending@[i as int].numbers@.len(),
                    forall|j: int|
                        0 <= j < v@.len() ==> good_over(
                            *self,
                            live,
                            rule.valid_set(),
                            (#[trigger] v@[j]).0,
                            v@[j].1,
                        ),
                decreases self.pending@[i as int].numbers@.len() - k,
            {
                if self.over_and_good(i, k, emit, rule) {
                    v.push((self.pending[i].record, k as u64));
                }
                k += 1;
            }
            i += 1;
        }
        v
    }

    /// If `true`, output `place` of record `record` is such an output.
    pub fn is_good_over<O: OpList, R: StepRule<O>, W>(
        &self,
        record: u64,
        place: u64,
        emit: &Emitter<R::ReqState, W>,
        rule: &R,
    ) -> (b: bool)
        requires
            readouts_holds(*self),
            forall|i: int| 0 <= i < self.ready().len() ==> (#[trigger] self.ready()[i]).out@.wf(),
        ensures
            b ==> good_over(
                *self,
                |q: ReqId| emit.request_is_served(q),
                rule.valid_set(),
                record,
                place,
            ),
    {
        match self.names_of(record) {
            Some(i) => place < self.pending[i].numbers.len() as u64 && self.over_and_good(
                i,
                place as usize,
                emit,
                rule,
            ),
            None => false,
        }
    }

    /// If `true`, name `k` of entry `i` is of such an output.
    fn over_and_good<O: OpList, R: StepRule<O>, W>(
        &self,
        i: usize,
        k: usize,
        emit: &Emitter<R::ReqState, W>,
        rule: &R,
    ) -> (b: bool)
        requires
            readouts_holds(*self),
            forall|j: int| 0 <= j < self.ready().len() ==> (#[trigger] self.ready()[j]).out@.wf(),
            i < self.pending@.len() && k < self.pending@[i as int].numbers@.len(),
        ensures
            b ==> good_over(
                *self,
                |q: ReqId| emit.request_is_served(q),
                rule.valid_set(),
                self.pending@[i as int].record,
                k as u64,
            ),
    {
        proof {
            reveal(readouts_holds);
            reveal(pending_right);
            reveal(numbers_fit);
            lemma_number_in(self.pending@, i as int, k as nat);
        }
        let Some(n) = self.pending[i].numbers[k] else {
            return false;
        };
        let Some(at) = self.places.get(&n) else {
            return false;
        };
        let x = &self.ready[*at].out;
        proof {
            assert(self.ready()[*at as int] == *x);
        }
        if emit.is_live(&x.note.req) {
            return false;
        }
        rule.valid(&x.out.as_ref())
    }
}

} // verus!
