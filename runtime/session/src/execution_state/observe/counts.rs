//! **Checks a record's counts of disagreement** ([`ExecutionState::counts_are_zero`]), once the
//! host has read the record and before any of its tokens is noted. Where several GPUs each make one
//! decision, they may decide differently, each rightly, and then their parts add up to no answer.
//! The plan counts the places where they differ, and the count lies after the step's tokens. A
//! count that is not 0 ends the session: what the record computed may lie in pages that a later
//! step reads.
use super::read::OutBytes;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::counted::{
    counts_seen, lemma_seen, read_zeros, zeros_read, zeros_there,
};
use coral_runtime_execution::session::readouts::counted::are_zero;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::read_bytes;
#[cfg(verus_keep_ghost)]
use super::super::proved::counts_seen::lemma_plan_of;

verus! {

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
    /// **The GPUs decided alike in record `last`, as `read` shows**: at each place where the plan
    /// has a count, the bytes that the host read are 0. A plan that compares nothing has no such
    /// place. If a plan compares and brought no bytes, this does not hold.
    #[verifier::opaque]
    pub(super) closed spec fn heard(&self, last: u64, read: Option<OutBytes>) -> bool {
        let (o, q) = (self.path.startup(), self.path.view().lists.2[last as int].plan as int);
        let xs = o.counts_v().places(q);
        &&& o.counts_v().right(o.served().raw(), o.served().pe(), o.spec_opened_plans()) && q
            < o.counts_v().plans_v()
        &&& xs.len() > 0 ==> (read matches Some(b) && zeros_there(b.bytes@, xs))
    }

    /// Whether `read`, which was read for record `last` of plan `q`, shows that the GPUs decided
    /// alike.
    pub(super) fn counts_are_zero(
        &self,
        q: usize,
        last: u64,
        read: &Option<OutBytes>,
        Ghost(was): Ghost<Self>,
    ) -> (r: bool)
        requires
            self.path.startup() == was.path.startup(),
            was.path.view().lists.2[last as int].plan == q,
        ensures
            r ==> was.heard(last, *read),
    {
        let counts = self.path.startup_ref().counts();
        proof {
            reveal(ExecutionState::heard);
        }
        if q >= counts.plans() {
            return false;
        }
        let xs = counts.of(q);
        match read {
            Some(b) => are_zero(b.bytes.as_slice(), xs),
            None => xs.is_empty(),
        }
    }

    /// **So its counts were seen** (`counts_seen`): the read is on the path's list, and it is the
    /// one read of the plan.
    pub(super) proof fn lemma_heard(&self, new: Self, w: Served, last: u64, read: Option<OutBytes>)
        requires
            self.holds() && self.is_run(w),
            last < self.path.view().lists.2.len(),
            self.heard(last, read),
            read matches Some(b) ==> self.read_out(new.path.view(), last, b),
            new.path.view().opened == self.path.view().opened,
        ensures
            counts_seen(new.session(), w, last as int),
    {
        reveal(ExecutionState::heard);
        let (o, k, p1) = (self.path.startup(), last as int, new.path.view());
        lemma_plan_of(self, w, k);
        self.path.lemma_view_opened();
        let q = self.path.view().lists.2[k].plan as int;
        let xs = o.counts_v().places(q);
        assert(q < o.served().raw().plans@.len()) by {
            reveal(coral_runtime_execution::session::startup::counts::PlanCounts::right);
        }
        o.counts_v().lemma_right_at(o.served().raw(), o.served().pe(), o.spec_opened_plans(), q);
        if xs.len() > 0 {
            let b = read->0;
            let n = b.at@ as int;
            self.lemma_read_there(p1, last, b);
            assert(0 <= n < p1.lists.1.len() && read_zeros(
                new.session(),
                k,
                p1.opened.0.spec_plans()[q].spec_plan_host_reads()[0].0 as int,
                xs,
                n,
            )) by {
                reveal(read_here);
                reveal(read_zeros);
            }
            lemma_seen(new.session(), w, k, xs, n);
        } else {
            lemma_seen(new.session(), w, k, xs, 0);
        }
    }
}

} // verus!
