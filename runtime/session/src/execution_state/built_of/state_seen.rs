//! **What a session that holds its invariant is, for an example that looked at it**: its path's
//! state, its engine's clause, that the path goes on while the session does, and what it was opened
//! with.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::opened::leaf_shapes,
    coral_runtime_execution::session::opened_ok::{ctx_of, opened_ok},
    coral_runtime_execution::session::path::groups::{lemma_state, path_state},
    coral_runtime_execution::session::path::look::{lemma_later_lists, lemma_read_was_whole},
    coral_runtime_execution::session::pinned_ingress::loaded_weights,
    coral_runtime_execution::session::readouts::lemma_seen,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;

verus! {

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// The clauses that the example's run asks for.
    pub proof fn lemma_state_seen(self)
        requires
            self.holds(),
        ensures
            path_state(self.path, self.startup.d) && self.engine_right(),
            opened_ok::<B, K>(self.path.opened.0, self.path.opened.1, self.path.host.0)
                && self.path.opened.1.deployment == self.startup.d,
            !self.stopped ==> self.path.sides.live(),
    {
        reveal(clauses::numbers_right);
        lemma_state(self.path, self.startup.d);
    }
}

/// The parts that a look reads are the session's own fields.
pub(in crate::execution_state) proof fn lemma_parts_seen<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    ensures
        parts_of(s).path == s.path.view() && parts_of(s).own.reads == s.reads && parts_of(s).stopped
            == (s.fault is Some),
        parts_of(s).own.ghost_readouts().collected as nat == s.reads.collected() && parts_of(
            s,
        ).own.ghost_readouts().flights.len() == s.reads.flights().len(),
        parts_of(s).own.ghost_readouts().places == s.reads.places(),
{
    parts_of(s).own.lemma_reads();
    parts_of(s).own.lemma_places();
    lemma_seen(s.reads);
}

/// **What the parts of a session say of its startup** is what verified startup says of itself.
pub proof fn lemma_startup_seen<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    ensures
        ({
            let (x, o) = (parts_of(s), s.startup());
            let (v, rule, from) = (o.served(), o.step_rule(), o.opened_from());
            &&& x.path.opened.0 == o.spec_opened_plans() && x.path.load == loaded_weights(
                o.spec_opened_plans().spec_checked_checkpoint(),
                from.files,
            ) && x.path.host.0 == o.host_kernel()
            &&& x.path.opened.1 == ctx_of(
                v,
                from.load_plan,
                (R::links(rule.words()), leaf_shapes::<L::Ops, R>(rule, from.row_shape)),
            )
            &&& x.startup.d == v.d() && x.startup.raw == v.raw() && x.startup.pe == v.pe()
                && x.startup.rule == rule && x.startup.row_shape == from.row_shape
            &&& x.startup.plan == o.spec_opened_plans().spec_checked_checkpoint().plan()
                && x.startup.declared == declared_of::<L>(v.raw())
        }),
{
    s.path.lemma_view_opened();
}

/// **Later than a later state is later**, for a proof in another crate that puts several calls
/// together.
pub proof fn lemma_later_on<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: ExecutionState<'a, P, L, R, F, B, K, W>,
)
    requires
        b.grew(&a) && c.grew(&b),
    ensures
        c.grew(&a),
{
    super::super::grown::lemma_grew_trans(a, b, c);
}

/// **What a later state of the session still has**: the records with what each was submitted as,
/// and the host reads.
pub proof fn lemma_grew_seen<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(new: ExecutionState<'a, P, L, R, F, B, K, W>, old: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        new.grew(&old),
    ensures
        ({
            let (x, y) = (parts_of(old), parts_of(new));
            &&& x.kinds.is_prefix_of(y.kinds)
            &&& x.path.lists.0.is_prefix_of(y.path.lists.0) && x.path.lists.1.is_prefix_of(
                y.path.lists.1,
            ) && x.path.lists.2.is_prefix_of(y.path.lists.2)
        }),
{
    lemma_later_lists(old.path.view(), new.path.view());
}

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// **A host read returned as many bytes as its outbox has.**
    pub proof fn lemma_read_whole(self, q: int)
        requires
            self.holds() && !self.stopped,
            0 <= q < self.path.lists.1.len(),
        ensures
            ({
                let y = self.path.lists.1[q];
                &&& y.j < self.path.sides.hosts().len() && y.n
                    < self.path.sides.hosts()[y.j as int].ran().len()
                &&& self.path.sides.hosts()[y.j as int].ran()[y.n as int] matches HostWorkEntry::Read {
                    src,
                    bytes,
                } && src == y.src@ && bytes.len() == y.src.len()
            }),
    {
        self.lemma_state_seen();
        lemma_read_was_whole(self.path, self.startup.d, q);
    }
}

} // verus!
