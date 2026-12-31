//! **The relation "later than" between sessions is an order**: a session is later than itself
//! (`lemma_grew_same`), and the relation is transitive (`lemma_grew_trans`). A call of several
//! turns shows `ExecutionState::grew` turn by turn.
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
use coral_runtime_execution::session::path::calls::lemma_later_same;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::waited::{lemma_later_trans, lemma_prefix_trans};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_session_tables::lineage::LineageLog;
use coral_spec::execution::run::written::SubmittedInvocation;

verus! {

/// A longer list of records ran no fewer steps.
pub(super) proof fn lemma_ran_more(a: Seq<SubmittedInvocation>, b: Seq<SubmittedInvocation>)
    requires
        a.is_prefix_of(b),
    ensures
        steps_ran(a) <= steps_ran(b),
    decreases b.len(),
{
    if b.len() > a.len() {
        assert(a.is_prefix_of(b.drop_last())) by {
            assert(a =~= b.drop_last().subrange(0, a.len() as int));
        }
        lemma_ran_more(a, b.drop_last());
        reveal_with_fuel(steps_ran, 2);
    } else {
        assert(a =~= b);
    }
}

/// The relation is transitive for the lineage's requests.
proof fn lemma_reqs_trans(a: LineageLog, b: LineageLog, c: LineageLog)
    requires
        reqs_later(a, b),
        reqs_later(b, c),
    ensures
        reqs_later(a, c),
{
    reveal(reqs_later);
    assert forall|q: coral_spec::serving::request::ReqId| #[trigger]
        a.reqs.contains_key(q) implies c.reqs.contains_key(q) && c.reqs[q].input == a.reqs[q].input
        && c.reqs[q].resolved_seed == a.reqs[q].resolved_seed && (a.reqs[q].last is Some
        ==> c.reqs[q].last == a.reqs[q].last) by {
        assert(b.reqs.contains_key(q));
    }
}

/// It is transitive for the request table.
proof fn lemma_table_trans(a: RequestMap, b: RequestMap, c: RequestMap)
    requires
        requests_kept(a, b),
        requests_kept(b, c),
    ensures
        requests_kept(a, c),
{
    reveal(requests_kept);
    assert forall|q: coral_spec::serving::request::ReqId| #[trigger]
        a.contains_key(q) implies c.contains_key(q)
        && coral_runtime_plugin::plugin::step_rule::same_request(c[q], a[q]) && a[q].own.subset_of(
        c[q].own,
    ) by {
        assert(b.contains_key(q));
    }
}

/// It is transitive for what the steps took in.
proof fn lemma_took_trans(a: TookIn, b: TookIn, c: TookIn, n: nat, m: nat)
    requires
        took_later(a, b, n),
        took_later(b, c, m),
        n <= m,
    ensures
        took_later(a, c, n),
{
    reveal(took_later);
    assert forall|id: ValueId|
        #![trigger a.values.contains_key(id)]
        #![trigger c.values.contains_key(id)]
        #![trigger a.fed.contains(id)]
        #![trigger c.fed.contains(id)]
        id.step.0 < n implies {
        &&& a.values.contains_key(id) == c.values.contains_key(id)
        &&& a.values.contains_key(id) ==> a.values[id] == c.values[id]
        &&& a.fed.contains(id) == c.fed.contains(id)
    } by {
        assert(a.values.contains_key(id) == b.values.contains_key(id) && a.fed.contains(id)
            == b.fed.contains(id));
        assert(b.values.contains_key(id) == c.values.contains_key(id) && b.fed.contains(id)
            == c.fed.contains(id));
    }
}

/// **A session is later than itself.**
pub(super) proof fn lemma_grew_same<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        s.state_holds(),
    ensures
        s.grew(&s),
{
    let p = s.path.view();
    assert(path_state(p, s.path.startup().served().d())) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(p, s.path.startup().served().d());
    lemma_later_same(p);
    Emitter::lemma_extends_refl(&s.delivery.emitter());
    assert(reqs_later(s.handle.steps().requests(), s.handle.steps().requests())) by {
        reveal(reqs_later);
    }
    assert(requests_kept(s.table@, s.table@)) by {
        reveal(requests_kept);
    }
    assert(took_later(s.took@, s.took@, s.ran())) by {
        reveal(took_later);
    }
}

/// **A session that is later than a later one is later.**
pub(super) proof fn lemma_grew_trans<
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
        b.grew(&a),
        c.grew(&b),
    ensures
        c.grew(&a),
{
    let (p, q, r) = (a.path.view(), b.path.view(), c.path.view());
    lemma_later_trans(p, q, r);
    assert(a.ran() <= b.ran()) by {
        coral_runtime_execution::session::path::calls::given::lemma_later_parts(p, q);
        lemma_ran_more(p.lists.2, q.lists.2);
    }
    lemma_prefix_trans(
        a.handle.steps().step_graph().steps,
        b.handle.steps().step_graph().steps,
        c.handle.steps().step_graph().steps,
    );
    lemma_reqs_trans(
        a.handle.steps().requests(),
        b.handle.steps().requests(),
        c.handle.steps().requests(),
    );
    Emitter::lemma_extends_trans(
        &a.delivery.emitter(),
        &b.delivery.emitter(),
        &c.delivery.emitter(),
    );
    lemma_prefix_trans(a.delivery.history(), b.delivery.history(), c.delivery.history());
    lemma_table_trans(a.table@, b.table@, c.table@);
    lemma_took_trans(a.took@, b.took@, c.took@, a.ran(), b.ran());
    lemma_prefix_trans(a.reads.emitted(), b.reads.emitted(), c.reads.emitted());
    lemma_prefix_trans(a.kinds@, b.kinds@, c.kinds@);
}

} // verus!
