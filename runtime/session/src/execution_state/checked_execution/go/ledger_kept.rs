//! **The ledger stays right** over a record: whose steps went, who still runs, and what is
//! nobody's.
use super::*;

verus! {

/// The batched requests that are written into the active requests change nothing in `ledger`.
pub(in crate::execution_state::checked_execution) proof fn lemma_ledger_same(
    a: Seq<ActiveRequest>,
    b: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
)
    requires
        ledger(a, lines) && same_active_requests(a, b),
    ensures
        ledger(b, lines),
{
    assert forall|s: int| 0 <= s < b.len() implies names_once(#[trigger] b[s], lines.row(s)) by {
        assert(same_active_request(a[s], b[s]) && names_once(a[s], lines.row(s)));
    }
}

/// **A record that went leaves each name once** (`ledger`). A round's step is new, and the prompt's
/// last step was a live one: the batched request named it as a parent, and a record that goes names
/// live steps alone. `l`: the active requests before the record and after it. `now`: their table
/// entries after it. `went`: the batched requests that were asked for, and the record.
pub(super) proof fn lemma_ledger_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    now: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    went: (Seq<NamedBatchedRequest>, SentInvocation),
)
    requires
        ledger(l.0, lines) && lines.inv() && lines.request_slots() == l.0.len() && order_right(
            lines.order(),
            l.0.len(),
        ) && takes.len() == lines.order().len(),
        c.form == lines.form() && c.form.apart && !c.form.words && names_prompt(c.edges@),
        all_may(l.0, lines, takes, takes.len() as int) && asked_of(l.0, lines, takes, c, went.0),
        active_requests_advanced(l.0, l.1, lines, takes, went.1) && lines_went(
            lines,
            now,
            takes,
            takes.len() as int,
        ),
        was.live_parents(went.0) && ExecutionState::new_names(&was, went.1.steps@)
            && went.1.steps@.len() == went.0.len(),
    ensures
        ledger(l.1, now),
{
    let (asked, x) = went;
    reveal(asked_of);
    reveal(active_requests_advanced);
    reveal(lines_went);
    reveal(ExecutionState::new_names);
    reveal(ExecutionState::live_parents);
    reveal(names_prompt);
    lines.lemma_order();
    assert(takes.take(takes.len() as int) =~= takes);
    let e = choose|k: int| 0 <= k < c.edges@.len() && (#[trigger] c.edges@[k]).1 is Prompt;
    assert forall|s: int| 0 <= s < l.1.len() implies names_once(#[trigger] l.1[s], now.row(s)) by {
        let (a, b, r) = (l.0[s], l.1[s], lines.row(s));
        assert(names_once(a, r));
        if runs(lines.order(), takes, s) {
            let p = choose|p: int|
                0 <= p < takes.len() && #[trigger] takes[p] > 0 && lines.order()[p] == s;
            let (n, k) = (takes[p], running(takes, p));
            lemma_running(takes, p, takes.len() as int);
            assert(r.live) by {
                assert(lines.row(lines.order()[p] as int).live);
            }
            assert(a.may(r, lines.tokens_of_slot(s).len(), n, lines.form()));
            assert(!has_proposed_tokens(r, n));
            assert(moved(a, b, false, x.steps@[k], ends_prompt(r, n, lines.form()), lines.form()));
            assert(stepped(r, now.row(s), n));
            let new = x.steps@[k].steps@;
            if r.old >= r.prompt && new.len() > 0 {
                assert(asks(a, r, n, k, c, asked[k]));
                assert(asked[k].parents@[e].1 == a.input);
                assert(was.step(asked[k].parents@[e].1) is Some);
                assert(was.step(x.steps@[k].steps@[new.len() - 1]) is None);
            }
        } else {
            assert(same_active_request(a, b) && now.row(s) == r);
        }
    }
}

/// Lending a plan's block submits nothing.
pub(in crate::execution_state::checked_execution) proof fn lemma_lent_submitted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(a: ExecutionState<'a, P, L, R, F, B, K, W>, b: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        b.only_lent(a),
    ensures
        b.submitted() == a.submitted() && steps_let_go(a, b) && waited(a, b),
{
    reveal(steps_let_go);
    lemma_pages_same(a.handle.pages());
    lemma_stores_same(a.own);
}

/// `nothing_new` holds of a session that did nothing.
pub(in crate::execution_state::checked_execution) proof fn lemma_nothing_new<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(a: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        a.holds(),
    ensures
        nothing_new(a, a),
{
    a.lemma_lent_none();
    reveal(nothing_new);
}

/// `running` grows with `p`: a batched request that runs has a smaller batch index than those after
/// it.
pub(super) proof fn lemma_running(takes: Seq<u32>, p: int, q: int)
    requires
        0 <= p <= q <= takes.len(),
    ensures
        0 <= running(takes, p) <= running(takes, q) <= q,
        p < q && takes[p] > 0 ==> running(takes, p) < running(takes, q),
    decreases q,
{
    reveal(running);
    if q > 0 {
        if p < q {
            lemma_running(takes, p, q - 1);
        } else {
            lemma_running(takes, p - 1, q - 1);
        }
    }
}

} // verus!
