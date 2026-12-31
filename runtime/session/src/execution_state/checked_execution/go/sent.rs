//! **The two ends of a record that goes** (`CheckedExecution::go`): its batched requests stand in
//! the request slots before it is sent, and what went is written down after it.
use super::*;

verus! {

/// The batched requests in the request slots `now` are those that were looked up, `of.0`, but for
/// the tokens of those that waited for one (`of.1`).
#[verifier::opaque]
pub(super) open spec fn rows_looked(
    now: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    of: (Seq<NamedBatchedRequest>, Seq<bool>),
) -> bool {
    forall|p: int|
        0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> {
            let (x, k) = (now[lines.order()[p] as int].upcoming.row(), running(takes, p));
            x == (NamedBatchedRequest { take: x.take, ..of.0[k] }) && (!of.1[k] ==> x == of.0[k])
        }
}

/// Puts the batched requests of the record into the request slots, as these ask for them. Those
/// that were looked up (`early`) stand there already, but for their tokens. Without `early` each is
/// written.
pub(super) fn rows_there<L: SessionLibrary>(
    takes: &[u32],
    lines: &RequestSlotTable<()>,
    active_requests: &mut Vec<ActiveRequest>,
    marks: &mut Vec<u32>,
    c: &StepEdges,
    early: &Option<Early<L>>,
    Ghost(looked): Ghost<Seq<NamedBatchedRequest>>,
)
    requires
        lines.inv() && order_right(lines.order(), old(active_requests)@.len()) && takes@.len()
            == lines.order().len() && lines.request_slots() == old(active_requests)@.len() && c.page
            > 0 && c.form == lines.form(),
        all_may(old(active_requests)@, *lines, takes@, takes@.len() as int),
        early matches Some(e) ==> last_tokens_known(
            old(active_requests)@,
            *lines,
            takes@,
            takes@.len() as int,
        ) && batched_requests_stand(old(active_requests)@, *lines, takes@, *c, looked, e.fed@),
    ensures
        same_active_requests(old(active_requests)@, final(active_requests)@),
        all_asked(
            old(active_requests)@,
            *lines,
            takes@,
            *c,
            final(active_requests)@,
            takes@.len() as int,
        ),
        early matches Some(e) ==> rows_looked(
            final(active_requests)@,
            *lines,
            takes@,
            (looked, e.fed@),
        ),
{
    if let Some(e) = early {
        name_tokens(takes, lines, active_requests, Ghost(*c), Ghost((looked, e.fed@)));
        proof {
            reveal(rows_looked);
        }
    } else {
        write_batched_requests(takes, lines, active_requests, marks, c, false);
    }
}

/// The batched requests that are lent are what the request slots ask for, and what was looked up of
/// them is still right for them. `s`: the session, the one in which they were looked up, and the
/// batched requests as they were then. `xs`: the active requests before their batched requests were
/// written or got their tokens, and after. `lent`: the batched requests, the request slots of those
/// that were looked up, and the request slots of these.
pub(super) proof fn lemma_lent_asked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: (
        ExecutionState<'a, P, L, R, F, B, K, W>,
        ExecutionState<'a, P, L, R, F, B, K, W>,
        Seq<NamedBatchedRequest>,
    ),
    xs: (Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    lent: (Seq<&NamedBatchedRequest>, Seq<u16>, Seq<u16>),
    early: Option<Early<L>>,
)
    requires
        all_asked(xs.0, lines, takes, c, xs.1, takes.len() as int) && all_may(
            xs.0,
            lines,
            takes,
            takes.len() as int,
        ),
        lent.0.len() == running(takes, takes.len() as int),
        forall|p: int|
            0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> {
                let k = running(takes, p);
                0 <= k < lent.0.len() && *lent.0[k] == xs.1[lines.order()[p] as int].upcoming.row()
            },
        on_stand(lines.order(), takes, lent.2),
        early matches Some(e) ==> {
            &&& s.0.holds() && s.1.early_right(s.2, lent.1, e) && waited(s.1, s.0)
            &&& batched_requests_stand(xs.0, lines, takes, c, s.2, e.fed@) && rows_looked(
                xs.1,
                lines,
                takes,
                (s.2, e.fed@),
            ) && on_stand(lines.order(), takes, lent.1)
        },
    ensures
        asked_of(xs.0, lines, takes, c, asked(lent.0)) && asked(lent.0).len() == lent.0.len(),
        forall|k: int| 0 <= k < lent.0.len() ==> few_tokens(#[trigger] asked(lent.0)[k]),
        early matches Some(e) ==> s.0.early_right(asked(lent.0), lent.2, e),
{
    let requests = asked(lent.0);
    assert forall|p: int| 0 <= p < takes.len() && #[trigger] takes[p] > 0 implies requests[running(
        takes,
        p,
    )] == xs.1[lines.order()[p] as int].upcoming.row() by {
        assert(*lent.0[running(takes, p)] == xs.1[lines.order()[p] as int].upcoming.row());
    }
    lemma_batched_requests_asked(xs.0, lines, takes, c, xs.1, requests);
    if early is Some {
        let e = early->0;
        assert(tokens_named(s.2, requests, e.fed@)) by {
            reveal(rows_looked);
            lemma_tokens_named(xs.0, lines, takes, c, xs.1, (s.2, e.fed@), requests);
        }
        s.0.lemma_early_stays(s.1, (s.2, requests), lent.1, e);
        lemma_on_same(lines.order(), takes, lent.2, lent.1);
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// The record `x.0` went, and is written down (`note_record`); the steps that nobody goes on
    /// from are let go. `x.1`: the session before it, the active requests then, and the batched
    /// requests that were asked for.
    #[allow(clippy::type_complexity, reason = "for the proof: the session before the record, the active requests and the rows")]
    pub(super) fn went(
        self,
        of: (u32, &[u32], &StepEdges),
        lines: &mut RequestSlotTable<()>,
        active_requests: &mut Vec<ActiveRequest>,
        x: (
            SentInvocation,
            Ghost<
                (
                    ExecutionState<'a, P, L, R, F, B, K, W>,
                    Seq<ActiveRequest>,
                    Seq<NamedBatchedRequest>,
                ),
            >,
        ),
        flights: &mut UnfinishedInvocations,
        room: &mut GoRoom,
    ) -> (o: Self)
        requires
            ({
                let (was, before, asked) = x.1@;
                &&& self.execution_state().submit_plan_right(&was, of.0, asked, Ok(x.0))
                &&& asked_of(before, *old(lines), of.1@, *of.2, asked) && forall|k: int|
                    0 <= k < asked.len() ==> few_tokens(#[trigger] asked[k])
                &&& all_may(before, *old(lines), of.1@, of.1@.len() as int) && same_active_requests(
                    before,
                    old(active_requests)@,
                )
            }),
            old(lines).inv() && none_over(*old(lines)) && old(lines).request_slots() == old(
                active_requests,
            )@.len() && order_right(old(lines).order(), old(active_requests)@.len()) && of.1@.len()
                == old(lines).order().len(),
            old(room).requests@.len() == 0 && of.2.page > 0 && of.2.form == old(lines).form(),
            old(flights).inv() && old(flights).request_slots() >= old(active_requests)@.len()
                && old(flights).records_in_flight() < old(flights).depth() && old(flights).next()
                < u64::MAX,
        ensures
            still_right(*old(lines), *final(lines)) && o.gate() == self.gate(),
            steps_let_go(self.execution_state(), o.execution_state()),
            ({
                let was = x.1@.0;
                o.execution_state().grew(&was) && o.execution_state().submitted() == was.submitted()
                    && o.execution_state().history() == was.history()
            }),
            final(flights).inv() && final(flights).request_slots() == old(flights).request_slots()
                && final(flights).depth() == old(flights).depth() && final(room).requests@.len()
                == 0,
            of.2.form.apart && !of.2.form.words && names_prompt(of.2.edges@) && ledger(
                x.1@.1,
                *old(lines),
            ) ==> ledger(final(active_requests)@, *final(lines)) && final(room).ends@.len() == 0,
            ({
                let n = old(flights).records_in_flight() as int;
                &&& final(flights).records_in_flight() == n + 1 && forall|k: int|
                    0 <= k < n ==> #[trigger] final(flights).flight(k) == old(flights).flight(k)
                &&& final(flights).flight(n).record == x.0.invocation.0 && final(flights).flight(
                    n,
                ).plan == of.0
                &&& final(flights).oldest() == old(flights).oldest()
                    && distinct_request_slots_in_batch_order(
                    final(flights).flight(n).requests@,
                    old(active_requests)@.len(),
                )
                &&& forall|s: int|
                    0 <= s < old(flights).request_slots() && !in_order(old(lines).order(), s)
                        ==> #[trigger] final(flights).last(s) == old(flights).last(s)
                &&& final(active_requests)@.len() == old(active_requests)@.len()
            }),
    {
        let (x, before) = x;
        let ghost (was, before, asked) = before@;
        let ghost mid = self.execution_state();
        room.made = x.made;
        proof {
            reveal(ExecutionState::submit_plan_right);
            assert(asked.len() == running(of.1@, of.1@.len() as int)) by {
                reveal(asked_of);
            }
            lemma_few_each(asked, x.steps@);
        }
        let ghost lines0 = *lines;
        note_record(of, lines, active_requests, &x, flights, room, Ghost(before));
        proof {
            if of.2.form.apart && !of.2.form.words && names_prompt(of.2.edges@) && ledger(
                before,
                lines0,
            ) {
                lemma_ledger_kept(
                    was,
                    (before, active_requests@),
                    lines0,
                    *lines,
                    of.1@,
                    *of.2,
                    (asked, x),
                );
            }
        }
        let owner = self.lets_go(room.gone.as_slice());
        proof {
            reveal(steps_let_go);
            lemma_grew_trans(was, mid, owner.execution_state());
        }
        owner
    }
}

} // verus!
