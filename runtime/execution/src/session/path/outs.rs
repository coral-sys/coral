//! **The submissions in flight**, in the order of submission ([`Outs`]), and how many of them use
//! the steps' own slots (`steps_in_flight`).
//!
//! The path keeps staging slots and outboxes for `depth` submissions. A submission whose plan
//! copies between the GPU and the host's memory takes none of them: it is `light`, and does not
//! count. So a step never waits because of the number of copies, nor a copy because of the number
//! of steps. Both counts are read in constant time.
use super::*;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use super::{groups::flying_slots, view::PathView};
use std::collections::VecDeque;

verus! {

/// How many of the submissions `out` are not light.
#[verifier::opaque]
pub closed spec fn steps_in_flight<B: Backend>(out: Seq<InFlightSubmission<B>>) -> nat
    decreases out.len(),
{
    if out.len() == 0 {
        0
    } else {
        steps_in_flight(out.drop_last()) + if out.last().light {
            0nat
        } else {
            1nat
        }
    }
}

/// Plan `q` of the path copies between the GPU and the host's memory.
// verus-lint: allow(no-new-open-spec): the kind of one plan
pub open(super) spec fn is_copy<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, q: int) -> bool {
    p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Copies
}

/// The tickets `fs` hold no staging slot and no outbox of any of the first `n` devices.
#[verifier::opaque]
pub open(super) spec fn holds_none<B: Backend>(n: int, fs: Seq<DeviceTickets<B>>) -> bool {
    forall|d: int, len: int, back: bool|
        0 <= d < n ==> #[trigger] flying_slots(fs, d, len, back) == 0
}

/// What was in flight before the submission that holds the last record: all of `out` if a new
/// submission starts (`first`), else all but the last.
// verus-lint: allow(no-new-open-spec): one choice
pub open(super) spec fn before_it<B: Backend>(out: Seq<InFlightSubmission<B>>, first: bool) -> Seq<
    InFlightSubmission<B>,
> {
    if first {
        out
    } else {
        out.drop_last()
    }
}

/// With nothing in flight the count is 0.
pub(super) proof fn lemma_steps_none<B: Backend>()
    ensures
        steps_in_flight(Seq::<InFlightSubmission<B>>::empty()) == 0,
{
    reveal(steps_in_flight);
}

/// The last submission adds 1 to the count unless it is light.
pub(super) proof fn lemma_steps_more<B: Backend>(out: Seq<InFlightSubmission<B>>)
    requires
        out.len() > 0,
    ensures
        steps_in_flight(out) == steps_in_flight(out.drop_last()) + if out.last().light {
            0nat
        } else {
            1nat
        },
{
    reveal(steps_in_flight);
}

/// The count is at most the number of submissions.
pub(super) proof fn lemma_steps_most<B: Backend>(out: Seq<InFlightSubmission<B>>)
    ensures
        steps_in_flight(out) <= out.len(),
    decreases out.len(),
{
    reveal(steps_in_flight);
    if out.len() > 0 {
        lemma_steps_most(out.drop_last());
    }
}

/// Removing the oldest submission lowers the count by 1 unless it is light.
pub(super) proof fn lemma_steps_less<B: Backend>(out: Seq<InFlightSubmission<B>>)
    requires
        out.len() > 0,
    ensures
        steps_in_flight(out) == steps_in_flight(out.drop_first()) + if out[0].light {
            0nat
        } else {
            1nat
        },
    decreases out.len(),
{
    reveal_with_fuel(steps_in_flight, 2);
    if out.len() == 1 {
        assert(out.drop_first() =~= out.drop_last());
        assert(out.drop_last() =~= Seq::empty());
    } else {
        lemma_steps_less(out.drop_last());
        assert(out.drop_first().drop_last() =~= out.drop_last().drop_first());
        assert(out.drop_first().last() == out.last() && out.drop_last()[0] == out[0]);
    }
}

/// **The submissions in flight**, oldest first, and how many of them are steps.
pub struct Outs<B: Backend> {
    list: VecDeque<InFlightSubmission<B>>,
    steps: usize,
}

impl<B: Backend> View for Outs<B> {
    type V = Seq<InFlightSubmission<B>>;

    closed spec fn view(&self) -> Seq<InFlightSubmission<B>> {
        self.list@
    }
}

impl<B: Backend> Outs<B> {
    #[verifier::type_invariant]
    spec fn counted(self) -> bool {
        self.steps == steps_in_flight(self.list@)
    }

    /// Nothing in flight.
    pub(super) fn new() -> (o: Self)
        ensures
            o@ == Seq::<InFlightSubmission<B>>::empty(),
    {
        proof {
            lemma_steps_none::<B>();
        }
        let list = VecDeque::new();
        assert(list@ =~= Seq::<InFlightSubmission<B>>::empty());
        Outs { list, steps: 0 }
    }

    /// How many submissions are in flight.
    pub(super) fn len(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        self.list.len()
    }

    /// How many of them are steps.
    pub(super) fn steps(&self) -> (n: usize)
        ensures
            n == steps_in_flight(self@),
    {
        proof {
            use_type_invariant(self);
        }
        self.steps
    }

    /// The oldest submission.
    pub(super) fn oldest(&self) -> (x: &InFlightSubmission<B>)
        requires
            self@.len() > 0,
        ensures
            *x == self@[0],
    {
        &self.list[0]
    }

    /// Removes the oldest submission.
    pub(super) fn pop_front(&mut self) -> (x: Option<InFlightSubmission<B>>)
        ensures
            old(self)@.len() == 0 ==> x is None && final(self)@ == old(self)@,
            old(self)@.len() > 0 ==> x == Some(old(self)@[0]) && final(self)@ == old(
                self,
            )@.drop_first(),
    {
        let (mut list, steps) = self.lift();
        let ghost was = list@;
        proof {
            lemma_steps_most(was);
            if was.len() > 0 {
                lemma_steps_less(was);
            }
        }
        let x = list.pop_front();
        let steps = match &x {
            Some(y) if !y.light => steps - 1,
            _ => steps,
        };
        proof {
            if was.len() > 0 {
                assert(list@ =~= was.drop_first());
            } else {
                assert(list@ =~= was);
            }
        }
        *self = Outs { list, steps };
        x
    }

    /// Adds the tickets `f` of record `k`: to a new submission if the record is its first, else to
    /// the last one. `light`: the record's plan takes none of the steps' slots.
    pub(super) fn put(&mut self, first: bool, light: bool, k: u64, f: DeviceTickets<B>)
        requires
            !first ==> old(self)@.len() > 0,
        ensures
            final(self)@.len() > 0 && final(self)@.drop_last() == before_it(old(self)@, first)
                && final(self)@.last().last == k,
            final(self)@.last().tickets_by_record@ == if first {
                seq![f]
            } else {
                old(self)@.last().tickets_by_record@.push(f)
            },
            final(self)@.last().light == (light && (first || old(self)@.last().light)),
    {
        let (mut list, mut steps) = self.lift();
        let ghost was = list@;
        proof {
            lemma_steps_most(was);
        }
        let mut x = InFlightSubmission { last: k, tickets_by_record: Vec::new(), light };
        if !first {
            proof {
                lemma_steps_more(was);
                lemma_steps_most(was.drop_last());
            }
            if let Some(y) = list.pop_back() {
                if !y.light {
                    steps -= 1;
                    x.light = false;
                }
                x.tickets_by_record = y.tickets_by_record;
            }
            assert(list@ =~= was.drop_last());
        }
        let ghost less = list@;
        x.tickets_by_record.push(f);
        let one = !x.light;
        list.push_back(x);
        let n = list.len();
        proof {
            assert(list@.drop_last() =~= less);
            lemma_steps_more(list@);
            lemma_steps_most(less);
            assert(steps < n);
            if first {
                assert(x.tickets_by_record@ =~= seq![f]);
            }
        }
        if one {
            steps += 1;
        }
        *self = Outs { list, steps };
    }

    /// Moves the parts out of `self`, which stays empty until they are put back.
    fn lift(&mut self) -> (o: (VecDeque<InFlightSubmission<B>>, usize))
        ensures
            o.0@ == old(self)@ && o.1 == steps_in_flight(o.0@),
    {
        let mut out = Self::new();
        std::mem::swap(self, &mut out);
        proof {
            use_type_invariant(&out);
        }
        (out.list, out.steps)
    }
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// Whether plan `plan` copies between the GPU and the host's memory. Its records go to the copy
    /// stream.
    pub(super) fn plan_is_copy(&self, plan: usize) -> (b: bool)
        requires
            plan < self@.opened.0.spec_plans().len(),
        ensures
            b == is_copy(self@, plan as int),
    {
        proof {
            self.lemma_view();
        }
        matches!(self.startup.plans().plan(plan).plan_invocation_kind(), InvocationKind::Copies)
    }

    /// How many steps are in flight, the load included: at most `depth`.
    pub fn step_submissions_in_flight(&self) -> (n: usize)
        ensures
            n == steps_in_flight(self@.in_flight),
    {
        proof {
            self.lemma_view();
        }
        self.out.steps()
    }

    /// How many copies are in flight.
    pub fn copy_submissions_in_flight(&self) -> (n: usize)
        ensures
            n == self@.in_flight.len() - steps_in_flight(self@.in_flight),
    {
        proof {
            self.lemma_view();
            lemma_steps_most(self@.in_flight);
        }
        self.out.len() - self.out.steps()
    }

    /// How many copies may be in flight at once, both directions together, as computed from the
    /// startup option's limit for each direction (`ReadyPath::check`). No statement depends on it.
    pub fn copies_most(&self) -> usize {
        self.max_copies_in_flight
    }
}

} // verus!
