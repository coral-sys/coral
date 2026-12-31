//! The readouts as plain ghost lists ([`GhostReadouts`]).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
use coral_spec::model::value::TensorDataV;
use coral_spec::execution::run::Emission;
use coral_runtime_execution::session::control::deliver::{Readout, StepNote};
use coral_runtime_execution::session::readouts::notes::{InFlight, OutNote, OwedRead};
use vstd::multiset::Multiset;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::readouts::emit::output_place,
    coral_runtime_execution::session::readouts::lemma_seen,
    coral_runtime_execution::session::readouts::notes::{owed_reqs, ready_reqs},
};

verus! {

/// What was noted of a step when its record was submitted.
pub ghost struct NoteLine {
    /// The step.
    pub step: usize,
    /// Its request.
    pub req: ReqId,
    /// Its stage.
    pub stage: u64,
    /// Its parent on each edge of the step schema.
    pub parents: Seq<Option<usize>>,
    /// The value the engine put into the input leaf.
    pub fed: Option<TensorDataV>,
    /// Whether it is the request's first output step.
    pub first: bool,
}

/// A record in flight.
pub ghost struct FlightLine {
    /// How many outputs it owes.
    pub reads: usize,
    /// Its plan. `None`: it only updates the block table.
    pub plan: Option<usize>,
    /// How many steps the run has once this record is counted.
    pub ran: u64,
}

/// An output that a record in flight owes.
pub ghost struct OwedLine {
    /// The record.
    pub record: u64,
    /// Which of the record's outputs it is.
    pub place: usize,
    /// Its batch index in the record.
    pub batch_index: u32,
    /// Its step.
    pub note: NoteLine,
}

/// An output that waits for its delivery.
pub ghost struct ReadyLine {
    /// The number it waits under.
    pub number: u64,
    /// Whether the number was given out.
    pub given: bool,
    /// The record that ran it.
    pub record: u64,
    /// Its batch index in the record.
    pub batch_index: u32,
    /// Its step.
    pub note: NoteLine,
    /// The output.
    pub out: TensorDataV,
}

/// The outputs of a collected record whose names no caller has asked for yet.
pub ghost struct NamesLine {
    /// The record.
    pub record: u64,
    /// For each of its outputs, the number it waits under.
    pub numbers: Seq<Option<u64>>,
}

/// What is known of a step that gives an output.
pub ghost struct OutLine {
    /// The record that runs it.
    pub record: nat,
    /// Its request.
    pub req: ReqId,
    /// Which of the record's outputs it gives.
    pub place: nat,
    /// The host read that brought it, and its place among the outputs written down.
    pub read: Option<(nat, nat)>,
}

/// **What the readouts hold**, list by list.
pub ghost struct GhostReadouts {
    /// The records in flight, the oldest first.
    pub flights: Seq<FlightLine>,
    /// The outputs that they owe, in the order in which they come back.
    pub owed: Seq<OwedLine>,
    /// The collected records that still have a name to give out.
    pub pending: Seq<NamesLine>,
    /// The outputs that wait for their delivery.
    pub ready: Seq<ReadyLine>,
    /// Where in `ready` each number is.
    pub places: Map<u64, usize>,
    /// For each request that waits for an output, how many it waits for.
    pub waits: Map<u64, u64>,
    /// How many records were collected.
    pub collected: u64,
    /// The number that the next output gets.
    pub next_number: u64,
    /// Every output written down.
    pub emitted: Seq<Emission>,
    /// What is known of each step that gives an output.
    pub notes: Map<nat, OutLine>,
}

pub(crate) open spec fn note_line(n: StepNote) -> NoteLine {
    NoteLine {
        step: n.step,
        req: n.req,
        stage: n.stage,
        parents: n.parents@,
        fed: match n.fed {
            Some(t) => Some(t@),
            None => None,
        },
        first: n.is_first_output,
    }
}

pub(crate) open spec fn flight_line(x: InFlight) -> FlightLine {
    FlightLine { reads: x.output_count, plan: x.plan, ran: x.steps_through }
}

pub(crate) open spec fn owed_line(x: OwedRead) -> OwedLine {
    OwedLine {
        record: x.record,
        place: x.place,
        batch_index: x.batch_index,
        note: note_line(x.note),
    }
}

/// `n`: the number that `x` waits under, and whether it was given out.
pub(crate) open spec fn ready_line(n: (u64, bool), x: Readout) -> ReadyLine {
    ReadyLine {
        number: n.0,
        given: n.1,
        record: x.invocation.0,
        batch_index: x.batch_index,
        note: note_line(x.note),
        out: x.out@,
    }
}

pub(crate) open spec fn out_line(x: OutNote) -> OutLine {
    OutLine { record: x.record, req: x.req, place: x.place, read: x.read }
}

impl GhostPrivateState {
    /// The readouts, list by list.
    pub closed spec fn ghost_readouts(self) -> GhostReadouts {
        let x = self.reads;
        GhostReadouts {
            flights: Seq::new(x.flights().len(), |i: int| flight_line(x.flights()[i])),
            owed: Seq::new(x.owed().len(), |i: int| owed_line(x.owed()[i])),
            pending: Seq::new(
                x.names().len(),
                |i: int| NamesLine { record: x.names()[i].0, numbers: x.names()[i].1 },
            ),
            ready: Seq::new(x.ready().len(), |i: int| ready_line(x.numbers()[i], x.ready()[i])),
            places: x.places(),
            waits: x.counts(),
            collected: x.collected() as u64,
            next_number: x.next_number(),
            emitted: x.emitted(),
            notes: x.notes().map_values(|n: OutNote| out_line(n)),
        }
    }

    /// The map from a number to its place in the list is the readouts' own.
    pub(crate) proof fn lemma_places(self)
        ensures
            self.ghost_readouts().places == self.reads.places(),
    {
    }

    /// What the clauses read of the readouts can be read from the lists.
    pub(crate) proof fn lemma_reads(self)
        ensures
            self.ghost_readouts().collected as nat == self.reads.collected(),
            self.ghost_readouts().emitted == self.reads.emitted(),
            self.ghost_readouts().flights.len() == self.reads.flights().len(),
            self.ghost_readouts().owed.len() == self.reads.owed().len(),
            self.ghost_readouts().ready.len() == self.reads.ready().len(),
            self.reads.next_record() == self.ghost_readouts().collected
                + self.ghost_readouts().flights.len(),
            forall|i: int|
                0 <= i < self.reads.owed().len() ==> #[trigger] self.ghost_readouts().owed[i]
                    == owed_line(self.reads.owed()[i]),
            forall|i: int|
                0 <= i < self.reads.flights().len() ==> #[trigger] self.ghost_readouts().flights[i]
                    == flight_line(self.reads.flights()[i]),
            self.reads.waits() == self.ghost_readouts().waiting(),
            self.reads.next_number() == self.ghost_readouts().next_number,
            forall|n: u64| #[trigger]
                self.reads.output(n) is None <==> !self.ghost_readouts().places.contains_key(n),
            forall|i: int|
                0 <= i < self.reads.ready().len() ==> #[trigger] self.ghost_readouts().ready[i]
                    == ready_line(self.reads.numbers()[i], self.reads.ready()[i]),
    {
        let x = self.reads;
        let v = self.ghost_readouts();
        lemma_seen(x);
        assert(Seq::new(x.owed().len(), |i: int| x.owed()[i].note.req) =~= Seq::new(
            v.owed.len(),
            |i: int| v.owed[i].note.req,
        ));
        assert(Seq::new(x.ready().len(), |i: int| x.ready()[i].note.req) =~= Seq::new(
            v.ready.len(),
            |i: int| v.ready[i].note.req,
        ));
        assert(v.waiting() == owed_reqs(x.owed()).add(ready_reqs(x.ready()))) by {
            reveal(GhostReadouts::waiting);
        }
    }
}

impl GhostReadouts {
    /// The requests of the outputs owed, with one entry for each output.
    // verus-lint: allow(no-new-open-spec): one list counted, which the lines of the counts read as stated
    pub open spec fn owed_requests(self) -> Multiset<ReqId> {
        Seq::new(self.owed.len(), |i: int| self.owed[i].note.req).to_multiset()
    }

    /// What the requests wait for: one entry for each output owed, and one for each output that
    /// waits for its delivery.
    #[verifier::opaque]
    pub open spec fn waiting(self) -> Multiset<ReqId> {
        self.owed_requests().add(
            Seq::new(self.ready.len(), |i: int| self.ready[i].note.req).to_multiset(),
        )
    }
}

/// Output `i` of a record that was submitted as `kind` belongs to step `s`.
// verus-lint: allow(no-new-open-spec): one name of the engine, said again for a proof in another crate
pub open(super) spec fn output_at(kind: SubmittedAs, i: int, s: StepId) -> bool {
    output_place(kind, i, s)
}

} // verus!
