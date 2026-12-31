//! Why a session was not opened. This is a module of its own because Verus generates undocumented
//! accessors for a variant with data, and only this module allows them.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use super::{
    RefusedPreviousStep, EventsRefused, HostRefusal, KindRefused, MeetRefused, OpenFault,
    ParamFault, PieceRefused, PlanPlacesFault, StoreOpenFault, WordsRefused, WriterFault,
};
use vstd::prelude::*;

verus! {

/// Why a session was not opened: the check that refused, and the plan (and host) that it refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpenRefusal {
    /// The checkpoint or the load plan (`check_startup`), or a weight larger than an op takes
    /// (`check_weight_limits`).
    CheckpointLoad(OpenFault),
    /// A client leaf is not as long as the values it is given (`check_leaf_lengths`).
    ClientLeaf(OpenFault),
    /// The library has no linked format for a codec of the deployment (its `formats`).
    Formats,
    /// Entry fact `fact` of plan `plan` is a client leaf whose view is not one integer word
    /// (`open_plan`).
    Leaves { plan: usize, fact: usize },
    /// A host unit of plan `plan` on host `host` (`open_host_units`).
    HostUnits { plan: usize, host: u64, why: HostRefusal },
    /// The units of plan `plan`, as events (`runner::plan_events::events_of`).
    Events { plan: usize, why: EventsRefused },
    /// Event `event` of plan `plan` has a launch with a number out of range (`keep_launches`).
    Launch { plan: usize, event: usize },
    /// The host reads exit facts of plan `plan` with a second unit, `unit`. A record's outputs must
    /// be read in one place.
    Reads { plan: usize, unit: usize },
    /// Unit `other` of plan `plan` has work on the host where unit `read` reads exit facts. `other`
    /// equals `read` if the read is not one event on one host (`check_reads_alone`).
    ReadRow { plan: usize, read: usize, other: usize },
    /// The runner does not order two events of plan `plan` that share a device: `Unordered` from
    /// `check_meet_cases`, `PredecessorOnOtherDevice` from `check_preds_share` (`check_orders`).
    Meet { plan: usize, why: MeetRefused },
    /// A record of plan `plan` has `have` readbacks, and the host reads a different number of its
    /// exit facts (`check_readbacks`).
    Readbacks { plan: usize, have: usize },
    /// The load plan's facts name values of a request, as those of a plan that copies pages do.
    LoadCopies,
    /// Plan `plan` copies, but its unit `unit` runs on the host (`check_no_host_unit`).
    CopyRunsHost { plan: usize, unit: usize },
    /// Plan `plan` copies, but one of its events is not a copy between a GPU and a host
    /// (`check_readback_rules`).
    CopyLaunches { plan: usize },
    /// Plan `plan` copies, but its unit `unit` states a fact about a word that it leaves, or
    /// requires one before it runs (`check_no_word_said`).
    CopySaysWord { plan: usize, unit: usize },
    /// Plan `plan` copies, but its unit `unit` names old positions that no entry fact of the plan
    /// counts (`check_olds`).
    CopyOlds { plan: usize, unit: usize },
    /// Unit `read` of plan `plan` reads an exit fact. It could wait on a copy of unit `unit` that
    /// is not the readback it is paired with, or its paired readback, of unit `unit`, brings
    /// nothing that it reads (`check_reads_paired`).
    ReadWait { plan: usize, read: usize, unit: usize },
    /// Some keys of plan `plan` name one request's steps and others name batched requests, so no
    /// names map has them all (`runs_last_step`).
    Names { plan: usize },
    /// A unit of plan `plan` needs a step that the plan's records do not name (`open_kind`).
    Kind { plan: usize, why: KindRefused },
    /// The places of the tables of plan `plan` in a record's block (`open_places`).
    Places { plan: usize, why: PlanPlacesFault },
    /// Exit fact `fact` of plan `plan` is about the record's own batch tokens, and a word of the
    /// record gives its location. So it is not an output, and none of the library's kinds leaves
    /// it, or two do (`check_left`).
    UnclaimedExitFact { plan: usize, fact: usize },
    /// The tables of the library's own store `store`, in plan `plan`, are not where the kind says
    /// (`open_stores`).
    Store { plan: usize, store: usize, why: StoreOpenFault },
    /// Plan `plan` has tables of the library's own store `store`, but its records are not of tokens
    /// (`check_no_store`).
    StoreOfNoBatch { plan: usize, store: usize },
    /// A port of plan `plan`, which is for tokens, reads the step before each batch token, but not
    /// by the words of a store (`check_backs`).
    Backs { plan: usize, why: RefusedPreviousStep },
    /// A port of plan `plan`, which is for tokens, has the step before a request's whole piece, but
    /// not by the tables of a store (`check_pieces`).
    Pieces { plan: usize, why: PieceRefused },
    /// An upload of plan `plan` states a fact that nobody could give, or copies no part of the
    /// block (`open_uploads`).
    Uploads { plan: usize, why: PlanPlacesFault },
    /// Plan `plan` only proposes, and its copies state a fact that the block does not decide
    /// (`open_plain_writer`), one about the page table, as a plan that writes pages has.
    Plain { plan: usize, why: WriterFault },
    /// A unit of plan `plan` names a value by words that are not the block's, or that are not there
    /// yet (`check_words`).
    Words { plan: usize, why: WordsRefused },
    /// The integer parameters of plan `plan` (`InvocationParams::open`). `Count`: its exit facts
    /// count the outputs by one parameter, and its keys by another.
    Params { plan: usize, why: ParamFault },
    /// No plan hands the rule's output to the host as packed entries (`open_output`), so no request
    /// could be answered.
    NoOutput,
    /// Exit fact `fact` of plan `plan` states the rule's output with a different number of elements
    /// for each output than the output node has (`check_outputs`).
    OutputLength { plan: usize, fact: usize },
    /// Exit fact `fact` of plan `plan`, which has no pick table, does not state one output for each
    /// of the plan's batch tokens, or bounds them by a parameter that the plan does not have
    /// (`check_outputs`).
    OutputRows { plan: usize, fact: usize },
    /// Plan `plan` computes auxiliary inputs and keeps outputs on the GPU for the next record. Its
    /// records give no output, so the next record would find those of an older one.
    ValuePlanKeepsOutputs { plan: usize },
    /// Plan `plan` computes auxiliary inputs, and its exit fact `fact` states an output of the
    /// rule, but such a record hands nothing out (`check_outputs`).
    ValuePlanStatesOutput { plan: usize, fact: usize },
    /// Plan `plan` computes auxiliary inputs, and its exit fact `fact` names the unit in which it
    /// leaves one by a different parameter than an earlier fact. `None`: no fact of the plan leaves
    /// a value (`unit_of`).
    UnitOfValue { plan: usize, fact: Option<usize> },
    /// Plan `plan` makes values of two kinds, the second by its exit fact `fact`. `None`: it is for
    /// values and makes none, or it makes some and is for something else, so nobody would record
    /// them (`kind_made`).
    ValueMade { plan: usize, fact: Option<usize> },
    /// Entry fact `fact` of plan `plan` names a request's buffer part by a different parameter than
    /// an earlier fact, or by none (`buffer_part_param_of`).
    BufferPart { plan: usize, fact: usize },
    /// Entry fact `fact` of plan `plan` is about a value in a request's buffer part, and one of its
    /// cells is in host memory (`check_buffer_parts`).
    BufferPartOnHost { plan: usize, fact: usize },
    /// The load plan `plan` is one for records of one request, in a deployment that keeps something
    /// in a request's buffer part (`check_buffer_parts`).
    BufferPartInLoad { plan: usize },
    /// A `usize` of this build cannot hold every `u64` (`check_buffer_parts`).
    UsizeWidth,
    /// The records of plan `plan` run steps but it states no paged value at its entry, in a
    /// deployment with a page pool (`check_pages`); or it writes pages and no plan states a paged
    /// value (`pages::check_page_facts`).
    NoPages { plan: usize },
    /// The pages that plan `plan` writes have a different number of rows than those that entry fact
    /// `fact` of plan `reader` reads (`pages::check_page_facts`).
    PagedValueLayout { plan: usize, reader: usize, fact: usize },
    /// The records of plan `plan` use no page (`pages::takes_no_page`), but it writes rows of the
    /// pages (`pages::check_page_facts`).
    StoresRows { plan: usize },
    /// The records of plan `plan` use no page (`pages::takes_no_page`), but it states a paged value
    /// at its entry (`pages::check_page_facts`).
    ReadsPages { plan: usize },
    /// An exit fact of plan `plan` names its unit by a parameter, but the plan does not copy
    /// (`pages::check_page_facts`).
    NamesPages { plan: usize },
    /// Entry fact `fact` of plan `plan` finds its pages by a table that no integer entry fact of
    /// the plan reads (`pages::check_page_facts`).
    TableUnstated { plan: usize, fact: usize },
    /// Unit `unit` of plan `plan` writes pages by a table that no integer entry fact of the plan
    /// reads (`pages::check_page_facts`).
    CacheTableUnstated { plan: usize, unit: usize },
    /// Unit `unit` of plan `plan` runs on a host and has an integer precondition
    /// (`check_host_free`).
    HostPre { plan: usize, unit: usize },
    /// Buffer `buffer` of plan `plan` is put in a staging slot or an outbox, but it shares its
    /// allocation, starts after the first tile, or is stated by an entry fact (`check_staged`).
    Staged { plan: usize, buffer: u64 },
}

} // verus!
