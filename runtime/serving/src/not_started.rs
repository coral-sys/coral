//! Why no session started over an open target, in words for the operator. Nothing is decided by
//! these, so no contract says what they hold.
use crate::refused::{one, two, with, with_fault};
use coral_runtime_session::execution_state::calls::{StepSchemaRefused, SessionRefused};
use coral_runtime_session::execution_state::rooms::Unfit;
use coral_runtime_session::execution_state::values::ValuesRefused;
use coral_runtime_execution::session::homes::reserved_pages::ReservedPagesRefused;
use coral_runtime_execution::session::opened_rule::FillerRefusal;
use coral_runtime_execution::session::path::open::refusal::NoOffloadPlans;
use coral_runtime_execution::session::path::open::PathRefused;
use coral_runtime_execution::session::path::{capture::PlansNotCaptured, PathFault};
use coral_runtime_table_checks::staged_facts::FactCause;
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilderFault;
use coral_runtime_table_checks::staged_facts::record_uploads::UploadFault;
use coral_runtime_table_checks::staged_facts::table_open::TableFault;
use coral_runtime_table_checks::staged_facts::written::block::BlockProofFault;
use coral_runtime_runner::runner::record::InvocationRefused;
use coral_plan_dataflow::copy_numbers::NoNumbers;
use coral_plan_schema::open::OpenRefusedWire;
use coral_runtime_plugin::plugin::arena::ArenaRefused;
use coral_runtime_plugin::plugin::kept_leaves::LeafUnkept;
use vstd::prelude::*;
use vstd::string::StringExecFns;

verus! {

/// Why the runner did not take a record: words, and the event, or what the device's fault says.
fn record(r: InvocationRefused) -> (String, Vec<i64>) {
    let (why, numbers): (&'static str, Vec<i64>) = match r {
        InvocationRefused::NothingQueued(None) => ("the load: nothing was queued", Vec::new()),
        InvocationRefused::NothingQueued(Some(x)) => {
            return with_fault(
                "the load: nothing was queued: the device",
                one(x.device as i64),
                &x.fault,
            );
        },
        InvocationRefused::Faulted(x) => return with_fault(
            "the load: a device failed: the device",
            one(x.device as i64),
            &x.fault,
        ),
        InvocationRefused::OutOfSlots => ("the load: too few slots", Vec::new()),
        InvocationRefused::WrongSlot(e) => (
            "the load: a slot of another event: the event",
            one(e as i64),
        ),
        InvocationRefused::SlotLength(e) => (
            "the load: a slot of another length: the event",
            one(e as i64),
        ),
    };
    (why.to_owned(), numbers)
}

/// What the path to the devices refused, or where it failed.
fn path(f: PathFault) -> (String, Vec<i64>) {
    let (why, numbers): (&'static str, Vec<i64>) = match f {
        PathFault::Ended => ("the load: the path had ended", Vec::new()),
        PathFault::OutOfTurn => ("the load: the plan is not the load plan", Vec::new()),
        PathFault::Frame(_) => ("the load: the record's frame", Vec::new()),
        PathFault::WorkListRefused => ("the load: the record's work at that frame", Vec::new()),
        PathFault::LooseCollective { plan } => (
            "the load: a plan's calls with other GPUs are not captured: the plan",
            one(plan as i64),
        ),
        PathFault::Submit { record: _, refused } => return record(refused),
        PathFault::Observe { device, fault } => {
            return with_fault(
                "the load: a device failed while it was waited for: the device",
                one(device as i64),
                &fault,
            );
        },
        PathFault::ReadLength { device, got } => (
            "the load: a host read returned another number of bytes than its outbox has: the device, the bytes",
            two(device as i64, got as i64),
        ),
        PathFault::HostCacheSlot { at, why: _ } => (
            "the load: a copy names a slot of the host's memory that it may not use: the entry",
            one(at as i64),
        ),
        PathFault::Numbers => ("the load: no record number is left", Vec::new()),
    };
    (why.to_owned(), numbers)
}

/// What is wrong with the plans that write the block table: words, and the plan with the unit.
fn table(e: TableFault) -> (&'static str, Vec<i64>) {
    match e {
        TableFault::NoPlan(plan) => (
            "a plan said to write the block table is not in the deployment: the plan",
            one(plan as i64),
        ),
        TableFault::NoCopy => (
            "the plans said to write the block table bring it to no GPU",
            Vec::new(),
        ),
        TableFault::Upload { plan, unit } => (
            "a plan that writes the block table copies something that is no run of its rows: the plan, the unit",
            two(plan as i64, unit as i64),
        ),
        TableFault::OtherRun { plan, unit } => (
            "a plan writes other rows of the block table to one GPU than to another: the plan, the unit",
            two(plan as i64, unit as i64),
        ),
        TableFault::Fill { plan, unit } => (
            "the slot of a copy to the block table is not filled whole by one unit before it: the plan, the unit",
            two(plan as i64, unit as i64),
        ),
        TableFault::Writers { plan, unit } => (
            "another event writes the block table beside a plan's copy: the plan, the unit",
            two(plan as i64, unit as i64),
        ),
        TableFault::OneGpu { plan, unit } => (
            "a plan writes one GPU's block table twice: the plan, the unit",
            two(plan as i64, unit as i64),
        ),
        TableFault::Size { plan, unit } => (
            "the block table of the session's settings is not as long as the plans' own: the plan, the unit",
            two(plan as i64, unit as i64),
        ),
        TableFault::Param { plan, param } => (
            "a parameter of a plan leaves out some rows of the block table: the plan, the parameter",
            two(plan as i64, param as i64),
        ),
        TableFault::Rows { plan } => (
            "a plan writes no whole number of the block table's rows: the plan",
            one(plan as i64),
        ),
        TableFault::NoLength(rows) => (
            "no plan writes so many rows of the block table at once: the rows",
            one(rows as i64),
        ),
        TableFault::Collective { plan, unit } => (
            "a plan that writes the block table makes a call with other GPUs, which would run beside the step's own: the plan, the unit",
            two(plan as i64, unit as i64),
        ),
        TableFault::OtherCopies { plan } => (
            "a plan does not write the block tables that the first one writes: the plan",
            one(plan as i64),
        ),
        TableFault::States { plan, unit, why: _ } => (
            "a copy to the block table states what other pages may break: the plan, the unit",
            two(plan as i64, unit as i64),
        ),
        TableFault::Reads(_) => (
            "a plan reads the block table in another way than the session writes it",
            Vec::new(),
        ),
        TableFault::Written(_) => ("a plan writes the block table that should not", Vec::new()),
    }
}

/// Why the graphs of the plans were not made: words, the plan with the event, and what the GPU's
/// fault says.
fn capture(e: PlansNotCaptured) -> (String, Vec<i64>) {
    let (why, numbers): (&'static str, Vec<i64>) = match e {
        PlansNotCaptured::Launch { plan, event } => (
            "a launch of a plan has a number out of range: the plan, the event",
            two(plan as i64, event as i64),
        ),
        PlansNotCaptured::Frame { plan, why: _ } => (
            "a plan has no record with every parameter at its largest: the plan",
            one(plan as i64),
        ),
        PlansNotCaptured::Refused { plan, event, fault } => {
            return with_fault(
                "a GPU does not take a launch of a plan, with every buffer at its home and every parameter at its largest: the plan, the event",
                two(plan as i64, event as i64),
                &fault,
            );
        },
        PlansNotCaptured::LooseCollective { plan } => (
            "a plan makes calls with other GPUs, and no captured graph takes them all. So each step would make them anew, one by one, and where more than one submission may be on its way beside those of another's graph: the plan",
            one(plan as i64),
        ),
        PlansNotCaptured::Order { plan, first, event } => (
            "a GPU's graph of a plan lets an event start before one that the plan puts before it has ended: the plan, the event that has to come first, the other event",
            vec![plan as i64, first as i64, event as i64],
        ),
        PlansNotCaptured::Graph(fault) => return with_fault(
            "a GPU did not capture a plan's launches",
            Vec::new(),
            &fault,
        ),
    };
    (why.to_owned(), numbers)
}

/// A number of bytes or of requests as the operator reads it: `i64::MAX` stands for any larger
/// number.
fn bytes(n: u64) -> i64 {
    if n <= i64::MAX as u64 {
        n as i64
    } else {
        i64::MAX
    }
}

/// Why the path has no host memory, or why the memory that it was given cannot be used. After the
/// words come the numbers of bytes, what the device's fault says, or the device id.
fn memory(e: ArenaRefused) -> OpenRefusedWire {
    let (why, numbers): (&'static str, Vec<i64>) = match e {
        ArenaRefused::TooLarge { needed, limit } => {
            let needs = if needed <= u64::MAX as u128 {
                needed as u64
            } else {
                u64::MAX
            };
            return OpenRefusedWire::PinnedMemory { needs, may: limit };
        },
        ArenaRefused::PastLimit { asked, left } => (
            "the host may not pin one more slot: the bytes asked for, the bytes left of what the server allows itself to pin",
            two(bytes(asked), bytes(left)),
        ),
        ArenaRefused::Failed { fault } => {
            return OpenRefusedWire::PinnedRefused {
                why: fault.reason.to_owned(),
                code: fault.code(),
            };
        },
        ArenaRefused::RangesMeet { base, len } => (
            "a device gave host memory that was given before: the first byte, the bytes",
            two(bytes(base), bytes(len)),
        ),
        ArenaRefused::NoAddressLeft { base, len } => (
            "a device gave memory so high that no address is left for a name: the first byte, the bytes",
            two(bytes(base), bytes(len)),
        ),
        ArenaRefused::HeldBack { device_id } => (
            "a device or a host of the session was not handed over: its id",
            one(bytes(device_id)),
        ),
        ArenaRefused::SameDevice { device_id } => (
            "a device or a host of the session was handed over twice: its id",
            one(bytes(device_id)),
        ),
        ArenaRefused::UnregisteredHandle { given, registered } => (
            "more devices and hosts were handed over than the session has: how many, the session's",
            two(bytes(given as u64), bytes(registered as u64)),
        ),
        ArenaRefused::NoDevice => ("the session has no device", Vec::new()),
        ArenaRefused::NoneRegistered => ("the session has no registered device id", Vec::new()),
        ArenaRefused::Empty => ("the plans ask for a slot of no bytes", Vec::new()),
    };
    startup(why, numbers)
}

/// The refusal of `why`, with the numbers that it names.
fn startup(why: &'static str, numbers: Vec<i64>) -> OpenRefusedWire {
    OpenRefusedWire::Startup { why: why.to_owned(), numbers }
}

/// Why the plans make no transfer to the host's memory and back, though the configuration asked for
/// places there.
fn no_offload_plans(why: NoOffloadPlans) -> (&'static str, Vec<i64>) {
    match why {
        NoOffloadPlans::Kinds { kinds } => (
            "places in the host's memory were asked for, and they are not a kind for each store of a chat's pages with its states behind them: the kinds of places",
            one(kinds as i64),
        ),
        NoOffloadPlans::Stores { stores } => (
            "places in the host's memory were asked for, and the model's stores of pages are not what a chat takes there, one of whole texts and at the most one behind a window: how many",
            one(stores as i64),
        ),
        NoOffloadPlans::SharedTable { store } => (
            "places in the host's memory were asked for, and two stores of the model's pages name one block table: the second of them",
            one(store as i64),
        ),
        NoOffloadPlans::States { stores } => (
            "places in the host's memory were asked for, and the model keeps states in more than one store: how many",
            one(stores as i64),
        ),
        NoOffloadPlans::Out { store: Some(store) } => (
            "places in the host's memory were asked for, and no plan takes a page there of the store",
            one(store as i64),
        ),
        NoOffloadPlans::Out { store: None } => (
            "places in the host's memory were asked for, and no plan takes a state there",
            Vec::new(),
        ),
        NoOffloadPlans::Piece { plan } => (
            "a copy to the host's memory has no piece of its length in a place there: the plan",
            one(plan as i64),
        ),
        NoOffloadPlans::UndescribedCopy { plan, buffer } => (
            "a copy to the host's memory or back moves what nobody says: the plan, its buffer there",
            two(plan as i64, buffer as i64),
        ),
        NoOffloadPlans::Back { store: Some(store) } => (
            "places in the host's memory were asked for, and no plan brings back the pages that others take there of the store",
            one(store as i64),
        ),
        NoOffloadPlans::Back { store: None } => (
            "places in the host's memory were asked for, and no plan brings back the state that another takes there",
            Vec::new(),
        ),
    }
}

/// What a store sets aside against what the plans load whatever a request's list says.
fn reserved_pages(why: ReservedPagesRefused) -> (&'static str, Vec<i64>) {
    match why {
        ReservedPagesRefused::Short { plan, unit, store } => (
            "a kernel loads a page whatever a request's list says, and the store does not set that page aside: the plan, the unit, the store",
            vec![plan as i64, unit as i64, store as i64],
        ),
        ReservedPagesRefused::Words { plan, unit, store } => (
            "a kernel loads a page at a place that two words of memory or more give, and two may cancel each other: the plan, the unit, the store",
            vec![plan as i64, unit as i64, store as i64],
        ),
        ReservedPagesRefused::Shared { plan, unit, cache } => (
            "a kernel loads a page whatever a request's list says, and the bytes may be another cache's too: the plan, the unit, the other cache",
            vec![plan as i64, unit as i64, cache as i64],
        ),
        ReservedPagesRefused::Unused { store } => (
            "a store sets a page aside that no plan loads by itself: the store",
            one(store as i64),
        ),
        ReservedPagesRefused::Pages { store } => (
            "a store sets more than one page aside, or all that it has: the store",
            one(store as i64),
        ),
    }
}

/// Why the blocks of plan `plan` cannot be written: words, and the numbers that say where. An
/// author of a plan reads here which fact or which part it is, so every cause that is carried is
/// said (`each_cause_of_a_block_is_said` finds one that is not).
fn block(plan: usize, why: BlockBuilderFault) -> (&'static str, Vec<i64>) {
    let plan = plan as i64;
    match why {
        BlockBuilderFault::Columns => (
            "a plan's inbox has a table that the writer of the blocks does not know, or two that share a byte: the plan",
            one(plan),
        ),
        BlockBuilderFault::ShortList { places, needed } => (
            "a list of rows of a plan's inbox has fewer places than a step of the plan can need: the plan, the places, the most that a step can need",
            vec![plan, i64::from(places), i64::from(needed)],
        ),
        BlockBuilderFault::UnprovedFact(BlockProofFault::Parts) => (
            "the parts of a plan's inbox leave a byte of it out, or two of them lie in one buffer: the plan",
            one(plan),
        ),
        BlockBuilderFault::UnprovedFact(BlockProofFault::Unjudged(part)) => (
            "a part of a plan's inbox has no table: the plan, the part",
            two(plan, part as i64),
        ),
        BlockBuilderFault::UnprovedFact(BlockProofFault::Leaf(fact)) => (
            "an input of a plan lies in its inbox in a form that the writer of the blocks does not know, or nobody writes it: the plan, the entry fact that reads it",
            two(plan, fact as i64),
        ),
        BlockBuilderFault::UnprovedFact(BlockProofFault::Still(store)) => (
            "a plan's rows write the state that they read, by one table, and no parameter of the plan says how many rows run: the plan, the store of states",
            two(plan, store as i64),
        ),
        BlockBuilderFault::UnprovedFact(BlockProofFault::Low) => (
            "a kernel that reads a group of rows has a table of first positions that no writer of a store read a window back fills, with that many positions: the plan",
            one(plan),
        ),
        BlockBuilderFault::UnprovedFact(BlockProofFault::Counts) => (
            "a table of a plan's inbox is counted by a parameter that no record sets to that count, or that the plan does not have: the plan",
            one(plan),
        ),
        BlockBuilderFault::UnprovedFact(BlockProofFault::Writer) => (
            "a table that a kernel's own writer fills was found for tables, pages or token rows that are not the plan's: the plan",
            one(plan),
        ),
        BlockBuilderFault::UnprovedFact(
            BlockProofFault::Upload(UploadFault { unit, fact, cause }),
        ) => (
            match cause {
                FactCause::NotProved => "a copy of a plan's inbox states a fact that follows from no law of the inbox's tables: the plan, the unit, the fact behind the unit's event",
                FactCause::NoValue => "a copy of a plan's inbox states a fact with a number that has no value: the plan, the unit, the fact behind the unit's event",
                FactCause::False => "a copy of a plan's inbox states a fact that is false: the plan, the unit, the fact behind the unit's event",
                FactCause::Repeated => "a copy of a plan's inbox states that values are apart, and two are one: the plan, the unit, the fact behind the unit's event",
                FactCause::Value => "a copy of a plan's inbox states that values are apart, and one is below 0 or too large: the plan, the unit, the fact behind the unit's event",
                FactCause::NotInteger => "a copy of a plan's inbox states a fact that is not one of whole numbers: the plan, the unit, the fact behind the unit's event",
            },
            with(two(plan, unit as i64), fact as i64),
        ),
    }
}

/// Why the path to the devices did not open: words, and the numbers that say where.
fn path_refused(e: PathRefused) -> OpenRefusedWire {
    let (why, numbers): (&'static str, Vec<i64>) = match e {
        PathRefused::Depth => (
            "no submission may be on its way, or too many for their slots",
            Vec::new(),
        ),
        PathRefused::Home { plan, alloc } => (
            "a plan's allocation has no home on its device: the plan, the allocation",
            two(plan as i64, alloc as i64),
        ),
        PathRefused::CacheUnit { plan, buffer } => (
            "a buffer with the pages or the states of a store has no home of its own, or units of two lengths: the plan, the buffer",
            two(plan as i64, buffer as i64),
        ),
        PathRefused::EmptyRange { home } => (
            "a home in device memory has no byte: the home",
            one(home as i64),
        ),
        PathRefused::RangeOnNoGpu { home, row } => (
            "a home is asked of a device id that is no GPU's: the home, the id",
            two(home as i64, row as i64),
        ),
        PathRefused::Table(e) => table(e),
        PathRefused::TableSize => ("the numbers of a block table make no table", Vec::new()),
        PathRefused::UpdateTwice { plan } => (
            "a plan is said to write two block tables: the plan",
            one(plan as i64),
        ),
        PathRefused::CacheTable(_) => (
            "a cache's pages are not looked up in its own store's block table",
            Vec::new(),
        ),
        PathRefused::PlanTables { plan, why: _ } => (
            "a plan looks a store's pages up in another store's block table: the plan",
            one(plan as i64),
        ),
        PathRefused::PassTable { plan, why: _ } => (
            "a plan that only proposes finds its rows by a table that is not the engine's: the plan",
            one(plan as i64),
        ),
        PathRefused::PassFront { plan, loads, reserved: kept } => (
            "the passes of a plan that only proposes load pages at the front of their rows whatever their list says, and the store sets fewer aside: the plan, the pages, those set aside",
            vec![plan as i64, loads as i64, kept as i64],
        ),
        PathRefused::TableTwice { buffer } => (
            "two block tables share a buffer or an allocation: the buffer",
            one(buffer as i64),
        ),
        PathRefused::UpdateKind { plan } => (
            "a plan said to write a block table runs steps or loads the weights: the plan",
            one(plan as i64),
        ),
        PathRefused::Caches(_) => ("the caches of the plans do not read", Vec::new()),
        PathRefused::Stores => ("a cache of the plans has no store", Vec::new()),
        PathRefused::CopyNumbers { plan, why } => match why {
            NoNumbers::Fact { fact } => (
                "a plan that copies reads something that is no whole page and no whole state: the plan, the fact",
                two(plan as i64, fact as i64),
            ),
            NoNumbers::Rows { fact } => (
                "a plan copies pages of two lengths, or a state beside pages: the plan, the fact",
                two(plan as i64, fact as i64),
            ),
            NoNumbers::Param { param } => (
                "a parameter of a plan that copies says two things, or is none of the plan's: the plan, the parameter",
                two(plan as i64, param as i64),
            ),
            NoNumbers::Nothing => (
                "a plan that copies reads no page and no state by a number of its record: the plan",
                one(plan as i64),
            ),
        },
        PathRefused::Offload(why) => no_offload_plans(why),
        PathRefused::HostCachePlaces { kind, places } => (
            "of the places in the host's memory a store of pages, or the states behind them, has none, or more than have a number: the store, its places",
            two(kind as i64, places as i64),
        ),
        PathRefused::TooFewSlots { plan, needs, has } => (
            "a plan copies more pieces at once than the places in the host's memory have room for: the plan, its pieces of one length, the room",
            vec![plan as i64, needs as i64, has as i64],
        ),
        PathRefused::CopyOfTwoStores { plan } => (
            "a plan copies out of two stores at once: the plan",
            one(plan as i64),
        ),
        PathRefused::TablePool { cache } => (
            "a cache's store names no block table of its own pool: the cache",
            one(cache as i64),
        ),
        PathRefused::Pool(_) => ("a cache's buffer does not hold its store's pages", Vec::new()),
        PathRefused::ReservedPages(why) => reserved_pages(why),
        PathRefused::Sources { plan, why: _ } => (
            "where an event reads on the host is not known: the plan",
            one(plan as i64),
        ),
        PathRefused::Copy { plan, event } => (
            "a copy goes through a host buffer that no slot can stand for: the plan, the event",
            two(plan as i64, event as i64),
        ),
        PathRefused::LoadReads => ("the load plan reads something back", Vec::new()),
        PathRefused::HostRow { plan } => (
            "the host's units of a plan run on no host: the plan",
            one(plan as i64),
        ),
        PathRefused::Writer { plan, why: _ } => (
            "a plan's inbox cannot be written: the plan",
            one(plan as i64),
        ),
        PathRefused::Block { plan, why } => block(plan, why),
        PathRefused::PluginTables { plan, why } => {
            let numbers = match why.unit {
                Some(unit) => two(plan as i64, unit as i64),
                None => one(plan as i64),
            };
            (why.why, numbers)
        },
        PathRefused::Sizes { plan } => (
            "the sizes of a plan's memory have no value: the plan",
            one(plan as i64),
        ),
        PathRefused::LoadAlone => ("the deployment has no plan but the load", Vec::new()),
        PathRefused::TwoRows { gpu, len } => (
            "a GPU takes slots of one length on two hosts: the GPU, the length",
            two(gpu as i64, len as i64),
        ),
        PathRefused::SlotRow { gpu, host } => (
            "a slot of a GPU would lie on a host that is not its home: the GPU, the host",
            two(gpu as i64, host as i64),
        ),
        PathRefused::FillOrder { plan, fill: _, event } => (
            "an event takes the slot that a fill left for its upload: the plan, the event",
            two(plan as i64, event as i64),
        ),
        PathRefused::FillOffHomeHost { plan } => (
            "a fill does not read on the home host of its GPU: the plan",
            one(plan as i64),
        ),
        PathRefused::ReadOnHomeHost { plan } => (
            "a plan reads an output on the home host of a GPU: the plan",
            one(plan as i64),
        ),
        PathRefused::Memory(e) => return memory(e),
        PathRefused::GpuMemory { gpu, needed, given, asked, fault } => {
            return OpenRefusedWire::DeviceMemory {
                device: gpu,
                needs: needed,
                gave: given,
                refused: asked,
                why: fault.reason.to_owned(),
                code: fault.code(),
            };
        },
        PathRefused::AddressesExhausted => ("no address is left for an inbox", Vec::new()),
        PathRefused::Homes(_) => ("the homes do not fit the plans", Vec::new()),
        PathRefused::Source(_) => (
            "a host buffer that its plan never writes is no inbox",
            Vec::new(),
        ),
        PathRefused::Written(_) => (
            "an event writes a host buffer whose home is an inbox or a weight",
            Vec::new(),
        ),
        PathRefused::TableRangeWritten { plan, buffer } => (
            "a plan may store into a block table, or a buffer has no home: the plan, the buffer",
            two(plan as i64, buffer as i64),
        ),
        PathRefused::Rows(_) => (
            "the devices' and the hosts' numbers do not match the plans",
            Vec::new(),
        ),
        PathRefused::Moved { plan } => (
            "a captured graph has a buffer at another place than the memory that is there for it: the plan",
            one(plan as i64),
        ),
        PathRefused::Capture(e) => {
            let (why, numbers) = capture(e);
            return OpenRefusedWire::Startup { why, numbers };
        },
    };
    startup(why, numbers)
}

/// Why a rule whose steps may read a token on the GPU has nothing to put in the leaf of such a
/// step.
fn filler(why: FillerRefusal) -> &'static str {
    match why {
        FillerRefusal::Width => "the row that stands for a word that only the GPU has is not as wide as a row of the input",
        FillerRefusal::Codecs => "the row that stands for a word that only the GPU has is two numbers to the step schema and to a plan",
        FillerRefusal::Word => "the row that stands for a word that only the GPU has is a word of the rule",
    }
}

/// What of the step schema or its stores no engine can keep.
fn schema(e: StepSchemaRefused) -> (&'static str, Vec<i64>) {
    let n = |x: usize| bytes(x as u64);
    match e {
        StepSchemaRefused::NoDecode { at } => (
            "the deployment has no decode program at this place: the place",
            vec![bytes(at)],
        ),
        StepSchemaRefused::Caches => (
            "the plans' facts about their caches cannot be read, and there is more than one store",
            Vec::new(),
        ),
        StepSchemaRefused::Read { node, input } => (
            "the graph reads a value of another step, over an edge or from a store that is not known: the node, its input",
            vec![n(node), n(input)],
        ),
        StepSchemaRefused::Edge { edge } => (
            "the rule goes on over an edge that the step schema does not have: the edge",
            vec![bytes(edge)],
        ),
        StepSchemaRefused::RowWidth => ("a row of a request's input is too wide", Vec::new()),
        StepSchemaRefused::Places => (
            "the model takes inputs beside the words, and their places are not known by a word",
            Vec::new(),
        ),
        StepSchemaRefused::Engine { stores, reads, kinds } => (
            "the engine cannot keep the step schema with its stores: the stores, the reads across steps, the kinds of input beside the words",
            vec![n(stores), n(reads), n(kinds)],
        ),
        StepSchemaRefused::Cache { cache, store } => (
            "a cache takes its pages from a store that has no block table of its own: the cache, the store",
            vec![n(cache), n(store)],
        ),
        StepSchemaRefused::Cells { plan, cells, stores } => (
            "a plan's caches are not those of the stores that the graph reads: the plan, its caches, the stores",
            vec![n(plan), n(cells), n(stores)],
        ),
        StepSchemaRefused::Backs { said, stores } => (
            "it is said of more stores how much they keep than there are: how many are said, how many there are",
            vec![n(said), n(stores)],
        ),
        StepSchemaRefused::NoTable { store } => (
            "a store that keeps the last steps alone has no block table, or pages without cells: the store",
            vec![n(store)],
        ),
        StepSchemaRefused::Taken => (
            "the rule or the request slots' states of this startup were taken before",
            Vec::new(),
        ),
        StepSchemaRefused::Delivery { delivery_edge_count: kept } => (
            "later steps go on over an edge that the step schema does not have: how many such edges the rule names",
            vec![n(kept)],
        ),
    }
}

/// Why the engine opened no session.
pub(crate) fn session(e: SessionRefused) -> OpenRefusedWire {
    let (why, numbers): (&'static str, Vec<i64>) = match e {
        SessionRefused::Path(e) => return path_refused(e),
        SessionRefused::Load(f) => {
            let (why, numbers) = path(f);
            return OpenRefusedWire::Startup { why, numbers };
        },
        SessionRefused::Weights => (
            "the checkpoint's files do not have a weight that the load plan reads",
            Vec::new(),
        ),
        SessionRefused::LoadReadsBack => (
            "the load plan brings something back, which nobody reads",
            Vec::new(),
        ),
        SessionRefused::Schema(why) => {
            let (why, numbers) = schema(why);
            return OpenRefusedWire::Startup { why: why.to_owned(), numbers };
        },
        SessionRefused::Window { plan, store } => {
            let why =
                "the graph reads a store of pages a window back and a plan's record block has no word for the pages that left, or the reverse: the plan, the store";
            return OpenRefusedWire::Startup {
                why: why.to_owned(),
                numbers: two(bytes(plan as u64), bytes(store as u64)),
            };
        },
        SessionRefused::RequestExceedsPlanRange {
            plan,
            store,
            max_request_tokens: places,
            most,
        } => {
            let why =
                "a request may have more rows than a plan speaks of in a store of pages whose old ones leave: the rows, those of the plan, the plan, the store";
            let numbers = with(
                with(two(bytes(places), bytes(most)), bytes(plan as u64)),
                bytes(store as u64),
            );
            return OpenRefusedWire::Startup { why: why.to_owned(), numbers };
        },
        SessionRefused::WindowElsewhere { store } => {
            let why =
                "a store of pages is said to keep the last steps of a request alone, and its block table is not at the place where the graph names the store: the store";
            return OpenRefusedWire::Startup {
                why: why.to_owned(),
                numbers: one(bytes(store as u64)),
            };
        },
        SessionRefused::WindowReads { store, back, reads } => {
            let why =
                "the graph reads a store of pages farther back than it is said to keep: the store, the steps it keeps, the steps read, 0 for all of them";
            let numbers = with(
                two(bytes(store as u64), bytes(back as u64)),
                bytes(
                    match reads {
                        Some(n) => n as u64,
                        None => 0,
                    },
                ),
            );
            return OpenRefusedWire::Startup { why: why.to_owned(), numbers };
        },
        SessionRefused::WindowUnsaid { store, reads } => {
            let why =
                "a store of pages is said to keep every page of a request, and the graph reads its last steps alone: the store, the steps read";
            return OpenRefusedWire::Startup {
                why: why.to_owned(),
                numbers: two(bytes(store as u64), bytes(reads as u64)),
            };
        },
        SessionRefused::Values(why) => {
            let (why, numbers) = match why {
                ValuesRefused::WholeRequest { kind } => (
                    "a kind of input is one for the whole request, and this server takes those alone that have places in the prompt: the kind",
                    one(bytes(kind as u64)),
                ),
                ValuesRefused::HostCachePages { kind } => (
                    "the model takes inputs beside the words, and with them no chat is kept in the host's memory yet: the kind",
                    one(bytes(kind as u64)),
                ),
                ValuesRefused::NoPlan { kind } => (
                    "the model takes a kind of input beside the words, and no plan computes what its places stand for: the kind",
                    one(bytes(kind as u64)),
                ),
                ValuesRefused::TooWide { tokens: rows, most, .. } => (
                    "the places of one input are computed together, and no plan has so many rows: the places, the most rows",
                    two(bytes(rows), bytes(most)),
                ),
                ValuesRefused::WiderThanWindow { tokens: rows, window, .. } => (
                    "the places of one input are computed together, and are more than the steps that a layer of the model sees: the places, the steps",
                    two(bytes(rows), bytes(window)),
                ),
            };
            return OpenRefusedWire::Startup { why: why.to_owned(), numbers };
        },
        SessionRefused::WindowsUnlike { first, store } => {
            let why =
                "two stores of pages whose old ones leave keep another number of steps or have pages of another number, and a record names one number of pages for both: the two stores";
            return OpenRefusedWire::Startup {
                why: why.to_owned(),
                numbers: two(bytes(first as u64), bytes(store as u64)),
            };
        },
        SessionRefused::WindowRoom { store, back, lacks } => {
            let why = match lacks {
                Unfit::One => "a store of pages whose old ones leave has too few of them for one request, or its block table too few entries: the store, the steps it is said to keep",
                Unfit::Row => "the block table of a store of pages whose old ones leave has too few entries for the steps that a record adds: the store, the steps it is said to keep",
            };
            return OpenRefusedWire::Startup {
                why: why.to_owned(),
                numbers: two(bytes(store as u64), bytes(back as u64)),
            };
        },
        SessionRefused::StoresNotOpened => (
            "the plans disagree about the size of a store that the library brings itself, or it has room for no request",
            Vec::new(),
        ),
        SessionRefused::OfferedUnitsMissing => (
            "a store that the library brings offers its units to the request slots and has none",
            Vec::new(),
        ),
        SessionRefused::MixedStores => (
            "a store that the library brings hands out its own units, and another one offers its units to the request slots: a session takes stores of one kind",
            Vec::new(),
        ),
        SessionRefused::StoreManagedInFlight { submissions } => {
            let why =
                "a store that the library brings hands out its own units and takes one submission in flight: the submissions asked for";
            return OpenRefusedWire::Startup {
                why: why.to_owned(),
                numbers: vec![bytes(submissions as u64)],
            };
        },
        SessionRefused::NoSparePlace { kind, live, places } => {
            let why = "the store of ".to_owned().concat(kind).concat(
                " hands out its own units and has no place beside those of the live requests, so none could be preempted: build the plans with more units, or allow fewer live requests: the live requests, those that the store holds",
            );
            return OpenRefusedWire::Startup { why, numbers: two(bytes(live), bytes(places)) };
        },
        SessionRefused::PlanLacksStore { plan, store } => {
            let why =
                "a plan runs steps and does not have a store of the library that another plan has: the plan, and the store's number";
            return OpenRefusedWire::Startup {
                why: why.to_owned(),
                numbers: two(bytes(plan as u64), bytes(store as u64)),
            };
        },
        SessionRefused::NoRequestSlots => (
            "a session needs a request slot for each request that runs, and was asked for with none",
            Vec::new(),
        ),
        SessionRefused::PlanHasSeveralStores { plan, stores } => {
            let why =
                "a session serves one store of a plan that keeps states for requests, and a plan that runs steps has more: the plan, and how many stores it has";
            return OpenRefusedWire::Startup {
                why: why.to_owned(),
                numbers: two(bytes(plan as u64), bytes(stores as u64)),
            };
        },
        SessionRefused::RoundsLeaveSeveral { units } => (
            "a rule whose answers are blocks written in rounds keeps one state a request, and a plan keeps more: the most states of a request",
            vec![bytes(units as u64)],
        ),
        SessionRefused::RoundsNeedRequestSlots => (
            "a rule whose answers are blocks written in rounds keeps its states by request slots, and the library's store hands out its units itself",
            Vec::new(),
        ),
        SessionRefused::RoundsBesidePass { plan } => (
            "a rule whose answers are blocks written in rounds has no token to propose behind, and a plan only proposes tokens: the plan",
            vec![bytes(plan as u64)],
        ),
        SessionRefused::PromptLeavesState { plan } => (
            "a rule whose answers are blocks written in rounds has its first round go on from no state, and a plan of prompts leaves one: the plan",
            vec![bytes(plan as u64)],
        ),
        SessionRefused::RequestLeaf { plan, leaf, why } => {
            let why = match why {
                LeafUnkept::Moves => "a plan of token rows reads a leaf that the decode rule gives by the request, and the rule does not say that it is one value at all steps: the plan, the leaf",
                LeafUnkept::Narrow => "a plan of token rows reads a leaf that the decode rule gives by the request from a column that does not hold every word of 32 bits: the plan, the leaf",
            };
            return OpenRefusedWire::Startup {
                why: why.to_owned(),
                numbers: two(bytes(plan as u64), bytes(leaf)),
            };
        },
        SessionRefused::StoreRoom { kind, record, places } => {
            let why = "the store of ".to_owned().concat(kind).concat(
                " holds fewer requests than the largest record: build the plans with more units of it, or with smaller records: the requests of the record, those of the store",
            );
            return OpenRefusedWire::Startup { why, numbers: two(bytes(record), bytes(places)) };
        },
        SessionRefused::NoStatePerStep { kind } => {
            let why =
                "the decode rule may add several steps a record, and the store of ".to_owned().concat(
            kind).concat(
                " keeps fewer states a request in every plan: a rejected proposed token could not be taken back",
            );
            return OpenRefusedWire::Startup { why, numbers: Vec::new() };
        },
        SessionRefused::StepInputForm => ("a row of a request's input is no integer", Vec::new()),
        SessionRefused::Filler(why) => (filler(why), Vec::new()),
        SessionRefused::DepthOnSeveral => (
            "on more than one GPU a session has no more submissions on their way than its card was tried with: one that is queued behind an aborted collective can end the process",
            Vec::new(),
        ),
        SessionRefused::FeedOnSeveral => (
            "the plans let a step take its word on the GPU, and only the first of several GPUs has it",
            Vec::new(),
        ),
    };
    startup(why, numbers)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_runtime_plugin::plugin::backend::{Fault, FaultKind, FaultOrigin};

    /// **A launch that no record can send is named to the operator**, by its plan, its event, the
    /// cause and the launch of the event, and a capture that the driver failed by the driver's
    /// code: each in words of its own.
    #[test]
    fn a_refused_launch_is_named_by_plan_event_and_cause() {
        let said = |e| match session(SessionRefused::Path(PathRefused::Capture(e))) {
            OpenRefusedWire::Startup { why, numbers } => (why, numbers),
            _ => (String::new(), vec![]),
        };
        let fault = Fault::ours(
            FaultKind::NotEnqueued,
            FaultOrigin::Backend,
            "another block",
            Some(1200),
        );
        let refused = said(PlansNotCaptured::Refused {
            plan: 7,
            event: 71,
            fault,
        });
        assert_eq!(refused.1, [7, 71, 1200]);
        assert!(
            refused
                .0
                .ends_with("the plan, the event: another block, its place in the call"),
            "{}",
            refused.0
        );
        let order = said(PlansNotCaptured::Order {
            plan: 7,
            first: 70,
            event: 71,
        });
        assert_eq!(order.1, [7, 70, 71]);
        let graph = said(PlansNotCaptured::Graph(Fault::driver(
            FaultKind::Device,
            700,
        )));
        assert_eq!(graph.1, [700]);
        assert!(
            graph
                .0
                .ends_with("the driver gave an error, the driver's code"),
            "{}",
            graph.0
        );
    }

    /// **An author of a plan reads which fact of which unit has no law**, and why; and which part
    /// or which input it is where that is the cause.
    #[test]
    fn a_plan_whose_inbox_cannot_be_written_is_said_with_its_fact() {
        let said = |why| match session(SessionRefused::Path(PathRefused::Block { plan: 4, why })) {
            OpenRefusedWire::Startup { why, numbers } => (why, numbers),
            _ => (String::new(), vec![]),
        };
        let upload = |cause| {
            BlockBuilderFault::UnprovedFact(BlockProofFault::Upload(UploadFault {
                unit: 1,
                fact: 32,
                cause,
            }))
        };
        let all = [
            (BlockBuilderFault::Columns, "two that share a byte", vec![4]),
            (
                BlockBuilderFault::ShortList {
                    places: 31,
                    needed: 32,
                },
                "fewer places than a step",
                vec![4, 31, 32],
            ),
            (
                BlockBuilderFault::UnprovedFact(BlockProofFault::Parts),
                "leave a byte of it out",
                vec![4],
            ),
            (
                BlockBuilderFault::UnprovedFact(BlockProofFault::Unjudged(2)),
                "has no table",
                vec![4, 2],
            ),
            (
                BlockBuilderFault::UnprovedFact(BlockProofFault::Leaf(9)),
                "the entry fact",
                vec![4, 9],
            ),
            (
                BlockBuilderFault::UnprovedFact(BlockProofFault::Still(1)),
                "by one table",
                vec![4, 1],
            ),
            (
                BlockBuilderFault::UnprovedFact(BlockProofFault::Low),
                "of first positions",
                vec![4],
            ),
            (
                BlockBuilderFault::UnprovedFact(BlockProofFault::Counts),
                "no record sets to that count",
                vec![4],
            ),
            (
                BlockBuilderFault::UnprovedFact(BlockProofFault::Writer),
                "a kernel's own writer",
                vec![4],
            ),
            (
                upload(FactCause::NotProved),
                "follows from no law",
                vec![4, 1, 32],
            ),
            (upload(FactCause::NoValue), "has no value", vec![4, 1, 32]),
            (upload(FactCause::False), "is false", vec![4, 1, 32]),
            (upload(FactCause::Repeated), "two are one", vec![4, 1, 32]),
            (
                upload(FactCause::Value),
                "below 0 or too large",
                vec![4, 1, 32],
            ),
            (
                upload(FactCause::NotInteger),
                "not one of whole numbers",
                vec![4, 1, 32],
            ),
        ];
        for (why, words, numbers) in all {
            let got = said(why);
            assert!(
                got.0.contains(words) && got.1 == numbers,
                "{why:?}: {got:?}"
            );
        }
    }

    /// No cause that a refusal of a block carries is passed over by `_` in `block`.
    #[test]
    fn each_cause_of_a_block_is_said() {
        let text = include_str!("not_started.rs");
        let body = text
            .split_once("\nfn block(")
            .and_then(|(_, t)| t.split_once("\n}\n"))
            .map_or("", |(b, _)| b);
        let words: Vec<&str> = body
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .collect();
        assert!(
            words.contains(&"FactCause") && !words.contains(&"_"),
            "{body}"
        );
    }

    /// The operator reads which store it is, both numbers and what to change.
    #[test]
    fn a_store_smaller_than_a_record_is_said_by_its_name() {
        let said = session(SessionRefused::StoreRoom {
            kind: "test/states",
            record: 64,
            places: 32,
        });
        assert!(
            matches!(&said, OpenRefusedWire::Startup { why, numbers } if why.starts_with("the store of test/states holds fewer") && numbers[..] == [64, 32]),
            "{said:?}"
        );
    }

    /// The operator reads how long a request may get, how long the plan allows, and where: the plan
    /// and the store.
    #[test]
    fn a_request_longer_than_a_plan_speaks_of_is_said_by_both_lengths() {
        let said = session(SessionRefused::RequestExceedsPlanRange {
            plan: 3,
            store: 1,
            max_request_tokens: 65,
            most: 64,
        });
        assert!(
            matches!(&said, OpenRefusedWire::Startup { why, numbers } if why.contains("more rows than a plan speaks of") && numbers[..] == [65, 64, 3, 1]),
            "{said:?}"
        );
    }

    /// What no engine can keep of the step schema is said by its place, with the numbers of that
    /// place alone.
    #[test]
    fn a_step_schema_that_no_engine_keeps_is_said_by_its_place() {
        let said = |why| match session(SessionRefused::Schema(why)) {
            OpenRefusedWire::Startup { why, numbers } => (why, numbers),
            other => panic!("{other:?}"),
        };
        let (why, numbers) = said(StepSchemaRefused::Cells {
            plan: 7,
            cells: 3,
            stores: 2,
        });
        assert!(
            why.starts_with("a plan's caches are not those of the stores") && numbers == [7, 3, 2],
            "{why} {numbers:?}"
        );
        let (why, numbers) = said(StepSchemaRefused::Delivery {
            delivery_edge_count: 1,
        });
        assert!(
            why.starts_with("later steps go on over an edge") && numbers == [1],
            "{why} {numbers:?}"
        );
    }

    /// The operator reads which store cannot take a rejected proposed token back.
    #[test]
    fn a_rule_of_several_steps_with_a_store_of_one_state_is_said_by_the_store() {
        let said = session(SessionRefused::NoStatePerStep {
            kind: "test/states",
        });
        assert!(
            matches!(&said, OpenRefusedWire::Startup { why, numbers } if why.contains("the store of test/states keeps fewer states") && numbers.is_empty()),
            "{said:?}"
        );
    }

    /// Bytes past the largest number that a refusal can say are that number, and a slot that the
    /// vendor refuses is the host's, with the code.
    #[test]
    fn a_refusal_for_memory_says_the_host_and_its_numbers() {
        let over = memory(ArenaRefused::TooLarge {
            needed: u128::MAX,
            limit: 512,
        });
        assert_eq!(
            over,
            OpenRefusedWire::PinnedMemory {
                needs: u64::MAX,
                may: 512
            }
        );
        let slot = memory(ArenaRefused::Failed {
            fault: Fault::driver(FaultKind::Device, 2),
        });
        assert!(
            matches!(&slot, OpenRefusedWire::PinnedRefused { code: Some(2), .. }),
            "{slot:?}"
        );
    }
}
