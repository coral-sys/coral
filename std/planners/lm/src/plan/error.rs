//! Why a plan was not built ([`BuildError`]).
use super::*;
use coral_plan_schema::select::ClosestEntry;

/// Why a plan was not built.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum BuildError {
    /// A plan that computes the value of an auxiliary input cannot leave it in a unit of its store,
    /// for this reason.
    Made(&'static str),
    /// The plans are for other numbers of GPUs than the placement has.
    OtherCards {
        /// How many GPUs the placement has.
        given: usize,
        /// The numbers of GPUs that the plans are for. Empty: any number except 0.
        serves: Vec<usize>,
    },
    /// The devices of the ranks are not numbered from 1 on without a gap, as the rows of the device
    /// table are.
    DeviceRows {
        /// The device of each rank.
        ranks: Vec<u64>,
    },
    /// The catalog has no list of step classes for this number of GPUs of this kind.
    NoClasses {
        /// The device kind.
        device_kind: String,
        /// How many of them.
        devices: u64,
    },
    /// The catalog's list has no class with at least one row and one step, so a request alone could
    /// give no token.
    NoOneTokenClass,
    /// A class has no more steps than an earlier one for as many requests: it is in the list twice,
    /// or the list does not rise.
    ClassNotAbove {
        /// The class's index in the list.
        class: usize,
        /// The class.
        bucket: BatchBucketWire,
        /// The earlier one.
        earlier: BatchBucketWire,
    },
    /// The catalog chose no kernel for the walk at this step of this class.
    Select {
        /// The class's index.
        class: usize,
        /// The step's index.
        at: usize,
        /// The catalog's reason.
        error: SelectError,
        /// If no entry covers the step: the entry that comes closest, and where it differs. `None`:
        /// no entry begins with the step's operator.
        closest: Option<ClosestEntry>,
    },
    /// The contract that an entry built computes a node that is not among the steps that the entry
    /// says it covers.
    BeyondCover {
        /// The entry.
        entry: String,
        /// The node.
        node: u64,
        /// How many steps the entry says it covers.
        covers: usize,
    },
    /// A chosen contract could not be put into the frame.
    Place {
        /// The entry.
        entry: String,
        /// Why.
        error: PlaceError,
    },
    /// The buffers that an entry lists for the contract it built are not numbered from 0 without a
    /// gap.
    NoRole {
        /// The entry.
        entry: String,
        /// The first number that no listed buffer has.
        buffer: u64,
    },
    /// A buffer of a contract has no single place in the frame: its values are in two frame
    /// buffers, it would start before its frame buffer does, or it follows a buffer whose place or
    /// size is unknown.
    Split {
        /// The entry.
        entry: String,
        /// The contract's buffer.
        buffer: u64,
    },
    /// The bytes of a weight are not known: its view is not a constant offset plus coordinates with
    /// constant bounds.
    WeightSpan {
        /// The weight's reference graph node.
        node: u64,
    },
    /// A weight that a first build reads has no place in the buffers that every plan numbers first,
    /// or its numbers lie in more than one buffer.
    WeightPlace {
        /// The weight's reference graph node.
        node: u64,
    },
    /// On several GPUs, the upload block of a later rank does not have the first rank's members at
    /// the same offsets. So the ranks cannot fill from one inbox block, and their tables would have
    /// two sources.
    InboxBlocks {
        /// The later rank.
        rank: u64,
        /// The block of the picks (`true`) or of the rows.
        picks: bool,
    },
    /// The steps read the weights of a product in another order than their files have them, and no
    /// kernel of the catalog stores them in that order.
    WeightLayout {
        /// The first weight's reference graph node.
        node: u64,
        /// The product's inputs.
        inputs: u64,
        /// The outputs of each weight.
        outputs: Vec<u64>,
        /// Why the last kernel that was asked does not.
        why: &'static str,
    },
    /// No host unit can fill a slot from the whole weight for this weight fact. Its elements are
    /// neither whole numbers of one cell each nor codes with their scales right behind them, or it
    /// names a part (`sub` > 0) that is no cut that the host can make, or it reads more than the
    /// part has.
    WeightPart {
        /// The weight's reference graph node.
        node: u64,
        /// The part's sub (1 + the number of its slice op).
        sub: u64,
        /// What is wrong with it.
        why: &'static str,
    },
    /// The bytes of an upload block are not a whole number of words, so no pair of words would
    /// cover its last bytes.
    BlockWords {
        /// The block's bytes.
        bytes: u64,
    },
    /// Two kernels, of one class or of two, have this weight at different distances from another
    /// weight in the same buffer, so one of them would read wrong bytes.
    TwoPlaces {
        /// The rank.
        rank: u64,
        /// The weight's home.
        home: String,
    },
    /// Two kernels name one table, and only one of them calls it persistent.
    Persistence {
        /// The table's role.
        role: String,
    },
    /// A persistent table has no words, so no run of its rows can be written.
    EmptyTable {
        /// The table's role.
        role: String,
    },
    /// The bytes of a persistent table on a rank are not a whole number of 4-byte words.
    TableBytes {
        /// The table's role.
        role: String,
        /// The rank.
        rank: u64,
        /// Its bytes there.
        bytes: u64,
    },
    /// A persistent table has different sizes on two ranks, so no run length fits both.
    TableSizes {
        /// The table's role.
        role: String,
        /// Each rank with the table's bytes there, one entry for each fact that the plans have
        /// about it.
        sizes: Vec<(u64, u64)>,
    },
    /// A persistent table has more words or bytes than the signed numbers of the plan data can
    /// hold.
    TableTooLong {
        /// The table's role.
        role: String,
        /// The number.
        n: u64,
    },
    /// The kernels do not find the rows of a persistent table by one single width that divides its
    /// words.
    TableRows {
        /// The table's role.
        role: String,
        /// Its words.
        words: u64,
        /// The widths the kernels use, in words.
        widths: Vec<u64>,
    },
    /// Two update plans have the same name: the same table and the same length.
    DuplicateUpdatePlan {
        /// The table's role.
        table: String,
        /// The run's rows.
        rows: u64,
    },
    /// A slot or an inbox of an update plan is not exactly as long as what the plan's copies move.
    RunBytes {
        /// The rank.
        rank: u64,
        /// The home.
        home: String,
        /// Its bytes; `None` if its size is not one number.
        bytes: Option<i64>,
    },
    /// An update plan names a contract that is not there, copies nothing, or has no slot and no
    /// inbox.
    RunCopies {
        /// The table's role.
        table: String,
        /// The run's rows.
        tokens: u64,
    },
    /// The list of the plans and the builder's list about them have different lengths.
    PlanCount {
        /// The plans.
        plans: usize,
        /// The entries in the builder's list.
        out: usize,
    },
    /// Two update plans have the same home for a slot or an inbox, with two different sizes.
    RunHome {
        /// The rank.
        rank: u64,
        /// The home.
        home: String,
    },
    /// An entry fact of a serving plan names a buffer without a home, so the load plan cannot find
    /// its place.
    LoadHome {
        /// The serving plan's buffer.
        buffer: u64,
    },
    /// Two leaves of one upload block have different keys for their items, so one copy cannot carry
    /// both.
    UploadKeys {
        /// The second leaf's reference graph node.
        node: u64,
    },
    /// The model could not be split over the devices.
    NoSplit(String),
    /// A later step reads this node's value, and the model does not name its region.
    KeptOutsideLayers(u64),
    /// A plan keeps this node's value in pages and reads none of it, and it has no table by which
    /// the plans that read it name the pages: what earlier plan invocations kept would be lost.
    KeptAndNotPassedOn {
        /// The node.
        node: u64,
    },
    /// Later steps read this node's value in two ways, for this reason: every step's value and only
    /// those at the ends of blocks, or blocks of two sizes.
    KeptInTwoWays(String),
    /// No kept value lies in this region.
    KeepsNothing(u64),
    /// The model puts this node into a region that it does not list.
    NoRegion {
        /// The node.
        node: u64,
        /// The region.
        region: u64,
    },
    /// The model puts this region into a store that it does not list.
    NoStore {
        /// The region.
        region: u64,
        /// The store.
        store: u64,
    },
    /// The store of this node does not fit the way in which later steps read its value. A value of
    /// all steps so far, or of the last ones, needs a store of pages. One of the step before needs
    /// a store of states that says that a step reads one step back.
    WrongStore {
        /// The node.
        node: u64,
        /// Its store.
        store: u64,
    },
    /// A unit of this store has no cell, or the store says that no step is read from it.
    EmptyStore {
        /// The store.
        store: u64,
    },
    /// A cell of this region has no byte.
    EmptyRegion {
        /// The region.
        region: u64,
    },
    /// A page has no row, or the engine has no slot.
    EmptyPageOrNoSlots,
    /// The number of pages or slots is too large for the plan data's numbers.
    TooMany {
        /// The pages of each store.
        pages: Vec<u64>,
        /// The slots.
        slots: u64,
    },
    /// The target gives a store of states fewer units than its plan invocations need.
    FewStates {
        /// The store.
        store: u64,
        /// The fewest units it needs.
        least: u64,
        /// The units given.
        given: u64,
    },
    /// The target gives page counts for another number of stores than the model has stores of
    /// pages.
    PageCounts {
        /// The model's stores of pages.
        stores: usize,
        /// The numbers given.
        given: usize,
    },
    /// A table finds the requests' pages of two stores, or two tables find those of one. This is
    /// one of the stores.
    StoreTables {
        /// The store.
        store: u64,
        /// The table's role.
        table: String,
    },
    /// No entry fact of a plan finds the pages of this store by a table that outlives a plan
    /// invocation, and the model has another store of pages.
    StoreWithoutTable {
        /// The store.
        store: u64,
    },
    /// The contract of a kernel names the parameter that counts the pages of a store that none of
    /// its nodes touches. It is refused also if that store has as many pages as its own.
    OtherPages {
        /// The entry.
        entry: String,
        /// The parameter.
        param: u64,
    },
    /// A contract has a table of a second store, but its nodes touch only one store.
    NoSecondStore {
        /// The entry.
        entry: String,
        /// The table's role.
        role: String,
    },
    /// The nodes of one kernel touch more than two stores, and a contract has names for only two.
    ManyStores {
        /// The entry.
        entry: String,
        /// The stores, in the order in which the nodes touch them.
        stores: Vec<u64>,
    },
    /// The entry facts of this plan name other stores of pages than those of the first plan, other
    /// tables for them, or the same ones in another order.
    StoreLists {
        /// The plan.
        plan: usize,
    },
    /// A plan invocation of the class may have more rows, requests or outputs than a kernel has
    /// room for in this buffer, since its contract was made for fewer. This is to help the author
    /// of a catalog; the plan verifier checks the size for every output.
    KernelCapacityTooSmall {
        /// The entry.
        entry: String,
        /// The buffer's role.
        role: String,
        /// The rows that it holds.
        holds: u64,
        /// The most that a plan invocation may have.
        most: u64,
    },
    /// The builder says that a row of this plan may have more draft tokens than its class has steps
    /// for, than the plan keeps states for, or than it has room for outputs.
    DraftTokens {
        /// The plan.
        plan: usize,
        /// The number that it says.
        says: u64,
        /// The largest number allowed.
        most: u64,
    },
    /// The builder says that tokens of a request's input may run in this plan, and they may not
    /// ([`check_prompts`]).
    Prompts {
        /// The plan.
        plan: usize,
    },
    /// A plan invocation writes this store in place, and a unit does not have exactly one state.
    /// The state that a rejected draft token wrote could not be undone.
    DraftsInPlace {
        /// The store.
        store: u64,
    },
    /// A class takes several rows of one request, each step makes this value from the value of the
    /// step before, and the chosen kernel reads it as if every row were its request's first: its
    /// contract does not say that a later row continues from the row before it
    /// (`OperandWire::Carry`).
    RecurrentWithoutCarry {
        /// The entry.
        entry: String,
        /// The value's reference graph node.
        node: u64,
        /// The class.
        rows: BatchBucketWire,
    },
    /// The bytes of this region are too many for the plan data's numbers.
    TooLarge {
        /// The region.
        region: u64,
    },
    /// A kernel's buffer for a state holds another value too, has another length than the state's
    /// region, or has no stated length.
    SlotBuffer {
        /// The entry.
        entry: String,
        /// The state's reference graph node.
        node: u64,
        /// The buffer's bytes, if the entry states them.
        bytes: Option<u64>,
        /// The region's bytes.
        region: u64,
    },
    /// A contract names a state by another index than its row's coordinate. Or, where it pins the
    /// request of a row, by another one than the first row of the request's piece (for a state that
    /// it leaves, the last row). A constant index is written by plans for a single request, whose
    /// executions name their steps in another way, so it is refused for a class of one row too.
    SlotKey {
        /// The entry.
        entry: String,
        /// The state's reference graph node.
        node: u64,
    },
    /// A node reads what is kept in a region that its kernel is not told of. A kernel is told of
    /// the node's own region, which is that of the first kept value it reads, and of one region in
    /// another store. The other arrays of a row, which the same nodes read, stand with its first.
    ReadsAnotherLayer {
        /// The node.
        node: u64,
        /// The node whose value it reads.
        source: u64,
    },
    /// The model's `stated` for this region does not fit its use. It is true for a region where a
    /// draft model keeps its rows, or false for one where the model's own step keeps values.
    Stated {
        /// The region.
        region: u64,
        /// What the model says: whether the plans state the values of this region.
        stated: bool,
    },
    /// The draft model does not fit the model or the device.
    Proposer(String),
    /// The row that the draft model takes from the model is not where each plan needs it. It has no
    /// buffer in this plan, or one in another allocation than in the first plan, or this serving
    /// plan does not make it there. Or `unit` writes into its allocation after the unit that makes
    /// the row, or in a plan that does not serve.
    HandedToken {
        /// The plan.
        plan: usize,
        /// The unit that writes there, if that is the reason.
        unit: Option<usize>,
    },
    /// One input of a copy or a part of a reader reads two copies of a node: one in a unit of one
    /// plan, the other in another unit or plan. The certificate names one copy for it.
    TwoCopies {
        /// The copied reference graph node.
        node: u64,
        /// The reader: its reference graph node, and which copy or part of it reads.
        reader: (u64, u64),
        /// Which of its inputs.
        input: u64,
        /// The two copies, that of the earlier use first. The first copy is 0.
        copies: (u64, u64),
    },
    /// Two classes chose kernels that copy a value differently, or a copied node has another
    /// rewrite.
    Rewrite {
        /// The reference graph node.
        node: u64,
    },
}
