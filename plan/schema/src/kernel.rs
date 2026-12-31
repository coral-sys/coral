//! Kernels as data, and what a plan builder asks for: [`KernelCatalogWire`], [`NeedWire`],
//! [`BuiltWire`]. Only the builders read them. A wrong pick is refused by the plan verifier, or
//! costs speed.
use crate::contract_entry::EntryOrigin;
use crate::data::*;
use crate::declared::OpModeWire;
use crate::ids::{BufferIxWire, ParamIxWire};
use crate::model::LeafCodecWire;
use crate::origin::DeclarationOriginWire;
use crate::text_read::TextRead;

/// The size of a plan's records: the most requests in one record and the most steps over all of
/// them. A kernel's code and cost depend on both.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct BatchBucketWire {
    /// The most requests in one record.
    pub requests: u64,
    /// The most steps in one record, over all its requests.
    pub tokens: u64,
}

/// What one item of a contract's batch is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ItemFormWire {
    /// One row.
    Row,
    /// One request.
    Request,
}

/// Which part of the op the kernel computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PartNeedWire {
    /// The whole op.
    Whole,
    /// Part `index` of `count` along `axis`.
    Split {
        /// The axis.
        axis: AxisWire,
        /// This part.
        index: u64,
        /// How many parts there are.
        count: u64,
    },
    /// Rank `rank`'s copy of `count`: the whole op, computed on every rank (a Replicate rewrite's
    /// copy). The binding names the copy by a sub local to the rank (1, and 2 for a second copy the
    /// kernel keeps); the builder numbers them.
    Copy {
        /// This rank.
        rank: u64,
        /// How many ranks compute it.
        count: u64,
    },
    /// What all `count` ranks compute of a stretch of the graph, in one list: between two joins
    /// rank 0's ops, then rank 1's. A part has the sub of its part, a value that is joined or
    /// computed once has sub 0, and a rank's copy has a sub local to that rank, so two ranks'
    /// copies have one name here. The rank of a port or an output is that of its buffer's role, and
    /// the rank of a body node that of its op; the builder numbers the copies by it.
    AllRanks {
        /// How many ranks there are.
        count: u64,
    },
    /// A step over a value that each of `count` ranks has some rows of, rank `q` those from `q`
    /// times its share on. Of one rank: the whole op for its own rows, of which the need's rows are
    /// the count. Of all ranks: the sum of their parts, each row on its owner alone, or the rows of
    /// all owners on every rank; how many rows rank `q` has is the parameter `c<q>`.
    ByRows {
        /// How many ranks there are.
        count: u64,
    },
    /// The whole op as one value, which each of `count` ranks computes from its own copies of the
    /// inputs, all in one unit.
    Alike {
        /// How many ranks there are.
        count: u64,
    },
}

/// How the state a kernel reads or writes is laid out. The contract gets one buffer per role and
/// addresses it from its first byte; the builder's frame says which bytes of the store that buffer
/// is. What a page is in a store of pages, a unit is in a store of states.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StateShapeWire {
    /// Bytes from one page of the region to the next.
    pub unit_stride_bytes: u64,
    /// Rows one page holds; of a store of states, the states of a unit.
    pub cells_per_unit: u64,
    /// The region's place in its store: the layer's index, where each layer has one region.
    pub layer: u64,
    /// The most requests the deployment holds at once, not rows of a page: the rows of a table that
    /// has one for each request and stays on the device.
    pub max_requests: u64,
    /// The store.
    pub store: u64,
    /// The store's units. `None`: as many as the parameter `pages` of this need says, which counts
    /// this store alone.
    pub units: Option<u64>,
    /// How many steps a step reads of the store: of pages the last `b`, itself among them, of
    /// states the `b` older ones. `None`: all. With `Some(b)` a request gives the units behind them
    /// back, so a kernel finds a request's units from another first one on.
    pub steps_read: Option<u64>,
}

/// What stands behind a table's role where the table is of [`NeedWire::second_state_layout`]'s
/// store.
pub const SECOND: &str = "_2";

/// Which steps of a record compute an op.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepsWire {
    /// Every step.
    All,
    /// Only the steps that emit: some stage without outputs does not instantiate the op, so its
    /// items are the record's picks, not its rows.
    Emitting,
}

/// One node of the graph that needs a kernel.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct NeedOpWire {
    /// The node.
    pub node: NodeIdWire,
    /// Whether to compute the node's value, store it or gather it.
    pub mode: OpModeWire,
    /// Which steps compute it.
    pub steps: StepsWire,
    /// The source of each input of the node, in the graph's order; `sub` says which copy or part.
    pub inputs: Vec<NodeIdWire>,
    /// Its op: a row of `NeedWire::policy.ops`, which holds the family's id and the attribute
    /// words. A contract's body names the op by this number.
    pub op: u64,
    /// Its value's element count.
    pub len: u64,
}

/// What a plan builder needs next. It names no kernel.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct NeedWire<'a> {
    /// The plan's op and codec tables.
    pub policy: &'a PolicyWire,
    /// The number format of each client input and output, as the model fixes it
    /// (`ModelWire::leaves`): a kernel must read an input's numbers in it.
    pub leaves: &'a [LeafCodecWire],
    /// The device kind and architecture, for example `hip:gfx90a:64`.
    pub target: String,
    /// The nodes from this point of the graph walk on. An entry covers a prefix of them.
    pub ops: Vec<NeedOpWire>,
    /// The plan's rows.
    pub bucket: BatchBucketWire,
    /// The most rows of a record that give an output, where a table names them: one a request, or
    /// more where a decode rule takes several words of one.
    pub max_picked_tokens: u64,
    /// What one item is.
    pub item: ItemFormWire,
    /// Which part of the ops.
    pub part: PartNeedWire,
    /// The layout of the first region among those that the model gives the ops which the entry
    /// takes: one that takes the most of them. `None`: these have none, though ops behind them may.
    pub state_layout: Option<StateShapeWire>,
    /// The layout of the first region of ANOTHER store that these ops read as kept or keep a value
    /// in, in their order. A contract for two stores calls the second one's tables by the role that
    /// they have alone with [`SECOND`] behind it, and its pages' parameter `pages_2`.
    pub second_state_layout: Option<StateShapeWire>,
    /// The frame's parameters by role: the number of pages, the live rows, the requests. A contract
    /// that depends on one names it by this number.
    pub params: Vec<(String, ParamIxWire)>,
    /// The rank the contract's launches run on.
    pub rank: u64,
    /// The device they run on, as the plan numbers it.
    pub device: u64,
    /// The device of every rank of the plan, in rank order. A joint contract (a collective)
    /// launches on `ranks[r]` for each rank `r` it spans; it never computes a device number itself.
    pub ranks: Vec<u64>,
}

/// A condition on one word.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum WordRuleWire {
    /// Any word.
    Any,
    /// This word.
    Is(u64),
    /// One of these.
    OneOf(Vec<u64>),
}

/// One op of an entry's pattern.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OpPatternWire {
    /// What the contract does with the op's value.
    pub mode: OpModeWire,
    /// Which steps the contract computes it for; matched exactly.
    pub steps: StepsWire,
    /// The op family's id.
    pub op: String,
    /// One condition per attribute word; an op with another number of words does not match.
    pub words: Vec<WordRuleWire>,
    /// The condition on the value's element count.
    pub len: WordRuleWire,
}

/// The parts an entry computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PartPatternWire {
    /// The whole op.
    Whole,
    /// Any one part of `count` along `axis`.
    Split {
        /// The axis.
        axis: AxisWire,
        /// How many parts there are.
        count: u64,
    },
    /// Any rank's copy of the whole op, computed on each of `count` ranks.
    Copy {
        /// How many ranks compute it.
        count: u64,
    },
    /// The parts, copies and joins of all of `count` ranks, in one unit
    /// ([`PartNeedWire::AllRanks`]). Such an entry covers a need whole or not at all.
    AllRanks {
        /// How many ranks there are.
        count: u64,
    },
    /// A value of which each of `count` ranks has some rows ([`PartNeedWire::ByRows`]).
    ByRows {
        /// How many ranks there are.
        count: u64,
    },
    /// One value that each of `count` ranks computes from its own copies ([`PartNeedWire::Alike`]).
    Alike {
        /// How many ranks there are.
        count: u64,
    },
}

/// What one entry covers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CoversWire {
    /// The device kind and architecture.
    pub target: String,
    /// The ops the contract's body computes, in graph order. Never empty.
    pub ops: Vec<OpPatternWire>,
    /// The row buckets it serves, each matched exactly.
    pub buckets: Vec<BatchBucketWire>,
    /// The item forms it accepts.
    pub items: Vec<ItemFormWire>,
    /// The parts it accepts.
    pub parts: Vec<PartPatternWire>,
    /// The op that has to follow the last of `ops` in the graph's order, by its family and its
    /// words; `None`: any, or none. Two kernels may compute the same ops and lay a value out in two
    /// ways, each for its own readers: this says whose it is. Of a list of words shorter than the
    /// op's own, the others may be any.
    pub followed_by: Option<(String, Vec<WordRuleWire>)>,
}

impl KernelEntryWire {
    /// The entry, for steps behind which the op `op` follows, whose first words are as `words` say
    /// ([`CoversWire::followed_by`]).
    #[must_use]
    pub fn before(mut self, op: &str, words: &[WordRuleWire]) -> Self {
        self.covers.followed_by = Some((op.into(), words.to_vec()));
        self
    }
}

/// What a buffer of the built contract is for. Roles are the entry's words; the builder binds a
/// buffer to each.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BufferRoleWire {
    /// The contract's buffer.
    pub buffer: BufferIxWire,
    /// Its role.
    pub role: String,
    /// The bytes the contract touches in it for this need, from the buffer's first byte. `None`:
    /// the extent depends on the value of a frame parameter (a store of as many pages as the frame
    /// has), so the frame sizes the buffer.
    pub bytes: Option<u64>,
    /// It holds no value before or after the launch, so units may share it. The builder makes it as
    /// large as the plan's largest use.
    pub scratch: bool,
    /// The rank whose device holds it, an index into `NeedWire::ranks`; `None`: the unit's own
    /// rank.
    pub rank: Option<u64>,
    /// It is a table the engine keeps on the device across records (the whole persistent block
    /// table): the plans carry its facts from one record to the next, a table update plan writes
    /// it, and no step's upload stages it. Which table persists is the kernel's word, never
    /// inferred from the facts that name it; every kernel that names the same role says the same,
    /// or the builder refuses.
    pub persistent: bool,
}

/// One entry's contract for one need. Byte extents depend on the rows, the pages and the layer, so
/// they are computed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BuiltWire {
    /// The contract, its launches and code digests included. Ops, codecs and parameters are the
    /// need's numbers; its buffers are numbered from 0 as `buffers` lists them, and the builder
    /// places them in the frame. The builder numbers the launches' `kernel` afterwards, by digest;
    /// their rank and device are the need's.
    pub contract: ContractWire,
    /// A contract that has to run once in a step, in front of the first unit that asks for it, with
    /// the same buffers ([`crate::once`]). It has no port and no output: it leaves the integer
    /// facts that `contract` asks for.
    pub run_first: Option<ContractWire>,
    /// Which graph value each port and output is, and the item maps: only the entry knows its
    /// ports. An output that names a copy of a covered node (`sub` of 1 or more) asks the builder
    /// to replicate that node.
    pub binding: BindingWire,
    /// One role per buffer of the contract.
    pub buffers: Vec<BufferRoleWire>,
    /// Which declaration the contract is, with no place for a buffer yet. `None`: nobody declares
    /// it.
    pub origin: Option<DeclarationOriginWire>,
}

/// One kernel, or a chain launched as one event.
#[derive(Clone)]
pub struct KernelEntryWire {
    /// The entry's id, `org.name/kernel`.
    pub id: String,
    /// What it covers.
    pub covers: CoversWire,
    /// The contract for a need that `covers` matches, or a fixed phrase: a codec the plan does not
    /// list, for example.
    pub build: KernelBuild,
}

/// Why a list has no build for a number of rows. It is the one refusal of a contract's row that a
/// catalog takes for an answer: the kernel is for other steps. Any other is told.
pub const NO_BUILD: &str = "no build of the list takes so many rows";

/// How an entry gives its contract for a need.
#[derive(Clone, Copy)]
pub enum KernelBuild {
    /// Whole, each time.
    Whole(fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>),
    /// Of a text.
    OfText(TextEntry),
}

/// How an entry gives its contract of a text. To read a text is dear, and one is read for many
/// needs, so who asks many of them keeps what was read under its `origin` and asks `read` once for
/// each.
#[derive(Clone, Copy)]
pub struct TextEntry {
    /// Which text it is for a need, at which numbers: all that `read` hangs on.
    pub origin: fn(&NeedWire<'_>) -> Result<EntryOrigin, &'static str>,
    /// What the text says there.
    pub read: fn(&NeedWire<'_>) -> Result<TextRead, &'static str>,
    /// The contract for a need, of what was read.
    pub built: fn(&TextRead, &NeedWire<'_>) -> Result<BuiltWire, &'static str>,
    /// Makes the contract at a step size, before there is a plan. A catalog is laid out without it,
    /// for to make a contract is dear: [`KernelCatalogWire::unmade`] asks it.
    pub made: fn(BatchBucketWire) -> Result<(), &'static str>,
}

impl KernelBuild {
    /// The contract for `need`, asked by itself.
    ///
    /// # Errors
    ///
    /// The entry has none for it.
    pub fn of(&self, need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
        match self {
            KernelBuild::Whole(build) => build(need),
            KernelBuild::OfText(text) => (text.built)(&(text.read)(need)?, need),
        }
    }
}

/// **A kernel that stores the weights of one product anew**, where the steps read their numbers in
/// another order than the file has them. The load plan runs it once a product, and the weights are
/// the same values.
#[derive(Clone)]
pub struct WeightRelayoutKernelWire {
    /// Its id, `org.name/kernel`.
    pub id: String,
    /// The contract for the weights of a product of so many inputs, with so many outputs each. Its
    /// first buffer has them one behind the other, each as its file has it, and its second one as
    /// the steps read them. A fixed phrase where it is for other sizes.
    pub build: fn(&NeedWire<'_>, u64, &[u64]) -> Result<BuiltWire, &'static str>,
}

/// A code object.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CodeImageWire {
    /// Its SHA-256 digest.
    pub digest: [u8; 32],
    /// Its bytes.
    pub bytes: Vec<u8>,
}

/// The classes of steps that a catalog's kernels are cut for on one number of GPUs: a server has
/// one plan for each, in this order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BatchBucketListWire {
    /// How many GPUs share the model.
    pub devices: u64,
    /// The classes.
    pub buckets: Vec<BatchBucketWire>,
}

/// The kernels of one or more crates.
#[derive(Clone, Default)]
pub struct KernelCatalogWire {
    /// The kernels.
    pub entries: Vec<KernelEntryWire>,
    /// Those that store weights anew when the server starts.
    pub weight_relayouts: Vec<WeightRelayoutKernelWire>,
    /// The code objects they launch.
    pub images: Vec<CodeImageWire>,
    /// The classes of steps, at most one list for each number of GPUs. A number without a list has
    /// no plans.
    pub batch_buckets: Vec<BatchBucketListWire>,
}

impl KernelCatalogWire {
    /// **The step sizes that an entry of a text offers and of which its contract can not be made**,
    /// each with the entry's id and why. A plan with one is refused, and one that has no use for it
    /// says nothing, so whoever lays a catalog out asks this in its test. An entry says where its
    /// kernel ends by its place; an entry that is not of a text is not asked.
    #[must_use]
    pub fn unmade(&self) -> Vec<(String, BatchBucketWire, &'static str)> {
        let mut out = vec![];
        for e in &self.entries {
            let KernelBuild::OfText(text) = &e.build else {
                continue;
            };
            for at in &e.covers.buckets {
                if let Err(why) = (text.made)(*at) {
                    out.push((e.id.clone(), *at, why));
                }
            }
        }
        out
    }
}
