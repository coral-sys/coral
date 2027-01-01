//! What a catalog alone asks of a row, to propose a plan with it. No declaration has any of it, so
//! it is not counted as trusted: a start holds what a plan makes of these against the declaration.
use super::Variant;
use crate::buffer::Usage;
use crate::contract::{BufferSaid, BuiltContract, OpDoes, OpSaid};
use crate::formats::all_brought;
use crate::key::PortKey;
use crate::num::{Num, WhyNot};
use crate::ranks::is_in_fact;
use crate::wire::{affine_back, asserts_back, contract_back, view_back};
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::binary::{BinaryFormat, BinaryUse};
use coral_plan_schema::contract_data::{AffineWire, AssertWire, ContractWire, ViewWire};
use coral_plan_schema::contract_entry::EntryOrigin;
use coral_plan_schema::declared::{DeclaredOpText, OpModeWire};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};

/// A buffer as a catalog takes it: its number, its name, its use, and the rank of a contract over
/// several.
pub type BufferRow = (BufferIxWire, &'static str, BinaryUse, Option<u64>);

/// A buffer with its number and its GPU.
type PlacedBuffer<'a> = (&'a BufferSaid, u64, Option<u64>);

#[allow(
    clippy::missing_errors_doc,
    clippy::unnecessary_wraps,
    reason = "the catalogs ask every contract by one set of signatures"
)]
impl<Row: Copy> Variant<Row> {
    /// What its text says, built at the first question.
    fn built(&self) -> Result<&BuiltContract, WhyNot> {
        let made = self
            .built
            .get_or_init(|| self.of.whole(&self.row, self.nth, &self.asked));
        made.as_ref().map_err(|why| *why)
    }

    /// Which row it is, and the numbers it was asked with.
    pub fn origin(&self) -> Result<EntryOrigin, WhyNot> {
        Ok(EntryOrigin {
            name: self.of.name,
            variant: self.nth,
            params: self.asked.params.iter().map(|p| ParamIxWire(p.0)).collect(),
            args: self.asked.sizes.clone(),
        })
    }

    /// The operation whose value each output stores or gathers.
    pub fn copies(&self) -> Result<Vec<Option<u64>>, WhyNot> {
        Ok(self.built()?.copies.clone())
    }

    /// The tables that name the items.
    pub fn keyed(&self) -> Result<Vec<BufferIxWire>, WhyNot> {
        Ok(self
            .built()?
            .keyed
            .iter()
            .map(|b| BufferIxWire(b.0))
            .collect())
    }

    /// The ports with a key of their own: the port, its group and its index.
    pub fn keys(&self) -> Result<Vec<(usize, Option<AffineWire>, AffineWire)>, WhyNot> {
        let sum = |n: &Num| n.again().data().map(affine_back);
        let one = |(port, k): &(u64, PortKey)| {
            let port = usize::try_from(*port).map_err(|_| "a port's number does not fit")?;
            Ok((port, k.group.as_ref().map(sum).transpose()?, sum(&k.index)?))
        };
        self.built()?.keys.iter().map(one).collect()
    }

    /// The contract.
    pub fn contract(&self) -> Result<ContractWire, WhyNot> {
        contract_back(self.built()?.contract.clone())
            .ok_or("a fact of the contract is about a stored value")
    }

    /// The build of each launch.
    pub fn entries(&self) -> Result<Vec<&'static str>, WhyNot> {
        Ok(self.built()?.builds.clone())
    }

    /// The operations.
    pub fn ops(&self) -> Result<Vec<DeclaredOpText>, WhyNot> {
        let one = |o: &OpSaid| {
            let does = match o.does {
                OpDoes::Compute => OpModeWire::Compute,
                OpDoes::Store(n) => OpModeWire::Store(n),
                OpDoes::Gather => OpModeWire::Gather,
            };
            (does, o.name, o.words.clone(), o.len)
        };
        Ok(self.built()?.ops.iter().map(one).collect())
    }

    /// The buffers: number, name, use, and the rank of a contract over several.
    pub fn buffers(&self) -> Result<Vec<BufferRow>, WhyNot> {
        let built = self.built()?;
        let one = |(b, ix, gpu): (&BufferSaid, u64, Option<u64>)| {
            let idle = gpu.is_some_and(|q| built.idle.contains(&(b.buffer.place, q)));
            let used = match b.buffer.usage {
                _ if idle => BinaryUse::Scratch,
                Usage::Read => BinaryUse::Read,
                Usage::Write | Usage::Left => BinaryUse::Write,
                Usage::Both | Usage::Flag => BinaryUse::Both,
                Usage::Scratch => BinaryUse::Scratch,
                Usage::Unread => BinaryUse::Unread,
                Usage::Pool => BinaryUse::Pool,
                Usage::Fact => BinaryUse::Fact,
            };
            (BufferIxWire(ix), b.name, used, gpu)
        };
        Ok(self.on_gpus()?.into_iter().map(one).collect())
    }

    /// The bytes of each buffer, and the most rows of a table.
    pub fn bytes(&self) -> Result<Vec<(BufferIxWire, Option<u64>, u64)>, WhyNot> {
        let one = |(b, ix, _): (&BufferSaid, u64, _)| (BufferIxWire(ix), b.bytes, b.most);
        Ok(self.on_gpus()?.into_iter().map(one).collect())
    }

    /// Whether facts speak of the buffer `first`, which GPU 0 has, on the other GPUs too.
    fn on_each(built: &BuiltContract, first: u64) -> bool {
        is_in_fact(&built.contract, &BufferIx(first + 1))
    }

    /// Each buffer by its number and its GPU: once on each GPU of a contract that several make
    /// together, and one that facts alone name on GPU 0; of GPUs that are alike each has its own
    /// already.
    fn on_gpus(&self) -> Result<Vec<PlacedBuffer<'_>>, WhyNot> {
        let built = self.built()?;
        let each = |b: &BufferSaid| {
            let (first, gpu) = (b.buffer.ix.0, b.buffer.gpu);
            match (built.together, b.buffer.usage) {
                (None, _) => vec![(first, (gpu.of > 1).then_some(gpu.this))],
                (Some(_), Usage::Fact) if !Self::on_each(built, first) => vec![(first, Some(0))],
                (Some(n), _) => (0..n).map(|q| (first + q, Some(q))).collect(),
            }
        };
        let all = built.buffers.iter();
        Ok(all
            .flat_map(|b| each(b).into_iter().map(move |(ix, q)| (b, ix, q)))
            .collect())
    }

    /// The formats of another crate that its buffers have.
    pub fn formats(&self) -> Result<Vec<BinaryFormat>, WhyNot> {
        Ok(all_brought(&self.built()?.buffers))
    }

    /// The cells that a launch loads and that count for nothing.
    pub fn masked(&self) -> Result<Vec<ViewWire>, WhyNot> {
        Ok(self
            .built()?
            .masked
            .iter()
            .cloned()
            .map(view_back)
            .collect())
    }

    /// The facts that its launches ask for the value alone.
    pub fn for_value(&self) -> Result<Vec<AssertWire>, WhyNot> {
        asserts_back(self.built()?.for_value.clone())
            .ok_or("a fact that is asked for the value alone has no written form")
    }

    /// The inputs whose numbers place other rows.
    pub fn places(&self) -> Result<Vec<u64>, WhyNot> {
        Ok(self.built()?.places.clone())
    }

    /// How many launches run once in a step.
    pub fn once(&self) -> Result<usize, WhyNot> {
        Ok(self.built()?.once)
    }
}
