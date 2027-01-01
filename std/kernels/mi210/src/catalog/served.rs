//! The catalog entries of the contracts written with `#[kernel_contract]`. All of an entry follows
//! from its contract, through [`coral_plan_schema::contract_entry`]: here stand which contracts are
//! served, by which of their rows, and where.
use super::TARGET;
use coral_plan_schema::declared::DeclaredOpText;
use crate::declared::table_digest_of;
use coral_plan_schema::binary::{BinaryFormat, BinaryUse};
use coral_plan_schema::contract_entry::{
    self, EntryBuffer, EntryBytes, EntryKey, EntryName, EntryOrigin, EntryPlace, EntryVariant,
};
use coral_plan_schema::contract_form;
use coral_plan_schema::plan_numbers;
use coral_plan_schema::data::{AffineWire, AssertWire, ContractWire, PolicyWire, ViewWire};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::text_read::TextRead;

/// Where the numbers of a contract's row come from.
pub(super) enum Numbers<'a, 'b> {
    /// Nowhere: what a variant covers and what it is called depend on none. A variant that takes
    /// its build from a list needs a size that the list has, so it gets those of a class it serves.
    Unasked(BatchBucketWire),
    /// From the plan that asks. A contract names its parameters by numbers of its own
    /// ([`plan_numbers::own_param`]).
    Need(&'a NeedWire<'b>),
}

/// The roles that a plan has a parameter for, for a variant that is asked without a plan
/// ([`Numbers::Unasked`]).
const ROLES: [&str; 6] = ["rows", "requests", "picks", "pages", "slots", "prev"];

impl Numbers<'_, '_> {
    /// What `read` finds in the need, or in one that has the class and every parameter: a name that
    /// no plan has is refused by the same words, whether a plan asks or not.
    fn read<T>(
        &self,
        read: impl Fn(&NeedWire<'_>) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let class = match self {
            Numbers::Need(need) => return read(need),
            Numbers::Unasked(class) => *class,
        };
        let policy = PolicyWire {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        };
        read(&NeedWire {
            policy: &policy,
            leaves: &[],
            target: TARGET.into(),
            ops: vec![],
            bucket: class,
            max_picked_tokens: class.requests,
            item: ItemFormWire::Row,
            part: PartNeedWire::Whole,
            second_state_layout: None,
            state_layout: None,
            params: ROLES
                .iter()
                .zip(0..)
                .map(|(role, n)| ((*role).into(), ParamIxWire(n)))
                .collect(),
            rank: 0,
            device: 0,
            ranks: vec![0],
        })
    }

    /// The variant whose bytes from page to page are those of the plan's pool, of rows that differ
    /// in nothing else.
    pub(super) fn page_row(&self, strides: &[u64]) -> Result<usize, &'static str> {
        match self {
            Numbers::Unasked(_) => Ok(0),
            Numbers::Need(need) => contract_entry::row_of_pool(strides, need),
        }
    }

    /// How many of the last steps the plan's store keeps of a request, or `None` for one that keeps
    /// all.
    pub(super) fn back(&self) -> Option<u64> {
        match self {
            Numbers::Unasked(_) => None,
            Numbers::Need(need) => need.state_layout.as_ref().and_then(|s| s.steps_read),
        }
    }

    /// Refuses a need whose store does not keep the last `steps` steps, no more and no fewer.
    pub(super) fn keeps(&self, steps: usize) -> Result<(), &'static str> {
        match self {
            Numbers::Unasked(_) => Ok(()),
            Numbers::Need(_) if self.back() == Some(steps as u64) => Ok(()),
            Numbers::Need(_) => {
                Err("the plan's store does not keep the steps of the kernel's window")
            }
        }
    }

    /// Refuses a need that is no join of the parts of one value.
    pub(super) fn joins_its_parts(&self) -> Result<(), &'static str> {
        match self {
            Numbers::Unasked(_) => Ok(()),
            Numbers::Need(need) => {
                let op = need
                    .ops
                    .first()
                    .ok_or("the need has fewer ops than the entry covers")?;
                coral_kernel_contract_parts::need::joins_its_parts(&op.node, &op.inputs)
            }
        }
    }

    /// Whether operand `operand` of the need's operation `op` is what its operation `from` makes.
    /// An entry covers operations and says nothing of what they read, so this tells two contracts
    /// of the same operations apart. A variant that no plan asks has the answer yes.
    pub(super) fn reads(
        &self,
        op: usize,
        operand: usize,
        from: usize,
    ) -> Result<bool, &'static str> {
        let Numbers::Need(need) = self else {
            return Ok(true);
        };
        let (reader, made) = need
            .ops
            .get(op)
            .zip(need.ops.get(from))
            .ok_or("the need has fewer ops than the entry covers")?;
        Ok(reader
            .inputs
            .get(operand)
            .is_some_and(|n| n.base == made.node.base))
    }

    /// Whether the plan's operation number `at` from here on is of the family `id`: one behind
    /// those that the entry covers, where they are done in two ways and only what comes next says
    /// which. A variant that no plan asks has the answer yes.
    pub(super) fn is_followed_by(&self, at: usize, id: &str) -> bool {
        let Numbers::Need(need) = self else {
            return true;
        };
        let family = need
            .ops
            .get(at)
            .and_then(|op| usize::try_from(op.op).ok())
            .and_then(|op| need.policy.ops.get(op));
        family.is_some_and(|of| of.id == id)
    }

    /// The step size.
    pub(super) fn class(&self) -> BatchBucketWire {
        match self {
            Numbers::Need(need) => need.bucket,
            Numbers::Unasked(class) => *class,
        }
    }

    /// The live count captured at `size`, `ROWS`, `REQS` or `PICKS`, and that size.
    pub(super) fn live(&self, size: &str) -> Result<(ParamIxWire, usize), &'static str> {
        match self {
            Numbers::Need(need) => plan_numbers::own_live(need, size),
            Numbers::Unasked(_) => self.read(|need| plan_numbers::live(need, size)),
        }
    }

    /// The plan's parameter `role`, for one that a contract names beside its live counts.
    pub(super) fn param(&self, role: &str) -> Result<ParamIxWire, &'static str> {
        match self {
            Numbers::Need(need) => plan_numbers::own_param(need, role),
            Numbers::Unasked(_) => self.read(|need| plan_numbers::param(need, role)),
        }
    }
}

/// What a variant of a contract gives.
pub(super) struct Given {
    pub(super) contract: ContractWire,
    pub(super) builds: Vec<&'static str>,
    pub(super) ops: Vec<DeclaredOpText>,
    pub(super) buffers: Vec<(BufferIxWire, &'static str, BinaryUse, Option<u64>)>,
    pub(super) bytes: Vec<(BufferIxWire, Option<u64>, u64)>,
    pub(super) copies: Vec<Option<u64>>,
    pub(super) keyed: Vec<BufferIxWire>,
    pub(super) keys: Vec<(usize, Option<AffineWire>, AffineWire)>,
    pub(super) formats: Vec<BinaryFormat>,
    pub(super) masked: Vec<ViewWire>,
    pub(super) for_value: Vec<AssertWire>,
    pub(super) origin: EntryOrigin,
}

/// A variant of a contract that has the numbers of a need, or of a step size, and whose text is not
/// read yet.
pub(super) struct Row<'a> {
    /// Which it is.
    origin: EntryOrigin,
    /// Reads it.
    read: Box<dyn FnOnce() -> Result<Given, &'static str> + 'a>,
}

impl<'a> Row<'a> {
    /// The variant `origin`, which `read` reads.
    pub(super) fn to_read(
        origin: EntryOrigin,
        read: impl FnOnce() -> Result<Given, &'static str> + 'a,
    ) -> Row<'a> {
        let read = Box::new(read);
        Row { origin, read }
    }

    /// What it gives.
    pub(super) fn read(self) -> Result<Given, &'static str> {
        (self.read)()
    }
}

/// What the variant `$row` of any contract gives, inside a function that hands on its errors: each
/// contract has a variant type of its own, so it is read off here.
macro_rules! given {
    ($variant:ident) => {
        $crate::catalog::served::Given {
            contract: $variant.contract()?,
            builds: $variant.entries()?,
            ops: $variant.ops()?,
            buffers: $variant.buffers()?,
            bytes: $variant.bytes()?,
            copies: $variant.copies()?,
            keyed: $variant.keyed()?,
            keys: $variant.keys()?,
            formats: $variant.formats()?,
            masked: $variant.masked()?,
            for_value: $variant.for_value()?,
            origin: $variant.origin()?,
        }
    };
}

/// The answers of the variant `$variant`, a function by its name, as plain functions.
macro_rules! text_of {
    ($variant:ident) => {
        coral_plan_schema::kernel::TextEntry {
            origin: |need| $crate::catalog::served::origin($variant, need),
            read: |need| $crate::catalog::served::text_row($variant, need),
            built: $crate::catalog::served::built,
            made: |class| {
                let row = $variant(&$crate::catalog::served::Numbers::Unasked(class))?;
                row.read().map(drop)
            },
        }
    };
}

/// A [`Served`]: its places, `picked`, and its variant as `|numbers| row`, a block that may use
/// `?`.
macro_rules! served {
    ($places:expr, $picked:expr, |$numbers:ident| $variant:expr) => {{
        fn given(
            $numbers: &$crate::catalog::served::Numbers<'_, '_>,
        ) -> Result<$crate::catalog::served::Row<'static>, &'static str> {
            let variant = $variant?;
            Ok($crate::catalog::served::Row::to_read(
                variant.origin()?,
                move || Ok(given!(variant)),
            ))
        }
        $crate::catalog::served::Served {
            variant: given,
            picked: $picked,
            places: const { $places },
            list: None,
            text: text_of!(given),
        }
    }};
}

/// A [`Served`] of the kernels of a family that share an entry, called after the list `$list`: each
/// by its name in `$family`, with its row. The family names no step size: the kernel that it gives
/// a size runs there, whatever sizes a target has.
macro_rules! shared {
    ($family:expr, $picked:expr, $list:literal, |$numbers:ident| { $($name:literal => $variant:expr,)+ }) => {{
        fn given(
            $numbers: &$crate::catalog::served::Numbers<'_, '_>,
        ) -> Result<$crate::catalog::served::Row<'static>, &'static str> {
            match $family.at($numbers.class()) {
                $(Some($name) => (served!(&[$family.coverage()], $picked, |$numbers| $variant).variant)($numbers),)+
                _ => Err("no contract of the entry is served at this class"),
            }
        }
        $crate::catalog::served::Served {
            variant: given,
            picked: $picked,
            places: const { &[$family.coverage()] },
            list: Some($list),
            text: text_of!(given),
        }
    }};
}

impl Given {
    /// What the variant says beside its contract.
    fn said(&self) -> Result<EntryVariant, &'static str> {
        let place = |n: u64| usize::try_from(n).map_err(|_| "an operation's place does not fit");
        let buffer =
            |&(buffer, role, used, rank): &(BufferIxWire, &'static str, BinaryUse, Option<u64>)| {
                let of = self.bytes.iter().find(|b| b.0 == buffer);
                let bytes = match *of.ok_or("a buffer of the contract has no size")? {
                    (_, None, _) => EntryBytes::Pool,
                    (_, Some(bytes), 0) => EntryBytes::Known(bytes),
                    (_, Some(row), most) => EntryBytes::Table { row, most },
                };
                Ok(EntryBuffer {
                    buffer,
                    role,
                    usage: used,
                    bytes,
                    rank,
                })
            };
        let keyed = match self.keyed[..] {
            [] => None,
            [table] => Some(table),
            _ => return Err("two tables name the items"),
        };
        let key = |(port, group, index): &(usize, Option<AffineWire>, AffineWire)| EntryKey {
            port: *port,
            group: group.clone(),
            index: index.clone(),
        };
        Ok(EntryVariant {
            ops: self.ops.clone(),
            buffers: self
                .buffers
                .iter()
                .map(buffer)
                .collect::<Result<_, &str>>()?,
            copied: self
                .copies
                .iter()
                .map(|n| n.map(place).transpose())
                .collect::<Result<_, &str>>()?,
            keyed,
            keys: self.keys.iter().map(key).collect(),
            formats: self.formats.clone(),
            for_value: self.for_value.clone(),
            origin: Some(self.origin.clone()),
        })
    }
}

/// A variant of a contract that is served, or several that share an entry; [`served`] and
/// [`shared`] make it.
pub(super) struct Served {
    /// The variant, with the numbers it is given.
    pub(super) variant: Variant,
    /// Its flag, for a contract that can run on the gathered rows and on every variant.
    pub(super) picked: Option<bool>,
    /// The places it is served at. The `on:` of the contract's row does not say them.
    pub(super) places: &'static [EntryPlace],
    /// The name of its entry, where that is a list's and not a build's: such a variant takes a
    /// build by the class's rows.
    pub(super) list: Option<&'static str>,
    /// [`text_of`] this variant: an entry holds plain functions.
    pub(super) text: TextEntry,
}

impl Served {
    /// The entries of the variant, one a place; an error is a fault of the contract's text or of
    /// what stands beside it. Every class of a place is asked: an entry says that it serves them
    /// all.
    pub(super) fn entries(&self) -> Result<Vec<KernelEntryWire>, &'static str> {
        if self.places.is_empty() {
            return Err("a row that is served at no place");
        }
        self.places
            .iter()
            .map(|place| self.entry_at(place.part, place.buckets))
            .collect()
    }

    /// The entry for `part` of the operations at the step sizes `rows`, each of which is asked.
    pub(super) fn entry_at(
        &self,
        part: PartPatternWire,
        rows: &[BatchBucketWire],
    ) -> Result<KernelEntryWire, &'static str> {
        let entry = |class: &BatchBucketWire| {
            let given = (self.variant)(&Numbers::Unasked(*class))?.read()?;
            let said = given.said()?;
            // The flag names the entry, the table that names the items says which steps it covers:
            // they are one fact.
            if self
                .picked
                .is_some_and(|picked| picked != said.keyed.is_some())
            {
                return Err(
                    "a row served on the picks has a table that names them, and one served on every row has none",
                );
            }
            let joint = given
                .contract
                .events
                .iter()
                .flat_map(|e| &e.launches)
                .any(|l| l.rank != 0);
            if joint && part != PartPatternWire::Whole {
                return Err(
                    "a contract over several ranks gives the whole value, not one rank's part",
                );
            }
            let name = self
                .list
                .map_or(EntryName::Builds(&given.builds), EntryName::List);
            Ok(KernelEntryWire {
                id: contract_entry::id("coral.mi210", &given.contract, name, self.picked, part)?,
                covers: contract_entry::covers(
                    &given.contract,
                    &said,
                    TARGET,
                    &EntryPlace { buckets: &[], part },
                )?,
                build: KernelBuild::OfText(self.text),
            })
        };
        let (first, rest) = rows.split_first().ok_or("a place without a class")?;
        let mut of: KernelEntryWire = entry(first)?;
        for class in rest {
            let other = entry(class)?;
            if (&other.id, &other.covers) != (&of.id, &of.covers) {
                return Err("the classes of one place give different entries");
            }
        }
        of.covers.buckets = rows.to_vec();
        Ok(of)
    }
}

/// The variant that a need asks, with the numbers of its plan.
type Variant = fn(&Numbers<'_, '_>) -> Result<Row<'static>, &'static str>;

/// The text of `variant` for `need`, by its name.
pub(super) fn origin(variant: Variant, need: &NeedWire<'_>) -> Result<EntryOrigin, &'static str> {
    Ok(variant(&Numbers::Need(need))?.origin)
}

/// What the text of `variant` says for `need`.
pub(super) fn text_row(variant: Variant, need: &NeedWire<'_>) -> Result<TextRead, &'static str> {
    let given = variant(&Numbers::Need(need))?.read()?;
    let said = given.said()?;
    let Given {
        contract, builds, ..
    } = given;
    // No kernel of this card runs a launch apart from the others.
    TextRead::of(contract, builds, said, 0)
}

/// The answer for `need` of what a text says.
pub(super) fn built(read: &TextRead, need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let TextRead {
        contract,
        builds,
        said,
        ..
    } = read;
    let mut built = contract_entry::built(contract.clone(), builds, table_digest_of, said, need)?;
    // On several ranks each has a buffer of the name, `part_r0`, `part_r1`; one that no launch is
    // given is there once.
    for (role, buffer) in built.buffers.iter_mut().zip(&said.buffers) {
        if let (Some(rank), true) = (buffer.rank, buffer.usage != BinaryUse::Fact) {
            role.role = format!("{}_r{rank}", buffer.role);
        }
    }
    Ok(built)
}

/// The answer of `given`, a contract that stores the weights of a product anew, for `need`.
pub(super) fn laid(given: Given, need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let said = given.said()?;
    contract_entry::laid(given.contract, &given.builds, table_digest_of, &said, need)
}

/// The entries of all of `served`. The catalog is a list and has no place for an error: a variant
/// that gives one is left out here, and [`faults`] names it.
pub(super) fn entries(served: &[Served]) -> Vec<KernelEntryWire> {
    served.iter().flat_map(Served::entries).flatten().collect()
}

/// The contract of the row of `served` whose first launch is of build `entry`, at the sizes of
/// `class`, and the cells that its launches load and multiply by 0, in that contract's own
/// numbering ([`ROLES`] numbers the parameters). `None` where no row has that build, or not at that
/// class.
pub(super) fn masked<'a>(
    served: impl IntoIterator<Item = &'a Served>,
    entry: &str,
    class: BatchBucketWire,
) -> Option<(ContractWire, Vec<ViewWire>)> {
    let given = |s: &Served| {
        (s.variant)(&Numbers::Unasked(class))
            .and_then(Row::read)
            .ok()
            .filter(|g| g.builds.first() == Some(&entry))
    };
    let given = served.into_iter().find_map(given)?;
    Some((
        contract_form::digested(given.contract, &given.builds, table_digest_of)?,
        given.masked,
    ))
}

/// The rows of `served`, the list of `file`, that give no entry, each by its place in the list and
/// its cause.
pub(super) fn faults(file: &str, served: &[Served]) -> Vec<String> {
    let fault = |(n, variant): (usize, &Served)| {
        variant
            .entries()
            .err()
            .map(|why| format!("{file}, row {n}: {why}"))
    };
    served.iter().enumerate().filter_map(fault).collect()
}

#[cfg(test)]
#[path = "served_tests.rs"]
mod tests;
