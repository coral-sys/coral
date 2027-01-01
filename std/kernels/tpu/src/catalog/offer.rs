//! **How a row of a contract becomes an entry of a catalog**, whatever its sizes: a plan builder is
//! offered a row ([`OfferedRow`]) for the step sizes at which its programs exist.
//! [`crate::catalog`] has the served rows. Nothing here is trusted.
use coral_plan_contract_builders::Variant;
use coral_plan_schema::contract_entry::{
    self, EntryBuffer, EntryBytes, EntryKey, EntryName, EntryOrigin, EntryPlace, EntryVariant,
};
use coral_plan_schema::data::{ContractWire, PolicyWire};
use coral_plan_schema::ids::ParamIxWire;
pub use coral_plan_schema::kernel::TextEntry;
use coral_plan_schema::kernel::*;
use coral_plan_schema::plan_numbers;
use coral_plan_schema::text_read::TextRead;

pub mod ranks;

/// The device kind and architecture that every entry runs on: eight chips as one device.
pub const TARGET: &str = "tpu:v5e:8";

/// Where the numbers of a row come from.
#[derive(Clone, Copy)]
pub enum RowNumbers<'a, 'b> {
    /// A step size alone: what a row covers and what it is called depend on no plan.
    Unasked(BatchBucketWire),
    /// The plan that asks.
    Need(&'a NeedWire<'b>),
}

/// The roles that a plan has a parameter for, for a row that is asked without a plan.
const ROLES: [&str; 7] = [
    "rows", "requests", "picks", "pages", "slots", "prev", "pages_2",
];

impl RowNumbers<'_, '_> {
    /// What `read` finds in the need, or in one of the step size with every parameter.
    fn read<T>(
        self,
        read: impl Fn(&NeedWire<'_>) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let bucket = match self {
            RowNumbers::Need(need) => return read(need),
            RowNumbers::Unasked(bucket) => bucket,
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
            bucket,
            max_picked_tokens: bucket.requests,
            item: ItemFormWire::Row,
            part: PartNeedWire::Whole,
            state_layout: None,
            second_state_layout: None,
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

    /// The live count captured at `size`, `ROWS`, `REQS` or `PICKS`, and that size.
    ///
    /// # Errors
    /// The plan has none.
    pub fn live(self, size: &str) -> Result<(ParamIxWire, usize), &'static str> {
        match self {
            RowNumbers::Need(need) => plan_numbers::own_live(need, size),
            RowNumbers::Unasked(_) => self.read(|need| plan_numbers::live(need, size)),
        }
    }

    /// The plan's parameter `role`.
    ///
    /// # Errors
    /// The plan has none.
    pub fn param(self, role: &str) -> Result<ParamIxWire, &'static str> {
        match self {
            RowNumbers::Need(need) => plan_numbers::own_param(need, role),
            RowNumbers::Unasked(_) => self.read(|need| plan_numbers::param(need, role)),
        }
    }

    /// How many of a request's last steps the plan's store keeps, or none for one that keeps all.
    #[must_use]
    pub fn steps_kept(self) -> Option<u64> {
        match self {
            RowNumbers::Unasked(_) => None,
            RowNumbers::Need(need) => need.state_layout.as_ref().and_then(|s| s.steps_read),
        }
    }

    /// Refuses a plan whose store does not keep the last `steps` steps, no more and no fewer.
    ///
    /// # Errors
    /// It keeps others.
    pub fn keeps(self, steps: usize) -> Result<(), &'static str> {
        match self {
            RowNumbers::Unasked(_) => Ok(()),
            RowNumbers::Need(_) if self.steps_kept() == Some(steps as u64) => Ok(()),
            RowNumbers::Need(_) => {
                Err("the plan's store does not keep the steps of the program's window")
            }
        }
    }

    /// Refuses a plan whose pool has another page than `bytes`.
    ///
    /// # Errors
    /// It has.
    pub fn page_is(self, bytes: usize) -> Result<(), &'static str> {
        match self {
            RowNumbers::Unasked(_) => Ok(()),
            RowNumbers::Need(need) => contract_entry::row_of_pool(&[bytes as u64], need).map(drop),
        }
    }
}

/// What a row says: its contract, its builds, and the rest that an entry is made of.
pub struct RowSaid {
    /// Its contract.
    pub contract: ContractWire,
    /// The program of each launch.
    pub builds: Vec<&'static str>,
    /// The rest.
    pub variant: EntryVariant,
}

/// Reads a row of any contract.
///
/// # Errors
/// The contract's text is at fault.
pub fn said<Row: Copy + 'static>(row: &Variant<Row>) -> Result<RowSaid, &'static str> {
    let place = |n: u64| usize::try_from(n).map_err(|_| "an operation's place does not fit");
    let bytes = row.bytes()?;
    let mut buffers = vec![];
    for (buffer, role, usage, rank) in row.buffers()? {
        let of = bytes
            .iter()
            .find(|b| b.0 == buffer)
            .ok_or("a buffer of the contract has no size")?;
        let bytes = match *of {
            (_, None, _) => EntryBytes::Pool,
            (_, Some(bytes), 0) => EntryBytes::Known(bytes),
            (_, Some(row), most) => EntryBytes::Table { row, most },
        };
        buffers.push(EntryBuffer {
            buffer,
            role,
            usage,
            bytes,
            rank: rank.or_else(|| ranks::rank_of(role)),
        });
    }
    let keyed = match row.keyed()?[..] {
        [] => None,
        [table] => Some(table),
        _ => return Err("two tables name the items"),
    };
    let keys = row
        .keys()?
        .into_iter()
        .map(|(port, group, index)| EntryKey { port, group, index });
    Ok(RowSaid {
        contract: row.contract()?,
        builds: row.entries()?,
        variant: EntryVariant {
            ops: row.ops()?,
            buffers,
            copied: row
                .copies()?
                .into_iter()
                .map(|n| n.map(place).transpose())
                .collect::<Result<_, &str>>()?,
            keyed,
            keys: keys.collect(),
            formats: row.formats()?,
            origin: Some(row.origin()?),
        },
    })
}

/// What reads a row for a plan or a step size.
pub type ReadRow = fn(RowNumbers<'_, '_>) -> Result<RowSaid, &'static str>;

/// A row that is offered.
pub struct OfferedRow {
    /// What reads it.
    pub read: ReadRow,
    /// How an entry gives its contract.
    pub text: TextEntry,
    /// The step sizes at which it runs.
    pub at: RowSizes,
    /// The operator that has to follow, where two rows compute the same one by two programs.
    pub then: Option<&'static str>,
}

/// The step sizes of a row, beside those that its programs are made for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RowSizes {
    /// Every one.
    Any,
    /// Those in which each request has one row, which gives a token.
    OneRowEach,
    /// Those in which a request may have several, and a table names the rows that give a token.
    SeveralRows,
    /// Those of them that have so many rows.
    SeveralOf(u64),
    /// These alone.
    Among(&'static [BatchBucketWire]),
}

impl RowSizes {
    /// Whether a step of `size` is one of them.
    #[must_use]
    pub fn holds(self, size: BatchBucketWire) -> bool {
        match self {
            RowSizes::Any => true,
            RowSizes::OneRowEach => size.requests == size.tokens,
            RowSizes::SeveralRows => size.requests != size.tokens,
            RowSizes::SeveralOf(rows) => size.requests != size.tokens && size.tokens == rows,
            RowSizes::Among(sizes) => sizes.contains(&size),
        }
    }
}

/// Which text a row is for a need. [`offered`](crate::offered) alone calls it, as the next two.
///
/// # Errors
/// There is no such row.
pub fn origin(read: ReadRow, need: &NeedWire<'_>) -> Result<EntryOrigin, &'static str> {
    read(RowNumbers::Need(need))?
        .variant
        .origin
        .ok_or("a row without its origin")
}

/// What the text says there.
///
/// # Errors
/// There is no such row.
pub fn text_read(read: ReadRow, need: &NeedWire<'_>) -> Result<TextRead, &'static str> {
    let said = read(RowNumbers::Need(need))?;
    TextRead::of(said.contract, said.builds, said.variant, 0)
}

/// The contract for a need, with the launch digests of `digest_of`.
///
/// # Errors
/// The contract has none for it.
pub fn built(
    read: &TextRead,
    digest_of: fn(&str) -> Option<[u8; 32]>,
    need: &NeedWire<'_>,
) -> Result<BuiltWire, &'static str> {
    contract_entry::built(
        read.contract.clone(),
        &read.builds,
        digest_of,
        &read.said,
        need,
    )
}

/// A row that is offered: the launch digests of its programs, by their names, its step sizes, and
/// the row for the numbers `n`. A crate that has rows of its own says them by it too. In the place
/// of the row a function may stand that reads it whole, a [`ReadRow`]: one of several contracts, or
/// one whose sizes are the caller's.
#[macro_export]
macro_rules! offered {
    ($digest_of:path, $at:expr, |$n:ident| $row:expr) => {{
        fn read_row(
            $n: $crate::catalog::offer::RowNumbers<'_, '_>,
        ) -> Result<$crate::catalog::offer::RowSaid, &'static str> {
            $crate::catalog::offer::said(&$row?)
        }
        $crate::offered!($digest_of, $at, read_row)
    }};
    ($digest_of:path, $at:expr, $whole_row:path) => {
        $crate::catalog::offer::OfferedRow {
            read: $whole_row,
            text: $crate::catalog::offer::TextEntry {
                origin: |need| $crate::catalog::offer::origin($whole_row, need),
                read: |need| $crate::catalog::offer::text_read($whole_row, need),
                built: |text, need| $crate::catalog::offer::built(text, $digest_of, need),
                made: |size| {
                    $whole_row($crate::catalog::offer::RowNumbers::Unasked(size)).map(drop)
                },
            },
            at: $at,
            then: None,
        }
    };
    ($digest_of:path, $at:expr, $then:literal, |$n:ident| $row:expr) => {
        $crate::catalog::offer::OfferedRow {
            then: Some($then),
            ..$crate::offered!($digest_of, $at, |$n| $row)
        }
    };
}

/// The count of the rows that give a token: all of them where each request has one, else those that
/// a table names.
#[must_use]
pub fn giving(n: RowNumbers<'_, '_>) -> &'static str {
    let size = match n {
        RowNumbers::Need(need) => need.bucket,
        RowNumbers::Unasked(size) => size,
    };
    if RowSizes::OneRowEach.holds(size) {
        "ROWS"
    } else {
        "PICKS"
    }
}

/// The entry of `of` for the step sizes `sizes`, of which it has one at least.
fn entry(of: &OfferedRow, sizes: &[BatchBucketWire]) -> Result<KernelEntryWire, &'static str> {
    let one = |size: &BatchBucketWire| {
        let said = (of.read)(RowNumbers::Unasked(*size))?;
        let part = ranks::part_of(&said.variant);
        // A program's name has its number of rows, so an entry of several sizes is called after its
        // contract and the sizes of its operation.
        let name = said
            .builds
            .first()
            .ok_or("a contract without a launch has no name")?;
        let stem = name.rsplit_once("_r").map_or(*name, |(stem, _)| stem);
        let picked = said.variant.keyed.is_some();
        let id = contract_entry::id(
            "coral.mesh",
            &said.contract,
            EntryName::List(stem),
            Some(picked),
            part,
        )?;
        let place = EntryPlace { buckets: &[], part };
        Ok((
            id,
            contract_entry::covers(&said.contract, &said.variant, TARGET, &place)?,
        ))
    };
    let (first, rest) = sizes.split_first().ok_or("a row at no step size")?;
    let (id, mut covers) = one(first)?;
    for size in rest {
        if one(size)? != (id.clone(), covers.clone()) {
            return Err("the step sizes of one row give different entries");
        }
    }
    covers.buckets = sizes.to_vec();
    covers.followed_by = of.then.map(|op| (op.into(), vec![]));
    Ok(KernelEntryWire {
        id,
        covers,
        build: KernelBuild::OfText(of.text),
    })
}

/// The rows of the lists `of`, each with its entry for those of `sizes` at which it runs, or why it
/// has none.
fn entries(
    of: &[&[OfferedRow]],
    sizes: &[BatchBucketWire],
) -> Vec<Result<KernelEntryWire, &'static str>> {
    let at =
        |of: &OfferedRow| -> Vec<_> { sizes.iter().copied().filter(|s| of.at.holds(*s)).collect() };
    of.iter()
        .flat_map(|list| list.iter())
        .map(|of| (of, at(of)))
        .filter(|(_, at)| !at.is_empty())
        .map(|(of, at)| entry(of, &at))
        .collect()
}

/// **The kernels of the rows in the lists `of` for steps of `sizes`**, one plan a size. A row that
/// gives no entry is left out here, and [`faults`] names it.
#[must_use]
pub fn catalog(of: &[&[OfferedRow]], sizes: &[BatchBucketWire]) -> KernelCatalogWire {
    KernelCatalogWire {
        entries: entries(of, sizes).into_iter().flatten().collect(),
        weight_relayouts: vec![],
        images: vec![],
        batch_buckets: vec![BatchBucketListWire {
            devices: 1,
            buckets: sizes.to_vec(),
        }],
    }
}

/// Why a row of `of` gives no entry at `sizes`: none, unless a contract's text is at fault or a
/// program of that size is missing.
#[must_use]
pub fn faults(of: &[&[OfferedRow]], sizes: &[BatchBucketWire]) -> Vec<String> {
    entries(of, sizes)
        .into_iter()
        .enumerate()
        .filter_map(|(n, e)| e.err().map(|why| format!("row {n}: {why}")))
        .collect()
}
