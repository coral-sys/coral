//! The CPU's kernels for a text that reads auxiliary inputs of a request beside its words, a
//! picture's rows, and for the tiny encoder that makes them; their contracts are written with the
//! parts that the cards' are ([`contracts`]), and their catalogs follow from them as the cards' do.
use coral_plan_schema::declared::DeclaredOpText;
use crate::code::{self, Code};
use crate::device::CpuKernel;
use crate::{entry, TARGET};
use coral_plan_schema::text_read::TextRead;
use coral_plan_schema::binary::{BinaryFormat, BinaryUse};
use coral_plan_schema::contract_entry::{
    self, EntryBuffer, EntryBytes, EntryKey, EntryName, EntryPlace, EntryVariant,
};
use coral_plan_schema::plan_numbers;
use coral_plan_schema::data::{AffineWire, AssertWire, AxisWire, ContractWire, PolicyWire};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;

mod attention;
mod bias;
pub mod builds;
#[allow(non_snake_case, reason = "a contract's sizes are its constants")]
pub mod contracts;
mod embed;
#[allow(non_snake_case, reason = "a contract's sizes are its constants")]
pub mod encoder;
mod layer_norm;
mod mean;
mod patches;
mod product;
mod whole_attention;

use contracts::{attend_whole, attend_window};

/// The kernel of each build, with its code.
pub(crate) const RUNS: [(&str, &Code, CpuKernel); 9] = [
    (builds::EMBED.entry, &code::BROUGHT_EMBED, embed::run),
    (
        builds::ATTENTION.entry,
        &code::BROUGHT_ATTENTION,
        attention::run,
    ),
    (builds::PATCHES.entry, &code::BROUGHT_PATCHES, patches::run),
    (builds::PRODUCT.entry, &code::BROUGHT_PRODUCT, product::run),
    (builds::BIAS.entry, &code::BROUGHT_BIAS, bias::run),
    (
        builds::LAYER_NORM.entry,
        &code::BROUGHT_LAYER_NORM,
        layer_norm::run,
    ),
    (
        builds::WHOLE_ATTENTION.entry,
        &code::BROUGHT_WHOLE_ATTENTION,
        whole_attention::run,
    ),
    (builds::MEAN.entry, &code::BROUGHT_MEAN, mean::run),
    (
        builds::RMS_NORM.entry,
        &code::RMS_NORM,
        crate::rms_norm::run,
    ),
];

/// What a plan names the gather over the cards by: it has no code.
pub const GATHER_DIGEST: [u8; 32] = [0xc4; 32];

fn digest_of(entry: &str) -> Option<[u8; 32]> {
    if entry == builds::GATHER.entry {
        return Some(GATHER_DIGEST);
    }
    RUNS.iter().find(|r| r.0 == entry).map(|r| r.1.digest())
}

/// What a row of a contract gives.
struct Given {
    contract: ContractWire,
    builds: Vec<&'static str>,
    ops: Vec<DeclaredOpText>,
    buffers: Vec<(BufferIxWire, &'static str, BinaryUse, Option<u64>)>,
    bytes: Vec<(BufferIxWire, Option<u64>, u64)>,
    copies: Vec<Option<u64>>,
    keyed: Vec<BufferIxWire>,
    keys: Vec<(usize, Option<AffineWire>, AffineWire)>,
    formats: Vec<BinaryFormat>,
    for_value: Vec<AssertWire>,
}

impl Given {
    /// What the row says beside its contract.
    fn said(&self) -> Result<EntryVariant, &'static str> {
        let buffer =
            |&(buffer, role, used, rank): &(BufferIxWire, &'static str, BinaryUse, Option<u64>)| {
                let of = self
                    .bytes
                    .iter()
                    .find(|b| b.0 == buffer)
                    .ok_or("a buffer of the contract has no size")?;
                let bytes = match *of {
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
        let place = |n: u64| usize::try_from(n).map_err(|_| "an operation's place does not fit");
        let key = |(port, group, index): &(usize, Option<AffineWire>, AffineWire)| EntryKey {
            port: *port,
            group: group.clone(),
            index: index.clone(),
        };
        let keyed = match self.keyed[..] {
            [] => None,
            [table] => Some(table),
            _ => return Err("two tables name the items"),
        };
        Ok(EntryVariant {
            origin: None,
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
        })
    }
}

macro_rules! given {
    ($row:expr) => {{
        let row = $row?;
        Ok(Given {
            contract: row.contract()?,
            builds: row.entries()?,
            ops: row.ops()?,
            buffers: row.buffers()?,
            bytes: row.bytes()?,
            copies: row.copies()?,
            keyed: row.keyed()?,
            keys: row.keys()?,
            formats: row.formats()?,
            for_value: row.for_value()?,
        })
    }};
}

/// A contract's row at the sizes of a need.
type Row = fn(&NeedWire<'_>) -> Result<Given, &'static str>;

/// The row that is row `$row` of a contract whose one live count is the rows. A contract may have
/// the name of the kernel that it is of, whose module is here.
macro_rules! row {
    ($contract:ident, $row:literal) => {
        row!(encoder::$contract, $row)
    };
    ($file:ident :: $contract:ident, $row:literal) => {
        |n| {
            let (live, rows) = plan_numbers::own_live(n, "ROWS")?;
            given!($file::$contract::variant($row, live, rows))
        }
    };
}

/// The attention of a record with pictures, by the store that asks: old pages leave it, or every
/// page stays.
fn groups(n: &NeedWire<'_>) -> Result<Given, &'static str> {
    let ((live, rows), (requests, reqs)) = (
        plan_numbers::own_live(n, "ROWS")?,
        plan_numbers::own_live(n, "REQS")?,
    );
    let (pages, slots) = (
        plan_numbers::own_param(n, "pages")?,
        plan_numbers::own_param(n, "slots")?,
    );
    // More pages than any test has.
    const MOST: usize = 1 << 20;
    match n.state_layout.as_ref().and_then(|s| s.steps_read) {
        Some(_) => given!(attend_window::variant(
            0, live, rows, requests, reqs, pages, MOST, slots
        )),
        None => given!(attend_whole::variant(
            0, live, rows, requests, reqs, pages, MOST, slots
        )),
    }
}

/// A sum after a bias, and the norm of it: at the start of the encoder the positions are added, a
/// table of the model, and in each layer the residual, a value of the picture. The operations are
/// the same with the same words, so they are one entry, as in the cards' catalog: at the start the
/// sum with the bias is the first operand of the second sum, in a layer its second one.
fn sum_and_norm(n: &NeedWire<'_>) -> Result<Given, &'static str> {
    let of: Row = if at_start(n) {
        row!(add_table_layer_norm, 0)
    } else {
        row!(add_layer_norm, 0)
    };
    of(n)
}

/// The same for half of the patches.
fn sum_and_norm_of_half(n: &NeedWire<'_>) -> Result<Given, &'static str> {
    let of: Row = if at_start(n) {
        row!(add_table_layer_norm, 1)
    } else {
        row!(add_layer_norm, 1)
    };
    of(n)
}

fn at_start(n: &NeedWire<'_>) -> bool {
    // A need that no plan asks has no operations.
    match &n.ops[..] {
        [_, made, reader, ..] => reader
            .inputs
            .first()
            .is_some_and(|x| x.base == made.node.base),
        _ => true,
    }
}

const ENCODER: [Row; 12] = [
    row!(patches_of, 0),
    row!(product, 0),
    sum_and_norm,
    row!(product, 1),
    row!(bias, 0),
    row!(attend_picture, 0),
    row!(product, 2),
    row!(bias_gelu, 0),
    row!(product, 3),
    row!(mean, 0),
    row!(norm_plus_one, 0),
    row!(product_turned, 0),
];

/// What the first card alone computes for both, and the calls of both.
const FOR_BOTH: [Row; 3] = [
    row!(patches_of, 0),
    row!(patches_join, 0),
    row!(rows_join, 0),
];

/// What each of two cards computes of its half of the patches. The first product has a row for each
/// half, since each reads other rows of what the first card made.
const HALVES: [Row; 9] = [
    row!(product_of_rows, 0),
    row!(product_of_rows, 1),
    sum_and_norm_of_half,
    row!(product, 4),
    row!(bias, 1),
    row!(attend_picture_rows, 0),
    row!(product, 5),
    row!(bias_gelu, 1),
    row!(product, 6),
];

/// What each of two cards computes of all patches: the keys and the values, and what stands after
/// the last norm.
const ON_EACH: [Row; 5] = [
    row!(product, 1),
    row!(bias, 0),
    row!(mean, 0),
    row!(norm_plus_one, 0),
    row!(product_turned, 0),
];

/// A need of class `buckets` that has every parameter, for a row that no plan asks yet.
fn unasked<T>(
    buckets: BatchBucketWire,
    read: impl Fn(&NeedWire<'_>) -> Result<T, &'static str>,
) -> Result<T, &'static str> {
    let policy = PolicyWire {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let roles = ["rows", "requests", "picks", "pages", "slots", "prev"];
    read(&NeedWire {
        policy: &policy,
        leaves: &[],
        target: TARGET.into(),
        ops: vec![],
        bucket: buckets,
        max_picked_tokens: buckets.requests,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        state_layout: None,
        second_state_layout: None,
        params: roles
            .iter()
            .zip(0..)
            .map(|(role, n)| ((*role).into(), ParamIxWire(n)))
            .collect(),
        rank: 0,
        device: 0,
        ranks: vec![0],
    })
}

/// The entry of `row` for `classes`, answered by `build`.
fn row_entry(
    row: Row,
    classes: &'static [BatchBucketWire],
    part: PartPatternWire,
    build: Build,
) -> Result<KernelEntryWire, &'static str> {
    let first = *classes.first().ok_or("no class")?;
    let given = unasked(first, row)?;
    let place = EntryPlace {
        buckets: classes,
        part,
    };
    let name = EntryName::Builds(&given.builds);
    let id = contract_entry::id("coral.cpu/brought", &given.contract, name, None, place.part)?;
    // Several rows may have one build, and an entry is told apart by what it covers.
    let covers = contract_entry::covers(&given.contract, &given.said()?, TARGET, &place)?;
    let words = covers
        .ops
        .iter()
        .map(|o| format!("{:?}", o.words))
        .collect::<String>();
    Ok(KernelEntryWire {
        id: format!("{id}{words}"),
        covers,
        build: KernelBuild::Whole(build),
    })
}

type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;

fn built(row: Row, need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let given = row(need)?;
    let said = given.said()?;
    let TextRead {
        contract,
        builds,
        said,
        ..
    } = TextRead::of(given.contract, given.builds, said, 0)?;
    let mut built = contract_entry::built(contract, &builds, digest_of, &said, need)?;
    // Of a call over several cards each has a buffer of the name.
    for (role, buffer) in built.buffers.iter_mut().zip(&said.buffers) {
        if let (Some(rank), true) = (buffer.rank, buffer.usage != BinaryUse::Fact) {
            role.role = format!("{}_r{rank}", buffer.role);
        }
    }
    Ok(built)
}

/// One picture a record.
pub const ONE: &[BatchBucketWire] = &[BatchBucketWire {
    requests: 1,
    tokens: 1,
}];

macro_rules! entries {
    ($classes:expr, $rows:ident, [$($i:literal),*]) => {
        entries!($classes, PartPatternWire::Whole, $rows, [$($i),*])
    };
    ($classes:expr, $part:expr, $rows:ident, [$($i:literal),*]) => {
        vec![$(row_entry($rows[$i], $classes, $part, |need| built($rows[$i], need))),*]
    };
}

fn catalog_of(
    entries: Vec<Result<KernelEntryWire, &'static str>>,
) -> Result<KernelCatalogWire, String> {
    let named = |(i, e): (usize, Result<KernelEntryWire, &'static str>)| {
        e.map_err(|why| format!("entry {i}: {why}"))
    };
    let entries = entries
        .into_iter()
        .enumerate()
        .map(named)
        .collect::<Result<_, _>>()?;
    let images = RUNS
        .iter()
        .map(|r| CodeImageWire {
            digest: r.1.digest(),
            bytes: r.1.image(),
        })
        .collect();
    Ok(KernelCatalogWire {
        entries,
        weight_relayouts: vec![],
        images,
        batch_buckets: vec![],
    })
}

/// The kernels of the tiny encoder.
///
/// # Errors
/// A contract's text does not give an entry.
pub fn encoder() -> Result<KernelCatalogWire, String> {
    catalog_of(entries!(
        ONE,
        ENCODER,
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    ))
}

/// The kernels of the tiny encoder on two cards, each of which computes half of the patches.
///
/// # Errors
/// As [`encoder()`].
pub fn encoder_in_halves() -> Result<KernelCatalogWire, String> {
    let half = PartPatternWire::Split {
        axis: AxisWire::Output,
        count: 2,
    };
    let mut all = entries!(ONE, FOR_BOTH, [0, 1, 2]);
    all.extend(entries!(ONE, half, HALVES, [0, 1, 2, 3, 4, 5, 6, 7, 8]));
    all.extend(entries!(
        ONE,
        PartPatternWire::Copy { count: 2 },
        ON_EACH,
        [0, 1, 2, 3, 4]
    ));
    catalog_of(all)
}

/// The first operator over 16 kept pictures and over 2, and the attention of a record that has one.
const PLACES: [Row; 3] = [
    row!(contracts::embed_auxiliary, 0),
    row!(contracts::embed_auxiliary, 1),
    groups,
];
const WORDS: [Row; 1] = [row!(contracts::embed_none_auxiliary, 0)];

/// The operations whose contracts are others in a model with pictures.
const OTHERS: [&str; 2] = ["coral/scale", "coral/attention-scaled"];

/// The text's kernels with `own` in the place of those of [`OTHERS`].
fn text(own: KernelCatalogWire) -> KernelCatalogWire {
    let mut all = crate::sliding_window_catalog();
    all.entries
        .retain(|e| !e.covers.ops.iter().any(|o| OTHERS.contains(&o.op.as_str())));
    all.entries.extend(own.entries);
    all.images.extend(own.images);
    all
}

/// The text's kernels for records with a picture, over a store of `units` pictures: 16, or 2.
///
/// # Errors
/// As [`encoder()`], or another number of units.
pub fn places(
    classes: &'static [BatchBucketWire],
    units: u64,
) -> Result<KernelCatalogWire, String> {
    let own = match units {
        16 => entries!(classes, PLACES, [0, 2]),
        2 => entries!(classes, PLACES, [1, 2]),
        _ => return Err(format!("no first operator over {units} kept pictures")),
    };
    let mut all = text(catalog_of(own)?);
    all.entries.retain(|e| e.id != "coral.cpu/keep-slid-f32");
    all.entries.extend(crate::NAMED.iter().map(entry));
    Ok(all)
}

/// The text's kernels for records without one: the words' own first operator, and the attention of
/// a text whose rows are each alone.
///
/// # Errors
/// As [`encoder()`].
pub fn token_only_catalog(
    classes: &'static [BatchBucketWire],
) -> Result<KernelCatalogWire, String> {
    let mut all = text(catalog_of(entries!(classes, WORDS, [0]))?);
    all.entries.extend(crate::ALONE.iter().map(entry));
    Ok(all)
}
