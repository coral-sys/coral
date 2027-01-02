//! **A kernel as its own declaration gives it** ([`DeclaredWire`]): the contract of one variant at
//! given sizes, in the declaration's own numbers, and what each of these numbers stands for. The
//! attribute `#[kernel_contract]` writes a function `declared(variant, args)` beside each contract
//! that gives one; a card's kernels list the contracts' texts, which have them ([`CardKernel`]).
//!
//! Nothing of a plan is in it, so a plan cannot change it. A plan's contract is held against it
//! once its numbers have the plan's in their place.
mod early;
pub use early::possible;
use crate::binary::{codec_place, mixed_up, scaled_with, BinaryFormat, NamedBuilds, FORMATS, SCALED};
use crate::contract_data::{AssertWire, ContractWire, ViewWire};

/// What stands behind a contract's name in the origin of its first launch, where that runs once in
/// a step as a contract of its own ([`crate::once`]).
pub const ONCE: &str = ".once";

/// A buffer of a declaration's contract. The plan gives it another number.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeclaredBuffer {
    /// Its name in the declaration.
    pub name: &'static str,
    /// The rank that holds it.
    pub rank: u64,
    /// Its bytes at these sizes; of a table with a row for each request the bytes of a row; none
    /// for a pool, which has as many pages as the plan says.
    pub bytes: Option<u64>,
    /// The most rows of such a table; 0 for any other buffer.
    pub requests: u64,
    /// What it is for.
    pub usage: crate::binary::BinaryUse,
}

/// A parameter: a count that the plan says anew for each record.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeclaredParam {
    /// Its name in the declaration.
    pub name: &'static str,
    /// Its legal range, both ends, by the facts that the launches ask for
    /// (`coral_plan_contract_builders::legal::range_of`, proved). A count that nothing goes by may
    /// be any: what the facts say of it is asked with them. None: something goes by it, and no fact
    /// bounds it at both ends.
    pub range: Option<(i64, i64)>,
}

/// An operation or a number format, by its id and words. A word that is `None` is one that the
/// kernel does not care for.
pub type DeclaredWords = (&'static str, Vec<Option<u64>>);

/// Why a launch may read bytes that no launch before it is stated to write and that do not come
/// from outside.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum OwnReadWhyWire {
    /// It finds there only what it wrote itself in this call (`written_inside!`).
    WrittenInside,
    /// Whatever stands there changes no result (`changes_nothing!`).
    ChangesNothing,
}

/// A read that a contract's text names for itself.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OwnReadWire {
    /// The event that reads.
    pub event: u64,
    /// The one cell that it reads, at each point of the view.
    pub view: ViewWire,
    /// Why no result hangs on what stood there.
    pub why: OwnReadWhyWire,
}

/// One variant of a kernel's contract at its sizes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeclaredWire {
    /// The contract. Buffers are the places in `buffers`, parameters those in `params`, operations
    /// those in `ops`; a format's number is that in `codecs`, a rank counts from 0, and each launch
    /// is on device 0. The launches have their digests once a card gave them
    /// (`coral_plan_contract_builders::card::of_card`).
    pub contract: ContractWire,
    /// The build of each launch, in the order of the events and of the launches in each.
    pub builds: Vec<&'static str>,
    /// The operations.
    pub ops: Vec<DeclaredWords>,
    /// The formats of its views, each with its number there.
    pub codecs: Vec<(u64, DeclaredWords)>,
    /// The parameters.
    pub params: Vec<DeclaredParam>,
    /// The buffers.
    pub buffers: Vec<DeclaredBuffer>,
    /// The inputs whose numbers say where the kernel puts other rows of a call; empty for nearly
    /// all.
    pub placement_ports: Vec<u64>,
    /// The cells that a launch loads and that count for nothing (`masked!`). A start asks that an
    /// event reads each.
    pub masked: Vec<ViewWire>,
    /// The reads of its own scratch that a launch makes before any launch is stated to write there.
    /// A start asks that the contract has no other such read, and that it needs each of these.
    pub own_reads: Vec<OwnReadWire>,
    /// The facts that a launch asks for the value alone (`requires_for_value!`): where one does not
    /// hold, the launch still touches only what its views say and leaves the facts that it states.
    /// A plan that states a value of the contract has to ask them, and one that states none has to
    /// leave them out.
    pub for_value: Vec<AssertWire>,
    /// How many events, the first ones, may run once in a step, those of all GPUs counted: each is
    /// a launch, or a call that several GPUs make together. Where there is one the variant is two
    /// contracts ([`crate::once`]), and `of_card` gives the one that is asked.
    pub once_launches: usize,
}

/// The function of a contract that gives its rows: the variant's number, and the sizes that its
/// launches are captured at, in the order of its header. `None`: it has no such variant, or the
/// text refuses the sizes.
pub type DeclaredFn = fn(u64, &[i64]) -> Option<DeclaredWire>;

/// What `#[kernel_contract]` writes of a contract: its name, the function that gives its rows, and
/// the builds of its rows. All are of the one text.
pub struct DeclaredText {
    /// The contract's name.
    pub name: &'static str,
    /// Its rows.
    pub declared: DeclaredFn,
    /// The builds that its rows name.
    pub builds: &'static [NamedBuilds],
}

/// A kernel of a card that a plan may run.
pub struct CardKernel {
    /// Its text.
    pub text: &'static DeclaredText,
    /// The most of each size, in the order of the contract's header.
    pub most: &'static [i64],
    /// The variants that no plan may run.
    pub without: &'static [u64],
}

/// The builds of each kernel of `card`, for the judge of a start.
pub const fn builds_of<const N: usize>(card: &[CardKernel]) -> [&'static [NamedBuilds]; N] {
    assert!(card.len() == N, "one list for each kernel");
    let (mut out, mut i): ([&'static [NamedBuilds]; N], usize) = ([&[]; N], 0);
    while i < N {
        out[i] = card[i].text.builds;
        i += 1;
    }
    out
}

#[allow(
    clippy::panic,
    reason = "it runs in a constant alone, where it is a compile error"
)]
/// The value of a digit of a hexadecimal number.
const fn digit(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("a digest is written in lowercase hex"),
    }
}

/// The rows of a table of launch digests, each a build and 32 bytes in lowercase hex, with those
/// bytes.
pub const fn codes<const N: usize>(
    table: &[(&'static str, &str)],
) -> [(&'static str, [u8; 32]); N] {
    assert!(table.len() == N, "one digest for each build");
    let (mut out, mut i) = ([("", [0; 32]); N], 0);
    while i < N {
        let hex = table[i].1.as_bytes();
        assert!(hex.len() == 64, "a digest has 32 bytes");
        let (mut digest, mut j) = ([0; 32], 0);
        while j < 32 {
            digest[j] = digit(hex[2 * j]) * 16 + digit(hex[2 * j + 1]);
            j += 1;
        }
        out[i] = (table[i].0, digest);
        i += 1;
    }
    out
}

/// What a kernel does with an op's value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpModeWire {
    /// Computes it.
    Compute,
    /// Copies it into state that a later step reads, once in so many steps: 1, every row; else the
    /// rows that end a block of so many steps alone, one after another, and nothing else of the
    /// value outlives its step. The builder asks for this for each value that a window of the graph
    /// reads from an earlier step, by the number that its readers have
    /// ([`crate::graph::Reach::Ends`]). A kernel that reads the ends of blocks may have the size of
    /// a block as a word of its own. That it is this number is the plan check's to find, by the
    /// steps that each port's key names; nothing asks it before.
    Store(u64),
    /// Copies the value of each emitting row into a compact buffer, row `pick[p]` to row `p`. The
    /// builder asks for this, just before the first [`crate::kernel::StepsWire::Emitting`] op, for
    /// each value such an op reads from the other ops. It adds no node: the gathered buffer holds
    /// the same value at the same step in a second place.
    Gather,
}

/// An operation a contract covers: whether it is computed, stored or gathered; its family; its
/// words, none for any; its value's length, none where the text does not say it.
pub type DeclaredOpText = (OpModeWire, &'static str, Vec<Option<u64>>, Option<u64>);

/// A refusal that names what is missing. The refusals of a contract are texts of the program: one
/// stays in memory each time.
pub(crate) fn said(why: String) -> &'static str {
    why.leak()
}

/// Refuses two formats of a contract that share a name, a codec or a number. None can share one
/// with the list ([`BinaryFormat::new`]).
pub(crate) fn check_formats_distinct(formats: &[BinaryFormat]) -> Result<(), &'static str> {
    for (i, f) in formats.iter().enumerate() {
        if let Some(g) = formats[..i].iter().find(|g| mixed_up(**g, *f)) {
            let two = format!("`{}` and `{}`", g.name(), f.name());
            return Err(said(format!(
                "two formats of the contract share a name, a codec or a number: {two}"
            )));
        }
    }
    Ok(())
}

/// The codec, with its words, of each number that a view may have: of the listed formats, of the
/// codes with a scale, and of `own`, the formats of other crates that the contract's buffers have.
///
/// # Errors
/// Two of `own` share a name, a codec or a number, so that a view of that number names either.
pub fn codecs_of(own: &[BinaryFormat]) -> Result<Vec<(u64, DeclaredWords)>, &'static str> {
    check_formats_distinct(own)?;
    let told = |words: &[u64]| words.iter().map(|w| Some(*w)).collect();
    let of = |n, f: &BinaryFormat| Some((n, (f.codec()?, told(f.words()))));
    let listed = (0..).zip(&FORMATS).filter_map(|(n, f)| of(n, f));
    let scaled = SCALED.iter().filter_map(|s| {
        let (_, n) = scaled_with(s.codes)?;
        Some((n, (s.codec, told(s.words))))
    });
    let own = own.iter().filter_map(|f| of(codec_place(*f), f));
    Ok(listed.chain(scaled).chain(own).collect())
}
