//! What a launch gives each slot of its build, and launches that were recorded, to be compared with
//! it. A slot that cannot be said in numbers is an error with the slot's name, never a null.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#![allow(dead_code, reason = "each test uses some of it")]
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::{AffineWire, ArgWire, LaunchWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::BufferRoleWire;
use std::fmt::Debug;

/// What one slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Said {
    /// A number of `width` bytes.
    Number { value: i64, width: u64 },
    /// A pointer `from` bytes into buffer number `buffer`, which has `bytes` bytes.
    Buffer { buffer: u64, from: i64, bytes: u64 },
    /// A pointer `from` bytes into a buffer whose size the plan sets, such as a pool of pages.
    Pool { buffer: u64, from: i64 },
    /// A slot that no code reads.
    Null,
}

/// The bytes of a buffer of the contract: none for one whose size the plan sets, an error for one
/// that the contract does not have.
pub type Bytes<'a> = &'a dyn Fn(BufferIxWire) -> Result<Option<u64>, String>;

/// The value of `a`, which no coordinate, parameter or index word moves.
fn constant(a: &AffineWire) -> Result<i64, String> {
    if a.words.is_empty() && a.linear.terms.is_empty() && a.linear.stride_terms.is_empty() {
        Ok(a.linear.constant)
    } else {
        Err(format!("no constant: {a:?}"))
    }
}

/// The numbers of a launch's grid or block.
///
/// # Errors
/// One of them is no constant.
pub fn numbers(all: &[AffineWire]) -> Result<Vec<i64>, String> {
    all.iter().map(constant).collect()
}

/// **What `launch` gives each slot of `build`**, by the slots' names, in their order.
///
/// # Errors
/// Another number of arguments than slots. Else the first slot, by its name, with a number that is
/// no constant, or a pointer to a buffer that the contract does not have.
pub fn slots(
    build: &Binary,
    launch: &LaunchWire,
    bytes: Bytes<'_>,
) -> Result<Vec<(&'static str, Said)>, String> {
    if launch.args.len() != build.params.len() {
        return Err(format!(
            "{}: {} arguments, {} slots",
            build.entry,
            launch.args.len(),
            build.params.len()
        ));
    }
    let said = |arg: &ArgWire| match arg {
        ArgWire::Null => Ok::<_, String>(Said::Null),
        ArgWire::Scalar { value, width } => Ok(Said::Number {
            value: constant(value)?,
            width: *width,
        }),
        ArgWire::Ptr { buffer, offset } => {
            let (buffer, from, bytes) = (buffer.0, constant(offset)?, bytes(*buffer)?);
            Ok(
                bytes.map_or(Said::Pool { buffer, from }, |bytes| Said::Buffer {
                    buffer,
                    from,
                    bytes,
                }),
            )
        }
    };
    let one = |(arg, slot): (&ArgWire, &coral_plan_schema::binary::BinaryParam)| match said(arg) {
        Ok(said) => Ok((slot.name, said)),
        Err(why) => Err(format!("{}, slot {}: {why}", build.entry, slot.name)),
    };
    launch.args.iter().zip(build.params).map(one).collect()
}

/// The bytes of the buffers of an answer of the catalog.
pub fn bytes_of(
    buffers: &[BufferRoleWire],
) -> impl Fn(BufferIxWire) -> Result<Option<u64>, String> + '_ {
    |b| {
        let of = buffers
            .iter()
            .find(|r| r.buffer == b)
            .ok_or_else(|| format!("no buffer {}", b.0))?;
        Ok(of.bytes)
    }
}

/// What a launch was given, by a record or by hand: its grid, its block and a word a slot.
pub struct Given<W> {
    pub grid: Vec<i64>,
    pub block: Vec<i64>,
    pub words: Vec<W>,
}

/// **Where `launch` of `build` is not the one that `given` says**: `grid`, `block`, and by its name
/// each slot for which `same` says no. Each comes with both sides (`rows: Number { .. }, not ..`).
/// A launch that [`slots`] refuses gives that error alone, after the grid's and the block's.
pub fn unlike<W: Debug>(
    build: &Binary,
    launch: &LaunchWire,
    bytes: Bytes<'_>,
    given: &Given<W>,
    same: impl Fn(&str, Said, &W) -> bool,
) -> Vec<String> {
    let mut out = vec![];
    for (what, ours, given) in [
        ("grid", &launch.grid, &given.grid),
        ("block", &launch.block, &given.block),
    ] {
        let ours = numbers(ours);
        if ours.as_ref() != Ok(given) {
            out.push(format!("{what}: {ours:?}, not {given:?}"));
        }
    }
    match slots(build, launch, bytes) {
        Err(why) => out.push(why),
        Ok(ours) => {
            assert_eq!(
                ours.len(),
                given.words.len(),
                "{}: a word a slot",
                build.entry
            );
            let differ = ours
                .into_iter()
                .zip(&given.words)
                .filter(|((name, said), word)| !same(name, *said, word));
            out.extend(
                differ.map(|((name, said), word)| format!("{name}: {said:?}, not {word:?}")),
            );
        }
    }
    out
}

/// The names of what [`unlike`] found.
pub fn names(found: &[String]) -> Vec<&str> {
    found
        .iter()
        .map(|w| w.split(':').next().unwrap_or_default())
        .collect()
}

/// A word of a recorded launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Word {
    /// `c:number`.
    Number(i64),
    /// `b:region:from:bytes`, or `m:` for a table that is mapped: the byte `from` of a region of
    /// memory, and the bytes from there to the end of the buffer.
    Buffer { region: u64, from: i64, bytes: i64 },
    /// `null`.
    Null,
}

impl Word {
    fn read(word: &str) -> Self {
        let f: Vec<&str> = word.split(':').collect();
        let number = |i: usize| {
            f[i].parse::<i64>()
                .unwrap_or_else(|e| panic!("{word}: {e}"))
        };
        match (f[0], f.len()) {
            ("null", 1) => Self::Null,
            ("c", 2) => Self::Number(number(1)),
            ("b" | "m", 4) => Self::Buffer {
                region: number(1) as u64,
                from: number(2),
                bytes: number(3),
            },
            _ => panic!("no word of a record: {word}"),
        }
    }

    /// Whether a slot that holds `said` was recorded as this word. A buffer is known by its bytes,
    /// since the records name regions of memory; the records print a slot that no code reads as the
    /// number 0 or as null.
    pub fn is(&self, said: Said) -> bool {
        match (said, self) {
            (Said::Null, Self::Null | Self::Number(0)) => true,
            (Said::Number { value, .. }, Self::Number(n)) => value == *n,
            (Said::Buffer { from, bytes, .. }, Self::Buffer { bytes: rest, .. }) => {
                bytes as i64 - from == *rest
            }
            _ => false,
        }
    }
}

/// A line of a file of recorded launches.
#[derive(Clone, Debug)]
pub struct Recorded {
    pub line: &'static str,
    columns: Vec<&'static str>,
}

/// **The launches of a recorded file** (`tests/data/*_launch_words.tsv`), a line each. A file names
/// its columns itself, behind `# Columns:` or in its first line.
pub fn recorded(file: &'static str) -> Vec<Recorded> {
    let named = file.lines().find_map(|l| l.strip_prefix("# Columns:"));
    let mut lines = file.lines().filter(|l| !l.starts_with('#'));
    // What a comment says of the columns stands behind them in brackets.
    let columns = match named {
        Some(c) => c.split(" (").next().unwrap_or(c),
        None => lines.next().expect("a line of names"),
    };
    let columns: Vec<&str> = columns.split_whitespace().collect();
    let of = |line: &'static str| {
        assert_eq!(
            line.split('\t').count(),
            columns.len(),
            "{line}: a field a column"
        );
        Recorded {
            line,
            columns: columns.clone(),
        }
    };
    lines.map(of).collect()
}

impl Recorded {
    /// The field of column `name`.
    pub fn field(&self, name: &str) -> &'static str {
        let at = self
            .columns
            .iter()
            .position(|c| *c == name)
            .unwrap_or_else(|| panic!("no column {name}"));
        self.line.split('\t').nth(at).expect("a field a column")
    }

    pub fn number(&self, name: &str) -> u64 {
        self.field(name)
            .parse()
            .unwrap_or_else(|e| panic!("{name}: {e}: {}", self.line))
    }

    /// The launch, its words from column `args`.
    pub fn given(&self, args: &str) -> Given<Word> {
        let three = |name: &str| {
            let all = self.field(name).trim_matches(['[', ']']).split(',');
            all.map(|n| {
                n.trim()
                    .parse()
                    .unwrap_or_else(|e| panic!("{name}: {e}: {}", self.line))
            })
            .collect()
        };
        let words = self.field(args).split(';').map(Word::read).collect();
        Given {
            grid: three("grid"),
            block: three("block"),
            words,
        }
    }
}
