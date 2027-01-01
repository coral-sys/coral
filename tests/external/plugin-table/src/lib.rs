//! **A plugin's own table in a step's block**, from outside Coral: for each batch token, how many
//! pages of its request hold a row that the token sees ([`PagesToSee`]). The attention of
//! `../session`, in the form of `run/`, goes over that many pages and no further. Its contract
//! asks, as a fact, that the pages are enough; Coral judges it on each finished block.
//!
//! [`Library`] is `../session`'s with the table beside its kinds, and [`start`] opens a session
//! with it. Verus reads this crate.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

use coral::author::library::{
    F32, I32, I64, KeptBufferParts, KeptPages, KeptPicks, Plugins, Safetensors, U32, WeightKernels,
    list, weight_kernels,
};
use coral::author::session::{
    NoReuse, OpenConfig, RunningSession, ServingSession, SessionConfig, file_digest,
};
use coral::author::kernel::KernelDeclarations;
use coral::author::device::ServedTarget;
use coral::author::table::{
    BlockTable, Column, CopiedPart, EventData, OwnSteps, TablePlan, WithTables, WordKindData,
};
use external_session::{Operators, Refused, Rule};
use vstd::prelude::*;

/// The kinds of state of `../session`, with the table beside them.
pub type Kinds<T> = WithTables<list![KeptPages, KeptBufferParts, KeptPicks], T>;

/// **All that the user picks for a plan**: `../session`'s choice, and the table `T`.
pub type Library<D, T> =
    Plugins<Operators, (), list![F32, I32, I64, U32], list![Rule], Kinds<T>, D>;

/// The session that runs, on the device `X`, with the table `T`.
pub type Running<X, D, T> =
    RunningSession<Library<D, T>, Rule, Safetensors, X, WeightKernels, NoReuse>;

verus! {

/// The name of the attention of `../session`, `external.session/attend`, whose digest its launches
/// name. Its bytes, for the digest: a string's bytes are not code that Verus reads.
fn attention_name() -> (r: Vec<u8>) {
    vec![
        101, 120, 116, 101, 114, 110, 97, 108, 46, 115, 101, 115, 115, 105, 111, 110, 47, 97, 116,
        116, 101, 110, 100,
    ]
}

/// The rows of a page.
pub const PAGE: usize = 4;

/// The most pages of a request: one of 64 tokens.
pub const MOST: i64 = 16;

/// The batch tokens of a record: `../session` has records of two alone.
pub const TOKENS: usize = 2;

/// **Which words the table gives**, for the tests: the right ones, others that the kernel's facts
/// allow, or a fault that Coral has to catch.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Words {
    /// The pages that hold a row which the token sees.
    Right,
    /// So many more, and never more than [`MOST`]: the kernel does more work for the same result.
    More(u8),
    /// A fault: one page too few.
    OneTooFew,
    /// A fault: one more than [`MOST`].
    TooMany,
    /// A fault: the column lies where the kernel reads the lengths, a table of the engine's.
    OnTheEngine,
}

/// Which words a table gives, by its type. A session's table goes with it from thread to thread.
pub trait Gives: Send + Sync + 'static {
    /// It.
    fn words() -> (w: Words);
}

/// The right ones.
pub struct Right;

impl Gives for Right {
    fn words() -> (w: Words) {
        Words::Right
    }
}

/// `N` more.
pub struct More<const N: u8>;

impl<const N: u8> Gives for More<N> {
    fn words() -> (w: Words) {
        Words::More(N)
    }
}

/// One too few.
pub struct OneTooFew;

impl Gives for OneTooFew {
    fn words() -> (w: Words) {
        Words::OneTooFew
    }
}

/// One more than there can be.
pub struct TooMany;

impl Gives for TooMany {
    fn words() -> (w: Words) {
        Words::TooMany
    }
}

/// The column over the engine's.
pub struct OnTheEngine;

impl Gives for OnTheEngine {
    fn words() -> (w: Words) {
        Words::OnTheEngine
    }
}

/// **The table**: one 32-bit word for each batch token. `G` says which words it gives.
pub struct PagesToSee<G> {
    /// Its column.
    pub column: Column,
    /// Which words.
    pub words: Words,
    /// The same, by its type.
    pub gives: core::marker::PhantomData<G>,
}

/// The pages that hold the first `seen` rows of a request.
pub open spec fn pages_of(seen: int) -> int {
    (seen + PAGE - 1) / PAGE as int
}

/// The word of token `j` of a request with the steps `own`: it sees the rows before this record and
/// those of this record up to its own.
pub open spec fn word_for(words: Words, own: OwnSteps, j: int) -> int {
    let pages = pages_of(own.before + j + 1);
    let most = if pages > MOST {
        MOST as int
    } else {
        pages
    };
    match words {
        Words::Right | Words::OnTheEngine => most,
        Words::More(n) => if most + n > MOST {
            MOST as int
        } else {
            most + n
        },
        Words::OneTooFew => most - 1,
        Words::TooMany => MOST + 1,
    }
}

/// `word_for`, worked out.
fn word_for_x(words: Words, own: OwnSteps, j: usize) -> (v: i64)
    requires
        j < own.count,
    ensures
        v == word_for(words, own, j as int) && -1 <= v <= MOST + 1,
{
    let seen: u128 = own.before as u128 + j as u128 + 1;
    let pages: u128 = (seen + PAGE as u128 - 1) / PAGE as u128;
    let most: i64 = if pages > MOST as u128 {
        MOST
    } else {
        pages as i64
    };
    match words {
        Words::Right | Words::OnTheEngine => most,
        Words::More(n) => if most + n as i64 > MOST {
            MOST
        } else {
            most + n as i64
        },
        Words::OneTooFew => most - 1,
        Words::TooMany => MOST + 1,
    }
}

/// Whether `a` and `b` are the same bytes.
fn same(a: &[u8], b: &[u8; 32]) -> (r: bool) {
    if a.len() != 32 {
        return false;
    }
    let mut i: usize = 0;
    while i < 32
        invariant
            a@.len() == 32,
        decreases 32 - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The event of the plan whose launch is the attention's, and which reads its tables.
fn attention_event<'a>(events: &[&'a EventData], digest: &[u8; 32]) -> (r: Option<&'a EventData>)
    ensures
        r matches Some(ev) ==> ev.reads@.len() >= 3,
{
    let mut e: usize = 0;
    while e < events.len()
        decreases events@.len() - e,
    {
        let ev = events[e];
        if ev.launches.len() == 1 && ev.reads.len() >= 3 && same(
            ev.launches[0].digest.as_slice(),
            digest,
        ) {
            return Some(ev);
        }
        e += 1;
    }
    None
}

/// The first byte of the block that an upload copies to the start of buffer `dev`.
fn copied_to(copies: &[CopiedPart], dev: u64) -> (r: Option<usize>) {
    let mut i: usize = 0;
    while i < copies.len()
        decreases copies@.len() - i,
    {
        if copies[i].dev.0 == dev {
            return Some(copies[i].start);
        }
        i += 1;
    }
    None
}

impl<G: Gives> BlockTable for PagesToSee<G> {
    closed spec fn columns(&self) -> Seq<Column> {
        seq![Column { kind: WordKindData::I32, ..self.column }]
    }

    open spec fn token_word(&self, k: int, own: OwnSteps, j: int) -> int {
        word_for(self.words, own, j)
    }

    /// No token, no page.
    open spec fn empty_word(&self, k: int) -> int {
        0
    }

    /// The attention's last read is the table: its cell's buffer is a copy of a part of the block,
    /// and its offset the table's place there.
    fn find(p: &TablePlan<'_>) -> (r: Result<Option<Self>, &'static str>) {
        let name = attention_name();
        let digest = file_digest(name.as_slice());
        let Some(ev) = attention_event(p.events, &digest) else { return Ok(None) };
        let words = G::words();
        // With the fault, the column is laid where the kernel reads the lengths.
        let back = match words {
            Words::OnTheEngine => 3,
            _ => 1,
        };
        let view = &ev.reads[ev.reads.len() - back];
        if view.cells.len() != 1 || view.cells[0].width != 4 {
            return Err("the attention's read is not a table of 32-bit words");
        }
        let cell = &view.cells[0];
        let Some(start) = copied_to(p.copies, cell.buffer.0) else {
            return Err("the table goes to the kernel by no upload")
        };
        let c = cell.offset.linear.constant;
        if c < 0 || start as u128 + c as u128 > p.len as u128 {
            return Err("the table lies outside the block");
        }
        let at = (start as u128 + c as u128) as usize;
        let n = TOKENS;
        if n * 4 > p.len - at {
            return Err("the table lies outside the block");
        }
        let column = Column { at, step: 4, n, kind: WordKindData::I32 };
        assert(column.wf(p.len as int));
        Ok(Some(PagesToSee { column, words, gives: core::marker::PhantomData }))
    }

    fn list_columns(&self) -> (cs: Vec<Column>) {
        let cs =
            vec![
            Column {
                at: self.column.at,
                step: self.column.step,
                n: self.column.n,
                kind: WordKindData::I32,
            },
        ];
        assert(cs@ =~= self.columns());
        cs
    }

    fn give_token_word(&self, k: usize, own: OwnSteps, j: usize) -> (v: i64) {
        word_for_x(self.words, own, j)
    }

    fn give_empty_word(&self, k: usize) -> (v: i64) {
        0
    }
}

/// **Opens a session on `target` for `c` with the table `T`, and starts it.** What the session
/// promises is `../session`'s, whatever `T` does: it was opened for the very `c` and on the very
/// `target`, and Coral's release claim stands behind all that it gives out.
#[allow(clippy::result_large_err, reason = "a refusal is built once, when the session starts, and ends it")]
pub fn start<X: ServedTarget, D: KernelDeclarations, T: BlockTable + Send + Sync + 'static>(
    target: X,
    c: OpenConfig,
    settings: SessionConfig,
) -> (r: Result<Running<X, D, T>, Refused>)
    ensures
        r matches Ok(s) ==> s.whole() && s.opened_for(c),
        r matches Ok(s) ==> s.runs_as(settings) && s.target() == target && s.all_claimed(),
{
    let opened = match ServingSession::<Library<D, T>, Rule, Safetensors, X, WeightKernels>::open::<
        _,
        _,
    >(c, target, weight_kernels()) {
        Ok(opened) => opened,
        Err(not) => {
            let (why, closed) = not.into_parts();
            return Err(Refused { why, at_rest: closed.is_ok() });
        },
    };
    match opened.running_on_one::<NoReuse>(settings, ()) {
        Ok(running) => Ok(running),
        Err(not) => {
            let at_rest = not.closed.is_ok();
            Err(Refused { why: not.why, at_rest })
        },
    }
}

} // verus!
