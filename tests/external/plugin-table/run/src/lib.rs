//! **`../session`'s model that keeps pages, with an attention that is told how far to go.** Its
//! kernel goes over the pages of a request in whole pages, as a kernel for a GPU does, and passes
//! over each place behind the rows that the token sees. Without a table it goes over all pages
//! that a request can have. With the plugin's word it goes over that many, and gives the same.
//!
//! The contract states the same cells and the same result as `../session`'s. It adds the table, and
//! the facts that make a shorter way right: the pages hold every row that the token sees.
//!
//! Plain Rust, and none of it is proved. What the start promises is proved in
//! `external-plugin-table`, above this folder.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::panic, reason = "an example fails loudly")]
pub mod alias;

use coral::author::kernel::{DeclaredKernel, KernelDeclarations, RoleData, contract_of};
use coral::author::session::{BatchScheduler, Clients, Scheduler};
use coral::author::table::{BlockTable, Column, OwnSteps, TablePlan, WordKindData};
use coral::plan::catalog::{
    AffineWire, ArgWire, AssertWire, BufferIxWire, BufferRoleWire, BuiltWire, CellWire,
    ContractWire, EventWire, KernelBuild, KernelCatalogWire, LaunchWire, LinearWire, NeedWire,
    OriginPlaceWire, ParamIxWire, VarWire, ViewWire, WordKindWire, WordWire,
};
use coral::request::{EndWire, ReqIdWire, ServerEndReason};
use external_plugin_table::{MOST, PagesToSee, Right, Running, start};
use external_session::Refused;
use external_session_run::device::{Memory, OneWithAttention};
use external_session_run::kernels::{self, Declared, ROWS};
use external_session_run::model::LONGEST;
use external_session_run::pages::PageKernel;
use external_session_run::{Ask, Client, Opens, PAGE, knobs, opens_for, with_pages};
use std::sync::atomic::{AtomicU64, Ordering};

/// The role by which the plan builder knows the table.
pub const ROLE: &str = "external.plugin-table/pages-to-see";

/// The places that the attention went over, in this process.
pub static WENT_OVER: AtomicU64 = AtomicU64::new(0);

/// The attention's contract reads the table as data.
pub const AS_DATA: u8 = 0;
/// **A planted fault**: which of the table's words it reads is bounded by the table's words, as a
/// guard.
pub const AS_A_PLACE: u8 = 1;
/// **A planted fault**: a launch before it copies the words into scratch memory and says of the
/// copy what the plugin's words have to be, and the attention's read is bounded by the copy.
pub const THROUGH_SCRATCH: u8 = 2;
/// **A planted fault**: a word of the table is an argument of the launch.
pub const AS_AN_ARGUMENT: u8 = 3;
/// **A planted fault** of another kernel (`alias`): it goes by words that it finds in scratch
/// memory of its own, and the plan lays that memory on the table's, as a buffer of all the block's
/// copy.
pub const BY_ANOTHER_NUMBER: u8 = 4;
/// The same, as a buffer of the table's tile alone.
pub const BY_A_TILE_OF_IT: u8 = 5;

/// No fault: the words say how many rows each request had before the record ([`RowsBefore`]), and
/// the contract states just that, in the form in which Coral finds a table of its own.
pub const AS_ROWS_BEFORE: u8 = 6;

// The attention's tables of `../session`: how many rows each request has with this record, and
// where its rows of the record start.
const LENS: BufferIxWire = BufferIxWire(4);
const STARTS: BufferIxWire = BufferIxWire(5);

pub(crate) fn linear(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// Word `more + d` of the table in buffer `b`.
pub(crate) fn word(b: BufferIxWire, d: u64, more: i64) -> WordWire {
    WordWire {
        buffer: b,
        index: linear(more, vec![(1, VarWire::Dim(d))]),
        kind: WordKindWire::I32,
    }
}

pub(crate) fn affine(linear: LinearWire, words: Vec<(i64, WordWire)>) -> AffineWire {
    AffineWire { linear, words }
}

/// **Adds the table to the attention's contract `k`**, as buffer `table`: one more read, a word for
/// each batch token of a full record; the facts; and the pointer, behind the kernel's other
/// arguments. `rows`, `requests`: the parameters that count them. `codec`: the number format of a
/// table's words.
///
/// The facts: each word is between 0 and the most pages of a request. And for token `t` of request
/// `s`, `PAGE * word[t]` is at least the rows that the token sees, by the engine's own tables:
/// `lens[s] - starts[s + 1] + t + 1`. No cell and no result is bounded by the word.
fn with_table(
    k: &mut ContractWire,
    table: BufferIxWire,
    (rows, requests): (ParamIxWire, ParamIxWire),
    codec: u64,
    reads: u8,
) {
    let all = linear(ROWS as i64, vec![]);
    let live = |p| linear(0, vec![(1, VarWire::Param(p))]);
    let mut view = ViewWire {
        rank: 1,
        bounds: vec![all.clone()],
        guards: vec![],
        cells: vec![CellWire {
            buffer: table,
            offset: affine(linear(0, vec![(4, VarWire::Dim(0))]), vec![]),
            width: 4,
        }],
        write_units: vec![],
        codec,
        lane: linear(0, vec![]),
    };
    if reads == AS_A_PLACE {
        // It reads the words of the rows whose word is 0 or more.
        let guard = affine(linear(0, vec![]), vec![(1, word(table, 0, 0))]);
        view.guards.push(guard);
    }
    let each = |conclusion| AssertWire::AllHold {
        rank: 1,
        bounds: vec![all.clone()],
        guards: vec![],
        conclusion,
    };
    let (t, s) = (|| VarWire::Dim(0), 1);
    let enough = AssertWire::AllHold {
        rank: 2,
        bounds: vec![live(rows), live(requests)],
        guards: vec![
            affine(linear(0, vec![(1, t())]), vec![(-1, word(STARTS, s, 0))]),
            affine(linear(-1, vec![(-1, t())]), vec![(1, word(STARTS, s, 1))]),
        ],
        conclusion: affine(
            linear(-1, vec![(-1, t())]),
            vec![
                (PAGE as i64, word(table, 0, 0)),
                (-1, word(LENS, s, 0)),
                (1, word(STARTS, s, 1)),
            ],
        ),
    };
    let event = &mut k.events[0];
    event.reads.push(view);
    if reads == AS_ROWS_BEFORE {
        event.int_pre.extend(rows_before(table, rows, requests));
    } else {
        event.int_pre.extend([
            each(affine(linear(0, vec![]), vec![(1, word(table, 0, 0))])),
            each(affine(linear(MOST, vec![]), vec![(-1, word(table, 0, 0))])),
            enough,
        ]);
    }
    event.launches[0].args.push(ArgWire::Ptr {
        buffer: table,
        offset: affine(linear(0, vec![]), vec![]),
    });
    if reads == AS_AN_ARGUMENT {
        let first = WordWire {
            index: linear(0, vec![]),
            ..word(table, 0, 0)
        };
        event.launches[0].args.push(ArgWire::Scalar {
            value: affine(linear(0, vec![]), vec![(1, first)]),
            width: 8,
        });
    }
    if reads == THROUGH_SCRATCH {
        through_scratch(k, table, codec);
    }
}

/// The two halves of: word `t` is the rows that token `t`'s request `s` had before the record, by
/// the engine's tables: `lens[s] - starts[s + 1] + starts[s]`.
fn rows_before(table: BufferIxWire, rows: ParamIxWire, requests: ParamIxWire) -> [AssertWire; 2] {
    let live = |p| linear(0, vec![(1, VarWire::Param(p))]);
    [1, -1].map(|sign| AssertWire::AllHold {
        rank: 2,
        bounds: vec![live(rows), live(requests)],
        guards: vec![
            affine(
                linear(0, vec![(1, VarWire::Dim(0))]),
                vec![(-1, word(STARTS, 1, 0))],
            ),
            affine(
                linear(-1, vec![(-1, VarWire::Dim(0))]),
                vec![(1, word(STARTS, 1, 1))],
            ),
        ],
        conclusion: affine(
            linear(0, vec![]),
            vec![
                (sign, word(LENS, 1, 0)),
                (-sign, word(STARTS, 1, 1)),
                (sign, word(STARTS, 1, 0)),
                (-sign, word(table, 0, 0)),
            ],
        ),
    })
}

/// The fault of [`THROUGH_SCRATCH`]; the scratch memory is the buffer behind the table.
fn through_scratch(k: &mut ContractWire, table: BufferIxWire, codec: u64) {
    let scratch = BufferIxWire(table.0 + 1);
    let all = || vec![linear(ROWS as i64, vec![])];
    let words_of = |b: BufferIxWire, written: bool| {
        let cell = || CellWire {
            buffer: b,
            offset: affine(linear(0, vec![(4, VarWire::Dim(0))]), vec![]),
            width: 4,
        };
        ViewWire {
            rank: 1,
            bounds: all(),
            guards: vec![],
            cells: vec![cell()],
            write_units: if written { vec![cell()] } else { vec![] },
            codec,
            lane: linear(0, vec![]),
        }
    };
    let facts = || {
        [(0, 1), (MOST, -1)].map(|(constant, sign)| AssertWire::AllHold {
            rank: 1,
            bounds: all(),
            guards: vec![],
            conclusion: affine(linear(constant, vec![]), vec![(sign, word(scratch, 0, 0))]),
        })
    };
    let start_of = |b| ArgWire::Ptr {
        buffer: b,
        offset: affine(linear(0, vec![]), vec![]),
    };
    let second = &mut k.events[0];
    // What the attention asks of the engine's tables has to hold when its unit begins.
    let asked = second.int_pre.clone();
    let mut copy = second.launches[0].clone();
    copy.args = vec![start_of(table), start_of(scratch)];
    second.preds = vec![0];
    let last = second.reads.len() - 1;
    second.reads[last]
        .guards
        .push(affine(linear(0, vec![]), vec![(1, word(scratch, 0, 0))]));
    second.int_pre.extend(facts());
    second.launches[0].args.push(start_of(scratch));
    let first = EventWire {
        launches: vec![copy],
        preds: vec![],
        reads: vec![words_of(table, false)],
        writes: vec![words_of(scratch, true)],
        int_pre: asked,
        int_post: facts().into(),
    };
    k.events.insert(0, first);
}

/// The attention's contract for what a plan needs, with the table.
fn attention_built(need: &NeedWire<'_>, reads: u8) -> Result<BuiltWire, &'static str> {
    let all = kernels::catalog_with_pages();
    let entry = all
        .entries
        .iter()
        .find(|e| e.id == PageKernel::Attend.name())
        .ok_or("the attention")?;
    let KernelBuild::Whole(build) = &entry.build else {
        return Err("the attention is not built whole");
    };
    let mut built = build(need)?;
    let table = BufferIxWire(built.buffers.len() as u64);
    let count = |role| need.param(role).ok_or("the plan does not count its rows");
    let codec = need.codec("coral/u32", &[]).ok_or("a number format")?;
    let counts = (count("rows")?, count("requests")?);
    with_table(&mut built.contract, table, counts, codec, reads);
    let role = |buffer, role: &str, scratch| BufferRoleWire {
        buffer,
        role: role.to_string(),
        bytes: Some(4 * ROWS),
        scratch,
        rank: None,
        persistent: false,
    };
    built.buffers.push(role(table, ROLE, false));
    if reads == THROUGH_SCRATCH {
        let copy = BufferIxWire(table.0 + 1);
        built
            .buffers
            .push(role(copy, "external.plugin-table/copy", true));
    }
    if let Some(origin) = &mut built.origin {
        let all = built.buffers.len() as u64;
        origin
            .places
            .extend((table.0..all).map(|b| OriginPlaceWire {
                buffer: BufferIxWire(b),
                offset: linear(0, vec![]),
            }));
    }
    Ok(built)
}

/// `../session`'s kernels, whose attention reads the table as `reads` says.
pub fn catalog(reads: u8) -> KernelCatalogWire {
    let mut all = kernels::catalog_with_pages();
    for e in all
        .entries
        .iter_mut()
        .filter(|e| e.id == PageKernel::Attend.name())
    {
        e.build = KernelBuild::Whole(match reads {
            AS_A_PLACE => |n| attention_built(n, AS_A_PLACE),
            THROUGH_SCRATCH => |n| attention_built(n, THROUGH_SCRATCH),
            AS_AN_ARGUMENT => |n| attention_built(n, AS_AN_ARGUMENT),
            AS_ROWS_BEFORE => |n| attention_built(n, AS_ROWS_BEFORE),
            _ => |n| attention_built(n, AS_DATA),
        });
    }
    if [BY_ANOTHER_NUMBER, BY_A_TILE_OF_IT].contains(&reads) {
        alias::add_to(&mut all);
    }
    all
}

/// **What the kernels are declared to do**: `../session`'s, and the attention with the table, which
/// it reads as `R` says ([`AS_DATA`] or a fault).
pub struct DeclaredWithTable<const R: u8>;

impl<const R: u8> KernelDeclarations for DeclaredWithTable<R> {
    fn target() -> &'static str {
        Declared::target()
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        if [BY_ANOTHER_NUMBER, BY_A_TILE_OF_IT].contains(&R) && name == alias::NAME {
            return alias::declared(row, args);
        }
        let mut d = Declared::declared(name, row, args)?;
        if name != PageKernel::Attend.name() {
            return Some(d);
        }
        // What `with_table` adds, written in the kernel's own numbers (its first two parameters
        // count the rows and the requests, and a table's format is its fourth) and made a
        // declaration's.
        let table = BufferIxWire(d.roles.len() as u64);
        let nothing = || linear(0, vec![]);
        let mut added = ContractWire {
            events: vec![EventWire {
                launches: vec![LaunchWire {
                    kernel: 0,
                    rank: 0,
                    device: 0,
                    digest: vec![],
                    grid: vec![],
                    block: vec![],
                    peer: None,
                    comm: None,
                    args: vec![],
                }],
                preds: vec![],
                reads: vec![],
                writes: vec![],
                int_pre: vec![],
                int_post: vec![],
            }],
            items: affine(nothing(), vec![]),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        };
        with_table(&mut added, table, (ParamIxWire(0), ParamIxWire(1)), 3, R);
        let added = contract_of(added);
        // With the fault of a copy, the launch that makes it stands in front.
        let (front, mine) = added.events.split_at(added.events.len() - 1);
        let (mine, event) = (&mine[0], &mut d.contract.events[0]);
        event.preds.clone_from(&mine.preds);
        let before = event.int_pre.len();
        event.reads.extend(mine.reads.iter().cloned());
        event.int_pre.extend(mine.int_pre.iter().cloned());
        event.launches[0]
            .args
            .extend(mine.launches[0].args.iter().cloned());
        for event in front.iter().rev() {
            let mut event = event.clone();
            event.launches[0]
                .digest
                .clone_from(&d.contract.events[0].launches[0].digest);
            event.launches[0]
                .grid
                .clone_from(&d.contract.events[0].launches[0].grid);
            event.launches[0]
                .block
                .clone_from(&d.contract.events[0].launches[0].block);
            let asked = d.contract.events[0].int_pre.iter().take(before).cloned();
            event.int_pre = asked.chain(event.int_pre.iter().cloned()).collect();
            d.contract.events.insert(0, event);
        }
        for scratch in [false, true].into_iter().take(1 + front.len()) {
            d.roles.push(RoleData {
                bytes: Some(4 * ROWS),
                rank: 0,
                align: 1,
                scratch,
            });
        }
        Some(d)
    }
}

/// **The attention that goes only as far as the table says.** `args`: those of `../session`'s, and
/// behind them the table. For each token it goes over whole pages, as many as the token's word, and
/// passes over a place behind the rows that the token sees: it reads no byte there. That those
/// pages are enough is a fact that Coral judged before this launch.
pub fn attend(rows: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    attend_over(rows, args, memory, |word, _| word)
}

/// The attention of [`AS_ROWS_BEFORE`]: it works the pages out from the rows before the record and
/// the token's place in it.
fn attend_behind(rows: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    attend_over(rows, args, memory, |before, place| {
        (before + place + 1).div_ceil(PAGE)
    })
}

/// The attention, which goes over `pages_of(word, place)` pages for a token with the word `word`
/// at place `place` of its request's tokens of the record.
fn attend_over(
    rows: usize,
    args: &[u64],
    memory: &mut Memory,
    pages_of: fn(u64, u64) -> u64,
) -> Option<()> {
    let [from, pages, out, table, lens, starts, requests, len, entries, page_rows, page_bytes, pages_to_see] =
        *args
    else {
        return None;
    };
    let long = 4 * len;
    let word = |m: &Memory, at: u64| {
        let bytes = m.read(at, 4)?.try_into().ok()?;
        u64::try_from(i32::from_le_bytes(bytes)).ok()
    };
    let floats = |m: &Memory, at: u64| -> Option<Vec<f64>> {
        let bytes = m.read(at, usize::try_from(long).ok()?)?.as_chunks::<4>().0;
        Some(
            bytes
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
        )
    };
    for t in 0..rows as u64 {
        let mut seen = vec![];
        for s in 0..requests {
            let (begin, end) = (
                word(memory, starts + 4 * s)?,
                word(memory, starts + 4 * (s + 1))?,
            );
            if !(begin..end).contains(&t) {
                continue;
            }
            let sees = (word(memory, lens + 4 * s)? + t + 1).checked_sub(end)?;
            for p in 0..pages_of(word(memory, pages_to_see + 4 * t)?, t - begin) {
                for r in 0..page_rows {
                    WENT_OVER.fetch_add(1, Ordering::Relaxed);
                    if p * page_rows + r >= sees {
                        continue;
                    }
                    let page = word(memory, table + 4 * (entries * s + p))?;
                    seen.push(floats(memory, pages + page_bytes * page + long * r)?);
                }
            }
        }
        let query = floats(memory, from + long * t)?;
        let row: Vec<u8> = with_pages::attended(&query, &seen)
            .into_iter()
            .flat_map(|x| (x as f32).to_le_bytes())
            .collect();
        memory.write(out + long * t, &row)?;
    }
    Some(())
}

/// What a session is opened from, with the attention that reads the table as `reads` says.
pub fn opens(reads: u8) -> Opens {
    if [BY_ANOTHER_NUMBER, BY_A_TILE_OF_IT].contains(&reads) {
        return alias::opens(reads == BY_ANOTHER_NUMBER);
    }
    opens_for(
        with_pages::model(),
        &catalog(reads),
        with_pages::checkpoint(),
    )
}

/// The column where the block ends: of its two words the second lies outside the block.
pub const OUTSIDE_THE_BLOCK: u8 = 0;
/// A column of one word, for a plan of two batch tokens.
pub const ONE_WORD: u8 = 1;
/// A column with bytes between its words.
pub const WITH_A_GAP: u8 = 2;

/// **Planted faults: the table with its column laid wrong**, as `L` says. The first Verus would
/// refuse ([`BlockTable::find`] promises columns in the block); an author who does not ask Verus
/// can still write it.
pub struct LaidWrong<const L: u8>(PagesToSee<Right>, Column);

impl<const L: u8> BlockTable for LaidWrong<L> {
    fn find(p: &TablePlan<'_>) -> Result<Option<Self>, &'static str> {
        let found = PagesToSee::<Right>::find(p)?;
        Ok(found.map(|t| {
            let right = t.column;
            let column = match L {
                OUTSIDE_THE_BLOCK => Column {
                    at: p.len - 4,
                    ..right
                },
                ONE_WORD => Column { n: 1, ..right },
                _ => Column {
                    kind: WordKindData::U8,
                    ..right
                },
            };
            LaidWrong(t, column)
        }))
    }

    fn list_columns(&self) -> Vec<Column> {
        vec![self.1]
    }

    fn give_token_word(&self, k: usize, own: OwnSteps, j: usize) -> i64 {
        self.0.give_token_word(k, own, j)
    }

    fn give_empty_word(&self, k: usize) -> i64 {
        self.0.give_empty_word(k)
    }
}

/// **A table of another word**: how many rows the token's request had before the record. It lies
/// where [`PagesToSee`] does.
pub struct RowsBefore(PagesToSee<Right>);

impl BlockTable for RowsBefore {
    fn find(p: &TablePlan<'_>) -> Result<Option<Self>, &'static str> {
        Ok(PagesToSee::<Right>::find(p)?.map(RowsBefore))
    }

    fn list_columns(&self) -> Vec<Column> {
        self.0.list_columns()
    }

    fn give_token_word(&self, _: usize, own: OwnSteps, _: usize) -> i64 {
        own.before as i64
    }

    fn give_empty_word(&self, _: usize) -> i64 {
        0
    }
}

/// **Opens a session with the table `T` and answers `asked` side by side**, all asked before
/// the first step. For each, its tokens and how it ended.
///
/// # Errors
/// What the start refuses.
///
/// # Panics
/// Where a request is refused at once, or has no end.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, when the session starts, and ends it"
)]
pub fn run<T: BlockTable + Send + Sync + 'static, const R: u8>(
    opens: Opens,
    asked: &[Ask],
) -> Result<Vec<(Vec<u32>, Option<EndWire>)>, Refused> {
    let knobs = knobs(&opens.settings);
    let mut session: Running<OneWithAttention, DeclaredWithTable<R>, T> =
        start::<_, DeclaredWithTable<R>, T>(
            OneWithAttention {
                attend: if R == AS_ROWS_BEFORE {
                    attend_behind
                } else {
                    attend
                },
            },
            opens.open,
            opens.settings,
        )?;
    let scheduler = BatchScheduler::new(opens.sizes, knobs, ROWS as u16);
    let mut scheduler = scheduler
        .and_then(|s| s.opened(&mut session))
        .unwrap_or_else(|e| panic!("the scheduler: {e}"));
    let queue = session.intake().expect("a session that runs");
    let answers: Vec<_> = asked.iter().map(|a| queue.ask(a.request())).collect();
    let (nobody_sleeps, mut live) = (Clients::default(), Vec::<ReqIdWire>::new());
    let mut new = session.admit_waiting().roots();
    live.extend(
        new.iter()
            .map(|root| session.request_of(*root).expect("the root's request")),
    );
    let mut clients: Vec<Client> = answers
        .into_iter()
        .map(|mut answer| {
            let stream = answer
                .take()
                .expect("an answer")
                .unwrap_or_else(|e| panic!("a request is refused: {e:?}"));
            Client::of(stream)
        })
        .collect();
    for _ in 0..8 * LONGEST * asked.len() as u64 {
        let (on, gone): (Vec<_>, Vec<_>) = live.into_iter().partition(|q| session.is_live(*q));
        live = on;
        let roots = std::mem::take(&mut new);
        scheduler
            .schedule(&mut session, &nobody_sleeps, roots, &gone)
            .unwrap_or_else(|e| panic!("a step: {e}"));
        clients.iter_mut().for_each(Client::read);
        if clients.iter().all(|c| c.end.is_some()) {
            break;
        }
    }
    session.shutdown(ServerEndReason::Stopped);
    assert!(session.close().is_ok(), "the device comes to rest");
    Ok(clients.into_iter().map(|c| (c.tokens, c.end)).collect())
}
