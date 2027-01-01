//! **The attention over a request's last rows, from the step's tables to a result for each row**:
//! which rows read together, the pages that they read, the softmax over them, and each row's result
//! back in its place.
//!
//! In a step of few rows each row reads for itself (`each_for_itself`). In a longer one the
//! host's tables lay the rows of a request into groups that read their pages together, and the rows
//! that are alone for their request beside them (`in_groups`).
//!
//! Beside its window a row may read entries of closed blocks: all of its request, or those that it
//! has taken. Rows alone fetch the pages of their entries a few rows at a time, and unpack what
//! each has taken; a group's rows read the unpacked entries together.
//!
//! The pool is the value behind the step's own store, so a row finds itself and the step's rows in
//! front of it there like all others.
#[cfg(verus_keep_ghost)]
use super::codes::in_runs;
use super::codes::{by_truths, taken, window_rows, Entries};
use super::groups::{self, Grouped, SeatLists};
use super::{attend, refuse, BlockPiece};
#[cfg(verus_keep_ghost)]
use super::{asked_sizes, pieces_at, sizes_of, types_fit};
use crate::builder::{numbers::is, ModuleBuilder};
use crate::emit::listed::listed as taken_places;
#[cfg(verus_keep_ghost)]
use crate::builder::{sliced_from, together};
use crate::emit::reads::{
    entries_in_reach, pages_in_reach, stand_at, whole_pages, PagesRead, Requests, Stand,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{Element, Order, Val};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    means,
    num::HloNum,
    ops::{index_at, volume},
    RunStart,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attention::*, block_answers::*, block_asks::*, block_attention::*, block_both::*,
    block_ends::laid_flat, block_entries::*, block_in_order::*, block_listed::*, block_taken::*,
    block_fours::*, places_of_truths::lists_the_taken, block_truths::*, entries_told::*,
    first_entries::*, block_groups::*, block_lines::*, block_of_pages::*, block_rounds::*,
    block_step::*, block_told::*, block_turns::*, kept_bytes::KeptSizes, last_pages::*,
    last_rows::*, rows::typed_as, rows_stand::*,
};
use crate::proofs::block_groups::{GroupSizes, SeatTables};
#[cfg(verus_keep_ghost)]
use answered::*;
#[cfg(verus_keep_ghost)]
use entered::*;
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

mod answered;
mod entered;
#[cfg(test)]
mod tests;

verus! {

/// How a pool has its rows.
#[derive(Clone, Copy, Debug)]
pub enum KeptForm {
    /// As the bits of bf16 numbers, `width` a position.
    Numbers(Val),
    /// All but the last numbers of a row as codes with a scale for each `group` of them, and a mark
    /// behind the scales; the last ones as the bits of bf16 numbers in a pool of their own.
    Coded {
        /// `position` bytes each: the codes first, the scales, the mark.
        coded: Val,
        /// How many bytes a position has there.
        position: u64,
        /// How many codes.
        codes: u64,
        /// How many codes share a scale.
        group: u64,
        /// The rest of each row.
        turned: Val,
    },
}

impl KeptForm {
    /// Entries of closed blocks have the form of kept rows of codes.
    pub(crate) open spec fn of_entries(of: Entries) -> KeptForm {
        KeptForm::Coded {
            coded: of.coded,
            position: of.wide,
            codes: of.codes,
            group: of.group,
            turned: of.turned,
        }
    }

    /// Entries of closed blocks as kept rows.
    pub(crate) fn entries(of: Entries) -> (r: KeptForm)
        ensures
            r == KeptForm::of_entries(of),
    {
        KeptForm::Coded {
            coded: of.coded,
            position: of.wide,
            codes: of.codes,
            group: of.group,
            turned: of.turned,
        }
    }

    /// The array that has a line for each position, or the first of the two.
    pub(crate) open spec fn first(self) -> Val {
        match self {
            KeptForm::Numbers(pool) => pool,
            KeptForm::Coded { coded, .. } => coded,
        }
    }

    /// So many pages it has.
    pub(crate) open spec fn pages(self, b: ModuleBuilder) -> int {
        b.type_of(self.first()).shape[0] as int
    }

    /// The kept rows, `width` numbers each, by what the arrays hold.
    pub(crate) open spec fn lines(self, b: ModuleBuilder, width: u64) -> KeptLines {
        match self {
            KeptForm::Numbers(pool) => lines_of_numbers(b.m(pool), width as int),
            KeptForm::Coded { coded, codes, group, turned, .. } => lines_of_codes(
                (b.m(coded), b.m(turned)),
                (width, codes, group),
            ),
        }
    }

    /// The module has the arrays; where there are two, they are of the same pages, and a position
    /// has as many bytes as a kept row has numbers.
    pub(crate) open spec fn there(self, b: ModuleBuilder, width: u64) -> bool {
        match self {
            KeptForm::Numbers(pool) => b.has(pool),
            KeptForm::Coded { coded, position, turned, .. } => {
                &&& b.has(coded) && b.has(turned) && position == width
                &&& b.type_of(turned).shape[0] == b.type_of(coded).shape[0]
            },
        }
    }
}

/// The entries of closed blocks that the rows read beside their windows.
#[derive(Clone, Copy, Debug)]
pub struct Far {
    /// The entries, in pages.
    pub entries: Entries,
    /// `[requests, pages]` in i32: the pages of each request's entries, in their order.
    pub lists: Val,
    /// Which of them a row reads.
    pub which: Which,
}

/// Which entries a row reads.
#[derive(Clone, Copy, Debug)]
pub enum Which {
    /// The first so many of its request, `[rows]` in i32.
    Closed(Val),
    /// Those whose bits are set: bit `i` of word `p`, `[rows, pages]` in u32, is of entry `i` of
    /// the request's page `p`. A row has at most `most` such.
    Taken {
        /// The words.
        words: Val,
        /// How many entries a row takes at the most.
        most: u64,
    },
}

/// What the rows of a step ask, and of what.
#[derive(Clone, Copy, Debug)]
pub struct BlockQuestion {
    /// `[rows, heads, width]` in bf16.
    pub query: Val,
    /// `[heads]` in f32.
    pub sink: Val,
    /// The kept rows, in pages of `page` positions.
    pub kept: KeptForm,
    /// So many positions a row reads, itself among them.
    pub window: u64,
    /// So many positions a page.
    pub page: u64,
    /// The entries, if the rows read any.
    pub far: Option<Far>,
}

/// What the host says of a step that the module need not have as values: its tables of groups, and
/// how many blocks are closed at each row, where the rows ask by their truths.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct HostWords {
    /// The groups, if it has any.
    pub seats: Option<(GroupSizes, SeatTables)>,
    /// `[rows]`.
    pub closed: HloMeaning,
}

impl Far {
    /// How many pages the pool of entries has.
    pub(crate) open spec fn pages(self, b: ModuleBuilder) -> int {
        b.type_of(self.entries.coded).shape[0] as int
    }

    /// How many pages a request's list has room for.
    pub(crate) open spec fn listed(self, b: ModuleBuilder) -> u64 {
        b.type_of(self.lists).shape[1]
    }

    /// The entries that are asked beside what `near` asks.
    pub(crate) open spec fn asked(
        self,
        b: ModuleBuilder,
        near: WindowAsked,
        closed: HloMeaning,
    ) -> BlocksAsked {
        let of = self.entries;
        BlocksAsked {
            near,
            entries: lines_of_codes((b.m(of.coded), b.m(of.turned)), (of.wide, of.codes, of.group)),
            far: entry_calls(
                (of.page as int, self.listed(b) as int, self.pages(b)),
                (
                    b.m(self.lists),
                    match self.which {
                        Which::Closed(v) => b.m(v),
                        Which::Taken { .. } => closed,
                    },
                ),
            ),
            taken: match self.which {
                Which::Closed(_) => None,
                Which::Taken { words, most } => Some(
                    Truths { words: b.m(words), many: self.listed(b) as int, most: most as nat },
                ),
            },
        }
    }

    /// What each row has taken, by the words.
    pub(crate) open spec fn truths(self, b: ModuleBuilder) -> Truths {
        Truths {
            words: b.m(self.which->Taken_words),
            many: self.listed(b) as int,
            most: self.which->most as nat,
        }
    }

    /// The module has the entries, their lists, and what each row reads of them.
    pub(crate) open spec fn there(
        self,
        b: ModuleBuilder,
        (rows, requests, width): (u64, u64, u64),
    ) -> bool {
        let of = self.entries;
        &&& KeptForm::of_entries(of).there(b, width) && of.wide == width && 0 < of.page
        &&& b.has(self.lists) && b.type_of(self.lists) == (Ty {
            element: Element::I32,
            shape: seq![requests, self.listed(b)],
        })
        &&& match self.which {
            Which::Closed(v) => b.has(v) && b.type_of(v) == line_of_i32(rows),
            Which::Taken { words, .. } => b.has(words) && of.page == 32 && b.type_of(words) == (Ty {
                element: Element::U32,
                shape: seq![rows, self.listed(b)],
            }),
        }
    }
}

impl BlockQuestion {
    /// The sizes of the step's tables.
    pub(crate) open spec fn sizes(self, b: ModuleBuilder, of: Requests) -> PagedSizes {
        let (q, lists) = (b.type_of(self.query).shape, b.type_of(of.lists).shape);
        let lines = self.kept.pages(b) * self.page;
        PagedSizes {
            rows: q[0] as int,
            heads: 1,
            dim: q[2] as int,
            pages: lines / self.page as int,
            page: self.page as int,
            requests: lists[0] as int,
            listed: lists[1] as int,
        }
    }

    /// **What is asked, by values**, where the host has laid the rows in groups by `seats`, if it
    /// has.
    pub(crate) open spec fn told(
        self,
        b: ModuleBuilder,
        of: Requests,
        seats: Option<(GroupSizes, SeatTables)>,
    ) -> WindowAsked {
        let q = b.type_of(self.query).shape;
        WindowAsked {
            heads: q[1] as int,
            width: q[2] as int,
            window: self.window as int,
            query: b.m(self.query),
            sink: b.m(self.sink),
            kept: self.kept.lines(b, q[2]),
            calls: calls_by(
                self.sizes(b, of),
                b.m(self.kept.first()),
                (b.m(of.lists), b.m(of.lens), b.m(of.starts)),
            ),
            seats,
        }
    }

    /// The same, and the entries beside it, if any are asked.
    pub(crate) open spec fn asks(
        self,
        b: ModuleBuilder,
        of: Requests,
        says: HostWords,
    ) -> StepAsks {
        let near = self.told(b, of, says.seats);
        match self.far {
            None => StepAsks::Window(near),
            Some(far) => StepAsks::Entries(far.asked(b, near, says.closed)),
        }
    }

    /// **The module has what is asked**: the queries, the sinks and the kept rows, the step's
    /// tables with where each of its rows stands, and the entries, if any are asked.
    pub(crate) open spec fn there(self, b: ModuleBuilder, of: Requests, all: Stand) -> bool {
        let (q, lists) = (b.type_of(self.query).shape, b.type_of(of.lists).shape);
        &&& b.wf() && self.kept.there(b, q[2])
        &&& self.far matches Some(far) ==> far.there(b, (q[0], lists[0], q[2]))
        &&& b.has(self.query) && b.type_of(self.query) == (Ty {
            element: Element::Bf16,
            shape: seq![q[0], q[1], q[2]],
        })
        &&& b.has(self.sink) && 0 < self.window && 0 < self.page && 0 < q[2]
        &&& b.has(of.lists) && b.type_of(of.lists) == (Ty {
            element: Element::I32,
            shape: seq![lists[0], lists[1]],
        })
        &&& b.has(of.lens) && b.type_of(of.lens) == line_of_i32(lists[0])
        &&& b.has(of.starts) && lists[0] < u64::MAX && b.type_of(of.starts) == line_of_i32(
            (lists[0] + 1) as u64,
        )
        &&& lists[1] * self.page <= i32::MAX && self.kept.pages(b) * self.page <= i32::MAX
        &&& b.has(all.request) && b.type_of(all.request) == line_of_i32(q[0])
        &&& b.has(all.own) && b.type_of(all.own) == line_of_i32(q[0])
        &&& rows_stand(
            (b.m(of.starts), b.m(of.lens)),
            (b.m(all.request), b.m(all.own)),
            (q[0] as int, lists[0] as int),
        )
    }

    /// What was asked stays what it was, after more calls.
    proof fn lemma_still_asked(
        self,
        (was, b): (ModuleBuilder, ModuleBuilder),
        of: Requests,
        all: Stand,
    )
        requires
            self.there(was, of, all) && b.grows(was),
        ensures
            self.there(b, of, all),
            forall|seats: Option<(GroupSizes, SeatTables)>| #[trigger]
                self.told(b, of, seats) == self.told(was, of, seats),
            forall|says: HostWords| #[trigger] self.asks(b, of, says) == self.asks(was, of, says),
    {
        broadcast use ModuleBuilder::lemma_keeps;

        assert forall|says: HostWords| #[trigger]
            self.asks(b, of, says) == self.asks(was, of, says) by {
            assert(self.told(b, of, says.seats) == self.told(was, of, says.seats));
        }
    }
}

/// Every row in a group of its own: `[rows, 1]`. The live ones count, those in front of the last
/// request's end.
fn each_alone(b: &mut ModuleBuilder, of: Requests, rows: u64) -> (r: Result<Grouped, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(of.starts) ==> (r matches Ok(at) ==> {
            let n = old(b).type_of(of.starts).shape[0];
            &&& at.there(*final(b)) && final(b).type_of(at.row) == laid_type(rows, 1)
            &&& 0 < n && rows <= i32::MAX && final(b).m(at.row) == means::iota(
                0,
                laid_type(rows, 1),
            )
            &&& final(b).m(at.counts) == live_rows(old(b).m(of.starts), (n - 1) as u64, rows)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let starts = slice_to_vec(b.shape(of.starts));
    if starts.len() != 1 || starts[0] == 0 || rows == 0 || rows > i32::MAX as u64 {
        return refuse("no table of the requests' rows, or no rows");
    }
    let laid = [rows, 1];
    let row = b.iota(Element::I32, &laid, 0)?;
    let end = b.slice(of.starts, 0, starts[0] - 1, starts[0])?;
    let end = b.broadcast(end, &laid, &[1])?;
    let counts = b.compare(Order::Lt, row, end)?;
    proof {
        if old(b).wf() && old(b).has(of.starts) {
            let n = old(b).type_of(of.starts).shape[0];
            assert(laid@ =~= laid_type(rows, 1).shape);
            assert(seq![n].update(0, (n - (n - 1)) as u64) =~= seq![1u64]);
            assert(old(b).type_of(of.starts).shape =~= seq![n]);
            assert(sliced_from(1, 0, (n - 1) as u64) =~= seq![(n - 1) as u64]);
            assert([1usize]@ =~= seq![1usize]);
        }
    }
    Ok(Grouped { row, counts })
}

/// The kept rows of whole pages, as numbers: `[M, pages * page, width]` in bf16, and the marks of
/// the places, if the kept rows have any.
pub(crate) fn kept_rows(
    b: &mut ModuleBuilder,
    kept: KeptForm,
    pages: Val,
    (page, width): (u64, u64),
) -> (r: Result<(Val, Option<Val>), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && kept.there(*old(b), width) ==> (r matches Ok((keys, marked)) ==> {
            let of = old(b).type_of(pages).shape;
            &&& old(b).has(pages) && of.len() == 2 && of[1] * page <= u64::MAX
            &&& final(b).has(keys) && final(b).type_of(keys) == (Ty {
                element: Element::Bf16,
                shape: seq![of[0], (of[1] * page) as u64, width],
            })
            &&& marked matches Some(v) ==> final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::Bool,
                shape: seq![of[0], (of[1] * page) as u64],
            })
            &&& gives_kept_rows(
                (old(b).m(pages), final(b).m(keys), value_of(*final(b), marked)),
                (kept.lines(*old(b), width), kept.pages(*old(b)) * page),
                (of[0], of[1], page, width),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let of = slice_to_vec(b.shape(pages));
    if !b.knows(pages) || of.len() != 2 || of[1].checked_mul(page).is_none() {
        return refuse("no pages for each group");
    }
    let ghost was = *b;
    match kept {
        KeptForm::Numbers(pool) => {
            let bits = whole_pages(b, pool, pages, (page, width))?;
            let ghost seen = b.m(bits);
            proof {
                if was.wf() {
                    b.lemma_typed_as(bits);
                    was.lemma_typed_as(pool);
                }
            }
            let keys = b.bits_as(bits, Element::Bf16)?;
            proof {
                if was.wf() {
                    let (array, lines) = (was.m(pool), kept.pages(was) * page);
                    assert(forall|w: RunStart|
                        (#[trigger] seen(w)).ty.element == array(w).ty.element) by {
                        reveal(typed_as);
                    }
                    assert forall|u: GroupsRead|
                        u.z.groups == of@[0] && u.z.pages == of@[1] && u.z.lists.page == page
                            && u.lines == lines && u.read == was.m(pages) && u.keys == b.m(keys)
                            && u.marked == value_of(*b, None) implies #[trigger] keys_of_pages(
                        u,
                        kept.lines(was, width),
                        width as int,
                    ) by {
                        assert(takes_pages(u.z, (array, width as int, lines), u.read, seen));
                        lemma_numbers_kept(u, (array, seen), width as int, b.type_of(keys));
                    }
                    reveal(gives_kept_rows);
                }
            }
            Ok((keys, None))
        },
        KeptForm::Coded { coded, position, codes, group, turned } => {
            if codes >= width {
                return refuse("codes for more numbers than a row has");
            }
            let bytes = whole_pages(b, coded, pages, (page, position))?;
            let bits = whole_pages(b, turned, pages, (page, width - codes))?;
            let ghost seen = (b.m(bytes), b.m(bits));
            let ghost mid = *b;
            let (keys, marked) = window_rows(b, bytes, bits, (codes, group))?;
            proof {
                if was.wf() && kept.there(was, width) {
                    let (pools, lines) = ((was.m(coded), was.m(turned)), kept.pages(was) * page);
                    let shape = mid.type_of(bytes).shape;
                    let z = KeptSizes {
                        many: shape[0],
                        places: shape[1],
                        wide: shape[2],
                        codes,
                        group,
                    };
                    assert forall|u: GroupsRead|
                        u.z.groups == of@[0] && u.z.pages == of@[1] && u.z.lists.page == page
                            && u.lines == lines && u.read == was.m(pages) && u.keys == b.m(keys)
                            && u.marked == value_of(
                            *b,
                            Some(marked),
                        ) implies #[trigger] keys_of_pages(
                        u,
                        kept.lines(was, width),
                        width as int,
                    ) by {
                        assert(takes_pages(u.z, (pools.0, z.wide as int, lines), u.read, seen.0));
                        assert(takes_pages(u.z, (pools.1, width - codes, lines), u.read, seen.1));
                        lemma_codes_kept(u, pools, seen, (z, b.m(marked)));
                    }
                    reveal(gives_kept_rows);
                }
            }
            Ok((keys, Some(marked)))
        },
    }
}

/// **The places of every read of these pages have the kept rows `of` the pool's `lines`**, by the
/// numbers and the marks that were made for them: `[groups, many]` pages of `page` positions, and
/// `width` numbers a row.
#[verifier::opaque]
pub(crate) open spec fn gives_kept_rows(
    (read, keys, marked): (HloMeaning, HloMeaning, Option<HloMeaning>),
    (of, lines): (KeptLines, int),
    (groups, many, page, width): (u64, u64, u64, u64),
) -> bool {
    forall|u: GroupsRead|
        u.z.groups == groups && u.z.pages == many && u.z.lists.page == page && u.lines == lines
            && u.read == read && u.keys == keys && u.marked == marked ==> #[trigger] keys_of_pages(
            u,
            of,
            width as int,
        )
}

/// One read of these pages.
proof fn lemma_read_is_kept(
    u: GroupsRead,
    (read, keys, marked): (HloMeaning, HloMeaning, Option<HloMeaning>),
    (of, lines): (KeptLines, int),
    (groups, many, page, width): (u64, u64, u64, u64),
)
    requires
        gives_kept_rows((read, keys, marked), (of, lines), (groups, many, page, width)),
        u.z.groups == groups && u.z.pages == many && u.z.lists.page == page,
        u.lines == lines,
        u.read == read && u.keys == keys,
        u.marked == marked,
    ensures
        keys_of_pages(u, of, width as int),
{
    reveal(gives_kept_rows);
}

/// The value, if there is one.
pub(crate) open spec fn value_of(b: ModuleBuilder, v: Option<Val>) -> Option<HloMeaning> {
    match v {
        None => None,
        Some(v) => Some(b.m(v)),
    }
}

/// Where the first row of each of the groups `at` stands, and where each of their rows does. The
/// rows of a group stand one behind the other in the step, and so in their request.
fn groups_stand(b: &mut ModuleBuilder, all: Stand, at: Grouped) -> (r: Result<
    (Stand, Stand),
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let rows = old(b).type_of(all.request).shape[0];
            &&& old(b).wf() && at.there(*old(b)) && old(b).has(all.request) && old(b).has(all.own)
            &&& old(b).type_of(all.request) == line_of_i32(rows) && old(b).type_of(all.own)
                == line_of_i32(rows)
        }) ==> (r matches Ok((first, own)) ==> {
            let (laid, line) = (
                old(b).type_of(at.row).shape,
                line_of_i32(old(b).type_of(at.row).shape[0]),
            );
            &&& stands_found(*final(b), (all, at), (first, own))
            &&& final(b).has(first.request) && final(b).type_of(first.request) == line
            &&& final(b).has(first.own) && final(b).type_of(first.own) == line
            &&& final(b).has(own.own) && final(b).type_of(own.own) == laid_type(laid[0], laid[1])
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let laid = slice_to_vec(b.shape(at.row));
    if laid.len() != 2 {
        return refuse("no rows in groups");
    }
    let first = b.slice(at.row, 1, 0, 1)?;
    let first = b.reshape(first, &[laid[0]])?;
    proof {
        if was.wf() && at.there(was) {
            assert(laid@.update(1, 1) =~= laid_type(laid@[0], 1).shape);
            assert(sliced_from(2, 1, 0) =~= seq![0u64, 0]);
            assert(seq![laid@[0]].len() == 1 && laid_type(laid@[0], 1).shape.len() == 2);
            assert([laid[0]]@ =~= seq![laid@[0]]);
            assert(b.m(first) == first_rows(was.m(at.row), laid@[0]));
        }
    }
    let first = stand_at(b, all, first)?;
    let own = stand_at(b, all, at.row)?;
    Ok((first, own))
}

/// The pages that the groups `at` read for their window, and the window's piece out of them. The
/// groups' first rows stand at `first` and all of their rows at `own`.
fn window_piece(
    b: &mut ModuleBuilder,
    of: Requests,
    (at, first, own): (Grouped, Stand, Stand),
    asked: BlockQuestion,
    width: u64,
) -> (r: Result<(PagesRead, BlockPiece), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let laid = old(b).type_of(at.row).shape;
            &&& old(b).wf() && at.there(*old(b)) && asked.kept.there(*old(b), width)
            &&& old(b).has(first.request) && old(b).has(first.own) && old(b).has(own.own)
            &&& old(b).type_of(own.own) == laid_type(laid[0], laid[1]) && old(b).has(of.lists)
        }) ==> (r matches Ok((reach, near)) ==> {
            &&& pages_found(*final(b), (of, asked, at), (first, own), reach)
            &&& window_kept((*old(b), *final(b)), asked, (reach, near), width)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let sizes = (asked.window, asked.page);
    let reach = pages_in_reach(b, of, first, (own.own, at.counts), sizes)?;
    let ghost found = *b;
    let (keys, marked) = kept_rows(b, asked.kept, reach.pages, (asked.page, width))?;
    proof {
        if old(b).wf() && asked.kept.there(*old(b), width) {
            assert(asked.kept.lines(found, width) == asked.kept.lines(*old(b), width));
            assert(asked.kept.pages(found) == asked.kept.pages(*old(b)));
        }
    }
    Ok((reach, BlockPiece { keys, sees: reach.sees, marked }))
}

/// The results of the rows that stand `at`, `[M * B, heads * width]`. `all` says where each row of
/// the step stands in its request.
///
/// `listed` has, for rows alone, the places of the entries that each has taken. The pages of taken
/// entries are fetched when what was made `before` is done.
fn by_pages(
    b: &mut ModuleBuilder,
    of: Requests,
    all: Stand,
    (at, listed, before): (Grouped, Option<Val>, Option<Val>),
    asked: BlockQuestion,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        asked.there(*old(b), of, all) && at.there(*old(b)) && rows_are_listed(
            *old(b),
            (asked.far, at),
            old(b).type_of(asked.query).shape[0],
            listed,
        ) ==> (r matches Ok(v) ==> rows_answered((*old(b), *final(b)), (of, asked, at), v)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let laid = slice_to_vec(b.shape(at.row));
    let width = slice_to_vec(b.shape(asked.query));
    if laid.len() != 2 || laid[1] == 0 || width.len() != 3 {
        return refuse("no rows in groups, or no query for each row and head");
    }
    let (first, own) = groups_stand(b, all, at)?;
    let ghost stood = *b;
    let (reach, near) = window_piece(b, of, (at, first, own), asked, width[2])?;
    let ghost read = *b;
    let query = b.take_rows(asked.query, at.row)?;
    let states = Ghost((was, stood, read));
    let found = (first, own, reach, near, query);
    match asked.far {
        None => over_the_window(b, (of, all, asked, at), found, states),
        Some(far) => over_both(b, (of, all, asked, at), (far, listed, before), found, states),
    }
}

/// What the steps of [`by_pages`] have made before its attention: where the groups' rows stand, the
/// pages, the window's piece and the queries.
type Found = (Stand, Stand, PagesRead, BlockPiece, Val);

/// The module at the start of [`by_pages`], behind the rows' places, and behind the window's pages.
type States = Ghost<(ModuleBuilder, ModuleBuilder, ModuleBuilder)>;

/// What [`by_pages`] has found, in the words of its proof.
pub(crate) open spec fn in_words(found: Found) -> PagesAttended {
    PagesAttended { first: found.0, own: found.1, reach: found.2, near: found.3, query: found.4 }
}

/// The steps in front of the attention have done what they promise. `b` is the module behind them.
pub(crate) open spec fn steps_done(
    (was, stood, read): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    b: ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    by: PagesAttended,
) -> bool {
    let (laid, q) = (was.type_of(at.row).shape, was.type_of(asked.query).shape);
    let to = Ty { element: Element::Bf16, shape: laid_type(laid[0], laid[1]).shape + q.skip(1) };
    &&& asked.there(was, of, all) && at.there(was) && 0 < laid[1]
    &&& stood.grows(was) && read.grows(stood) && b.grows(read)
    &&& stood.has(by.first.request) && stood.has(by.first.own) && stood.has(by.own.own)
    &&& stood.type_of(by.first.request) == line_of_i32(laid[0])
    &&& stands_found(stood, (all, at), (by.first, by.own))
    &&& pages_found(read, (of, asked, at), (by.first, by.own), by.reach)
    &&& window_kept((stood, read), asked, (by.reach, by.near), q[2])
    &&& b.has_as(by.query, to, means::take_rows(was.m(asked.query), was.m(at.row), to))
}

/// The attention over the window alone.
fn over_the_window(
    b: &mut ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    found: Found,
    states: States,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        asked.far is None && steps_done(states@, *old(b), (of, all, asked, at), in_words(found))
            ==> (r matches Ok(v) ==> rows_answered((states@.0, *final(b)), (of, asked, at), v)),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_through};

    let ghost (mid, was) = (*b, states@.0);
    let (near, query) = (found.3, found.4);
    let made = attend(b, query, asked.sink, &[near])?;
    proof {
        let (given, by) = ((of, all, asked, at), in_words(found));
        if asked.far is None && steps_done(states@, mid, given, by) {
            assert([near]@ =~= seq![near] && [near]@[0] == near);
            lemma_steps_hold(states@, mid, given, by);
            asked.lemma_still_asked((was, mid), of, all);
            assert forall|says: HostWords|
                places_answer(#[trigger] asked.asks(was, of, says), at.laid(was), b.m(made)) by {
                lemma_by_pages(mid, given, by, b.m(made), says.seats);
                assert(asked.asks(mid, of, says) == asked.asks(was, of, says));
            }
        }
    }
    Ok(made)
}

/// The attention over the window and the entries beside it. `listed` and `before` are as in
/// [`by_pages`].
fn over_both(
    b: &mut ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    (far, listed, before): (Far, Option<Val>, Option<Val>),
    found: Found,
    states: States,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        asked.far == Some(far) && steps_done(
            states@,
            *old(b),
            (of, all, asked, at),
            in_words(found),
        ) && rows_are_listed(
            states@.0,
            (asked.far, at),
            states@.0.type_of(asked.query).shape[0],
            listed,
        ) ==> (r matches Ok(v) ==> rows_answered((states@.0, *final(b)), (of, asked, at), v)),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_through};

    let ghost (taken_from, was) = (*b, states@.0);
    let (first, near, query) = (found.0, found.3, found.4);
    let more = entries_of(b, far, first.request, at, (listed, before))?;
    let ghost mid = *b;
    let made = attend(b, query, asked.sink, &[near, more])?;
    proof {
        let (given, by) = ((of, all, asked, at), in_words(found));
        let rows = was.type_of(asked.query).shape[0];
        if asked.far == Some(far) && steps_done(states@, taken_from, given, by) && rows_are_listed(
            was,
            (asked.far, at),
            rows,
            listed,
        ) {
            let pieces = [near, more]@;
            assert(pieces =~= seq![near, more] && pieces[0] == near && pieces[1] == more);
            asked.lemma_still_asked((was, taken_from), of, all);
            asked.lemma_still_asked((was, mid), of, all);
            assert(rows_are_listed(taken_from, (asked.far, at), rows, listed));
            assert(more.there(mid) && near.there(mid));
            lemma_steps_hold(states@, mid, given, by);
            assert forall|says: HostWords|
                places_answer(#[trigger] asked.asks(was, of, says), at.laid(was), b.m(made)) by {
                let a = far.asked(mid, asked.told(mid, of, says.seats), says.closed);
                assert(asked.asks(mid, of, says) == asked.asks(was, of, says));
                lemma_more_is_right((taken_from, mid), given, (by, more), says);
                lemma_by_both(mid, given, (by, more), b.m(made), a, says.seats);
            }
        }
    }
    Ok(made)
}

/// Where there are lists of the entries that the rows `at` have taken, each row stands alone and
/// has its own.
pub(crate) open spec fn rows_are_listed(
    b: ModuleBuilder,
    (far, at): (Option<Far>, Grouped),
    rows: u64,
    listed: Option<Val>,
) -> bool {
    listed matches Some(places) ==> {
        let (laid, of) = (b.type_of(at.row).shape, far->0);
        &&& far is Some && of.which is Taken && laid[1] == 1
        &&& b.has(places) && b.type_of(places) == (Ty {
            element: Element::I32,
            shape: seq![laid[0], of.which->most],
        })
        &&& places_list_rows(
            (b.m(at.row), b.m(places)),
            of.truths(b),
            (laid[0] as int, rows as int, of.which->most),
        )
    }
}

/// The entries that the rows `at` read, of the requests `request` `[M]`, one for each group.
fn entries_of(
    b: &mut ModuleBuilder,
    far: Far,
    request: Val,
    at: Grouped,
    (listed, before): (Option<Val>, Option<Val>),
) -> (r: Result<BlockPiece, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        forall|rows: u64, requests: u64| #[trigger]
            far.there(*old(b), (rows, requests, far.entries.wide)) && old(b).wf() && at.there(
                *old(b),
            ) && old(b).has(request) && old(b).type_of(request) == line_of_i32(
                old(b).type_of(at.row).shape[0],
            ) && rows_are_listed(*old(b), (Some(far), at), rows, listed) ==> (r matches Ok(p)
                ==> has_entries((*old(b), *final(b)), (far, at, request), (rows, requests), p)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let pages = slice_to_vec(b.shape(far.lists));
    let of = far.entries;
    if pages.len() != 2 || of.codes > of.wide {
        return refuse("no list of the pages of a request's entries");
    }
    match far.which {
        Which::Closed(closed) => {
            let closed = b.take_rows(closed, at.row)?;
            let lists = Requests { starts: closed, lens: closed, lists: far.lists };
            let all = (0, pages[1], of.page);
            let reach = entries_in_reach(b, lists, request, (closed, at.counts), all)?;
            let ghost found = *b;
            let form = KeptForm::entries(of);
            let (keys, marked) = kept_rows(b, form, reach.pages, (of.page, of.wide))?;
            let made = BlockPiece { keys, sees: reach.sees, marked };
            proof {
                assert forall|rows: u64, requests: u64| #[trigger]
                    far.there(was, (rows, requests, of.wide)) && was.wf() && at.there(was)
                        && was.has(request) && was.type_of(request) == line_of_i32(
                        was.type_of(at.row).shape[0],
                    ) implies has_entries(
                    (was, *b),
                    (far, at, request),
                    (rows, requests),
                    made,
                ) by {
                    lemma_closed_entries(
                        (was, found, *b),
                        (far, at, request),
                        (rows, requests),
                        (reach, made),
                    );
                }
            }
            Ok(made)
        },
        Which::Taken { words, .. } => {
            let own = b.take_rows(far.lists, request)?;
            let ghost given = b.m(own);
            let own = behind(b, own, before)?;
            let ghost waited = *b;
            match listed {
                Some(places) => {
                    let made = taken(b, of, own, (places, at.counts))?;
                    proof {
                        assert forall|rows: u64, requests: u64| #[trigger]
                            far.there(was, (rows, requests, of.wide)) && was.wf() && at.there(was)
                                && was.has(request) && was.type_of(request) == line_of_i32(
                                was.type_of(at.row).shape[0],
                            ) && rows_are_listed(
                                was,
                                (Some(far), at),
                                rows,
                                listed,
                            ) implies has_entries(
                            (was, *b),
                            (far, at, request),
                            (rows, requests),
                            made,
                        ) by {
                            assert(was.type_of(request).shape + was.type_of(far.lists).shape.skip(1)
                                =~= seq![was.type_of(at.row).shape[0], far.listed(was)]);
                            lemma_entries_listed(
                                (was, waited, *b),
                                (far, at, request),
                                (rows, requests),
                                (own, places, given),
                                made,
                            );
                        }
                    }
                    Ok(made)
                },
                None => {
                    let words = b.take_rows(words, at.row)?;
                    let ghost found = *b;
                    let made = by_truths(b, of, own, (words, at.counts))?;
                    proof {
                        assert forall|rows: u64, requests: u64| #[trigger]
                            far.there(was, (rows, requests, of.wide)) && was.wf() && at.there(was)
                                && was.has(request) && was.type_of(request) == line_of_i32(
                                was.type_of(at.row).shape[0],
                            ) implies has_entries(
                            (was, *b),
                            (far, at, request),
                            (rows, requests),
                            made,
                        ) by {
                            assert(was.type_of(request).shape + was.type_of(far.lists).shape.skip(1)
                                =~= seq![was.type_of(at.row).shape[0], far.listed(was)]);
                            lemma_entries_by_truths(
                                (was, found, *b),
                                (far, at, request),
                                (rows, requests),
                                (own, words, given),
                                made,
                            );
                        }
                    }
                    Ok(made)
                },
            }
        },
    }
}

/// So many rows alone are read at once where each brings the pages of its entries: these have to
/// fit the chip's fast memory together.
pub(crate) const AT_ONCE: u64 = 4;

/// The whole numbers `list`, as they are, **but there only when `done` is**: whatever is fetched by
/// them waits for what `done` was made of.
///
/// One number of `done` goes behind the list, both through one barrier, and the list is cut out
/// again. Without it a compiler fetches the pages of many rounds before the first of them is read,
/// and has them all in the memory at once.
fn after(b: &mut ModuleBuilder, list: Val, done: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).type_of(list).element is I32 ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(list);
            &&& old(b).has(list) && final(b).has(v) && final(b).type_of(v) == of
            &&& same_inside(final(b).m(v), old(b).m(list), of.shape)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    if !b.knows(list) {
        return refuse("no value of the module");
    }
    let (shape, whole) = (slice_to_vec(b.shape(list)), slice_to_vec(b.shape(done)));
    let count = match times(&shape) {
        Some(count) if count < u64::MAX => count,
        _ => return refuse("more rows than there are numbers"),
    };
    let all = match times(&whole) {
        Some(all) if all > 0 => all,
        _ => return refuse("nothing of the round before"),
    };
    let element = b.element(list);
    let numbers = b.reshape(done, &[all])?;
    let one = b.slice(numbers, 0, 0, 1)?;
    let word = is(b, one, Order::Lt, 0)?;
    let word = b.convert(word, element)?;
    let flat = b.reshape(list, &[count])?;
    let ghost (laid, ready) = (flat, *b);
    let both = b.concatenate(&[flat, word], 0)?;
    let ghost (joined, ready_all) = (both, *b);
    let both = b.barrier(both)?;
    let flat = b.slice(both, 0, 0, count)?;
    let made = b.reshape(flat, &shape)?;
    proof {
        if was.wf() && was.type_of(list).element is I32 {
            let (ty, line) = (was.type_of(list), seq![count]);
            assert([count]@ =~= line && sliced_from(1, 0, 0) =~= seq![0u64]);
            assert([laid, word]@.map_values(|p: Val| ready.m(p)) =~= seq![
                ready.m(laid),
                ready.m(word),
            ]);
            let tys = [laid, word]@.map_values(|p: Val| ready.type_of(p));
            assert(tys[0] == ready.type_of(laid) && ready.type_of(laid).shape == line);
            let all = ready_all.type_of(joined).shape;
            assert(all =~= seq![all[0]]);
            assert(all.update(0, (count - 0) as u64) =~= line);
            was.lemma_typed_as(list);
            lemma_after((was.m(list), ready.m(word)), ty.shape, (count, all[0]));
            assert(b.m(made) == waited((was.m(list), ready.m(word)), ty.shape, (count, all[0])));
        }
    }
    Ok(made)
}

/// [`after`] where something was made `before`.
fn behind(b: &mut ModuleBuilder, list: Val, before: Option<Val>) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).type_of(list).element is I32 ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(list);
            &&& old(b).has(list) && final(b).has(v) && final(b).type_of(v) == of
            &&& same_inside(final(b).m(v), old(b).m(list), of.shape)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    match before {
        Some(done) => after(b, list, done),
        None => {
            if !b.knows(list) {
                return refuse("no value of the module");
            }
            proof {
                reveal(same_inside);
            }
            Ok(list)
        },
    }
}

/// How many numbers an array of this shape has.
fn times(shape: &[u64]) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == volume(shape@),
{
    let mut all: u64 = 1;
    let mut k: usize = 0;
    proof {
        assert(shape@.take(0) =~= Seq::<u64>::empty());
    }
    while k < shape.len()
        invariant
            k <= shape@.len() && all == volume(shape@.take(k as int)),
        decreases shape.len() - k,
    {
        proof {
            let more = shape@.take(k + 1);
            assert(more.drop_last() =~= shape@.take(k as int) && more.last() == shape@[k as int]);
        }
        all =
        match all.checked_mul(shape[k]) {
            Some(all) => all,
            None => return None,
        };
        k += 1;
    }
    proof {
        assert(shape@.take(k as int) =~= shape@);
    }
    Some(all)
}

/// [`by_pages`] for the groups `at`, `[M, B]`, one behind the other: one group's scores are 84 MB
/// at the published sizes, those of six 503, and a chip has less than that to spare. **All of a
/// group waits for the one before**, not its pages alone: else the truths of all groups and what
/// each has from its window are there from the first one on.
fn groups_in_turn(
    b: &mut ModuleBuilder,
    of: Requests,
    all: Stand,
    at: Grouped,
    asked: BlockQuestion,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        asked.there(*old(b), of, all) && at.there(*old(b)) ==> (r matches Ok(v) ==> rows_answered(
            (*old(b), *final(b)),
            (of, asked, at),
            v,
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let laid = slice_to_vec(b.shape(at.row));
    if laid.len() != 2 || laid[0] == 0 {
        return refuse("no rows in groups");
    }
    let ghost given = asked.there(was, of, all) && at.there(was);
    let mut parts: Vec<Val> = Vec::new();
    let mut before: Option<Val> = None;
    let mut from: u64 = 0;
    while from < laid[0]
        invariant
            was == *old(b),
            was.wf() ==> b.grows(was),
            laid@.len() == 2 && from <= laid@[0] && parts@.len() == from,
            given == (asked.there(was, of, all) && at.there(was)),
            given ==> laid@ == was.type_of(at.row).shape,
            given ==> forall|k: int|
                0 <= k < from ==> part_answered(
                    (was, *b),
                    (of, asked, at),
                    #[trigger] parts@[k],
                    k,
                ),
        decreases laid@[0] - from,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let ghost start = *b;
        let row = b.slice(at.row, 0, from, from + 1)?;
        let one = Grouped {
            row: behind(b, row, before)?,
            counts: b.slice(at.counts, 0, from, from + 1)?,
        };
        let ghost (cut, done) = (*b, parts@);
        proof {
            if given {
                asked.lemma_still_asked((was, cut), of, all);
                lemma_cut_group((was, cut), at, (from, row), one, start);
            }
        }
        let made = by_pages(b, of, all, (one, None, None), asked)?;
        parts.push(made);
        proof {
            if given {
                lemma_part_answered((was, cut, *b), (of, all, asked, at), (from, one), made);
                assert forall|k: int| 0 <= k < from + 1 implies part_answered(
                    (was, *b),
                    (of, asked, at),
                    #[trigger] parts@[k],
                    k,
                ) by {
                    if k < from {
                        assert(parts@[k] == done[k]);
                        assert(part_answered((was, start), (of, asked, at), done[k], k));
                    }
                }
            }
        }
        before = Some(made);
        from += 1;
    }
    let ghost ready = *b;
    if parts.len() == 1 {
        proof {
            if given {
                assert(parts@.map_values(|p: Val| ready.m(p)) =~= seq![ready.m(parts@[0])]);
                lemma_one_part(ready.m(parts@[0]), laid@[1] as int);
                assert(part_answered((was, ready), (of, asked, at), parts@[0], 0));
                vstd::arithmetic::mul::lemma_mul_basics(laid@[1] as int);
                assert(laid@[0] == 1 && laid@[0] * laid@[1] == laid@[1]);
                lemma_all_answered((was, ready, ready), (of, asked, at), parts@, parts@[0]);
            }
        }
        return Ok(parts[0]);
    }
    let made = b.concatenate(&parts, 0)?;
    proof {
        if given {
            let tys = parts@.map_values(|p: Val| ready.type_of(p));
            let outs = parts@.map_values(|p: Val| ready.m(p));
            assert forall|k: int| 0 <= k < outs.len() implies typed_as(#[trigger] outs[k], tys[k])
                && tys[k].shape[0] == laid@[1] by {
                assert(part_answered((was, ready), (of, asked, at), parts@[k], k));
                ready.lemma_typed_as(parts@[k]);
            }
            assert forall|k: int| 0 <= k < tys.len() implies (#[trigger] tys[k]).shape[0]
                == laid@[1] by {
                assert(typed_as(outs[k], tys[k]));
            }
            lemma_rows_together(tys, laid@[1]);
            assert(tys[0].shape.update(0, together(tys, 0) as u64) =~= seq![
                (laid@[0] * laid@[1]) as u64,
                tys[0].shape[1],
            ]);
            lemma_parts_joined(outs, tys, laid@[1], b.type_of(made));
            assert(part_answered((was, ready), (of, asked, at), parts@[0], 0));
            lemma_all_answered((was, ready, *b), (of, asked, at), parts@, made);
        }
    }
    Ok(made)
}

/// **Group `k` has its answers**, its rows one behind the other: `[B, heads * width]`.
pub(crate) open spec fn part_answered(
    (was, b): (ModuleBuilder, ModuleBuilder),
    (of, asked, at): (Requests, BlockQuestion, Grouped),
    v: Val,
    k: int,
) -> bool {
    let (laid, q) = (was.type_of(at.row).shape, was.type_of(asked.query).shape);
    &&& b.has(v) && 0 < laid[1] && q[1] * q[2] <= u64::MAX && b.type_of(v) == (Ty {
        element: Element::Bf16,
        shape: seq![laid[1], (q[1] * q[2]) as u64],
    })
    &&& forall|says: HostWords|
        group_answers(#[trigger] asked.asks(was, of, says), at.laid(was), k, b.m(v))
}

/// The group that is cut out of all is laid by itself. `start` is the module before the two cuts.
proof fn lemma_cut_group(
    (was, b): (ModuleBuilder, ModuleBuilder),
    at: Grouped,
    (from, row): (u64, Val),
    one: Grouped,
    start: ModuleBuilder,
)
    requires
        at.there(was) && b.wf() && from < was.type_of(at.row).shape[0] <= u64::MAX,
        was.wf() && start.grows(was) && b.grows(start),
        ({
            let (ty, truths) = (was.type_of(at.row), was.type_of(at.counts));
            let (cut, kept) = (
                Ty { element: ty.element, shape: ty.shape.update(0, 1) },
                Ty { element: truths.element, shape: truths.shape.update(0, 1) },
            );
            let by = sliced_from(2, 0, from);
            &&& b.has(row) && b.m(row) == means::slice(by, was.m(at.row), cut)
            &&& b.has(one.row) && b.type_of(one.row) == cut && same_inside(
                b.m(one.row),
                b.m(row),
                cut.shape,
            )
            &&& b.has(one.counts) && b.type_of(one.counts) == kept && b.m(one.counts)
                == means::slice(by, was.m(at.counts), kept)
        }),
    ensures
        one.there(b) && b.type_of(one.row) == laid_type(1, was.type_of(at.row).shape[1]),
        is_group(at.laid(was), from as int, one.laid(b)),
{
    let many = was.type_of(at.row).shape[1];
    assert(was.type_of(at.row).shape.update(0, 1) =~= seq![1u64, many]);
    assert(sliced_from(2, 0, from) =~= seq![from, 0u64]);
    lemma_is_group(
        at.laid(was),
        (from, many),
        one.laid(b),
        (b.type_of(one.row), b.type_of(one.counts)),
    );
}

/// What [`by_pages`] gave the group by itself is the answer of the group.
proof fn lemma_part_answered(
    (was, cut, b): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    (from, one): (u64, Grouped),
    made: Val,
)
    requires
        asked.there(was, of, all) && cut.grows(was) && one.there(cut),
        cut.type_of(one.row) == laid_type(1, was.type_of(at.row).shape[1]),
        is_group(at.laid(was), from as int, one.laid(cut)),
        rows_answered((cut, b), (of, asked, one), made),
    ensures
        part_answered((was, b), (of, asked, at), made, from as int),
{
    asked.lemma_still_asked((was, cut), of, all);
    assert(cut.type_of(asked.query) == was.type_of(asked.query)) by {
        broadcast use ModuleBuilder::lemma_keeps;

    }
    let many = was.type_of(at.row).shape[1];
    assert((1 * many) as u64 == many);
    assert forall|says: HostWords|
        group_answers(
            #[trigger] asked.asks(was, of, says),
            at.laid(was),
            from as int,
            b.m(made),
        ) by {
        assert(asked.asks(cut, of, says) == asked.asks(was, of, says));
        lemma_group_answers(
            asked.asks(was, of, says),
            (at.laid(was), from as int, one.laid(cut)),
            b.m(made),
        );
    }
}

/// **Where each group has its answers, all rows have theirs.** `ready` is the module with the
/// parts.
proof fn lemma_all_answered(
    (was, ready, b): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (of, asked, at): (Requests, BlockQuestion, Grouped),
    parts: Seq<Val>,
    made: Val,
)
    requires
        at.there(was) && parts.len() == was.type_of(at.row).shape[0],
        0 < was.type_of(at.row).shape[1],
        forall|k: int|
            0 <= k < parts.len() ==> part_answered(
                (was, ready),
                (of, asked, at),
                #[trigger] parts[k],
                k,
            ),
        are_joined(
            parts.map_values(|p: Val| ready.m(p)),
            b.m(made),
            was.type_of(at.row).shape[1] as int,
        ),
        ({
            let (laid, q) = (was.type_of(at.row).shape, was.type_of(asked.query).shape);
            &&& b.has(made) && laid[0] * laid[1] <= u64::MAX && q[1] * q[2] <= u64::MAX
            &&& b.type_of(made) == (Ty {
                element: Element::Bf16,
                shape: seq![(laid[0] * laid[1]) as u64, (q[1] * q[2]) as u64],
            })
        }),
    ensures
        rows_answered((was, b), (of, asked, at), made),
{
    let outs = parts.map_values(|p: Val| ready.m(p));
    assert forall|says: HostWords|
        places_answer(#[trigger] asked.asks(was, of, says), at.laid(was), b.m(made)) by {
        let a = asked.asks(was, of, says);
        assert forall|k: int| 0 <= k < outs.len() implies group_answers(
            a,
            at.laid(was),
            k,
            #[trigger] outs[k],
        ) by {
            assert(part_answered((was, ready), (of, asked, at), parts[k], k));
        }
        lemma_groups_joined(a, at.laid(was), (outs, b.m(made)));
    }
}

/// [`by_pages`] for rows that each read for themselves, `at` `[M, 1]`, a few at a time: each round
/// waits for the one before, and the first for what was made `before`.
fn alone_by_pages(
    b: &mut ModuleBuilder,
    of: Requests,
    all: Stand,
    (at, before): (Grouped, Option<Val>),
    asked: BlockQuestion,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        asked.there(*old(b), of, all) && at.there(*old(b)) ==> (r matches Ok(v) ==> rows_answered(
            (*old(b), *final(b)),
            (of, asked, at),
            v,
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let (words, most) = match asked.far {
        Some(Far { which: Which::Taken { words, most }, .. }) => (words, most),
        _ => return by_pages(b, of, all, (at, None, before), asked),
    };
    let laid = slice_to_vec(b.shape(at.row));
    let held = slice_to_vec(b.shape(words));
    if laid.len() != 2 || laid[0] == 0 || laid[1] != 1 || held.len() != 2 || held[1] > 0x8000 {
        return refuse("no rows that are read alone, or no words of what each has taken");
    }
    let ghost given = asked.there(was, of, all) && at.there(was);
    let ghost rows = was.type_of(asked.query).shape[0];
    let ghost asked_words = words;
    let row = b.reshape(at.row, &[laid[0]])?;
    let ghost line = b.m(row);
    let words = b.take_rows(words, row)?;
    let ghost own_words = b.m(words);
    let places = taken_places(b, words, most)?;
    proof {
        if given {
            let many = (asked.far->0).listed(was);
            assert([laid[0]]@ =~= line_of_i32(laid@[0]).shape);
            assert(was.type_of(asked_words).shape.skip(1) =~= seq![many]);
            lemma_all_listed((was, *b), (of, all, asked, at), places, (line, own_words));
        }
    }
    let mut parts: Vec<Val> = Vec::new();
    let mut last = before;
    let mut from: u64 = 0;
    while from < laid[0]
        invariant
            was == *old(b),
            was.wf() ==> b.grows(was),
            laid@.len() == 2 && laid@[1] == 1 && from <= laid@[0] && 0 < laid@[0],
            given == (asked.there(was, of, all) && at.there(was)),
            given ==> laid@ == was.type_of(at.row).shape && rows == was.type_of(
                asked.query,
            ).shape[0] && b.has(places) && rows_are_listed(*b, (asked.far, at), rows, Some(places)),
            from == rounds_end(laid@[0] as int, parts@.len() as int),
            parts@.len() * AT_ONCE <= laid@[0] + 3,
            given ==> forall|k: int|
                0 <= k < parts@.len() ==> round_answered(
                    (was, *b),
                    (of, asked, at),
                    #[trigger] parts@[k],
                    k,
                ),
            given ==> together(parts@.map_values(|p: Val| b.type_of(p)), 0) == from,
        decreases laid@[0] - from,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let to = if laid[0] - from > AT_ONCE {
            from + AT_ONCE
        } else {
            laid[0]
        };
        let ghost start = *b;
        let some = Grouped {
            row: b.slice(at.row, 0, from, to)?,
            counts: b.slice(at.counts, 0, from, to)?,
        };
        let own = b.slice(places, 0, from, to)?;
        let ghost (cut, done) = (*b, parts@);
        proof {
            if given {
                asked.lemma_still_asked((was, cut), of, all);
                lemma_cut_round((was, start, cut), (asked, at), (from, to), (some, places, own));
            }
        }
        let made = by_pages(b, of, all, (some, Some(own), last), asked)?;
        parts.push(made);
        proof {
            if given {
                let k = done.len() as int;
                lemma_round_answered(
                    (was, cut, *b),
                    (of, all, asked, at),
                    (from, to, k),
                    some,
                    made,
                );
                let tys = done.map_values(|p: Val| start.type_of(p));
                assert(done.map_values(|p: Val| b.type_of(p)) =~= tys);
                assert(parts@.map_values(|p: Val| b.type_of(p)) =~= tys.push(b.type_of(made)));
                assert(tys.push(b.type_of(made)).drop_last() =~= tys);
                assert forall|i: int| 0 <= i < parts@.len() implies round_answered(
                    (was, *b),
                    (of, asked, at),
                    #[trigger] parts@[i],
                    i,
                ) by {
                    if i < k {
                        assert(parts@[i] == done[i]);
                        assert(round_answered((was, start), (of, asked, at), done[i], i));
                    }
                }
            }
        }
        last = Some(made);
        from = to;
    }
    let ghost ready = *b;
    if parts.len() == 1 {
        proof {
            if given {
                assert(round_answered((was, ready), (of, asked, at), parts@[0], 0));
                vstd::arithmetic::mul::lemma_mul_basics(laid@[0] as int);
                assert forall|says: HostWords|
                    places_answer(
                        #[trigger] asked.asks(was, of, says),
                        at.laid(was),
                        b.m(parts@[0]),
                    ) by {
                    lemma_one_round(asked.asks(was, of, says), at.laid(was), b.m(parts@[0]));
                }
            }
        }
        return Ok(parts[0]);
    }
    let made = b.concatenate(&parts, 0)?;
    proof {
        if given {
            lemma_rounds_answered((was, ready, *b), (of, asked, at), parts@, made);
        }
    }
    Ok(made)
}

/// So many rows have been read behind `k` rounds, of `all`.
pub(crate) open spec fn rounds_end(all: int, k: int) -> int {
    if k * AT_ONCE <= all {
        k * AT_ONCE
    } else {
        all
    }
}

/// **The rows of round `k` have their answers**, one behind the other.
pub(crate) open spec fn round_answered(
    (was, b): (ModuleBuilder, ModuleBuilder),
    (of, asked, at): (Requests, BlockQuestion, Grouped),
    v: Val,
    k: int,
) -> bool {
    let (laid, q) = (was.type_of(at.row).shape, was.type_of(asked.query).shape);
    let cut = (k * AT_ONCE, round_end(laid[0] as int, AT_ONCE as int, k));
    &&& b.has(v) && q[1] * q[2] <= u64::MAX && b.type_of(v) == (Ty {
        element: Element::Bf16,
        shape: seq![(cut.1 - cut.0) as u64, (q[1] * q[2]) as u64],
    })
    &&& 0 <= cut.0 <= cut.1 <= laid[0]
    &&& forall|says: HostWords|
        cut_answers(#[trigger] asked.asks(was, of, says), at.laid(was), cut, b.m(v))
}

/// The lists of all rows that read alone.
proof fn lemma_all_listed(
    (was, b): (ModuleBuilder, ModuleBuilder),
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    places: Val,
    (line, words): (HloMeaning, HloMeaning),
)
    requires
        asked.there(was, of, all) && at.there(was) && b.grows(was) && b.has(places),
        asked.far matches Some(far) && far.which is Taken,
        ({
            let (laid, far) = (was.type_of(at.row).shape, asked.far->0);
            let (n, many, most) = (laid[0], far.listed(was), far.which->most);
            let to = Ty { element: Element::U32, shape: line_of_i32(n).shape + seq![many] };
            &&& laid[1] == 1 && line == means::reshape(was.m(at.row), line_of_i32(n))
            &&& words == means::take_rows(was.m(far.which->Taken_words), line, to)
            &&& many * 32 <= u64::MAX && b.type_of(places) == (Ty {
                element: Element::I32,
                shape: seq![n, most],
            })
            &&& lists_the_taken((words, b.m(places)), (n, many, most))
        }),
    ensures
        rows_are_listed(b, (asked.far, at), was.type_of(asked.query).shape[0], Some(places)),
{
    broadcast use ModuleBuilder::lemma_keeps;

    let (laid, far) = (was.type_of(at.row).shape, asked.far->0);
    let (n, many, most) = (laid[0], far.listed(was), far.which->most);
    was.lemma_typed_as(at.row);
    was.lemma_typed_as(far.which->Taken_words);
    assert(line_of_i32(n).shape + seq![many] =~= seq![n, many]);
    lemma_places_list_rows(
        (was.m(at.row), b.m(places)),
        far.truths(was),
        (n, was.type_of(asked.query).shape[0], many, most),
    );
}

/// The rows of one round and their lists, cut out of all.
proof fn lemma_cut_round(
    (was, start, b): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (asked, at): (BlockQuestion, Grouped),
    (from, to): (u64, u64),
    (some, places, own): (Grouped, Val, Val),
)
    requires
        at.there(was) && was.wf() && start.grows(was) && b.grows(start) && from <= to,
        to <= was.type_of(at.row).shape[0] && was.has(asked.query),
        rows_are_listed(start, (asked.far, at), was.type_of(asked.query).shape[0], Some(places)),
        asked.far matches Some(far) && far.which is Taken && was.has(far.which->Taken_words)
            && was.has(far.lists),
        ({
            let (ty, truths, lists) = (
                was.type_of(at.row),
                was.type_of(at.counts),
                start.type_of(places),
            );
            let n = (to - from) as u64;
            let (cut, kept, part) = (
                Ty { element: ty.element, shape: ty.shape.update(0, n) },
                Ty { element: truths.element, shape: truths.shape.update(0, n) },
                Ty { element: lists.element, shape: lists.shape.update(0, n) },
            );
            let by = sliced_from(2, 0, from);
            &&& b.has(some.row) && b.type_of(some.row) == cut && b.m(some.row) == means::slice(
                by,
                was.m(at.row),
                cut,
            )
            &&& b.has(some.counts) && b.type_of(some.counts) == kept && b.m(some.counts)
                == means::slice(by, was.m(at.counts), kept)
            &&& b.has(own) && b.type_of(own) == part && b.m(own) == means::slice(
                by,
                start.m(places),
                part,
            )
        }),
    ensures
        some.there(b) && b.type_of(some.row) == laid_type((to - from) as u64, 1),
        rows_are_listed(b, (asked.far, some), was.type_of(asked.query).shape[0], Some(own)),
        is_cut(at.laid(was), (from as int, to as int), some.laid(b)),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_through};

    let (far, rows) = (asked.far->0, was.type_of(asked.query).shape[0]);
    let (n, most) = ((to - from) as u64, far.which->most);
    assert(was.type_of(at.row).shape.update(0, n) =~= seq![n, 1u64]);
    assert(start.type_of(places).shape.update(0, n) =~= seq![n, most]);
    assert(sliced_from(2, 0, from) =~= seq![from, 0u64]);
    lemma_is_cut(at.laid(was), (from, to), (b.type_of(some.row), b.type_of(some.counts)));
    lemma_cut_lists(
        (was.m(at.row), start.m(places)),
        far.truths(was),
        (was.type_of(at.row).shape[0] as int, rows as int, most),
        (from, to),
        (b.type_of(some.row), b.type_of(own)),
    );
    assert(far.truths(b) == far.truths(was) && far.truths(start) == far.truths(was));
}

/// What [`by_pages`] gave the rows of a round is the round's answer.
proof fn lemma_round_answered(
    (was, cut, b): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    (from, to, k): (u64, u64, int),
    some: Grouped,
    made: Val,
)
    requires
        asked.there(was, of, all) && cut.grows(was) && some.there(cut),
        cut.type_of(some.row) == laid_type((to - from) as u64, 1) && from <= to,
        from == k * AT_ONCE && to == round_end(
            was.type_of(at.row).shape[0] as int,
            AT_ONCE as int,
            k,
        ) && to <= was.type_of(at.row).shape[0],
        is_cut(at.laid(was), (from as int, to as int), some.laid(cut)),
        rows_answered((cut, b), (of, asked, some), made),
    ensures
        round_answered((was, b), (of, asked, at), made, k),
{
    asked.lemma_still_asked((was, cut), of, all);
    assert(cut.type_of(asked.query) == was.type_of(asked.query)) by {
        broadcast use ModuleBuilder::lemma_keeps;

    }
    vstd::arithmetic::mul::lemma_mul_basics(to - from);
    assert forall|says: HostWords|
        cut_answers(
            #[trigger] asked.asks(was, of, says),
            at.laid(was),
            (from as int, to as int),
            b.m(made),
        ) by {
        assert(asked.asks(cut, of, says) == asked.asks(was, of, says));
        lemma_cut_answers(
            asked.asks(was, of, says),
            (at.laid(was), (from as int, to as int), some.laid(cut)),
            b.m(made),
        );
    }
}

/// **The rounds' results one behind the other are all rows'.**
proof fn lemma_rounds_answered(
    (was, ready, b): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (of, asked, at): (Requests, BlockQuestion, Grouped),
    parts: Seq<Val>,
    made: Val,
)
    requires
        at.there(was) && ready.wf() && 0 < parts.len(),
        was.type_of(at.row).shape[1] == 1,
        was.type_of(at.row).shape[0] <= parts.len() * AT_ONCE,
        forall|k: int|
            0 <= k < parts.len() ==> round_answered(
                (was, ready),
                (of, asked, at),
                #[trigger] parts[k],
                k,
            ),
        together(parts.map_values(|p: Val| ready.type_of(p)), 0) == was.type_of(at.row).shape[0],
        ({
            let tys = parts.map_values(|p: Val| ready.type_of(p));
            let to = Ty {
                element: tys[0].element,
                shape: tys[0].shape.update(0, together(tys, 0) as u64),
            };
            b.has_as(made, to, means::concatenate(0, parts.map_values(|p: Val| ready.m(p)), to))
        }),
    ensures
        rows_answered((was, b), (of, asked, at), made),
{
    let tys = parts.map_values(|p: Val| ready.type_of(p));
    let outs = parts.map_values(|p: Val| ready.m(p));
    let (laid, q) = (was.type_of(at.row).shape, was.type_of(asked.query).shape);
    let l = at.laid(was);
    assert(round_answered((was, ready), (of, asked, at), parts[0], 0));
    assert(tys[0].shape.update(0, laid[0]) =~= seq![laid[0], (q[1] * q[2]) as u64]);
    vstd::arithmetic::mul::lemma_mul_basics(laid[0] as int);
    assert forall|says: HostWords|
        places_answer(#[trigger] asked.asks(was, of, says), at.laid(was), b.m(made)) by {
        let a = asked.asks(was, of, says);
        assert forall|k: int| 0 <= k < outs.len() implies ({
            let cut = (k * (AT_ONCE as int), round_end(l.groups, AT_ONCE as int, k));
            &&& typed_as(#[trigger] outs[k], tys[k]) && cut_answers(a, l, cut, outs[k])
            &&& tys[k].shape[0] == (cut.1 - cut.0) * l.many
        }) by {
            assert(round_answered((was, ready), (of, asked, at), parts[k], k));
            ready.lemma_typed_as(parts[k]);
            let cut = (k * (AT_ONCE as int), round_end(l.groups, AT_ONCE as int, k));
            vstd::arithmetic::mul::lemma_mul_basics(cut.1 - cut.0);
        }
        lemma_rounds_joined(a, (l, AT_ONCE as int), (outs, tys), b.type_of(made));
    }
}

/// Each row reads its pages for itself: the results of the step's rows, `[rows, heads * width]`. Of
/// a dead row's nothing is said.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn each_for_itself(
    b: &mut ModuleBuilder,
    of: Requests,
    all: Stand,
    asked: BlockQuestion,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        asked.there(*old(b), of, all) ==> (r matches Ok(v) ==> {
            let q = old(b).type_of(asked.query).shape;
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::Bf16,
                shape: seq![q[0], (q[1] * q[2]) as u64],
            })
            &&& forall|says: HostWords|
                says.seats is None ==> gives_each_row(
                    #[trigger] asked.asks(*old(b), of, says),
                    final(b).m(v),
                )
            &&& asked.far is None ==> attends_window(asked.told(*old(b), of, None), final(b).m(v))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let query = slice_to_vec(b.shape(asked.query));
    if query.len() != 3 {
        return refuse("no query for each row and head");
    }
    let ghost was = *b;
    let at = each_alone(b, of, query[0])?;
    let ghost laid = *b;
    let made = alone_by_pages(b, of, all, (at, None), asked)?;
    proof {
        if asked.there(was, of, all) {
            asked.lemma_still_asked((was, laid), of, all);
            let l = at.laid(laid);
            lemma_step_alone(was, (of, all, asked), l);
            assert((query@[0] * 1) as u64 == query@[0]);
            assert forall|says: HostWords| says.seats is None implies gives_each_row(
                #[trigger] asked.asks(was, of, says),
                b.m(made),
            ) by {
                let a = asked.asks(was, of, says);
                assert(a == asked.asks(laid, of, says));
                assert(a.near() == asked.told(was, of, None));
                lemma_each_attends(a, l, b.m(made));
            }
            if asked.far is None {
                let says = HostWords { seats: None, closed: was.m(asked.query) };
                assert(asked.asks(was, of, says) == StepAsks::Window(asked.told(was, of, None)));
                lemma_gives_windows(asked.told(was, of, None), b.m(made));
            }
        }
    }
    Ok(made)
}

/// The rows of a step that each read for themselves are laid so.
proof fn lemma_step_alone(
    b: ModuleBuilder,
    (of, all, asked): (Requests, Stand, BlockQuestion),
    l: RowsLaid,
)
    requires
        asked.there(b, of, all),
        ({
            let (rows, requests) = (b.type_of(asked.query).shape[0], b.type_of(of.lists).shape[0]);
            let row = means::iota(0, laid_type(rows, 1));
            l == rows_laid((row, live_rows(b.m(of.starts), requests, rows)), rows, 1)
        }),
        b.type_of(asked.query).shape[0] <= i32::MAX,
    ensures
        forall|at: (RunStart, int), live: int| #[trigger]
            asked.told(b, of, None).tables_hold(at, live) ==> stands_alone(l, at, live),
{
    let (a, t) = (asked.told(b, of, None), b.type_of(of.lists).shape);
    b.lemma_typed_as(of.starts);
    assert forall|at: (RunStart, int), live: int| #[trigger]
        a.tables_hold(at, live) implies stands_alone(l, at, live) by {
        let x = (a.calls)(at.0, at.1);
        assert(x.xs[4].ty == line_of_i32((t[0] + 1) as u64)) by {
            reveal(typed_as);
        }
        lemma_live_rows(x, b.m(of.starts), (t[0], b.type_of(asked.query).shape[0]), (at, live));
    }
}

/// The same by the host's tables, with `many` rows a group.
///
/// # Errors
/// Shapes that do not fit.
pub(crate) fn in_groups(
    b: &mut ModuleBuilder,
    of: Requests,
    all: Stand,
    (tables, many): (SeatLists, u64),
    asked: BlockQuestion,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        asked.there(*old(b), of, all) && tables.there(*old(b), old(b).type_of(asked.query).shape[0])
            ==> (r matches Ok(v) ==> {
            let q = old(b).type_of(asked.query).shape;
            let seats = (tables.sizes(*old(b), (q[0], many)), tables.of(*old(b)));
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::Bf16,
                shape: seq![q[0], (q[1] * q[2]) as u64],
            })
            &&& forall|says: HostWords|
                says.seats == Some(seats) ==> gives_each_row(
                    #[trigger] asked.asks(*old(b), of, says),
                    final(b).m(v),
                )
            &&& asked.far is None ==> attends_window(
                asked.told(*old(b), of, Some(seats)),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let query = slice_to_vec(b.shape(asked.query));
    if query.len() != 3 {
        return refuse("no query for each row and head");
    }
    let ghost was = *b;
    let together = groups::in_groups(b, tables, query[0], many)?;
    let ghost grouped = *b;
    let of_groups = groups_in_turn(b, of, all, together, asked)?;
    let ghost between = *b;
    let alone = groups::alone(b, tables, query[0])?;
    let ghost parted = *b;
    let of_singles = alone_by_pages(b, of, all, (alone, Some(of_groups)), asked)?;
    let ghost ready = *b;
    let made = groups::back(b, tables, of_groups, of_singles, many)?;
    proof {
        if asked.there(was, of, all) && tables.there(was, query@[0]) {
            asked.lemma_still_asked((was, grouped), of, all);
            asked.lemma_still_asked((was, parted), of, all);
            let (z, x) = (tables.sizes(was, (query@[0], many)), tables.of(was));
            tables.lemma_still_there((was, between), (query@[0], many));
            tables.lemma_still_there((was, ready), (query@[0], many));
            let groups = (b.m(together.row), b.m(together.counts));
            let singles = (b.m(alone.row), b.m(alone.counts));
            let results = (b.m(of_groups), b.m(of_singles));
            assert(together.laid(grouped) == rows_laid(groups, z.groups, z.many));
            assert(alone.laid(parted) == rows_laid(singles, z.singles, 1));
            assert forall|says: HostWords| says.seats == Some((z, x)) implies gives_each_row(
                #[trigger] asked.asks(was, of, says),
                b.m(made),
            ) by {
                let a = asked.asks(was, of, says);
                assert(a == asked.asks(grouped, of, says) && a == asked.asks(parted, of, says));
                lemma_groups_attend(a, (z, x), (groups, singles), (results, b.m(made)));
            }
            if asked.far is None {
                let says = HostWords { seats: Some((z, x)), closed: was.m(asked.query) };
                let near = asked.told(was, of, Some((z, x)));
                assert(asked.asks(was, of, says) == StepAsks::Window(near));
                lemma_gives_windows(near, b.m(made));
            }
            let wide = ready.type_of(of_groups).shape;
            assert(wide.update(0, query@[0]) =~= seq![query@[0], wide[1]]);
        }
    }
    Ok(made)
}

} // verus!
