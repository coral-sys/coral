//! **A read of rows that an earlier part has stored** ([`goes_on`]): when a port of `k` may become
//! the rows from before the step ([`before`]) and, behind them, values that `a` computes for the
//! step's own rows (the core's `Operand::Extended`).
//!
//! `a` stores the row of each item at the place `slots[t]` of a pool of pages. `k` reads the
//! positions of an item's request up to its own through the request's page table. With `T[r]` the
//! first item of request `r` and `len[r]` its length after the step, `len[r] - T[r + 1] + T[r]`
//! positions are from before the step, and the others are those of the items from `T[r]` on.
//!
//! An item may see only the last positions, and its request may have given back the pages that
//! nobody sees any more. Then the read names more words ([`Slid`]): `low[t]`, the first position
//! that item `t` sees, and `first[r]`, how many pages request `r` has given back. Each term here
//! has them where the read does (`and_low`, `and_gone`). The read of the whole text is the case
//! without them, and has no statement of its own.
//!
//! A pool may have one row for each block of `k` positions ([`Blocks`]). The row is made and stored
//! by the item that ends the block, and a member of the read is a block that is closed. **Slots,
//! page tables and lengths go on counting positions**, and a page has `PAGE = k * each` of them on
//! `each` rows. So all facts of the store stand as they are, and the pool row of a slot is its
//! quotient by `k`.
//!
//! How many members are from before the step is a sum of the words where each position has a row
//! and no window can begin behind the step. In every other case it is a word of the host
//! (`Rows::had`), and the facts say of it both that it is no fewer and that it is no more.
//!
//! This is a check of forms: each term stands word for word as the contracts have it. What the
//! forms say of bytes is `lemma_goes_on` (`goes_on_true`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::{Linear, Word}; // the fields of a ghost struct, also in a plain build
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Terms
/// The number `c`.
pub(super) open spec fn number(c: int) -> Affine {
    Affine {
        linear: Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// `a + k * x`.
pub(super) open spec fn and_var(a: Affine, k: int, x: Var) -> Affine {
    Affine { linear: Linear { terms: a.linear.terms.push((k, x)), ..a.linear }, ..a }
}

/// `a + k * coordinate d`.
pub(super) open spec fn and_dim(a: Affine, k: int, d: nat) -> Affine {
    and_var(a, k, Var::Dim(DimId(d)))
}

/// `a + k * w`.
pub(super) open spec fn and_word(a: Affine, k: int, w: Word) -> Affine {
    Affine { words: a.words.push((k, w)), ..a }
}

/// Entry `coordinate d + more` of the table of which `w` is the entry of a coordinate. A table may
/// begin anywhere in its buffer: at the constant of the index of `w`.
pub(super) open spec fn entry_of(w: Word, d: nat, more: int) -> Word {
    Word { index: and_dim(number(w.index.constant + more), 1, d).linear, ..w }
}

/// Entry `row * coordinate r + coordinate p` of the page table that `w` is an entry of.
pub(super) open spec fn page_of(w: Word, row: int, r: nat, p: nat) -> Word {
    Word { index: and_dim(and_dim(number(w.index.constant), row, r), 1, p).linear, ..w }
}

/// A fact that holds at each point of a box.
pub(super) open spec fn all_hold(
    bounds: Seq<Linear>,
    guards: Seq<Affine>,
    conclusion: Affine,
) -> MemAssert {
    MemAssert::AllHold { rank: bounds.len(), bounds, guards, conclusion }
}

// ---------------------------------------------------------------- The tables and the sizes
/// What a read through a window names beside the tables of every read by positions.
pub(super) ghost struct Slid {
    /// A word of the table of the first position that each item reads.
    pub(super) low: Word,
    /// A word of the table of how many pages each request has given back.
    pub(super) first: Word,
    /// A word of the table of how many positions each request has on the pages that it lists.
    pub(super) listed: Word,
    /// The most positions that an item reads.
    pub(super) window: int,
}

/// What a read names of a pool that has one row for each block of positions.
pub(super) ghost struct Blocks {
    /// The positions of a block, two or more.
    pub(super) every: int,
    /// A word of the table of how many blocks are closed at the position of each item, its own
    /// block among them where it ends one.
    pub(super) closed: Word,
}

/// What a read by positions names: words of its tables, and the sizes of its pool.
pub(super) ghost struct Rows {
    /// A word of the table of first items, `T`.
    pub(super) first: Word,
    /// A word of the table of lengths, `len`.
    pub(super) len: Word,
    /// A word of the page table.
    pub(super) table: Word,
    /// The bound of an item.
    pub(super) items: Linear,
    /// The bound of a request.
    pub(super) requests: Linear,
    /// The numbers of a member.
    pub(super) wide: Linear,
    /// The positions of a page.
    pub(super) page: int,
    /// The rows of a page: one for each of its positions, or for each block of them.
    pub(super) each: int,
    /// The entries of the page table a request.
    pub(super) row: int,
    /// The bytes of a page.
    pub(super) page_bytes: int,
    /// The bytes from one row of a page to the next.
    pub(super) row_bytes: int,
    /// The byte of a page at which the member of its first row begins.
    pub(super) at: int,
    /// The bytes from one number of a member to the next.
    pub(super) step: int,
    /// What the read names beside these, where an item does not see the whole text.
    pub(super) slid: Option<Slid>,
    /// What it names beside these, where a row stands for a block of positions.
    pub(super) blocks: Option<Blocks>,
    /// A word of the table of how many members are from before the step: for each item behind a
    /// window, for each request in blocks. `None`: as many as the sum of the words says.
    pub(super) had: Option<Word>,
}

/// The first of `all` of which `is` holds.
pub(super) open spec fn first_that(all: Seq<MemAssert>, is: spec_fn(MemAssert) -> bool) -> Option<
    MemAssert,
>
    decreases all.len(),
{
    if all.len() == 0 {
        None
    } else if is(all[0]) {
        Some(all[0])
    } else {
        first_that(all.drop_first(), is)
    }
}

/// The word of number `i` in the conclusion of `f`, and its factor.
pub(super) open spec fn word_in(f: MemAssert, i: int) -> (int, Word) {
    f->AllHold_conclusion.words[i]
}

/// `f` is the fact that `x`'s count from before the step is no fewer than that, whatever word it
/// is.
pub(super) open spec fn says_no_fewer(x: Rows) -> spec_fn(MemAssert) -> bool {
    |f: MemAssert| f == no_fewer(x, word_in(f, 0).1)
}

/// What port `q` names that reads blocks, if `f` is the fact about its count of closed blocks.
pub(super) open spec fn named_by_fact(q: Port, f: MemAssert) -> Rows {
    let closed = q.members.words[0].1;
    named_in(q, word_in(f, 0).1, Some(Blocks { every: -word_in(f, 2).0, closed }))
}

/// `f` is that fact.
pub(super) open spec fn says_closed(q: Port) -> spec_fn(MemAssert) -> bool {
    |f: MemAssert| f == closed_no_more(named_by_fact(q, f))
}

/// What port `q` of `k` names, if it has the form that [`reads_rows`] asks for. A read by blocks
/// says neither how long a block is nor how long its request is: these come from the fact of `k`
/// about its count of closed blocks. The count from before the step is in no port: behind a window
/// and in blocks it is the first word of which a fact of `k` says that it is no fewer.
pub(super) open spec fn rows_of(k: KernelContract, q: Port) -> Rows {
    rows_in(k.events[0].int_pre, q)
}

/// [`rows_of`], by the facts `all` that the part asks for.
#[verifier::opaque]
pub(super) open spec fn rows_in(all: Seq<MemAssert>, q: Port) -> Rows {
    let x = if q.members.words.len() == 1 {
        match first_that(all, says_closed(q)) {
            Some(f) => named_by_fact(q, f),
            None => named_in(q, q.members.words[0].1, None),
        }
    } else {
        named_in(q, q.members.words[0].1, None)
    };
    let had = if x.slid is None && x.blocks is None {
        None
    } else {
        first_that(all, says_no_fewer(x))
    };
    Rows {
        had: match had {
            Some(f) => Some(word_in(f, 0).1),
            None => None,
        },
        ..x
    }
}

/// What `q` names in its own terms, with the table of lengths and the blocks.
pub(super) open spec fn named_in(q: Port, len: Word, blocks: Option<Blocks>) -> Rows {
    let c = q.view.cells[0].offset;
    Rows {
        first: q.pin.get()->Some_0.guards[0].words[0].1,
        len,
        table: c.words[0].1,
        items: q.view.bounds[0],
        requests: q.view.bounds[3],
        wide: q.view.bounds[2],
        page: q.view.bounds[5].constant * match blocks {
            Some(b) => b.every,
            None => 1,
        },
        each: q.view.bounds[5].constant,
        row: q.view.bounds[4].constant,
        page_bytes: c.words[0].0,
        row_bytes: c.linear.terms[0].0,
        at: c.linear.constant,
        step: c.linear.terms[1].0,
        slid: slid_of(q),
        blocks,
        had: None,
    }
}

/// The positions that a member stands for: 1, or those of a block.
pub(super) open spec fn every(x: Rows) -> int {
    match x.blocks {
        Some(b) => b.every,
        None => 1,
    }
}

/// The words of a window: the count has one more, for `low[t]`.
#[verifier::opaque]
pub(super) open spec fn slid_of(q: Port) -> Option<Slid> {
    if q.members.words.len() == 3 {
        Some(
            Slid {
                low: q.members.words[2].1,
                first: q.view.guards[3].words[1].1,
                listed: q.view.guards[5].words[0].1,
                window: q.view.bounds[1].constant,
            },
        )
    } else {
        None
    }
}

/// `a + k * low[t]`, for item `t` as coordinate 0; `a` where each item sees the whole text.
pub(super) open spec fn and_low(a: Affine, x: Rows, k: int) -> Affine {
    match x.slid {
        Some(s) => and_word(a, k, entry_of(s.low, 0, 0)),
        None => a,
    }
}

/// `a + k * first[r]`; `a` where each item sees the whole text.
pub(super) open spec fn and_gone(a: Affine, x: Rows, k: int, r: nat) -> Affine {
    match x.slid {
        Some(s) => and_word(a, k, entry_of(s.first, r, 0)),
        None => a,
    }
}

/// The bound of a member of the read: the rows on the pages that the table lists for a request, or
/// the window.
pub(super) open spec fn most_read(x: Rows) -> int {
    match x.slid {
        Some(s) => s.window,
        None => x.each * x.row,
    }
}

/// `listed[r] - 1 - (PAGE * p + i)`, a guard of the read through a window alone: the position is
/// one of those that the request lists.
pub(super) open spec fn on_list(x: Rows) -> Seq<Affine> {
    match x.slid {
        Some(s) => seq![
            and_word(and_dim(and_dim(number(-1), -x.page, 4), -1, 5), 1, entry_of(s.listed, 3, 0)),
        ],
        None => Seq::empty(),
    }
}

/// `t - T[r]`, for item `t` and request `r`.
pub(super) open spec fn from_first(x: Rows, t: nat, r: nat) -> Affine {
    and_word(and_dim(number(0), 1, t), -1, entry_of(x.first, r, 0))
}

/// `T[r + 1] - 1 - t`.
pub(super) open spec fn to_last(x: Rows, t: nat, r: nat) -> Affine {
    and_dim(and_word(number(-1), 1, entry_of(x.first, r, 1)), -1, t)
}

/// `a + len[r] - T[r + 1]`.
pub(super) open spec fn and_behind(a: Affine, x: Rows, r: nat) -> Affine {
    and_word(and_word(a, 1, entry_of(x.len, r, 0)), -1, entry_of(x.first, r, 1))
}

/// `a + len[r] - T[r + 1] + T[r]`: with `a` 0, the positions of request `r` before the step.
pub(super) open spec fn and_before(a: Affine, x: Rows, r: nat) -> Affine {
    and_word(and_behind(a, x, r), 1, entry_of(x.first, r, 0))
}

/// `slots[t]`.
pub(super) open spec fn slot_at(slots: Word) -> Affine {
    and_word(number(0), 1, entry_of(slots, 0, 0))
}

// ---------------------------------------------------------------- The port
/// How many members the read has: the positions of the item's request from the first that it sees
/// up to its own, or the blocks that are closed there.
pub(super) open spec fn members_of(x: Rows) -> Affine {
    match x.blocks {
        Some(b) => and_word(number(0), 1, entry_of(b.closed, 0, 0)),
        None => and_low(and_behind(and_dim(number(1), 1, 0), x, 3), x, -1),
    }
}

/// The guard that ends the members there: that number less member `j` and one.
pub(super) open spec fn up_to_own(x: Rows) -> Affine {
    match x.blocks {
        Some(b) => and_word(and_dim(number(-1), -1, 1), 1, entry_of(b.closed, 0, 0)),
        None => and_low(and_behind(and_dim(and_dim(number(0), 1, 0), -1, 1), x, 3), x, -1),
    }
}

/// **Port `q` reads the positions of its item's request, up to the item's own**, by the forms
/// of its tables. Its coordinates are the item, the member, the number, the request, and the
/// member's page in the table and row in it. Member `j` is position `j`, or `low[t] + j`, or the
/// block that ends with position `k * j + k - 1`.
pub(super) open spec fn reads_rows(q: Port, x: Rows) -> bool {
    let own = seq![from_first(x, 0, 3), to_last(x, 0, 3)];
    &&& q.zero.len() == 0 && q.mirror is None
    &&& q.pin.get() == Some(Pin { guards: own, count: x.requests })
    &&& q.members == members_of(x)
    &&& q.view.rank == 6
    &&& q.view.bounds == seq![
        x.items,
        number(most_read(x)).linear,
        x.wide,
        x.requests,
        number(x.row).linear,
        number(x.each).linear,
    ]
    &&& q.view.guards == own + seq![
        up_to_own(x),
        and_gone(
            and_low(and_dim(and_dim(and_dim(number(0), 1, 1), -x.each, 4), -1, 5), x, 1),
            x,
            -x.page,
            3,
        ),
        and_gone(
            and_low(and_dim(and_dim(and_dim(number(0), -1, 1), x.each, 4), 1, 5), x, -1),
            x,
            x.page,
            3,
        ),
    ] + on_list(x)
    &&& q.view.cells.len() == 1
    &&& q.view.cells[0].offset == and_word(
        and_dim(and_dim(number(x.at), x.row_bytes, 5), x.step, 2),
        x.page_bytes,
        page_of(x.table, x.row, 3, 4),
    )
}

/// How many of the members are from before the step: the word of the host, or the sum, the
/// positions of the request then, from the first that the item sees.
pub(super) open spec fn had_of(x: Rows) -> Affine {
    match x.had {
        Some(w) => and_word(
            number(0),
            1,
            entry_of(
                w,
                if x.blocks is Some {
                    3
                } else {
                    0
                },
                0,
            ),
        ),
        None => and_low(and_before(number(0), x, 3), x, -1),
    }
}

/// The guard that ends them, `old - low[t] - k * j - k`: the positions of member `j` were all there
/// before the step. It is a sum in every case.
pub(super) open spec fn all_there_before(x: Rows) -> Affine {
    and_low(and_before(and_dim(number(-every(x)), -every(x), 1), x, 3), x, -1)
}

/// **The port `q` of `k` with the members from before the step alone.** Its count and the guard
/// that ends the members are the only things that change.
pub(super) open spec fn before(k: KernelContract, q: Port) -> Port {
    cut(q, rows_of(k, q))
}

/// [`before`], for a port that names `x`.
pub(super) open spec fn cut(q: Port, x: Rows) -> Port {
    Port {
        members: had_of(x),
        view: View { guards: q.view.guards.update(2, all_there_before(x)), ..q.view },
        ..q
    }
}

/// **The items whose values stand behind the port's members** (the core's `OwnItems`): one after
/// the other up to the reader; or, of a request's items, those that end a block, `k` apart, up to
/// the last one that does so before or at the reader, `T[r + 1] - len[r] + k * closed[t] - 1`.
pub(super) open spec fn own_of(x: Rows) -> OwnItems {
    match x.blocks {
        Some(b) => OwnItems {
            last: and_word(
                and_word(
                    and_word(number(-1), 1, entry_of(x.first, 3, 1)),
                    -1,
                    entry_of(x.len, 3, 0),
                ),
                b.every,
                entry_of(b.closed, 0, 0),
            ),
            every: b.every as nat,
        },
        None => up_to_reader(),
    }
}

// ---------------------------------------------------------------- What is stored
/// **One piece of a row, as a page has it.** A page has a row for each position, or for each block
/// of positions. It may have the
/// pieces of a row one behind the other, or first the one piece of all its rows and behind them the
/// next: the codes of 128 rows and then their scales. So how far a row is from the next belongs to
/// the piece and not to the pool.
pub(super) ghost struct Piece {
    /// The byte of the page at which the piece of its first row begins.
    pub(super) at: int,
    /// The bytes from the piece of one row to that of the next.
    pub(super) row: int,
    /// The bytes of the piece.
    pub(super) span: int,
}

impl Piece {
    /// The byte of the page behind the piece of its last row.
    pub(super) open spec fn ends(self, page: int) -> int {
        self.at + self.row * (page - 1) + self.span
    }

    /// The pieces of the `page` rows lie in the page, and no two of them share a byte.
    pub(super) open spec fn fits(self, page: int, page_bytes: int) -> bool {
        0 <= self.at && 0 < self.span <= self.row && self.ends(page) <= page_bytes
    }

    /// `w` stands behind this one in each row, with room for it before the next row.
    pub(super) open spec fn beside(self, w: Piece) -> bool {
        self.row == w.row && self.at + self.span <= w.at && w.at + w.span <= self.at + self.row
    }
}

/// **The pieces `v` and `w` share no byte, whichever rows of a page**: all of the one lie behind
/// all of the other, or the two stand side by side in each row.
pub(super) open spec fn pieces_apart(v: Piece, w: Piece, page: int) -> bool {
    v.ends(page) <= w.at || w.ends(page) <= v.at || v.beside(w) || w.beside(v)
}

/// The piece that view `v` stores, if it has the form that [`at_slots`] asks for.
pub(super) open spec fn piece_of(v: View) -> Piece {
    let c = v.cells[0];
    Piece {
        at: c.offset.linear.constant,
        row: c.offset.linear.terms[1].0,
        span: c.dtype.width * v.bounds[2].constant,
    }
}

/// The bound of the coordinate that is one more than the pool row of a slot, `each * pages + 1`.
pub(super) open spec fn past_rows(x: Rows, pages: Var) -> Linear {
    and_var(number(1), x.each, pages).linear
}

/// `slots[t] + c - k * z`, for the coordinate `z`.
pub(super) open spec fn slot_over(slots: Word, c: int, k: int) -> Affine {
    and_word(and_dim(number(c), -k, 3), 1, entry_of(slots, 0, 0))
}

/// `z` is one more than the pool row of the slot: `slots[t] + 1 <= k * z <= slots[t] + k`.
pub(super) open spec fn past_slot(slots: Word, k: int) -> Seq<Affine> {
    seq![slot_over(slots, k, k), and_word(and_dim(number(-1), k, 3), -1, entry_of(slots, 0, 0))]
}

/// When an item stores: it has a slot, and in blocks that slot ends one, `k * z <= slots[t] + 1`.
pub(super) open spec fn stores_where(x: Rows, slots: Word) -> Seq<Affine> {
    match x.blocks {
        Some(b) => seq![slot_at(slots), slot_over(slots, 1, b.every)],
        None => seq![slot_at(slots)],
    }
}

/// The pin of such an output: in blocks its coordinate `z`.
pub(super) open spec fn stores_by(x: Rows, slots: Word, pages: Var) -> Option<Pin> {
    match x.blocks {
        Some(b) => Some(Pin { guards: past_slot(slots, b.every), count: past_rows(x, pages) }),
        None => None,
    }
}

/// **View `v` stores one member an item, at the pool row of `slots[t]`**, in pages of the sizes of
/// `x`: at row `slots[t]`, or in blocks at row `slots[t] / k` where `slots[t]` is the last position
/// of its block. No other item stores anything. The member is a piece of its row, and the
/// pieces of a page's rows lie in the page.
pub(super) open spec fn at_slots(v: View, x: Rows, slots: Word, pages: Var) -> bool {
    match x.blocks {
        Some(b) => at_blocks(v, x, b.every, slots, pages),
        None => at_positions(v, x, slots, pages),
    }
}

/// The coordinate of a store that is the page.
pub(super) open spec fn page_at(x: Rows) -> int {
    if x.blocks is Some {
        4
    } else {
        3
    }
}

/// [`at_slots`] where a row stands for a block of `k` positions. The coordinate in front of the
/// page and the row is one more than the pool row.
pub(super) open spec fn at_blocks(v: View, x: Rows, k: int, slots: Word, pages: Var) -> bool {
    let (c, piece) = (v.cells[0], piece_of(v));
    &&& v.rank == 6
    &&& v.bounds == seq![
        x.items,
        number(1).linear,
        number(v.bounds[2].constant).linear,
        past_rows(x, pages),
        and_var(number(0), 1, pages).linear,
        number(x.each).linear,
    ]
    &&& v.guards == stores_where(x, slots) + past_slot(slots, k) + seq![
        and_dim(and_dim(and_dim(number(1), x.each, 4), 1, 5), -1, 3),
        and_dim(and_dim(and_dim(number(-1), 1, 3), -x.each, 4), -1, 5),
    ]
    &&& v.cells.len() == 1 && v.write_units == v.cells
    &&& c.offset == and_dim(
        and_dim(and_dim(number(piece.at), x.page_bytes, 4), piece.row, 5),
        c.dtype.width as int,
        2,
    )
    &&& 0 < c.dtype.width && 0 < v.bounds[2].constant && piece.fits(x.each, x.page_bytes)
}

/// [`at_slots`] where each position has a row.
pub(super) open spec fn at_positions(v: View, x: Rows, slots: Word, pages: Var) -> bool {
    let (c, piece) = (v.cells[0], piece_of(v));
    &&& v.rank == 5
    &&& v.bounds == seq![
        x.items,
        number(1).linear,
        number(v.bounds[2].constant).linear,
        and_var(number(0), 1, pages).linear,
        number(x.page).linear,
    ]
    &&& v.guards == seq![
        slot_at(slots),
        and_word(and_dim(and_dim(number(0), x.page, 3), 1, 4), -1, entry_of(slots, 0, 0)),
        and_dim(and_dim(slot_at(slots), -x.page, 3), -1, 4),
    ]
    &&& v.cells.len() == 1 && v.write_units == v.cells
    &&& c.offset == and_dim(
        and_dim(and_dim(number(piece.at), x.page_bytes, 3), piece.row, 4),
        c.dtype.width as int,
        2,
    )
    &&& 0 < c.dtype.width && 0 < v.bounds[2].constant && piece.fits(x.each, x.page_bytes)
}

/// **All that `a` writes into the buffer of `v` goes to the same slots**: `v` itself, once, and
/// other pieces of the rows, of which none shares a byte with it. There may be any number of them.
pub(super) open spec fn writes_at_slots(
    a: KernelContract,
    v: View,
    x: Rows,
    slots: Word,
    pages: Var,
) -> bool {
    let all = a.events[0].writes;
    exists|one: int|
        0 <= one < all.len() && #[trigger] all[one] == v && forall|i: int|
            0 <= i < all.len() && i != one && (cells_in(
                (#[trigger] all[i]).cells,
                v.cells[0].buffer,
            ) || cells_in(all[i].write_units, v.cells[0].buffer)) ==> at_slots(
                all[i],
                x,
                slots,
                pages,
            ) && pieces_apart(piece_of(v), piece_of(all[i]), x.each)
}

// ---------------------------------------------------------------- What is asked
/// `f` is one of the facts that the event of `k` asks for.
pub(super) open spec fn asked(k: KernelContract, f: MemAssert) -> bool {
    k.events[0].int_pre.contains(f)
}

/// `k` asks for `f`, and still does behind `a`: a fact that `a` leaves is asked for no more
/// (`behind`), and then the joined contract would not have it.
pub(super) open spec fn still_asked(a: KernelContract, k: KernelContract, f: MemAssert) -> bool {
    asked(k, f) && !a.events[0].int_post.contains(f)
}

/// F1: a live slot is a row of the pool.
pub(super) open spec fn slots_in_pool(x: Rows, slots: Word, pages: Var) -> MemAssert {
    all_hold(
        seq![x.items],
        seq![slot_at(slots)],
        and_word(and_var(number(-1), x.page, pages), -1, entry_of(slots, 0, 0)),
    )
}

/// F2: no two live slots are one.
pub(super) open spec fn slots_distinct(x: Rows, slots: Word) -> MemAssert {
    MemAssert::Distinct {
        rank: 1,
        bounds: seq![x.items],
        guards: seq![slot_at(slots)],
        value: slot_at(slots),
    }
}

/// F3: no live slot is a row that holds a position of a request from before the step, on a page
/// that the request still lists.
pub(super) open spec fn slots_free(x: Rows, slots: Word) -> MemAssert {
    MemAssert::Apart {
        left: Family {
            rank: 1,
            bounds: seq![x.items],
            guards: seq![slot_at(slots)],
            value: slot_at(slots),
        },
        right: Family {
            rank: 3,
            bounds: seq![x.requests, number(x.row).linear, number(x.page).linear],
            guards: seq![
                and_dim(
                    and_dim(and_gone(and_before(number(-1), x, 0), x, -x.page, 0), -x.page, 1),
                    -1,
                    2,
                ),
            ],
            value: and_dim(and_word(number(0), x.page, page_of(x.table, x.row, 0, 1)), 1, 2),
        },
    }
}

/// F4: `slots[t]` is the pool row of the item's own position, as one of two directions says:
/// `sign * (slots[t] - PAGE * table[..] - i) >= 0` wherever `PAGE * p + i`, counted from the first
/// page that the request lists, is that position.
pub(super) open spec fn slots_own(x: Rows, slots: Word, sign: int) -> MemAssert {
    let (slot, page) = (entry_of(slots, 0, 0), page_of(x.table, x.row, 1, 2));
    all_hold(
        seq![x.items, x.requests, number(x.row).linear, number(x.page).linear],
        seq![
            from_first(x, 0, 1),
            to_last(x, 0, 1),
            // `PAGE * p + i` is no less than the position, and no more.
            and_dim(
                and_word(
                    and_word(
                        and_gone(and_dim(and_dim(number(0), x.page, 2), 1, 3), x, x.page, 1),
                        -1,
                        entry_of(x.len, 1, 0),
                    ),
                    1,
                    entry_of(x.first, 1, 1),
                ),
                -1,
                0,
            ),
            and_dim(
                and_dim(
                    and_gone(and_behind(and_dim(number(0), 1, 0), x, 1), x, -x.page, 1),
                    -x.page,
                    2,
                ),
                -1,
                3,
            ),
        ],
        if sign > 0 {
            and_dim(and_word(and_word(number(0), 1, slot), -x.page, page), -1, 3)
        } else {
            and_word(and_dim(and_word(number(0), x.page, page), 1, 3), -1, slot)
        },
    )
}

/// The facts of the store.
pub(super) open spec fn store_asks(a: KernelContract, x: Rows, slots: Word, pages: Var) -> bool {
    &&& asked(a, slots_in_pool(x, slots, pages)) && asked(a, slots_distinct(x, slots))
    &&& asked(a, slots_free(x, slots))
    &&& asked(a, slots_own(x, slots, 1)) && asked(a, slots_own(x, slots, -1))
}

/// `PAGE * row - len[r]`, and `+ PAGE * first[r]`: how many more positions the row of the table has
/// room for.
pub(super) open spec fn length_left(x: Rows) -> Affine {
    and_gone(and_word(number(x.page * x.row), -1, entry_of(x.len, 0, 0)), x, x.page, 0)
}

/// The requests of which F5 says how long they are: all below `most`, and through a window those of
/// the step.
pub(super) open spec fn lengths_of(x: Rows, most: int) -> Seq<Linear> {
    match x.slid {
        Some(_) => seq![x.requests],
        None => seq![number(most).linear],
    }
}

// What the read through a window asks beside the others: F5, F8 and F9.
/// F5: a request lists each of its positions from the first page on that it has not given back,
/// `listed[r] - len[r] + PAGE * first[r] >= 0`.
pub(super) open spec fn all_listed(x: Rows, s: Slid) -> MemAssert {
    all_hold(
        seq![x.requests],
        Seq::empty(),
        and_word(
            and_word(and_word(number(0), 1, entry_of(s.listed, 0, 0)), -1, entry_of(x.len, 0, 0)),
            x.page,
            entry_of(s.first, 0, 0),
        ),
    )
}

/// F8: no request has given back fewer pages than none.
pub(super) open spec fn first_counted(x: Rows, s: Slid) -> MemAssert {
    all_hold(seq![x.requests], Seq::empty(), and_word(number(0), 1, entry_of(s.first, 0, 0)))
}

/// F8: no item reads from before its request's first position.
pub(super) open spec fn low_counted(x: Rows, s: Slid) -> MemAssert {
    all_hold(seq![x.items], Seq::empty(), and_word(number(0), 1, entry_of(s.low, 0, 0)))
}

/// A fact about an item `t` and its request `r`.
pub(super) open spec fn for_items(x: Rows, more: Seq<Affine>, conclusion: Affine) -> MemAssert {
    all_hold(
        seq![x.items, x.requests],
        seq![from_first(x, 0, 1), to_last(x, 0, 1)] + more,
        conclusion,
    )
}

/// F8: an item reads nothing of a page that its request has given back,
/// `low[t] - PAGE * first[r] >= 0`.
pub(super) open spec fn low_listed(x: Rows, s: Slid) -> MemAssert {
    for_items(
        x,
        Seq::empty(),
        and_word(and_word(number(0), 1, entry_of(s.low, 0, 0)), -x.page, entry_of(s.first, 1, 0)),
    )
}

/// `window - 1 - t - len[r] + T[r + 1] + low[t]`: how many positions the window has more than item
/// `t` reads.
pub(super) open spec fn window_left(x: Rows, s: Slid) -> Affine {
    and_word(
        and_word(
            and_word(and_dim(number(s.window - 1), -1, 0), -1, entry_of(x.len, 1, 0)),
            1,
            entry_of(x.first, 1, 1),
        ),
        1,
        entry_of(s.low, 0, 0),
    )
}

/// F9: an item reads no more positions than the window has.
pub(super) open spec fn in_window(x: Rows, s: Slid) -> MemAssert {
    for_items(x, Seq::empty(), window_left(x, s))
}

/// F9: an item that does not read from the first position on reads a whole window,
/// `len[r] - T[r + 1] + t + 1 - low[t] - window >= 0` where `low[t] >= 1`.
pub(super) open spec fn window_full(x: Rows, s: Slid) -> MemAssert {
    for_items(
        x,
        seq![and_word(number(-1), 1, entry_of(s.low, 0, 0))],
        and_low(and_behind(and_dim(number(1 - s.window), 1, 0), x, 1), x, -1),
    )
}

/// F9: the step has no more items than `rows`.
pub(super) open spec fn items_most(x: Rows, rows: int) -> MemAssert {
    all_hold(Seq::empty(), Seq::empty(), and_var(number(rows), -1, x.items.terms[0].1))
}

// What says how many members are from before the step, where a word of the host does.
/// `old - low[t]` or its negative, in a fact whose request is coordinate `r` and whose item is
/// coordinate 0.
pub(super) open spec fn old_from_low(a: Affine, x: Rows, sign: int, r: nat) -> Affine {
    let a = and_word(a, sign, entry_of(x.len, r, 0));
    let a = and_word(a, -sign, entry_of(x.first, r, 1));
    and_low(and_word(a, sign, entry_of(x.first, r, 0)), x, -sign)
}

/// F10: the word `had` says no fewer members than were there before the step. Behind a window
/// `had[t] - (old - low[t]) >= 0`, and in blocks `k * had[r] + k > old`.
pub(super) open spec fn no_fewer(x: Rows, had: Word) -> MemAssert {
    match x.blocks {
        Some(b) => all_hold(
            seq![x.requests],
            Seq::empty(),
            old_from_low(and_word(number(b.every - 1), b.every, entry_of(had, 0, 0)), x, -1, 0),
        ),
        None => for_items(
            x,
            Seq::empty(),
            old_from_low(and_word(number(0), 1, entry_of(had, 0, 0)), x, -1, 1),
        ),
    }
}

/// F10: and no more. Behind a window `old - low[t] - had[t] >= 0` where `had[t] >= 1`, and in
/// blocks `k * had[r] <= old`.
pub(super) open spec fn no_more(x: Rows, had: Word) -> MemAssert {
    match x.blocks {
        Some(b) => all_hold(
            seq![x.requests],
            Seq::empty(),
            and_word(old_from_low(number(0), x, 1, 0), -b.every, entry_of(had, 0, 0)),
        ),
        None => for_items(
            x,
            seq![and_word(number(-1), 1, entry_of(had, 0, 0))],
            and_word(old_from_low(number(0), x, 1, 1), -1, entry_of(had, 0, 0)),
        ),
    }
}

/// F10: no item has fewer than none, for the items below `rows`.
pub(super) open spec fn had_counted(had: Word, rows: int) -> MemAssert {
    all_hold(seq![number(rows).linear], Seq::empty(), and_word(number(0), 1, entry_of(had, 0, 0)))
}

/// F11: `closed[t]` blocks are closed at the position of item `t`, no more:
/// `len[r] - T[r + 1] + t + 1 - k * closed[t] >= 0`.
pub(super) open spec fn closed_no_more(x: Rows) -> MemAssert {
    let b = x.blocks->Some_0;
    for_items(
        x,
        Seq::empty(),
        and_word(and_behind(and_dim(number(1), 1, 0), x, 1), -b.every, entry_of(b.closed, 0, 0)),
    )
}

/// F11: and no fewer, `len[r] - T[r + 1] + t + 1 < k * closed[t] + k`.
pub(super) open spec fn closed_no_fewer(x: Rows) -> MemAssert {
    let b = x.blocks->Some_0;
    for_items(
        x,
        Seq::empty(),
        and_word(
            and_word(
                and_word(and_dim(number(b.every - 2), -1, 0), -1, entry_of(x.len, 1, 0)),
                1,
                entry_of(x.first, 1, 1),
            ),
            b.every,
            entry_of(b.closed, 0, 0),
        ),
    )
}

/// All of them, where a row stands for a block. **That a block divides a page is no fact and is
/// not asked: the page is so many rows of so many positions** (`Rows::page`), and the facts of the
/// store, which count positions, are asked for just that page. The count has to be a word, since no
/// sum says a quotient.
pub(super) open spec fn block_asks(a: KernelContract, k: KernelContract, x: Rows) -> bool {
    x.blocks matches Some(b) ==> {
        &&& 2 <= b.every && x.slid is None
        &&& still_asked(a, k, closed_no_more(x)) && still_asked(a, k, closed_no_fewer(x))
        &&& x.had matches Some(w) && still_asked(a, k, no_fewer(x, w)) && still_asked(
            a,
            k,
            no_more(x, w),
        )
    }
}

/// All of them, where the read has a window. The port that ends where the step begins has no fewer
/// members than none: the count is a word, which the facts say to be `old - low[t]`, or 0 where the
/// window begins behind the step's first position; or it is that sum, and the step has no
/// more items than the window has positions, so that no window begins there.
pub(super) open spec fn slid_asks(a: KernelContract, k: KernelContract, x: Rows) -> bool {
    x.slid matches Some(s) ==> {
        &&& still_asked(a, k, all_listed(x, s))
        &&& still_asked(a, k, first_counted(x, s)) && still_asked(a, k, low_counted(x, s))
        &&& still_asked(a, k, low_listed(x, s))
        &&& still_asked(a, k, in_window(x, s)) && still_asked(a, k, window_full(x, s))
        &&& match x.had {
            Some(w) => {
                &&& 0 < s.window && still_asked(a, k, no_fewer(x, w)) && still_asked(
                    a,
                    k,
                    no_more(x, w),
                )
                &&& exists|most: int, rows: int|
                    most <= rows && #[trigger] still_asked(a, k, items_most(x, most))
                        && #[trigger] still_asked(a, k, had_counted(w, rows))
            },
            None => exists|rows: int|
                rows <= s.window && #[trigger] still_asked(a, k, items_most(x, rows)),
        }
    }
}

/// F5 to F9: the facts of the read, which speak of the requests below `most`. The step has no more
/// requests than these. An entry of the page table is no negative number, the table has a row
/// for each request that is spoken of, no request is longer than its row of the table, and each has
/// its items one behind the other, no more of them than it has positions. A read through a window
/// asks more ([`slid_asks`]).
pub(super) open spec fn read_asks(
    a: KernelContract,
    k: KernelContract,
    x: Rows,
    most: int,
    held: Var,
) -> bool {
    let each = seq![number(most).linear];
    let step = x.requests.terms[0].1;
    &&& still_asked(a, k, all_hold(Seq::empty(), Seq::empty(), and_var(number(most), -1, step)))
    &&& still_asked(a, k, all_hold(lengths_of(x, most), Seq::empty(), length_left(x)))
    &&& still_asked(a, k, all_hold(Seq::empty(), Seq::empty(), and_var(number(-most), 1, held)))
    &&& still_asked(
        a,
        k,
        all_hold(
            seq![and_var(number(0), x.row, held).linear],
            Seq::empty(),
            and_word(number(0), 1, entry_of(x.table, 0, 0)),
        ),
    )
    &&& still_asked(
        a,
        k,
        all_hold(each, Seq::empty(), and_word(number(0), 1, entry_of(x.first, 0, 0))),
    )
    &&& still_asked(
        a,
        k,
        all_hold(
            each,
            Seq::empty(),
            and_word(and_word(number(0), 1, entry_of(x.first, 0, 1)), -1, entry_of(x.first, 0, 0)),
        ),
    )
    &&& still_asked(a, k, all_hold(seq![x.requests], Seq::empty(), and_before(number(0), x, 0)))
    &&& slid_asks(a, k, x) && block_asks(a, k, x)
}

/// The bound is one number of the plan and nothing else.
pub(super) open spec fn is_count(l: Linear) -> bool {
    l.terms.len() == 1 && l.terms[0].1 is Param && l == and_var(number(0), 1, l.terms[0].1).linear
}

// ---------------------------------------------------------------- The rule
/// **Port `q` of `k` goes on behind the rows from before the step with what output `o` of `a`
/// stored.** `a` stores the value of a body node for each item, at its slot, or for each item that
/// ends a block. `q` reads the positions of the item's request, up to its own, or the blocks closed
/// there, at the same cells of the same pool. All that `a`
/// writes into the pool goes to those slots, and the facts say that these are free, no two of them
/// one, and each the place of its item's own position.
///
/// Asked and not needed by `lemma_goes_on`: `first_counted` and `low_counted` for more than that
/// the words have values; that `q` mirrors no port, `0 < x.row`, that a number
/// has a width and a member a number (`at_slots`), and that a write is looked at for its `cells`
/// too, not for its `write_units` alone (`writes_at_slots`).
#[verifier::opaque]
pub(super) open spec fn goes_on(a: KernelContract, k: KernelContract, o: int, q: Port) -> bool {
    let out = a.outputs[o];
    let x = rows_of(k, q);
    let pages = out.view.bounds[page_at(x)].terms[0].1;
    let slots = out.live[0].words[0].1;
    let (c, d) = (out.view.cells[0], q.view.cells[0]);
    &&& reads_rows(q, x) && is_count(x.items) && is_count(x.requests)
    &&& k.items.linear == x.items && k.items.words.len() == 0
    &&& 0 < x.each && 0
        < x.row
    // One value of the body an item, at its slot.
    &&& out.source is Body && out.pin.get() == stores_by(x, slots, pages)
    &&& out.live == stores_where(x, slots)
    &&& pages is Param && at_slots(out.view, x, slots, pages)
    &&& writes_at_slots(a, out.view, x, slots, pages)
    &&& forall|p: int|
        0 <= p < a.outputs.len() && p != o ==> (#[trigger] a.outputs[p]).view
            != out.view
    // The same cells: the same byte of a position, in the same format.
    &&& c.buffer == d.buffer && c.dtype == d.dtype && out.view.codec == q.view.codec
    &&& out.view.lane == q.view.lane && out.view.lane == number(out.view.lane.constant).linear
    &&& out.view.bounds[2] == x.wide && piece_of(out.view).at == x.at && piece_of(out.view).row
        == x.row_bytes
    &&& x.step == d.dtype.width
    // The facts.
    &&& store_asks(a, x, slots, pages)
    &&& exists|most: int, held: Var| #[trigger] read_asks(a, k, x, most, held)
}

/// The last of the first `n` outputs of `a` with which port `q` goes on.
pub(super) open spec fn gone_on(a: KernelContract, k: KernelContract, q: Port, n: nat) -> Option<
    int,
>
    decreases n,
{
    if n == 0 || n > a.outputs.len() {
        None
    } else if goes_on(a, k, n - 1, q) {
        Some(n - 1)
    } else {
        gone_on(a, k, q, (n - 1) as nat)
    }
}

} // verus!
