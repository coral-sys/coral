//! **What a port shows of a pool of pages** (`Operand::Extended`'s first members): for an item that
//! is a row of a request, the keys or the values at the positions that the request had before this
//! call. Each position's page is named by a word of a table, and how many positions there are is
//! said by the tables of the lengths and of the requests' first rows.
//!
//! Two sides meet here. The contract reads the bytes through the port's view (`shows_pool`). The
//! program has the pool and the tables as arrays (`holds_pool`). So the port's members are the
//! program's list (`lemma_port_lists`), which is what the attention is to read of the old rows
//! (`lemma_old_rows_are`), and the operand's count is these members and the request's rows of this
//! call (`lemma_counts_from`).
//!
//! What is asked by name, and not shown here: `shows_pool` and `counts_own_rows` of the contract's
//! terms, `holds_pool` of the program's arguments, and `tables_fit`, how far a request, a length
//! and a page number go. The last is for the contract's own facts to give (`launched` has them),
//! not for the ranges of a plan.
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::meaning::{HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, readings::*};
use crate::proofs::array_places::ArrayIn;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_as_float, number_in, numbers_of},
    attention::ReadAfterStore,
    compose::*,
    listed_place::window_from,
    lists::*,
    member_list::{members_from, old_rows_are},
    ports::lemma_one_cell,
    rows::*,
    stored::integer_in,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::Linear;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, Scalar, Tensor};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_basic_div, lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound,
        lemma_multiply_divide_lt, lemma_small_mod,
    },
    mul::{
        lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    },
};
use vstd::prelude::*;

verus! {

/// The power of two that a byte names, and nothing known where it names none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn power_known(n: HloNum) -> HloNum {
    match power_named(n) {
        Scalar::Finite(r) => HloNum::Real(r),
        Scalar::NonFinite => HloNum::Unknown,
    }
}

/// Which row of the call belongs to which request, in run `w`.
pub type RequestOf = spec_fn(RunStart, int) -> int;

// ---------------------------------------------------------------- What the contract reads
/// **Where a row sees no more than the last `size` positions**, and a request may have given back
/// its front pages. No program is given one of these three tables: the contract speaks by them.
pub ghost struct PagedWindow {
    /// The first position that each row sees, one word a row.
    pub low: ArrayIn,
    /// How many pages each request has given back.
    pub first: ArrayIn,
    /// How many positions each request has, those on the pages that left among them.
    pub whole: ArrayIn,
    /// How many of the positions that each row sees were there before the call, one word a row.
    /// None where no step has more rows than the window: then it is what the lengths say.
    pub had: Option<ArrayIn>,
    /// The most positions that a row sees.
    pub size: int,
}

/// A pool and its tables, as they lie in the buffers: `[pages, page, 2, heads, head]` in integers,
/// all numbers of a position's key before those of its value, or `[pages, page, line]` where a
/// position has other numbers; the lists of pages
/// `[requests, listed]`, the lengths `[requests]` and the first rows `[requests + 1]`. The port
/// reads one of the two halves.
pub ghost struct PoolWithTables {
    /// The pool; its elements are integers.
    pub pool: ArrayIn,
    /// The format of the numbers whose bits they are; u8 where each byte names a power of two.
    pub format: Element,
    /// The row of the plan's formats by which each byte names a power of two. None where they are
    /// the bits of numbers.
    pub powers: Option<nat>,
    /// The pages of each request, one word a page.
    pub table: ArrayIn,
    /// How many positions each request has on the pages that it lists, this call's rows among them.
    pub lens: ArrayIn,
    /// The first row of each request, and behind the last one's the number of rows.
    pub starts: ArrayIn,
    /// The live rows of a call, a term over its numbers.
    pub rows: Linear,
    /// The live requests of a call, a term over its numbers.
    pub served: Linear,
    /// Requests that the tables have.
    pub requests: int,
    /// Pages that the table lists of a request.
    pub listed: int,
    /// Pages of the pool.
    pub pages: int,
    /// Positions of a page.
    pub page: int,
    /// Numbers of a key, and of a value, of all its heads.
    pub dim: nat,
    /// Key heads.
    pub heads: int,
    /// Numbers of a head.
    pub head: int,
    /// Which run of so many numbers of a position the port reads: 0 for the keys, 1 for the values.
    pub half: int,
    /// All numbers of a position.
    pub line: int,
    /// A position is a line of numbers, and not a key and a value by their heads.
    pub plain: bool,
    /// None where each row sees its whole request, and no page has left.
    pub window: Option<PagedWindow>,
}

/// Integer `n` of an array of whole numbers in memory. Where a byte is missing it is some integer,
/// of which nothing is known.
// verus-lint: allow(no-new-open-spec): one number, which each step's proof names
pub open spec fn word_of(a: ArrayIn, m: Mem, args: Args, n: int) -> int {
    integer_in(m, a.begins(args), a.element, n)->Int_0
}

impl PoolWithTables {
    /// The codec that reads one of its numbers.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn codec(self, rd: ByteReading) -> CodecId {
        match self.powers {
            Some(n) => CodecId(n),
            None => (rd.codec)(self.format),
        }
    }

    /// Of powers of two that codec reads a byte as the power which the byte names.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn reads_right(self, rd: ByteReading) -> bool {
        self.powers matches Some(n) ==> reads_by(rd, CodecId(n), CellReading::Power)
    }

    /// The number that an integer of the pool stands for.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn number_of(self, w: RunStart, n: HloNum) -> HloNum {
        if self.powers is None {
            rebitten(w.decode, n, self.pool.element, self.format)
        } else {
            power_known(n)
        }
    }

    /// The first row of request `r`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn first(self, m: Mem, args: Args, r: int) -> int {
        word_of(self.starts, m, args, r)
    }

    /// Row `i` is a live one, and `r` a live request.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn is_live(self, args: Args, i: int, r: int) -> bool {
        &&& eval_linear(args, Seq::empty(), self.rows) matches Some(n) && 0 <= i < n
        &&& eval_linear(args, Seq::empty(), self.served) matches Some(n) && 0 <= r < n && n
            <= self.requests
    }

    /// The tables have words of row `i` and of request `r`: of every request that they list, but
    /// the three tables of a window have them of live ones alone.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn names(self, args: Args, i: int, r: int) -> bool {
        0 <= r < self.requests && (self.window is Some ==> self.is_live(args, i, r))
    }

    /// Row `i` is a live one, and of the live request `r`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn is_row(self, m: Mem, args: Args, i: int, r: int) -> bool {
        &&& self.is_live(args, i, r)
        &&& self.first(m, args, r) <= i < self.first(m, args, r + 1)
    }

    /// **The tables are whole and in order**: the launch has their buffers and memory each of their
    /// words, no request begins after
    /// the next one, and none is longer than its list of pages. So a row is of one request alone.
    #[verifier::opaque]
    pub open spec fn sound(self, m: Mem, args: Args) -> bool {
        &&& args.base.contains_key(self.starts.buffer) && args.base.contains_key(self.lens.buffer)
            && args.base.contains_key(self.table.buffer)
        &&& forall|n: int|
            0 <= n <= self.requests ==> (#[trigger] element_bytes(
                m,
                self.starts.begins(args),
                self.starts.element,
                n,
            )) is Some
        &&& forall|n: int|
            0 <= n < self.requests ==> (#[trigger] element_bytes(
                m,
                self.lens.begins(args),
                self.lens.element,
                n,
            )) is Some
        &&& forall|n: int|
            0 <= n < self.requests * self.listed ==> (#[trigger] element_bytes(
                m,
                self.table.begins(args),
                self.table.element,
                n,
            )) is Some
        &&& forall|r: int|
            0 <= r < self.requests ==> #[trigger] word_of(self.lens, m, args, r) <= self.listed
                * self.page
        &&& forall|r: int|
            0 <= r < self.requests ==> #[trigger] self.first(m, args, r) <= self.first(
                m,
                args,
                r + 1,
            )
        &&& self.window matches Some(w) ==> self.window_sound(w, m, args)
    }

    /// **The tables of a window agree with the lists**: memory has their words of each live row and
    /// request, a row's request lists all its positions but for those on the pages that left, and
    /// the first position that the row sees is the one that the window begins at.
    #[verifier::opaque]
    pub open spec fn window_sound(self, w: PagedWindow, m: Mem, args: Args) -> bool {
        &&& args.base.contains_key(w.low.buffer) && args.base.contains_key(w.first.buffer)
            && args.base.contains_key(w.whole.buffer)
        &&& forall|i: int, r: int| #[trigger]
            self.is_live(args, i, r) ==> element_bytes(
                m,
                w.low.begins(args),
                w.low.element,
                i,
            ) is Some && element_bytes(m, w.first.begins(args), w.first.element, r) is Some
                && element_bytes(m, w.whole.begins(args), w.whole.element, r) is Some
        &&& forall|i: int, r: int| #[trigger]
            self.is_row(m, args, i, r) ==> {
                let gone = self.page * self.gone(m, args, r);
                &&& word_of(self.lens, m, args, r) == self.whole(m, args, r) - gone
                &&& self.low(m, args, i) - gone == self.sees(m, args, i, r)
                &&& w.had is None ==> self.sees(m, args, i, r) <= self.had(m, args, r)
            }
        &&& w.had matches Some(h) ==> args.base.contains_key(h.buffer) && self.had_told(h, m, args)
    }

    /// **The host's word for a row is how many old positions it sees**, and none is less than none.
    #[verifier::opaque]
    pub open spec fn had_told(self, h: ArrayIn, m: Mem, args: Args) -> bool {
        &&& forall|i: int, r: int| #[trigger]
            self.is_live(args, i, r) ==> element_bytes(m, h.begins(args), h.element, i) is Some
        &&& forall|i: int, r: int| #[trigger]
            self.is_row(m, args, i, r) ==> word_of(h, m, args, i) == self.had(m, args, r)
                - self.from(m, args, i, r)
    }

    /// The first position that row `i` sees, among all of its request.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn low(self, m: Mem, args: Args, i: int) -> int {
        match self.window {
            Some(w) => word_of(w.low, m, args, i),
            None => 0,
        }
    }

    /// How many pages request `r` has given back.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn gone(self, m: Mem, args: Args, r: int) -> int {
        match self.window {
            Some(w) => word_of(w.first, m, args, r),
            None => 0,
        }
    }

    /// How many positions it has, those on these pages among them.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn whole(self, m: Mem, args: Args, r: int) -> int {
        match self.window {
            Some(w) => word_of(w.whole, m, args, r),
            None => 0,
        }
    }

    /// **The first listed position that row `i` of request `r` sees**: the first of all without a
    /// window. In a step of more rows than the window it may be one of the step's own.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn sees(self, m: Mem, args: Args, i: int, r: int) -> int {
        match self.window {
            Some(w) => window_from(
                word_of(self.lens, m, args, r) - self.first(m, args, r + 1) + i,
                w.size,
            ),
            None => 0,
        }
    }

    /// **Where the old positions begin that the row sees**: there, or behind the last old one if it
    /// sees none.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn from(self, m: Mem, args: Args, i: int, r: int) -> int {
        if self.window is Some && self.had(m, args, r) < self.sees(m, args, i, r) {
            self.had(m, args, r)
        } else {
            self.sees(m, args, i, r)
        }
    }

    /// The bound of a member in the port's view.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn most_read(self) -> int {
        match self.window {
            Some(w) => w.size,
            None => self.listed * self.page,
        }
    }

    /// How many listed positions request `r` had before this call.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn had(self, m: Mem, args: Args, r: int) -> int {
        word_of(self.lens, m, args, r) - self.first(m, args, r + 1) + self.first(m, args, r)
    }

    /// The page that has position `j` of request `r`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn page_at(self, m: Mem, args: Args, r: int, j: int) -> int {
        word_of(self.table, m, args, r * self.listed + j / self.page)
    }

    /// The element of the pool that is number `e` at position `j`, on page `p`: number `e % head`
    /// of key head `e / head`; or that number of the run which the port reads of a line.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn element(self, p: int, j: int, e: int) -> HloIndex {
        if self.plain {
            seq![p, j % self.page, self.half * self.dim + e]
        } else {
            seq![p, j % self.page, self.half, e / self.head, e % self.head]
        }
    }

    /// Which number of the pool is number `e` at position `j` of request `r`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn number(self, m: Mem, args: Args, r: int, j: int, e: int) -> int {
        (self.page_at(m, args, r, j) * self.page + j % self.page) * self.line + self.half * self.dim
            + e
    }
}

/// **Port `p` shows the old rows of the pool**: to a row of request `r` one member for each
/// position that `r` had before the call and that the row sees, and number `e` of member `j` is one
/// cell at the place that the table's page says. It speaks of the view's terms, for any memory
/// whose tables are whole and in order (`sound`): in another a row could be of two requests.
#[verifier::opaque]
pub open spec fn shows_pool(p: Port, rd: ByteReading, x: PoolWithTables) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.cells.len() == 1 && v.cells[0].buffer == x.pool.buffer
    &&& v.cells[0].dtype.width == width(x.format) && v.codec == x.codec(rd) && x.reads_right(rd)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|args: Args, i: int, j: int| #[trigger] member_len(args, v, i, j) == x.dim
    &&& forall|m: Mem, args: Args, i: int, r: int| #[trigger]
        x.is_row(m, args, i, r) && x.sound(m, args) ==> member_count(m, args, p, i) == x.had(
            m,
            args,
            r,
        ) - x.from(m, args, i, r)
    &&& forall|m: Mem, args: Args, i: int, r: int, j: int, e: int|
        #![trigger x.is_row(m, args, i, r), elem_point(m, args, v, i, j, e)]
        x.is_row(m, args, i, r) && x.sound(m, args) && 0 <= j < x.had(m, args, r) - x.from(
            m,
            args,
            i,
            r,
        ) && 0 <= e < x.dim ==> (elem_point(m, args, v, i, j, e) matches Some(pt) && eval_affine(
            m,
            args,
            pt,
            v.cells[0].offset,
        ) == Some(
            x.pool.start + x.number(m, args, r, x.from(m, args, i, r) + j, e) * width(x.format),
        ))
}

/// **The operand's count** is, for a row of request `r`, how many positions it sees: those before
/// this call and the request's rows in it up to the row's own.
#[verifier::opaque]
pub open spec fn counts_own_rows(
    k: KernelContract,
    p: nat,
    count: Affine,
    x: PoolWithTables,
) -> bool {
    forall|m: Mem, args: Args, i: int, r: int| #[trigger]
        x.is_row(m, args, i, r) && x.sound(m, args) ==> carry_eval(m, args, k, p, count, i) == Some(
            x.had(m, args, r) - x.sees(m, args, i, r) + (i + 1 - x.first(m, args, r)),
        )
}

/// One number of a member, as the contract reads it.
proof fn lemma_shown(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    x: PoolWithTables,
    at: (int, int, int, int),
)
    requires
        shows_pool(p, rd, x),
        x.is_row(m, args, at.0, at.1) && x.sound(m, args),
        0 <= at.2 < x.had(m, args, at.1) - x.from(m, args, at.0, at.1) && 0 <= at.3 < x.dim,
        args.base.contains_key(x.pool.buffer),
    ensures
        elem_at(rd.codecs, m, args, p, at.0, at.2, at.3) == match element_bytes(
            m,
            x.pool.begins(args),
            x.format,
            x.number(m, args, at.1, x.from(m, args, at.0, at.1) + at.2, at.3),
        ) {
            Some(bs) => Some((rd.codecs.decode)(x.codec(rd), 0, seq![bs])),
            None => None,
        },
{
    let (i, r, j, e) = at;
    let v = p.view;
    reveal(shows_pool);
    let pt = elem_point(m, args, v, i, j, e)->0;
    assert(elem_point(m, args, v, i, j, e) == Some(pt));
    let place = x.number(m, args, r, x.from(m, args, i, r) + j, e) * width(x.format);
    assert(eval_affine(m, args, pt, v.cells[0].offset) == Some(x.pool.start + place));
    assert(cell_addr(m, args, pt, v.cells[0]) == Some(addr_plus(x.pool.begins(args), place)));
    assert(eval_linear(args, pt, v.lane) == Some(0int) && !zero_at(m, args, p, pt));
    lemma_one_cell(rd.codecs, m, args, v, pt);
}

// ---------------------------------------------------------------- What the program has
/// The pool and the tables as the program has them.
pub ghost struct PagedValues {
    /// The pool before the call, `[pages, page, 2, heads, head]`.
    pub pool: HloMeaning,
    /// The pages of each request, `[requests, listed]`.
    pub table: HloMeaning,
    /// The lengths, `[requests]`.
    pub lens: HloMeaning,
    /// The first rows, `[requests + 1]`.
    pub starts: HloMeaning,
    /// Which request a row is of.
    pub of: RequestOf,
}

/// An array's integer at an index; of an element that is none nothing is known.
// verus-lint: allow(no-new-open-spec): one number, which each step's proof names
pub open spec fn entry_of(x: HloMeaning, w: RunStart, c: int, i: HloIndex) -> int {
    (x(w).at)(c, i)->Int_0
}

impl PagedValues {
    /// The first row of the request of row `i`, on chip `c`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn first(self, c: int) -> FirstRow {
        |w: RunStart, i: int| entry_of(self.starts, w, c, seq![(self.of)(w, i)])
    }

    /// How many positions request `r` had before the call.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn had(self, w: RunStart, c: int, r: int) -> int {
        entry_of(self.lens, w, c, seq![r]) - entry_of(self.starts, w, c, seq![r + 1]) + entry_of(
            self.starts,
            w,
            c,
            seq![r],
        )
    }

    /// The first listed position that row `i` sees, by the program's own tables.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn sees(self, x: PoolWithTables, w: RunStart, c: int, i: int) -> int {
        let r = (self.of)(w, i);
        match x.window {
            Some(own) => window_from(
                entry_of(self.lens, w, c, seq![r]) - entry_of(self.starts, w, c, seq![r + 1]) + i,
                own.size,
            ),
            None => 0,
        }
    }

    /// Where the old positions begin that it sees.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn from(self, x: PoolWithTables, w: RunStart, c: int, i: int) -> int {
        let had = self.had(w, c, (self.of)(w, i));
        if x.window is Some && had < self.sees(x, w, c, i) {
            had
        } else {
            self.sees(x, w, c, i)
        }
    }

    /// **The first row of the step that row `i` sees**: its request's first, or a later one where
    /// the window begins behind the old positions.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn own_from(self, x: PoolWithTables, c: int) -> FirstRow {
        |w: RunStart, i: int|
            entry_of(self.starts, w, c, seq![(self.of)(w, i)]) + (self.sees(x, w, c, i) - self.from(
                x,
                w,
                c,
                i,
            ))
    }

    /// Number `e` at position `j` of request `r`, by its bits in the pool.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn kept(
        self,
        x: PoolWithTables,
        w: RunStart,
        c: int,
        r: int,
        j: int,
        e: int,
    ) -> HloNum {
        x.number_of(
            w,
            ((self.pool)(w).at)(
                c,
                x.element(entry_of(self.table, w, c, seq![r, j / x.page]), j, e),
            ),
        )
    }

    /// **The old rows of a row's request**: its keys or its values at each position from before the
    /// call that the row sees.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn old_rows(self, x: PoolWithTables) -> ListMeaning {
        |w: RunStart, c: int, i: int|
            {
                let (r, from) = ((self.of)(w, i), self.from(x, w, c, i));
                Seq::new(
                    (self.had(w, c, r) - from) as nat,
                    |j: int| numbers_at(x.dim, |e: int| self.kept(x, w, c, r, from + j, e)),
                )
            }
    }
}

/// The types of the arrays: integers, and a format as wide as the pool's.
#[verifier::opaque]
pub open spec fn paged_types(x: PoolWithTables) -> bool {
    &&& x.pool.element is U8 || x.pool.element is U16 || x.pool.element is U32
    &&& width(x.format) == width(x.pool.element)
    &&& if x.powers is None {
        float_format(x.format)
    } else {
        x.format is U8 && x.pool.element is U8
    }
    &&& 0 < x.page <= u64::MAX && 0 <= x.pages <= u64::MAX && x.dim <= u64::MAX
    &&& x.dim == x.heads * x.head && 0 < x.heads <= u64::MAX && 0 < x.head <= u64::MAX
    &&& 0 < x.requests < u64::MAX && 0 <= x.listed <= u64::MAX && 0 <= x.half
    &&& if x.plain {
        x.heads == 1 && (x.half + 1) * x.dim <= x.line <= u64::MAX
    } else {
        x.half < 2 && x.line == 2 * x.dim
    }
    &&& x.window matches Some(w) ==> 0 < w.size
    &&& !float_format(x.table.element) && !float_format(x.lens.element) && !float_format(
        x.starts.element,
    )
}

/// The pool's shape.
// verus-lint: allow(no-new-open-spec): one shape, which each step's proof names
pub open spec fn pool_shape(x: PoolWithTables) -> Seq<u64> {
    if x.plain {
        seq![x.pages as u64, x.page as u64, x.line as u64]
    } else {
        seq![x.pages as u64, x.page as u64, 2, x.heads as u64, x.head as u64]
    }
}

/// **The program has the pool and the tables on chip `c`**, whole and in their order.
#[verifier::opaque]
pub open spec fn holds_pool(u: Lowered, x: PoolWithTables, v: PagedValues, c: int) -> bool {
    let whole = |shape: Seq<u64>| |i: HloIndex| flat(shape, i);
    let lists = seq![x.requests as u64, x.listed as u64];
    let (lens, starts) = (seq![x.requests as u64], seq![(x.requests + 1) as u64]);
    &&& numbers_of(v.pool, u, x.pool, c, pool_shape(x), whole(pool_shape(x)))
    &&& numbers_of(v.table, u, x.table, c, lists, whole(lists))
    &&& numbers_of(v.lens, u, x.lens, c, lens, whole(lens))
    &&& numbers_of(v.starts, u, x.starts, c, starts, whole(starts))
}

/// **The tables of each launch fit**: they are whole and in order, an item is a row of the request
/// that `of` names, that
/// request's first row and its number of old positions are not negative, the row sees from one of
/// them on or from the step's own rows, and each of these is on a page that the table lists and the
/// pool has.
#[verifier::opaque]
pub open spec fn tables_fit(u: Lowered, x: PoolWithTables, of: RequestOf) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            let q = of(u.start(r), i);
            &&& r.args.base.contains_key(x.pool.buffer) && x.sound(r.m0, r.args)
            &&& x.is_row(r.m0, r.args, i, q)
            &&& 0 <= x.first(r.m0, r.args, q)
            &&& 0 <= x.from(r.m0, r.args, i, q) <= x.had(r.m0, r.args, q) <= x.listed * x.page
            &&& forall|j: int|
                0 <= j < x.had(r.m0, r.args, q) ==> 0 <= #[trigger] x.page_at(r.m0, r.args, q, j)
                    < x.pages
        }
}

/// The places in one row and in two dimensions.
pub(crate) proof fn lemma_flat_small(a: u64, b: u64, i: int, j: int)
    ensures
        flat(seq![a], seq![i]) == i,
        flat(seq![a, b], seq![i, j]) == i * b + j,
{
    reveal_with_fuel(flat, 3);
    assert(seq![a].drop_last() =~= Seq::<u64>::empty() && seq![i].drop_last() =~= Seq::<
        int,
    >::empty());
    assert(seq![a, b].drop_last() =~= seq![a] && seq![i, j].drop_last() =~= seq![i]);
}

/// The place of a number of a line.
proof fn lemma_flat_line(s: Seq<u64>, i: HloIndex)
    requires
        s.len() == 3 && i.len() == 3,
    ensures
        flat(s, i) == (i[0] * s[1] + i[1]) * s[2] + i[2],
{
    let (s2, i2) = (s.drop_last(), i.drop_last());
    assert(s2 =~= seq![s[0], s[1]] && i2 =~= seq![i[0], i[1]]);
    lemma_flat_small(s[0], s[1], i[0], i[1]);
    reveal_with_fuel(flat, 2);
}

/// Number `e` of the run is one of the line, and its element is the number's place.
proof fn lemma_plain_element(x: PoolWithTables, page: int, j: int, e: int)
    requires
        paged_types(x) && x.plain && 0 <= page < x.pages && 0 <= j % x.page < x.page,
        0 <= e < x.dim,
    ensures
        inside(pool_shape(x), x.element(page, j, e)),
        flat(pool_shape(x), x.element(page, j, e)) == (page * x.page + j % x.page) * x.line + x.half
            * x.dim + e,
{
    reveal(paged_types);
    lemma_mul_is_distributive_add_other_way(x.dim as int, x.half, 1);
    vstd::arithmetic::mul::lemma_mul_nonnegative(x.half, x.dim as int);
    lemma_flat_line(pool_shape(x), x.element(page, j, e));
    reveal(inside);
}

/// The place of an element of the pool, its head and the number there taken as one number of the
/// key or of the value.
proof fn lemma_flat_pool(s: Seq<u64>, i: HloIndex)
    requires
        s.len() == 5 && i.len() == 5,
    ensures
        flat(s, i) == ((i[0] * s[1] + i[1]) * s[2] + i[2]) * (s[3] * s[4]) + (i[3] * s[4] + i[4]),
{
    let (s4, i4) = (s.drop_last(), i.drop_last());
    let (s3, i3) = (s4.drop_last(), i4.drop_last());
    let (s2, i2) = (s3.drop_last(), i3.drop_last());
    assert(s2 =~= seq![s[0], s[1]] && i2 =~= seq![i[0], i[1]]);
    lemma_flat_small(s[0], s[1], i[0], i[1]);
    assert(flat(s3, i3) == flat(s2, i2) * s[2] + i[2]);
    let of = flat(s3, i3);
    assert(flat(s4, i4) == of * s[3] + i[3]);
    assert(flat(s, i) == flat(s4, i4) * s[4] + i[4]);
    lemma_mul_is_distributive_add_other_way(s[4] as int, of * s[3], i[3]);
    lemma_mul_is_associative(of, s[3] as int, s[4] as int);
}

/// Number `e` of a key is number `e % head` of head `e / head`.
proof fn lemma_in_head(x: PoolWithTables, e: int)
    requires
        x.dim == x.heads * x.head && 0 < x.head && 0 <= e < x.dim,
    ensures
        0 <= e / x.head < x.heads && 0 <= e % x.head < x.head,
        e == (e / x.head) * x.head + e % x.head,
{
    lemma_fundamental_div_mod(e, x.head);
    lemma_mod_bound(e, x.head);
    lemma_div_pos_is_pos(e, x.head);
    lemma_mul_is_commutative(x.heads, x.head);
    lemma_multiply_divide_lt(e, x.head, x.heads);
    lemma_mul_is_commutative(x.head, e / x.head);
}

/// A row's position is on one of the pages that the table lists.
pub(crate) proof fn lemma_page_listed(x: PoolWithTables, had: int, j: int)
    requires
        0 < x.page && 0 <= j < had <= x.listed * x.page,
    ensures
        0 <= j / x.page < x.listed && 0 <= j % x.page < x.page,
{
    lemma_fundamental_div_mod(j, x.page);
    lemma_mod_bound(j, x.page);
    lemma_div_pos_is_pos(j, x.page);
    lemma_mul_is_commutative(x.listed, x.page);
    lemma_multiply_divide_lt(j, x.page, x.listed);
}

/// The program's tables say what the contract's words say.
pub(crate) proof fn lemma_tables(
    u: Lowered,
    x: PoolWithTables,
    v: PagedValues,
    c: int,
    r: ProgramLaunch,
    q: int,
)
    requires
        holds_pool(u, x, v, c) && paged_types(x),
        u.happened(r),
        0 <= q < x.requests,
    ensures
        entry_of(v.starts, u.start(r), c, seq![q]) == x.first(r.m0, r.args, q),
        v.had(u.start(r), c, q) == x.had(r.m0, r.args, q),
        forall|i: int|
            (v.of)(u.start(r), i) == q ==> #[trigger] v.sees(x, u.start(r), c, i) == x.sees(
                r.m0,
                r.args,
                i,
                q,
            ),
        forall|i: int|
            (v.of)(u.start(r), i) == q ==> #[trigger] v.from(x, u.start(r), c, i) == x.from(
                r.m0,
                r.args,
                i,
                q,
            ),
{
    reveal(holds_pool);
    reveal(paged_types);
    reveal(numbers_of);
    reveal(inside);
    let (lens, starts) = (seq![x.requests as u64], seq![(x.requests + 1) as u64]);
    lemma_flat_small(lens[0], 0, q, 0);
    lemma_flat_small(starts[0], 0, q, 0);
    lemma_flat_small(starts[0], 0, q + 1, 0);
    assert(inside(lens, seq![q]) && inside(starts, seq![q]) && inside(starts, seq![q + 1]));
}

/// Page `p` of the list of request `q`, as the contract reads it.
pub(crate) proof fn lemma_table_word(
    u: Lowered,
    x: PoolWithTables,
    v: PagedValues,
    c: int,
    r: ProgramLaunch,
    q: int,
    p: int,
)
    requires
        holds_pool(u, x, v, c) && paged_types(x),
        u.happened(r),
        0 <= q < x.requests && 0 <= p < x.listed,
    ensures
        entry_of(v.table, u.start(r), c, seq![q, p]) == word_of(
            x.table,
            r.m0,
            r.args,
            q * x.listed + p,
        ),
{
    reveal(holds_pool);
    reveal(paged_types);
    reveal(numbers_of);
    reveal(inside);
    let lists = seq![x.requests as u64, x.listed as u64];
    lemma_flat_small(lists[0], lists[1], q, p);
    assert(inside(lists, seq![q, p]));
}

/// The same of a key or a value by its heads.
proof fn lemma_paired_element(x: PoolWithTables, page: int, j: int, e: int)
    requires
        paged_types(x) && !x.plain && 0 <= page < x.pages && 0 <= j % x.page < x.page,
        0 <= e < x.dim,
    ensures
        inside(pool_shape(x), x.element(page, j, e)),
        flat(pool_shape(x), x.element(page, j, e)) == (page * x.page + j % x.page) * x.line + x.half
            * x.dim + e,
{
    let (shape, i) = (pool_shape(x), x.element(page, j, e));
    reveal(paged_types);
    lemma_in_head(x, e);
    lemma_flat_pool(shape, i);
    assert(inside(shape, i)) by {
        reveal(inside);
    }
    assert(shape[1] == x.page && shape[2] == 2 && shape[3] == x.heads && shape[4] == x.head);
    assert(i[3] * shape[4] + i[4] == e && shape[3] * shape[4] == x.dim);
    let at = page * x.page + j % x.page;
    lemma_mul_is_distributive_add_other_way(x.dim as int, at * 2, x.half);
    lemma_mul_is_associative(at, 2, x.dim as int);
}

/// One number of the pool, by its bits: what the contract reads there, where it is a number.
pub(crate) proof fn lemma_kept(
    u: Lowered,
    x: PoolWithTables,
    v: PagedValues,
    c: int,
    r: ProgramLaunch,
    at: (int, int, int),
)
    requires
        holds_pool(u, x, v, c) && paged_types(x),
        u.happened(r),
        0 <= at.0 < x.requests,
        0 <= at.1 < x.had(r.m0, r.args, at.0) <= x.listed * x.page && 0 <= at.2 < x.dim,
        0 <= x.page_at(r.m0, r.args, at.0, at.1) < x.pages,
    ensures
        v.kept(x, u.start(r), c, at.0, at.1, at.2) == x.number_of(
            u.start(r),
            number_in(x.pool, u, r, x.number(r.m0, r.args, at.0, at.1, at.2)),
        ),
{
    let (q, j, e) = at;
    let w = u.start(r);
    let shape = pool_shape(x);
    reveal(paged_types);
    lemma_page_listed(x, x.had(r.m0, r.args, q), j);
    lemma_table_word(u, x, v, c, r, q, j / x.page);
    let page = entry_of(v.table, w, c, seq![q, j / x.page]);
    assert(page == x.page_at(r.m0, r.args, q, j));
    let i = x.element(page, j, e);
    let n = x.number(r.m0, r.args, q, j, e);
    if x.plain {
        lemma_plain_element(x, page, j, e);
    } else {
        lemma_paired_element(x, page, j, e);
    }
    assert(inside(shape, i) && flat(shape, i) == n);
    assert(((v.pool)(w).at)(c, i) == number_in(x.pool, u, r, n)) by {
        reveal(holds_pool);
        reveal(numbers_of);
    }
}

/// **Where the contract reads a number in the pool, the program's integer there stands for it.**
pub(crate) proof fn lemma_number_shown(u: Lowered, r: ProgramLaunch, x: PoolWithTables, n: int)
    requires
        paged_types(x) && x.reads_right(u.rd),
        element_bytes(r.m0, x.pool.begins(r.args), x.pool.element, n) matches Some(b) && (
        u.rd.codecs.decode)(x.codec(u.rd), 0, seq![b]) is Finite,
    ensures
        x.number_of(u.start(r), number_in(x.pool, u, r, n)) == HloNum::Real(
            (u.rd.codecs.decode)(
                x.codec(u.rd),
                0,
                seq![element_bytes(r.m0, x.pool.begins(r.args), x.pool.element, n)->0],
            )->Finite_0,
        ),
{
    let b = element_bytes(r.m0, x.pool.begins(r.args), x.pool.element, n)->0;
    reveal(paged_types);
    assert(b.len() == width(x.pool.element));
    match x.powers {
        Some(c) => {
            let (bytes, own) = (seq![b], CellReading::Power);
            assert(own.cells() =~= seq![Element::U8]);
            let xs = Seq::new(1, |k: int| element_of(u.rd, own.cells()[k], bytes[k]));
            assert((u.rd.codecs.decode)(CodecId(c), 0, bytes) == own.number(xs)) by {
                reveal(reads_by);
                assert forall|k: int| 0 <= k < bytes.len() implies (#[trigger] bytes[k]).len()
                    == width(own.cells()[k]) by {}
            }
            assert(xs[0] == element_of(u.rd, Element::U8, b));
        },
        None => {
            let read = ArrayIn { buffer: x.pool.buffer, start: x.pool.start, element: x.format };
            lemma_as_float(u, r, x.pool, x.format, n);
            assert(read.begins(r.args) == x.pool.begins(r.args));
            assert(element_bytes(r.m0, read.begins(r.args), read.element, n) == Some(b));
        },
    }
}

// ---------------------------------------------------------------- The two sides are one
/// One number of an old row: what the program has is what the port shows.
proof fn lemma_one_number(
    u: Lowered,
    p: nat,
    x: PoolWithTables,
    v: PagedValues,
    c: int,
    r: ProgramLaunch,
    at: (int, int, int),
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs,
        shows_pool(u.k.inputs[p as int], u.rd, x),
        holds_pool(u, x, v, c) && paged_types(x) && tables_fit(u, x, v.of),
        u.happened(r) && u.item(r, at.0),
        port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p as int], at.0) is Some,
        0 <= at.1 < x.had(r.m0, r.args, (v.of)(u.start(r), at.0)) - x.from(
            r.m0,
            r.args,
            at.0,
            (v.of)(u.start(r), at.0),
        ) && 0 <= at.2 < x.dim,
    ensures
        v.kept(
            x,
            u.start(r),
            c,
            (v.of)(u.start(r), at.0),
            x.from(r.m0, r.args, at.0, (v.of)(u.start(r), at.0)) + at.1,
            at.2,
        ) == HloNum::Real(
            port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p as int], at.0)->0[at.1][at.2],
        ),
{
    let (i, j, e) = at;
    let (w, m, args, port, cx) = (u.start(r), r.m0, r.args, u.k.inputs[p as int], u.sem.codecs);
    let q = (v.of)(w, i);
    let k = x.from(m, args, i, q) + j;
    assert(args.base.contains_key(x.pool.buffer) && x.sound(m, args) && x.is_row(m, args, i, q) && 0
        <= x.from(m, args, i, q) && x.had(m, args, q) <= x.listed * x.page && 0 <= x.page_at(
        m,
        args,
        q,
        k,
    ) < x.pages) by {
        reveal(tables_fit);
    }
    assert(member_count(m, args, port, i) == x.had(m, args, q) - x.from(m, args, i, q)
        && member_len(args, port.view, i, j) == x.dim && x.reads_right(u.rd)) by {
        reveal(shows_pool);
    }
    lemma_kept(u, x, v, c, r, (q, k, e));
    lemma_shown(u.rd, m, args, port, x, (i, q, j, e));
    assert(member_tensor(cx, m, args, port, i, j) is Some);
    assert(elem_at(cx, m, args, port, i, j, e) matches Some(Scalar::Finite(_)));
    assert(width(x.format) == width(x.pool.element)) by {
        reveal(paged_types);
    }
    lemma_number_shown(u, r, x, x.number(m, args, q, k, e));
}

/// A list of numbers is the tensors that have the same numbers.
proof fn lemma_same_list(of: ListMeaning, (w, c, i): (RunStart, int, int), s: Seq<Tensor>, dim: nat)
    requires
        of(w, c, i).len() == s.len(),
        forall|j: int|
            0 <= j < s.len() ==> (#[trigger] of(w, c, i)[j]).len() == dim && s[j].len() == dim,
        forall|j: int, e: int|
            0 <= j < s.len() && 0 <= e < dim ==> #[trigger] of(w, c, i)[j].get(e) == HloNum::Real(
                s[j][e],
            ),
    ensures
        list_of(of(w, c, i)) == s,
{
    let l = of(w, c, i);
    reveal(list_of);
    assert forall|j: int| 0 <= j < l.len() implies list_of(l)[j] == s[j] by {
        assert(l[j].len() == dim);
        assert forall|e: int| 0 <= e < dim implies list_of(l)[j][e] == s[j][e] by {
            assert(l[j].get(e) == HloNum::Real(s[j][e]));
        }
        assert(list_of(l)[j] =~= s[j]);
    }
    assert(list_of(l) =~= s);
}

/// **The port's members are the program's old rows** (`port_lists`), as the format of the pool's
/// bits has them.
pub proof fn lemma_port_lists(u: Lowered, p: nat, x: PoolWithTables, v: PagedValues, c: int)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && x.powers is None,
        shows_pool(u.k.inputs[p as int], u.rd, x),
        holds_pool(u, x, v, c) && paged_types(x) && tables_fit(u, x, v.of),
    ensures
        u.port_lists(p as int, c, x.format, v.old_rows(x)),
{
    assert(float_format(x.format)) by {
        reveal(paged_types);
    }
    lemma_port_lists_as(u, p, x, v, c, x.format);
}

/// The same with a list of any float type: a number is that number in each.
pub proof fn lemma_port_lists_as(
    u: Lowered,
    p: nat,
    x: PoolWithTables,
    v: PagedValues,
    c: int,
    of: Element,
)
    requires
        float_format(of),
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs,
        shows_pool(u.k.inputs[p as int], u.rd, x),
        holds_pool(u, x, v, c) && paged_types(x) && tables_fit(u, x, v.of),
    ensures
        u.port_lists(p as int, c, of, v.old_rows(x)),
{
    reveal(Lowered::port_lists);
    let port = u.k.inputs[p as int];
    let cx = u.sem.codecs;
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let l = v.old_rows(x)(u.start(r), c, i);
        is_list(of, l) && item_inputs(cx, r.m0, r.args, u.k, i)->0[p as int] == list_of(l)
    } by {
        let (w, m, args) = (u.start(r), r.m0, r.args);
        let q = (v.of)(w, i);
        let had = x.had(m, args, q) - x.from(m, args, i, q);
        reveal(tables_fit);
        lemma_tables(u, x, v, c, r, q);
        assert(v.from(x, w, c, i) == x.from(m, args, i, q));
        let l = v.old_rows(x)(w, c, i);
        let shown = port_tensors(cx, m, args, port, i);
        assert(shown is Some);
        assert(member_count(m, args, port, i) == had && forall|j: int| #[trigger]
            member_len(args, port.view, i, j) == x.dim) by {
            reveal(shows_pool);
        }
        assert(l.len() == had && shown->0.len() == had);
        assert forall|j: int, e: int| 0 <= j < had && 0 <= e < x.dim implies #[trigger] l[j].get(e)
            == HloNum::Real(shown->0[j][e]) by {
            lemma_one_number(u, p, x, v, c, r, (i, j, e));
        }
        assert(is_list(of, l)) by {
            reveal(is_list);
        }
        assert forall|j: int| 0 <= j < had implies (#[trigger] l[j]).len() == x.dim
            && shown->0[j].len() == x.dim by {
            assert(member_tensor(cx, m, args, port, i, j) is Some);
        }
        lemma_same_list(v.old_rows(x), (w, c, i), shown->0, x.dim);
    }
}

/// **The count is the port's members and the request's rows of this call that the row sees**
/// (`counts_from`).
pub proof fn lemma_counts_from(
    u: Lowered,
    p: nat,
    count: Affine,
    x: PoolWithTables,
    v: PagedValues,
    c: int,
)
    requires
        p < u.k.inputs.len(),
        shows_pool(u.k.inputs[p as int], u.rd, x) && counts_own_rows(u.k, p, count, x),
        holds_pool(u, x, v, c) && paged_types(x) && tables_fit(u, x, v.of),
    ensures
        u.counts_from(p, count, v.own_from(x, c)),
{
    reveal(Lowered::counts_from);
    assert(x.window matches Some(w) ==> 0 < w.size) by {
        reveal(paged_types);
    }
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let had = member_count(r.m0, r.args, u.k.inputs[p as int], i);
        let from = v.own_from(x, c)(u.start(r), i);
        0 <= from <= i && carry_eval(r.m0, r.args, u.k, p, count, i) == Some(had + (i + 1 - from))
    } by {
        let q = (v.of)(u.start(r), i);
        reveal(tables_fit);
        assert(x.is_row(r.m0, r.args, i, q));
        lemma_tables(u, x, v, c, r, q);
        reveal(shows_pool);
        reveal(counts_own_rows);
    }
}

/// **No row's window begins behind its request's old positions**, in any launch: so where no step
/// has more rows than the window.
#[verifier::opaque]
pub open spec fn none_behind(u: Lowered, x: PoolWithTables, of: RequestOf) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            let q = of(u.start(r), i);
            x.sees(r.m0, r.args, i, q) <= x.had(r.m0, r.args, q)
        }
}

/// Then a row sees each row of its request in this call up to its own.
pub proof fn lemma_counts_all(
    u: Lowered,
    p: nat,
    count: Affine,
    x: PoolWithTables,
    v: PagedValues,
    c: int,
)
    requires
        p < u.k.inputs.len(),
        shows_pool(u.k.inputs[p as int], u.rd, x) && counts_own_rows(u.k, p, count, x),
        holds_pool(u, x, v, c) && paged_types(x) && tables_fit(u, x, v.of),
        none_behind(u, x, v.of),
    ensures
        u.counts_from(p, count, v.first(c)),
{
    lemma_counts_from(u, p, count, x, v, c);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) implies v.first(c)(u.start(r), i) == v.own_from(
        x,
        c,
    )(u.start(r), i) by {
        let q = (v.of)(u.start(r), i);
        reveal(tables_fit);
        lemma_tables(u, x, v, c, r, q);
        reveal(none_behind);
        assert(x.sees(r.m0, r.args, i, q) <= x.had(r.m0, r.args, q));
    }
    reveal(Lowered::counts_from);
}

/// The call's tables and the store's pool are the ones above, for one key head: what the two proofs
/// below ask.
#[verifier::opaque]
pub open spec fn one_set_of(
    y: ReadAfterStore,
    w: RunStart,
    x: PoolWithTables,
    v: PagedValues,
) -> bool {
    &&& y.call.xs.len() == 5 && y.call.xs[2] == (v.table)(w) && y.call.xs[3] == (v.lens)(w)
        && y.call.xs[4] == (v.starts)(w)
    &&& (y.from.pool)(w) == (v.pool)(w)
    &&& y.call.z.page == x.page && y.call.z.dim == x.dim && x.heads == 1 && x.head == x.dim
    &&& x.pool.element is U16 && x.format is Bf16 && x.powers is None && !x.plain
}

/// One number at any position that a request had before the call, seen or not.
pub(crate) proof fn lemma_one_old(
    y: ReadAfterStore,
    w: RunStart,
    x: PoolWithTables,
    v: PagedValues,
    (r, j, e): (int, int, int),
)
    requires
        one_set_of(y, w, x, v),
        j < y.had(r) && 0 <= e < x.dim,
    ensures
        v.kept(x, w, y.call.chip, r, j, e) == y.member(w, r, x.half, j, e),
{
    reveal(ReadAfterStore::member);
    let c = y.call.chip;
    reveal(one_set_of);
    assert(entry_of(v.table, w, c, seq![r, j / x.page]) == y.call.listed(r, j / x.page));
    lemma_small_mod(e as nat, x.head as nat);
    lemma_basic_div(e, x.head);
    let here = x.element(y.call.listed(r, j / x.page), j, e);
    let there = seq![y.call.listed(r, j / y.call.z.page), j % y.call.z.page, x.half, 0, e];
    assert(here =~= there);
    assert(x.pool.element == Element::U16 && x.format == Element::Bf16);
    let bits = ((v.pool)(w).at)(c, here);
    assert(v.kept(x, w, c, r, j, e) == rebitten(w.decode, bits, Element::U16, Element::Bf16));
    assert(y.member(w, r, x.half, j, e) == rebitten(w.decode, bits, Element::U16, Element::Bf16));
}

/// **These are the old rows that the attention is to read** (`old_rows_are`): the call's tables and
/// the store's pool are the ones above.
pub proof fn lemma_old_rows_are(
    y: ReadAfterStore,
    w: RunStart,
    x: PoolWithTables,
    v: PagedValues,
    t: int,
)
    requires
        one_set_of(y, w, x, v),
        v.from(x, w, y.call.chip, t) <= y.had((v.of)(w, t)),
    ensures
        old_rows_are(v.old_rows(x), y, w, t, (v.of)(w, t), x.half, v.from(x, w, y.call.chip, t)),
{
    reveal(ReadAfterStore::member);
    let (c, r) = (y.call.chip, (v.of)(w, t));
    let from = v.from(x, w, c, t);
    reveal(one_set_of);
    reveal(old_rows_are);
    let (mine, theirs) = (
        v.old_rows(x)(w, c, t),
        members_from(y, w, (r, x.half), (from, y.had(r))),
    );
    assert(v.had(w, c, r) == y.had(r));
    assert forall|j: int| 0 <= j < mine.len() implies mine[j] == theirs[j] by {
        assert forall|e: int| 0 <= e < x.dim implies mine[j].get(e) == theirs[j].get(e) by {
            assert(mine[j].get(e) == v.kept(x, w, c, r, from + j, e));
            assert(theirs[j].get(e) == y.member(w, r, x.half, from + j, e));
            lemma_one_old(y, w, x, v, (r, from + j, e));
        }
        assert(mine[j] =~= theirs[j]);
    }
    assert(mine =~= theirs);
}

} // verus!
