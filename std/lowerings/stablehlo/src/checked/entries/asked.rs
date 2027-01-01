//! **What a contract asks of its launch makes the entries' tables right** (`check_entries_asked`):
//! whose the rows are, that each page listed is one of the pool, how long the requests are, and how
//! many blocks are closed at each row. So a row's number of closed blocks is the quotient of its
//! positions by the block's length, its list has room for so many entries, and a text that reads
//! them reads no other request's and no entry that is not there.
use super::super::asked::No;
#[cfg(verus_keep_ghost)]
use super::super::attended::{
    said::word,
    step::{lengths_stand, pages_stand, rows_stand},
};
use super::super::attended::step::{asks_lengths, asks_rows, finds_pages, TablesSeen};
use super::super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::super::closed::{before_are, blocks_closed, closed_are, counts_on, is_row_of, seen_at};
use super::super::closed::{asks_closed, ClosedSeen};
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::lemma_param;
use super::EntriesSeen;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::element_bytes, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{entries_shown::EntryTables, last_rows::lemma_line_inside, paged_port::word_of};
use coral_plan_schema::data::AssertWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::ints_hold, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_is_ordered, lemma_div_multiples_vanish, lemma_div_pos_is_pos},
    mul::{lemma_mul_is_associative, lemma_mul_is_commutative},
};
use vstd::prelude::*;

verus! {

/// What the facts name beside the tables of the entries: the lengths of the requests, the number of
/// the launch that says how many pages are live, and the closed blocks of each request before the
/// step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AskedBeside {
    /// How many positions each request has, this step's rows among them.
    pub lens: Lies,
    /// Which number of the launch says how many pages are live.
    pub pages: u64,
    /// How many blocks each request had closed before the step.
    pub before: Lies,
    /// The positions of a block.
    pub block: u64,
    /// The rows that the table of closed blocks has.
    pub rows: u64,
}

/// The tables in the words of a step: a page of entries is one of `page` blocks of positions. No
/// slot is asked about.
pub(crate) open spec fn as_step(t: EntriesSeen, b: AskedBeside) -> TablesSeen {
    TablesSeen {
        lens: b.lens,
        starts: t.starts,
        table: t.table,
        slots: t.closed,
        rows: t.rows,
        served: t.served,
        pages: b.pages,
        requests: t.requests,
        listed: t.listed,
        page: (t.page * b.block) as u64,
    }
}

/// The closed blocks in the words of their own check.
pub(crate) open spec fn as_closed(t: EntriesSeen, b: AskedBeside) -> ClosedSeen {
    ClosedSeen { up_to: t.closed, before: b.before, block: b.block, rows: b.rows }
}

/// A launch that serves no more than the tables have room for.
pub(crate) open spec fn has_room(t: EntriesSeen, b: AskedBeside, args: Args) -> bool {
    &&& counts_on(as_step(t, b), args) && as_step(t, b).on(args) <= t.requests
    &&& TablesSeen::number(b.pages, args) <= t.pages
}

/// **What the facts say of the tables in one launch**: whose the rows are, how long the requests
/// are, that their pages are the pool's, and that both tables of counts are the closed blocks.
pub(crate) open spec fn all_stand((t, b): (EntriesSeen, AskedBeside), m: Mem, args: Args) -> bool {
    let (s, c) = (as_step(t, b), as_closed(t, b));
    &&& rows_stand(s, m, args) && lengths_stand(s, m, args) && pages_stand(s, m, args)
    &&& closed_are(s, c, m, args) && before_are(s, c, m, args)
}

/// A row's closed blocks are no fewer than none, and its list has room for them.
proof fn lemma_closed_in_list(
    (t, b): (EntriesSeen, AskedBeside),
    m: Mem,
    args: Args,
    (i, r): (int, int),
)
    requires
        0 < b.block && t.page * b.block <= u64::MAX && has_room(t, b, args),
        rows_stand(as_step(t, b), m, args) && lengths_stand(as_step(t, b), m, args),
        closed_are(as_step(t, b), as_closed(t, b), m, args),
        t.tables().has_row(m, args, i, r),
    ensures
        word(t.closed.array(), m, args, i) matches Some(k) && 0 <= k <= t.listed * t.page,
{
    let (s, c) = (as_step(t, b), as_closed(t, b));
    lemma_param(t.rows, args, Seq::empty());
    lemma_param(t.served, args, Seq::empty());
    assert(s.first(m, args, r) is Some && s.first(m, args, r + 1) is Some) by {
        reveal(rows_stand);
    }
    assert(is_row_of(s, m, args, (i, r)));
    let n = seen_at(s, m, args, (i, r));
    assert(word(c.up_to.array(), m, args, i) == Some(n / b.block as int)) by {
        reveal(closed_are);
        assert(s.first(m, args, r) is Some);
    }
    assert(0 <= n <= t.listed * (t.page * b.block)) by {
        reveal(lengths_stand);
        assert(s.len(m, args, r) is Some && 0 <= s.had(m, args, r));
    }
    let (room, block) = (t.listed * t.page, b.block as int);
    lemma_mul_is_associative(t.listed as int, t.page as int, block);
    lemma_mul_is_commutative(room, block);
    lemma_div_pos_is_pos(n, block);
    lemma_div_is_ordered(n, block * room, block);
    lemma_div_multiples_vanish(room, block);
}

/// The word of a first row is there, and no more than the next one.
proof fn lemma_starts_there((t, b): (EntriesSeen, AskedBeside), m: Mem, args: Args, r: int)
    requires
        0 <= r <= t.requests && rows_stand(as_step(t, b), m, args),
    ensures
        args.base.contains_key(t.tables().starts.buffer),
        element_bytes(m, t.tables().starts.begins(args), t.tables().starts.element, r) is Some,
        r < t.requests ==> word_of(t.tables().starts, m, args, r) <= word_of(
            t.tables().starts,
            m,
            args,
            r + 1,
        ),
{
    let s = as_step(t, b);
    reveal(rows_stand);
    assert(s.first(m, args, r) is Some);
}

/// Word `p` of a request's list is there, and names a page of the pool.
proof fn lemma_page_there(
    (t, b): (EntriesSeen, AskedBeside),
    m: Mem,
    args: Args,
    (r, p): (int, int),
)
    requires
        0 <= r < t.requests && 0 <= p < t.listed && has_room(t, b, args),
        pages_stand(as_step(t, b), m, args),
    ensures
        args.base.contains_key(t.tables().table.buffer),
        t.tables().names_page(m, args, r, p),
{
    lemma_line_inside(r, p, t.requests as int, t.listed as int);
    reveal(pages_stand);
    assert(as_step(t, b).listing(m, args, r * t.listed + p) is Some);
}

/// The facts make the tables whole and in order.
proof fn lemma_entries_sound((t, b): (EntriesSeen, AskedBeside), m: Mem, args: Args)
    requires
        0 < t.requests && 0 < t.listed && 0 < b.block && t.page * b.block <= u64::MAX,
        has_room(t, b, args),
        rows_stand(as_step(t, b), m, args) && lengths_stand(as_step(t, b), m, args),
        pages_stand(as_step(t, b), m, args),
        closed_are(as_step(t, b), as_closed(t, b), m, args),
    ensures
        t.tables().sound(m, args),
{
    hide(element_bytes);
    hide(word_of);
    hide(EntryTables::has_row);
    hide(EntryTables::names_page);
    let own = t.tables();
    lemma_starts_there((t, b), m, args, 0);
    lemma_page_there((t, b), m, args, (0, 0));
    assert forall|n: int| 0 <= n <= t.requests implies (#[trigger] element_bytes(
        m,
        own.starts.begins(args),
        own.starts.element,
        n,
    )) is Some by {
        lemma_starts_there((t, b), m, args, n);
    }
    assert forall|r: int| 0 <= r < t.requests implies #[trigger] word_of(own.starts, m, args, r)
        <= word_of(own.starts, m, args, r + 1) by {
        lemma_starts_there((t, b), m, args, r);
    }
    assert forall|r: int, p: int|
        own.is_live(args, r) && 0 <= p < t.listed implies #[trigger] own.names_page(
        m,
        args,
        r,
        p,
    ) by {
        lemma_page_there((t, b), m, args, (r, p));
    }
    assert forall|i: int, r: int| #[trigger] own.has_row(m, args, i, r) implies {
        &&& args.base.contains_key(own.closed.buffer)
        &&& element_bytes(m, own.closed.begins(args), own.closed.element, i) is Some
        &&& 0 <= word_of(own.closed, m, args, i) <= t.listed * t.page
    } by {
        lemma_closed_there((t, b), m, args, (i, r));
    }
    reveal(EntryTables::sound);
}

/// The word of a row's closed blocks is there, and its list has room for them.
proof fn lemma_closed_there(
    (t, b): (EntriesSeen, AskedBeside),
    m: Mem,
    args: Args,
    (i, r): (int, int),
)
    requires
        0 < b.block && t.page * b.block <= u64::MAX && has_room(t, b, args),
        rows_stand(as_step(t, b), m, args) && lengths_stand(as_step(t, b), m, args),
        closed_are(as_step(t, b), as_closed(t, b), m, args),
        t.tables().has_row(m, args, i, r),
    ensures
        args.base.contains_key(t.tables().closed.buffer),
        element_bytes(m, t.tables().closed.begins(args), t.tables().closed.element, i) is Some,
        0 <= word_of(t.tables().closed, m, args, i) <= t.listed * t.page,
{
    lemma_closed_in_list((t, b), m, args, (i, r));
}

/// **Whether the contract asks of its launch what makes the tables of the entries right.**
///
/// # Errors
/// What it does not say, by its name.
pub(crate) fn check_entries_asked(facts: &Vec<AssertWire>, t: &EntriesSeen, b: &AskedBeside) -> (r:
    Result<(), No>)
    ensures
        r is Ok ==> 0 < b.block && t.page * b.block <= u64::MAX && forall|m: Mem, args: Args|
         #[trigger]
            ints_hold(read_asserts(facts@), m, args) && has_room(*t, *b, args) ==> t.tables().sound(
                m,
                args,
            ) && all_stand((*t, *b), m, args),
{
    let most = i64::MAX as u64;
    let (page, longest) = match t.page.checked_mul(b.block) {
        Some(page) if 0 < page && page < most && 0 < t.listed && t.listed < most && 0 < t.requests
            && t.requests < most => match t.listed.checked_mul(page) {
            Some(n) if n <= most => (page, n as i64),
            _ => return Err("entries of more positions than a contract counts"),
        },
        _ => return Err("entries of a size that no step has"),
    };
    let s = TablesSeen {
        lens: b.lens,
        starts: t.starts,
        table: t.table,
        slots: t.closed,
        rows: t.rows,
        served: t.served,
        pages: b.pages,
        requests: t.requests,
        listed: t.listed,
        page,
    };
    let c = ClosedSeen { up_to: t.closed, before: b.before, block: b.block, rows: b.rows };
    if !asks_rows(facts, &s) {
        return Err("a contract that does not say which rows are whose");
    }
    if !finds_pages(facts, &s) {
        return Err("a contract that does not say that the entries' pages are the pool's");
    }
    if !asks_lengths(facts, &s, None, longest) {
        return Err("a contract that does not say how long the requests are");
    }
    asks_closed(facts, &s, &c)?;
    proof {
        assert(s == as_step(*t, *b) && c == as_closed(*t, *b));
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && has_room(
                *t,
                *b,
                args,
            ) implies t.tables().sound(m, args) && all_stand((*t, *b), m, args) by {
            assert(closed_are(s, c, m, args) && before_are(s, c, m, args)) by {
                reveal(blocks_closed);
            }
            lemma_entries_sound((*t, *b), m, args);
        }
    }
    Ok(())
}

} // verus!
