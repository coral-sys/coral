//! **The entries that a request had before the step, and those of the step behind them**: an
//! operand of a unit that makes, stores and reads entries in one launch. Its port shows the first
//! entries of the row's request, as many as were closed before the step (`check_before_port`); a
//! word of the request says how many, and a block's guard is that the request had all its
//! positions then. Behind them stand the rows of a node, one block apart, up to as many entries as
//! blocks are closed at the row (`check_goes_on`).
//!
//! How many old entries a row has, and which row made its last one, the contract says by the
//! requests' lengths. A program may have no lengths. So both are handed in here as functions of
//! the program's own values, and `counts_told` is what they have to be in each launch.
use super::super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::super::attended::{
    said::word,
    step::{lengths_stand, rows_stand},
};
#[cfg(verus_keep_ghost)]
use super::super::closed::{before_are, closed_are, is_row_of, seen_at};
#[cfg(verus_keep_ghost)]
use super::super::paged::terms::lemma_six;
use super::super::paged::{names_pinned_alone, terms::Six};
use super::super::ports::has_format;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{coordinate, lemma_param};
#[cfg(verus_keep_ghost)]
use super::super::read_lines::run_of_lines;
#[cfg(verus_keep_ghost)]
use super::super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use super::asked::{all_stand, as_closed, as_step, has_room};
use super::asked::AskedBeside;
use super::words::{is_three, TableWord};
#[cfg(verus_keep_ghost)]
use super::words::says_three;
use super::{
    check_entries_frame, check_entries_pin, condition_of, is_one, EntriesSeen, OneWord, RunSeen,
    OTHER_FORMAT,
};
use super::super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::{
    condition, frame_view, lemma_guard_is, lemma_port_guards, lemma_view_of, lemma_words_there,
    says,
};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, wire::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::number_in,
    compose::*,
    entries_shown::*,
    first_entries::*,
    lists::*,
    lists_by::*,
    pages_shown::*,
    paged_port::{word_of, RequestOf},
    rows::{ListMeaning, OperandMeaning},
};
use coral_plan_schema::data::{AffineWire, OwnItemsWire, PortWire};
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::{kernel_contract::*, memory::*},
    model::eval::CodecId,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_is_ordered, lemma_div_multiples_vanish, lemma_div_pos_is_pos,
        lemma_fundamental_div_mod, lemma_mod_bound,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_is_distributive_sub, lemma_mul_unary_negation,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the port shows
/// How many positions request `r` had before the step.
pub(crate) open spec fn had_before(
    (t, b): (EntriesSeen, AskedBeside),
    (m, args): (Mem, Args),
    r: int,
) -> int {
    let starts = t.starts.array();
    word_of(b.lens.array(), m, args, r) - word_of(starts, m, args, r + 1) + word_of(
        starts,
        m,
        args,
        r,
    )
}

/// The words of a live request are there, and the number of its old blocks is that of the whole
/// blocks that it had, no more than its list has room for.
pub(crate) open spec fn old_ones_counted(
    (t, b): (EntriesSeen, AskedBeside),
    (m, args): (Mem, Args),
    r: int,
) -> bool {
    let (lens, before) = (b.lens.array(), b.before.array());
    let (n, had) = (word_of(before, m, args, r), had_before((t, b), (m, args), r));
    &&& args.base.contains_key(lens.buffer) && element_bytes(
        m,
        lens.begins(args),
        lens.element,
        r,
    ) is Some
    &&& args.base.contains_key(before.buffer) && element_bytes(
        m,
        before.begins(args),
        before.element,
        r,
    ) is Some
    &&& 0 <= n <= t.listed * t.page && b.block * n <= had < b.block * n + b.block
}

/// The tables of a launch are whole, for the old entries too.
#[verifier::opaque]
pub(crate) open spec fn sound_before(
    (t, b): (EntriesSeen, AskedBeside),
    m: Mem,
    args: Args,
) -> bool {
    &&& t.tables().sound(m, args)
    &&& forall|r: int|
        t.tables().is_live(args, r) ==> #[trigger] old_ones_counted((t, b), (m, args), r)
}

/// **The entries from before the step**, as a port shows a run of them.
pub(crate) open spec fn shown_before(
    (t, b): (EntriesSeen, AskedBeside),
    x: EntryRun,
    codec: CodecId,
) -> PagesShown {
    PagesShown {
        until: |m: Mem, args: Args, i: int, r: int| word_of(b.before.array(), m, args, r),
        sound: |m: Mem, args: Args| sound_before((t, b), m, args),
        ..t.tables().shown(x, codec)
    }
}

/// Such tables keep the law of what is shown.
proof fn lemma_before_lawful((t, b): (EntriesSeen, AskedBeside), x: EntryRun, codec: CodecId)
    requires
        0 < t.page,
    ensures
        shown_before((t, b), x, codec).lawful(),
{
    let s = shown_before((t, b), x, codec);
    lemma_entries_lawful(t.tables(), x, codec);
    reveal(PagesShown::lawful);
    vstd::arithmetic::mul::lemma_mul_nonnegative(t.listed as int, t.page as int);
    assert forall|m: Mem, args: Args, r: int| (s.sound)(m, args) && 0 <= r < s.requests implies (
    #[trigger] (s.first)(m, args, r)) <= (s.first)(m, args, r + 1) by {
        reveal(sound_before);
        let own = t.tables().shown(x, codec);
        assert((own.sound)(m, args) && (own.first)(m, args, r) <= (own.first)(m, args, r + 1));
    }
    assert forall|m: Mem, args: Args, i: int, r: int|
        (s.sound)(m, args) && #[trigger] s.is_row(m, args, i, r) implies {
        &&& 0 <= (s.from)(m, args, i, r)
        &&& (s.until)(m, args, i, r) <= s.listed * s.page
        &&& s.many(m, args, i, r) <= s.most
    } by {
        reveal(sound_before);
        assert(t.tables().is_live(args, r));
        assert(old_ones_counted((t, b), (m, args), r));
    }
}

/// **The facts make them whole.**
pub(crate) proof fn lemma_sound_before((t, b): (EntriesSeen, AskedBeside), m: Mem, args: Args)
    requires
        0 < b.block && t.page * b.block <= u64::MAX && has_room(t, b, args),
        t.tables().sound(m, args) && all_stand((t, b), m, args),
    ensures
        sound_before((t, b), m, args),
{
    let (s, c, block) = (as_step(t, b), as_closed(t, b), b.block as int);
    assert forall|r: int| t.tables().is_live(args, r) implies #[trigger] old_ones_counted(
        (t, b),
        (m, args),
        r,
    ) by {
        lemma_param(t.served, args, Seq::empty());
        let had = s.had(m, args, r);
        assert(s.len(m, args, r) is Some && s.first(m, args, r) is Some && s.first(
            m,
            args,
            r + 1,
        ) is Some && word(c.before.array(), m, args, r) == Some(had / block)) by {
            reveal(before_are);
        }
        assert(s.first(m, args, r)->0 <= s.first(m, args, r + 1)->0) by {
            reveal(rows_stand);
        }
        assert(0 <= had <= t.listed * (t.page * b.block)) by {
            reveal(lengths_stand);
        }
        assert(had == had_before((t, b), (m, args), r));
        let (room, n) = (t.listed * t.page, had / block);
        lemma_mul_is_associative(t.listed as int, t.page as int, block);
        lemma_mul_is_commutative(room, block);
        lemma_div_pos_is_pos(had, block);
        lemma_div_is_ordered(had, block * room, block);
        lemma_div_multiples_vanish(room, block);
        lemma_fundamental_div_mod(had, block);
        lemma_mod_bound(had, block);
    }
    reveal(sound_before);
}

// ---------------------------------------------------------------- The view's guards
/// So many factors of the member's number, and what stands alone.
spec fn room_factors(block: int) -> Six {
    Six { constant: (-block) as i64, d0: 0, d1: (-block) as i64, d2: 0, d3: 0, d4: 0, d5: 0 }
}

/// The three words of what a request had: its length, the next one's first row, and its own.
spec fn had_words((t, b): (EntriesSeen, AskedBeside)) -> (TableWord, TableWord, TableWord) {
    (
        TableWord { times: 1, at: b.lens, by: (3, 0) },
        TableWord { times: (-1) as i64, at: t.starts, by: (3, 1) },
        TableWord { times: 1, at: t.starts, by: (3, 0) },
    )
}

/// The guards are four of the five conditions ([`super::condition`]), and for the third that the
/// request had all positions of the member's block.
spec fn are_before(gs: Seq<AffineWire>, (t, b): (EntriesSeen, AskedBeside)) -> bool {
    &&& gs.len() == 5 && says(read_affine(gs[0]), condition(t, 0), 6) && says(
        read_affine(gs[1]),
        condition(t, 1),
        6,
    )
    &&& says_three(read_affine(gs[2]), room_factors(b.block as int), had_words((t, b)), 6)
    &&& says(read_affine(gs[3]), condition(t, 3), 6) && says(read_affine(gs[4]), condition(t, 4), 6)
}

/// The words of a live request's old positions are there.
proof fn lemma_had_there((t, b): (EntriesSeen, AskedBeside), (m, args): (Mem, Args), pt: Point)
    requires
        sound_before((t, b), m, args) && 4 <= pt.len() && t.tables().is_live(args, pt[3]),
    ensures
        ({
            let (x, y, z) = had_words((t, b));
            &&& x.known(m, args, pt) && y.known(m, args, pt) && z.known(m, args, pt)
            &&& x.adds(m, args, pt) + y.adds(m, args, pt) + z.adds(m, args, pt) == had_before(
                (t, b),
                (m, args),
                pt[3],
            )
        }),
        old_ones_counted((t, b), (m, args), pt[3]),
{
    reveal(sound_before);
    lemma_words_there(t.tables(), m, args, (pt[0], pt[3]));
    assert(old_ones_counted((t, b), (m, args), pt[3]));
}

/// A block lies whole below what there was just where its number is below that of whole blocks.
proof fn lemma_block_below(block: int, n: int, had: int, j: int)
    requires
        0 < block && block * n <= had < block * n + block,
    ensures
        0 <= had - block - block * j <==> j < n,
{
    lemma_mul_is_distributive_add(block, j, 1);
    lemma_mul_is_distributive_add(block, n, 1);
    lemma_mul_basics(block);
    lemma_mul_is_commutative(block, n);
    lemma_mul_is_commutative(block, j + 1);
    lemma_mul_is_commutative(block, n + 1);
    if j < n {
        lemma_mul_inequality(j + 1, n, block);
    } else {
        lemma_mul_inequality(n + 1, j + 1, block);
    }
}

/// The third guard's sum at a point.
proof fn lemma_room(
    a: Affine,
    (t, b): (EntriesSeen, AskedBeside),
    (m, args, pt): (Mem, Args, Point),
)
    requires
        says_three(a, room_factors(b.block as int), had_words((t, b)), 6) && pt.len() == 6,
        0 < b.block <= i32::MAX && sound_before((t, b), m, args) && t.tables().is_live(args, pt[3]),
    ensures
        eval_affine(m, args, pt, a) matches Some(v) && (0 <= v <==> pt[1] < word_of(
            b.before.array(),
            m,
            args,
            pt[3],
        )),
{
    let (block, f) = (b.block as int, room_factors(b.block as int));
    lemma_had_there((t, b), (m, args), pt);
    lemma_six(f, pt);
    lemma_mul_unary_negation(block, pt[1]);
    assert(coordinate(pt, 1) == pt[1] && f.at(pt) == -block - block * pt[1]);
    lemma_block_below(
        block,
        word_of(b.before.array(), m, args, pt[3]),
        had_before((t, b), (m, args), pt[3]),
        pt[1],
    );
    reveal(says_three);
}

/// The five together are that the member is an old entry of the row's request.
proof fn lemma_before_conditions(
    gs: Seq<AffineWire>,
    (t, b): (EntriesSeen, AskedBeside),
    (x, codec): (RunSeen, CodecId),
    (m, args, pt): (Mem, Args, Point),
)
    requires
        are_before(gs, (t, b)) && t.page <= i64::MAX && 0 < b.block <= i32::MAX && pt.len() == 6,
        sound_before((t, b), m, args) && shown_before((t, b), x.run(), codec).is_live(
            args,
            pt[0],
            pt[3],
        ),
    ensures
        guards_hold(m, args, pt, read_affines(gs)) <==> at_seen(
            shown_before((t, b), x.run(), codec),
            m,
            args,
            pt,
        ),
{
    let (own, all) = (t.tables(), read_affines(gs));
    assert(own.sound(m, args)) by {
        reveal(sound_before);
    }
    lemma_guard_is(gs, t, 0, (m, args, pt));
    lemma_guard_is(gs, t, 1, (m, args, pt));
    lemma_guard_is(gs, t, 3, (m, args, pt));
    lemma_guard_is(gs, t, 4, (m, args, pt));
    assert(all.len() == 5 && all[2] == read_affine(gs[2]));
    lemma_room(all[2], (t, b), (m, args, pt));
    let v = |k: int| eval_affine(m, args, pt, all[k]);
    if guards_hold(m, args, pt, all) {
        assert(v(0)->0 >= 0 && v(1)->0 >= 0 && v(2)->0 >= 0 && v(3)->0 >= 0 && v(4)->0 >= 0);
    }
    if at_seen(shown_before((t, b), x.run(), codec), m, args, pt) {
        assert forall|k: int|
            #![trigger eval_affine(m, args, pt, all[k])]
            0 <= k < all.len() implies match eval_affine(m, args, pt, all[k]) {
            Some(g) => g >= 0,
            None => false,
        } by {
            assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4);
        }
    }
}

/// Whether the guards are these.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn check_before_guards(gs: &Vec<AffineWire>, t: &EntriesSeen, b: &AskedBeside) -> (r: bool)
    requires
        t.page <= i64::MAX && 0 < b.block <= i32::MAX,
    ensures
        r ==> are_before(gs@, (*t, *b)),
{
    if gs.len() != 5 {
        return false;
    }
    let less = -(b.block as i64);
    let f = Six { constant: less, d0: 0, d1: less, d2: 0, d3: 0, d4: 0, d5: 0 };
    let words = (
        TableWord { times: 1, at: b.lens, by: (3, 0) },
        TableWord { times: -1, at: t.starts, by: (3, 1) },
        TableWord { times: 1, at: t.starts, by: (3, 0) },
    );
    is_one(&gs[0], 6, &condition_of(t, 0)) && is_one(&gs[1], 6, &condition_of(t, 1)) && is_three(
        &gs[2],
        6,
        &f,
        words,
    ) && is_one(&gs[3], 6, &condition_of(t, 3)) && is_one(&gs[4], 6, &condition_of(t, 4))
}

// ---------------------------------------------------------------- The port
/// One word of a table, the row's (0) or the request's (3), and nothing else.
spec fn alone(at: Lies, d: int) -> OneWord {
    let none = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    OneWord {
        six: none,
        word: Some(
            (
                1,
                at,
                if d == 0 {
                    Six { d0: 1, ..none }
                } else {
                    Six { d3: 1, ..none }
                },
            ),
        ),
    }
}

/// Whether the sum is that word.
fn is_alone(a: &AffineWire, at: Lies, d: u64) -> (r: bool)
    ensures
        r ==> affine_pinned(read_affine(*a), 1) && says(read_affine(*a), alone(at, d as int), 4),
{
    let none = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    let index = if d == 0 {
        Six { d0: 1, ..none }
    } else {
        Six { d3: 1, ..none }
    };
    names_pinned_alone(a) && is_one(a, 4, &OneWord { six: none, word: Some((1, at, index)) })
}

/// It, at the point of a row and its request.
proof fn lemma_alone(a: Affine, (at, d): (Lies, int), (m, args): (Mem, Args), (i, r): (int, int))
    requires
        says(a, alone(at, d), 4) && (d == 0 || d == 3) && args.base.contains_key(at.array().buffer),
        element_bytes(
            m,
            at.array().begins(args),
            at.element,
            if d == 0 {
                i
            } else {
                r
            },
        ) is Some,
    ensures
        eval_affine(m, args, pin_point(i, 0, r), a) == Some(
            word_of(
                at.array(),
                m,
                args,
                if d == 0 {
                    i
                } else {
                    r
                },
            ),
        ),
{
    let (pt, s) = (pin_point(i, 0, r), alone(at, d));
    assert(pt.len() == 4 && pt[0] == i && pt[3] == r);
    lemma_six(s.six, pt);
    lemma_six((s.word->0).2, pt);
    assert(coordinate(pt, 0) == i && coordinate(pt, 3) == r);
    assert(s.known(m, args, pt));
    reveal(says);
}

/// **The port shows a run of each entry that the row's request had before the step**, and its pin
/// is the row's request.
pub(crate) open spec fn is_before_port(
    p: Port,
    (t, b): (EntriesSeen, AskedBeside),
    (x, codec): (EntryRun, CodecId),
) -> bool {
    let s = shown_before((t, b), x, codec);
    shows_pages(p, s) && pins_the_request(p.pin, s) && s.lawful()
}

/// **Whether the port shows the entries from before the step**, as numbers of the run's format.
///
/// # Errors
/// The part of the port that is of another form, by its name.
pub(crate) fn check_before_port(
    asked: Asked<'_>,
    port: &PortWire,
    (t, b): (&EntriesSeen, &AskedBeside),
    x: &RunSeen,
) -> (r: Result<(), No>)
    ensures
        r is Ok ==> 0 < b.block <= i32::MAX && forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> is_before_port(
                read_port(*port),
                (*t, *b),
                (x.run(), (rd.codec)(x.of)),
            ),
{
    check_before_places(port, (t, b), x)?;
    if !has_format(asked, &port.view, x.of) {
        return Err(OTHER_FORMAT);
    }
    proof {
        assert(read_port(*port).view == read_view(port.view)) by {
            reveal(read_port);
        }
    }
    Ok(())
}

/// The same of where the port's numbers stand: it reads them by its own codec, whichever it is. The
/// bytes of scales are no bits of a float, and who checks them asks of the codec what it needs.
///
/// # Errors
/// The part of the port that is of another form, by its name.
pub(crate) fn check_before_places(
    port: &PortWire,
    (t, b): (&EntriesSeen, &AskedBeside),
    x: &RunSeen,
) -> (r: Result<(), No>)
    ensures
        r is Ok ==> 0 < b.block <= i32::MAX && is_before_port(
            read_port(*port),
            (*t, *b),
            (x.run(), read_port(*port).view.codec),
        ),
{
    if t.page == 0 || t.page > i64::MAX as u64 || t.listed > i64::MAX as u64 || b.block == 0
        || b.block > i32::MAX as u64 {
        return Err("entries of another form");
    }
    let Some(pin) = &port.pin else {
        return Err("a port over entries without a pin");
    };
    check_entries_frame(port, t, x)?;
    if !check_before_guards(&port.view.guards, t, b) {
        return Err("a port over old entries with other conditions than the five");
    }
    check_entries_pin(pin, t, Ghost(t.tables().shown(x.run(), arbitrary())))?;
    if !is_alone(&port.members, b.before, 3) {
        return Err("a port with other members than the blocks that were closed before the step");
    }
    proof {
        let p = read_port(*port);
        assert(p.pin == read_pin(Some(*pin)) && p.members == read_affine(port.members)) by {
            reveal(read_port);
        }
        lemma_port_guards(*port);
        let codec = p.view.codec;
        let s = shown_before((*t, *b), x.run(), codec);
        lemma_before_lawful((*t, *b), x.run(), codec);
        lemma_frame_before(p, (*t, *b), (x.run(), codec));
        assert forall|m: Mem, args: Args, pt: Point|
            (s.sound)(m, args) && pt.len() == 6 && s.is_live(args, pt[0], pt[3]) implies (
        #[trigger] guards_hold(m, args, pt, p.view.guards) <==> at_seen(s, m, args, pt)) by {
            lemma_before_conditions(port.view.guards@, (*t, *b), (*x, codec), (m, args, pt));
        }
        lemma_view_of(p, s);
        lemma_members_before(p.members, (*t, *b), (x.run(), codec));
        lemma_shows_pages(p, s);
    }
    Ok(())
}

/// What a port over all entries has in its view and its pin is the same for the old ones: their
/// launches are sound for more.
proof fn lemma_frame_before(
    p: Port,
    (t, b): (EntriesSeen, AskedBeside),
    (x, codec): (EntryRun, CodecId),
)
    requires
        frame_view(p, t.tables().shown(x, codec)),
        exists|y: EntryRun, c: CodecId| pins_the_request(p.pin, #[trigger] t.tables().shown(y, c)),
    ensures
        frame_view(p, shown_before((t, b), x, codec)),
        pins_the_request(p.pin, shown_before((t, b), x, codec)),
{
    let (own, s) = (t.tables().shown(x, codec), shown_before((t, b), x, codec));
    let (y, c) = choose|y: EntryRun, c: CodecId|
        pins_the_request(p.pin, #[trigger] t.tables().shown(y, c));
    let other = t.tables().shown(y, c);
    assert forall|m: Mem, args: Args| (#[trigger] (s.sound)(m, args)) implies (own.sound)(m, args)
        && (other.sound)(m, args) by {
        reveal(sound_before);
    }
    assert(frame_view(p, s)) by {
        reveal(frame_view);
        assert forall|m: Mem, args: Args, row: (int, int), at: (int, int), e: int|
            (s.sound)(m, args) && s.is_live(args, row.0, row.1) && 0 <= at.1 < s.listed
                * s.page implies #[trigger] eval_affine(
            m,
            args,
            point_on(s, row, at, e),
            p.view.cells[0].offset,
        ) == Some(s.start + (s.place)(m, args, (row.1, at.1, e)) * s.width) by {
            assert((own.sound)(m, args) && own.is_live(args, row.0, row.1));
            assert(point_on(own, row, at, e) == point_on(s, row, at, e));
        }
    }
    reveal(pins_the_request);
    let pin = p.pin.get()->0;
    assert forall|m: Mem, args: Args, i: int, r: int|
        (s.sound)(m, args) && s.is_live(args, i, r) implies (#[trigger] pin_hit(m, args, pin, i, r)
        <==> s.between(m, args, i, r)) by {
        assert((other.sound)(m, args) && other.is_live(args, i, r));
        assert(other.between(m, args, i, r) == s.between(m, args, i, r));
    }
}

/// The port's count is the request's word.
proof fn lemma_members_before(
    a: Affine,
    (t, b): (EntriesSeen, AskedBeside),
    (x, codec): (EntryRun, CodecId),
)
    requires
        affine_pinned(a, 1) && says(a, alone(b.before, 3), 4),
    ensures
        counts_members(a, shown_before((t, b), x, codec)),
{
    let s = shown_before((t, b), x, codec);
    assert forall|m: Mem, args: Args, i: int, r: int|
        (s.sound)(m, args) && s.is_row(m, args, i, r) implies #[trigger] eval_affine(
        m,
        args,
        pin_point(i, 0, r),
        a,
    ) == Some(s.many(m, args, i, r)) by {
        reveal(sound_before);
        assert(t.tables().is_live(args, r));
        assert(old_ones_counted((t, b), (m, args), r));
        lemma_alone(a, (b.before, 3), (m, args), (i, r));
    }
    reveal(counts_members);
}

// ---------------------------------------------------------------- What the operand goes on with
/// The row that closes the last block which is closed at row `i`: so many rows before it as the
/// row sees positions of an open block.
pub(crate) open spec fn last_maker(
    (t, b): (EntriesSeen, AskedBeside),
    (m, args): (Mem, Args),
    (i, r): (int, int),
) -> int {
    b.block * word_of(t.closed.array(), m, args, i) - word_of(b.lens.array(), m, args, r) + word_of(
        t.starts.array(),
        m,
        args,
        r + 1,
    ) - 1
}

/// **The operand goes on with the step's entries**: its two sums are the row's closed blocks and
/// the row that closed the last of them, and the rows that made two entries stand a block apart.
#[verifier::opaque]
pub(crate) open spec fn goes_on_by_blocks(
    (count, own): (Affine, OwnItems),
    (t, b): (EntriesSeen, AskedBeside),
) -> bool {
    &&& affine_pinned(count, 1) && affine_pinned(own.last, 1) && own.every == b.block
    &&& forall|m: Mem, args: Args, i: int, r: int|
        sound_before((t, b), m, args) && #[trigger] t.tables().has_row(m, args, i, r) ==> {
            let pt = pin_point(i, 0, r);
            &&& eval_affine(m, args, pt, count) == Some(word_of(t.closed.array(), m, args, i))
            &&& eval_affine(m, args, pt, own.last) == Some(last_maker((t, b), (m, args), (i, r)))
        }
}

/// What the sum for the last maker has beside its words.
spec fn last_factors() -> Six {
    Six { constant: (-1) as i64, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 }
}

/// Its three words: the row's closed blocks, a block's positions often, the request's length, and
/// the next one's first row.
spec fn last_words((t, b): (EntriesSeen, AskedBeside)) -> (TableWord, TableWord, TableWord) {
    (
        TableWord { times: b.block as i64, at: t.closed, by: (0, 0) },
        TableWord { times: (-1) as i64, at: b.lens, by: (3, 0) },
        TableWord { times: 1, at: t.starts, by: (3, 1) },
    )
}

/// Such a sum is the last maker, at the point of a row and its request.
proof fn lemma_last_maker(
    a: Affine,
    (t, b): (EntriesSeen, AskedBeside),
    (m, args): (Mem, Args),
    (i, r): (int, int),
)
    requires
        says_three(a, last_factors(), last_words((t, b)), 4) && 0 < b.block <= i32::MAX,
        sound_before((t, b), m, args) && t.tables().has_row(m, args, i, r),
    ensures
        eval_affine(m, args, pin_point(i, 0, r), a) == Some(last_maker((t, b), (m, args), (i, r))),
{
    let (pt, f, (x, y, z)) = (pin_point(i, 0, r), last_factors(), last_words((t, b)));
    assert(pt.len() == 4 && pt[0] == i && pt[3] == r);
    assert(t.tables().sound(m, args) && old_ones_counted((t, b), (m, args), r)) by {
        reveal(sound_before);
        assert(t.tables().is_live(args, r));
    }
    lemma_words_there(t.tables(), m, args, (i, r));
    assert(x.place(pt) == i && y.place(pt) == r && z.place(pt) == r + 1);
    assert(x.known(m, args, pt) && y.known(m, args, pt) && z.known(m, args, pt));
    assert(f.at(pt) == -1) by {
        lemma_six(f, pt);
    }
    let (len, next) = (
        word_of(b.lens.array(), m, args, r),
        word_of(t.starts.array(), m, args, r + 1),
    );
    assert(y.adds(m, args, pt) == -len && z.adds(m, args, pt) == next) by {
        lemma_mul_basics(next);
        lemma_mul_basics(len);
        lemma_mul_unary_negation(1, len);
    }
    assert(x.adds(m, args, pt) == b.block * word_of(t.closed.array(), m, args, i));
    reveal(says_three);
}

/// The two sums at each row of the step.
proof fn lemma_goes_on_by((count, own): (Affine, OwnItems), (t, b): (EntriesSeen, AskedBeside))
    requires
        affine_pinned(count, 1) && affine_pinned(own.last, 1) && own.every == b.block,
        says(count, alone(t.closed, 0), 4) && 0 < b.block <= i32::MAX,
        says_three(own.last, last_factors(), last_words((t, b)), 4),
    ensures
        goes_on_by_blocks((count, own), (t, b)),
{
    assert forall|m: Mem, args: Args, i: int, r: int|
        sound_before((t, b), m, args) && #[trigger] t.tables().has_row(m, args, i, r) implies {
        let pt = pin_point(i, 0, r);
        &&& eval_affine(m, args, pt, count) == Some(word_of(t.closed.array(), m, args, i))
        &&& eval_affine(m, args, pt, own.last) == Some(last_maker((t, b), (m, args), (i, r)))
    } by {
        assert(t.tables().sound(m, args)) by {
            reveal(sound_before);
        }
        lemma_words_there(t.tables(), m, args, (i, r));
        lemma_alone(count, (t.closed, 0), (m, args), (i, r));
        lemma_last_maker(own.last, (t, b), (m, args), (i, r));
    }
    reveal(goes_on_by_blocks);
}

/// **Whether an operand goes on so.**
///
/// # Errors
/// Which of its three parts is another, by its name.
pub(crate) fn check_goes_on(
    (count, own): (&AffineWire, &OwnItemsWire),
    (t, b): (&EntriesSeen, &AskedBeside),
) -> (r: Result<(), No>)
    requires
        0 < b.block <= i32::MAX,
    ensures
        r is Ok ==> goes_on_by_blocks((read_affine(*count), read_own_items(*own)), (*t, *b)),
{
    if own.every != b.block {
        return Err("entries of the step that are made at other rows than one a block");
    }
    if !is_alone(count, t.closed, 0) {
        return Err("entries that are counted otherwise than by the row's closed blocks");
    }
    let f = Six { constant: -1, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    let words = (
        TableWord { times: b.block as i64, at: t.closed, by: (0, 0) },
        TableWord { times: -1, at: b.lens, by: (3, 0) },
        TableWord { times: 1, at: t.starts, by: (3, 1) },
    );
    if !names_pinned_alone(&own.last) || !is_three(&own.last, 4, &f, words) {
        return Err("entries of the step of which another row than the closing one made the last");
    }
    proof {
        let (sums, seen) = ((read_affine(*count), read_own_items(*own)), (*t, *b));
        assert(f == last_factors() && words == last_words(seen));
        lemma_goes_on_by(sums, seen);
    }
    Ok(())
}

// ---------------------------------------------------------------- By the program's own values
/// **What the three functions have to be in each launch**: how many entries the row's request had
/// before the step, how many are closed at the row, and which row made the last one.
#[verifier::opaque]
pub(crate) open spec fn counts_told(
    u: Lowered,
    (t, b): (EntriesSeen, AskedBeside),
    who: RequestOf,
    (old, many, last): (FirstRow, FirstRow, FirstRow),
) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            let (w, at) = (u.start(r), (r.m0, r.args));
            &&& old(w, i) == word_of(b.before.array(), r.m0, r.args, who(w, i))
            &&& many(w, i) == word_of(t.closed.array(), r.m0, r.args, i)
            &&& last(w, i) == last_maker((t, b), at, (i, who(w, i)))
        }
}

/// **Each launch keeps what the facts say of the tables.**
#[verifier::opaque]
pub(crate) open spec fn stands_in(u: Lowered, (t, b): (EntriesSeen, AskedBeside)) -> bool {
    forall|r: ProgramLaunch| #[trigger]
        u.happened(r) ==> {
            &&& has_room(t, b, r.args) && t.tables().sound(r.m0, r.args)
            &&& all_stand((t, b), r.m0, r.args)
        }
}

/// A row's closed blocks are no fewer than those that its request had closed before, and the row
/// that made a further entry is one of the request, up to the row itself.
pub(crate) proof fn lemma_maker_there(
    (t, b): (EntriesSeen, AskedBeside),
    (m, args): (Mem, Args),
    (i, r): (int, int),
)
    requires
        0 < b.block && has_room(t, b, args) && sound_before((t, b), m, args) && all_stand(
            (t, b),
            m,
            args,
        ),
        t.tables().has_row(m, args, i, r),
    ensures
        ({
            let (n, all) = (
                word_of(b.before.array(), m, args, r),
                word_of(t.closed.array(), m, args, i),
            );
            let last = last_maker((t, b), (m, args), (i, r));
            &&& 0 <= n <= all
            &&& forall|j: int|
                n <= j < all ==> 0 <= word_of(t.starts.array(), m, args, r) <= #[trigger] made_by(
                    last,
                    b.block as int,
                    all,
                    j,
                ) <= i
        }),
{
    let (s, c, block) = (as_step(t, b), as_closed(t, b), b.block as int);
    let (n, all) = (word_of(b.before.array(), m, args, r), word_of(t.closed.array(), m, args, i));
    let had = had_before((t, b), (m, args), r);
    lemma_param(t.rows, args, Seq::empty());
    lemma_param(t.served, args, Seq::empty());
    assert(t.tables().is_live(args, r));
    assert(old_ones_counted((t, b), (m, args), r)) by {
        reveal(sound_before);
    }
    assert(s.first(m, args, r) is Some && s.first(m, args, r + 1) is Some && 0 <= s.first(
        m,
        args,
        r,
    )->0) by {
        reveal(rows_stand);
    }
    assert(is_row_of(s, m, args, (i, r)));
    let seen = seen_at(s, m, args, (i, r));
    assert(word(c.up_to.array(), m, args, i) == Some(seen / block) && s.len(m, args, r) is Some)
        by {
        reveal(closed_are);
        assert(s.first(m, args, r) is Some);
    }
    assert(all == seen / block && seen == had + (i - s.first(m, args, r)->0) + 1);
    lemma_fundamental_div_mod(seen, block);
    lemma_mod_bound(seen, block);
    lemma_block_below(block, all, seen, n - 1);
    lemma_mul_is_distributive_sub(block, n, 1);
    lemma_mul_basics(block);
    let last = last_maker((t, b), (m, args), (i, r));
    assert forall|j: int| n <= j < all implies s.first(m, args, r)->0 <= #[trigger] made_by(
        last,
        block,
        all,
        j,
    ) <= i by {
        lemma_mul_is_distributive_sub(block, all, j + 1);
        lemma_mul_is_distributive_add(block, j, 1);
        lemma_block_below(block, n, had, j);
        lemma_block_below(block, all, seen, j);
        assert(all - 1 - j == all - (j + 1));
    }
}

/// **The program's list of the old entries**: those of the array before the step, as many as `old`
/// says.
pub(crate) open spec fn old_list(
    (t, x): (EntryTables, EntryRun),
    v: EntryValues,
    who: RequestOf,
    old: FirstRow,
) -> ListMeaning {
    |w: RunStart, c: int, i: int|
        run_of_lines(
            w,
            entries_of(
                ((v.array)(w), x.wide),
                ((v.lists)(w), t.page, c),
                who(w, i),
                (0, old(w, i)),
            ),
            (x.first, x.many as int),
            (x.array.element, x.of),
        )
}

/// It is as long as `old` says.
proof fn lemma_old_length(
    (t, x): (EntryTables, EntryRun),
    v: EntryValues,
    who: RequestOf,
    old: FirstRow,
    (w, c, i): (RunStart, int, int),
)
    requires
        0 <= old(w, i),
    ensures
        old_list((t, x), v, who, old)(w, c, i).len() == old(w, i),
{
    reveal(entries_of);
}

/// Its entries are the first ones of the list of all.
proof fn lemma_old_is_first(
    (t, x): (EntryTables, EntryRun),
    v: EntryValues,
    who: RequestOf,
    old: FirstRow,
    (w, c, i): (RunStart, int, int),
    j: int,
)
    requires
        0 <= j < old(w, i) <= entries_list((t, x), v, who)(w, c, i).len(),
    ensures
        old_list((t, x), v, who, old)(w, c, i)[j] == entries_list((t, x), v, who)(w, c, i)[j],
{
    reveal(entries_of);
    reveal(entries_list);
    assert(old_list((t, x), v, who, old)(w, c, i)[j] =~= entries_list((t, x), v, who)(w, c, i)[j]);
}

/// Each launch is sound for the old entries too, and an item is a row of its request.
pub(crate) proof fn lemma_rows_before(
    u: Lowered,
    (t, b): (EntriesSeen, AskedBeside),
    (x, codec): (EntryRun, CodecId),
    who: RequestOf,
)
    requires
        rows_are(u, t.tables().shown(x, codec), who) && stands_in(u, (t, b)) && 0 < b.block
            && t.page * b.block <= u64::MAX,
    ensures
        rows_are(u, shown_before((t, b), x, codec), who),
{
    let (all, s) = (t.tables().shown(x, codec), shown_before((t, b), x, codec));
    reveal(rows_are);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        &&& r.args.base.contains_key(s.buffer) && (s.sound)(r.m0, r.args)
        &&& s.is_row(r.m0, r.args, i, who(u.start(r), i))
    } by {
        reveal(stands_in);
        lemma_sound_before((t, b), r.m0, r.args);
        assert(all.is_row(r.m0, r.args, i, who(u.start(r), i)));
    }
}

/// **The port's members are that list.**
pub(crate) proof fn lemma_before_listed(
    u: Lowered,
    p: nat,
    (t, b, x): (EntriesSeen, AskedBeside, EntryRun),
    v: EntryValues,
    c: int,
    (shape, rows): (Seq<u64>, u64),
    (who, old, many, last): (RequestOf, FirstRow, FirstRow, FirstRow),
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs,
        is_before_port(u.k.inputs[p as int], (t, b), (x, (u.rd.codec)(x.of))),
        holds_entries(u, (t.tables(), x), v, c, (shape, rows)) && entries_fit(
            (t.tables(), x),
            shape,
        ),
        rows_are(u, t.tables().shown(x, (u.rd.codec)(x.of)), who) && stands_in(u, (t, b)),
        forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) ==> 0 <= i < rows,
        counts_told(u, (t, b), who, (old, many, last)) && 0 < b.block && t.page * b.block
            <= u64::MAX,
    ensures
        u.port_lists(p as int, c, x.of, old_list((t.tables(), x), v, who, old)),
{
    let (own, codec) = (t.tables(), (u.rd.codec)(x.of));
    let (all, s) = (own.shown(x, codec), shown_before((t, b), x, codec));
    let (full, l) = (entries_list((own, x), v, who), old_list((own, x), v, who, old));
    lemma_rows_before(u, (t, b), (x, codec), who);
    lemma_entries_placed(u, (own, x, codec), v, c, (shape, rows), who);
    assert(lists_the_places(u, (s, x.of), who, (l, c))) by {
        reveal(lists_the_places);
        assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
            let (w, q) = (u.start(r), who(u.start(r), i));
            &&& l(w, c, i).len() == s.many(r.m0, r.args, i, q)
            &&& forall|j: int|
                0 <= j < l(w, c, i).len() ==> (#[trigger] l(w, c, i)[j]).len() == s.dim
            &&& forall|j: int, e: int|
                0 <= j < l(w, c, i).len() && 0 <= e < s.dim ==> #[trigger] l(w, c, i)[j].get(e)
                    == number_in(
                    read_as(s, x.of),
                    u,
                    r,
                    (s.place)(r.m0, r.args, (q, (s.from)(r.m0, r.args, i, q) + j, e)),
                )
        } by {
            let (w, q, m, args) = (u.start(r), who(u.start(r), i), r.m0, r.args);
            reveal(rows_are);
            assert(s.is_row(m, args, i, q) && (s.sound)(m, args));
            assert(own.is_live(args, q));
            assert(own.has_row(m, args, i, q));
            assert(has_room(t, b, args) && all_stand((t, b), m, args)) by {
                reveal(stands_in);
            }
            lemma_maker_there((t, b), (m, args), (i, q));
            reveal(counts_told);
            let n = old(w, i);
            lemma_old_length((own, x), v, who, old, (w, c, i));
            assert(0 <= n <= full(w, c, i).len());
            assert forall|j: int| 0 <= j < n implies #[trigger] l(w, c, i)[j] == full(
                w,
                c,
                i,
            )[j] by {
                lemma_old_is_first((own, x), v, who, old, (w, c, i), j);
            }
        }
    }
    reveal(entries_fit);
    reveal(run_fits);
    lemma_pages_listed(u, p, (s, x.of), who, (l, c));
}

/// **The operand's two sums are the program's numbers**, and each further entry was made by a row
/// of the request.
pub(crate) proof fn lemma_goes_on_so(
    u: Lowered,
    (p, count, own): (nat, Affine, OwnItems),
    (t, b, x): (EntriesSeen, AskedBeside, EntryRun),
    codec: CodecId,
    (who, old, many, last): (RequestOf, FirstRow, FirstRow, FirstRow),
)
    requires
        p < u.k.inputs.len() && is_before_port(u.k.inputs[p as int], (t, b), (x, codec)),
        goes_on_by_blocks((count, own), (t, b)),
        rows_are(u, t.tables().shown(x, codec), who) && stands_in(u, (t, b)),
        counts_told(u, (t, b), who, (old, many, last)) && 0 < b.block && t.page * b.block
            <= u64::MAX,
    ensures
        goes_on_so(u, (p, count, own), (many, last)),
{
    let (port, s) = (u.k.inputs[p as int], shown_before((t, b), x, codec));
    lemma_rows_before(u, (t, b), (x, codec), who);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let w = u.start(r);
        let had = member_count(r.m0, r.args, port, i);
        &&& carry_eval(r.m0, r.args, u.k, p, count, i) == Some(many(w, i))
        &&& carry_eval(r.m0, r.args, u.k, p, own.last, i) == Some(last(w, i))
        &&& had <= many(w, i)
        &&& forall|j: int|
            had <= j < many(w, i) ==> 0 <= #[trigger] made_by(
                last(w, i),
                own.every as int,
                many(w, i),
                j,
            ) <= i
    } by {
        let (w, m, args) = (u.start(r), r.m0, r.args);
        let q = who(w, i);
        assert(s.is_row(m, args, i, q) && (s.sound)(m, args)) by {
            reveal(rows_are);
        }
        assert(t.tables().has_row(m, args, i, q));
        assert(has_room(t, b, args) && all_stand((t, b), m, args)) by {
            reveal(stands_in);
        }
        lemma_maker_there((t, b), (m, args), (i, q));
        assert(member_count(m, args, port, i) == word_of(b.before.array(), m, args, q)) by {
            reveal(shows_pages);
        }
        lemma_pinned_request(port.pin, s, (m, args), (i, q));
        reveal(goes_on_by_blocks);
        reveal(counts_told);
        reveal(carry_eval);
    }
    reveal(goes_on_so);
}

/// The port has as many members as `old` says.
pub(crate) proof fn lemma_old_members(
    u: Lowered,
    p: nat,
    (t, b, x): (EntriesSeen, AskedBeside, EntryRun),
    codec: CodecId,
    (who, old, many, last): (RequestOf, FirstRow, FirstRow, FirstRow),
    (r, i): (ProgramLaunch, int),
)
    requires
        p < u.k.inputs.len() && is_before_port(u.k.inputs[p as int], (t, b), (x, codec)),
        rows_are(u, t.tables().shown(x, codec), who) && stands_in(u, (t, b)),
        counts_told(u, (t, b), who, (old, many, last)) && 0 < b.block && t.page * b.block
            <= u64::MAX,
        u.happened(r) && u.item(r, i),
    ensures
        member_count(r.m0, r.args, u.k.inputs[p as int], i) == old(u.start(r), i),
        t.tables().has_row(r.m0, r.args, i, who(u.start(r), i)),
{
    let (s, q) = (shown_before((t, b), x, codec), who(u.start(r), i));
    lemma_rows_before(u, (t, b), (x, codec), who);
    assert(s.is_row(r.m0, r.args, i, q) && (s.sound)(r.m0, r.args)) by {
        reveal(rows_are);
    }
    assert(t.tables().is_live(r.args, q));
    assert(old_ones_counted((t, b), (r.m0, r.args), q)) by {
        reveal(sound_before);
    }
    reveal(shows_pages);
    reveal(counts_told);
}

/// The operand `o` of node `b` is a port over the entries from before the step, and goes on with
/// the rows of a node before it that the same chip has.
pub(crate) open spec fn goes_behind(
    u: Lowered,
    (b, a): (int, int),
    o: (nat, nat, Affine, OwnItems),
    (t, w): (EntriesSeen, AskedBeside),
    run: EntryRun,
) -> bool {
    &&& 0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len()
    &&& u.k.body[b].args[a] == (Operand::Extended { init: o.0, body: o.1, count: o.2, own: o.3 })
    &&& o.0 < u.k.inputs.len() && o.1 < b && u.nodes[o.1 as int].chip == u.nodes[b].chip
    &&& is_before_port(u.k.inputs[o.0 as int], (t, w), (run, (u.rd.codec)(run.of)))
    &&& goes_on_by_blocks((o.2, o.3), (t, w))
}

/// **Such an operand is the old entries of the pool and the node's rows behind them**, and each row
/// has as many as blocks are closed at it.
pub(crate) proof fn lemma_one_list(
    u: Lowered,
    (b, a): (int, int),
    o: (nat, nat, Affine, OwnItems),
    (t, w, run): (EntriesSeen, AskedBeside, EntryRun),
    v: EntryValues,
    (shape, rows): (Seq<u64>, u64),
    (who, old, many, last): (RequestOf, FirstRow, FirstRow, FirstRow),
)
    requires
        goes_behind(u, (b, a), o, (t, w), run) && u.rd.codecs == u.sem.codecs,
        holds_entries(u, (t.tables(), run), v, u.nodes[b].chip, (shape, rows)) && entries_fit(
            (t.tables(), run),
            shape,
        ),
        rows_are(u, t.tables().shown(run, (u.rd.codec)(run.of)), who) && stands_in(u, (t, w)),
        forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) ==> 0 <= i < rows,
        counts_told(u, (t, w), who, (old, many, last)) && 0 < w.block && t.page * w.block
            <= u64::MAX,
        forall|at: RunStart|
            crate::ir::float_format((#[trigger] (u.nodes[o.1 as int].m)(at)).ty.element),
    ensures
        ({
            let l = gone_on_by(
                old_list((t.tables(), run), v, who, old),
                u.nodes[o.1 as int].m,
                (many, last),
                w.block as int,
            );
            &&& u.operand_is(b, a, OperandMeaning::List(run.of, l))
            &&& forall|r: ProgramLaunch, i: int|
                u.happened(r) && #[trigger] u.item(r, i) ==> l(u.start(r), u.nodes[b].chip, i).len()
                    == many(u.start(r), i)
        }),
{
    let (c, codec) = (u.nodes[b].chip, (u.rd.codec)(run.of));
    let had = old_list((t.tables(), run), v, who, old);
    assert(crate::ir::float_format(run.of)) by {
        reveal(entries_fit);
        reveal(run_fits);
    }
    assert(o.3.every == w.block) by {
        reveal(goes_on_by_blocks);
    }
    lemma_before_listed(u, o.0, (t, w, run), v, c, (shape, rows), (who, old, many, last));
    lemma_goes_on_so(u, (o.0, o.2, o.3), (t, w, run), codec, (who, old, many, last));
    lemma_extended_by(u, (b, a), o, (run.of, had), (many, last));
    let l = gone_on_by(had, u.nodes[o.1 as int].m, (many, last), w.block as int);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies l(
        u.start(r),
        c,
        i,
    ).len() == many(u.start(r), i) by {
        lemma_old_members(u, o.0, (t, w, run), codec, (who, old, many, last), (r, i));
        assert(has_room(t, w, r.args) && all_stand((t, w), r.m0, r.args) && t.tables().sound(
            r.m0,
            r.args,
        )) by {
            reveal(stands_in);
        }
        lemma_sound_before((t, w), r.m0, r.args);
        lemma_maker_there((t, w), (r.m0, r.args), (i, who(u.start(r), i)));
        reveal(counts_told);
        lemma_old_length((t.tables(), run), v, who, old, (u.start(r), c, i));
    }
}

} // verus!
