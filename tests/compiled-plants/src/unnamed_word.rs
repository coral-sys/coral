//! **A copied row that a word of a table picks, where the event does not name the table**
//! ([`a_row_by_an_unnamed_word_is_refused`]): why `copy_is_named` of the model asks that the event
//! reads each index word by which a copy is found (`copy_is_found`).
//!
//! The pool has two rows, of the numbers 5 and 7. The port is the row that the table's word picks,
//! and the output is a copy of it. The program copied row 0, for its word was 0. To whoever reads
//! the event's bytes alone the same run in a memory with the word 1 is the same run, and there the
//! port is 7 and the output still 5. So without the line on words one run of a right program would
//! have to be exact and could not be. With it nothing is believed of such a contract; of its twin,
//! whose event reads the table, the line is true.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::together::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::exact::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::contract_reads;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// The table's one word.
pub(crate) open spec fn picks() -> Word {
    Word { buffer: BufferId(2), index: linear(0), kind: WordKind::U32 }
}

/// The row of the pool that the word picks, as one element of four bytes.
pub(crate) open spec fn picked_row() -> View {
    View {
        rank: 3,
        bounds: seq![linear(1), linear(1), linear(1)],
        cells: seq![
            Cell {
                buffer: BufferId(0),
                offset: Affine { linear: linear(0), words: seq![(4int, picks())] },
                dtype: DType { width: 4 },
            },
        ],
        ..at_origin(Seq::empty(), Seq::empty())
    }
}

/// What the event says that it reads: the pool, and the table too if it `names` it.
pub(crate) open spec fn reads_named(names: bool) -> Seq<View> {
    if names {
        seq![read(0, 0, 8), read(2, 0, 4)]
    } else {
        seq![read(0, 0, 8)]
    }
}

/// The contract of a copy of the picked row.
pub(crate) open spec fn copies_a_row(names: bool) -> KernelContract {
    let e = AtomicEvent {
        launches: Seq::empty(),
        preds: Seq::empty(),
        reads: reads_named(names),
        writes: seq![written(1, 0, 4)],
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    };
    KernelContract {
        items: constant(1),
        inputs: seq![port(picked_row(), constant(1))],
        outputs: seq![
            Output {
                view: one_word(1),
                source: Operand::Input(0),
                live: Seq::empty(),
                pin: no_pin(),
            },
        ],
        ..contract(e)
    }
}

/// Memory with the pool's rows, the word `word` in the table, and `result` in the output.
pub(crate) open spec fn pool_and(word: u8, result: u8) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr|
                x.device == chip() && (0 <= x.offset < 8 || 512 <= x.offset < 516 || 768 <= x.offset
                    < 772),
            |x: Addr|
                if x.offset < 4 {
                    5u8
                } else if x.offset < 8 {
                    7u8
                } else if x.offset < 768 {
                    result
                } else if x.offset == 768 {
                    word
                } else {
                    0u8
                },
        ),
    }
}

/// The run that copied row 0, as one in a memory whose table has `word`.
pub(crate) open spec fn copied_row_0(word: u8) -> UnitEvent {
    UnitEvent {
        args: Args {
            ints: IMap::empty(),
            base: IMap::empty().insert(BufferId(0), byte(0)).insert(BufferId(1), byte(512)).insert(
                BufferId(2),
                byte(768),
            ),
        },
        events: seq![
            EventExecution {
                m0: pool_and(word, 0),
                m1: pool_and(word, 5),
                loads: ISet::empty(),
                stores: ISet::empty(),
            },
        ],
        body_values: IMap::empty(),
    }
}

/// The word of the table, and where the picked row begins.
proof fn lemma_picked(m: Mem, a: Args, pt: Point, word: u8)
    requires
        a == copied_row_0(0).args,
        m == pool_and(word, 0),
        word < 2,
    ensures
        word_value(m, a, pt, picks()) == Some(word as int),
        cell_addr(m, a, pt, picked_row().cells[0]) == Some(byte(4 * word as int)),
{
    let ws = seq![(4int, picks())];
    lemma_constant(m, a, pt, 0);
    let at = byte(768);
    assert(word_addr(a, pt, picks()) == Some(addr_plus(at, 0)));
    assert(addr_plus(at, 0) == at);
    let bs = read_bytes(m, at, 4)->0;
    assert(bs[0] == word && bs[1] == 0 && bs[2] == 0 && bs[3] == 0);
    assert(le_u32(bs) == word as int);
    reveal_with_fuel(sum_words, 2);
    assert(sum_words(m, a, pt, ws, 1) == Some(4 * word as int));
    assert(addr_plus(byte(0), 4 * word as int) == byte(4 * word as int));
}

/// The one point of the picked row, and how many members and elements the port has.
proof fn lemma_picked_point(m: Mem, a: Args)
    ensures
        ({
            let (v, p) = (picked_row(), port(picked_row(), constant(1)));
            &&& at_ije(m, a, v, 0, 0, 0, seq![0int, 0, 0])
            &&& member_len(a, v, 0, 0) == 1 && member_count(m, a, p, 0) == 1
        }),
{
    let (v, pt) = (picked_row(), seq![0int, 0, 0]);
    lemma_constant(m, a, pt, 1);
    lemma_constant(m, a, seq![0int, 0], 1);
    lemma_constant(m, a, seq![0int], 1);
    lemma_no_pin();
    assert(v.bounds[0] == linear(1) && v.bounds[1] == linear(1) && v.bounds[2] == linear(1));
    assert(in_box(a, pt, v.rank, v.bounds));
}

/// The picked row, decoded at any point: its bytes are 5 where the word is 0, and 7 where it is 1.
proof fn lemma_picked_scalar(a: Args, word: u8, pt: Point)
    requires
        a == copied_row_0(0).args,
        word < 2,
    ensures
        view_scalar(first_byte(), pool_and(word, 0), a, picked_row(), pt) == Some(
            Scalar::Finite((5 + 2 * word as int) as real),
        ),
{
    let (cx, m, v) = (first_byte(), pool_and(word, 0), picked_row());
    lemma_picked(m, a, pt, word);
    lemma_constant(m, a, pt, 0);
    let row = same_word((5 + 2 * word) as u8);
    let at = byte(4 * word as int);
    assert(read_bytes(m, at, 4)->0 =~= row);
    assert(cell_value(m, a, pt, v.cells[0]) == Some(row));
    assert(Seq::new(1, |k: int| cell_value(m, a, pt, v.cells[k]).unwrap()) =~= seq![row]);
    assert((cx.decode)(CodecId(0), 0, seq![row]) == Scalar::Finite(row[0] as int as real));
}

/// So the port's element is 5 where the word is 0, and 7 where it is 1.
proof fn lemma_picked_number(a: Args, word: u8)
    requires
        a == copied_row_0(0).args,
        word < 2,
    ensures
        ({
            let (m, p) = (pool_and(word, 0), port(picked_row(), constant(1)));
            &&& member_count(m, a, p, 0) == 1
            &&& member_tensor(first_byte(), m, a, p, 0, 0) == Some(
                seq![(5 + 2 * word as int) as real],
            )
        }),
{
    hide(view_scalar);
    hide(member_count);
    let (cx, m, v) = (first_byte(), pool_and(word, 0), picked_row());
    let p = port(v, constant(1));
    lemma_picked_point(m, a);
    lemma_elem_point(m, a, v, 0, 0, 0);
    let there = elem_point(m, a, v, 0, 0, 0)->0;
    lemma_picked_scalar(a, word, there);
    assert(Seq::new(1, |e: int| finite_val(elem_at(cx, m, a, p, 0, 0, e))) =~= seq![
        (5 + 2 * word as int) as real,
    ]);
}

/// Four bytes of one value.
// verus-lint: allow(bytes): the four bytes of one element of an array
pub(crate) open spec fn same_word(value: u8) -> Seq<u8> {
    Seq::new(4, |n: int| value)
}

/// The output is 5 after both runs, so the copy is exact where the word is 0, and is none where it
/// is 1.
proof fn lemma_exact_by_the_word(names: bool, word: u8)
    requires
        word < 2,
    ensures
        output_exact(first_byte(), copies_a_row(names), copied_row_0(word), 0, 0) == (word == 0),
{
    let (cx, k, ev) = (first_byte(), copies_a_row(names), copied_row_0(word));
    let (a, to, pt) = (ev.args, k.outputs[0].view, seq![0int, 0, 0]);
    assert(a == copied_row_0(0).args);
    lemma_picked_number(a, word);
    lemma_one_point(exit(ev), a, 1);
    lemma_one_word(cx, exit(ev), a, 1, pt, same_word(5));
    assert(point_ok(exit(ev), a, to, pt));
    let t = seq![(5 + 2 * word as int) as real];
    assert(t[0] == (5 + 2 * word as int) as real);
    if word == 0 {
        assert(output_exact(cx, k, ev, 0, 0)) by {
            reveal(output_exact);
            assert forall|q: Point| #[trigger] point_ok(exit(ev), a, to, q) implies q == pt by {
                lemma_the_point(exit(ev), a, 1, q);
            }
        }
    } else if output_exact(cx, k, ev, 0, 0) {
        reveal(output_exact);
        assert(view_scalar(cx, exit(ev), a, to, pt) == Some(Scalar::Finite(t[0])));
        assert(false);
    }
}

/// What `copy_is_named` asks beside the line on index words: each byte of the port is one that the
/// event reads, and each of the output one that it may write.
pub(crate) open spec fn bytes_are_named(k: KernelContract, ev: UnitEvent, o: int) -> bool {
    let (e, args, from, to) = (
        k.events[0],
        ev.args,
        k.inputs[copy_source(k, o)].view,
        k.outputs[o].view,
    );
    &&& forall|pt: Point, x: Addr| #[trigger]
        point_ok(entry(ev), args, from, pt) && #[trigger] cells_bytes(
            entry(ev),
            args,
            pt,
            from.cells,
        ).contains(x) ==> views_footprint(entry(ev), args, e.reads).contains(x)
    &&& forall|pt: Point, x: Addr| #[trigger]
        point_ok(exit(ev), args, to, pt) && #[trigger] cells_bytes(
            exit(ev),
            args,
            pt,
            to.cells,
        ).contains(x) ==> views_write_bytes(entry(ev), args, e.writes).contains(x)
}

/// These two lines hold of the contract whose event does not name the table: the picked row is a
/// row of the pool, which the event reads. So the line on index words alone refuses it.
proof fn lemma_bytes_are_named(word: u8)
    requires
        word < 2,
    ensures
        bytes_are_named(copies_a_row(false), copied_row_0(word), 0),
{
    let (k, ev) = (copies_a_row(false), copied_row_0(word));
    let (a, m0, m1, e) = (ev.args, entry(ev), exit(ev), k.events[0]);
    assert(a == copied_row_0(0).args);
    assert(e.reads == seq![read(0, 0, 8)] && e.writes == seq![written(1, 0, 4)]);
    assert(k.inputs[0].view == picked_row() && k.outputs[0].view == one_word(1));
    assert(copy_source(k, 0) == 0);
    lemma_one_read(m0, a, read(0, 0, 8));
    lemma_piece_reads(m0, a, 0, 0, 8);
    lemma_one_write(m0, a, written(1, 0, 4));
    lemma_piece_writes(m0, a, 1, 0, 4);
    assert(addr_plus(byte(0), 0) == byte(0) && addr_plus(byte(512), 0) == byte(512));
    assert forall|pt: Point, x: Addr| #[trigger]
        point_ok(m0, a, picked_row(), pt) && #[trigger] cells_bytes(
            m0,
            a,
            pt,
            picked_row().cells,
        ).contains(x) implies views_footprint(m0, a, e.reads).contains(x) by {
        lemma_picked(m0, a, pt, word);
        assert(cell_bytes(m0, a, pt, picked_row().cells[0]).contains(x));
        assert(byte_range(byte(4 * word as int), 4).contains(x));
        assert(byte_range(byte(0), 8).contains(x));
    }
    assert forall|pt: Point, x: Addr| #[trigger]
        point_ok(m1, a, one_word(1), pt) && #[trigger] cells_bytes(
            m1,
            a,
            pt,
            one_word(1).cells,
        ).contains(x) implies views_write_bytes(m0, a, e.writes).contains(x) by {
        lemma_constant(m1, a, pt, 0);
        assert(cell_bytes(m1, a, pt, one_word(1).cells[0]).contains(x));
        assert(byte_range(byte(512), 4).contains(x));
    }
}

/// **Without the line on index words the two demands contradict each other; with it such a contract
/// is refused, and its twin that names the table is not.** The two runs have one memory to whoever
/// reads the event's bytes alone (`contract_reads`), and left the same output. Both would have to
/// be exact, and one is not.
pub(crate) proof fn a_row_by_an_unnamed_word_is_refused()
    ensures
        ({
            let (k, e) = (copies_a_row(false), copies_a_row(false).events[0]);
            let (zero, one) = (copied_row_0(0), copied_row_0(1));
            &&& agree_on(
                entry(one),
                entry(zero),
                contract_reads(e, zero.args, entry(zero), exit(zero)),
            )
            &&& agree_on(exit(one), exit(zero), views_write_bytes(entry(zero), zero.args, e.writes))
            &&& output_exact(first_byte(), k, zero, 0, 0)
            &&& !output_exact(
                first_byte(),
                k,
                one,
                0,
                0,
            )
            // Accepted without the line, both of them, and refused by it alone.
            &&& bytes_are_named(k, zero, 0) && bytes_are_named(k, one, 0)
            &&& !copy_is_found(k, zero, 0) && !copy_is_named(k, zero, 0)
            &&& !copy_is_found(k, one, 0) && !copy_is_named(k, one, 0)
            &&& copy_is_named(k, zero, 0) == (bytes_are_named(k, zero, 0) && copy_is_found(
                k,
                zero,
                0,
            ))
            &&& copy_is_found(copies_a_row(true), zero, 0)
        }),
{
    let (k, twin) = (copies_a_row(false), copies_a_row(true));
    let e = k.events[0];
    let (zero, one) = (copied_row_0(0), copied_row_0(1));
    let a = zero.args;
    lemma_exact_by_the_word(false, 0);
    lemma_exact_by_the_word(false, 1);
    lemma_bytes_are_named(0);
    lemma_bytes_are_named(1);
    let (m0, m1) = (entry(zero), exit(zero));
    assert(e.reads == seq![read(0, 0, 8)] && e.writes == seq![written(1, 0, 4)]);
    lemma_one_read(m0, a, read(0, 0, 8));
    lemma_one_read(entry(one), a, read(0, 0, 8));
    lemma_piece_reads(m0, a, 0, 0, 8);
    lemma_piece_reads(entry(one), a, 0, 0, 8);
    lemma_one_write(m0, a, written(1, 0, 4));
    lemma_piece_writes(m0, a, 1, 0, 4);
    assert(addr_plus(byte(0), 0) == byte(0) && addr_plus(byte(512), 0) == byte(512));
    assert(views_index_words(a, e.writes) =~= ISet::<Addr>::empty()) by {
        lemma_no_words(a);
    }
    // The table's byte 768 decides, and no read of the event has it.
    let x = byte(768);
    lemma_words_of_row(a);
    assert(!views_footprint(m0, a, e.reads).contains(x));
    assert(!views_footprint(entry(one), a, e.reads).contains(x));
    assert(k.inputs[0].view == picked_row());
    assert(!copy_is_found(k, zero, 0) && !copy_is_found(k, one, 0)) by {
        reveal(copy_is_found);
        assert(view_index_words(a, picked_row()).contains(x));
    }
    reveal(copy_is_named);
    assert(copy_is_found(twin, zero, 0)) by {
        lemma_twin_is_found();
    }
}

/// A piece that is written, and the output, need no word.
proof fn lemma_no_words(a: Args)
    ensures
        forall|x: Addr| !#[trigger] views_index_words(a, seq![written(1, 0, 4)]).contains(x),
        forall|x: Addr| !#[trigger] view_index_words(a, one_word(1)).contains(x),
        forall|x: Addr| !#[trigger] affine_reads(a, Seq::empty(), constant(1)).contains(x),
        forall|i: int, x: Addr| !#[trigger] affine_reads(a, seq![i], constant(1)).contains(x),
{
    assert(constant(1).words.len() == 0 && constant(0).words.len() == 0);
    let (v, w) = (written(1, 0, 4), one_word(1));
    assert(v.write_units[0].offset == constant(0) && w.write_units[0].offset == constant(0));
    assert(w.cells[0].offset == constant(0));
    assert forall|x: Addr| !#[trigger] views_index_words(a, seq![v]).contains(x) by {
        if views_index_words(a, seq![v]).contains(x) {
            assert(view_index_words(a, seq![v][0]).contains(x));
        }
    }
}

/// The table's word lies at its first four bytes, at any point.
proof fn lemma_word_lies(a: Args, pt: Point)
    requires
        a == copied_row_0(0).args,
    ensures
        word_addr(a, pt, picks()) == Some(byte(768)),
        word_bytes(a, pt, picks()) == byte_range(byte(768), 4),
{
    lemma_constant(pool_and(0, 0), a, pt, 0);
    assert(a.base[BufferId(2)] == byte(768));
    assert(addr_plus(byte(768), word_width(WordKind::U32) as int * 0) == byte(768));
}

/// The words of the picked row are the four bytes of the table's word.
proof fn lemma_words_of_row(a: Args)
    requires
        a == copied_row_0(0).args,
    ensures
        forall|x: Addr| #[trigger]
            view_index_words(a, picked_row()).contains(x) <==> byte_range(byte(768), 4).contains(x),
{
    let (v, pt) = (picked_row(), seq![0int, 0, 0]);
    let m = pool_and(0, 0);
    lemma_constant(m, a, pt, 1);
    assert(v.bounds[0] == linear(1) && v.bounds[1] == linear(1) && v.bounds[2] == linear(1));
    assert(in_box(a, pt, v.rank, v.bounds));
    assert(v.cells[0].offset.words[0].1 == picks());
    assert(addr_plus(byte(768), 0) == byte(768));
    assert forall|x: Addr| #[trigger]
        view_index_words(a, v).contains(x) <==> byte_range(byte(768), 4).contains(x) by {
        if byte_range(byte(768), 4).contains(x) {
            lemma_word_lies(a, pt);
            assert(word_bytes(a, pt, v.cells[0].offset.words[0].1).contains(x));
            assert(affine_reads(a, pt, v.cells[0].offset).contains(x));
            assert(cells_reads(a, pt, v.cells).contains(x));
        }
        if view_index_words(a, v).contains(x) {
            let q = choose|q: Point| #[trigger]
                in_box(a, q, v.rank, v.bounds) && (guards_reads(a, q, v.guards).contains(x)
                    || cells_reads(a, q, v.cells).contains(x) || cells_reads(
                    a,
                    q,
                    v.write_units,
                ).contains(x));
            lemma_word_lies(a, q);
            assert(cells_reads(a, q, v.cells).contains(x));
            assert(affine_reads(a, q, v.cells[0].offset).contains(x));
            assert(word_bytes(a, q, v.cells[0].offset.words[0].1).contains(x));
        }
    }
}

/// The twin's event reads the table, so it reads the word.
proof fn lemma_twin_is_found()
    ensures
        copy_is_found(copies_a_row(true), copied_row_0(0), 0),
{
    let (k, ev) = (copies_a_row(true), copied_row_0(0));
    let (a, m0) = (ev.args, entry(ev));
    let (e, p) = (k.events[0], k.inputs[0]);
    lemma_words_of_row(a);
    lemma_no_words(a);
    lemma_no_pin();
    lemma_two_reads(m0, a, read(0, 0, 8), read(2, 0, 4));
    lemma_piece_reads(m0, a, 2, 0, 4);
    assert(addr_plus(byte(768), 0) == byte(768));
    assert(e.reads == seq![read(0, 0, 8), read(2, 0, 4)]);
    assert(p.zero.len() == 0 && p.view == picked_row() && k.outputs[0].view == one_word(1));
    reveal(copy_is_found);
}

} // verus!
