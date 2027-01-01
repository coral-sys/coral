//! **A word of a table in device memory** (`table_word`), as the `Apart` fact of a cache write and
//! the record's tables read it, and the tables of a record that say which positions its requests
//! have ([`PageTables`]).
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData;
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use {
    super::{staged_bytes, table_range, uploaded, StagedTable, Upload},
    coral_spec::execution::memory::{
        addr_plus, byte_range, decode_word, eval_linear, read_bytes, sum_strides, sum_terms,
        word_value, word_width, Addr, Args, BufferId, Linear, Mem, Point, Word,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The words of a buffer
/// Word `i` of kind `kind` of buffer `b`, in memory `m`.
// verus-lint: allow(no-new-open-spec): the core's own word at a constant index; a caller meets it with its term's word
pub open spec fn buffer_word(m: Mem, args: Args, b: BufferIx, kind: WordKindData, i: int) -> Option<
    int,
> {
    word_value(
        m,
        args,
        Seq::empty(),
        Word {
            buffer: BufferId(b.0 as nat),
            index: Linear { constant: i, terms: Seq::empty(), stride_terms: Seq::empty() },
            kind: kind.den(),
        },
    )
}

/// Word `i` of a table that starts at word `t.at` of its buffer, both counted in words of kind
/// `kind`. The tables of one record share a buffer.
// verus-lint: allow(no-new-open-spec): `buffer_word` at the table's place
pub open spec fn table_word(m: Mem, args: Args, t: TableAt, kind: WordKindData, i: int) -> Option<
    int,
> {
    buffer_word(m, args, BufferIx(t.buf), kind, t.at + i)
}

/// **The first `n` words of a table in memory `m`**, as numbers, if every one of them is there. A
/// table's meaning speaks of these values (for one written in a block, they are its
/// `column::words_of`), so a memory that holds the same words holds the same meaning.
#[verifier::opaque]
pub open spec fn table_words(m: Mem, args: Args, t: TableAt, kind: WordKindData, n: nat) -> Option<
    Seq<int>,
> {
    if forall|i: int| 0 <= i < n ==> #[trigger] table_word(m, args, t, kind, i) is Some {
        Some(Seq::new(n, |i: int| table_word(m, args, t, kind, i)->Some_0))
    } else {
        None
    }
}

/// Word `i` of a table whose words are `w` is `w[i]`.
pub proof fn lemma_table_word(
    m: Mem,
    args: Args,
    t: TableAt,
    kind: WordKindData,
    n: nat,
    w: Seq<int>,
    i: int,
)
    requires
        table_words(m, args, t, kind, n) == Some(w),
        0 <= i < w.len(),
    ensures
        w.len() == n,
        table_word(m, args, t, kind, i) == Some(w[i]),
{
    reveal(table_words);
}

/// **A memory whose table words are `w`, one by one, has the table words `w`.**
pub proof fn lemma_table_words(m: Mem, args: Args, t: TableAt, kind: WordKindData, w: Seq<int>)
    requires
        forall|i: int|
            0 <= i < w.len() ==> #[trigger] table_word(m, args, t, kind, i) == Some(w[i]),
    ensures
        table_words(m, args, t, kind, w.len()) == Some(w),
{
    reveal(table_words);
    assert(forall|i: int| 0 <= i < w.len() ==> #[trigger] table_word(m, args, t, kind, i) is Some);
    assert(Seq::new(w.len(), |i: int| table_word(m, args, t, kind, i)->Some_0) =~= w);
}

/// A word whose index is `i` at a point is the buffer's word `i`.
pub proof fn lemma_buffer_word(
    m: Mem,
    args: Args,
    q: Point,
    l: Linear,
    b: BufferIx,
    kind: WordKindData,
    i: int,
)
    requires
        eval_linear(args, q, l) == Some(i),
    ensures
        word_value(m, args, q, Word { buffer: BufferId(b.0 as nat), index: l, kind: kind.den() })
            == buffer_word(m, args, b, kind, i),
{
    reveal(sum_terms);
    reveal(sum_strides);
    let k = Linear { constant: i, terms: Seq::empty(), stride_terms: Seq::empty() };
    assert(eval_linear(args, Seq::empty(), k) == Some(i));
}

/// The value of a word, read from its bytes.
pub proof fn lemma_word_of_bytes(m: Mem, args: Args, b: BufferIx, kind: WordKindData, i: int)
    ensures
        buffer_word(m, args, b, kind, i) == if args.base.contains_key(BufferId(b.0 as nat)) {
            match read_bytes(
                m,
                addr_plus(args.base[BufferId(b.0 as nat)], word_width(kind.den()) * i),
                word_width(kind.den()),
            ) {
                Some(bs) => Some(decode_word(kind.den(), bs)),
                None => None,
            }
        } else {
            None
        },
{
    reveal(sum_terms);
    reveal(sum_strides);
}

/// Bytes that no staged table meets read the same at the upload's end.
pub(super) proof fn lemma_bytes_kept(
    m0: Mem,
    m1: Mem,
    args: Args,
    tables: Seq<StagedTable>,
    a: Addr,
    width: nat,
)
    requires
        uploaded(m0, m1, args, tables),
        forall|t: int|
            0 <= t < tables.len() ==> table_range(args, #[trigger] tables[t]).disjoint(
                byte_range(a, width),
            ),
    ensures
        read_bytes(m1, a, width) == read_bytes(m0, a, width),
{
    reveal(staged_bytes);
    reveal(uploaded);
    assert forall|j: int| 0 <= j < width implies #[trigger] m1.bytes.contains_key(addr_plus(a, j))
        == m0.bytes.contains_key(addr_plus(a, j)) && (m0.bytes.contains_key(addr_plus(a, j))
        ==> m1.bytes[addr_plus(a, j)] == m0.bytes[addr_plus(a, j)]) by {
        let x = addr_plus(a, j);
        assert(byte_range(a, width).contains(x));
        assert(!staged_bytes(args, tables).contains(x));
        assert(staged_bytes(args, tables).complement().contains(x));
    }
    if read_bytes(m0, a, width) is Some {
        assert forall|j: int| 0 <= j < width implies #[trigger] m1.bytes.contains_key(
            addr_plus(a, j),
        ) by {
            assert(m0.bytes.contains_key(addr_plus(a, j)));
        }
        assert forall|j: int| 0 <= j < width implies m1.bytes[#[trigger] addr_plus(a, j)]
            == m0.bytes[addr_plus(a, j)] by {
            assert(m0.bytes.contains_key(addr_plus(a, j)));
            assert(m1.bytes.contains_key(addr_plus(a, j)));
        }
        assert(Seq::new(width, |j: int| m1.bytes[addr_plus(a, j)]) =~= Seq::new(
            width,
            |j: int| m0.bytes[addr_plus(a, j)],
        ));
    } else {
        let j = choose|j: int| 0 <= j < width && !#[trigger] m0.bytes.contains_key(addr_plus(a, j));
        assert(!m1.bytes.contains_key(addr_plus(a, j)));
    }
}

// ---------------------------------------------------------------- What the requests held before
// the step
/// The tables of a record that say where its requests' cached positions are, and the store that
/// holds those positions.
pub ghost struct PageTables {
    /// The store.
    pub store: int,
    /// The block table's buffer, which holds nothing else: `rows` rows of `width` page words, one
    /// row for each batched request.
    pub block: BufferIx,
    /// The lengths after the step, one for each batched request.
    pub lens: TableAt,
    /// The query starts: the step's tokens of batched request `r` are `starts[r] .. starts[r + 1]`.
    pub starts: TableAt,
    /// The kind of all their words.
    pub kind: WordKindData,
    /// The rows of the block table.
    pub rows: int,
    /// The page words of a row.
    pub width: int,
}

/// The length of batched request `r` before the step, as the staged tables give it: its length
/// after the step less the step's own tokens.
// verus-lint: allow(no-new-open-spec): the three words the fact's guard reads
pub open spec fn old_length(up: Upload, t: PageTables, r: int) -> int {
    let word = |b: TableAt, i: int| table_word(up.end@, up.args@, b, t.kind, i)->Some_0;
    word(t.lens, r) - (word(t.starts, r + 1) - word(t.starts, r))
}

} // verus!
