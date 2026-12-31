//! Writers and den facts of the leaves and pairs, and of linear forms, words, affine forms and
//! cells.
use super::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Leaf and pair writers, and their
// den facts
pub(super) proof fn lemma_i64(a: i64, b: i64)
    requires
        tree_i64(a) == tree_i64(b),
    ensures
        a == b,
{
    assert(a as u64 == b as u64 ==> a == b) by (bit_vector);
}

pub(super) fn put_i64(out: &mut Vec<Tok>, x: i64)
    ensures
        final(out)@ == old(out)@ + enc(tree_i64(x)),
{
    put_leaf(out, x as u64);
}

pub(super) fn put_u64_ref(out: &mut Vec<Tok>, x: &u64)
    ensures
        final(out)@ == old(out)@ + enc(tree_u64(*x)),
{
    put_leaf(out, *x);
}

pub(super) proof fn lemma_u64(a: u64, b: u64)
    requires
        tree_u64(a) == tree_u64(b),
    ensures
        a == b,
{
}

pub(super) fn put_u8_ref(out: &mut Vec<Tok>, x: &u8)
    ensures
        final(out)@ == old(out)@ + enc(tree_u8(*x)),
{
    put_leaf(out, *x as u64);
}

pub(super) proof fn lemma_u8(a: u8, b: u8)
    requires
        tree_u8(a) == tree_u8(b),
    ensures
        a == b,
{
}

pub(super) fn put_var(out: &mut Vec<Tok>, v: &VarData)
    ensures
        final(out)@ == old(out)@ + enc(tree_var(*v)),
{
    let ghost start = out@;
    put_open(out);
    match v {
        VarData::Param(p) => {
            put_leaf(out, 1);
            put_index(out, K_PARAM, p.0);
            put_close(out);
            proof {
                lemma_node2(start, KeyTree::Number(1), KeyTree::Index(K_PARAM, p.0), out@);
            }
        },
        _ => {
            let (tag, x): (u64, u64) = match v {
                VarData::Dim(d) => (0, *d),
                VarData::ItemDiv(m) => (2, *m),
                VarData::ItemMod(m) => (3, *m),
                VarData::Param(p) => (1, p.0),
            };
            put_leaf(out, tag);
            put_leaf(out, x);
            put_close(out);
            proof {
                lemma_node2(start, KeyTree::Number(tag), KeyTree::Number(x), out@);
                assert(tree_var(*v) == KeyTree::Node(
                    seq![KeyTree::Number(tag), KeyTree::Number(x)],
                ));
            }
        },
    }
}

pub(super) proof fn lemma_var_den(a: VarData, b: VarData)
    requires
        tree_var(a) == tree_var(b),
    ensures
        a.den() == b.den(),
{
    let ta = tree_var(a);
    let tb = tree_var(b);
    match (a, b) {
        (VarData::Dim(x), VarData::Dim(y)) => {
            assert(seq![KeyTree::Number(0), KeyTree::Number(x)][1] == seq![
                KeyTree::Number(0),
                KeyTree::Number(y),
            ][1]);
        },
        (VarData::Param(x), VarData::Param(y)) => {
            assert(seq![KeyTree::Number(1), KeyTree::Index(K_PARAM, x.0)][1] == seq![
                KeyTree::Number(1),
                KeyTree::Index(K_PARAM, y.0),
            ][1]);
        },
        (VarData::ItemDiv(x), VarData::ItemDiv(y)) => {
            assert(seq![KeyTree::Number(2), KeyTree::Number(x)][1] == seq![
                KeyTree::Number(2),
                KeyTree::Number(y),
            ][1]);
        },
        (VarData::ItemMod(x), VarData::ItemMod(y)) => {
            assert(seq![KeyTree::Number(3), KeyTree::Number(x)][1] == seq![
                KeyTree::Number(3),
                KeyTree::Number(y),
            ][1]);
        },
        _ => {
            if let (KeyTree::Node(sa), KeyTree::Node(sb)) = (ta, tb) {
                assert(sa[0] == sb[0]);
            }
        },
    }
}

pub(super) fn put_term(out: &mut Vec<Tok>, t: &(i64, VarData))
    ensures
        final(out)@ == old(out)@ + enc(tree_term(*t)),
{
    let ghost start = out@;
    put_open(out);
    put_i64(out, t.0);
    put_var(out, &t.1);
    put_close(out);
    proof {
        lemma_node2(start, tree_i64(t.0), tree_var(t.1), out@);
    }
}

pub(super) proof fn lemma_term_den(a: (i64, VarData), b: (i64, VarData))
    requires
        tree_term(a) == tree_term(b),
    ensures
        a.0 == b.0,
        a.1.den() == b.1.den(),
{
    let sa = seq![tree_i64(a.0), tree_var(a.1)];
    let sb = seq![tree_i64(b.0), tree_var(b.1)];
    assert(sa[0] == sb[0] && sa[1] == sb[1]);
    lemma_i64(a.0, b.0);
    lemma_var_den(a.1, b.1);
}

pub(super) fn put_stride(out: &mut Vec<Tok>, t: &(u64, u64))
    ensures
        final(out)@ == old(out)@ + enc(tree_stride(*t)),
{
    let ghost start = out@;
    put_open(out);
    put_leaf(out, t.0);
    put_index(out, K_PARAM, t.1);
    put_close(out);
    proof {
        lemma_node2(start, KeyTree::Number(t.0), KeyTree::Index(K_PARAM, t.1), out@);
    }
}

pub(super) proof fn lemma_stride(a: (u64, u64), b: (u64, u64))
    requires
        tree_stride(a) == tree_stride(b),
    ensures
        a == b,
{
    let sa = seq![KeyTree::Number(a.0), KeyTree::Index(K_PARAM, a.1)];
    let sb = seq![KeyTree::Number(b.0), KeyTree::Index(K_PARAM, b.1)];
    assert(sa[0] == sb[0] && sa[1] == sb[1]);
}

pub(super) fn put_terms(out: &mut Vec<Tok>, v: &Vec<(i64, VarData)>)
    ensures
        final(out)@ == old(out)@ + enc(trees_term(v@)),
{
    let ghost start = out@;
    let ghost m = v@.map_values(|e: (i64, VarData)| tree_term(e));
    put_open(out);
    let mut i: usize = 0;
    proof {
        lemma_from_unfold(m.subrange(0, 0), 0);
    }
    while i < v.len()
        invariant
            i <= v@.len(),
            m == v@.map_values(|e: (i64, VarData)| tree_term(e)),
            out@ == start + seq![Tok::Open] + enc_from(m.subrange(0, i as int), 0),
        decreases v@.len() - i,
    {
        put_term(out, &v[i]);
        proof {
            assert(m[i as int] == tree_term(v@[i as int]));
            lemma_from_push(m.subrange(0, i as int), m[i as int], 0);
            assert(m.subrange(0, i + 1) =~= m.subrange(0, i as int).push(m[i as int]));
            assert(out@ =~= start + seq![Tok::Open] + enc_from(m.subrange(0, i + 1), 0));
        }
        i += 1;
    }
    put_close(out);
    proof {
        assert(m.subrange(0, v@.len() as int) =~= m);
        lemma_node_bytes(start, m, enc_from(m, 0));
        assert(out@ =~= start + seq![Tok::Open] + enc_from(m, 0) + seq![Tok::Close]);
    }
}

pub(super) proof fn lemma_terms(a: Seq<(i64, VarData)>, b: Seq<(i64, VarData)>)
    requires
        trees_term(a) == trees_term(b),
    ensures
        a.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())) == b.map_values(
            |t: (i64, VarData)| (t.0 as int, t.1.den()),
        ),
{
    let ma = a.map_values(|e: (i64, VarData)| tree_term(e));
    let mb = b.map_values(|e: (i64, VarData)| tree_term(e));
    assert(ma == mb);
    assert(ma.len() == a.len() && mb.len() == b.len());
    assert forall|i: int| 0 <= i < a.len() implies (a[i].0 as int, a[i].1.den()) == (
        b[i].0 as int,
        b[i].1.den(),
    ) by {
        assert(ma[i] == mb[i]);
        lemma_term_den(a[i], b[i]);
    }
    assert(a.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())) =~= b.map_values(
        |t: (i64, VarData)| (t.0 as int, t.1.den()),
    ));
}

// ---------------------------------------------------------------- Linear, word, affine, cell
pub(super) fn put_linear(out: &mut Vec<Tok>, l: &LinearData)
    ensures
        final(out)@ == old(out)@ + enc(tree_linear(*l)),
{
    let ghost start = out@;
    put_open(out);
    put_i64(out, l.constant);
    put_terms(out, &l.terms);
    put_strides(out, &l.stride_terms);
    put_close(out);
    proof {
        lemma_node3(
            start,
            tree_i64(l.constant),
            trees_term(l.terms@),
            trees_stride(l.stride_terms@),
            out@,
        );
    }
}

pub(super) proof fn lemma_linear_den(a: LinearData, b: LinearData)
    requires
        tree_linear(a) == tree_linear(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![tree_i64(a.constant), trees_term(a.terms@), trees_stride(a.stride_terms@)];
    let sb = seq![tree_i64(b.constant), trees_term(b.terms@), trees_stride(b.stride_terms@)];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2]);
    lemma_i64(a.constant, b.constant);
    lemma_terms(a.terms@, b.terms@);
    lemma_strides(a.stride_terms@, b.stride_terms@);
    assert(a.stride_terms@ =~= b.stride_terms@);
}

/// Writes a linear form that is a position in buffer `b`, counted in units of `w` bytes.
pub(super) fn put_linear_at(out: &mut Vec<Tok>, b: u64, w: u64, l: &LinearData)
    ensures
        final(out)@ == old(out)@ + enc(tree_linear_at(b, w, *l)),
{
    let ghost start = out@;
    put_open(out);
    put_pos(out, b, w, l.constant as u64);
    put_terms(out, &l.terms);
    put_strides(out, &l.stride_terms);
    put_close(out);
    proof {
        lemma_node3(
            start,
            KeyTree::Position(b, w, l.constant as u64),
            trees_term(l.terms@),
            trees_stride(l.stride_terms@),
            out@,
        );
    }
}

/// Equal position trees: equal linear forms.
pub(super) proof fn lemma_linear_at_den(b: u64, w: u64, x: LinearData, y: LinearData)
    requires
        tree_linear_at(b, w, x) == tree_linear_at(b, w, y),
    ensures
        x.den() == y.den(),
{
    let sa = seq![
        KeyTree::Position(b, w, x.constant as u64),
        trees_term(x.terms@),
        trees_stride(x.stride_terms@),
    ];
    let sb = seq![
        KeyTree::Position(b, w, y.constant as u64),
        trees_term(y.terms@),
        trees_stride(y.stride_terms@),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2]);
    lemma_i64(x.constant, y.constant);
    lemma_terms(x.terms@, y.terms@);
    lemma_strides(x.stride_terms@, y.stride_terms@);
    assert(x.stride_terms@ =~= y.stride_terms@);
}

/// Writes an affine form that is a byte offset in buffer `b`.
pub(super) fn put_affine_at(out: &mut Vec<Tok>, b: u64, a: &AffineData)
    ensures
        final(out)@ == old(out)@ + enc(tree_affine_at(b, *a)),
{
    let ghost start = out@;
    put_open(out);
    put_linear_at(out, b, 1, &a.linear);
    put_wterms(out, &a.words);
    put_close(out);
    proof {
        lemma_node2(start, tree_linear_at(b, 1, a.linear), trees_word_term(a.words@), out@);
    }
}

/// Equal offset trees: equal affine forms.
pub(super) proof fn lemma_affine_at_den(b: u64, x: AffineData, y: AffineData)
    requires
        tree_affine_at(b, x) == tree_affine_at(b, y),
    ensures
        x.den() == y.den(),
{
    let sa = seq![tree_linear_at(b, 1, x.linear), trees_word_term(x.words@)];
    let sb = seq![tree_linear_at(b, 1, y.linear), trees_word_term(y.words@)];
    assert(sa[0] == sb[0] && sa[1] == sb[1]);
    lemma_linear_at_den(b, 1, x.linear, y.linear);
    lemma_wterms(x.words@, y.words@);
}

/// The width of a word kind.
pub(super) fn word_kind_bytes(k: &WordKindData) -> (w: u64)
    ensures
        w == kind_width(*k),
{
    match k {
        WordKindData::U8 => 1,
        WordKindData::U32 | WordKindData::I32 => 4,
        WordKindData::U64 | WordKindData::I64 => 8,
    }
}

pub(super) fn put_kind(out: &mut Vec<Tok>, k: &WordKindData)
    ensures
        final(out)@ == old(out)@ + enc(tree_kind(*k)),
{
    let tag: u64 = match k {
        WordKindData::U8 => 0,
        WordKindData::U32 => 1,
        WordKindData::I32 => 2,
        WordKindData::U64 => 3,
        WordKindData::I64 => 4,
    };
    put_leaf(out, tag);
}

pub(super) proof fn lemma_kind_den(a: WordKindData, b: WordKindData)
    requires
        tree_kind(a) == tree_kind(b),
    ensures
        a.den() == b.den(),
{
}

pub(super) fn put_word(out: &mut Vec<Tok>, w: &WordData)
    ensures
        final(out)@ == old(out)@ + enc(tree_word(*w)),
{
    let ghost start = out@;
    put_open(out);
    put_index(out, K_BUFFER, w.buffer.0);
    let width = word_kind_bytes(&w.kind);
    put_linear_at(out, w.buffer.0, width, &w.index);
    put_kind(out, &w.kind);
    put_close(out);
    proof {
        lemma_node3(
            start,
            KeyTree::Index(K_BUFFER, w.buffer.0),
            tree_linear_at(w.buffer.0, kind_width(w.kind), w.index),
            tree_kind(w.kind),
            out@,
        );
    }
}

pub(super) proof fn lemma_word_den(a: WordData, b: WordData)
    requires
        tree_word(a) == tree_word(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![
        KeyTree::Index(K_BUFFER, a.buffer.0),
        tree_linear_at(a.buffer.0, kind_width(a.kind), a.index),
        tree_kind(a.kind),
    ];
    let sb = seq![
        KeyTree::Index(K_BUFFER, b.buffer.0),
        tree_linear_at(b.buffer.0, kind_width(b.kind), b.index),
        tree_kind(b.kind),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2]);
    lemma_kind_den(a.kind, b.kind);
    assert(a.buffer.0 == b.buffer.0 && kind_width(a.kind) == kind_width(b.kind));
    lemma_linear_at_den(a.buffer.0, kind_width(a.kind), a.index, b.index);
}

pub(super) fn put_wterm(out: &mut Vec<Tok>, t: &(i64, WordData))
    ensures
        final(out)@ == old(out)@ + enc(tree_word_term(*t)),
{
    let ghost start = out@;
    put_open(out);
    put_i64(out, t.0);
    put_word(out, &t.1);
    put_close(out);
    proof {
        lemma_node2(start, tree_i64(t.0), tree_word(t.1), out@);
    }
}

pub(super) fn put_wterms(out: &mut Vec<Tok>, v: &Vec<(i64, WordData)>)
    ensures
        final(out)@ == old(out)@ + enc(trees_word_term(v@)),
{
    let ghost start = out@;
    let ghost m = v@.map_values(|e: (i64, WordData)| tree_word_term(e));
    put_open(out);
    let mut i: usize = 0;
    proof {
        lemma_from_unfold(m.subrange(0, 0), 0);
    }
    while i < v.len()
        invariant
            i <= v@.len(),
            m == v@.map_values(|e: (i64, WordData)| tree_word_term(e)),
            out@ == start + seq![Tok::Open] + enc_from(m.subrange(0, i as int), 0),
        decreases v@.len() - i,
    {
        put_wterm(out, &v[i]);
        proof {
            assert(m[i as int] == tree_word_term(v@[i as int]));
            lemma_from_push(m.subrange(0, i as int), m[i as int], 0);
            assert(m.subrange(0, i + 1) =~= m.subrange(0, i as int).push(m[i as int]));
            assert(out@ =~= start + seq![Tok::Open] + enc_from(m.subrange(0, i + 1), 0));
        }
        i += 1;
    }
    put_close(out);
    proof {
        assert(m.subrange(0, v@.len() as int) =~= m);
        lemma_node_bytes(start, m, enc_from(m, 0));
        assert(out@ =~= start + seq![Tok::Open] + enc_from(m, 0) + seq![Tok::Close]);
    }
}

pub(super) proof fn lemma_wterms(a: Seq<(i64, WordData)>, b: Seq<(i64, WordData)>)
    requires
        trees_word_term(a) == trees_word_term(b),
    ensures
        a.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())) == b.map_values(
            |w: (i64, WordData)| (w.0 as int, w.1.den()),
        ),
{
    let ma = a.map_values(|e: (i64, WordData)| tree_word_term(e));
    let mb = b.map_values(|e: (i64, WordData)| tree_word_term(e));
    assert(ma == mb);
    assert(ma.len() == a.len() && mb.len() == b.len());
    assert forall|i: int| 0 <= i < a.len() implies (a[i].0 as int, a[i].1.den()) == (
        b[i].0 as int,
        b[i].1.den(),
    ) by {
        assert(ma[i] == mb[i]);
        let sa = seq![tree_i64(a[i].0), tree_word(a[i].1)];
        let sb = seq![tree_i64(b[i].0), tree_word(b[i].1)];
        assert(sa[0] == sb[0] && sa[1] == sb[1]);
        lemma_i64(a[i].0, b[i].0);
        lemma_word_den(a[i].1, b[i].1);
    }
    assert(a.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())) =~= b.map_values(
        |w: (i64, WordData)| (w.0 as int, w.1.den()),
    ));
}

pub(super) fn put_affine(out: &mut Vec<Tok>, a: &AffineData)
    ensures
        final(out)@ == old(out)@ + enc(tree_affine(*a)),
{
    let ghost start = out@;
    put_open(out);
    put_linear(out, &a.linear);
    put_wterms(out, &a.words);
    put_close(out);
    proof {
        lemma_node2(start, tree_linear(a.linear), trees_word_term(a.words@), out@);
    }
}

pub(super) proof fn lemma_affine_den(a: AffineData, b: AffineData)
    requires
        tree_affine(a) == tree_affine(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![tree_linear(a.linear), trees_word_term(a.words@)];
    let sb = seq![tree_linear(b.linear), trees_word_term(b.words@)];
    assert(sa[0] == sb[0] && sa[1] == sb[1]);
    lemma_linear_den(a.linear, b.linear);
    lemma_wterms(a.words@, b.words@);
}

pub(super) fn put_cell(out: &mut Vec<Tok>, c: &CellData)
    ensures
        final(out)@ == old(out)@ + enc(tree_cell(*c)),
{
    let ghost start = out@;
    put_open(out);
    put_index(out, K_BUFFER, c.buffer.0);
    put_affine_at(out, c.buffer.0, &c.offset);
    put_leaf(out, c.width);
    put_close(out);
    proof {
        lemma_node3(
            start,
            KeyTree::Index(K_BUFFER, c.buffer.0),
            tree_affine_at(c.buffer.0, c.offset),
            KeyTree::Number(c.width),
            out@,
        );
    }
}

pub(super) proof fn lemma_cell_den(a: CellData, b: CellData)
    requires
        tree_cell(a) == tree_cell(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![
        KeyTree::Index(K_BUFFER, a.buffer.0),
        tree_affine_at(a.buffer.0, a.offset),
        KeyTree::Number(a.width),
    ];
    let sb = seq![
        KeyTree::Index(K_BUFFER, b.buffer.0),
        tree_affine_at(b.buffer.0, b.offset),
        KeyTree::Number(b.width),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2]);
    lemma_affine_at_den(a.buffer.0, a.offset, b.offset);
}

/// Lists of linear forms with equal trees denote the same list.
pub(super) proof fn lemma_linears_eq(a: Seq<LinearData>, b: Seq<LinearData>)
    requires
        trees_linear(a) == trees_linear(b),
    ensures
        linears_den(a) == linears_den(b),
{
    lemma_linears(a, b);
    assert(linears_den(a) =~= linears_den(b));
}

pub(super) proof fn lemma_affines_eq(a: Seq<AffineData>, b: Seq<AffineData>)
    requires
        trees_affine(a) == trees_affine(b),
    ensures
        affines_den(a) == affines_den(b),
{
    lemma_affines(a, b);
    assert(affines_den(a) =~= affines_den(b));
}

pub(super) proof fn lemma_cells_eq(a: Seq<CellData>, b: Seq<CellData>)
    requires
        trees_cell(a) == trees_cell(b),
    ensures
        cells_den(a) == cells_den(b),
{
    lemma_cells(a, b);
    assert(cells_den(a) =~= cells_den(b));
}

} // verus!
