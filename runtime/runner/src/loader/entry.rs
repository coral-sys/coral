//! **A weight's entry fact holds of the memory that the load record starts from.** The load plan
//! says, for each weight leaf, that a host buffer stores the leaf's value. Two things make that
//! true. First, the buffer has the bytes of the source's tensors as the files store them, one
//! tensor after another, written before the run begins. Second, the fact's view reads element `e`
//! where the file has it. The buffer's address is a name of the session's (`HostAddresses`), which
//! no driver gets, and nothing here speaks of it after record 0 has started.
//!
//! The second is about the plan, so it is checked on the plan's data ([`whole_array`]), once, when
//! the plan is opened: one cell of the stored width, no guard, lane 0, element `e` at byte `width *
//! e`. A transposed or shifted view is refused. The view of a weight of codes and scales has two
//! cells, one of each, and its buffer has the scales after the codes, in the form that a kernel
//! reads (`entry_pairs`, `entry_scaled`).
use crate::loader::entry_scaled::check_scaled;
use crate::loader::places::SourceTensorPlaces;
use crate::loader::same_words;
use coral_runtime_plugin::plugin::checkpoint::file::{stored_len, CheckpointFile};
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData};
use coral_plan_ir::model::{ModelData, WeightSourceData};
use coral_plan_ir::plugin::codec::CodecList;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::terms::is_elem;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_spec::model::eval::Env;
use coral_spec::execution::memory::{Args, Mem, Names};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::loader::entry_scaled::{lemma_scaled_lands, scaled_checked},
    crate::loader::{
        array_element, checkpoint_weights, lemma_places_of, lemma_source_checked,
        lemma_source_stored, source_checked, all_sources_checked,
    },
    coral_runtime_plugin::plugin::checkpoint::served::{source_element, source_holds, source_leaf},
    coral_graph_ir::plugin::op::attr_words,
    coral_plan_ir::{
        data::{affines_den, cells_den, linears_den},
        model::{elements_of, same_spec, weights_ok},
        plugin::{codec::cell_at, library::codecs_of},
    },
    coral_runtime_plugin::plugin::checkpoint::file::{places_in, stored},
    coral_spec::execution::kernel_contract::elem_affine,
    coral_spec::model::eval::{CodecEnv, CodecId, Outcome, Scalar, Tensor},
    coral_spec::model::graph::ValueId,
    coral_spec::execution::memory::{
        addr_plus, cell_addr, cell_value, byte_range, cell_bytes, cells_bytes, cells_reads,
        eval_affine, eval_linear, footprint, guards_defined, guards_hold, guards_reads, holds,
        target_reads, in_box, read_bytes, stores_at, sum_strides, sum_terms, sum_words, target_id,
        var_val, view_scalar, Addr, Affine, BufferId, Cell, DimId, ItemKey, Linear, MemAssert,
        Point, Var,
    },
    vstd::arithmetic::mul::{
        lemma_mul_equality_converse, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_nonnegative,
    },
};

verus! {

/// The layout of a stored array, as a fact's view gives it.
pub struct ArrayLayout {
    /// The host buffer.
    pub buffer: u64,
    /// The bytes of an element, or of its code.
    pub width: u64,
    /// The elements.
    pub count: u64,
    /// The number of the view's codec.
    pub codec: u64,
    /// The key under which the record names the step that reads the leaf.
    pub key: (i64, i64),
    /// The scales after the codes. `None`: the elements are plain.
    pub scales: Option<ScaleLayout>,
}

/// The scales after the codes of one buffer, as the fact's view gives them, and their bytes.
pub struct ScaleLayout {
    /// The bytes of a scale.
    pub width: u64,
    /// The first byte of the scales.
    pub start: u64,
    /// The columns of the weight's matrix.
    pub cols: u64,
    /// The rows and the columns of a block.
    pub block: (u64, u64),
    /// The number of scales in a row of blocks.
    pub across: u64,
    /// The scales as the buffer has them. Verified startup made them from the scales in the files.
    pub bytes: Vec<u8>,
}

/// A constant term.
spec fn constant(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// **`fact` says that buffer `l.buffer` stores an array as a file does**: element `e` is the
/// `l.width` bytes from byte `l.width * e` on, for `e` below `l.count`, and it is element `e` of
/// the named leaf.
#[verifier::opaque]
pub open spec fn array_fact(fact: AssertData, l: ArrayLayout) -> bool {
    fact.den() matches MemAssert::Stores { view, target } && {
        &&& l.scales is None && view.rank == 3 && view.bounds.len() == 3 && view.guards.len() == 0
        &&& view.bounds[2] == (Linear {
            constant: l.count as int,
            terms: Seq::empty(),
            stride_terms: Seq::empty(),
        })
        &&& view.cells.len() == 1 && view.cells[0].buffer == BufferId(l.buffer as nat) && scaled(
            view.cells[0].offset,
            l.width as int,
        )
        &&& view.cells[0].dtype.width == l.width
        &&& view.codec == CodecId(l.codec as nat)
        &&& view.lane == (Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() })
        &&& target.group == (Affine {
            linear: Linear {
                constant: l.key.0 as int,
                terms: Seq::empty(),
                stride_terms: Seq::empty(),
            },
            words: Seq::empty(),
        })
        &&& target.index == (Affine {
            linear: Linear {
                constant: l.key.1 as int,
                terms: Seq::empty(),
                stride_terms: Seq::empty(),
            },
            words: Seq::empty(),
        })
        &&& target.element == elem_affine()
    }
}

/// `l` is a constant: its value.
fn constant_of(l: &LinearData) -> (r: Option<i64>)
    ensures
        r matches Some(c) ==> l.den() == constant(c as int),
{
    if l.terms.is_empty() && l.stride_terms.is_empty() {
        proof {
            assert(l.den().terms =~= Seq::empty());
            assert(l.den().stride_terms =~= Seq::empty());
        }
        Some(l.constant)
    } else {
        None
    }
}

/// `a` is a constant that reads no word: its value.
fn constant_affine_value(a: &AffineData) -> (r: Option<i64>)
    ensures
        r matches Some(c) ==> a.den() == (Affine {
            linear: constant(c as int),
            words: Seq::empty(),
        }),
{
    if a.words.is_empty() {
        proof {
            assert(a.den().words =~= Seq::empty());
        }
        constant_of(&a.linear)
    } else {
        None
    }
}

/// `a` is `c * pt[2]` at every point of three coordinates, and reads no word. (A term with
/// coefficient 0 changes nothing.)
#[verifier::opaque]
pub open spec fn scaled(a: Affine, c: int) -> bool {
    a.words.len() == 0 && forall|m: Mem, args: Args, pt: Point|
        pt.len() == 3 ==> #[trigger] eval_affine(m, args, pt, a) == Some(c * pt[2])
}

/// `a` is `c * pt[2]` for a positive `c`: that factor.
fn scale_of(a: &AffineData) -> (r: Option<u64>)
    ensures
        r matches Some(c) ==> c > 0 && scaled(a.den(), c as int),
{
    let terms = &a.linear.terms;
    if a.linear.constant != 0 || !a.linear.stride_terms.is_empty() || !a.words.is_empty() {
        return None;
    }
    let ghost ts = a.den().linear.terms;
    let mut c: i64 = 0;
    let mut i: usize = 0;
    proof {
        reveal(sum_terms);
    }
    while i < terms.len()
        invariant
            i <= terms.len(),
            *terms == a.linear.terms,
            ts == a.den().linear.terms,
            ts.len() == terms.len(),
            c >= 0,
            forall|args: Args, pt: Point|
                pt.len() == 3 ==> #[trigger] sum_terms(args, pt, ts, i as nat) == Some(c * pt[2]),
        decreases terms.len() - i,
    {
        let d = match terms[i].1 {
            VarData::Dim(d) => d,
            _ => return None,
        };
        let k = terms[i].0;
        // A coordinate with coefficient 0 adds nothing; coordinate 2 may be scaled once.
        if d >= 3 || (k != 0 && (d != 2 || c != 0 || k < 0)) {
            return None;
        }
        let ghost before = c;
        if k != 0 {
            c = k;
        }
        proof {
            assert(ts[i as int] == (k as int, Var::Dim(DimId(d as nat))));
            assert forall|args: Args, pt: Point| pt.len() == 3 implies #[trigger] sum_terms(
                args,
                pt,
                ts,
                i as nat + 1,
            ) == Some(c * pt[2]) by {
                assert(sum_terms(args, pt, ts, i as nat) == Some(before * pt[2]));
                assert(var_val(args, pt, ts[i as int].1) == Some(pt[d as int]));
                reveal_with_fuel(sum_terms, 2);
                if k == 0 {
                    assert(0 * pt[d as int] == 0);
                } else {
                    assert(before * pt[2] == 0);
                }
            }
        }
        i += 1;
    }
    if c <= 0 {
        return None;
    }
    proof {
        reveal(scaled);
        assert(a.den().words.len() == 0);
        assert(a.den().linear.stride_terms.len() == 0);
        assert forall|m: Mem, args: Args, pt: Point| pt.len() == 3 implies #[trigger] eval_affine(
            m,
            args,
            pt,
            a.den(),
        ) == Some(c * pt[2]) by {
            reveal(sum_strides);
            reveal(sum_words);
            assert(sum_terms(args, pt, ts, ts.len()) == Some(c * pt[2]));
        }
    }
    Some(c as u64)
}

/// The layout of the array that `fact` speaks of, if its view is a plain one.
pub fn whole_array(fact: &AssertData) -> (r: Option<ArrayLayout>)
    ensures
        r matches Some(l) ==> array_fact(*fact, l) && l.width > 0,
{
    let (view, target) = match fact {
        AssertData::Stores { view, target } => (view, target),
        _ => return None,
    };
    if view.rank != 3 || view.bounds.len() != 3 || !view.guards.is_empty() || view.cells.len()
        != 1 {
        return None;
    }
    let count = constant_of(&view.bounds[2])?;
    let lane = constant_of(&view.lane)?;
    let cell = &view.cells[0];
    let width = scale_of(&cell.offset)?;
    let key = (constant_affine_value(&target.group)?, constant_affine_value(&target.index)?);
    if count < 0 || lane != 0 || cell.width != width || !is_elem(&target.element) {
        return None;
    }
    let l = ArrayLayout {
        buffer: cell.buffer.0,
        width,
        count: count as u64,
        codec: view.codec,
        key,
        scales: None,
    };
    proof {
        reveal(array_fact);
        reveal(AssertData::den);
        reveal(coral_plan_ir::data::ViewData::den);
        assert(affines_den(view.guards@) =~= Seq::empty());
        assert(cells_den(view.cells@) =~= seq![view.cells@[0].den()]);
        assert(linears_den(view.bounds@)[2] == view.bounds@[2].den());
    }
    Some(l)
}

/// Memory `m` has a weight's bytes, as its files store them, from address `at` on.
// verus-lint: allow(bytes): a weight's bytes, as the core memory model's Mem.bytes holds them
#[verifier::opaque]
pub open spec fn array_at(m: Mem, at: Addr, bytes: Seq<u8>) -> bool {
    forall|k: int|
        0 <= k < bytes.len() ==> #[trigger] m.bytes.contains_key(addr_plus(at, k))
            && m.bytes[addr_plus(at, k)] == bytes[k]
}

/// The plan's codec number `codec` means what the model's source says.
#[verifier::opaque]
pub open spec fn codec_matches_source<C: CodecList>(
    cx: CodecEnv,
    codec: u64,
    source: WeightSourceData,
) -> bool {
    forall|cells: Seq<Seq<u8>>| #[trigger]
        (cx.decode)(CodecId(codec as nat), 0, cells) == C::decode_at(
            C::index_of(source.codec.id@) as int,
            attr_words(source.codec.attributes@),
            0,
            cells,
        )
}

/// `codec_matches_source` holds when the plan's codec table lists the source's codec at that
/// number. The plan verifier checks that against the model.
pub proof fn lemma_reads_as<C: CodecList>(
    table: Seq<RegisteredSpec>,
    codec: u64,
    source: WeightSourceData,
)
    requires
        codec < table.len(),
        same_spec(table[codec as int], source.codec),
    ensures
        codec_matches_source::<C>(codecs_of::<C>(table), codec, source),
{
    reveal(codec_matches_source);
    reveal(codecs_of);
}

/// What the entry fact is about: the memory that the record starts from, its arguments and names,
/// and the leaves' values.
pub ghost struct EntryState {
    /// The memory.
    pub m: Mem,
    /// The record's arguments.
    pub args: Args,
    /// Which step each source reads for.
    pub names: Names,
    /// The leaves' values.
    pub env: Env,
}

/// What makes one weight's fact true. The leaf is named, and its value is the decoded elements of
/// the bytes `from.0`, by the codec of source `from.1`. The plan's codec number means that codec.
/// The buffer has those bytes, and the layout has their count and width.
// verus-lint: allow(bytes): a weight's bytes, as the core memory model's Mem.bytes holds them
#[verifier::opaque]
pub open spec fn element_ready<C: CodecList>(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    from: (Seq<u8>, WeightSourceData),
) -> bool {
    let (bytes, source) = from;
    let v = leaf_value(x, fact, l);
    &&& leaf_named(x, fact, l)
    &&& forall|e: int|
        0 <= e < v.len() ==> array_element::<C>(source, bytes, l.width as nat, e) == Scalar::Finite(
            #[trigger] v[e],
        )
    &&& l.count == v.len() && bytes.len() == l.count * l.width
    &&& codec_matches_source::<C>(cx, l.codec, source)
    &&& x.args.base.contains_key(BufferId(l.buffer as nat)) && array_at(
        x.m,
        x.args.base[BufferId(l.buffer as nat)],
        bytes,
    )
}

/// **A weight's entry fact holds**: its view is the array as the files store it, the buffer has the
/// bytes of the weight's tensors, one after another, and the leaf's value is their decoded
/// elements.
pub proof fn lemma_weight_lands<C: CodecList>(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    from: (Seq<u8>, WeightSourceData),
)
    requires
        array_fact(fact, l),
        element_ready::<C>(cx, x, fact, l, from),
    ensures
        holds(cx, x.m, x.args, x.names, fact.den(), x.env),
{
    reveal(array_fact);
    let (view, target) = (fact.den()->Stores_view, fact.den()->Stores_target);
    assert(fact.den() == MemAssert::Stores { view, target });
    assert forall|pt: Point| #[trigger]
        in_box(x.args, pt, view.rank, view.bounds) implies guards_defined(
        x.m,
        x.args,
        pt,
        view.guards,
    ) && (guards_hold(x.m, x.args, pt, view.guards) ==> stores_at(
        cx,
        x.m,
        x.args,
        x.names,
        view,
        target,
        x.env,
        pt,
    )) by {
        lemma_element_lands::<C>(cx, x, fact, l, from, pt);
    }
}

/// **The fact reads the array's bytes and nothing else**: `count` elements of `width` bytes from
/// the buffer's base on.
pub proof fn lemma_weight_reads(m: Mem, args: Args, fact: AssertData, l: ArrayLayout)
    requires
        array_fact(fact, l),
        args.base.contains_key(BufferId(l.buffer as nat)),
    ensures
        footprint(m, args, fact.den()).subset_of(
            byte_range(args.base[BufferId(l.buffer as nat)], (l.width * l.count) as nat),
        ),
{
    reveal(array_fact);
    let (view, target) = (fact.den()->Stores_view, fact.den()->Stores_target);
    let base = args.base[BufferId(l.buffer as nat)];
    lemma_mul_nonnegative(l.width as int, l.count as int);
    assert forall|x: Addr| #[trigger] footprint(m, args, fact.den()).contains(x) implies byte_range(
        base,
        (l.width * l.count) as nat,
    ).contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, view.rank, view.bounds) && (guards_reads(
                args,
                pt,
                view.guards,
            ).contains(x) || (guards_hold(m, args, pt, view.guards) && (cells_reads(
                args,
                pt,
                view.cells,
            ).contains(x) || target_reads(args, pt, target).contains(x) || cells_bytes(
                m,
                args,
                pt,
                view.cells,
            ).contains(x))));
        reveal(scaled);
        lemma_plain_terms(m, args, pt, l.count as int);
        assert(eval_linear(args, pt, view.bounds[2]) == Some(l.count as int));
        let e = pt[2];
        assert(0 <= e < l.count);
        assert(!guards_reads(args, pt, view.guards).contains(x));
        assert(!cells_reads(args, pt, view.cells).contains(x));
        assert(!target_reads(args, pt, target).contains(x));
        assert(cell_bytes(m, args, pt, view.cells[0]).contains(x));
        lemma_mul_is_distributive_add(l.width as int, e, 1);
        lemma_mul_is_commutative(l.width as int, e + 1);
        lemma_mul_is_commutative(l.width as int, l.count as int);
        lemma_mul_inequality(e + 1, l.count as int, l.width as int);
        lemma_mul_nonnegative(l.width as int, e);
    }
}

/// The terms of a plain view at a point.
proof fn lemma_plain_terms(m: Mem, args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, constant(c)) == Some(c),
        eval_affine(m, args, pt, Affine { linear: constant(c), words: Seq::empty() }) == Some(c),
{
    reveal(sum_terms);
    reveal(sum_strides);
    reveal(sum_words);
}

/// The element term at a point.
pub(crate) proof fn lemma_elem_term(m: Mem, args: Args, pt: Point)
    requires
        pt.len() >= 3,
    ensures
        eval_affine(m, args, pt, elem_affine()) == Some(pt[2]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal(sum_strides);
    reveal(sum_words);
    let ts = elem_affine().linear.terms;
    assert(var_val(args, pt, ts[0].1) == Some(pt[2]));
    assert(sum_terms(args, pt, ts, 1) == Some(0 + 1 * pt[2]));
}

/// The bytes of element `e` in memory are those of the array.
// verus-lint: allow(bytes): a weight's bytes, as the core memory model's Mem.bytes holds them
proof fn lemma_cell_bytes(m: Mem, base: Addr, bytes: Seq<u8>, width: nat, count: int, e: int)
    requires
        array_at(m, base, bytes),
        bytes.len() == count * width,
        0 <= e < count,
    ensures
        read_bytes(m, addr_plus(base, width * e), width) == Some(cell_at(bytes, width, e)),
{
    reveal(array_at);
    lemma_mul_is_distributive_add(width as int, e, 1);
    lemma_mul_is_commutative(width as int, e + 1);
    lemma_mul_inequality(e + 1, count, width as int);
    lemma_mul_nonnegative(width as int, e);
    let a = addr_plus(base, width * e);
    assert forall|j: int| 0 <= j < width implies #[trigger] m.bytes.contains_key(addr_plus(a, j))
        && m.bytes[addr_plus(a, j)] == cell_at(bytes, width, e)[j] by {
        assert(addr_plus(a, j) == addr_plus(base, width * e + j));
        assert(m.bytes.contains_key(addr_plus(base, width * e + j)));
    }
    let read = Seq::new(width, |j: int| m.bytes[addr_plus(a, j)]);
    assert forall|j: int| 0 <= j < width implies read[j] == cell_at(bytes, width, e)[j] by {
        assert(m.bytes.contains_key(addr_plus(a, j)));
    }
    assert(read =~= cell_at(bytes, width, e));
}

/// The fact names element `pt[2]` of its leaf.
proof fn lemma_element_named(x: EntryState, fact: AssertData, l: ArrayLayout, pt: Point)
    requires
        array_fact(fact, l),
        leaf_named(x, fact, l),
        pt.len() == 3,
    ensures
        target_id(x.m, x.args, x.names, fact.den()->Stores_target, pt) == Some(
            (leaf_of(x, fact, l), pt[2]),
        ),
{
    reveal(array_fact);
    reveal(leaf_named);
    lemma_plain_terms(x.m, x.args, pt, l.key.0 as int);
    lemma_plain_terms(x.m, x.args, pt, l.key.1 as int);
    lemma_elem_term(x.m, x.args, pt);
}

/// Element `pt[2]` is below the count at a point of the box.
proof fn lemma_element_below(args: Args, fact: AssertData, l: ArrayLayout, pt: Point)
    requires
        array_fact(fact, l),
        in_box(args, pt, 3, fact.den()->Stores_view.bounds),
    ensures
        pt.len() == 3,
        0 <= pt[2] < l.count,
{
    reveal(array_fact);
    lemma_plain_terms(arbitrary(), args, pt, l.count as int);
    assert(eval_linear(args, pt, fact.den()->Stores_view.bounds[2]) == Some(l.count as int));
}

/// The view reads element `pt[2]` as the source's codec does.
proof fn lemma_element_read<C: CodecList>(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    from: (Seq<u8>, WeightSourceData),
    pt: Point,
)
    requires
        array_fact(fact, l),
        element_ready::<C>(cx, x, fact, l, from),
        pt.len() == 3,
        0 <= pt[2] < l.count,
    ensures
        view_scalar(cx, x.m, x.args, fact.den()->Stores_view, pt) == Some(
            array_element::<C>(from.1, from.0, l.width as nat, pt[2]),
        ),
{
    reveal(array_fact);
    reveal(element_ready);
    reveal(codec_matches_source);
    reveal(scaled);
    let view = fact.den()->Stores_view;
    lemma_plain_terms(x.m, x.args, pt, 0);
    lemma_cell_bytes(
        x.m,
        x.args.base[BufferId(l.buffer as nat)],
        from.0,
        l.width as nat,
        l.count as int,
        pt[2],
    );
    let c = cell_at(from.0, l.width as nat, pt[2]);
    assert(cell_value(x.m, x.args, pt, view.cells[0]) == Some(c));
    assert(Seq::new(view.cells.len(), |k: int| cell_value(x.m, x.args, pt, view.cells[k]).unwrap())
        =~= seq![c]);
}

/// One point of the fact: element `pt[2]`.
proof fn lemma_element_lands<C: CodecList>(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    from: (Seq<u8>, WeightSourceData),
    pt: Point,
)
    requires
        array_fact(fact, l),
        element_ready::<C>(cx, x, fact, l, from),
        in_box(x.args, pt, 3, fact.den()->Stores_view.bounds),
    ensures
        stores_at(
            cx,
            x.m,
            x.args,
            x.names,
            fact.den()->Stores_view,
            fact.den()->Stores_target,
            x.env,
            pt,
        ),
{
    lemma_element_below(x.args, fact, l, pt);
    lemma_element_read::<C>(cx, x, fact, l, from, pt);
    reveal(element_ready);
    lemma_element_named(x, fact, l, pt);
    reveal(leaf_named);
    let e = pt[2];
    assert(array_element::<C>(from.1, from.0, l.width as nat, e) == Scalar::Finite(
        leaf_value(x, fact, l)[e],
    ));
}

/// The leaf whose value the fact speaks of.
// verus-lint: allow(no-new-open-spec): the name of one leaf
pub open spec fn leaf_of(x: EntryState, fact: AssertData, l: ArrayLayout) -> ValueId {
    ValueId {
        step: x.names[ItemKey { group: l.key.0 as int, index: l.key.1 as int }],
        node: fact.den()->Stores_target.node,
    }
}

/// The record names the leaf's step, and the leaf has a value.
#[verifier::opaque]
pub open spec fn leaf_named(x: EntryState, fact: AssertData, l: ArrayLayout) -> bool {
    &&& x.names.contains_key(ItemKey { group: l.key.0 as int, index: l.key.1 as int })
    &&& x.env.contains_key(leaf_of(x, fact, l))
    &&& x.env[leaf_of(x, fact, l)] is Ok
}

/// The value of the leaf that the fact speaks of.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn leaf_value(x: EntryState, fact: AssertData, l: ArrayLayout) -> Tensor {
    x.env[leaf_of(x, fact, l)]->Ok_0
}

// ---------------------------------------------------------------- Every fact of the load plan
/// Why an entry fact of the load plan was refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntryFactRefusal {
    /// The fact does not say that a buffer stores a value.
    NoValue,
    /// The fact is about a node that a rewrite added, such as one rank's slice of a weight. Such a
    /// node is computed, so no file has its value.
    Computed,
    /// The model has no weight source for its node.
    NoSource,
    /// Its view is not the array as the file stores it ([`whole_array`]).
    View,
    /// Its elements are not as wide, or not as many, as those of the source's tensors together.
    Size,
    /// Its codec is not the source's.
    Codec,
    /// The fact names the leaf under another key than the load step's. No record names a step by
    /// that key for a weight.
    Key,
    /// The source's weight is stored as codes and scales, and the view's columns, blocks or first
    /// scale are not the source's.
    Blocks,
}

/// Entry fact `fact` is weight source `x.0`, with layout `x.1`: the node is the source's, the key
/// is the load step's, and the view is the source's ([`plain_checked`], [`scaled_checked`]).
#[verifier::opaque]
pub open spec fn fact_checked<F: CheckpointFormat, C: CodecList>(
    fact: AssertData,
    m: ModelData,
    files: Seq<CheckpointFile<F>>,
    at: SourceTensorPlaces,
    table: Seq<RegisteredSpec>,
    x: (int, ArrayLayout),
) -> bool {
    let (source, places) = (m.weights@[x.0], at.of(x.0));
    &&& 0 <= x.0 < m.weights@.len() && x.0 < at.len()
    &&& fact.den() is Stores && fact.den()->Stores_target.node == source_leaf(source)
    &&& x.1.key == (-1i64, 0i64) && x.1.codec < table.len()
    &&& match source.scales {
        None => plain_checked(fact, files, source, places, table[x.1.codec as int], x.1),
        Some(s) => scaled_checked::<F, C>(
            fact,
            files,
            source,
            places,
            table[x.1.codec as int],
            x.1,
        ),
    }
}

/// Layout `l` is that of the plain array that `fact` speaks of: the codec `named` and the elements'
/// width are the source's, and there are as many bytes as in the tensors at `at` together.
#[verifier::opaque]
pub open spec fn plain_checked<F: CheckpointFormat>(
    fact: AssertData,
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
    named: RegisteredSpec,
    l: ArrayLayout,
) -> bool {
    &&& array_fact(fact, l) && at.len() > 0 && places_in(files, at) && same_spec(
        named,
        source.codec,
    )
    &&& l.width > 0 && l.width == files[at[0].0 as int].listing()[at[0].1 as int].elem_bytes
    &&& l.width * l.count == stored(files, at).len()
}

/// **The bytes that a weight's host buffer has**: those of its tensors, one after another. For a
/// weight of codes and scales: those of the tensors of codes, which are the first half of the
/// places, and then the scales of the layout.
// verus-lint: allow(bytes, no-new-open-spec): a weight's bytes as the host buffer has them, one case a kind of source
pub open spec fn weight_buffer_bytes<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    at: Seq<(usize, usize)>,
    l: ArrayLayout,
) -> Seq<u8> {
    match l.scales {
        None => stored(files, at),
        Some(x) => stored(files, verbatim_tensor_places(at, l)) + x.bytes@,
    }
}

/// The places of the tensors that the host buffer has as the files store them: all of them, or only
/// the codes'.
// verus-lint: allow(no-new-open-spec): a prefix of a list
pub open spec fn verbatim_tensor_places(at: Seq<(usize, usize)>, l: ArrayLayout) -> Seq<
    (usize, usize),
> {
    if l.scales is None {
        at
    } else {
        at.take(at.len() as int / 2)
    }
}

/// Every fact is checked, fact `i` as source and layout `found[i]`.
#[verifier::opaque]
pub open spec fn entry_checked<F: CheckpointFormat, C: CodecList>(
    entry: Seq<AssertData>,
    m: ModelData,
    files: Seq<CheckpointFile<F>>,
    at: SourceTensorPlaces,
    table: Seq<RegisteredSpec>,
    found: Seq<(usize, ArrayLayout)>,
) -> bool {
    found.len() == entry.len() && forall|i: int|
        0 <= i < entry.len() ==> fact_checked::<F, C>(
            #[trigger] entry[i],
            m,
            files,
            at,
            table,
            (found[i].0 as int, found[i].1),
        )
}

/// **Checks that every entry fact of the load plan is a whole weight, read as its file stores it**
/// or, for codes and scales, in the format's loaded form. The result has, for each fact, its weight
/// source and the layout of its host buffer. `at` are the places that
/// [`check_weights`](crate::loader::check_weights) found. A refusal names the fact. The caller
/// passes the entry facts of the plan that it runs first. That plan only loads weights, so any
/// other fact in it is refused, a client input's too.
pub fn check_entry<F: CheckpointFormat, C: CodecList>(
    entry: &[AssertData],
    m: &ModelData,
    files: &[CheckpointFile<F>],
    at: &SourceTensorPlaces,
    table: &[RegisteredSpec],
) -> (r: Result<Vec<(usize, ArrayLayout)>, (usize, EntryFactRefusal)>)
    ensures
        r matches Ok(found) ==> entry_checked::<F, C>(entry@, *m, files@, *at, table@, found@),
{
    let mut found: Vec<(usize, ArrayLayout)> = Vec::new();
    let mut i: usize = 0;
    while i < entry.len()
        invariant
            i <= entry.len(),
            found@.len() == i,
            forall|k: int|
                0 <= k < i ==> fact_checked::<F, C>(
                    #[trigger] entry@[k],
                    *m,
                    files@,
                    *at,
                    table@,
                    (found@[k].0 as int, found@[k].1),
                ),
        decreases entry.len() - i,
    {
        match check_fact::<F, C>(&entry[i], m, files, at, table) {
            Ok(x) => found.push(x),
            Err(e) => return Err((i, e)),
        }
        i += 1;
    }
    proof {
        reveal(entry_checked);
    }
    Ok(found)
}

/// Checks one fact.
fn check_fact<F: CheckpointFormat, C: CodecList>(
    fact: &AssertData,
    m: &ModelData,
    files: &[CheckpointFile<F>],
    at: &SourceTensorPlaces,
    table: &[RegisteredSpec],
) -> (r: Result<(usize, ArrayLayout), EntryFactRefusal>)
    ensures
        r matches Ok(x) ==> fact_checked::<F, C>(*fact, *m, files@, *at, table@, (x.0 as int, x.1)),
{
    let node = match fact {
        AssertData::Stores { target, .. } => &target.node,
        _ => return Err(EntryFactRefusal::NoValue),
    };
    if node.sub != 0 {
        return Err(EntryFactRefusal::Computed);
    }
    let i = match row_at(m, node.base.0) {
        Some(i) => i,
        None => return Err(EntryFactRefusal::NoSource),
    };
    if i >= at.count() {
        return Err(EntryFactRefusal::NoSource);
    }
    let (source, places) = (&m.weights[i], at.list(i));
    let l = match &source.scales {
        None => check_plain(fact, files, source, places, table)?,
        Some(s) => check_scaled::<F, C>(fact, files, source, s, places, table)?,
    };
    // The key under which every record names the load step (`frame_names`).
    if l.key.0 != -1 || l.key.1 != 0 {
        return Err(EntryFactRefusal::Key);
    }
    proof {
        reveal(fact_checked);
        reveal(AssertData::den);
    }
    Ok((i, l))
}

/// The layout of a fact about a source of plain elements.
fn check_plain<F: CheckpointFormat>(
    fact: &AssertData,
    files: &[CheckpointFile<F>],
    source: &WeightSourceData,
    places: &[(usize, usize)],
    table: &[RegisteredSpec],
) -> (r: Result<ArrayLayout, EntryFactRefusal>)
    ensures
        r matches Ok(l) ==> l.codec < table@.len() && plain_checked(
            *fact,
            files@,
            *source,
            places@,
            table@[l.codec as int],
            l,
        ),
{
    let l = match whole_array(fact) {
        Some(l) => l,
        None => return Err(EntryFactRefusal::View),
    };
    if places.is_empty() {
        return Err(EntryFactRefusal::NoSource);
    }
    let len = match stored_len(files, places) {
        Some(n) => n,
        None => return Err(EntryFactRefusal::NoSource),
    };
    let (f, t) = places[0];
    assert(f < files@.len() && t < files@[f as int].listing().len()) by {
        reveal(places_in);
        assert(places@[0] == (f, t));
    }
    match l.width.checked_mul(l.count) {
        Some(n) => if l.width != files[f].entry(t).elem_bytes || n != len as u64 {
            return Err(EntryFactRefusal::Size);
        },
        None => return Err(EntryFactRefusal::Size),
    }
    if l.codec >= table.len() as u64 || !rows_equal(&table[l.codec as usize], &source.codec) {
        return Err(EntryFactRefusal::Codec);
    }
    proof {
        reveal(plain_checked);
    }
    Ok(l)
}

/// What the runner has to show for each fact. The buffer has the weight's bytes
/// ([`weight_buffer_bytes`]) when record 0 starts, and the record names a step for the leaf's key,
/// under which the leaf's value is the checkpoint's. The runner ensures that this step is no
/// padding step, whose leaves are zeros. That the buffer is on a host is not said here; the plan's
/// own check says it.
#[verifier::opaque]
pub open spec fn entry_loaded<F: CheckpointFormat, C: CodecList>(
    x: EntryState,
    entry: Seq<AssertData>,
    k: CheckedCheckpoint<F>,
) -> bool {
    forall|i: int|
        0 <= i < entry.len() ==> {
            let (source, l) = (k.found[i].0 as int, k.found[i].1);
            &&& leaf_named(x, #[trigger] entry[i], l)
            &&& leaf_value(x, entry[i], l) == checkpoint_weights::<F, C>(
                k.model,
                k.files,
            )[source_leaf(k.model.weights@[source])]
            &&& x.args.base.contains_key(BufferId(l.buffer as nat))
            &&& array_at(
                x.m,
                x.args.base[BufferId(l.buffer as nat)],
                weight_buffer_bytes(k.files, k.at.of(source), l),
            )
        }
}

/// What the caller has once every check passed: the model, the files, where each weight is, the
/// plan's codec table, and the source and layout of each entry fact.
pub ghost struct CheckedCheckpoint<F: CheckpointFormat> {
    /// The model.
    pub model: ModelData,
    /// The files.
    pub files: Seq<CheckpointFile<F>>,
    /// The tensors of each weight source (`check_weights`).
    pub at: SourceTensorPlaces,
    /// The plan's codec table.
    pub table: Seq<RegisteredSpec>,
    /// The source and the layout of each entry fact (`check_entry`).
    pub found: Seq<(usize, ArrayLayout)>,
}

impl<F: CheckpointFormat> CheckedCheckpoint<F> {
    /// The length of the bytes of fact `i`'s weight.
    // verus-lint: allow(no-new-open-spec): one lookup
    pub open spec fn bytes_of(self, i: int) -> nat {
        weight_buffer_bytes(self.files, self.at.of(self.found[i].0 as int), self.found[i].1).len()
    }

    /// The first address of fact `i`'s buffer.
    // verus-lint: allow(no-new-open-spec): one lookup
    pub open spec fn base_of(self, args: Args, i: int) -> Addr {
        args.base[BufferId(self.found[i].1.buffer as nat)]
    }
}

/// **Every entry fact of the load plan holds of the memory that the runner starts from**, and reads
/// only its own weight's range.
pub proof fn lemma_entry_lands<F: CheckpointFormat, C: CodecList>(
    x: EntryState,
    entry: Seq<AssertData>,
    k: CheckedCheckpoint<F>,
)
    requires
        weights_ok(k.model),
        all_sources_checked::<F, C>(k.model, k.files, k.at),
        entry_checked::<F, C>(entry, k.model, k.files, k.at, k.table, k.found),
        entry_loaded::<F, C>(x, entry, k),
    ensures
        forall|i: int|
            0 <= i < entry.len() ==> holds(
                codecs_of::<C>(k.table),
                x.m,
                x.args,
                x.names,
                (#[trigger] entry[i]).den(),
                x.env,
            ) && footprint(x.m, x.args, entry[i].den()).subset_of(
                byte_range(k.base_of(x.args, i), k.bytes_of(i)),
            ),
{
    assert forall|i: int| 0 <= i < entry.len() implies holds(
        codecs_of::<C>(k.table),
        x.m,
        x.args,
        x.names,
        (#[trigger] entry[i]).den(),
        x.env,
    ) && footprint(x.m, x.args, entry[i].den()).subset_of(
        byte_range(k.base_of(x.args, i), k.bytes_of(i)),
    ) by {
        reveal(entry_checked);
        reveal(entry_loaded);
        reveal(fact_checked);
        let (r, l) = (k.found[i].0 as int, k.found[i].1);
        assert(fact_checked::<F, C>(entry[i], k.model, k.files, k.at, k.table, (r, l)));
        let (source, places) = (k.model.weights@[r], k.at.of(r));
        lemma_places_of::<F, C>(k.model, k.files, k.at, r);
        lemma_source_checked::<F, C>(k.model, k.files, k.at, r);
        if source.scales is Some {
            lemma_scaled_lands::<F, C>(x, entry[i], k, i);
        } else {
            reveal(plain_checked);
            assert(l.scales is None) by {
                reveal(array_fact);
            }
            lemma_reads_as::<C>(k.table, l.codec, source);
            lemma_fact_ready::<F, C>(
                codecs_of::<C>(k.table),
                x,
                entry[i],
                l,
                k.files,
                source,
                places,
            );
            lemma_weight_lands::<C>(
                codecs_of::<C>(k.table),
                x,
                entry[i],
                l,
                (stored(k.files, places), source),
            );
            lemma_weight_reads(x.m, x.args, entry[i], l);
        }
    }
}

/// A checked and loaded fact is ready.
proof fn lemma_fact_ready<F: CheckpointFormat, C: CodecList>(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
)
    requires
        source_checked::<F, C>(files, source, at),
        source.scales is None,
        at.len() > 0,
        source_holds::<F, C>(files, source, leaf_value(x, fact, l)),
        leaf_named(x, fact, l),
        l.width == files[at[0].0 as int].listing()[at[0].1 as int].elem_bytes,
        l.width * l.count == stored(files, at).len(),
        codec_matches_source::<C>(cx, l.codec, source),
        x.args.base.contains_key(BufferId(l.buffer as nat)),
        array_at(x.m, x.args.base[BufferId(l.buffer as nat)], stored(files, at)),
        l.width > 0,
    ensures
        element_ready::<C>(cx, x, fact, l, (stored(files, at), source)),
{
    lemma_source_stored::<F, C>(files, source, at);
    let (v, bytes) = (leaf_value(x, fact, l), stored(files, at));
    let n = v.len() as int;
    assert(n == elements_of(source.tensors@)) by {
        reveal(source_holds);
    }
    assert forall|e: int| 0 <= e < v.len() implies array_element::<C>(
        source,
        bytes,
        l.width as nat,
        e,
    ) == Scalar::Finite(#[trigger] v[e]) by {
        reveal(source_holds);
        assert(source_element::<F, C>(files, source, e) == Scalar::Finite(v[e]));
    }
    lemma_mul_is_commutative(n, l.width as int);
    lemma_mul_is_commutative(l.count as int, l.width as int);
    lemma_mul_equality_converse(l.width as int, l.count as int, n);
    reveal(element_ready);
}

/// The first weight source of node `base`.
fn row_at(m: &ModelData, base: u64) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < m.weights@.len() && m.weights@[i as int].node.0 == base,
{
    let mut i: usize = 0;
    while i < m.weights.len()
        invariant
            i <= m.weights.len(),
        decreases m.weights.len() - i,
    {
        if m.weights[i].node.0 == base {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Whether two entries of the codec table mean the same.
fn rows_equal(a: &RegisteredSpec, b: &RegisteredSpec) -> (r: bool)
    ensures
        r ==> same_spec(*a, *b),
{
    if !same_text(a.id.as_str(), b.id.as_str()) {
        return false;
    }
    same_words(a.attributes.as_slice(), b.attributes.as_slice())
}

} // verus!
/// The cause's name, as its `Debug` form writes it.
impl core::fmt::Display for EntryFactRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

#[cfg(test)]
mod tests;
