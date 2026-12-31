//! **The check of a client leaf's staged bytes**: read through the plan's own view, they are the
//! values that the request means. [`read_element`] reads one element at one point of a leaf's view,
//! from the staged bytes alone, as the core's `view_scalar` reads it. `check_leaves` holds every
//! point of a record's client leaves against the request's values.
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{AssertData, TargetData, ViewData};
use coral_spec::model::value::WordKindData;
use coral_spec::model::eval::{CodecEnv, Env};
use coral_spec::model::graph::{OperatorGraph, StepId};
use coral_spec::execution::memory::Names;
use coral_spec::execution::memory::{Args, Mem};
use super::elems::{Elems, FEW};
use super::eval::{
    evaluate_affine, decode_word_bytes, evaluate_guards, evaluate_linear, table_of, StagedTable,
};
use super::FactCause;
use super::opened::{EntryKind, OpenedPlan};
use super::record_keys::{KeyAt, InvocationKeys};
use super::value_list::ValueList;
use crate::frame_names::last_step::InvocationBatch;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::record_keys::earlier_step,
    coral_graph_ir::data::reference_node_id,
    coral_plan_ir::data::{CellData, affines_den, linears_den},
    coral_spec::model::eval::{Outcome, Scalar, Tensor},
    coral_spec::optimization::preservation::{admissible_data, computed_kind, rewrite_ok},
    coral_spec::model::graph::{GraphNodeId, ValueId, base_id},
    coral_spec::optimization::rewrite::{
        Rewrite, RewriteCert, rewrite_sub_count, derive, part_ops, rewrite_of, slice_op_of,
        slice_use,
    },
    coral_spec::execution::memory::{
        BufferId, Linear, MemAssert, Point, TargetName, addr_plus, cell_addr, cell_value,
        decode_word, eval_affine, eval_linear, guards_defined, guards_hold, in_box, point_ok,
        read_bytes, stores_at, sum_strides, sum_terms, target_id, view_scalar, word_width,
    },
    super::eval::{extends, lemma_linear_prefix, lemma_read, params_are, staged_in},
    coral_spec::execution::plan_verifier::{Deployment, optimized_graph, invocation_entry},
    coral_spec::execution::run::{
        Run, arrives, assert_node, entry_of, holds_for, input_node, is_ingress_assert, leaf_env,
    },
    coral_plan_analysis::args::pt_den,
    coral_plan_dataflow::kept_covers::paged,
    coral_plan_ir::plugin::library::decodes_word,
    coral_plan_ir::plugin::links::is_client_leaf,
    coral_plan_verifier::formats::one_word,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::{
    lemma_classify, lemma_derive_fields, lemma_rewire,
};
use coral_plan_ir::data::kind_width;

mod sums;
pub(super) use sums::sum_of;

verus! {

/// **`l` is `s.0 + s.1 * d0 + s.2 * step_graph_after` at every point of three coordinates**,
/// whatever the parameters are.
#[verifier::opaque]
pub open spec fn adds_up(l: Linear, s: (int, int, int)) -> bool {
    forall|args: Args, q: Point|
        q.len() == 3 ==> #[trigger] eval_linear(args, q, l) == Some(s.0 + s.1 * q[0] + s.2 * q[2])
}

/// What reading a leaf at a point needs: the record's parameters, the staged bytes, and the codecs.
pub struct LeafRead<'a> {
    /// The record's parameters, by number.
    pub params: &'a [i64],
    /// The staged bytes.
    pub tables: &'a [StagedTable<'a>],
    /// The codecs.
    pub cx: Ghost<CodecEnv>,
}

/// **The element at `pt`**: for a view of one integer word of kind `k` in lane 0, whose codec
/// decodes that word as the core does, this reads at `pt` the word that the staged bytes hold at
/// its cell. `NotProved`: the cell is not staged.
pub fn read_element(v: &ViewData, k: WordKindData, pt: &[i64], at: &LeafRead) -> (r: Result<
    i64,
    FactCause,
>)
    requires
        one_word(v.den(), k.den()),
        decodes_word(at.cx@, v.den().codec, k.den()),
    ensures
        r matches Ok(x) ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, at.tables@) && params_are(at.params@, args) ==> view_scalar(
                at.cx@,
                m,
                args,
                v.den(),
                pt_den(pt@),
            ) == Some(Scalar::Finite(x as real)),
{
    proof {
        reveal(ViewData::den);
    }
    let c = &v.cells[0];
    assert(v.den().cells[0] == c.den());
    let o = evaluate_affine(&c.offset, at.params, pt, at.tables)?;
    if o < 0 {
        return Err(FactCause::NoValue);
    }
    let width = kind_width(&k);
    let t = match table_of(at.tables, c.buffer, o as u64, width) {
        Some(t) => t,
        None => return Err(FactCause::NotProved),
    };
    let from = (o as u64 - at.tables[t].offset) as usize;
    let x = match decode_word_bytes(k, at.tables[t].bytes, from) {
        Some(x) => x,
        None => return Err(FactCause::NoValue),
    };
    proof {
        let q = pt_den(pt@);
        assert(from as int == o as int - at.tables@[t as int].offset);
        assert(at.tables@[t as int].buffer == v.cells@[0].buffer);
        assert(v.den().cells[0].offset == c.offset.den());
        assert(width == word_width(k.den()));
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, at.tables@) && params_are(at.params@, args) implies view_scalar(
            at.cx@,
            m,
            args,
            v.den(),
            q,
        ) == Some(Scalar::Finite(x as real)) by {
            lemma_cell_reads((m, args), *v, k, q, at.tables@, (t as int, o as int), at.cx@);
        }
    }
    Ok(x)
}

/// At `m` and `args` holding the staged bytes, a cell of `width` bytes at byte `o` of its buffer,
/// inside staged table `t`, holds that table's bytes there.
proof fn lemma_cell_bytes(
    ma: (Mem, Args),
    c: CellData,
    q: Point,
    tables: Seq<StagedTable>,
    to: (int, int),
    width: nat,
)
    requires
        staged_in(ma.0, ma.1, tables),
        c.width == width,
        eval_affine(ma.0, ma.1, q, c.den().offset) == Some(to.1),
        0 <= to.0 < tables.len(),
        tables[to.0].buffer == c.buffer,
        tables[to.0].offset <= to.1,
        to.1 + width <= tables[to.0].offset + tables[to.0].bytes@.len(),
    ensures
        cell_value(ma.0, ma.1, q, c.den()) == Some(
            tables[to.0].bytes@.subrange(
                to.1 - tables[to.0].offset,
                to.1 - tables[to.0].offset + width,
            ),
        ),
{
    let (m, args) = ma;
    let (t, o) = to;
    let cell = c.den();
    lemma_read(m, args, tables, t, o, width);
    let b = BufferId(c.buffer.0 as nat);
    assert(cell.buffer == b);
    assert(cell.dtype.width == width);
    assert(cell_addr(m, args, q, cell) == Some(addr_plus(args.base[b], o)));
}

/// At `m` and `args` holding the staged bytes, a one-word cell at byte `o` of its buffer, inside
/// staged table `t`, reads that table's word, decoded as the core decodes it.
proof fn lemma_cell_reads(
    ma: (Mem, Args),
    v: ViewData,
    k: WordKindData,
    q: Point,
    tables: Seq<StagedTable>,
    to: (int, int),
    cx: CodecEnv,
)
    requires
        staged_in(ma.0, ma.1, tables),
        one_word(v.den(), k.den()),
        decodes_word(cx, v.den().codec, k.den()),
        eval_affine(ma.0, ma.1, q, v.den().cells[0].offset) == Some(to.1),
        0 <= to.0 < tables.len(),
        tables[to.0].buffer == v.cells@[0].buffer,
        tables[to.0].offset <= to.1,
        to.1 + word_width(k.den()) <= tables[to.0].offset + tables[to.0].bytes@.len(),
    ensures
        view_scalar(cx, ma.0, ma.1, v.den(), q) == Some(
            Scalar::Finite(
                decode_word(
                    k.den(),
                    tables[to.0].bytes@.subrange(
                        to.1 - tables[to.0].offset,
                        to.1 - tables[to.0].offset + word_width(k.den()),
                    ),
                ) as real,
            ),
        ),
{
    reveal(ViewData::den);
    let (m, args) = ma;
    let (t, o) = to;
    let width = word_width(k.den());
    let c = v.cells@[0];
    let cell = c.den();
    assert(v.den().cells[0] == cell);
    let from = o - tables[t].offset;
    let bs = tables[t].bytes@.subrange(from, from + width);
    lemma_cell_bytes(ma, c, q, tables, to, width);
    assert(bs.len() == width);
    lemma_one_word_scalar(cx, ma, v.den(), q, k.den(), bs);
}

/// A one-word view whose cell holds bytes `bs` at `q` reads the word `bs` decodes to.
pub(super) proof fn lemma_one_word_scalar(
    cx: CodecEnv,
    ma: (Mem, Args),
    view: coral_spec::execution::memory::View,
    q: Point,
    k: coral_spec::execution::memory::WordKind,
    bs: Seq<u8>,
)
    requires
        one_word(view, k),
        decodes_word(cx, view.codec, k),
        cell_value(ma.0, ma.1, q, view.cells[0]) == Some(bs),
        bs.len() == word_width(k),
    ensures
        view_scalar(cx, ma.0, ma.1, view, q) == Some(Scalar::Finite(decode_word(k, bs) as real)),
{
    let (m, args) = ma;
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, q, view.lane) == Some(0int));
    assert(Seq::new(view.cells.len(), |j: int| cell_value(m, args, q, view.cells[j]).unwrap())
        =~= seq![bs]);
    reveal(decodes_word);
    assert((cx.decode)(view.codec, 0, seq![bs]) == Scalar::Finite(decode_word(k, bs) as real));
}

/// One value the request gives: its step, its node and its elements, as the frontend left them.
pub struct LeafValue {
    /// The step.
    pub step: usize,
    /// The node.
    pub node: NodeIdData,
    /// The elements.
    pub elems: Elems,
}

/// The value id of `v`.
// verus-lint: allow(no-new-open-spec): names a request value's id; the check's ensures and the bridge unfold it
pub open spec fn value_id(v: LeafValue) -> ValueId {
    ValueId { step: StepId(v.step as nat), node: v.node.den() }
}

/// The tensor of `v`.
// verus-lint: allow(no-new-open-spec): a request value as a tensor; the bridge compares it with leaf_env
pub open spec fn value_tensor(v: LeafValue) -> Tensor {
    v.elems@.map_values(|x: i64| x as real)
}

/// The first of `vs` from `i` on whose id is `id`.
// verus-lint: allow(no-new-open-spec): which request value an id takes; the lookup's ensures and values_env read it
pub open spec fn find_value(vs: Seq<LeafValue>, id: ValueId, i: int) -> Option<int>
    decreases vs.len() - i,
{
    if i < 0 || i >= vs.len() {
        None
    } else if value_id(vs[i]) == id {
        Some(i)
    } else {
        find_value(vs, id, i + 1)
    }
}

/// The values as an environment: each id at the first value that has it.
// verus-lint: allow(no-new-open-spec): the request values as the core's Env; the bridge's value tie reads it
pub open spec fn values_env(vs: Seq<LeafValue>) -> Env {
    IMap::new(
        |id: ValueId| find_value(vs, id, 0) is Some,
        |id: ValueId| Outcome::Ok(value_tensor(vs[find_value(vs, id, 0).unwrap()])),
    )
}

/// What a client leaf's points are checked against: codecs, memory, arguments, the record's names
/// and steps, and the values of the record's input rows (a client's or fed back by the engine).
pub ghost struct LeafEnv {
    /// The codecs.
    pub cx: CodecEnv,
    /// A memory that holds the staged bytes.
    pub mem: Mem,
    /// The record's arguments.
    pub args: Args,
    /// The record's names.
    pub names: Names,
    /// The steps the record runs.
    pub steps: Seq<StepId>,
    /// The values of the record's input rows.
    pub env: Env,
    /// The record is one of a batch.
    pub rows: bool,
}

/// At point `q` of a record of a batch, target `t` does not name the step before a batch token
/// (group -3). The check takes no client's word under such a key, so what it found stands whatever
/// else tells which step that is.
// verus-lint: allow(no-new-open-spec): one group, which the names proof reads
pub open spec fn names_no_step_before(e: LeafEnv, t: TargetName, q: Point) -> bool {
    e.rows ==> eval_affine(e.mem, e.args, q, t.group) != Some(-3int)
}

/// **Point `q` of view `v` is right**: its guards evaluate; where they hold, target `t` names a
/// step of the record, and the cell holds that row's element, a client's or one the engine fed
/// back.
// verus-lint: allow(no-new-open-spec): the per-point statement the check shows and the bridge unfolds into holds_for
pub open spec fn leaf_point_ok(
    e: LeafEnv,
    v: coral_spec::execution::memory::View,
    t: TargetName,
    q: Point,
) -> bool {
    &&& guards_defined(e.mem, e.args, q, v.guards)
    &&& guards_hold(e.mem, e.args, q, v.guards) ==> match target_id(e.mem, e.args, e.names, t, q) {
        Some((id, el)) => names_no_step_before(e, t, q) && e.steps.contains(id.step) && stores_at(
            e.cx,
            e.mem,
            e.args,
            e.names,
            v,
            t,
            e.env,
            q,
        ),
        None => false,
    }
}

/// Point `q` of view `v` is a point of its box whose guards hold and whose target names an earlier
/// record's step.
// verus-lint: allow(no-new-open-spec): a carried fact's witness point; lemma_carried_not_arriving unfolds it
pub open spec fn leaf_earlier(
    e: LeafEnv,
    v: coral_spec::execution::memory::View,
    t: TargetName,
    batch: InvocationBatch,
    q: Point,
) -> bool {
    &&& in_box(e.args, q, v.rank, v.bounds)
    &&& guards_hold(e.mem, e.args, q, v.guards)
    &&& match target_id(e.mem, e.args, e.names, t, q) {
        Some((id, el)) => names_no_step_before(e, t, q) && earlier_step(batch, id.step),
        None => false,
    }
}

/// **Client leaf fact `a` is carried**: some live point of its box names an earlier record's step.
#[verifier::opaque]
pub open spec fn leaf_carried(e: LeafEnv, batch: InvocationBatch, a: MemAssert) -> bool {
    match a {
        MemAssert::Stores { view, target } => exists|q: Point| #[trigger]
            leaf_earlier(e, view, target, batch, q),
        _ => false,
    }
}

/// **Client leaf fact `a` holds of the staged bytes**: every point of its box is right.
#[verifier::opaque]
pub open spec fn leaf_fact_ok(e: LeafEnv, a: MemAssert) -> bool {
    match a {
        MemAssert::Stores { view, target } => forall|q: Point| #[trigger]
            in_box(e.args, q, view.rank, view.bounds) ==> leaf_point_ok(e, view, target, q),
        _ => false,
    }
}

/// Entry fact `a` is on a client leaf that a record brings: a `Stores` whose target is node
/// `(n, 0)`, a client input of graph `g`, and it lies in no page. A client's word that a page table
/// finds is of an earlier step and was kept by an older record: it is no input of this one, and its
/// source is that of any value in the pages.
// verus-lint: allow(no-new-open-spec): which entry facts are client leaves; open_plan and the bridge's coverage read it
pub open spec fn client_fact(g: OperatorGraph, a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && target.node.sub == 0 && is_client_leaf(
        g,
        reference_node_id(target.node.base.0),
    ) && !paged(a)
}

/// Why a leaf fact does not hold of the staged words.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LeafCause {
    /// A term has no value at the point.
    NoValue,
    /// The point reads a word this record does not stage.
    NotProved,
    /// The point names no step of this record.
    NotRecord,
    /// The request gives no value for the step and node named.
    NoExpected,
    /// The element index lies outside the value.
    ElementOutside,
    /// The staged element is not the request's.
    Wrong,
    /// Some live points name steps of this record and some name an earlier record's: the fact
    /// neither arrives as a whole nor is carried as a whole.
    Mixed,
    /// The leaf's view is not one integer word that its codec decodes as the core does. A float
    /// leaf is such a case.
    NotIntegerLeaf,
}

/// A client leaf fact that does not hold, and why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LeafFault {
    /// The fact's position in the plan's entry.
    pub fact: usize,
    /// Why.
    pub cause: LeafCause,
}

/// What a check was made for: the plan's entry facts, what their points were checked against, and
/// the record's rows.
pub ghost struct LeafCheckInputs {
    /// The plan's entry facts.
    pub facts: Seq<AssertData>,
    /// The codecs.
    pub cx: CodecEnv,
    /// The record's names.
    pub names: Names,
    /// The steps the record runs.
    pub steps: Seq<StepId>,
    /// The values of the record's input rows.
    pub values: Env,
    /// The record's rows: a batch's, or one request's input or step.
    pub batch: InvocationBatch,
    /// The step that put the weights in memory.
    pub load: StepId,
    /// The graph whose kinds said which facts are client leaves.
    pub graph: OperatorGraph,
}

/// What a check's points were held against, at memory `m` and arguments `args`.
// verus-lint: allow(no-new-open-spec): what a check's points were held against at one memory; the bridge instantiates it
pub open spec fn made_env(made: LeafCheckInputs, m: Mem, args: Args) -> LeafEnv {
    LeafEnv {
        cx: made.cx,
        mem: m,
        args,
        names: made.names,
        steps: made.steps,
        env: made.values,
        rows: made.batch is Tokens,
    }
}

/// **What the check of a record's client leaves made sure of.** Only [`check_leaves`] makes one;
/// submission asks that what it was made for is its own.
pub struct LeavesChecked {
    carried: Vec<usize>,
    #[allow(dead_code, reason = "read by the closed spec `made`, which plain builds erase")]
    made: Ghost<LeafCheckInputs>,
}

impl LeavesChecked {
    /// What the check was made for.
    pub closed spec fn made(self) -> LeafCheckInputs {
        self.made@
    }

    /// The facts left to be carried, by position.
    pub closed spec fn carried_at(self) -> Seq<usize> {
        self.carried@
    }

    /// The facts left to be carried: no live point names a step of this record.
    pub fn carried(&self) -> (r: &[usize])
        ensures
            r@ == self.carried_at(),
    {
        self.carried.as_slice()
    }
}

/// What became of a fact that holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LeafOutcome {
    /// Every live point names a step of this record, and the fact holds of the staged bytes.
    Checked,
    /// Some live point names an earlier record's step and none names this record's. An earlier
    /// record put the values there, so the fact has to be carried, which this check does not show.
    Carried,
}

/// The cause of a leaf's failure that corresponds to a fact's.
fn leaf_cause(c: FactCause) -> (r: LeafCause) {
    match c {
        FactCause::NotProved => LeafCause::NotProved,
        _ => LeafCause::NoValue,
    }
}

/// One client leaf fact, checked against a record: its view and target, the integer word its one
/// cell holds, the record's keys, the values of its input rows (client or fed), and the staged
/// bytes.
pub struct LeafFact<'a> {
    /// The fact's view.
    pub view: &'a ViewData,
    /// Its target.
    pub target: &'a TargetData,
    /// The word kind its codec decodes.
    pub kind: WordKindData,
    /// The record's keys.
    pub record: &'a InvocationKeys<'a>,
    /// The values of the record's input rows, a client's or fed back by the engine.
    pub values: &'a ValueList<'a>,
    /// The staged bytes and what they stand for.
    pub at: &'a LeafRead<'a>,
}

/// Coordinate `k` of `p` lies below bound `bs[k]`.
// verus-lint: allow(no-new-open-spec): a coordinate below its bound; walk's invariant reads it per coordinate
pub open spec fn coord_in(p: Seq<i64>, bs: Seq<int>, k: int) -> bool {
    0 <= p[k] && p[k] < bs[k]
}

impl LeafFact<'_> {
    /// What a check requires.
    // verus-lint: allow(no-new-open-spec): the check's premises, each named
    pub open spec fn wf(self) -> bool {
        &&& self.record.wf()
        &&& one_word(self.view.den(), self.kind.den())
        &&& decodes_word(self.at.cx@, self.view.den().codec, self.kind.den())
    }

    /// Memory `m` and arguments `args` hold the staged bytes under the record's parameters.
    // verus-lint: allow(no-new-open-spec): the memories and arguments a check speaks of; every ensures quantifies over it
    pub open spec fn holds(self, m: Mem, args: Args) -> bool {
        staged_in(m, args, self.at.tables@) && params_are(self.at.params@, args)
    }

    /// `q` is a point of the view's box under `args`.
    // verus-lint: allow(no-new-open-spec): a point of the view's box; the per-point loop reads it
    pub open spec fn boxed(self, args: Args, q: Point) -> bool {
        in_box(args, q, self.view.den().rank, self.view.den().bounds)
    }

    /// What the per-point statement reads, at memory `m` and arguments `args`.
    // verus-lint: allow(no-new-open-spec): what the per-point statement reads at one memory
    pub open spec fn env_at(self, m: Mem, args: Args) -> LeafEnv {
        LeafEnv {
            cx: self.at.cx@,
            mem: m,
            args,
            names: self.record.names(),
            steps: self.record.steps(),
            env: values_env(self.values.all()),
            rows: self.record.den() is Tokens,
        }
    }

    /// **Point `q` is right** at `m` and `args` (`leaf_point_ok`).
    // verus-lint: allow(no-new-open-spec): the per-point statement at one memory, as leaf_point_ok
    pub open spec fn point_ok(self, m: Mem, args: Args, q: Point) -> bool {
        leaf_point_ok(self.env_at(m, args), self.view.den(), self.target.den(), q)
    }

    /// Point `q` is live and names an earlier record's step, at `m` and `args`.
    // verus-lint: allow(no-new-open-spec): a carried point at one memory, as leaf_earlier
    pub open spec fn earlier_point(self, m: Mem, args: Args, q: Point) -> bool {
        leaf_earlier(self.env_at(m, args), self.view.den(), self.target.den(), self.record.den(), q)
    }

    /// Point `q` is live and names an earlier record's step at every memory and argument record
    /// that hold the staged bytes.
    #[verifier::opaque]
    pub open spec fn earlier_everywhere(self, q: Point) -> bool {
        forall|m: Mem, args: Args| #[trigger] self.holds(m, args) ==> self.earlier_point(m, args, q)
    }

    /// The bound of the next coordinate, the same under every argument record with the record's
    /// parameters.
    fn next_bound(&self, pt: &Vec<i64>) -> (r: Result<i64, LeafCause>)
        requires
            self.wf(),
            pt@.len() < self.view.bounds@.len(),
        ensures
            r matches Ok(b) ==> forall|args: Args| #[trigger]
                params_are(self.at.params@, args) ==> eval_linear(
                    args,
                    pt_den(pt@),
                    linears_den(self.view.bounds@)[pt@.len() as int],
                ) == Some(b as int),
            r matches Ok(b) ==> forall|args: Args, q: Point| #[trigger]
                params_are(self.at.params@, args) && #[trigger] self.boxed(args, q) && extends(
                    q,
                    pt_den(pt@),
                ) ==> 0 <= q[pt@.len() as int] < b,
    {
        proof {
            reveal(ViewData::den);
        }
        let k = pt.len();
        match evaluate_linear(&self.view.bounds[k], self.at.params, pt.as_slice()) {
            Some(b) => {
                proof {
                    let ds = linears_den(self.view.bounds@);
                    assert(ds[k as int] == self.view.bounds@[k as int].den());
                    assert forall|args: Args, q: Point| #[trigger]
                        params_are(self.at.params@, args) && #[trigger] self.boxed(args, q)
                            && extends(q, pt_den(pt@)) implies 0 <= q[k as int] < b by {
                        lemma_linear_prefix(args, pt_den(pt@), q, ds[k as int]);
                        assert(eval_linear(args, q, ds[k as int]) == Some(b as int));
                    }
                }
                Ok(b)
            },
            None => Err(LeafCause::NoValue),
        }
    }

    /// **Every box point that starts with `p` is right**, at every memory and argument record that
    /// hold the staged bytes.
    #[verifier::opaque]
    spec fn right_from(self, p: Seq<i64>) -> bool {
        forall|m: Mem, args: Args, q: Point| #[trigger]
            self.holds(m, args) && #[trigger] self.boxed(args, q) && extends(q, pt_den(p))
                ==> self.point_ok(m, args, q)
    }

    /// At point `q` the cell holds element `e` of the request's value for step `step`.
    spec fn value_right(self, step: usize, e: i64, q: Point) -> bool {
        let id = ValueId { step: StepId(step as nat), node: self.target.node.den() };
        &&& values_env(self.values.all()).contains_key(id)
        &&& values_env(self.values.all())[id] matches Outcome::Ok(t) && 0 <= e < t.len() && forall|
            m: Mem,
            args: Args,
        | #[trigger]
            self.holds(m, args) ==> view_scalar(self.at.cx@, m, args, self.view.den(), q) == Some(
                Scalar::Finite(t[e as int]),
            )
    }

    /// The element at `pt` against element `e` of the request's value for step `step`.
    fn check_value(&self, pt: &[i64], step: usize, e: i64) -> (r: Result<(), LeafCause>)
        requires
            self.wf(),
        ensures
            r is Ok ==> self.value_right(step, e, pt_den(pt@)),
    {
        let v = match self.values.find(step, &self.target.node) {
            Some(v) => v,
            None => return Err(LeafCause::NoExpected),
        };
        let mut room = [0i64;FEW];
        let elems = v.elems.show(&mut room);
        if e < 0 || e as u64 >= elems.len() as u64 {
            return Err(LeafCause::ElementOutside);
        }
        let x = match read_element(self.view, self.kind, pt, self.at) {
            Ok(x) => x,
            Err(c) => return Err(leaf_cause(c)),
        };
        if x != elems[e as usize] {
            return Err(LeafCause::Wrong);
        }
        assert(value_tensor(*v)[e as int] == x as real);
        Ok(())
    }

    /// A whole point that is right is the only one that starts with itself.
    proof fn lemma_point_right(self, p: Seq<i64>)
        requires
            p.len() == self.view.bounds@.len(),
            forall|m: Mem, args: Args| #[trigger]
                self.holds(m, args) ==> self.point_ok(m, args, pt_den(p)),
        ensures
            self.right_from(p),
    {
        reveal(ViewData::den);
        reveal(LeafFact::right_from);
        assert forall|m: Mem, args: Args, q: Point| #[trigger]
            self.holds(m, args) && #[trigger] self.boxed(args, q) && extends(
                q,
                pt_den(p),
            ) implies self.point_ok(m, args, q) by {
            assert(q.len() == self.view.den().bounds.len());
            assert(q =~= pt_den(p));
        }
    }

    /// `bs` are the bounds of `p`'s coordinates, each evaluated at the coordinates before it, and
    /// `p` lies below them.
    spec fn bounded(self, p: Seq<i64>, bs: Seq<int>) -> bool {
        &&& p.len() <= self.view.bounds@.len() && bs.len() == p.len()
        &&& forall|args: Args, k: int| #[trigger]
            params_are(self.at.params@, args) && 0 <= k < p.len() ==> eval_linear(
                args,
                pt_den(p).take(k),
                #[trigger] linears_den(self.view.bounds@)[k],
            ) == Some(bs[k])
        &&& forall|k: int| 0 <= k < p.len() ==> #[trigger] coord_in(p, bs, k)
    }

    /// One more coordinate `v` below its bound `b`.
    proof fn lemma_bounded_next(self, p: Seq<i64>, bs: Seq<int>, v: i64, b: i64)
        requires
            self.bounded(p, bs),
            p.len() < self.view.bounds@.len(),
            0 <= v < b,
            forall|args: Args| #[trigger]
                params_are(self.at.params@, args) ==> eval_linear(
                    args,
                    pt_den(p),
                    linears_den(self.view.bounds@)[p.len() as int],
                ) == Some(b as int),
        ensures
            self.bounded(p.push(v), bs.push(b as int)),
    {
        let p1 = p.push(v);
        let bs1 = bs.push(b as int);
        assert forall|args: Args, k: int| #[trigger]
            params_are(self.at.params@, args) && 0 <= k < p1.len() implies eval_linear(
            args,
            pt_den(p1).take(k),
            #[trigger] linears_den(self.view.bounds@)[k],
        ) == Some(bs1[k]) by {
            if k < p.len() {
                assert(pt_den(p1).take(k) =~= pt_den(p).take(k));
            } else {
                assert(pt_den(p1).take(k) =~= pt_den(p));
            }
        }
        assert forall|k: int| 0 <= k < p1.len() implies #[trigger] coord_in(p1, bs1, k) by {
            if k < p.len() {
                assert(coord_in(p, bs, k));
            }
        }
    }

    /// A whole point is right when its target names a step this record runs and its cell holds that
    /// step's value.
    proof fn lemma_value_point(self, p: Seq<i64>, step: usize, e: i64)
        requires
            p.len() == self.view.bounds@.len(),
            self.value_right(step, e, pt_den(p)),
            self.record.steps().contains(StepId(step as nat)),
            forall|m: Mem, args: Args| #[trigger]
                self.holds(m, args) ==> guards_defined(m, args, pt_den(p), self.view.den().guards)
                    && target_id(m, args, self.record.names(), self.target.den(), pt_den(p))
                    == Some(
                    (ValueId { step: StepId(step as nat), node: self.target.node.den() }, e as int),
                ) && names_no_step_before(self.env_at(m, args), self.target.den(), pt_den(p)),
        ensures
            self.right_from(p),
    {
        assert forall|m: Mem, args: Args| #[trigger] self.holds(m, args) implies self.point_ok(
            m,
            args,
            pt_den(p),
        ) by {}
        self.lemma_point_right(p);
    }

    /// A whole live point whose target names an earlier record's step is a witness.
    proof fn lemma_earlier_point(self, p: Seq<i64>, bs: Seq<int>)
        requires
            p.len() == self.view.bounds@.len(),
            self.view.den().rank == self.view.bounds@.len(),
            self.bounded(p, bs),
            forall|m: Mem, args: Args| #[trigger]
                self.holds(m, args) ==> guards_hold(m, args, pt_den(p), self.view.den().guards) && (
                target_id(m, args, self.record.names(), self.target.den(), pt_den(p)) matches Some(
                    (id, _),
                ) && earlier_step(self.record.den(), id.step)) && names_no_step_before(
                    self.env_at(m, args),
                    self.target.den(),
                    pt_den(p),
                ),
        ensures
            self.earlier_everywhere(pt_den(p)),
    {
        reveal(ViewData::den);
        reveal(LeafFact::earlier_everywhere);
        let q = pt_den(p);
        let ds = linears_den(self.view.bounds@);
        assert forall|m: Mem, args: Args| #[trigger] self.holds(m, args) implies self.earlier_point(
            m,
            args,
            q,
        ) by {
            assert forall|k: int| 0 <= k < q.len() implies match eval_linear(
                args,
                q,
                #[trigger] ds[k],
            ) {
                Some(b) => 0 <= q[k] < b,
                None => false,
            } by {
                assert(extends(q, q.take(k)));
                assert(eval_linear(args, q.take(k), ds[k]) == Some(bs[k]));
                assert(coord_in(p, bs, k));
                lemma_linear_prefix(args, q.take(k), q, ds[k]);
            }
            assert(in_box(args, q, self.view.den().rank, self.view.den().bounds));
        }
    }

    /// The points that start with `p` are right when those with each next coordinate below its
    /// bound `b` are.
    proof fn lemma_next_right(self, p: Seq<i64>, b: i64)
        requires
            p.len() < self.view.bounds@.len(),
            forall|args: Args, q: Point| #[trigger]
                params_are(self.at.params@, args) && #[trigger] self.boxed(args, q) && extends(
                    q,
                    pt_den(p),
                ) ==> 0 <= q[p.len() as int] < b,
            forall|w: i64| 0 <= w < b ==> #[trigger] self.right_from(p.push(w)),
        ensures
            self.right_from(p),
    {
        reveal(ViewData::den);
        reveal(LeafFact::right_from);
        assert forall|m: Mem, args: Args, q: Point| #[trigger]
            self.holds(m, args) && #[trigger] self.boxed(args, q) && extends(
                q,
                pt_den(p),
            ) implies self.point_ok(m, args, q) by {
            assert(params_are(self.at.params@, args));
            assert(q.len() == self.view.bounds@.len());
            let w = q[p.len() as int] as i64;
            assert(self.right_from(p.push(w)));
            assert(pt_den(p.push(w)) =~= pt_den(p).push(w as int));
            assert(extends(q, pt_den(p.push(w))));
        }
    }

    /// **Checks one whole point**, for `walk`. If its guards hold, its target must name a step of
    /// this record, and the cell must hold that step's value; or it names an earlier record's step,
    /// and the point is the witness for that.
    fn walk_point(&self, pt: &Vec<i64>, bs: Ghost<Seq<int>>) -> (r: Result<(bool, bool), LeafCause>)
        requires
            self.wf(),
            self.view.den().rank == self.view.bounds@.len(),
            pt@.len() == self.view.bounds@.len(),
            self.bounded(pt@, bs@),
        ensures
            r matches Ok((_, earlier)) ==> (!earlier ==> self.right_from(pt@)),
            r matches Ok((_, earlier)) ==> (earlier ==> exists|q: Point|
                extends(q, pt_den(pt@)) && #[trigger] self.earlier_everywhere(q)),
    {
        proof {
            reveal(ViewData::den);
            reveal(TargetData::den);
        }
        let ghost p0 = pt@;
        let live = match evaluate_guards(
            &self.view.guards,
            self.at.params,
            pt.as_slice(),
            self.at.tables,
        ) {
            Ok(b) => b,
            Err(c) => return Err(leaf_cause(c)),
        };
        if !live {
            proof {
                self.lemma_point_right(p0);
            }
            return Ok((false, false));
        }
        let t = self.target;
        let g = match evaluate_affine(&t.group, self.at.params, pt.as_slice(), self.at.tables) {
            Ok(x) => x,
            Err(c) => return Err(leaf_cause(c)),
        };
        let i = match evaluate_affine(&t.index, self.at.params, pt.as_slice(), self.at.tables) {
            Ok(x) => x,
            Err(c) => return Err(leaf_cause(c)),
        };
        let el = match evaluate_affine(&t.element, self.at.params, pt.as_slice(), self.at.tables) {
            Ok(x) => x,
            Err(c) => return Err(leaf_cause(c)),
        };
        match self.record.key_at(g, i) {
            KeyAt::Record { step } => {
                self.check_value(pt.as_slice(), step, el)?;
                proof {
                    self.lemma_value_point(p0, step, el);
                }
                Ok((true, false))
            },
            KeyAt::Earlier => {
                proof {
                    self.lemma_earlier_point(p0, bs@);
                    assert(extends(pt_den(p0), pt_den(p0)));
                }
                Ok((false, true))
            },
            KeyAt::Nothing => Err(LeafCause::NotRecord),
        }
    }

    /// **Visits every point of the box that starts with `pt`, once**, and says whether some live
    /// point names a step of this record, and whether some names an earlier record's. If none names
    /// an earlier record's, every point is right. If one does, there is a point that does so under
    /// every memory and argument record that holds the staged bytes. The walk refuses, at the first
    /// such point, a wrong word, a key that names nothing, and a point that names the other kind of
    /// record than one before it. `bs` are the bounds of `pt`'s coordinates, each evaluated at the
    /// coordinates before it.
    fn walk(&self, pt: &mut Vec<i64>, bs: Ghost<Seq<int>>) -> (r: Result<(bool, bool), LeafCause>)
        requires
            self.wf(),
            self.view.den().rank == self.view.bounds@.len(),
            self.bounded(old(pt)@, bs@),
        ensures
            r is Ok ==> final(pt)@ == old(pt)@,
            r matches Ok((_, earlier)) ==> (!earlier ==> self.right_from(old(pt)@)),
            r matches Ok((_, earlier)) ==> (earlier ==> exists|q: Point|
                extends(q, pt_den(old(pt)@)) && #[trigger] self.earlier_everywhere(q)),
        decreases self.view.bounds@.len() - old(pt)@.len(),
    {
        proof {
            reveal(ViewData::den);
            reveal(TargetData::den);
        }
        let ghost p0 = pt@;
        if pt.len() == self.view.bounds.len() {
            return self.walk_point(pt, bs);
        }
        let b = self.next_bound(pt)?;
        let (mut rec, mut earlier) = (false, false);
        let mut v: i64 = 0;
        while v < b
            invariant
                0 <= v,
                self.wf(),
                self.view.den().rank == self.view.bounds@.len(),
                pt@ == p0,
                p0 == old(pt)@,
                p0.len() < self.view.bounds@.len(),
                self.bounded(p0, bs@),
                forall|args: Args| #[trigger]
                    params_are(self.at.params@, args) ==> eval_linear(
                        args,
                        pt_den(p0),
                        linears_den(self.view.bounds@)[p0.len() as int],
                    ) == Some(b as int),
                forall|args: Args, q: Point| #[trigger]
                    params_are(self.at.params@, args) && #[trigger] self.boxed(args, q) && extends(
                        q,
                        pt_den(p0),
                    ) ==> 0 <= q[p0.len() as int] < b,
                !earlier ==> forall|w: i64| 0 <= w < v ==> #[trigger] self.right_from(p0.push(w)),
                earlier ==> exists|q: Point|
                    extends(q, pt_den(p0)) && #[trigger] self.earlier_everywhere(q),
            decreases b - v,
        {
            pt.push(v);
            let ghost bs1 = bs@.push(b as int);
            proof {
                self.lemma_bounded_next(p0, bs@, v, b);
            }
            let (r1, e1) = self.walk(pt, Ghost(bs1))?;
            let _ = pt.pop();
            assert(pt@ =~= p0);
            proof {
                if e1 {
                    self.lemma_shorter(p0, v);
                }
            }
            rec = rec || r1;
            earlier = earlier || e1;
            if rec && earlier {
                return Err(LeafCause::Mixed);
            }
            v += 1;
        }
        proof {
            if !earlier {
                self.lemma_next_right(p0, b);
            }
        }
        Ok((rec, earlier))
    }

    /// A witness for a longer prefix is one for the shorter.
    proof fn lemma_shorter(self, p: Seq<i64>, v: i64)
        requires
            exists|q: Point| extends(q, pt_den(p.push(v))) && #[trigger] self.earlier_everywhere(q),
        ensures
            exists|q: Point| extends(q, pt_den(p)) && #[trigger] self.earlier_everywhere(q),
    {
        let q = choose|q: Point|
            extends(q, pt_den(p.push(v))) && #[trigger] self.earlier_everywhere(q);
        assert(extends(q, pt_den(p)));
    }

    /// A fact whose witness names an earlier record's step everywhere is carried at `m` and `args`.
    proof fn lemma_carried_at(self, made: LeafCheckInputs, m: Mem, args: Args)
        requires
            exists|q: Point| #[trigger] self.earlier_everywhere(q),
            self.holds(m, args),
            self.env_at(m, args) == made_env(made, m, args),
        ensures
            leaf_carried(
                made_env(made, m, args),
                self.record.den(),
                MemAssert::Stores { view: self.view.den(), target: self.target.den() },
            ),
    {
        reveal(LeafFact::earlier_everywhere);
        reveal(leaf_carried);
        let q = choose|q: Point| #[trigger] self.earlier_everywhere(q);
        assert(self.earlier_point(m, args, q));
        let a = MemAssert::Stores { view: self.view.den(), target: self.target.den() };
        assert(leaf_earlier(
            made_env(made, m, args),
            a->Stores_view,
            a->Stores_target,
            self.record.den(),
            q,
        ));
    }

    /// **Checks one client leaf fact against the record**, under every memory and argument record
    /// that holds the staged bytes. `Carried`: some live point names an earlier record's step and
    /// none names this record's. `Checked`: every point is right (`point_ok`). A fact with no live
    /// point at all is checked too (its guards evaluate everywhere), since the core counts it as
    /// arriving. The fact is refused when its points are mixed or one is wrong.
    pub fn check_fact(&self) -> (r: Result<LeafOutcome, LeafCause>)
        requires
            self.wf(),
        ensures
            r matches Ok(LeafOutcome::Checked) ==> forall|m: Mem, args: Args, q: Point| #[trigger]
                self.holds(m, args) && #[trigger] self.boxed(args, q) ==> self.point_ok(m, args, q),
            r matches Ok(LeafOutcome::Carried) ==> exists|q: Point| #[trigger]
                self.earlier_everywhere(q),
    {
        proof {
            reveal(ViewData::den);
        }
        let n = self.view.bounds.len();
        if self.view.rank != n as u64 {
            // A box whose rank is not its number of bounds has no point.
            assert(self.view.den().bounds.len() == self.view.bounds@.len());
            assert(self.view.den().rank == self.view.rank as nat);
            assert(self.view.den().bounds.len() != self.view.den().rank);
            assert forall|m: Mem, args: Args, q: Point| #[trigger]
                self.holds(m, args) && #[trigger] self.boxed(args, q) implies self.point_ok(
                m,
                args,
                q,
            ) by {
                assert(in_box(args, q, self.view.den().rank, self.view.den().bounds));
            }
            return Ok(LeafOutcome::Checked);
        }
        let mut pt: Vec<i64> = Vec::new();
        let (_, earlier) = self.walk(&mut pt, Ghost(Seq::empty()))?;
        if earlier {
            return Ok(LeafOutcome::Carried);
        }
        reveal(LeafFact::right_from);
        assert forall|m: Mem, args: Args, q: Point| #[trigger]
            self.holds(m, args) && #[trigger] self.boxed(args, q) implies self.point_ok(
            m,
            args,
            q,
        ) by {
            assert(extends(q, pt_den(Seq::<i64>::empty())));
        }
        Ok(LeafOutcome::Checked)
    }
}

/// An element of a sequence stays in it after a push.
proof fn lemma_push_keeps(s: Seq<usize>, x: usize, y: usize)
    requires
        s.contains(y),
    ensures
        s.push(x).contains(y),
{
    let i = choose|i: int| 0 <= i < s.len() && s[i] == y;
    assert(s.push(x)[i] == y);
}

/// **The record's client leaves hold of its staged bytes.** This checks each entry fact that the
/// opened plan marks as a client leaf. A `Checked` fact holds at every point (`leaf_fact_ok`). A
/// fact whose live points all name an earlier record's steps is listed as carried. Anything else is
/// refused by name.
pub fn check_leaves(
    facts: &[AssertData],
    opened: &OpenedPlan,
    record: &InvocationKeys,
    values: &[LeafValue],
    at: &LeafRead,
) -> (r: Result<LeavesChecked, LeafFault>)
    requires
        record.wf(),
        opened.wf(),
        opened.facts() == facts@,
        opened.cx() == at.cx@,
    ensures
        r matches Ok(c) ==> {
            &&& c.made() == (LeafCheckInputs {
                facts: facts@,
                cx: at.cx@,
                names: record.names(),
                steps: record.steps(),
                values: values_env(values@),
                batch: record.den(),
                load: record.load(),
                graph: opened.graph(),
            })
            &&& forall|m: Mem, args: Args, x: int| #[trigger]
                staged_in(m, args, at.tables@) && params_are(at.params@, args) && 0 <= x
                    < facts@.len() && client_fact(opened.graph(), facts@[x])
                    && !c.carried_at().contains(x as usize) ==> leaf_fact_ok(
                    made_env(c.made(), m, args),
                    #[trigger] facts@[x].den(),
                )
            &&& forall|k: int|
                0 <= k < c.carried_at().len() ==> #[trigger] c.carried_at()[k] < facts@.len()
            &&& forall|m: Mem, args: Args, k: int| #[trigger]
                staged_in(m, args, at.tables@) && params_are(at.params@, args) && 0 <= k
                    < c.carried_at().len() ==> leaf_carried(
                    made_env(c.made(), m, args),
                    record.den(),
                    facts@[#[trigger] c.carried_at()[k] as int].den(),
                )
        },
{
    let ghost made = LeafCheckInputs {
        facts: facts@,
        cx: at.cx@,
        names: record.names(),
        steps: record.steps(),
        values: values_env(values@),
        batch: record.den(),
        load: record.load(),
        graph: opened.graph(),
    };
    proof {
        opened.lemma_len();
    }
    let list = ValueList::new(values);
    let mut carried: Vec<usize> = Vec::new();
    let mut x: usize = 0;
    while x < facts.len()
        invariant
            list.all() == values@,
            x <= facts@.len(),
            record.wf(),
            opened.wf(),
            opened.facts() == facts@,
            opened.cx() == at.cx@,
            opened.kinds().len() == facts@.len(),
            made == (LeafCheckInputs {
                facts: facts@,
                cx: at.cx@,
                names: record.names(),
                steps: record.steps(),
                values: values_env(values@),
                batch: record.den(),
                load: record.load(),
                graph: opened.graph(),
            }),
            forall|k: int| 0 <= k < carried@.len() ==> #[trigger] carried@[k] < x,
            forall|m: Mem, args: Args, k: int| #[trigger]
                staged_in(m, args, at.tables@) && params_are(at.params@, args) && 0 <= k
                    < carried@.len() ==> leaf_carried(
                    made_env(made, m, args),
                    record.den(),
                    facts@[#[trigger] carried@[k] as int].den(),
                ),
            forall|m: Mem, args: Args, y: int| #[trigger]
                staged_in(m, args, at.tables@) && params_are(at.params@, args) && 0 <= y < x
                    && client_fact(opened.graph(), facts@[y]) && !carried@.contains(y as usize)
                    ==> leaf_fact_ok(made_env(made, m, args), #[trigger] facts@[y].den()),
        decreases facts@.len() - x,
    {
        let ghost before = carried@;
        proof {
            opened.lemma_kind(x as int);
        }
        let ghost mut checked_here = false;
        match opened.kind(x) {
            EntryKind::ClientLeaf { word } => {
                if let AssertData::Stores { view, target } = &facts[x] {
                    let lf = LeafFact { view, target, kind: word, record, values: &list, at };
                    match lf.check_fact() {
                        Ok(LeafOutcome::Checked) => {
                            proof {
                                checked_here = true;
                                reveal(AssertData::den);
                                assert(facts@[x as int].den() == (MemAssert::Stores {
                                    view: view.den(),
                                    target: target.den(),
                                }));
                                assert forall|m: Mem, args: Args| #[trigger]
                                    staged_in(m, args, at.tables@) && params_are(
                                        at.params@,
                                        args,
                                    ) implies leaf_fact_ok(
                                    made_env(made, m, args),
                                    facts@[x as int].den(),
                                ) by {
                                    reveal(leaf_fact_ok);
                                    assert(lf.holds(m, args));
                                    assert(lf.env_at(m, args) == made_env(made, m, args));
                                    assert forall|q: Point| #[trigger]
                                        in_box(
                                            args,
                                            q,
                                            view.den().rank,
                                            view.den().bounds,
                                        ) implies leaf_point_ok(
                                        made_env(made, m, args),
                                        view.den(),
                                        target.den(),
                                        q,
                                    ) by {
                                        assert(lf.boxed(args, q));
                                    }
                                }
                            }
                        },
                        Ok(LeafOutcome::Carried) => {
                            proof {
                                reveal(AssertData::den);
                                assert(facts@[x as int].den() == (MemAssert::Stores {
                                    view: view.den(),
                                    target: target.den(),
                                }));
                                assert forall|m: Mem, args: Args| #[trigger]
                                    staged_in(m, args, at.tables@) && params_are(
                                        at.params@,
                                        args,
                                    ) implies leaf_carried(
                                    made_env(made, m, args),
                                    record.den(),
                                    facts@[x as int].den(),
                                ) by {
                                    assert(lf.holds(m, args));
                                    assert(lf.env_at(m, args) == made_env(made, m, args));
                                    lf.lemma_carried_at(made, m, args);
                                }
                            }
                            carried.push(x);
                            assert(carried@[carried@.len() - 1] == x);
                            assert(carried@.contains(x));
                        },
                        Err(c) => return Err(LeafFault { fact: x, cause: c }),
                    }
                } else {
                    return Err(LeafFault { fact: x, cause: LeafCause::NotIntegerLeaf });
                }
            },
            EntryKind::Other => {
                assert(!client_fact(opened.graph(), facts@[x as int]));
            },
        }
        assert(carried@ == before || carried@ == before.push(x));
        proof {
            assert forall|m: Mem, args: Args, y: int| #[trigger]
                staged_in(m, args, at.tables@) && params_are(at.params@, args) && 0 <= y < x + 1
                    && client_fact(opened.graph(), facts@[y]) && !carried@.contains(
                    y as usize,
                ) implies leaf_fact_ok(made_env(made, m, args), #[trigger] facts@[y].den()) by {
                if y < x {
                    if before.contains(y as usize) && carried@ != before {
                        lemma_push_keeps(before, x, y as usize);
                    }
                } else {
                    assert(checked_here || carried@.contains(x));
                }
            }
            assert forall|k: int| 0 <= k < carried@.len() implies #[trigger] carried@[k] < x
                + 1 by {
                if k < before.len() {
                    assert(carried@[k] == before[k]);
                }
            }
            assert forall|m: Mem, args: Args, k: int| #[trigger]
                staged_in(m, args, at.tables@) && params_are(at.params@, args) && 0 <= k
                    < carried@.len() implies leaf_carried(
                made_env(made, m, args),
                record.den(),
                facts@[#[trigger] carried@[k] as int].den(),
            ) by {
                if k < before.len() {
                    assert(carried@[k] == before[k]);
                }
            }
        }
        x += 1;
    }
    Ok(LeavesChecked { carried, made: Ghost(made) })
}

/// **From the check to the core's client ingress, at record `k`.** The check ran on this record's
/// entry facts, at the memory the record starts from, under its arguments and names; on the
/// record's steps the values it compared are the run's leaf values; and the certificate passes its
/// data check over the reference graph the check read (so every input-leaf ingress fact outside the
/// pages is a client fact: `lemma_ingress_client`). Then every such fact it did not leave to be
/// carried holds of the record's start memory for every value it names (`holds_for` with every id,
/// so for the client values `client_ingress_ok` asks and the fed values `engine_ingress_ok` asks,
/// which `holds_for` gives by unfolding).
///
/// The last requires (the check's conclusion at the record's start memory) has two givers:
/// `check_leaves`, for every memory whose staged tables hold the bytes it read (`staged_in`), and
/// the fact that the inbox block still holds those bytes when the record starts (`staged_in` at
/// `invocation_entry`), which the block's naming gives, not the check.
///
/// `l` is what the check was made for and `carried` the facts it left, by position: a session keeps
/// these two and not the check.
pub proof fn lemma_made_ingress(
    d: Deployment,
    r: Run,
    k: int,
    l: LeafCheckInputs,
    carried: Seq<usize>,
)
    requires
        0 <= k < r.invocations.len(),
        l.facts.len() == entry_of(d, r, k).len(),
        forall|x: int|
            0 <= x < entry_of(d, r, k).len() ==> #[trigger] entry_of(d, r, k)[x]
                == l.facts[x].den(),
        l.names == r.invocations[k].names,
        forall|id: ValueId|
            l.steps.contains(id.step) && #[trigger] l.values.contains_key(id) ==> leaf_env(
                d,
                r,
            ).contains_key(id) && leaf_env(d, r)[id] == l.values[id],
        admissible_data(d.reference_graph, d.cert),
        l.graph == d.reference_graph,
        forall|x: int|
            0 <= x < l.facts.len() && client_fact(l.graph, l.facts[x]) && !carried.contains(
                x as usize,
            ) ==> leaf_fact_ok(
                made_env(l, invocation_entry(r.invocations[k]), r.invocations[k].args),
                #[trigger] l.facts[x].den(),
            ),
    ensures
        forall|x: int|
            0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
                d,
                #[trigger] entry_of(d, r, k)[x],
            ) && input_node(d, assert_node(entry_of(d, r, k)[x])) && !paged(l.facts[x])
                && !carried.contains(x as usize) ==> holds_for(
                l.cx,
                invocation_entry(r.invocations[k]),
                r.invocations[k].args,
                r.invocations[k].names,
                entry_of(d, r, k)[x],
                leaf_env(d, r),
                |id: ValueId| true,
            ),
{
    let e = made_env(l, invocation_entry(r.invocations[k]), r.invocations[k].args);
    assert forall|x: int|
        0 <= x < entry_of(d, r, k).len() && is_ingress_assert(d, #[trigger] entry_of(d, r, k)[x])
            && input_node(d, assert_node(entry_of(d, r, k)[x])) && !paged(l.facts[x])
            && !carried.contains(x as usize) implies holds_for(
        e.cx,
        invocation_entry(r.invocations[k]),
        r.invocations[k].args,
        r.invocations[k].names,
        entry_of(d, r, k)[x],
        leaf_env(d, r),
        |id: ValueId| true,
    ) by {
        let a = entry_of(d, r, k)[x];
        assert(a == l.facts[x].den());
        lemma_ingress_client(d, l.facts[x]);
        assert(leaf_fact_ok(e, a));
        lemma_fact_holds_for(d, r, e, a);
    }
}

/// `lemma_made_ingress`, for a check that is at hand.
pub proof fn lemma_leaves_ingress(d: Deployment, r: Run, k: int, c: LeavesChecked)
    requires
        0 <= k < r.invocations.len(),
        c.made().facts.len() == entry_of(d, r, k).len(),
        forall|x: int|
            0 <= x < entry_of(d, r, k).len() ==> #[trigger] entry_of(d, r, k)[x]
                == c.made().facts[x].den(),
        c.made().names == r.invocations[k].names,
        forall|id: ValueId|
            c.made().steps.contains(id.step) && #[trigger] c.made().values.contains_key(id)
                ==> leaf_env(d, r).contains_key(id) && leaf_env(d, r)[id] == c.made().values[id],
        admissible_data(d.reference_graph, d.cert),
        c.made().graph == d.reference_graph,
        forall|x: int|
            0 <= x < c.made().facts.len() && client_fact(c.made().graph, c.made().facts[x])
                && !c.carried_at().contains(x as usize) ==> leaf_fact_ok(
                made_env(c.made(), invocation_entry(r.invocations[k]), r.invocations[k].args),
                #[trigger] c.made().facts[x].den(),
            ),
    ensures
        forall|x: int|
            0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
                d,
                #[trigger] entry_of(d, r, k)[x],
            ) && input_node(d, assert_node(entry_of(d, r, k)[x])) && !paged(c.made().facts[x])
                && !c.carried_at().contains(x as usize) ==> holds_for(
                c.made().cx,
                invocation_entry(r.invocations[k]),
                r.invocations[k].args,
                r.invocations[k].names,
                entry_of(d, r, k)[x],
                leaf_env(d, r),
                |id: ValueId| true,
            ),
{
    lemma_made_ingress(d, r, k, c.made(), c.carried_at());
}

/// **An input-leaf ingress fact outside the pages is a client fact**: under the certificate's data
/// check, a `Stores` on an optimized-graph node whose op is `ClientInput` names a reference-graph
/// client leaf, unsplit (sub 0).
proof fn lemma_ingress_client(d: Deployment, f: AssertData)
    requires
        admissible_data(d.reference_graph, d.cert),
        is_ingress_assert(d, f.den()),
        input_node(d, assert_node(f.den())),
        !paged(f),
    ensures
        client_fact(d.reference_graph, f),
{
    reveal(AssertData::den);
    if let AssertData::Stores { target, .. } = f {
        let n = target.node.den();
        assert(assert_node(f.den()) == n);
        lemma_optimized_graph_client_input(d.reference_graph, d.cert, n);
        assert(reference_node_id(target.node.base.0) == n);
    }
}

/// **A client input of the derived graph is a reference-graph client input, unsplit**: under the
/// certificate's data check, an optimized-graph node whose op is `ClientInput` is its own base
/// (sub 0) and a reference-graph client leaf. No rewrite makes a leaf op: a replica has a
/// continuous op, partition parts and combines and law nodes have non-leaf ops, and a slice op is
/// continuous.
pub proof fn lemma_optimized_graph_client_input(
    g1: OperatorGraph,
    cert: RewriteCert,
    m: GraphNodeId,
)
    requires
        admissible_data(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
        derive(g1, cert).kinds[derive(g1, cert).nodes[m].op] is ClientInput,
    ensures
        m.sub == 0,
        is_client_leaf(g1, m),
{
    let b = base_id(m);
    let node = g1.nodes[b];
    let x = derive(g1, cert).nodes[m];
    lemma_classify(g1, cert, m);
    lemma_derive_fields(g1, cert);
    assert(g1.kinds[x.op] is ClientInput);
    let rw = rewrite_of(cert, b);
    if cert.rewrites.contains_key(b) {
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
    }
    if m.sub <= rewrite_sub_count(cert, b) {
        match rw {
            Rewrite::Identity => {
                lemma_rewire(cert, b, b, node);
            },
            Rewrite::Replicate { .. } => {
                lemma_rewire(cert, b, m, node);
            },
            Rewrite::Partition { axis, extent, parts } => {
                match part_ops(g1, b, axis, extent, parts) {
                    Some(po) => {
                        if m.sub == 0 {
                            assert(computed_kind(g1, po.combine));
                        } else {
                            assert(computed_kind(g1, po.parts[(m.sub - 1) as int]));
                        }
                    },
                    None => {},
                }
            },
            Rewrite::ProvedLaw { law, .. } => {
                match (g1.laws.apply)(law, g1.nodes, b) {
                    Some(r) => {
                        assert(r.0.contains_key(m));
                        assert(computed_kind(g1, r.0[m].op));
                    },
                    None => {},
                }
            },
        }
        assert(m == b);
        assert(g1.nodes.contains_key(m));
    } else {
        let o = slice_op_of(cert, b, m);
        let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| #[trigger]
            slice_use(g1, cert, c, i, k, b, o);
        assert(slice_use(g1, cert, c, i, k, b, o));
        assert(cert.rewrites.contains_key(c));
        assert(rewrite_ok(g1, c, cert.rewrites[c]));
        let po = part_ops(
            g1,
            c,
            rewrite_of(cert, c)->Partition_axis,
            rewrite_of(cert, c)->Partition_extent,
            rewrite_of(cert, c)->Partition_parts,
        )->Some_0;
        assert(po.in_slices[i] is Some);
        assert(g1.kinds[po.in_slices[i]->Some_0[k]] is Continuous);
    }
}

/// If every point of a fact is right, `holds_for` holds of it with the run's leaf values, under the
/// two ties.
proof fn lemma_fact_holds_for(d: Deployment, r: Run, e: LeafEnv, a: MemAssert)
    requires
        leaf_fact_ok(e, a),
        forall|id: ValueId|
            e.steps.contains(id.step) && #[trigger] e.env.contains_key(id) ==> leaf_env(
                d,
                r,
            ).contains_key(id) && leaf_env(d, r)[id] == e.env[id],
    ensures
        holds_for(e.cx, e.mem, e.args, e.names, a, leaf_env(d, r), |id: ValueId| true),
{
    reveal(leaf_fact_ok);
    match a {
        MemAssert::Stores { view, target } => {
            assert forall|q: Point| #[trigger]
                in_box(e.args, q, view.rank, view.bounds) implies guards_defined(
                e.mem,
                e.args,
                q,
                view.guards,
            ) && (guards_hold(e.mem, e.args, q, view.guards) ==> match target_id(
                e.mem,
                e.args,
                e.names,
                target,
                q,
            ) {
                Some((id, el)) => true ==> stores_at(
                    e.cx,
                    e.mem,
                    e.args,
                    e.names,
                    view,
                    target,
                    leaf_env(d, r),
                    q,
                ),
                None => false,
            }) by {
                assert(leaf_point_ok(e, view, target, q));
                if guards_hold(e.mem, e.args, q, view.guards) {
                    if let Some((id, el)) = target_id(e.mem, e.args, e.names, target, q) {
                        assert(e.steps.contains(id.step));
                        assert(stores_at(e.cx, e.mem, e.args, e.names, view, target, e.env, q));
                        assert(e.env.contains_key(id));
                        assert(leaf_env(d, r)[id] == e.env[id]);
                    }
                }
            }
        },
        _ => {},
    }
}

/// **A carried fact does not arrive at record `k`.** The check found a live point of it that names
/// an earlier record's step, and record `k` does not run such a step. So the core's `arrives` is
/// false, and `client_ingress_ok` asks nothing of the fact; `entry_sourced` does. `l` is what the
/// check was made for: a session keeps that and not the check.
pub proof fn lemma_made_not_arriving(d: Deployment, r: Run, k: int, l: LeafCheckInputs, x: int)
    requires
        0 <= k < r.invocations.len(),
        0 <= x < entry_of(d, r, k).len(),
        x < l.facts.len(),
        entry_of(d, r, k)[x] == l.facts[x].den(),
        l.names == r.invocations[k].names,
        forall|st: StepId| #[trigger]
            earlier_step(l.batch, st) ==> !r.invocations[k].steps.contains(st),
        leaf_carried(
            made_env(l, invocation_entry(r.invocations[k]), r.invocations[k].args),
            l.batch,
            l.facts[x].den(),
        ),
        input_node(d, assert_node(entry_of(d, r, k)[x])),
    ensures
        !arrives(d, r, k, entry_of(d, r, k)[x]),
{
    reveal(leaf_carried);
    let e = made_env(l, invocation_entry(r.invocations[k]), r.invocations[k].args);
    let a = entry_of(d, r, k)[x];
    match a {
        MemAssert::Stores { view, target } => {
            let q = choose|q: Point| #[trigger] leaf_earlier(e, view, target, l.batch, q);
            assert(point_ok(invocation_entry(r.invocations[k]), r.invocations[k].args, view, q));
            let (id, el) = target_id(e.mem, e.args, e.names, target, q).unwrap();
            assert(earlier_step(l.batch, id.step));
            assert(!r.invocations[k].steps.contains(id.step));
        },
        _ => {},
    }
}

/// `lemma_made_not_arriving`, for a check that is at hand.
pub proof fn lemma_carried_not_arriving(d: Deployment, r: Run, k: int, c: LeavesChecked, x: int)
    requires
        0 <= k < r.invocations.len(),
        0 <= x < entry_of(d, r, k).len(),
        x < c.made().facts.len(),
        entry_of(d, r, k)[x] == c.made().facts[x].den(),
        c.made().names == r.invocations[k].names,
        forall|st: StepId| #[trigger]
            earlier_step(c.made().batch, st) ==> !r.invocations[k].steps.contains(st),
        leaf_carried(
            made_env(c.made(), invocation_entry(r.invocations[k]), r.invocations[k].args),
            c.made().batch,
            c.made().facts[x].den(),
        ),
        input_node(d, assert_node(entry_of(d, r, k)[x])),
    ensures
        !arrives(d, r, k, entry_of(d, r, k)[x]),
{
    lemma_made_not_arriving(d, r, k, c.made(), x);
}

} // verus!
