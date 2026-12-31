//! **The values of a contract's operators, one after the other** (`lemma_values`): for each item
//! whose inputs are numbers a result for each operator, over the inputs and the results before it,
//! that the operator accepts and that the outputs' formats can say.
use super::formats::*;
#[cfg(verus_keep_ghost)]
use super::lengths::as_seen;
use super::lengths::PortSeen;
use super::met::*;
pub use super::names::NumbersFrom;
use super::operators::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::acceptable;
use coral_graph_ir::plugin::op::OpSpec;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Operator `op` of the deployment is the family `A` with the words `w`.
#[verifier::opaque]
pub open spec fn operator_is<A: OpSpec>(sem: Sem, op: OpId, w: Seq<nat>) -> bool {
    forall|ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
        (sem.policy.rel)(op, ins, t) == acceptable::<A>(w, ins, t)
}

/// What is known of an operator's written-down value.
#[derive(Clone, Copy)]
pub struct OpSeen {
    /// Its length.
    pub len: u64,
    /// Its numbers.
    pub numbers: NumbersFrom,
}

/// The numbers of `t` are what `x` says, over the ports' tensors `ins`.
pub open spec fn known(x: NumbersFrom, ins: Seq<Seq<Tensor>>, t: Tensor) -> bool {
    forall|e: int|
        0 <= e < t.len() ==> {
            let v = #[trigger] t[e];
            match x {
                NumbersFrom::Zeros => v == 0real,
                NumbersFrom::Port(p) => v == 0real || stands_in(ins[p as int][0], v),
                NumbersFrom::Words(n) => whole_word(v) && v.floor() < n,
            }
        }
}

/// The first `n` values are what `xs` says.
pub open spec fn values_known(
    ins: Seq<Seq<Tensor>>,
    vs: Seq<Tensor>,
    xs: Seq<OpSeen>,
    n: int,
) -> bool {
    n <= vs.len() && forall|c: int|
        0 <= c < n ==> (#[trigger] vs[c]).len() == xs[c].len && known(xs[c].numbers, ins, vs[c])
}

/// An operand's tensors, over the ports' and the earlier values.
pub open spec fn given(ins: Seq<Seq<Tensor>>, vs: Seq<Tensor>, o: Operand) -> Seq<Tensor> {
    match o {
        Operand::Input(p) => ins[p as int],
        Operand::Body(c) => seq![vs[c as int]],
        Operand::Carry { .. } => Seq::empty(),
    }
}

/// What operator `b` takes in.
pub open spec fn args_of(k: KernelContract, ins: Seq<Seq<Tensor>>, vs: Seq<Tensor>, b: int) -> Seq<
    Seq<Tensor>,
> {
    k.body[b].args.map_values(|o: Operand| given(ins, vs, o))
}

/// Operator `b` accepts `t`, and `t` is what `x` says.
pub open spec fn step_right(
    sem: Sem,
    k: KernelContract,
    ins: Seq<Seq<Tensor>>,
    vs: Seq<Tensor>,
    b: int,
    x: OpSeen,
    t: Tensor,
) -> bool {
    &&& (sem.policy.rel)(k.body[b].op, args_of(k, ins, vs, b), t)
    &&& t.len() == x.len && known(x.numbers, ins, t)
}

/// **Over all inputs and earlier values that are known so, operator `b` has a value that is what
/// `x` says.**
#[verifier::opaque]
pub open spec fn step_gives(
    sem: Sem,
    k: KernelContract,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    b: int,
    x: OpSeen,
) -> bool {
    forall|ins: Seq<Seq<Tensor>>, vs: Seq<Tensor>|
        as_seen(ins, seen) && #[trigger] values_known(ins, vs, xs, b) ==> exists|t: Tensor|
         #[trigger]
            step_right(sem, k, ins, vs, b, x, t)
}

/// `vs` are values of the first `n` operators over the inputs `ins`, each accepted and what `xs`
/// says.
pub open spec fn values_there(
    sem: Sem,
    k: KernelContract,
    ins: Seq<Seq<Tensor>>,
    xs: Seq<OpSeen>,
    n: nat,
    vs: Seq<Tensor>,
) -> bool {
    &&& vs.len() == n && values_known(ins, vs, xs, n as int)
    &&& forall|b: int| 0 <= b < n ==> step_right(sem, k, ins, vs, b, xs[b], #[trigger] vs[b])
}

/// What an operator takes in depends on the values before it alone.
proof fn lemma_args_same(
    k: KernelContract,
    ins: Seq<Seq<Tensor>>,
    vs: Seq<Tensor>,
    ws: Seq<Tensor>,
    b: int,
)
    requires
        formed(k) && 0 <= b < k.body.len(),
        forall|c: int| 0 <= c < b ==> vs[c] == #[trigger] ws[c],
    ensures
        args_of(k, ins, vs, b) == args_of(k, ins, ws, b),
{
    assert forall|a: int| 0 <= a < k.body[b].args.len() implies #[trigger] args_of(k, ins, vs, b)[a]
        == args_of(k, ins, ws, b)[a] by {
        assert(plain_operand(k, k.body[b].args[a], b)) by {
            reveal(formed);
        }
    }
    assert(args_of(k, ins, vs, b) =~= args_of(k, ins, ws, b));
}

/// There are such values, one after the other.
proof fn lemma_built(
    sem: Sem,
    k: KernelContract,
    seen: Seq<PortSeen>,
    ins: Seq<Seq<Tensor>>,
    xs: Seq<OpSeen>,
    n: nat,
) -> (ws: Seq<Tensor>)
    requires
        formed(k) && as_seen(ins, seen) && n <= k.body.len(),
        forall|b: int| 0 <= b < n ==> #[trigger] step_gives(sem, k, seen, xs, b, xs[b]),
    ensures
        values_there(sem, k, ins, xs, n, ws),
    decreases n,
{
    if n == 0 {
        return Seq::empty();
    }
    let b = n - 1;
    let vs = lemma_built(sem, k, seen, ins, xs, b as nat);
    assert(step_gives(sem, k, seen, xs, b, xs[b]));
    assert(exists|t: Tensor| #[trigger] step_right(sem, k, ins, vs, b, xs[b], t)) by {
        reveal(step_gives);
    }
    let t = choose|t: Tensor| #[trigger] step_right(sem, k, ins, vs, b, xs[b], t);
    let ws = vs.push(t);
    assert forall|c: int| 0 <= c < n implies step_right(
        sem,
        k,
        ins,
        ws,
        c,
        xs[c],
        #[trigger] ws[c],
    ) by {
        lemma_args_same(k, ins, vs, ws, c);
        if c < b {
            assert(ws[c] == vs[c]);
        }
    }
    ws
}

// ---------------------------------------------------------------- What the outputs can say
/// Format `f` of the view `v` can say a value that is what `x` says.
pub open spec fn says(cx: CodecEnv, k: KernelContract, x: OpSeen, v: View, f: CellFormat) -> bool {
    &&& reads_as(cx, v.codec, f) && v.cells[0].dtype.width == f.width()
    &&& match x.numbers {
        NumbersFrom::Zeros => true,
        NumbersFrom::Port(p) => p < k.inputs.len() && copied_from(k.inputs[p as int], v),
        NumbersFrom::Words(_) => f == CellFormat::Word(WordKind::I64),
    }
}

/// A number that a port's member holds is one that a cell of the port's format says.
proof fn lemma_number_said(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    g: Mem,
    i: int,
    p: int,
    e: int,
    v: View,
)
    requires
        0 <= p < k.inputs.len() && copied_from(k.inputs[p], v),
        item_inputs(cx, g, args, k, i) is Some && item_inputs(cx, g, args, k, i)->0[p].len() >= 1,
        0 <= e < item_inputs(cx, g, args, k, i)->0[p][0].len(),
    ensures
        can_mean(cx, v.codec, v.cells[0].dtype.width, item_inputs(cx, g, args, k, i)->0[p][0][e]),
{
    let q = k.inputs[p];
    assert(port_tensors(cx, g, args, q, i) is Some);
    assert(member_tensor(cx, g, args, q, i, 0) is Some);
    assert(elem_at(cx, g, args, q, i, 0, e) matches Some(Scalar::Finite(_)));
    let r = elem_point(g, args, q.view, i, 0, e)->0;
    assert(view_scalar(cx, g, args, q.view, r) matches Some(Scalar::Finite(_)));
    assert(cell_value(g, args, r, q.view.cells[0]) is Some);
    let b = cell_value(g, args, r, q.view.cells[0])->0;
    lemma_one_cell(cx, g, args, q.view, r, b);
    assert(means(cx, v.codec, b, item_inputs(cx, g, args, k, i)->0[p][0][e]));
}

/// A number of such a value is one that the format can say.
proof fn lemma_said(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    g: Mem,
    i: int,
    x: OpSeen,
    v: View,
    f: CellFormat,
    y: real,
)
    requires
        says(cx, k, x, v, f) && item_inputs(cx, g, args, k, i) is Some,
        known(x.numbers, item_inputs(cx, g, args, k, i)->0, seq![y]),
        forall|p: int|
            0 <= p < k.inputs.len() ==> (#[trigger] item_inputs(cx, g, args, k, i)->0[p]).len()
                >= 1,
    ensures
        can_mean(cx, v.codec, v.cells[0].dtype.width, y),
{
    let ins = item_inputs(cx, g, args, k, i)->0;
    assert(seq![y][0] == y);
    lemma_can_mean_zero(cx, v.codec, f);
    match x.numbers {
        NumbersFrom::Zeros => {},
        NumbersFrom::Words(_) => lemma_can_mean_word(cx, v.codec, y),
        NumbersFrom::Port(p) => if y != 0real {
            let from = ins[p as int][0];
            assert(stands_in(from, y));
            let n = choose|n: int| 0 <= n < from.len() && #[trigger] from[n] == y;
            assert(ins[p as int].len() >= 1);
            lemma_number_said(cx, k, args, g, i, p as int, n, v);
        },
    }
}

// ---------------------------------------------------------------- The whole contract
/// **All operators of the contract have values where it starts**, of the lengths that it says, and
/// each output can say what it stores.
#[verifier::opaque]
pub open spec fn has_values(
    sem: Sem,
    k: KernelContract,
    args: Args,
    g: Mem,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    fs: Seq<CellFormat>,
) -> bool {
    &&& formed(k) && xs.len() == k.body.len() && seen.len() == k.inputs.len()
    &&& forall|b: int| 0 <= b < xs.len() ==> #[trigger] step_gives(sem, k, seen, xs, b, xs[b])
    &&& forall|i: int, b: int|
        0 <= i < item_count(g, args, k) && 0 <= b < xs.len() ==> #[trigger] body_len(
            g,
            args,
            k,
            i,
            b,
        ) == Some(xs[b].len as int)
    &&& forall|i: int|
        0 <= i < item_count(g, args, k) ==> (#[trigger] item_inputs(
            sem.codecs,
            g,
            args,
            k,
            i,
        ) matches Some(ins) ==> as_seen(ins, seen))
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> ((#[trigger] k.outputs[o]).source matches Operand::Body(b)
            ==> says(sem.codecs, k, xs[b as int], k.outputs[o].view, fs[o]))
}

/// The values of item `i`.
pub open spec fn of_item(vals: IMap<(int, int), Tensor>, i: int, n: nat) -> Seq<Tensor> {
    Seq::new(n, |b: int| vals[(i, b)])
}

/// Each element of operator `b`'s values is 0 or, where the operator chooses words, one below its
/// bound.
pub open spec fn words_below(vals: IMap<(int, int), Tensor>, b: int, x: NumbersFrom) -> bool {
    forall|i: int, e: int|
        {
            let v = #[trigger] elem_of(vals, i, b, e);
            x matches NumbersFrom::Words(n) ==> v == 0real || (whole_word(v) && v.floor() < n)
        }
}

/// Every item whose inputs are numbers has such values.
pub open spec fn items_there(
    sem: Sem,
    k: KernelContract,
    args: Args,
    g: Mem,
    xs: Seq<OpSeen>,
    vals: IMap<(int, int), Tensor>,
) -> bool {
    &&& forall|at: (int, int)| #[trigger] vals.contains_key(at)
    &&& forall|i: int|
        0 <= i < item_count(g, args, k) ==> (#[trigger] item_inputs(
            sem.codecs,
            g,
            args,
            k,
            i,
        ) matches Some(ins) ==> values_there(
            sem,
            k,
            ins,
            xs,
            k.body.len(),
            of_item(vals, i, k.body.len()),
        ))
}

/// The values of item `i` are what `xs` says, and each is accepted.
proof fn lemma_item(
    sem: Sem,
    k: KernelContract,
    args: Args,
    g: Mem,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    fs: Seq<CellFormat>,
    i: int,
    b: int,
    vals: IMap<(int, int), Tensor>,
)
    requires
        has_values(sem, k, args, g, seen, xs, fs) && items_there(sem, k, args, g, xs, vals),
        0 <= i < item_count(g, args, k) && 0 <= b < k.body.len(),
        item_inputs(sem.codecs, g, args, k, i) is Some,
    ensures
        ({
            let ins = item_inputs(sem.codecs, g, args, k, i)->0;
            let ev = unit_from(k.events.len(), event_from(k, args, g, g), args, vals, g);
            &&& body_len(g, args, k, i, b) == Some(vals[(i, b)].len() as int)
            &&& (sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, i, b), vals[(i, b)])
            &&& known(xs[b].numbers, ins, vals[(i, b)])
        }),
{
    reveal(has_values);
    let ins = item_inputs(sem.codecs, g, args, k, i)->0;
    let ev = unit_from(k.events.len(), event_from(k, args, g, g), args, vals, g);
    let vs = of_item(vals, i, k.body.len());
    assert(as_seen(ins, seen));
    assert(values_there(sem, k, ins, xs, k.body.len(), vs));
    assert(vals[(i, b)] == vs[b]);
    assert(step_right(sem, k, ins, vs, b, xs[b], vs[b]));
    assert forall|a: int| 0 <= a < k.body[b].args.len() implies #[trigger] body_ins(
        k,
        ev,
        ins,
        i,
        b,
    )[a] == args_of(k, ins, vs, b)[a] by {
        assert(plain_operand(k, k.body[b].args[a], b)) by {
            reveal(formed);
        }
        if let Operand::Body(c) = k.body[b].args[a] {
            assert(vals[(i, c as int)] == vs[c as int]);
        }
    }
    assert(body_ins(k, ev, ins, i, b) =~= args_of(k, ins, vs, b));
}

/// A number of the value of operator `b` for item `i` is one that a view can say which can say the
/// value.
proof fn lemma_elem_can(
    sem: Sem,
    k: KernelContract,
    args: Args,
    g: Mem,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    fs: Seq<CellFormat>,
    at: (int, int, int),
    vals: IMap<(int, int), Tensor>,
    v: View,
    f: CellFormat,
)
    requires
        has_values(sem, k, args, g, seen, xs, fs) && items_there(sem, k, args, g, xs, vals),
        0 <= at.0 < item_count(g, args, k) && 0 <= at.1 < k.body.len(),
        item_inputs(sem.codecs, g, args, k, at.0) is Some,
        0 <= at.2 < vals[(at.0, at.1)].len() && says(sem.codecs, k, xs[at.1], v, f),
    ensures
        can_mean(sem.codecs, v.codec, v.cells[0].dtype.width, vals[(at.0, at.1)][at.2]),
{
    let (i, b, e) = at;
    let (t, ins) = (vals[(i, b)], item_inputs(sem.codecs, g, args, k, i)->0);
    lemma_item(sem, k, args, g, seen, xs, fs, i, b, vals);
    let y = t[e];
    assert(known(xs[b].numbers, ins, seq![y])) by {
        assert(known(xs[b].numbers, ins, t));
        assert(t[e] == y);
        assert(seq![y][0] == y);
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] ins[p]).len() >= 1 by {
        reveal(has_values);
        assert(as_seen(ins, seen));
    }
    lemma_said(sem.codecs, k, args, g, i, xs[b], v, f, y);
}

/// Output `o` can say the numbers of the value that it stores.
proof fn lemma_output_can(
    sem: Sem,
    k: KernelContract,
    args: Args,
    g: Mem,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    fs: Seq<CellFormat>,
    o: int,
    vals: IMap<(int, int), Tensor>,
)
    requires
        has_values(sem, k, args, g, seen, xs, fs) && items_there(sem, k, args, g, xs, vals),
        0 <= o < k.outputs.len() && k.outputs[o].source is Body,
    ensures
        output_can(sem.codecs, k, args, g, vals, o, k.outputs[o].source->Body_0),
{
    let (cx, x, b) = (sem.codecs, k.outputs[o], k.outputs[o].source->Body_0);
    assert(b < k.body.len()) by {
        reveal(has_values);
        reveal(formed);
        assert(plain_operand(k, x.source, k.body.len() as int));
    }
    assert(says(cx, k, xs[b as int], x.view, fs[o])) by {
        reveal(has_values);
    }
    lemma_can_mean_zero(cx, x.view.codec, fs[o]);
    assert forall|i: int, e: int|
        0 <= i < item_count(g, args, k) && item_inputs(cx, g, args, k, i) is Some implies can_mean(
        cx,
        x.view.codec,
        x.view.cells[0].dtype.width,
        #[trigger] elem_of(vals, i, b as int, e),
    ) by {
        let t = vals[(i, b as int)];
        if 0 <= e < t.len() {
            lemma_elem_can(sem, k, args, g, seen, xs, fs, (i, b as int, e), vals, x.view, fs[o]);
            assert(vals.contains_key((i, b as int)));
            assert(t[e] == elem_of(vals, i, b as int, e));
        }
    }
}

/// **There are right values for all items.**
pub proof fn lemma_values(
    sem: Sem,
    k: KernelContract,
    args: Args,
    g: Mem,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    fs: Seq<CellFormat>,
) -> (vals: IMap<(int, int), Tensor>)
    requires
        has_values(sem, k, args, g, seen, xs, fs),
    ensures
        values_right(sem, k, args, g, vals),
        forall|b: int| 0 <= b < k.body.len() ==> words_below(vals, b, #[trigger] xs[b].numbers),
{
    let n = k.body.len();
    let ins = |i: int| item_inputs(sem.codecs, g, args, k, i)->0;
    let vals = IMap::new(
        |at: (int, int)| true,
        |at: (int, int)|
            if 0 <= at.0 < item_count(g, args, k) && 0 <= at.1 < n && item_inputs(
                sem.codecs,
                g,
                args,
                k,
                at.0,
            ) is Some {
                (choose|vs: Seq<Tensor>| #[trigger]
                    values_there(sem, k, ins(at.0), xs, n, vs))[at.1]
            } else {
                Seq::empty()
            },
    );
    assert forall|i: int| 0 <= i < item_count(g, args, k) implies (#[trigger] item_inputs(
        sem.codecs,
        g,
        args,
        k,
        i,
    ) matches Some(x) ==> values_there(sem, k, x, xs, n, of_item(vals, i, n))) by {
        if item_inputs(sem.codecs, g, args, k, i) is Some {
            reveal(has_values);
            assert(as_seen(ins(i), seen));
            let there = lemma_built(sem, k, seen, ins(i), xs, n);
            assert(values_there(sem, k, ins(i), xs, n, there));
            let vs = choose|vs: Seq<Tensor>| #[trigger] values_there(sem, k, ins(i), xs, n, vs);
            assert(of_item(vals, i, n) =~= vs);
        }
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies ((
    #[trigger] k.outputs[o]).source matches Operand::Body(b) ==> output_can(
        sem.codecs,
        k,
        args,
        g,
        vals,
        o,
        b,
    )) by {
        if k.outputs[o].source is Body {
            lemma_output_can(sem, k, args, g, seen, xs, fs, o, vals);
        }
    }
    assert forall|i: int, b: int| 0 <= i < item_count(g, args, k) && 0 <= b < k.body.len() implies {
        item_inputs(sem.codecs, g, args, k, i) matches Some(ins) ==> {
            &&& #[trigger] vals.contains_key((i, b))
            &&& body_len(g, args, k, i, b) == Some(vals[(i, b)].len() as int)
            &&& (sem.policy.rel)(
                k.body[b].op,
                body_ins(
                    k,
                    unit_from(k.events.len(), event_from(k, args, g, g), args, vals, g),
                    ins,
                    i,
                    b,
                ),
                vals[(i, b)],
            )
        }
    } by {
        if item_inputs(sem.codecs, g, args, k, i) is Some {
            lemma_item(sem, k, args, g, seen, xs, fs, i, b, vals);
        }
    }
    assert forall|b: int| 0 <= b < k.body.len() implies words_below(
        vals,
        b,
        #[trigger] xs[b].numbers,
    ) by {
        assert forall|i: int, e: int| xs[b].numbers is Words implies {
            let v = #[trigger] elem_of(vals, i, b, e);
            v == 0real || (whole_word(v) && v.floor() < xs[b].numbers->Words_0)
        } by {
            if 0 <= i < item_count(g, args, k) && item_inputs(sem.codecs, g, args, k, i) is Some {
                lemma_item(sem, k, args, g, seen, xs, fs, i, b, vals);
            }
        }
    }
    reveal(values_right);
    vals
}

/// A contract that copies needs no value.
pub proof fn lemma_no_values(sem: Sem, k: KernelContract, args: Args, g: Mem)
    requires
        formed(k) && k.body.len() == 0,
    ensures
        values_right(sem, k, args, g, IMap::empty()),
{
    reveal(values_right);
    assert forall|o: int| 0 <= o < k.outputs.len() implies !((
    #[trigger] k.outputs[o]).source is Body) by {
        reveal(formed);
        assert(plain_operand(k, k.outputs[o].source, k.body.len() as int));
    }
}

} // verus!
