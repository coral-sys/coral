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
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::{lemma_last_is_reader, lemma_one_apart};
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
                NumbersFrom::Port(p) => v == 0real || ins[p as int].len() >= 1 && stands_in(
                    ins[p as int][0],
                    v,
                ),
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

/// What the operands that go on stand for.
pub type Others = spec_fn(Operand) -> Seq<Tensor>;

/// Where no operand goes on.
pub open spec fn no_others() -> Others {
    |o: Operand| Seq::empty()
}

/// An operand's tensors, over the ports' and the earlier values.
pub open spec fn given(ins: Seq<Seq<Tensor>>, vs: Seq<Tensor>, o: Operand, ex: Others) -> Seq<
    Tensor,
> {
    match o {
        Operand::Input(p) => ins[p as int],
        Operand::Body(c) => seq![vs[c as int]],
        Operand::Carry { .. } => Seq::empty(),
        Operand::Extended { .. } => ex(o),
    }
}

/// What operator `b` takes in, where `ex` says what the operands that go on stand for.
pub open spec fn args_with(
    k: KernelContract,
    ins: Seq<Seq<Tensor>>,
    vs: Seq<Tensor>,
    b: int,
    ex: Others,
) -> Seq<Seq<Tensor>> {
    k.body[b].args.map_values(|o: Operand| given(ins, vs, o, ex))
}

/// What operator `b` takes in, of whose operands none goes on.
pub open spec fn args_of(k: KernelContract, ins: Seq<Seq<Tensor>>, vs: Seq<Tensor>, b: int) -> Seq<
    Seq<Tensor>,
> {
    args_with(k, ins, vs, b, no_others())
}

/// Some operand of operator `b` goes on.
pub open spec fn has_others(k: KernelContract, b: int) -> bool {
    exists|a: int| 0 <= a < k.body[b].args.len() && goes_on(#[trigger] k.body[b].args[a])
}

/// Two operands go on from ports with as many members, by the same count.
pub open spec fn go_on_alike(x: Operand, y: Operand, seen: Seq<PortSeen>) -> bool {
    match (x, y) {
        (
            Operand::Extended { init: p, count: n, .. },
            Operand::Extended { init: q, count: m, .. },
        ) => n == m && p < seen.len() && q < seen.len() && seen[p as int].like
            == seen[q as int].like && seen[p as int].like < seen.len(),
        _ => false,
    }
}

/// **All that is known of the operands of `b` that go on**: each has one tensor or more, of the
/// length that the operator's value has which it goes on with; and two that go on alike have as
/// many. Nothing is said of their numbers.
pub open spec fn others_right(
    k: KernelContract,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    b: int,
    ex: Others,
) -> bool {
    &&& forall|a: int|
        0 <= a < k.body[b].args.len() ==> (#[trigger] k.body[b].args[a] matches Operand::Extended {
            body,
            ..
        } ==> {
            let t = ex(k.body[b].args[a]);
            &&& t.len() >= 1
            &&& forall|j: int| 0 <= j < t.len() ==> (#[trigger] t[j]).len() == xs[body as int].len
        })
    &&& forall|a: int, c: int|
        0 <= a < k.body[b].args.len() && 0 <= c < k.body[b].args.len() && go_on_alike(
            #[trigger] k.body[b].args[a],
            #[trigger] k.body[b].args[c],
            seen,
        ) ==> ex(k.body[b].args[a]).len() == ex(k.body[b].args[c]).len()
}

/// `n` zeros.
pub open spec fn zeros(n: nat) -> Tensor {
    Seq::new(n, |e: int| 0real)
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
    ex: Others,
) -> bool {
    &&& (sem.policy.rel)(k.body[b].op, args_with(k, ins, vs, b, ex), t)
    &&& t.len() == x.len && known(x.numbers, ins, t)
}

/// **Over all inputs and earlier values that are known so, operator `b` has a value that is what
/// `x` says.** Where an operand goes on, that value is zeros: so it hangs on no other item's
/// numbers, and no value has to be made before another one's.
#[verifier::opaque]
pub open spec fn step_gives(
    sem: Sem,
    k: KernelContract,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    b: int,
    x: OpSeen,
) -> bool {
    &&& has_others(k, b) ==> x.numbers is Zeros
    &&& forall|ins: Seq<Seq<Tensor>>, vs: Seq<Tensor>, ex: Others|
        as_seen(ins, seen) && #[trigger] values_known(ins, vs, xs, b) && #[trigger] others_right(
            k,
            seen,
            xs,
            b,
            ex,
        ) ==> exists|t: Tensor| #[trigger] step_right(sem, k, ins, vs, b, x, t, ex)
}

/// Where no operand goes on, nothing is asked of what such ones stand for.
pub proof fn lemma_no_others(k: KernelContract, seen: Seq<PortSeen>, xs: Seq<OpSeen>, b: int)
    requires
        !has_others(k, b),
    ensures
        others_right(k, seen, xs, b, no_others()),
{
    assert forall|a: int| 0 <= a < k.body[b].args.len() implies !goes_on(
        #[trigger] k.body[b].args[a],
    ) by {}
}

/// `vs` are values of the first `n` operators over the inputs `ins`, each what `xs` says, and
/// accepted where no operand goes on.
pub open spec fn values_there(
    sem: Sem,
    k: KernelContract,
    ins: Seq<Seq<Tensor>>,
    xs: Seq<OpSeen>,
    n: nat,
    vs: Seq<Tensor>,
) -> bool {
    &&& vs.len() == n && values_known(ins, vs, xs, n as int)
    &&& forall|b: int|
        0 <= b < n && !has_others(k, b) ==> step_right(
            sem,
            k,
            ins,
            vs,
            b,
            xs[b],
            #[trigger] vs[b],
            no_others(),
        )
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
        assert(body_operand(k, k.body[b].args[a], b)) by {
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
    if has_others(k, b) {
        let ws = vs.push(zeros(xs[b].len as nat));
        assert(xs[b].numbers is Zeros) by {
            reveal(step_gives);
        }
        assert forall|c: int| 0 <= c < n && !has_others(k, c) implies step_right(
            sem,
            k,
            ins,
            ws,
            c,
            xs[c],
            #[trigger] ws[c],
            no_others(),
        ) by {
            assert(ws[c] == vs[c]);
            lemma_args_same(k, ins, vs, ws, c);
        }
        assert forall|c: int| 0 <= c < n implies (#[trigger] ws[c]).len() == xs[c].len && known(
            xs[c].numbers,
            ins,
            ws[c],
        ) by {
            if c < b {
                assert(ws[c] == vs[c]);
            }
        }
        return ws;
    }
    lemma_no_others(k, seen, xs, b);
    assert(exists|t: Tensor| #[trigger] step_right(sem, k, ins, vs, b, xs[b], t, no_others())) by {
        reveal(step_gives);
    }
    let t = choose|t: Tensor| #[trigger] step_right(sem, k, ins, vs, b, xs[b], t, no_others());
    let ws = vs.push(t);
    assert forall|c: int| 0 <= c < n && !has_others(k, c) implies step_right(
        sem,
        k,
        ins,
        ws,
        c,
        xs[c],
        #[trigger] ws[c],
        no_others(),
    ) by {
        lemma_args_same(k, ins, vs, ws, c);
        if c < b {
            assert(ws[c] == vs[c]);
        }
    }
    assert forall|c: int| 0 <= c < n implies (#[trigger] ws[c]).len() == xs[c].len && known(
        xs[c].numbers,
        ins,
        ws[c],
    ) by {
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

// ---------------------------------------------------------------- Operands that go on
/// What the walk knows of the operands that go on: such a port has members of the length of the
/// values that come after them; and ports with as many members have one pin.
#[verifier::opaque]
pub open spec fn others_fit(k: KernelContract, seen: Seq<PortSeen>, xs: Seq<OpSeen>) -> bool {
    &&& forall|b: int, a: int|
        0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() ==> (
        #[trigger] k.body[b].args[a] matches Operand::Extended { init, body, .. } ==> init
            < seen.len() && body < xs.len() && seen[init as int].len == xs[body as int].len)
    &&& forall|p: int|
        0 <= p < seen.len() && (#[trigger] seen[p]).like < seen.len()
            ==> k.inputs[seen[p].like as int].pin == k.inputs[p].pin
}

/// **How many tensors an operand has that goes on is a number for each item, and one at least.**
#[verifier::opaque]
pub open spec fn others_counted(k: KernelContract, args: Args, g: Mem) -> bool {
    forall|i: int, b: int, a: int|
        0 <= i < item_count(g, args, k) && 0 <= b < k.body.len() && 0 <= a < k.body[b].args.len()
            && goes_on(k.body[b].args[a]) ==> (#[trigger] others_count(
            k,
            args,
            g,
            i,
            k.body[b].args[a],
        ) matches Some(n) && n >= 1)
}

/// The values of all items have their operators' lengths, also those of an item whose inputs are no
/// numbers, and those at a number that no item has.
#[verifier::opaque]
pub open spec fn long_enough(vals: IMap<(int, int), Tensor>, xs: Seq<OpSeen>) -> bool {
    forall|i: int, b: int|
        0 <= b < xs.len() ==> #[trigger] vals.contains_key((i, b)) && vals[(i, b)].len()
            == xs[b].len
}

/// The tensors of an operand that goes on, by its count `n`: the port's members, then the values of
/// its body node.
proof fn lemma_vals_on(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    (init, body, count): (nat, nat, Affine),
    n: int,
)
    requires
        carry_eval(entry(ev), ev.args, k, init, count, i) == Some(n),
    ensures
        ({
            let o = Operand::Extended { init, body, count, own: up_to_reader() };
            let (t, had) = (extended_vals(k, ev, ins, i, o), ins[init as int]);
            &&& t.len() == if n > had.len() {
                n
            } else {
                had.len() as int
            }
            &&& forall|j: int|
                0 <= j < t.len() ==> #[trigger] t[j] == if j < had.len() {
                    had[j]
                } else {
                    ev.body_values[(i + 1 - n + j, body as int)]
                }
        }),
{
    reveal(extended_vals);
    lemma_last_is_reader(k, ev.args, entry(ev), (init, count), i);
    let o = Operand::Extended { init, body, count, own: up_to_reader() };
    let (t, had) = (extended_vals(k, ev, ins, i, o), ins[init as int]);
    assert forall|j: int| had.len() <= j < t.len() implies #[trigger] t[j] == ev.body_values[(
        i + 1 - n + j,
        body as int,
    )] by {
        lemma_one_apart(i, up_to_reader().every, n, had.len() + (j - had.len()));
    }
}

/// What the operands of `b` that go on stand for in the written-down unit is as the walk knows it.
proof fn lemma_others_right(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    i: int,
    b: int,
)
    requires
        formed(k) && as_seen(ins, seen) && seen.len() == k.inputs.len() && xs.len() == k.body.len(),
        others_fit(k, seen, xs) && others_counted(k, ev.args, entry(ev)),
        long_enough(ev.body_values, xs),
        0 <= i < item_count(entry(ev), ev.args, k) && 0 <= b < k.body.len(),
    ensures
        others_right(k, seen, xs, b, |o: Operand| operand_vals(k, ev, ins, i, o)),
{
    reveal(others_fit);
    reveal(others_counted);
    let ex = |o: Operand| operand_vals(k, ev, ins, i, o);
    let os = k.body[b].args;
    assert forall|a: int| 0 <= a < os.len() implies (#[trigger] os[a] matches Operand::Extended {
        body,
        ..
    } ==> {
        let t = ex(os[a]);
        &&& t.len() >= 1
        &&& forall|j: int| 0 <= j < t.len() ==> (#[trigger] t[j]).len() == xs[body as int].len
    }) by {
        if let Operand::Extended { init, body, count, .. } = k.body[b].args[a] {
            assert(body_operand(k, k.body[b].args[a], b)) by {
                reveal(formed);
            }
            let n = carry_eval(entry(ev), ev.args, k, init, count, i);
            assert(others_count(k, ev.args, entry(ev), i, os[a]) == n);
            assert(n matches Some(c) && c >= 1);
            lemma_vals_on(k, ev, ins, i, (init, body, count), n->0);
            let (t, had) = (ex(os[a]), ins[init as int]);
            reveal(long_enough);
            assert forall|j: int| 0 <= j < t.len() implies (#[trigger] t[j]).len()
                == xs[body as int].len by {
                if j < had.len() {
                    assert(t[j] == had[j]);
                } else {
                    let at = i + 1 - n->0 + j;
                    assert(ev.body_values.contains_key((at, body as int)));
                    assert(t[j] == ev.body_values[(at, body as int)]);
                }
            }
        }
    }
    assert forall|a: int, c: int|
        0 <= a < os.len() && 0 <= c < os.len() && go_on_alike(
            #[trigger] os[a],
            #[trigger] os[c],
            seen,
        ) implies ex(os[a]).len() == ex(os[c]).len() by {
        if let (
            Operand::Extended { init: p, body: v, count, .. },
            Operand::Extended { init: q, body: w, count: count2, .. },
        ) = (os[a], os[c]) {
            assert(body_operand(k, os[a], b) && body_operand(k, os[c], b)) by {
                reveal(formed);
            }
            let n = carry_eval(entry(ev), ev.args, k, p, count, i);
            assert(others_count(k, ev.args, entry(ev), i, os[a]) == n && n is Some);
            let r = seen[p as int].like as int;
            assert(seen[p as int].like < seen.len() && seen[q as int].like < seen.len());
            assert(k.inputs[r].pin == k.inputs[p as int].pin && k.inputs[r].pin
                == k.inputs[q as int].pin);
            assert(ins[p as int].len() == ins[r].len() && ins[q as int].len() == ins[r].len());
            assert(carry_eval(entry(ev), ev.args, k, q, count2, i) == n) by {
                reveal(carry_eval);
            }
            lemma_vals_on(k, ev, ins, i, (p, v, count), n->0);
            lemma_vals_on(k, ev, ins, i, (q, w, count2), n->0);
        }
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
    &&& others_fit(k, seen, xs) && others_counted(k, args, g)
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
    &&& long_enough(vals, xs)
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

/// An operator of which an operand goes on accepts its zeros, whatever the other items' numbers.
proof fn lemma_going_on(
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
        0 <= i < item_count(g, args, k) && 0 <= b < k.body.len() && has_others(k, b),
        item_inputs(sem.codecs, g, args, k, i) is Some,
    ensures
        ({
            let ins = item_inputs(sem.codecs, g, args, k, i)->0;
            let ev = unit_from(k.events.len(), event_from(k, args, g, g), args, vals, g);
            &&& (sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, i, b), vals[(i, b)])
        }),
{
    reveal(has_values);
    let ins = item_inputs(sem.codecs, g, args, k, i)->0;
    let ev = unit_from(k.events.len(), event_from(k, args, g, g), args, vals, g);
    let vs = of_item(vals, i, k.body.len());
    assert(as_seen(ins, seen));
    assert(values_there(sem, k, ins, xs, k.body.len(), vs));
    assert(entry(ev) == g) by {
        reveal(formed);
    }
    let ex = |o: Operand| operand_vals(k, ev, ins, i, o);
    lemma_others_right(k, ev, ins, seen, xs, i, b);
    assert(values_known(ins, vs, xs, b));
    assert(step_gives(sem, k, seen, xs, b, xs[b]));
    assert(xs[b].numbers is Zeros && exists|t: Tensor| #[trigger]
        step_right(sem, k, ins, vs, b, xs[b], t, ex)) by {
        reveal(step_gives);
    }
    let t = choose|t: Tensor| #[trigger] step_right(sem, k, ins, vs, b, xs[b], t, ex);
    assert(vs[b] == vals[(i, b)] && vs[b].len() == xs[b].len && known(xs[b].numbers, ins, vs[b]));
    assert(t =~= vals[(i, b)]);
    assert forall|a: int| 0 <= a < k.body[b].args.len() implies #[trigger] body_ins(
        k,
        ev,
        ins,
        i,
        b,
    )[a] == args_with(k, ins, vs, b, ex)[a] by {
        assert(body_operand(k, k.body[b].args[a], b)) by {
            reveal(formed);
        }
        if let Operand::Body(c) = k.body[b].args[a] {
            assert(vals[(i, c as int)] == vs[c as int]);
        }
    }
    assert(body_ins(k, ev, ins, i, b) =~= args_with(k, ins, vs, b, ex));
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
    assert(vs[b].len() == xs[b].len && known(xs[b].numbers, ins, vs[b]));
    if has_others(k, b) {
        lemma_going_on(sem, k, args, g, seen, xs, fs, i, b, vals);
        return;
    }
    assert(step_right(sem, k, ins, vs, b, xs[b], vs[b], no_others()));
    assert forall|a: int| 0 <= a < k.body[b].args.len() implies #[trigger] body_ins(
        k,
        ev,
        ins,
        i,
        b,
    )[a] == args_of(k, ins, vs, b)[a] by {
        assert(body_operand(k, k.body[b].args[a], b) && !goes_on(k.body[b].args[a])) by {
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

/// **The values that are written down**: for an item whose inputs are numbers those that are there
/// (`values_there`), and zeros for the others. Each has its operator's length.
proof fn lemma_written_items(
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
        items_there(sem, k, args, g, xs, vals),
        forall|i: int, b: int|
            0 <= b < k.body.len() && !(0 <= i < item_count(g, args, k) && item_inputs(
                sem.codecs,
                g,
                args,
                k,
                i,
            ) is Some) ==> #[trigger] vals[(i, b)] == zeros(xs[b].len as nat),
{
    reveal(has_values);
    let n = k.body.len();
    let vals = IMap::new(
        |at: (int, int)| true,
        |at: (int, int)|
            {
                let ins = item_inputs(sem.codecs, g, args, k, at.0);
                if 0 <= at.0 < item_count(g, args, k) && 0 <= at.1 < k.body.len() && ins is Some {
                    (choose|vs: Seq<Tensor>| #[trigger]
                        values_there(sem, k, ins->0, xs, k.body.len(), vs))[at.1]
                } else if 0 <= at.1 < k.body.len() {
                    zeros(xs[at.1].len as nat)
                } else {
                    Seq::empty()
                }
            },
    );
    let ins = |i: int| item_inputs(sem.codecs, g, args, k, i)->0;
    assert forall|i: int| 0 <= i < item_count(g, args, k) implies (#[trigger] item_inputs(
        sem.codecs,
        g,
        args,
        k,
        i,
    ) matches Some(x) ==> values_there(sem, k, x, xs, n, of_item(vals, i, n))) by {
        if item_inputs(sem.codecs, g, args, k, i) is Some {
            assert(as_seen(ins(i), seen));
            let there = lemma_built(sem, k, seen, ins(i), xs, n);
            assert(values_there(sem, k, ins(i), xs, n, there));
            let vs = choose|vs: Seq<Tensor>| #[trigger] values_there(sem, k, ins(i), xs, n, vs);
            assert(of_item(vals, i, n) =~= vs);
        }
    }
    assert(long_enough(vals, xs)) by {
        reveal(long_enough);
        assert forall|i: int, b: int| 0 <= b < xs.len() implies #[trigger] vals.contains_key((i, b))
            && vals[(i, b)].len() == xs[b].len by {
            if 0 <= i < item_count(g, args, k) && item_inputs(sem.codecs, g, args, k, i) is Some {
                let vs = of_item(vals, i, n);
                assert(values_there(sem, k, ins(i), xs, n, vs));
                assert(vs[b] == vals[(i, b)]);
            }
        }
    }
    vals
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
    let vals = lemma_written_items(sem, k, args, g, seen, xs, fs);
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
            } else {
                assert(vals[(i, b)] == zeros(xs[b].len as nat));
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
