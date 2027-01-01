//! **A text does not say which kernel it calls**: it has the name and the body of each pinned
//! kernel, and neither the digest nor the role. The same module with other digests beside the same
//! bodies is of the same text (`a_text_does_not_say_the_digest`).
//!
//! So what is believed of a compiled file may not be said of every module that its text is of. Said
//! so, it asks of one run what two kernels give for the same operands; and where they leave two
//! integers at one place, no file that ever ran keeps to it (`no_run_keeps_the_words_of_two`).
//! Said of the one module that the check made, it asks for the kernels that are called.
#[cfg(verus_keep_ghost)]
use crate::calls::{PinnedCall, PinnedKernel};
#[cfg(verus_keep_ghost)]
use crate::ir::{Instruction, Module, Operation, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    believed::*, border::*, lines::*, num::*, ops::*, result, text::*, values, RunStart, RunsOwn,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{fitting::lemma_type_of, module::*, named_text::*};
use crate::meaning::ops::HloIndex;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One text of two modules
/// The two calls are of one name and one body and take and give the same. Their digests and their
/// roles are not compared.
spec fn same_body(a: PinnedCall, b: PinnedCall) -> bool {
    a.name@ == b.name@ && a.text@ == b.text@ && a.inputs == b.inputs && a.outputs == b.outputs
}

/// `n` is `m`, but that each pinned call may have another digest and another role beside the same
/// body.
#[verifier::opaque]
spec fn but_for_digests(m: Module, n: Module) -> bool {
    &&& n.chips == m.chips && n.takes == m.takes && n.gives == m.gives && n.inputs == m.inputs
    &&& n.in_place == m.in_place && n.steps == m.steps && n.outputs == m.outputs
    &&& n.calls@.len() == m.calls@.len() && forall|k: int|
        0 <= k < m.calls@.len() ==> same_body(#[trigger] m.calls@[k], n.calls@[k])
}

/// The lines up to `n` are the same.
proof fn lemma_steps_elsewhere(l: Module, k: Module, n: int)
    requires
        but_for_digests(l, k) && writes(l),
        0 <= n <= l.steps@.len(),
    ensures
        steps_text(l, n) == steps_text(k, n),
    decreases n,
{
    if n > 0 {
        let at = n - 1;
        lemma_steps_elsewhere(l, k, at);
        lemma_step_elsewhere(l, k, at);
    }
}

/// The step's call is one of the module's, and has the same body in the other.
proof fn lemma_call_elsewhere(l: Module, k: Module, at: int)
    requires
        but_for_digests(l, k) && writes(l),
        0 <= at < l.steps@.len(),
    ensures
        step_writes(l, at),
        l.steps@[at].op matches Operation::Call { call } ==> call < l.calls@.len() && same_body(
            l.calls@[call as int],
            k.calls@[call as int],
        ),
{
    assert(step_writes(l, at)) by {
        reveal(writes);
    }
    if let Operation::Call { call } = l.steps@[at].op {
        assert(call < l.calls@.len()) by {
            reveal(step_writes);
        }
        reveal(but_for_digests);
        assert(same_body(l.calls@[call as int], k.calls@[call as int]));
    }
}

/// An operation has the same words in two modules on as many chips whose calls have one body.
proof fn lemma_words_elsewhere(l: Module, k: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        l.chips == k.chips,
        op matches Operation::Call { call } ==> l.calls@[call as int].name@
            == k.calls@[call as int].name@,
    ensures
        operation_text(l, op, xs, to) == operation_text(k, op, xs, to),
{
    reveal(operation_text);
}

/// One line is the same, and it can be written in both.
proof fn lemma_step_elsewhere(l: Module, k: Module, at: int)
    requires
        but_for_digests(l, k) && writes(l),
        0 <= at < l.steps@.len(),
    ensures
        step_text(l, at) == step_text(k, at),
        step_writes(k, at),
{
    lemma_call_elsewhere(l, k, at);
    let s = l.steps@[at];
    assert(k.steps == l.steps && k.inputs == l.inputs && k.chips == l.chips && k.calls@.len()
        == l.calls@.len()) by {
        reveal(but_for_digests);
    }
    let xs = picked(types_made(specs(l.inputs@), l.steps@.take(at)), s.operands@);
    lemma_words_elsewhere(l, k, s.op, xs, specs(s.results@)[0]);
    assert(step_text(l, at) == step_text(k, at)) by {
        reveal(step_text);
    }
    assert(step_writes(k, at)) by {
        reveal(step_writes);
    }
}

/// The kernels' bodies are the same.
proof fn lemma_bodies_elsewhere(l: Module, k: Module, n: int)
    requires
        but_for_digests(l, k) && 0 <= n <= l.calls@.len(),
    ensures
        kernels_text(l, n) == kernels_text(k, n),
    decreases n,
{
    if n > 0 {
        lemma_bodies_elsewhere(l, k, n - 1);
        reveal(but_for_digests);
        assert(same_body(l.calls@[n - 1], k.calls@[n - 1]));
    }
}

/// **The two have one text**, and both can be written.
proof fn lemma_text_elsewhere(l: Module, k: Module)
    requires
        but_for_digests(l, k) && writes(l),
    ensures
        text_of(l) == text_of(k) && writes(k),
{
    lemma_steps_elsewhere(l, k, l.steps@.len() as int);
    lemma_bodies_elsewhere(l, k, l.calls@.len() as int);
    assert(l.steps == k.steps && l.chips == k.chips && l.inputs == k.inputs && l.outputs
        == k.outputs && l.in_place == k.in_place && l.calls@.len() == k.calls@.len()) by {
        reveal(but_for_digests);
    }
    assert(Seq::new(l.inputs@.len(), |i: int| argument_text(l, i)) =~= Seq::new(
        k.inputs@.len(),
        |i: int| argument_text(k, i),
    ));
    assert(l.own_data() == k.own_data()) by {
        reveal(but_for_digests);
    }
    assert(body_text(l) == body_text(k));
    assert(text_of(l) == text_of(k)) by {
        reveal(text_of);
    }
    assert forall|at: int| 0 <= at < k.steps@.len() implies #[trigger] step_writes(k, at) by {
        lemma_step_elsewhere(l, k, at);
    }
    assert forall|c: int, j: int|
        #![trigger k.calls@[c].name@[j]]
        0 <= c < k.calls@.len() && 0 <= j < k.calls@[c].name@.len() implies in_name(
        k.calls@[c].name@[j],
    ) by {
        reveal(but_for_digests);
        reveal(writes);
        assert(same_body(l.calls@[c], k.calls@[c]));
        assert(in_name(l.calls@[c].name@[j]));
    }
    reveal(writes);
}

/// What is known of a value differs, never its type.
proof fn lemma_types_elsewhere(
    w: RunStart,
    inputs: Seq<Ty>,
    (a, b): (Seq<PinnedCall>, Seq<PinnedCall>),
    steps: Seq<Instruction>,
)
    ensures
        values(w, inputs, a, steps).len() == values(w, inputs, b, steps).len(),
        forall|v: int|
            0 <= v < values(w, inputs, a, steps).len() ==> (#[trigger] values(
                w,
                inputs,
                a,
                steps,
            )[v]).ty == values(w, inputs, b, steps)[v].ty,
    decreases steps.len(),
{
    reveal(values);
    if steps.len() > 0 {
        lemma_types_elsewhere(w, inputs, (a, b), steps.drop_last());
        let s = steps.last();
        let (x, y) = (
            values(w, inputs, a, steps.drop_last()),
            values(w, inputs, b, steps.drop_last()),
        );
        assert forall|k: int| 0 <= k < s.results@.len() implies (#[trigger] values(
            w,
            inputs,
            a,
            steps,
        )[x.len() + k]).ty == values(w, inputs, b, steps)[x.len() + k].ty by {
            let xs = Seq::new(s.operands@.len(), |j: int| x[s.operands@[j].0 as int]);
            let ys = Seq::new(s.operands@.len(), |j: int| y[s.operands@[j].0 as int]);
            let to = s.results@[k].spec();
            lemma_type_of(w, s.op, a, xs, (x.len() as int, k), to);
            lemma_type_of(w, s.op, b, ys, (y.len() as int, k), to);
        }
        let (all, other) = (values(w, inputs, a, steps), values(w, inputs, b, steps));
        assert forall|v: int| 0 <= v < all.len() implies (#[trigger] all[v]).ty == other[v].ty by {
            if v < x.len() {
                assert(all[v] == x[v] && other[v] == y[v]);
            } else {
                assert(all[x.len() + (v - x.len())] == all[v]);
            }
        }
    }
}

/// The other one is a finished module as well.
proof fn lemma_right_elsewhere(m: Module, n: Module)
    requires
        but_for_digests(m, n) && m.right(),
    ensures
        n.right(),
{
    reveal(Module::right);
    reveal(but_for_digests);
    assert forall|w: RunStart| #[trigger] n.right_in(w) by {
        assert(m.right_in(w));
        reveal(Module::right_in);
        lemma_types_elsewhere(w, specs(m.inputs@), (m.calls@, n.calls@), m.steps@);
        assert(n.outputs@.map_values(|v: Val| n.m(v)(w).ty) =~= m.outputs@.map_values(
            |v: Val| m.m(v)(w).ty,
        ));
    }
}

/// The types before a step, and how many values there are, do not hang on what the calls are.
proof fn lemma_before_elsewhere(m: Module, n: Module, steps: Seq<Instruction>, s: int)
    requires
        m.inputs == n.inputs,
    ensures
        types_before(m, steps, s) == types_before(n, steps, s),
        values_before(m, steps, s) == values_before(n, steps, s),
{
}

/// The lines of an abbreviation are the same.
proof fn lemma_replaced_elsewhere(
    m: Module,
    n: Module,
    lines: Seq<Instruction>,
    z: LinePlaces,
    s: int,
    own: Seq<Instruction>,
    v: Val,
)
    requires
        m.steps == n.steps && m.inputs == n.inputs && replaced_by(m, lines, z, s, own, v),
    ensures
        replaced_by(n, lines, z, s, own, v),
{
    lemma_before_elsewhere(m, n, lines, z.line[s]);
    lemma_before_elsewhere(m, n, m.steps@, s);
    reveal(replaced_by);
    let (a, from) = (m.steps@[s], z.line[s]);
    let read = read_by_lines(a.op, a.operands@);
    let place = inner_place(placed(read, z.value), values_before(m, lines, from));
    let other = inner_place(placed(read, z.value), values_before(n, lines, from));
    assert(n.steps@[s] == a && place == other);
    assert forall|j: int| 0 <= j < own.len() implies is_own_line(
        #[trigger] lines[from + j],
        own[j],
        other,
    ) by {
        assert(is_own_line(lines[from + j], own[j], place));
    }
    assert(z.value[values_before(n, n.steps@, s)] == other(v.0 as int));
}

/// Which lines a step has does not hang on what the calls are.
proof fn lemma_one_stands_elsewhere(
    m: Module,
    n: Module,
    lines: Seq<Instruction>,
    z: LinePlaces,
    s: int,
)
    requires
        m.steps == n.steps && m.inputs == n.inputs,
        step_stands(m, lines, z, s) && reads_made(m, s),
    ensures
        step_stands(n, lines, z, s) && reads_made(n, s),
{
    lemma_before_elsewhere(m, n, lines, z.line[s]);
    lemma_before_elsewhere(m, n, m.steps@, s);
    assert(reads_made(n, s)) by {
        reveal(reads_made);
    }
    reveal(step_stands);
    let a = m.steps@[s];
    if is_abbreviation(a.op) {
        let (own, v) = choose|own: Seq<Instruction>, v: Val| #[trigger]
            replaced_by(m, lines, z, s, own, v);
        lemma_replaced_elsewhere(m, n, lines, z, s, own, v);
    } else {
        let (first, from) = (values_before(m, m.steps@, s), values_before(m, lines, z.line[s]));
        assert forall|k: int| 0 <= k < a.results@.len() implies z.value[#[trigger] (values_before(
            n,
            n.steps@,
            s,
        ) + k)] == values_before(n, lines, z.line[s]) + k by {
            assert(z.value[values_before(m, m.steps@, s) + k] == from + k);
        }
    }
}

/// One step of those that stand.
proof fn lemma_a_step_stands(m: Module, l: Module, z: LinePlaces, s: int)
    requires
        all_stand(m, l, z) && 0 <= s < m.steps@.len(),
    ensures
        step_stands(m, l.steps@, z, s) && reads_made(m, s),
{
    reveal(all_stand);
    let lines = l.steps@;
    assert(step_stands(m, lines, z, s));
}

/// So all of them stand where they stood.
proof fn lemma_stands_elsewhere(m: Module, l: Module, n: Module, k: Module, z: LinePlaces)
    requires
        m.steps == n.steps && m.inputs == n.inputs && m.outputs == n.outputs,
        l.steps == k.steps && l.outputs == k.outputs,
        all_stand(m, l, z),
    ensures
        all_stand(n, k, z),
{
    let many = m.steps@.len() as int;
    assert forall|s: int| 0 <= s < many implies #[trigger] step_stands(n, k.steps@, z, s)
        && reads_made(n, s) by {
        lemma_a_step_stands(m, l, z, s);
        lemma_one_stands_elsewhere(m, n, l.steps@, z, s);
    }
    lemma_before_elsewhere(m, n, m.steps@, many);
    reveal(all_stand);
    assert(n.steps@.len() == many && k.steps@ == l.steps@ && k.outputs@ == l.outputs@);
    assert(z.value.len() == values_before(n, n.steps@, many));
    assert forall|i: int| 0 <= i < n.inputs@.len() implies #[trigger] z.value[i] == i by {
        assert(n.inputs@.len() == m.inputs@.len());
    }
    assert forall|o: int|
        #![trigger k.outputs@[o]]
        0 <= o < n.outputs@.len() implies n.outputs@[o].0 < z.value.len() && k.outputs@[o].0
        == z.value[n.outputs@[o].0 as int] by {
        assert(l.outputs@[o].0 == z.value[m.outputs@[o].0 as int]);
    }
    // The half that does not name the lines' output, by a term of its own.
    assert forall|o: int| 0 <= o < n.outputs@.len() implies (#[trigger] n.outputs@[o]).0
        < z.value.len() by {
        assert(l.outputs@[o].0 == z.value[m.outputs@[o].0 as int]);
    }
}

/// **A text does not say the digest**: what it is of, it is of under any digests and roles.
proof fn a_text_does_not_say_the_digest(m: Module, n: Module, text: Seq<u8>)
    requires
        is_text_of(m, text) && but_for_digests(m, n),
    ensures
        is_text_of(n, text),
{
    reveal(is_text_of);
    let l = choose|l: Module| #[trigger] is_written_out(m, l) && writes(l) && text == text_of(l);
    let k = Module { calls: n.calls, ..l };
    assert(but_for_digests(l, k)) by {
        reveal(is_written_out);
        reveal(but_for_digests);
    }
    assert(m.steps == n.steps && m.inputs == n.inputs && m.outputs == n.outputs) by {
        reveal(but_for_digests);
    }
    let z = choose|z: LinePlaces| #[trigger] all_stand(m, l, z);
    assert(all_stand(m, l, z)) by {
        reveal(is_written_out);
    }
    lemma_stands_elsewhere(m, l, n, k, z);
    assert(is_written_out(n, k)) by {
        reveal(is_written_out);
        reveal(but_for_digests);
    }
    lemma_text_elsewhere(l, k);
    lemma_right_elsewhere(m, n);
}

// ---------------------------------------------------------------- What was believed of a text
// verus-lint: allow(bytes): a text is bytes, and a file is named by those of its digest
/// **Words that ask too much**: every module that the text is of says what the file gives.
#[verifier::opaque]
spec fn every_module_is_kept(
    text: Seq<u8>,
    rd: ByteReading,
    file: Seq<u8>,
    file_ran: spec_fn(Seq<u8>, Seq<ChipHolds>, Seq<ChipHolds>) -> bool,
) -> bool {
    forall|m: Module| #[trigger]
        is_text_of(m, text) ==> file_keeps_meaning(m.program(), rd, file, file_ran)
}

/// A place in a result: the chip, the output of that chip, and the index.
pub ghost struct AtPlace {
    /// The chip.
    pub c: int,
    /// Which of its outputs.
    pub v: int,
    /// The index in it.
    pub i: HloIndex,
}

/// Whatever a run has of its own, the program gives the integer `a` there for these arguments.
#[verifier::opaque]
spec fn gives_there(
    p: Program,
    rd: ByteReading,
    takes: Seq<ChipHolds>,
    at: AtPlace,
    a: int,
) -> bool {
    &&& 0 <= at.c < p.chips && 0 <= at.v < those_on(given_arrays(p), at.c).len()
    &&& inside(own_type(p.gives[those_on(given_arrays(p), at.c)[at.v]].array).shape, at.i)
    &&& forall|own: RunsOwn|
        (#[trigger] p.outputs[at.v](given_world(p, rd, takes, own)).at)(at.c, at.i) == HloNum::Int(
            a,
        )
}

/// The bytes of one element are those of one integer.
proof fn lemma_one_integer(
    p: Program,
    (rd, w): (ByteReading, RunStart),
    gives: Seq<ChipHolds>,
    at: AtPlace,
    a: int,
)
    requires
        output_kept(p, rd, w, gives, at.c, at.v),
        inside(own_type(p.gives[those_on(given_arrays(p), at.c)[at.v]].array).shape, at.i),
        (p.outputs[at.v](w).at)(at.c, at.i) == HloNum::Int(a),
    ensures
        ({
            let kind = own_type(p.gives[those_on(given_arrays(p), at.c)[at.v]].array);
            element_of(
                rd,
                kind.element,
                bytes_at(gives[at.c].arrays[at.v].bytes, kind.element, flat(kind.shape, at.i)),
            ) == HloNum::Int(a)
        }),
{
    reveal(output_kept);
}

/// **No run keeps the words of two programs** that give two integers at one place.
proof fn no_run_keeps_the_words_of_two(
    (p, q): (Program, Program),
    rd: ByteReading,
    (file, file_ran): (Seq<u8>, spec_fn(Seq<u8>, Seq<ChipHolds>, Seq<ChipHolds>) -> bool),
    (takes, gives): (Seq<ChipHolds>, Seq<ChipHolds>),
    at: AtPlace,
    (a, b): (int, int),
)
    requires
        p.chips == q.chips && p.gives == q.gives && a != b,
        file_keeps_meaning(p, rd, file, file_ran) && file_keeps_meaning(q, rd, file, file_ran),
        gives_there(p, rd, takes, at, a) && gives_there(q, rd, takes, at, b),
    ensures
        !file_ran(file, takes, gives),
{
    if file_ran(file, takes, gives) {
        reveal(file_keeps_meaning);
        reveal(gives_there);
        let x = choose|own: RunsOwn| #[trigger]
            is_own(own) && forall|c: int, v: int|
                0 <= c < p.chips && 0 <= v < those_on(given_arrays(p), c).len()
                    ==> #[trigger] output_kept(p, rd, given_world(p, rd, takes, own), gives, c, v);
        let y = choose|own: RunsOwn| #[trigger]
            is_own(own) && forall|c: int, v: int|
                0 <= c < q.chips && 0 <= v < those_on(given_arrays(q), c).len()
                    ==> #[trigger] output_kept(q, rd, given_world(q, rd, takes, own), gives, c, v);
        assert(given_arrays(p) == given_arrays(q));
        assert(output_kept(p, rd, given_world(p, rd, takes, x), gives, at.c, at.v));
        assert(output_kept(q, rd, given_world(q, rd, takes, y), gives, at.c, at.v));
        lemma_one_integer(p, (rd, given_world(p, rd, takes, x)), gives, at, a);
        lemma_one_integer(q, (rd, given_world(q, rd, takes, y)), gives, at, b);
    }
}

// ---------------------------------------------------------------- Two kernels, exchanged
/// The module begins with a call of its kernel `k` with all its inputs, and output `v` is result
/// `r` of that, of an integer type: a pool that the kernel stored into.
#[verifier::opaque]
spec fn begins_with(m: Module, k: int, (v, r): (int, int)) -> bool {
    let s = m.steps@[0];
    &&& m.steps@.len() > 0 && 0 <= k < m.calls@.len() && k <= usize::MAX && s.op == (
    Operation::Call { call: k as usize })
    &&& s.operands@ == Seq::new(m.inputs@.len(), |j: int| Val(j as u32))
    &&& 0 <= r < s.results@.len() && 0 <= v < m.outputs@.len()
    &&& m.inputs@.len() + r <= u32::MAX && m.outputs@[v] == Val((m.inputs@.len() + r) as u32)
    &&& !crate::ir::float_format(s.results@[r].spec().element)
}

/// The inputs as a run has them.
spec fn all_inputs(m: Module, w: RunStart) -> Seq<HloValue> {
    Seq::new(m.inputs@.len(), |j: int| made(w, m.inputs@[j].spec(), w.inputs[j]))
}

/// What the first steps make stays.
proof fn lemma_first_values(
    w: RunStart,
    inputs: Seq<Ty>,
    calls: Seq<PinnedCall>,
    steps: Seq<Instruction>,
    n: int,
)
    requires
        0 <= n <= steps.len(),
    ensures
        ({
            let (x, y) = (values(w, inputs, calls, steps.take(n)), values(w, inputs, calls, steps));
            x.len() <= y.len() && forall|v: int| 0 <= v < x.len() ==> #[trigger] y[v] == x[v]
        }),
    decreases steps.len() - n,
{
    if n < steps.len() {
        lemma_first_values(w, inputs, calls, steps, n + 1);
        let next = steps.take(n + 1);
        assert(next.drop_last() =~= steps.take(n));
        reveal(values);
    } else {
        assert(steps.take(n) =~= steps);
    }
}

/// So the output is what the kernel gives for the inputs.
proof fn lemma_output_of_a_call(m: Module, k: int, (v, r): (int, int), w: RunStart)
    requires
        begins_with(m, k, (v, r)),
    ensures
        forall|c: int, i: HloIndex|
            #![trigger (m.program().outputs[v](w).at)(c, i)]
            (m.program().outputs[v](w).at)(c, i) == (w.kernels)(
                m.calls@[k].kernel(),
                all_inputs(m, w),
                r,
            )(c, i),
{
    reveal(begins_with);
    let (inputs, s, one) = (specs(m.inputs@), m.steps@[0], m.steps@.take(1));
    lemma_first_values(w, inputs, m.calls@, m.steps@, 1);
    let none = one.drop_last();
    assert(one.last() == s && none =~= Seq::<Instruction>::empty());
    let x = values(w, inputs, m.calls@, none);
    assert(x =~= all_inputs(m, w)) by {
        reveal(values);
    }
    let xs = Seq::new(s.operands@.len(), |j: int| x[s.operands@[j].0 as int]);
    assert(xs =~= all_inputs(m, w));
    let at = m.inputs@.len() + r;
    let all = values(w, inputs, m.calls@, one);
    assert(all.len() == m.inputs@.len() + s.results@.len() && all[at] == result(
        w,
        s.op,
        m.calls@,
        xs,
        (x.len() as int, r),
        s.results@[r].spec(),
    )) by {
        reveal(values);
    }
    assert(m.program().outputs[v](w) == all[at]);
    reveal(result);
}

/// The two kernels give two integers at one place for what the run took.
#[verifier::opaque]
spec fn part_there(
    m: Module,
    rd: ByteReading,
    (one, other): (PinnedKernel, PinnedKernel),
    takes: Seq<ChipHolds>,
    (at, r): (AtPlace, int),
    (a, b): (int, int),
) -> bool {
    a != b && forall|own: RunsOwn|
        {
            let w = #[trigger] given_world(m.program(), rd, takes, own);
            &&& (rd.kernels)(one, all_inputs(m, w), r)(at.c, at.i) == HloNum::Int(a)
            &&& (rd.kernels)(other, all_inputs(m, w), r)(at.c, at.i) == HloNum::Int(b)
        }
}

/// **By those words no file ran that calls either of two kernels** which leave two integers at
/// one place, a row's place in a pool, where the statement of neither says anything: `n` is the
/// module with the two exchanged, and its text is the same.
proof fn no_file_ran_by_the_older_words(
    (m, n): (Module, Module),
    text: Seq<u8>,
    rd: ByteReading,
    (file, file_ran): (Seq<u8>, spec_fn(Seq<u8>, Seq<ChipHolds>, Seq<ChipHolds>) -> bool),
    (takes, gives): (Seq<ChipHolds>, Seq<ChipHolds>),
    (at, r): (AtPlace, int),
    (a, b): (int, int),
)
    requires
        is_text_of(m, text) && but_for_digests(m, n),
        begins_with(m, 0, (at.v, r)),
        0 <= at.c < m.chips && at.v < those_on(given_arrays(m.program()), at.c).len(),
        inside(
            own_type(
                m.program().gives[those_on(given_arrays(m.program()), at.c)[at.v]].array,
            ).shape,
            at.i,
        ),
        part_there(m, rd, (m.calls@[0].kernel(), n.calls@[0].kernel()), takes, (at, r), (a, b)),
        every_module_is_kept(text, rd, file, file_ran),
    ensures
        !file_ran(file, takes, gives),
{
    a_text_does_not_say_the_digest(m, n, text);
    let (p, q) = (m.program(), n.program());
    assert(file_keeps_meaning(p, rd, file, file_ran) && file_keeps_meaning(q, rd, file, file_ran))
        by {
        reveal(every_module_is_kept);
    }
    assert(begins_with(n, 0, (at.v, r)) && p.chips == q.chips && p.takes == q.takes && p.gives
        == q.gives && n.inputs == m.inputs) by {
        reveal(but_for_digests);
        reveal(begins_with);
    }
    reveal(part_there);
    assert(gives_there(p, rd, takes, at, a) && gives_there(q, rd, takes, at, b)) by {
        reveal(gives_there);
        reveal(begins_with);
        assert forall|own: RunsOwn|
            (#[trigger] p.outputs[at.v](given_world(p, rd, takes, own)).at)(at.c, at.i)
                == HloNum::Int(a) by {
            let w = given_world(p, rd, takes, own);
            assert(w.kernels == rd.kernels) by {
                reveal(given_world);
            }
            lemma_output_of_a_call(m, 0, (at.v, r), w);
        }
        assert forall|own: RunsOwn|
            (#[trigger] q.outputs[at.v](given_world(q, rd, takes, own)).at)(at.c, at.i)
                == HloNum::Int(b) by {
            let w = given_world(q, rd, takes, own);
            assert(w == given_world(p, rd, takes, own) && w.kernels == rd.kernels) by {
                reveal(given_world);
            }
            lemma_output_of_a_call(n, 0, (at.v, r), w);
            assert(all_inputs(n, w) == all_inputs(m, w));
        }
    }
    no_run_keeps_the_words_of_two((p, q), rd, (file, file_ran), (takes, gives), at, (a, b));
}

} // verus!
