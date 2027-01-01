//! **A text says one module** (`theorem_one_text_one_module`): two modules that can be written,
//! that call one kernel by one name and have one text, are one program.
//!
//! The head says what goes in and what comes out (`plan/program-head`). Behind it stand the
//! arguments' types, then a line a step, each known once those before it are (`lemma_steps`), then
//! which values are given. The kernels' bodies behind these say nothing more: a kernel is known by
//! its name.
#[cfg(verus_keep_ghost)]
use crate::ir::{Instruction, Module, Operation, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::lines::is_abbreviation;
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::{result, values, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::{
    cut::*, lines::*, lists::*, names::*, numbers::*, operation_names::*, operations::*,
};
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::{lemma_head, lemma_said_the_same, one_array, said_by};
#[cfg(verus_keep_ghost)]
use vstd::utf8::{encode_utf8, encode_utf8_decode_utf8};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The opening
/// Arguments as the opening lists them.
spec fn arguments_of(m: Module) -> TextList {
    TextList { many: m.inputs@.len(), get: |i: int| argument_text(m, i) }
}

/// What stands behind an argument's type.
#[verifier::opaque]
spec fn given_back(m: Module, i: int) -> Seq<char> {
    match first_over(m.in_place@, i as usize, 0) {
        Some(o) => " {tf.aliasing_output = "@ + decimal(o) + " : i32}"@,
        None => ""@,
    }
}

/// A character that an argument may have.
spec fn in_argument(c: char) -> bool {
    c != ',' && c != ')'
}

/// The words around an argument's parts have no others.
proof fn lemma_argument_words()
    ensures
        made_of("%arg"@, |c: char| in_argument(c)) && "%arg"@.len() == 4,
        made_of(": "@, |c: char| in_argument(c)),
        made_of(""@, |c: char| in_argument(c)),
        made_of(" {tf.aliasing_output = "@, |c: char| in_argument(c)),
        made_of(" : i32}"@, |c: char| in_argument(c)),
{
    let q = |c: char| in_argument(c);
    reveal_with_fuel(made_from, 24);
    reveal_strlit("%arg");
    reveal_strlit(": ");
    reveal_strlit(" {tf.aliasing_output = ");
    reveal_strlit(" : i32}");
    reveal_strlit("");
    lemma_made("%arg"@, q);
    lemma_made(": "@, q);
    lemma_made(""@, q);
    lemma_made(" {tf.aliasing_output = "@, q);
    lemma_made(" : i32}"@, q);
}

/// What says that a result is written over an argument.
proof fn lemma_aliased_is(o: nat)
    ensures
        made_of(" {tf.aliasing_output = "@ + decimal(o) + " : i32}"@, |c: char| in_argument(c)),
{
    let q = |c: char| in_argument(c);
    lemma_argument_words();
    lemma_decimal_is(o);
    lemma_made_of_more(decimal(o), |c: char| is_digit(c), q);
    lemma_made_of_both(" {tf.aliasing_output = "@, decimal(o), q);
    lemma_made_of_both(" {tf.aliasing_output = "@ + decimal(o), " : i32}"@, q);
}

/// What stands behind its type has no others.
proof fn lemma_given_back_is(m: Module, i: int)
    ensures
        made_of(given_back(m, i), |c: char| in_argument(c)),
{
    reveal(given_back);
    lemma_argument_words();
    if let Some(o) = first_over(m.in_place@, i as usize, 0) {
        lemma_aliased_is(o);
    }
}

/// An argument's text in its parts.
proof fn lemma_argument_parts(m: Module, i: int)
    ensures
        argument_text(m, i) == "%arg"@ + decimal(i as nat) + ": "@ + type_text(m.inputs@[i].spec())
            + given_back(m, i),
{
    reveal(given_back);
}

/// Such parts have no comma and no parenthesis.
proof fn lemma_argument_made(i: nat, t: Ty, g: Seq<char>)
    requires
        made_of(g, |c: char| in_argument(c)),
    ensures
        ({
            let s = "%arg"@ + (decimal(i) + (": "@ + (type_text(t) + g)));
            s.len() >= 1 && made_of(s, |c: char| in_argument(c))
        }),
{
    let q = |c: char| in_argument(c);
    let (n, u) = (decimal(i), type_text(t));
    lemma_argument_words();
    lemma_decimal_is(i);
    lemma_made_of_more(n, |c: char| is_digit(c), q);
    lemma_type_is(t);
    lemma_made_of_more(u, |c: char| in_word(c), q);
    lemma_made_of_both(u, g, q);
    lemma_made_of_both(": "@, u + g, q);
    lemma_made_of_both(n, ": "@ + (u + g), q);
    lemma_made_of_both("%arg"@, n + (": "@ + (u + g)), q);
}

/// An argument has no comma and no parenthesis.
proof fn lemma_argument_is(m: Module, i: int)
    ensures
        argument_text(m, i) == "%arg"@ + (decimal(i as nat) + (": "@ + (type_text(
            m.inputs@[i].spec(),
        ) + given_back(m, i)))),
        argument_text(m, i).len() >= 1,
        made_of(argument_text(m, i), |c: char| in_argument(c)),
{
    let (n, t, g) = (decimal(i as nat), m.inputs@[i].spec(), given_back(m, i));
    lemma_argument_parts(m, i);
    lemma_right_5("%arg"@, n, ": "@, type_text(t), g);
    lemma_given_back_is(m, i);
    lemma_argument_made(i as nat, t, g);
}

/// What stands behind the names of the results.
spec fn behind_names(m: Module) -> Seq<char> {
    ") : ("@ + (types_text(given_types(m)) + (") -> ()\n}\n"@ + (kernels_text(
        m,
        m.calls@.len() as int,
    ) + "}\n"@)))
}

/// The return's line and all behind it.
spec fn return_text(m: Module) -> Seq<char> {
    "  \"func.return\"("@ + (listed(picked(names_made(m.inputs@.len(), m.steps@), m.outputs@))
        + behind_names(m))
}

/// The types of the results.
spec fn given_types(m: Module) -> Seq<Ty> {
    picked(types_made(specs(m.inputs@), m.steps@), m.outputs@)
}

/// What stands behind them.
spec fn behind_types(m: Module) -> Seq<char> {
    ") {\n"@ + steps_from(m, 0, return_text(m))
}

/// What stands behind the arguments.
spec fn behind_arguments(m: Module) -> Seq<char> {
    ") -> ("@ + (types_text(given_types(m)) + behind_types(m))
}

/// The body behind the number of chips.
spec fn main_text(m: Module) -> Seq<char> {
    " : i32} {\nfunc.func public @main("@ + (arguments_of(m).text() + behind_arguments(m))
}

/// The body, cut so.
proof fn lemma_body(m: Module)
    ensures
        body_text(m)
            == "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = "@ + (
        decimal(m.chips as nat) + main_text(m)),
{
    reveal(names_made);
    let r = return_text(m);
    let types = types_text(given_types(m));
    lemma_steps_from(m, 0, r);
    lemma_nothing_first(steps_from(m, 0, r));
    let z = arguments_of(m);
    assert(Seq::new(z.many, z.get) =~= Seq::new(m.inputs@.len(), |i: int| argument_text(m, i)));
    let gives = listed(picked(names_made(m.inputs@.len(), m.steps@), m.outputs@));
    let back = ") {\n"@ + (steps_text(m, m.steps@.len() as int) + ("  \"func.return\"("@ + (gives
        + (") : ("@ + (types + (") -> ()\n}\n"@ + (kernels_text(m, m.calls@.len() as int)
        + "}\n"@)))))));
    lemma_right_7(
        "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = "@,
        decimal(m.chips as nat),
        " : i32} {\nfunc.func public @main("@,
        arguments_of(m).text(),
        ") -> ("@,
        types,
        back,
    );
    let front = "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = "@
        + decimal(m.chips as nat) + " : i32} {\nfunc.func public @main("@ + arguments_of(m).text()
        + ") -> ("@ + types;
    let back = types + (") -> ()\n}\n"@ + (kernels_text(m, m.calls@.len() as int) + "}\n"@));
    lemma_right_7(
        front,
        ") {\n"@,
        steps_text(m, m.steps@.len() as int),
        "  \"func.return\"("@,
        gives,
        ") : ("@,
        back,
    );
    let front = front + ") {\n"@ + steps_text(m, m.steps@.len() as int) + "  \"func.return\"("@
        + gives + ") : ("@;
    lemma_right_5(front, types, ") -> ()\n}\n"@, kernels_text(m, m.calls@.len() as int), "}\n"@);
}

/// The first signs of what stands behind the parts of the opening.
proof fn lemma_opening_signs()
    ensures
        " : i32} {\nfunc.func public @main("@.len() > 0 && " : i32} {\nfunc.func public @main("@[0]
            == ' ',
        ") -> ("@.len() > 0 && ") -> ("@[0] == ')',
        ") {\n"@.len() > 0 && ") {\n"@[0] == ')',
        ") : ("@.len() > 0 && ") : ("@[0] == ')',
{
    reveal_strlit(" : i32} {\nfunc.func public @main(");
    reveal_strlit(") -> (");
    reveal_strlit(") {\n");
    reveal_strlit(") : (");
}

/// Types up to a parenthesis.
proof fn lemma_types_up_to(a: Seq<Ty>, x: Seq<char>, b: Seq<Ty>, y: Seq<char>)
    requires
        types_text(a) + x == types_text(b) + y,
        x.len() > 0 && x[0] == ')' && y.len() > 0 && y[0] == ')',
    ensures
        a == b,
        x == y,
{
    lemma_type_list(a);
    lemma_type_list(b);
    lemma_listed_is(type_list(a));
    lemma_listed_is(type_list(b));
    lemma_until(types_text(a), x, types_text(b), y, |c: char| in_word(c) || c == ',' || c == ' ');
    lemma_types(a, b);
}

/// The chips, and the rest of the opening.
proof fn lemma_same_chips(m: Module, m2: Module)
    requires
        body_text(m) == body_text(m2),
    ensures
        m.chips == m2.chips,
        arguments_of(m).text() + behind_arguments(m) == arguments_of(m2).text() + behind_arguments(
            m2,
        ),
{
    let l = "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = "@;
    let p = " : i32} {\nfunc.func public @main("@;
    let (x, y) = (
        arguments_of(m).text() + behind_arguments(m),
        arguments_of(m2).text() + behind_arguments(m2),
    );
    lemma_body(m);
    lemma_body(m2);
    lemma_opening_signs();
    lemma_first(p, x);
    lemma_first(p, y);
    lemma_behind(
        l,
        decimal(m.chips as nat) + main_text(m),
        decimal(m2.chips as nat) + main_text(m2),
    );
    lemma_decimal_then(m.chips as nat, main_text(m), m2.chips as nat, main_text(m2));
    lemma_behind(p, x, y);
}

/// **The opening says the chips and the arguments' types.**
proof fn lemma_opening(m: Module, m2: Module)
    requires
        body_text(m) == body_text(m2),
    ensures
        m.chips == m2.chips,
        specs(m.inputs@) == specs(m2.inputs@),
        steps_from(m, 0, return_text(m)) == steps_from(m2, 0, return_text(m2)),
{
    let (a, b) = (arguments_of(m), arguments_of(m2));
    let (x, y) = (behind_arguments(m), behind_arguments(m2));
    let (t, u) = (given_types(m), given_types(m2));
    lemma_same_chips(m, m2);
    lemma_opening_signs();
    lemma_first(") -> ("@, types_text(t) + behind_types(m));
    lemma_first(") -> ("@, types_text(u) + behind_types(m2));
    lemma_arguments(m);
    lemma_arguments(m2);
    lemma_until(a.text(), x, b.text(), y, |c: char| c != ')');
    lemma_listed(a, b);
    lemma_same_arguments(m, m2);
    lemma_behind(") -> ("@, types_text(t) + behind_types(m), types_text(u) + behind_types(m2));
    let (r, q) = (steps_from(m, 0, return_text(m)), steps_from(m2, 0, return_text(m2)));
    lemma_first(") {\n"@, r);
    lemma_first(") {\n"@, q);
    lemma_types_up_to(t, behind_types(m), u, behind_types(m2));
    lemma_behind(") {\n"@, r, q);
}

/// The arguments are items of a list, without a parenthesis.
proof fn lemma_arguments(m: Module)
    ensures
        all_items(arguments_of(m)),
        made_of(arguments_of(m).text(), |c: char| c != ')'),
{
    let a = arguments_of(m);
    let (p, q, r) = (|c: char| in_argument(c), |c: char| c != ',', |c: char| c != ')');
    assert forall|i: int| 0 <= i < a.many implies (#[trigger] (a.get)(i)).len() >= 1 && made_of(
        (a.get)(i),
        q,
    ) && made_of((a.get)(i), r) by {
        lemma_argument_is(m, i);
        lemma_made_of_more((a.get)(i), p, q);
        lemma_made_of_more((a.get)(i), p, r);
    }
    assert(all_items(a)) by {
        reveal(all_items);
    }
    assert(all_made_of(a, r)) by {
        reveal(all_made_of);
    }
    lemma_listed_of(a, r);
}

/// The same arguments, the same types.
proof fn lemma_same_arguments(m: Module, m2: Module)
    requires
        one_list(arguments_of(m), arguments_of(m2)),
    ensures
        specs(m.inputs@) == specs(m2.inputs@),
{
    let (a, b) = (arguments_of(m), arguments_of(m2));
    let (s, t) = (specs(m.inputs@), specs(m2.inputs@));
    reveal(one_list);
    assert(a.many == s.len() && b.many == t.len());
    assert forall|i: int| 0 <= i < s.len() implies s[i] == t[i] by {
        assert((a.get)(i) == (b.get)(i));
        lemma_argument_is(m, i);
        lemma_argument_is(m2, i);
        let n = decimal(i as nat);
        let (x, y) = (type_text(s[i]) + given_back(m, i), type_text(t[i]) + given_back(m2, i));
        lemma_behind("%arg"@, n + (": "@ + x), n + (": "@ + y));
        lemma_behind(n, ": "@ + x, ": "@ + y);
        lemma_behind(": "@, x, y);
        lemma_type(s[i], given_back(m, i), t[i], given_back(m2, i));
    }
    assert(s =~= t);
}

// ---------------------------------------------------------------- The steps
/// The first `n` steps of both are the same.
#[verifier::opaque]
spec fn same_steps(m: Module, m2: Module, n: int) -> bool {
    forall|j: int| 0 <= j < n ==> #[trigger] same_step(m, m2, j)
}

/// Then they give the same types.
proof fn lemma_same_results(m: Module, m2: Module, n: int)
    requires
        same_steps(m, m2, n),
        0 <= n <= m.steps@.len() && n <= m2.steps@.len(),
    ensures
        same_results(m.steps@.take(n), m2.steps@.take(n)),
{
    reveal(same_steps);
    reveal(same_results);
    let (a, b) = (m.steps@.take(n), m2.steps@.take(n));
    assert forall|t: int| 0 <= t < a.len() implies specs((#[trigger] a[t]).results@) == specs(
        (#[trigger] b[t]).results@,
    ) by {
        assert(same_step(m, m2, t));
    }
}

/// What both modules have when their steps are read.
spec fn both(m: Module, m2: Module) -> bool {
    writes(m) && writes(m2) && one_kernel_a_name(m, m2) && m.chips == m2.chips && specs(m.inputs@)
        == specs(m2.inputs@)
}

/// What reading the next step needs, once those before it are the same.
proof fn lemma_known(m: Module, m2: Module, at: int)
    requires
        both(m, m2),
        0 <= at < m.steps@.len() && at < m2.steps@.len(),
        same_steps(m, m2, at),
    ensures
        known_before(m, m2, at),
{
    let (a, b) = (m.steps@.take(at), m2.steps@.take(at));
    assert(m.inputs@.len() == specs(m.inputs@).len() && m2.inputs@.len() == specs(
        m2.inputs@,
    ).len());
    lemma_same_results(m, m2, at);
    lemma_same_made(specs(m.inputs@), a, b);
    reveal(known_before);
}

/// **Step for step the same**, from the front, and as many.
proof fn lemma_steps(m: Module, m2: Module, at: int, x: Seq<char>, y: Seq<char>)
    requires
        both(m, m2),
        0 <= at <= m.steps@.len() && at <= m2.steps@.len(),
        same_steps(m, m2, at),
        steps_from(m, at, x) == steps_from(m2, at, y),
        x.len() > 2 && x[2] == '"' && y.len() > 2 && y[2] == '"',
    ensures
        m.steps@.len() == m2.steps@.len(),
        same_steps(m, m2, m.steps@.len() as int),
        x == y,
    decreases m.steps@.len() - at,
{
    let (n, k) = (m.steps@.len(), m2.steps@.len());
    if at < n && at < k {
        let (u, v) = (steps_from(m, at + 1, x), steps_from(m2, at + 1, y));
        lemma_known(m, m2, at);
        lemma_step(m, m2, at, u, v);
        assert(same_steps(m, m2, at + 1)) by {
            reveal(same_steps);
        }
        lemma_steps(m, m2, at + 1, x, y);
    } else if at < n {
        lemma_step_first(m, at, steps_from(m, at + 1, x));
    } else if at < k {
        lemma_step_first(m2, at, steps_from(m2, at + 1, y));
    }
}

/// **The return says which values are given.**
proof fn lemma_return(m: Module, m2: Module)
    requires
        both(m, m2),
        m.steps@.len() == m2.steps@.len(),
        same_steps(m, m2, m.steps@.len() as int),
        return_text(m) == return_text(m2),
    ensures
        m.outputs@ == m2.outputs@,
{
    reveal(names_made);
    let n = m.steps@.len() as int;
    assert(m.steps@.take(n) =~= m.steps@ && m2.steps@.take(n) =~= m2.steps@);
    assert(m.inputs@.len() == specs(m.inputs@).len() && m2.inputs@.len() == specs(
        m2.inputs@,
    ).len());
    lemma_same_results(m, m2, n);
    lemma_same_made(specs(m.inputs@), m.steps@, m2.steps@);
    let k = m.inputs@.len();
    let many = names_made(k, m.steps@).len();
    assert(many == names_made(k, m2.steps@).len());
    let (a, b) = (name_list(k, m.steps@, m.outputs@), name_list(k, m2.steps@, m2.outputs@));
    assert(all_there(m.outputs@, many) && all_there(m2.outputs@, many)) by {
        reveal(writes);
        reveal(all_there);
    }
    let (x, y) = (behind_names(m), behind_names(m2));
    lemma_picked_words(k, m.steps@, m.outputs@);
    lemma_picked_words(k, m2.steps@, m2.outputs@);
    lemma_behind("  \"func.return\"("@, a.text() + x, b.text() + y);
    lemma_listed_is(a);
    lemma_listed_is(b);
    lemma_opening_signs();
    assert(x.len() > 0 && x[0] == ')' && y.len() > 0 && y[0] == ')');
    lemma_until(a.text(), x, b.text(), y, |c: char| in_word(c) || c == ',' || c == ' ');
    lemma_words_are_items(a);
    lemma_words_are_items(b);
    lemma_listed(a, b);
    assert(one_list(name_list(k, m.steps@, m.outputs@), name_list(k, m.steps@, m2.outputs@))) by {
        reveal(one_list);
        let c = name_list(k, m.steps@, m2.outputs@);
        assert forall|j: int| 0 <= j < a.many implies #[trigger] (a.get)(j) == (c.get)(j) by {
            assert((a.get)(j) == (b.get)(j));
        }
    }
    lemma_picked(k, m.steps@, m.outputs@, m2.outputs@);
}

// ---------------------------------------------------------------- The meaning
/// An operation that calls no kernel means the same in every module.
proof fn lemma_result_here(
    (m, m2): (Module, Module),
    op: Operation,
    w: RunStart,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        !(op is Call),
    ensures
        result(w, op, m.calls@, xs, at, to) == result(w, op, m2.calls@, xs, at, to),
{
    reveal(result);
}

/// One operation means one thing.
proof fn lemma_result(
    (m, m2): (Module, Module),
    (a, b): (Operation, Operation),
    w: RunStart,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        same_operation(m, a, m2, b, to),
        a is Reduce ==> a->fold == b->fold,
        !is_abbreviation(a),
    ensures
        result(w, a, m.calls@, xs, at, to) == result(w, b, m2.calls@, xs, at, to),
{
    reveal(same_operation);
    reveal(kind);
    match (a, b) {
        (Operation::Constant(n), Operation::Constant(k)) => {
            reveal(result);
            assert(constant(w, n, to).at =~= constant(w, k, to).at);
        },
        (Operation::Transpose { .. }, Operation::Transpose { .. })
        | (Operation::BroadcastInDim { .. }, Operation::BroadcastInDim { .. })
        | (Operation::Slice { .. }, Operation::Slice { .. })
        | (Operation::DotGeneral { .. }, Operation::DotGeneral { .. })
        | (Operation::Reduce { .. }, Operation::Reduce { .. })
        | (Operation::Call { .. }, Operation::Call { .. }) => {
            reveal(result);
        },
        _ => {
            assert(a == b);
            lemma_result_here((m, m2), a, w, xs, at, to);
        },
    }
}

/// **The same steps, the same values**, in every run.
proof fn lemma_same_values(m: Module, m2: Module, w: RunStart, n: int)
    requires
        both(m, m2),
        0 <= n <= m.steps@.len() && n <= m2.steps@.len(),
        same_steps(m, m2, n),
    ensures
        values(w, specs(m.inputs@), m.calls@, m.steps@.take(n)) == values(
            w,
            specs(m2.inputs@),
            m2.calls@,
            m2.steps@.take(n),
        ),
    decreases n,
{
    reveal(values);
    let (i, a, b) = (specs(m.inputs@), m.steps@.take(n), m2.steps@.take(n));
    if n > 0 {
        assert(same_steps(m, m2, n - 1) && same_step(m, m2, n - 1)) by {
            reveal(same_steps);
        }
        lemma_same_values(m, m2, w, n - 1);
        assert(a.drop_last() =~= m.steps@.take(n - 1) && b.drop_last() =~= m2.steps@.take(n - 1));
        let (s, t) = (m.steps@[n - 1], m2.steps@[n - 1]);
        assert(a.last() == s && b.last() == t);
        let before = values(w, i, m.calls@, a.drop_last());
        let of = |v: Seq<Val>| Seq::new(v.len(), |j: int| before[v[j].0 as int]);
        assert(specs(s.results@).len() == s.results@.len() && specs(t.results@).len()
            == t.results@.len());
        lemma_step_writes(m, n - 1);
        assert(step_writes(m, n - 1)) by {
            reveal(writes);
        }
        reveal(step_writes);
        let at = before.len() as int;
        assert forall|k: int| 0 <= k < s.results@.len() implies result(
            w,
            s.op,
            m.calls@,
            of(s.operands@),
            (at, k),
            #[trigger] s.results@[k].spec(),
        ) == result(w, t.op, m2.calls@, of(t.operands@), (at, k), t.results@[k].spec()) by {
            let to = specs(s.results@)[k];
            assert(to == s.results@[k].spec() && specs(t.results@)[k] == t.results@[k].spec());
            assert(s.op is Constant ==> k == 0);
            assert(same_operation(m, s.op, m2, t.op, to)) by {
                reveal(same_operation);
            }
            lemma_result((m, m2), (s.op, t.op), w, of(s.operands@), (at, k), to);
        }
        assert(values(w, i, m.calls@, a) =~= values(w, i, m2.calls@, b));
    } else {
        assert(a =~= Seq::<Instruction>::empty() && b =~= Seq::<Instruction>::empty());
    }
}

/// **What the head says is the same**: the arrays that go in and come out.
proof fn lemma_same_border(m: Module, m2: Module)
    requires
        said_by(m.own_data()) == said_by(m2.own_data()),
    ensures
        m.program().takes == m2.program().takes,
        m.program().gives == m2.program().gives,
{
    let (a, b) = (m.own_data(), m2.own_data());
    let (p, q) = (m.program(), m2.program());
    lemma_said_the_same(a, b);
    assert forall|t: int| 0 <= t < p.takes.len() implies p.takes[t] == q.takes[t] by {
        assert(one_array(a.takes@[t].array, b.takes@[t].array));
        assert(p.takes[t] == taken_of(a.takes@[t]) && q.takes[t] == taken_of(b.takes@[t]));
    }
    assert(p.takes =~= q.takes);
    assert forall|g: int| 0 <= g < p.gives.len() implies p.gives[g] == q.gives[g] by {
        assert(one_array(a.gives@[g].array, b.gives@[g].array));
        assert(p.gives[g] == given_of(a.gives@[g]) && q.gives[g] == given_of(b.gives@[g]));
    }
    assert(p.gives =~= q.gives);
}

/// One text is one head and one body.
proof fn lemma_halves(m: Module, m2: Module)
    requires
        text_of(m) == text_of(m2),
    ensures
        said_by(m.own_data()) == said_by(m2.own_data()),
        body_text(m) == body_text(m2),
{
    let (s, t) = (body_text(m), body_text(m2));
    reveal(text_of);
    lemma_head(said_by(m.own_data()), encode_utf8(s), said_by(m2.own_data()), encode_utf8(t));
    encode_utf8_decode_utf8(s);
    encode_utf8_decode_utf8(t);
}

/// One body is the same steps, and the same values given.
proof fn lemma_same_module(m: Module, m2: Module)
    requires
        writes(m) && writes(m2) && one_kernel_a_name(m, m2),
        body_text(m) == body_text(m2),
    ensures
        both(m, m2),
        m.steps@.len() == m2.steps@.len(),
        same_steps(m, m2, m.steps@.len() as int),
        m.outputs@ == m2.outputs@,
{
    lemma_opening(m, m2);
    assert(same_steps(m, m2, 0)) by {
        reveal(same_steps);
    }
    lemma_return_first(m);
    lemma_return_first(m2);
    lemma_steps(m, m2, 0, return_text(m), return_text(m2));
    lemma_return(m, m2);
}

/// The return's third character.
proof fn lemma_return_first(m: Module)
    ensures
        return_text(m).len() > 2 && return_text(m)[2] == '"',
{
    reveal_strlit("  \"func.return\"(");
}

/// The same steps and the same values given are the same outputs, in every run.
proof fn lemma_same_outputs(m: Module, m2: Module)
    requires
        both(m, m2),
        m.steps@.len() == m2.steps@.len(),
        same_steps(m, m2, m.steps@.len() as int),
        m.outputs@ == m2.outputs@,
    ensures
        ({
            let (p, q) = (m.program(), m2.program());
            &&& p.outputs.len() == q.outputs.len()
            &&& forall|o: int, w: RunStart|
                0 <= o < p.outputs.len() ==> #[trigger] p.outputs[o](w) == q.outputs[o](w)
        }),
{
    let n = m.steps@.len() as int;
    assert(m.steps@.take(n) =~= m.steps@ && m2.steps@.take(n) =~= m2.steps@);
    let (p, q) = (m.program(), m2.program());
    assert forall|o: int, w: RunStart| 0 <= o < p.outputs.len() implies #[trigger] p.outputs[o](w)
        == q.outputs[o](w) by {
        lemma_same_values(m, m2, w, n);
    }
}

/// **A text says one module.** Two modules that can be written, whose kernels have their names from
/// one list and that have one text, are one program: in every run, of exact numbers or of integers
/// alone, each output is the same.
pub proof fn theorem_one_text_one_module(m: Module, m2: Module)
    ensures
        says_one_module(m, m2),
{
    reveal(one_meaning);
    if writes(m) && writes(m2) && one_kernel_a_name(m, m2) && text_of(m) == text_of(m2) {
        lemma_halves(m, m2);
        lemma_same_border(m, m2);
        lemma_same_module(m, m2);
        lemma_same_outputs(m, m2);
    }
}

} // verus!
