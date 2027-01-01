//! **A value's name says which value it is** (`lemma_picked`): `%arg` and its number for an input,
//! `%v` and the number of its step for a result, and behind a `#` which one of several.
#[cfg(verus_keep_ghost)]
use crate::ir::{Instruction, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::{cut::*, lists::*, numbers::*};
use vstd::prelude::*;

verus! {

/// The name that step `t` gives its one result.
spec fn own_name(t: int) -> Seq<char> {
    "%v"@ + decimal(t as nat)
}

/// Result `k` of the `many` of step `t`.
spec fn result_name(t: int, many: nat, k: int) -> Seq<char> {
    if many == 1 {
        own_name(t)
    } else {
        own_name(t) + "#"@ + decimal(k as nat)
    }
}

/// The name of input `i`.
spec fn input_name(i: int) -> Seq<char> {
    "%arg"@ + decimal(i as nat)
}

/// What stands behind the number of the step.
spec fn which_text(many: nat, k: int) -> Seq<char> {
    if many == 1 {
        Seq::empty()
    } else {
        "#"@ + decimal(k as nat)
    }
}

/// The name in front of its step's number and behind it.
proof fn lemma_result_name(t: int, many: nat, k: int)
    ensures
        result_name(t, many, k) == "%v"@ + (decimal(t as nat) + which_text(many, k)),
        stops(which_text(many, k), |c: char| is_digit(c)),
        made_of(result_name(t, many, k), |c: char| in_word(c)),
        result_name(t, many, k).len() >= 3 && result_name(t, many, k)[1] == 'v',
{
    let p = |c: char| in_word(c);
    reveal_strlit("%v");
    reveal_strlit("#");
    lemma_decimal_is(t as nat);
    lemma_decimal_is(k as nat);
    assert(result_name(t, many, k) =~= "%v"@ + (decimal(t as nat) + which_text(many, k)));
    lemma_made_of_more(decimal(t as nat), |c: char| is_digit(c), p);
    lemma_made_of_more(decimal(k as nat), |c: char| is_digit(c), p);
    assert(made_of("%v"@, p) && made_of("#"@, p) && made_of(Seq::<char>::empty(), p)) by {
        reveal(made_of);
    }
    lemma_made_of_both("#"@, decimal(k as nat), p);
    lemma_made_of_both(decimal(t as nat), which_text(many, k), p);
    lemma_made_of_both("%v"@, decimal(t as nat) + which_text(many, k), p);
}

/// Names of results are apart.
proof fn lemma_results_apart(t: int, many: nat, k: int, u: int, more: nat, j: int)
    requires
        t >= 0 && u >= 0 && 0 <= k < many && 0 <= j < more,
        t == u ==> many == more,
        result_name(t, many, k) == result_name(u, more, j),
    ensures
        t == u && k == j,
{
    lemma_result_name(t, many, k);
    lemma_result_name(u, more, j);
    let (x, y) = (which_text(many, k), which_text(more, j));
    lemma_behind("%v"@, decimal(t as nat) + x, decimal(u as nat) + y);
    lemma_decimal_then(t as nat, x, u as nat, y);
    if many != 1 {
        lemma_behind("#"@, decimal(k as nat), decimal(j as nat));
        lemma_decimal(k as nat, j as nat);
    }
}

/// The name of an input.
proof fn lemma_input_name(i: int)
    ensures
        made_of(input_name(i), |c: char| in_word(c)),
        input_name(i).len() >= 5 && input_name(i)[1] == 'a',
{
    let p = |c: char| in_word(c);
    reveal_strlit("%arg");
    lemma_decimal_is(i as nat);
    lemma_made_of_more(decimal(i as nat), |c: char| is_digit(c), p);
    assert(made_of("%arg"@, p)) by {
        reveal(made_of);
    }
    lemma_made_of_both("%arg"@, decimal(i as nat), p);
}

/// Name `v` is that of an input, or of a result of one of the steps.
#[verifier::opaque]
spec fn is_named(inputs: nat, steps: Seq<Instruction>, v: int, by: (int, int)) -> bool {
    let s = names_made(inputs, steps)[v];
    let (t, k) = by;
    if t < 0 {
        0 <= k < inputs && v == k && s == input_name(k)
    } else {
        t < steps.len() && 0 <= k < steps[t].results@.len() && s == result_name(
            t,
            steps[t].results@.len(),
            k,
        ) && v == names_made(inputs, steps.take(t)).len() + k
    }
}

/// Each name is one of these.
proof fn lemma_named(inputs: nat, steps: Seq<Instruction>, v: int) -> (by: (int, int))
    requires
        0 <= v < names_made(inputs, steps).len(),
    ensures
        is_named(inputs, steps, v, by),
    decreases steps.len(),
{
    reveal(names_made);
    reveal(is_named);
    if steps.len() == 0 {
        (-1, v)
    } else {
        let (front, t) = (steps.drop_last(), steps.len() - 1);
        let before = names_made(inputs, front);
        assert(steps.take(t) =~= front);
        if v < before.len() {
            let by = lemma_named(inputs, front, v);
            assert(names_made(inputs, steps)[v] == before[v]);
            if by.0 >= 0 {
                assert(front[by.0] == steps[by.0]);
                assert(front.take(by.0) =~= steps.take(by.0));
            }
            by
        } else {
            (t, v - before.len())
        }
    }
}

/// **Two values have two names.**
proof fn lemma_names_apart(inputs: nat, steps: Seq<Instruction>, v: int, u: int)
    requires
        0 <= v < names_made(inputs, steps).len(),
        0 <= u < names_made(inputs, steps).len(),
        names_made(inputs, steps)[v] == names_made(inputs, steps)[u],
    ensures
        v == u,
{
    reveal(names_made);
    let a = lemma_named(inputs, steps, v);
    let b = lemma_named(inputs, steps, u);
    reveal(is_named);
    if a.0 < 0 && b.0 < 0 {
        lemma_behind("%arg"@, decimal(a.1 as nat), decimal(b.1 as nat));
        lemma_decimal(a.1 as nat, b.1 as nat);
    } else if a.0 < 0 {
        lemma_input_name(a.1);
        lemma_result_name(b.0, steps[b.0].results@.len(), b.1);
    } else if b.0 < 0 {
        lemma_input_name(b.1);
        lemma_result_name(a.0, steps[a.0].results@.len(), a.1);
    } else {
        lemma_results_apart(
            a.0,
            steps[a.0].results@.len(),
            a.1,
            b.0,
            steps[b.0].results@.len(),
            b.1,
        );
    }
}

/// Each value that `of` names is one that there is.
#[verifier::opaque]
pub open spec fn all_there(of: Seq<Val>, many: nat) -> bool {
    forall|j: int| 0 <= j < of.len() ==> (#[trigger] of[j]).0 < many
}

/// The names of the values that `of` names.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn name_list(inputs: nat, steps: Seq<Instruction>, of: Seq<Val>) -> TextList {
    TextList { many: of.len(), get: |j: int| names_made(inputs, steps)[of[j].0 as int] }
}

/// They are words, and these are their characters.
pub proof fn lemma_picked_words(inputs: nat, steps: Seq<Instruction>, of: Seq<Val>)
    requires
        all_there(of, names_made(inputs, steps).len()),
    ensures
        all_words(name_list(inputs, steps, of)),
        name_list(inputs, steps, of).text() == listed(picked(names_made(inputs, steps), of)),
{
    reveal(names_made);
    let names = names_made(inputs, steps);
    let z = name_list(inputs, steps, of);
    assert(picked(names, of) =~= Seq::new(z.many, z.get));
    reveal(all_words);
    reveal(all_there);
    assert forall|j: int| 0 <= j < z.many implies (#[trigger] (z.get)(j)).len() >= 1 && made_of(
        (z.get)(j),
        |c: char| in_word(c),
    ) by {
        let v = of[j].0 as int;
        assert((z.get)(j) == names[v]);
        let by = lemma_named(inputs, steps, v);
        reveal(is_named);
        if by.0 < 0 {
            lemma_input_name(by.1);
        } else {
            lemma_result_name(by.0, steps[by.0].results@.len(), by.1);
        }
    }
}

/// **The same names, the same values.**
pub proof fn lemma_picked(inputs: nat, steps: Seq<Instruction>, a: Seq<Val>, b: Seq<Val>)
    requires
        all_there(a, names_made(inputs, steps).len()) && all_there(
            b,
            names_made(inputs, steps).len(),
        ),
        one_list(name_list(inputs, steps, a), name_list(inputs, steps, b)),
    ensures
        a == b,
{
    reveal(names_made);
    let (x, y) = (name_list(inputs, steps, a), name_list(inputs, steps, b));
    reveal(all_there);
    reveal(one_list);
    assert forall|j: int| 0 <= j < a.len() implies a[j] == b[j] by {
        assert((x.get)(j) == (y.get)(j));
        lemma_names_apart(inputs, steps, a[j].0 as int, b[j].0 as int);
    }
    assert(a =~= b);
}

/// Steps of the same result types give the same types and the same names.
#[verifier::opaque]
pub open spec fn same_results(a: Seq<Instruction>, b: Seq<Instruction>) -> bool {
    a.len() == b.len() && forall|t: int|
        0 <= t < a.len() ==> specs((#[trigger] a[t]).results@) == specs((#[trigger] b[t]).results@)
}

/// They do.
pub proof fn lemma_same_made(inputs: Seq<Ty>, a: Seq<Instruction>, b: Seq<Instruction>)
    requires
        same_results(a, b),
    ensures
        types_made(inputs, a) == types_made(inputs, b),
        names_made(inputs.len(), a) == names_made(inputs.len(), b),
        types_made(inputs, a).len() == names_made(inputs.len(), a).len(),
    decreases a.len(),
{
    reveal(names_made);
    reveal(same_results);
    if a.len() > 0 {
        let (f, g) = (a.drop_last(), b.drop_last());
        assert(same_results(f, g)) by {
            assert forall|t: int| 0 <= t < f.len() implies specs((#[trigger] f[t]).results@)
                == specs((#[trigger] g[t]).results@) by {
                assert(f[t] == a[t] && g[t] == b[t]);
            }
        }
        lemma_same_made(inputs, f, g);
        let t = a.len() - 1;
        assert(specs(a[t].results@) == specs(b[t].results@));
        assert(a.last() == a[t] && b.last() == b[t]);
        assert(specs(a[t].results@).len() == a[t].results@.len());
        assert(specs(b[t].results@).len() == b[t].results@.len());
        assert(names_made(inputs.len(), a) =~= names_made(inputs.len(), b));
    }
}

} // verus!
