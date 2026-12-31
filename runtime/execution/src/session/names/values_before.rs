//! **Which step's auxiliary input each unit of the store of kept values holds when a record
//! starts** (`values_before`), computed from the records before it, as `kept_before` does for the
//! kept outputs. A batch token that stands for part of an auxiliary input reads one unit, and key
//! (`value_group(k)`, `u`) names the step of unit `u` of kind `k`.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

/// What a record leaves in the units: a record that computes values leaves the step of each unit
/// that it writes, and every other record leaves nothing.
// verus-lint: allow(no-new-open-spec): the last arm of `values_before`, which its readers unfold
pub open spec fn values_left(kind: SubmittedAs) -> Map<(nat, nat), StepId> {
    match kind {
        SubmittedAs::Values(bt) => bt.held@,
        _ => Map::empty(),
    }
}

/// **The steps whose values the units hold when record `q` starts**: for each unit, the step of the
/// last record before `q` that wrote it.
// verus-lint: allow(no-new-open-spec): the one map that the names, the units' words and the lineage's own list are compared with
pub open spec fn values_before(kinds: Seq<SubmittedAs>, q: int) -> Map<(nat, nat), StepId>
    decreases q,
{
    if q <= 0 {
        Map::empty()
    } else {
        values_before(kinds, q - 1).union_prefer_right(values_left(kinds[q - 1]))
    }
}

/// `values_before` at `q` depends only on the records before `q`.
pub proof fn lemma_values_same(a: Seq<SubmittedAs>, b: Seq<SubmittedAs>, q: int)
    requires
        forall|i: int| 0 <= i < q ==> #[trigger] a[i] == b[i],
    ensures
        values_before(a, q) == values_before(b, q),
    decreases q,
{
    if q > 0 {
        assert(a[q - 1] == b[q - 1]);
        lemma_values_same(a, b, q - 1);
    }
}

/// A record that computes no value leaves the units as they are.
pub proof fn lemma_values_stay(kinds: Seq<SubmittedAs>, q: int)
    requires
        0 < q,
        !(kinds[q - 1] is Values),
    ensures
        values_before(kinds, q) == values_before(kinds, q - 1),
{
    assert(values_before(kinds, q - 1).union_prefer_right(Map::empty()) =~= values_before(
        kinds,
        q - 1,
    ));
}

/// So does any number of such records in a row.
pub proof fn lemma_values_stay_from(kinds: Seq<SubmittedAs>, from: int, q: int)
    requires
        0 <= from <= q,
        forall|i: int| from <= i < q ==> !((#[trigger] kinds[i]) is Values),
    ensures
        values_before(kinds, q) == values_before(kinds, from),
    decreases q - from,
{
    if from < q {
        lemma_values_stay_from(kinds, from, q - 1);
        lemma_values_stay(kinds, q);
    }
}

/// **Each record of tokens was named with the values that the units held when it started.**
#[verifier::opaque]
pub open spec fn values_named(kinds: Seq<SubmittedAs>) -> bool {
    forall|q: int|
        0 <= q < kinds.len() ==> ((#[trigger] kinds[q]) matches SubmittedAs::Tokens(b) ==> b.held@
            == values_before(kinds, q))
}

/// `values_named` still holds after more records, if none of them computes a value and those of
/// tokens were named with what the units held before them.
pub proof fn lemma_values_named_grown(a: Seq<SubmittedAs>, b: Seq<SubmittedAs>)
    requires
        values_named(a),
        a.is_prefix_of(b),
        forall|i: int|
            a.len() <= i < b.len() ==> !((#[trigger] b[i]) is Values) && (
            b[i] matches SubmittedAs::Tokens(x) ==> x.held@ == values_before(a, a.len() as int)),
    ensures
        values_named(b),
        values_before(b, b.len() as int) == values_before(a, a.len() as int),
{
    reveal(values_named);
    let n = a.len() as int;
    assert forall|i: int| 0 <= i < n implies #[trigger] a[i] == b[i] by {
        assert(a[i] == b.subrange(0, n)[i]);
    }
    lemma_values_same(a, b, n);
    assert forall|q: int| 0 <= q < b.len() implies ((#[trigger] b[q]) matches SubmittedAs::Tokens(x)
        ==> x.held@ == values_before(b, q)) by {
        if q < n {
            assert(a[q] == b[q]);
            lemma_values_same(a, b, q);
        } else {
            lemma_values_stay_from(b, n, q);
        }
    }
    lemma_values_stay_from(b, n, b.len() as int);
}

/// Control: refused if a record of tokens is named with a step whose value has since been
/// overwritten in its unit.
proof fn lemma_older_unit_refused(kinds: Seq<SubmittedAs>, q: int, bt: Batch, at: (nat, nat))
    requires
        0 <= q < kinds.len() && kinds[q] == SubmittedAs::Tokens(bt),
        values_before(kinds, q).contains_key(at) && bt.held@.contains_key(at),
        bt.held@[at] != values_before(kinds, q)[at],
    ensures
        !values_named(kinds),
{
    reveal(values_named);
}

} // verus!
