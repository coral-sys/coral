//! **Keys of the rows from a fixed one on.** A row of a record here is one batch token. Where each
//! GPU works on its own rows of a record, its unit has a few items, and item `i` is row `b + i`
//! with a number `b`. A copy that brings the rows of all GPUs together has one item, and member `j`
//! of its port for one GPU is row `b + j`.
//!
//! How many there are is a number, or the GPU's own count of rows: one of the parameters
//! [`KeyParts::per_gpu_counts`], one behind the other, which the engine sets in each record. With
//! `Q` the most that the plan allows such a parameter, GPU `q` has the rows from `q * Q` on: `Q` of
//! them, or as many as the record has there (`shard_tokens`).
//!
//! Two such units may compute one node, if their rows lie apart (`shard_ranges_apart`): no value is
//! then made twice.
//!
//! That these rows are rows of the record is `range_live`: a number of them has to fit into the
//! least record of the plan, and a GPU's own count has to start at its own first row.
use crate::key_forms::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The term is a number of 0 or more and the variable `x`.
// verus-lint: allow(no-new-open-spec): the names proof evaluates each key form with it
pub open spec fn from_number(a: Affine, x: Var) -> bool {
    a.linear.constant >= 0 && a.linear.terms =~= seq![(1int, x)] && a.linear.stride_terms.len() == 0
        && a.words.len() == 0
}

/// The key of a token row, the first one a number and the next ones by `x`: an item (coordinate 0)
/// or a member (coordinate 1).
// verus-lint: allow(no-new-open-spec): the names proof reads the form of each key
pub open spec fn range_key(g: Affine, x: Affine, by: nat) -> bool {
    is_const(g, -2) && from_number(x, Var::Dim(DimId(by)))
}

/// The key of a token row that no word names: by its item, or by its member.
// verus-lint: allow(no-new-open-spec): the names proof reads the form of each key
pub open spec fn by_number(g: Affine, x: Affine) -> bool {
    range_key(g, x, 0) || range_key(g, x, 1)
}

/// The count is the own one of GPU `q`, where two GPUs or more have one: parameter `own.0 + q`. It
/// stands behind the parameter that counts the record's rows, so of the two it is known which is
/// which; and it counts no picks.
// verus-lint: allow(no-new-open-spec): the names proof reads the form of each count
pub open spec fn is_per_gpu_count(n: KeyParts, a: Affine, q: int) -> bool {
    0 <= q < n.per_gpu_counts.1 && n.per_gpu_counts.1 >= 2 && is_var(
        a,
        Var::Param(ParamId((n.per_gpu_counts.0 + q) as nat)),
    ) && n.per_gpu_counts.0 + q > n.token_count_param && n.per_gpu_counts.0 + q != n.picks
}

/// The count of a contiguous range of tokens is a number of 1 or more, or a GPU's own one. A unit
/// that never has a row is none of these: it would name nothing in a plan of any kind.
// verus-lint: allow(no-new-open-spec): the names proof reads the form of each count
#[verifier::opaque]
pub open spec fn is_range_count(n: KeyParts, a: Affine) -> bool {
    is_const(a, a.linear.constant) && a.linear.constant >= 1 || exists|q: int| #[trigger]
        is_per_gpu_count(n, a, q)
}

/// How many of the `rows` rows of a record GPU `q` has, where each has at most `each` and they go
/// in order.
// verus-lint: allow(no-new-open-spec): the engine sets the parameter by it and the names proof evaluates it
pub open spec fn shard_tokens(rows: int, q: int, each: int) -> int {
    if rows - q * each <= 0 {
        0
    } else if rows - q * each < each {
        rows - q * each
    } else {
        each
    }
}

/// GPU `q`'s own count, where the parameters have it, is the number of the record's `rows` rows
/// that fall to it: the counts are the parameters `per_gpu_counts`, and a GPU has at most `each`.
// verus-lint: allow(no-new-open-spec): one entry of a map
pub open spec fn per_gpu_count_is(
    per_gpu_counts: (u64, u64),
    each: int,
    ints: IMap<ParamId, int>,
    rows: int,
    q: int,
) -> bool {
    let p = ParamId((per_gpu_counts.0 + q) as nat);
    ints.contains_key(p) ==> ints[p] == shard_tokens(rows, q, each)
}

/// Every GPU's is: what the engine sets in a record of `rows` rows, one at least. A record that
/// only copies has none, and says nothing of them.
#[verifier::opaque]
pub open spec fn per_gpu_counts_hold(
    per_gpu_counts: (u64, u64),
    each: int,
    ints: IMap<ParamId, int>,
    rows: int,
) -> bool {
    rows >= 1 ==> forall|q: int|
        0 <= q < per_gpu_counts.1 ==> #[trigger] per_gpu_count_is(
            per_gpu_counts,
            each,
            ints,
            rows,
            q,
        )
}

/// The most rows that one GPU has in a plan with the frame `f`: the most that the first GPU's own
/// count may be.
// verus-lint: allow(no-new-open-spec): one lookup, which the engine's opening makes too
pub open spec fn most_shard_tokens(f: ArgFrame, per_gpu_counts: (u64, u64)) -> int {
    let p = ParamId(per_gpu_counts.0 as nat);
    if per_gpu_counts.1 > 0 && f.params.contains_key(p) {
        f.params[p].hi
    } else {
        0
    }
}

/// `most_shard_tokens`, in the plan's own data.
// verus-lint: allow(no-new-open-spec): one lookup, which the engine's opening makes too
pub open spec fn most_shard_tokens_in(params: Seq<(i64, i64)>, per_gpu_counts: (u64, u64)) -> i64 {
    if per_gpu_counts.1 > 0 && per_gpu_counts.0 < params.len() {
        params[per_gpu_counts.0 as int].1
    } else {
        0
    }
}

/// The two are one number.
pub proof fn lemma_most_shard_tokens(f: FrameData, per_gpu_counts: (u64, u64))
    ensures
        most_shard_tokens(f.den(), per_gpu_counts) == most_shard_tokens_in(
            f.params@,
            per_gpu_counts,
        ),
{
    reveal(FrameData::den);
}

/// **The rows from `b` on, `count` of them, are rows of every record of a plan with the frame
/// `f`**: a number of them fits into the plan's least record; or GPU `q` counts its own, and they
/// start where its rows do. No GPU has more rows than a record can.
#[verifier::opaque]
pub open spec fn range_live(f: ArgFrame, n: KeyParts, b: int, count: Affine) -> bool {
    let rows = ParamId(n.token_count_param as nat);
    ||| is_const(count, count.linear.constant) && count.linear.constant >= 0
        && f.params.contains_key(rows) && b + count.linear.constant <= f.params[rows].lo
    ||| f.params.contains_key(rows) && f.params[rows].lo >= 1 && exists|q: int| #[trigger]
        is_per_gpu_count(n, count, q) && f.params.contains_key(
            ParamId((n.per_gpu_counts.0 + q) as nat),
        ) && b == q * most_shard_tokens(f, n.per_gpu_counts) && f.params[ParamId(
            (n.per_gpu_counts.0 + q) as nat,
        )].hi == most_shard_tokens(f, n.per_gpu_counts) && 0 <= most_shard_tokens(
            f,
            n.per_gpu_counts,
        ) <= f.params[rows].hi
}

/// Port `p` has the rows from a number on as its members.
// verus-lint: allow(no-new-open-spec): the names proof reads the form of each key
pub open spec fn range_port(b: Binding, p: int) -> bool {
    range_key(b.inputs[p].group, b.inputs[p].index, 1) && b.inputs[p].pin.get() is None
}

/// The unit's items are rows from a number on, and not all rows of the record.
// verus-lint: allow(no-new-open-spec): the names proof reads the form of each key
pub open spec fn range_items(n: KeyParts, k: KernelContract, b: Binding) -> bool {
    range_key(b.item_group, b.item_index, 0) && !is_var(
        k.items,
        Var::Param(ParamId(n.token_count_param as nat)),
    )
}

/// **Every row that a unit names from a number on is a row of the record**: those of its items, and
/// of its ports' members.
#[verifier::opaque]
pub open spec fn ranges_live(f: ArgFrame, n: KeyParts, k: KernelContract, b: Binding) -> bool {
    &&& range_items(n, k, b) ==> range_live(f, n, b.item_index.linear.constant, k.items)
    &&& forall|p: int|
        0 <= p < b.inputs.len() && #[trigger] range_port(b, p) ==> p < k.inputs.len() && range_live(
            f,
            n,
            b.inputs[p].index.linear.constant,
            k.inputs[p].members,
        )
}

/// The unit names no row from a number on, but for one whose items are all rows of the record.
#[verifier::opaque]
pub open spec fn no_ranges(n: KeyParts, k: KernelContract, b: Binding) -> bool {
    !range_items(n, k, b) && forall|p: int| 0 <= p < b.inputs.len() ==> !#[trigger] range_port(b, p)
}

/// The most items that a unit with this count can have in a record of a plan with the frame `f`:
/// the number, or the upper end of its one parameter's range.
// verus-lint: allow(no-new-open-spec): the names proof reads which rows two units have from it
pub open spec fn most_items(f: ArgFrame, count: Affine) -> Option<int> {
    if is_const(count, count.linear.constant) {
        Some(count.linear.constant)
    } else if count.linear.terms.len() == 1 && (count.linear.terms[0].1 matches Var::Param(p)
        && is_var(count, Var::Param(p)) && f.params.contains_key(p)) {
        Some(f.params[count.linear.terms[0].1->Param_0].hi)
    } else {
        None
    }
}

/// **The rows of two units lie apart**: each has the rows from a number on, and the one has them
/// all, as many as it can have, before the first one of the other. A unit with any other key lies
/// apart from nobody.
// verus-lint: allow(no-new-open-spec): the names proof reads which rows two units have from it
pub open spec fn shard_ranges_apart(
    f: ArgFrame,
    k1: KernelContract,
    b1: Binding,
    k2: KernelContract,
    b2: Binding,
) -> bool {
    let (x1, x2) = (b1.item_index.linear.constant, b2.item_index.linear.constant);
    &&& range_key(b1.item_group, b1.item_index, 0) && range_key(b2.item_group, b2.item_index, 0)
    &&& most_items(f, k1.items) is Some && most_items(f, k2.items) is Some
    &&& x1 + most_items(f, k1.items)->Some_0 <= x2 || x2 + most_items(f, k2.items)->Some_0 <= x1
}

// ---------------------------------------------------------------- Facts
/// A row by its own number is the range from 0 on; and no key of a range reads a word, or is the
/// load step's or an old position's.
pub proof fn lemma_range_key(g: Affine, x: Affine)
    ensures
        batch_token_key(g, x) ==> range_key(g, x, 0),
        by_number(g, x) ==> x.words.len() == 0 && !load_key(g, x) && !old_key(g, x) && !is_const(
            g,
            0,
        ) && !is_param(g),
        range_key(g, x, 0) ==> !range_key(g, x, 1),
{
    reveal(old_key);
    reveal(is_param);
    if range_key(g, x, 0) && range_key(g, x, 1) {
        assert(x.linear.terms[0] == (1int, Var::Dim(DimId(0))));
        assert(x.linear.terms[0] == (1int, Var::Dim(DimId(1))));
    }
}

/// A range's count is not the record's rows, nor its picks, nor nothing.
pub proof fn lemma_range_count(n: KeyParts, a: Affine)
    ensures
        is_range_count(n, a) ==> !is_var(a, Var::Param(ParamId(n.token_count_param as nat)))
            && !is_var(a, Var::Param(ParamId(n.picks as nat))) && !is_const(a, 0),
{
    reveal(is_range_count);
    if is_range_count(n, a) && a.linear.terms.len() == 1 {
        let q = choose|q: int| #[trigger] is_per_gpu_count(n, a, q);
        assert(a.linear.terms[0] == (1int, Var::Param(ParamId((n.per_gpu_counts.0 + q) as nat))));
    }
}

/// **Each token of a live range is a token of the record**, whose parameters are in the plan's
/// ranges and whose GPUs' counts are set by `shard_tokens`: the count has a value `c`, and the rows
/// from `b` on to `b + c` are among the record's.
pub proof fn lemma_range_live(
    f: ArgFrame,
    n: KeyParts,
    b: int,
    count: Affine,
    ints: IMap<ParamId, int>,
    rows: int,
)
    requires
        range_live(f, n, b, count),
        forall|p: ParamId| #[trigger]
            f.params.contains_key(p) ==> ints.contains_key(p) && f.params[p].lo <= ints[p]
                <= f.params[p].hi,
        ints.contains_key(ParamId(n.token_count_param as nat)) ==> ints[ParamId(
            n.token_count_param as nat,
        )] == rows,
        per_gpu_counts_hold(n.per_gpu_counts, most_shard_tokens(f, n.per_gpu_counts), ints, rows),
    ensures
        is_const(count, count.linear.constant) && count.linear.constant >= 0 && b
            + count.linear.constant <= rows || exists|p: ParamId| #[trigger]
            is_var(count, Var::Param(p)) && ints.contains_key(p) && 0 <= ints[p] && (ints[p] >= 1
                ==> b + ints[p] <= rows),
{
    reveal(range_live);
    reveal(per_gpu_counts_hold);
    if !(is_const(count, count.linear.constant) && count.linear.constant >= 0 && b
        + count.linear.constant <= rows) {
        let q = choose|q: int| #[trigger]
            is_per_gpu_count(n, count, q) && f.params.contains_key(
                ParamId((n.per_gpu_counts.0 + q) as nat),
            ) && b == q * most_shard_tokens(f, n.per_gpu_counts) && f.params[ParamId(
                (n.per_gpu_counts.0 + q) as nat,
            )].hi == most_shard_tokens(f, n.per_gpu_counts) && most_shard_tokens(
                f,
                n.per_gpu_counts,
            ) >= 0;
        let p = ParamId((n.per_gpu_counts.0 + q) as nat);
        assert(per_gpu_count_is(
            n.per_gpu_counts,
            most_shard_tokens(f, n.per_gpu_counts),
            ints,
            rows,
            q,
        ));
        assert(is_var(count, Var::Param(p)) && ints.contains_key(p));
        assert(ints[p] == shard_tokens(rows, q, most_shard_tokens(f, n.per_gpu_counts)));
        assert(ints[p] <= most_shard_tokens(f, n.per_gpu_counts));
    }
}

// ---------------------------------------------------------------- Checks
/// `from_number`, decided.
pub fn check_from_number(a: &AffineData, x: &VarData) -> (r: bool)
    ensures
        r == from_number(a.den(), x.den()),
{
    assert(a.den().linear.terms.len() == a.linear.terms@.len() && a.den().linear.stride_terms.len()
        == a.linear.stride_terms@.len());
    assert(a.den().words.len() == a.words@.len());
    assert(seq![(1int, x.den())].len() == 1 && seq![(1int, x.den())][0] == (1int, x.den()));
    if a.linear.constant < 0 || a.linear.terms.len() != 1 || !a.linear.stride_terms.is_empty()
        || !a.words.is_empty() {
        return false;
    }
    let t = &a.linear.terms[0];
    assert(a.den().linear.terms[0] == (t.0 as int, t.1.den()));
    if t.0 != 1 || !coral_plan_ir::terms::var_eq(&t.1, x) {
        return false;
    }
    assert(a.den().linear.terms =~= seq![(1int, x.den())]);
    true
}

/// `range_key`, decided.
pub fn check_range_key(g: &AffineData, x: &AffineData, by: u64) -> (r: bool)
    ensures
        r == range_key(g.den(), x.den(), by as nat),
{
    check_is_constant(g, -2) && check_from_number(x, &VarData::Dim(by))
}

/// `by_number`, decided.
pub fn check_by_number(g: &AffineData, x: &AffineData) -> (r: bool)
    ensures
        r == by_number(g.den(), x.den()),
{
    check_range_key(g, x, 0) || check_range_key(g, x, 1)
}

/// Whose own count it is, if it is one.
pub fn find_per_gpu_count(n: &KeyParts, a: &AffineData) -> (r: Option<u64>)
    ensures
        r matches Some(q) ==> is_per_gpu_count(*n, a.den(), q as int),
        r is None ==> forall|q: int| !#[trigger] is_per_gpu_count(*n, a.den(), q),
{
    let ghost d = a.den();
    let p = match a.linear.terms.first() {
        Some((_, VarData::Param(p))) => p.0,
        _ => {
            assert forall|q: int| !#[trigger] is_per_gpu_count(*n, d, q) by {
                if is_per_gpu_count(*n, d, q) {
                    assert(d.linear.terms[0] == (
                        1int,
                        Var::Param(ParamId((n.per_gpu_counts.0 + q) as nat)),
                    ));
                    assert(a.linear.terms@.len() == d.linear.terms.len());
                    assert(d.linear.terms[0] == (
                        a.linear.terms@[0].0 as int,
                        a.linear.terms@[0].1.den(),
                    ));
                }
            }
            return None;
        },
    };
    assert(d.linear.terms[0] == (a.linear.terms@[0].0 as int, a.linear.terms@[0].1.den()));
    assert(d.linear.terms[0].1 == Var::Param(ParamId(p as nat)));
    let ok = n.per_gpu_counts.1 >= 2 && p >= n.per_gpu_counts.0 && p - n.per_gpu_counts.0
        < n.per_gpu_counts.1 && p > n.token_count_param && p != n.picks && check_is_variable(
        a,
        &VarData::Param(ParamIx(p)),
    );
    proof {
        assert forall|q: int| #[trigger] is_per_gpu_count(*n, d, q) implies q == p
            - n.per_gpu_counts.0 by {
            assert(d.linear.terms[0] == (
                1int,
                Var::Param(ParamId((n.per_gpu_counts.0 + q) as nat)),
            ));
        }
        if ok {
            assert(is_per_gpu_count(*n, d, p - n.per_gpu_counts.0));
        }
    }
    if ok {
        Some(p - n.per_gpu_counts.0)
    } else {
        None
    }
}

/// `is_range_count`, decided.
pub fn check_range_count(n: &KeyParts, a: &AffineData) -> (r: bool)
    ensures
        r == is_range_count(*n, a.den()),
{
    proof {
        reveal(is_range_count);
    }
    assert(a.den().linear.constant == a.linear.constant);
    check_is_constant(a, a.linear.constant) && a.linear.constant >= 1 || find_per_gpu_count(
        n,
        a,
    ).is_some()
}

/// `range_live`, soundly.
fn check_range_live(f: &FrameData, n: &KeyParts, b: i64, count: &AffineData) -> (r: bool)
    ensures
        r ==> range_live(f.den(), *n, b as int, count.den()),
{
    proof {
        reveal(range_live);
        reveal(FrameData::den);
    }
    assert(count.den().linear.constant == count.linear.constant);
    if check_is_constant(count, count.linear.constant) {
        return count.linear.constant >= 0 && n.token_count_param < f.params.len() as u64
            && b as i128 + count.linear.constant as i128
            <= f.params[n.token_count_param as usize].0 as i128;
    }
    match find_per_gpu_count(n, count) {
        Some(q) => {
            let p = n.per_gpu_counts.0 as u128 + q as u128;
            if p >= f.params.len() as u128 {
                return false;
            }
            let each = f.params[n.per_gpu_counts.0 as usize].1;
            // A plan whose GPUs have rows of their own has a row in each record: a record without
            // one sets no such count.
            if each < 0 || f.params[p as usize].1 != each || n.token_count_param
                >= f.params.len() as u64 {
                return false;
            }
            let (least, most) = f.params[n.token_count_param as usize];
            if least < 1 || each > most {
                return false;
            }
            assert(most_shard_tokens(f.den(), n.per_gpu_counts) == each);
            let ghost at = ParamId((n.per_gpu_counts.0 + q) as nat);
            let from = (q as i128).checked_mul(each as i128);
            match from {
                Some(from) => {
                    assert(is_per_gpu_count(*n, count.den(), q as int));
                    assert(f.den().params.contains_key(at) && f.den().params[at].hi == each);
                    from == b as i128
                },
                None => false,
            }
        },
        None => false,
    }
}

/// `no_ranges`, and `ranges_live`: whether the unit names a row from a number on, and whether each
/// such row is live. `None`: some may not be.
pub fn check_ranges_live(f: &FrameData, n: &KeyParts, k: &ContractData, b: &BindingData) -> (r:
    Option<bool>)
    ensures
        r matches Some(any) ==> ranges_live(f.den(), *n, k.den(), b.den()) && (!any ==> no_ranges(
            *n,
            k.den(),
            b.den(),
        )),
{
    proof {
        reveal(ranges_live);
        reveal(no_ranges);
        reveal(ContractData::den);
        lemma_no_pin();
    }
    let ghost (dk, db) = (k.den(), b.den());
    let mut any = false;
    if check_range_key(&b.item_group, &b.item_index, 0) && !check_is_variable(
        &k.items,
        &VarData::Param(ParamIx(n.token_count_param)),
    ) {
        any = true;
        if !check_range_live(f, n, b.item_index.linear.constant, &k.items) {
            return None;
        }
    }
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            p <= b.inputs@.len(),
            dk == k.den() && db == b.den(),
            db.inputs.len() == b.inputs@.len(),
            dk.inputs.len() == k.inputs@.len(),
            !any ==> !range_items(*n, dk, db),
            range_items(*n, dk, db) ==> range_live(
                f.den(),
                *n,
                db.item_index.linear.constant,
                dk.items,
            ),
            forall|x: int|
                0 <= x < p && #[trigger] range_port(db, x) ==> any && x < dk.inputs.len()
                    && range_live(
                    f.den(),
                    *n,
                    db.inputs[x].index.linear.constant,
                    dk.inputs[x].members,
                ),
        decreases b.inputs@.len() - p,
    {
        proof {
            reveal(ContractData::den);
            lemma_no_pin();
        }
        let t = &b.inputs[p];
        assert(db.inputs[p as int] == t.den());
        proof {
            if let Some(pin) = &t.pin {
                lemma_pinned(pin.den());
            }
        }
        if t.pin.is_none() && check_range_key(&t.group, &t.index, 1) {
            any = true;
            if p >= k.inputs.len() {
                return None;
            }
            assert(dk.inputs[p as int] == k.inputs@[p as int].den());
            if !check_range_live(f, n, t.index.linear.constant, &k.inputs[p].members) {
                return None;
            }
        }
        p += 1;
    }
    Some(any)
}

/// `most_items`, soundly.
fn compute_most_items(f: &FrameData, count: &AffineData) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> most_items(f.den(), count.den()) == Some(n as int),
{
    proof {
        reveal(FrameData::den);
    }
    assert(count.den().linear.constant == count.linear.constant);
    if check_is_constant(count, count.linear.constant) {
        return Some(count.linear.constant);
    }
    if count.linear.terms.len() != 1 {
        return None;
    }
    assert(count.den().linear.terms.len() == 1 && count.den().linear.terms[0] == (
        count.linear.terms@[0].0 as int,
        count.linear.terms@[0].1.den(),
    ));
    match &count.linear.terms[0].1 {
        VarData::Param(p) => if p.0 < f.params.len() as u64 && check_is_variable(
            count,
            &VarData::Param(ParamIx(p.0)),
        ) {
            Some(f.params[p.0 as usize].1)
        } else {
            None
        },
        _ => None,
    }
}

/// `shard_ranges_apart`, soundly.
pub fn check_shard_ranges_apart(
    f: &FrameData,
    u1: (&ContractData, &BindingData),
    u2: (&ContractData, &BindingData),
) -> (r: bool)
    ensures
        r ==> shard_ranges_apart(f.den(), u1.0.den(), u1.1.den(), u2.0.den(), u2.1.den()),
{
    let ((k1, b1), (k2, b2)) = (u1, u2);
    proof {
        reveal(ContractData::den);
    }
    if !check_range_key(&b1.item_group, &b1.item_index, 0) || !check_range_key(
        &b2.item_group,
        &b2.item_index,
        0,
    ) {
        return false;
    }
    let (x1, x2) = (b1.item_index.linear.constant as i128, b2.item_index.linear.constant as i128);
    match (compute_most_items(f, &k1.items), compute_most_items(f, &k2.items)) {
        (Some(n1), Some(n2)) => x1 + n1 as i128 <= x2 || x2 + n2 as i128 <= x1,
        _ => false,
    }
}

} // verus!
