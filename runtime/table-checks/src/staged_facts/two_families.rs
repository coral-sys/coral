//! **An `Apart` fact of two families of one coordinate, judged on the staged words**: first the
//! values of the first family, and then that no value of the second is among them. "No request
//! reads a row that another one writes" is such a fact: both families read words of the record's
//! own block, so each record is judged on what is sent.
//!
//! **It reaches the kernel as `distinct to[r]` does**, a fact of one family. `apart_holds` says
//! that the fact holds in every memory with the staged words. `record_uploads::uploads_hold` says
//! so of each fact that the block's upload states and the block decides. `lemma_upload_facts` of
//! the checked execution has it after the upload. The plan verifier lets a kernel ask only for a
//! fact that stands there and that nothing between the two breaks. A fact with a word outside the
//! block is refused when the session opens (`UploadFact`).
//!
//! The cache write's fact is not of this form. Its second family has three coordinates and reads
//! the page table, which stays on the device (`apart_kv`).
use super::*;
use coral_plan_ir::data::FamilyData;

verus! {

/// The value of a point, as a specification reads it.
spec fn of(o: Option<i64>) -> Option<int> {
    match o {
        Some(v) => Some(v as int),
        None => None,
    }
}

/// `v` is the value of no point of the first family.
spec fn unlike(v: Option<int>, first: Seq<Option<int>>) -> bool {
    v is Some ==> forall|i: int| 0 <= i < first.len() ==> #[trigger] first[i] != v
}

/// Each value of the first family is marked.
spec fn marked(first: Seq<Option<int>>, seen: Seq<bool>) -> bool {
    forall|i: int|
        0 <= i < first.len() ==> ((#[trigger] first[i]) matches Some(v) ==> 0 <= v < seen.len()
            && seen[v])
}

/// `vals` has the value of each point of the box of `r`, by its one coordinate.
#[verifier::opaque]
spec fn all_known(r: FactBox, vals: Seq<Option<int>>) -> bool {
    forall|q: Point| #[trigger]
        r.boxed(q) ==> q.len() == 1 && 0 <= q[0] < vals.len() && r.point_val(q, vals[q[0]])
}

/// The value of the point `pt`, or `None` where a guard fails.
fn value_at(r: &FactBox, pt: &[i64]) -> (o: Result<Option<i64>, FactCause>)
    ensures
        o matches Ok(v) ==> r.point_val(pt_den(pt@), of(v)),
{
    let live = evaluate_guards(r.guards, r.params, pt, r.tables)?;
    let v = if live {
        Some(evaluate_affine(r.term, r.params, pt, r.tables)?)
    } else {
        None
    };
    proof {
        reveal(FactBox::point_val);
    }
    Ok(v)
}

/// Marks `v`, which may be marked already. Refused: a value below 0, or one that is `VALUE_CAP` or
/// more.
fn note(v: i64, seen: &mut Vec<bool>, set: &mut Vec<usize>) -> (r: Result<(), FactCause>)
    ensures
        old(seen)@.len() <= final(seen)@.len(),
        forall|i: int| 0 <= i < old(seen)@.len() && old(seen)@[i] ==> #[trigger] final(seen)@[i],
        r is Ok ==> 0 <= v < final(seen)@.len() && final(seen)@[v as int],
{
    if v < 0 {
        return Err(FactCause::Value);
    }
    if v >= VALUE_CAP {
        return Err(FactCause::Value);
    }
    let at = v as usize;
    while seen.len() <= at
        invariant
            old(seen)@.len() <= seen@.len(),
            forall|i: int| 0 <= i < old(seen)@.len() ==> seen@[i] == old(seen)@[i],
        decreases at + 1 - seen@.len(),
    {
        seen.push(false);
    }
    seen[at] = true;
    set.push(at);
    Ok(())
}

/// The points of a box of one coordinate are known once those below its bound are.
proof fn lemma_known(r: FactBox, b: int, vals: Seq<Option<int>>)
    requires
        r.bounds@.len() == 1,
        forall|q: Point| #[trigger]
            r.boxed(q) && extends(q, pt_den(Seq::<i64>::empty())) ==> 0 <= q[0] < b,
        b <= vals.len(),
        forall|k: int| 0 <= k < vals.len() ==> r.point_val(seq![k], #[trigger] vals[k]),
    ensures
        all_known(r, vals),
{
    reveal(all_known);
    assert forall|q: Point| #[trigger] r.boxed(q) implies q.len() == 1 && 0 <= q[0] < vals.len()
        && r.point_val(q, vals[q[0]]) by {
        assert(extends(q, pt_den(Seq::<i64>::empty())));
        assert(q =~= seq![q[0]]);
        assert(r.point_val(seq![q[0]], vals[q[0]]));
    }
}

/// Two families whose values are known and have none in common are apart in each memory that the
/// check speaks of.
proof fn lemma_apart(
    left: FamilyData,
    right: FamilyData,
    on: (FactBox, FactBox),
    first: Seq<Option<int>>,
    second: Seq<Option<int>>,
    m: Mem,
    args: Args,
)
    requires
        left.rank == 1 && on.0.bounds@ == left.bounds@ && on.0.guards@ == left.guards@ && *on.0.term
            == left.value && left.bounds@.len() == 1,
        right.rank == 1 && on.1.bounds@ == right.bounds@ && on.1.guards@ == right.guards@
            && *on.1.term == right.value && right.bounds@.len() == 1,
        all_known(on.0, first),
        all_known(on.1, second),
        forall|k: int| 0 <= k < second.len() ==> unlike(#[trigger] second[k], first),
        on.0.ok(m, args) && on.1.ok(m, args),
    ensures
        fact_in(m, args, AssertData::Apart { left, right }),
{
    let (a, b) = on;
    let fact = AssertData::Apart { left, right };
    let (l, r) = (left.den(), right.den());
    reveal(fact_in);
    reveal(AssertData::den);
    reveal(params_are);
    reveal(all_known);
    assert forall|q: Point| #[trigger] in_box(args, q, l.rank, l.bounds) implies a.boxed(q)
        && guards_defined(m, args, q, l.guards) && (guards_hold(m, args, q, l.guards)
        ==> first[q[0]] is Some && eval_affine(m, args, q, l.value) == first[q[0]]) by {
        lemma_box_ints(args, a.param_only_args(), q, 1, l.bounds);
        assert(a.boxed(q));
        reveal(FactBox::point_val);
    }
    assert forall|q: Point| #[trigger] in_box(args, q, r.rank, r.bounds) implies b.boxed(q)
        && guards_defined(m, args, q, r.guards) && (guards_hold(m, args, q, r.guards)
        ==> second[q[0]] is Some && eval_affine(m, args, q, r.value) == second[q[0]]) by {
        lemma_box_ints(args, b.param_only_args(), q, 1, r.bounds);
        assert(b.boxed(q));
        reveal(FactBox::point_val);
    }
    assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, fact.den(), env) by {
        assert forall|p1: Point, p2: Point| #[trigger]
            in_box(args, p1, l.rank, l.bounds) && #[trigger] in_box(args, p2, r.rank, r.bounds)
                && guards_hold(m, args, p1, l.guards) && guards_hold(
                m,
                args,
                p2,
                r.guards,
            ) implies eval_affine(m, args, p1, l.value) != eval_affine(m, args, p2, r.value) by {
            assert(a.boxed(p1) && b.boxed(p2));
            assert(unlike(second[p2[0]], first));
            assert(first[p1[0]] is Some);
        }
    }
}

/// **The two families have no value in common**, on the staged words. One pass over the points of
/// each marks the values of the first and looks up those of the second, so the cost grows with the
/// number of points and not with that of their pairs. `pt`, `seen` and `set` are scratch, without a
/// mark at the start. A refusal at a point leaves the point in `pt`: one of the second family, or
/// one of the first whose value cannot be read or marked.
pub(super) fn apart_holds(
    left: &FamilyData,
    right: &FamilyData,
    params: &[i64],
    tables: &[StagedTable],
    pt: &mut Vec<i64>,
    seen: &mut Vec<bool>,
    set: &mut Vec<usize>,
) -> (r: Result<(), FactCause>)
    ensures
        r is Ok ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> fact_in(
                m,
                args,
                AssertData::Apart { left: *left, right: *right },
            ),
{
    if left.rank != 1 || left.bounds.len() != 1 || right.rank != 1 || right.bounds.len() != 1 {
        return Err(FactCause::NotProved);
    }
    let a = FactBox {
        bounds: left.bounds.as_slice(),
        guards: left.guards.as_slice(),
        term: &left.value,
        params,
        tables,
    };
    let b = FactBox {
        bounds: right.bounds.as_slice(),
        guards: right.guards.as_slice(),
        term: &right.value,
        params,
        tables,
    };
    pt.clear();
    assert(pt@ =~= Seq::<i64>::empty());
    let n = a.next_bound(pt)?;
    let mut v: i64 = 0;
    let ghost mut first: Seq<Option<int>> = Seq::empty();
    while v < n
        invariant
            0 <= v,
            pt@ == Seq::<i64>::empty(),
            first.len() == v,
            marked(first, seen@),
            forall|k: int| 0 <= k < v ==> a.point_val(seq![k], #[trigger] first[k]),
        decreases n - v,
    {
        pt.push(v);
        let x = value_at(&a, pt.as_slice())?;
        assert(pt_den(pt@) =~= seq![v as int]);
        if let Some(y) = x {
            note(y, seen, set)?;
        }
        proof {
            first = first.push(of(x));
        }
        let _ = pt.pop();
        assert(pt@ =~= Seq::<i64>::empty());
        v += 1;
    }
    proof {
        lemma_known(a, n as int, first);
    }
    let n = b.next_bound(pt)?;
    let mut v: i64 = 0;
    let ghost mut second: Seq<Option<int>> = Seq::empty();
    while v < n
        invariant
            0 <= v,
            pt@ == Seq::<i64>::empty(),
            second.len() == v,
            marked(first, seen@),
            forall|k: int|
                0 <= k < v ==> b.point_val(seq![k], #[trigger] second[k]) && unlike(
                    second[k],
                    first,
                ),
        decreases n - v,
    {
        pt.push(v);
        let x = value_at(&b, pt.as_slice())?;
        assert(pt_den(pt@) =~= seq![v as int]);
        if let Some(y) = x {
            if y >= 0 && (y as u64) < seen.len() as u64 && seen[y as usize] {
                return Err(FactCause::Repeated);
            }
        }
        proof {
            assert(unlike(of(x), first));
            second = second.push(of(x));
        }
        let _ = pt.pop();
        assert(pt@ =~= Seq::<i64>::empty());
        v += 1;
    }
    proof {
        lemma_known(b, n as int, second);
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) implies fact_in(
            m,
            args,
            AssertData::Apart { left: *left, right: *right },
        ) by {
            lemma_apart(*left, *right, (a, b), first, second, m, args);
        }
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::{FactCause, StagedTable};
    use super::apart_holds;
    use coral_plan_ir::data::{AffineData, FamilyData, LinearData, VarData, WordData};
    use coral_plan_ir::ids::{BufferIx, ParamIx};
    use coral_spec::model::value::WordKindData;

    /// The word at `first` plus the row's number, in a buffer with the 4 words of `from` and after
    /// them the 4 words of `to`. Parameter 0 counts the live rows.
    fn word(first: i64) -> WordData {
        let index = LinearData {
            constant: first,
            terms: vec![(1, VarData::Dim(0))],
            stride_terms: vec![],
        };
        WordData {
            buffer: BufferIx(5),
            index,
            kind: WordKindData::I32,
        }
    }

    /// `constant + the words`, each with its factor.
    fn sum(constant: i64, words: &[(i64, i64)]) -> AffineData {
        let linear = LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        };
        AffineData {
            linear,
            words: words.iter().map(|&(by, first)| (by, word(first))).collect(),
        }
    }

    fn family(guards: Vec<AffineData>, first: i64) -> FamilyData {
        let live = LinearData {
            constant: 0,
            terms: vec![(1, VarData::Param(ParamIx(0)))],
            stride_terms: vec![],
        };
        FamilyData {
            rank: 1,
            bounds: vec![live],
            guards,
            value: sum(0, &[(1, first)]),
        }
    }

    /// Both facts of `rows` live rows: no row that is written (`to`) is read (`from`) by a batch
    /// row whose own `to` lies above, or below, its `from`.
    fn judged(requests: i64, from: [i32; 4], to: [i32; 4]) -> [Result<(), FactCause>; 2] {
        let bytes: Vec<u8> = from
            .iter()
            .chain(&to)
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let tables = [StagedTable {
            buffer: BufferIx(5),
            offset: 0,
            bytes: &bytes,
        }];
        // `from + 1 <= to` as `to - from - 1 >= 0`, and the other way round.
        [(1, -1), (-1, 1)].map(|(t, f)| {
            let right = family(vec![sum(-1, &[(t, 4), (f, 0)])], 0);
            apart_holds(
                &family(vec![], 4),
                &right,
                &[requests],
                &tables,
                &mut vec![],
                &mut vec![],
                &mut vec![],
            )
        })
    }

    #[test]
    fn rows_that_nobody_else_writes_pass() {
        let ok = [Ok(()), Ok(())];
        assert_eq!(judged(2, [3, 5, 0, 0], [3, 5, 0, 0]), ok, "in place");
        assert_eq!(
            judged(2, [3, 5, 0, 0], [7, 8, 0, 0]),
            ok,
            "a fresh row each"
        );
        assert_eq!(
            judged(2, [2, 2, 0, 0], [7, 1, 0, 0]),
            ok,
            "two requests go on from one state"
        );
        assert_eq!(judged(0, [3, 5, 0, 0], [5, 3, 0, 0]), ok, "no row is live");
        assert_eq!(
            judged(1, [3, 5, 0, 0], [7, 3, 0, 0]),
            ok,
            "row 1 is not live, so it writes nothing"
        );
    }

    #[test]
    fn a_row_that_another_one_writes_is_refused() {
        let repeated = Err(FactCause::Repeated);
        assert_eq!(
            judged(2, [3, 5, 0, 0], [5, 8, 0, 0]),
            [repeated, Ok(())],
            "row 0 writes what row 1 reads, below its own"
        );
        assert_eq!(
            judged(2, [3, 5, 0, 0], [5, 4, 0, 0]),
            [Ok(()), repeated],
            "above its own"
        );
        assert_eq!(
            judged(2, [2, 2, 0, 0], [2, 7, 0, 0]),
            [repeated, Ok(())],
            "row 0 works in place on a state that row 1 reads too"
        );
        assert_eq!(
            judged(2, [3, 5, 0, 0], [7, -8, 0, 0]),
            [Err(FactCause::Value); 2],
            "no row has such a number"
        );
        assert_eq!(
            judged(4, [1, 2, 3, 4], [5, 6, 7, 1]),
            [repeated, Ok(())],
            "row 0 reads what row 3 writes"
        );
    }

    /// A word that is not staged, a parameter that is not given, and a family of two coordinates
    /// are never accepted.
    #[test]
    fn what_the_words_do_not_decide_is_not_taken() {
        let (left, right) = (family(vec![], 4), family(vec![], 0));
        let run = |l: &FamilyData, r: &FamilyData, params: &[i64]| {
            apart_holds(l, r, params, &[], &mut vec![], &mut vec![], &mut vec![])
        };
        assert_eq!(run(&left, &right, &[2]), Err(FactCause::NotProved));
        assert_eq!(run(&left, &right, &[]), Err(FactCause::NoValue));
        assert_eq!(
            run(
                &left,
                &FamilyData {
                    rank: 2,
                    ..right.clone()
                },
                &[0]
            ),
            Err(FactCause::NotProved)
        );
    }
}
