//! **An integer fact reads the same bytes under agreeing arguments** ([`lemma_footprint_args`]). A
//! fact carried from one invocation to the next keeps its text and the arguments it mentions
//! (`args_agree_for`), so its footprint and its guard bytes at any memory are the same under either
//! invocation's arguments. The ownership induction frames a fact from its source in an earlier
//! invocation to op `n` under op `n`'s arguments; this lets every writer class speak of one set.
#![allow(unused_imports)]
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;
use super::super::carry_proof::*;

verus! {

/// The bytes one family reads at memory `m`: the guards' words over its box, and the value's words
/// where the guards hold (the shape of each arm of `footprint` for an integer fact).
#[verifier::opaque]
pub open spec fn family_fp(m: Mem, args: Args, f: Family) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|pt: Point| #[trigger]
                in_box(args, pt, f.rank, f.bounds) && (guards_reads(args, pt, f.guards).contains(x)
                    || (guards_hold(m, args, pt, f.guards) && affine_reads(
                    args,
                    pt,
                    f.value,
                ).contains(x))),
    )
}

/// The guard words one family reads over its box (each arm of `guard_bytes`).
#[verifier::opaque]
pub open spec fn family_guards(args: Args, f: Family) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|pt: Point| #[trigger]
                in_box(args, pt, f.rank, f.bounds) && guards_reads(args, pt, f.guards).contains(x),
    )
}

/// Every field of family `f` agrees under the two argument invocations.
#[verifier::opaque]
pub open spec fn family_agrees(args0: Args, args1: Args, f: Family) -> bool {
    &&& forall|k: int|
        0 <= k < f.bounds.len() ==> linear_agrees(args0, args1, #[trigger] f.bounds[k])
    &&& forall|k: int|
        0 <= k < f.guards.len() ==> affine_agrees(args0, args1, #[trigger] f.guards[k])
    &&& affine_agrees(args0, args1, f.value)
}

/// An affine term reads the same words under agreeing arguments.
proof fn lemma_affine_reads_agree(args0: Args, args1: Args, pt: Point, a: Affine)
    requires
        affine_agrees(args0, args1, a),
    ensures
        affine_reads(args0, pt, a) == affine_reads(args1, pt, a),
{
    assert forall|k: int| 0 <= k < a.words.len() implies word_bytes(args0, pt, a.words[k].1)
        == word_bytes(args1, pt, a.words[k].1) by {
        let w = a.words[k].1;
        assert(affine_uses_buffer(a, w.buffer));
        assert forall|p: ParamId| #[trigger] linear_uses_param(w.index, p) implies param_agrees(
            args0,
            args1,
            p,
        ) by {
            assert(affine_uses_param(a, p));
        }
        lemma_linear_agree(args0, args1, pt, w.index);
        assert(word_addr(args0, pt, w) == word_addr(args1, pt, w));
    }
    assert forall|x: Addr|
        affine_reads(args0, pt, a).contains(x) == affine_reads(args1, pt, a).contains(x) by {
        if affine_reads(args0, pt, a).contains(x) {
            let k = choose|k: int|
                0 <= k < a.words.len() && #[trigger] word_bytes(args0, pt, a.words[k].1).contains(
                    x,
                );
            assert(word_bytes(args1, pt, a.words[k].1).contains(x));
        }
        if affine_reads(args1, pt, a).contains(x) {
            let k = choose|k: int|
                0 <= k < a.words.len() && #[trigger] word_bytes(args1, pt, a.words[k].1).contains(
                    x,
                );
            assert(word_bytes(args0, pt, a.words[k].1).contains(x));
        }
    }
    assert(affine_reads(args0, pt, a) =~= affine_reads(args1, pt, a));
}

/// A guard list reads the same words under agreeing arguments.
proof fn lemma_guards_reads_agree(args0: Args, args1: Args, pt: Point, gs: Seq<Affine>)
    requires
        forall|k: int| 0 <= k < gs.len() ==> affine_agrees(args0, args1, #[trigger] gs[k]),
    ensures
        guards_reads(args0, pt, gs) == guards_reads(args1, pt, gs),
{
    assert forall|k: int| 0 <= k < gs.len() implies affine_reads(args0, pt, gs[k]) == affine_reads(
        args1,
        pt,
        gs[k],
    ) by {
        lemma_affine_reads_agree(args0, args1, pt, gs[k]);
    }
    assert forall|x: Addr|
        guards_reads(args0, pt, gs).contains(x) == guards_reads(args1, pt, gs).contains(x) by {
        if guards_reads(args0, pt, gs).contains(x) {
            let k = choose|k: int|
                0 <= k < gs.len() && #[trigger] affine_reads(args0, pt, gs[k]).contains(x);
            assert(affine_reads(args1, pt, gs[k]).contains(x));
        }
        if guards_reads(args1, pt, gs).contains(x) {
            let k = choose|k: int|
                0 <= k < gs.len() && #[trigger] affine_reads(args1, pt, gs[k]).contains(x);
            assert(affine_reads(args0, pt, gs[k]).contains(x));
        }
    }
    assert(guards_reads(args0, pt, gs) =~= guards_reads(args1, pt, gs));
}

/// At one point, a family's box, guards and the words it reads are the same under agreeing
/// arguments.
proof fn lemma_family_point(m: Mem, args0: Args, args1: Args, pt: Point, f: Family)
    requires
        family_agrees(args0, args1, f),
    ensures
        in_box(args0, pt, f.rank, f.bounds) == in_box(args1, pt, f.rank, f.bounds),
        guards_hold(m, args0, pt, f.guards) == guards_hold(m, args1, pt, f.guards),
        guards_reads(args0, pt, f.guards) == guards_reads(args1, pt, f.guards),
        affine_reads(args0, pt, f.value) == affine_reads(args1, pt, f.value),
{
    reveal(family_agrees);
    lemma_box_guards_agree(m, args0, args1, pt, f.rank, f.bounds, f.guards, f.value);
    lemma_guards_reads_agree(args0, args1, pt, f.guards);
    lemma_affine_reads_agree(args0, args1, pt, f.value);
}

/// A family reads the same bytes, and the same guard words, under agreeing arguments.
proof fn lemma_family_sets(m: Mem, args0: Args, args1: Args, f: Family)
    requires
        family_agrees(args0, args1, f),
    ensures
        family_fp(m, args0, f) == family_fp(m, args1, f),
        family_guards(args0, f) == family_guards(args1, f),
{
    reveal(family_fp);
    reveal(family_guards);
    reveal(family_agrees);
    assert forall|x: Addr|
        family_fp(m, args0, f).contains(x) == family_fp(m, args1, f).contains(x) by {
        if family_fp(m, args0, f).contains(x) {
            let pt = choose|pt: Point| #[trigger]
                in_box(args0, pt, f.rank, f.bounds) && (guards_reads(args0, pt, f.guards).contains(
                    x,
                ) || (guards_hold(m, args0, pt, f.guards) && affine_reads(
                    args0,
                    pt,
                    f.value,
                ).contains(x)));
            lemma_family_point(m, args0, args1, pt, f);
            assert(in_box(args1, pt, f.rank, f.bounds));
        }
        if family_fp(m, args1, f).contains(x) {
            let pt = choose|pt: Point| #[trigger]
                in_box(args1, pt, f.rank, f.bounds) && (guards_reads(args1, pt, f.guards).contains(
                    x,
                ) || (guards_hold(m, args1, pt, f.guards) && affine_reads(
                    args1,
                    pt,
                    f.value,
                ).contains(x)));
            lemma_family_point(m, args0, args1, pt, f);
            assert(in_box(args0, pt, f.rank, f.bounds));
        }
    }
    assert forall|x: Addr|
        family_guards(args0, f).contains(x) == family_guards(args1, f).contains(x) by {
        if family_guards(args0, f).contains(x) {
            let pt = choose|pt: Point| #[trigger]
                in_box(args0, pt, f.rank, f.bounds) && guards_reads(args0, pt, f.guards).contains(
                    x,
                );
            lemma_family_point(m, args0, args1, pt, f);
            assert(in_box(args1, pt, f.rank, f.bounds));
        }
        if family_guards(args1, f).contains(x) {
            let pt = choose|pt: Point| #[trigger]
                in_box(args1, pt, f.rank, f.bounds) && guards_reads(args1, pt, f.guards).contains(
                    x,
                );
            lemma_family_point(m, args0, args1, pt, f);
            assert(in_box(args0, pt, f.rank, f.bounds));
        }
    }
    assert(family_fp(m, args0, f) =~= family_fp(m, args1, f));
    assert(family_guards(args0, f) =~= family_guards(args1, f));
}

/// **An integer fact reads the same bytes under agreeing arguments**: its footprint at any memory,
/// and its guard bytes.
pub proof fn lemma_footprint_args(m: Mem, args0: Args, args1: Args, a: MemAssert)
    requires
        !(a is Stores),
        args_agree_for(a, args0, args1),
    ensures
        footprint(m, args0, a) == footprint(m, args1, a),
        guard_bytes(args0, a) == guard_bytes(args1, a),
{
    reveal(family_fp);
    reveal(family_guards);
    reveal(family_agrees);
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            let f = Family { rank, bounds, guards, value: conclusion };
            lemma_fields_agree(args0, args1, bounds, guards, conclusion, a);
            lemma_family_sets(m, args0, args1, f);
            assert(footprint(m, args0, a) =~= family_fp(m, args0, f));
            assert(footprint(m, args1, a) =~= family_fp(m, args1, f));
            assert(guard_bytes(args0, a) =~= family_guards(args0, f));
            assert(guard_bytes(args1, a) =~= family_guards(args1, f));
        },
        MemAssert::Distinct { rank, bounds, guards, value } => {
            let f = Family { rank, bounds, guards, value };
            lemma_fields_agree(args0, args1, bounds, guards, value, a);
            lemma_family_sets(m, args0, args1, f);
            assert(footprint(m, args0, a) =~= family_fp(m, args0, f));
            assert(footprint(m, args1, a) =~= family_fp(m, args1, f));
            assert(guard_bytes(args0, a) =~= family_guards(args0, f));
            assert(guard_bytes(args1, a) =~= family_guards(args1, f));
        },
        MemAssert::Apart { left, right } => {
            lemma_family_agree(args0, args1, left, a);
            lemma_family_agree(args0, args1, right, a);
            lemma_family_sets(m, args0, args1, left);
            lemma_family_sets(m, args0, args1, right);
            assert(footprint(m, args0, a) =~= family_fp(m, args0, left).union(
                family_fp(m, args0, right),
            ));
            assert(footprint(m, args1, a) =~= family_fp(m, args1, left).union(
                family_fp(m, args1, right),
            ));
            assert(guard_bytes(args0, a) =~= family_guards(args0, left).union(
                family_guards(args0, right),
            ));
            assert(guard_bytes(args1, a) =~= family_guards(args1, left).union(
                family_guards(args1, right),
            ));
        },
        MemAssert::Stores { .. } => {},
    }
}

/// Agreement on what a fact mentions is transitive.
pub(crate) proof fn lemma_args_agree_trans(a: MemAssert, args0: Args, args1: Args, args2: Args)
    requires
        args_agree_for(a, args0, args1),
        args_agree_for(a, args1, args2),
    ensures
        args_agree_for(a, args0, args2),
{
}

} // verus!
