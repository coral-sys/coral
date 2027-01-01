//! **Whether each clamp's result, and all that is made of it, has one reader**
//! ([`Module::clamps_have_one_reader`]), in checked code.
//!
//! Two lines that read one value may each find an integer of their own where nothing is said of it
//! ([`crate::meaning::lines_say`]). A clamp of such a value gives an integer that is known, within
//! its bounds, and the lines give all its readers the same one. A compiler that works the clamp out
//! twice, from a float that it rounds in two ways, may show two readers two integers. Where each
//! value on the way from the clamp to the output has one reader, nobody can see the difference.
use crate::builder::refuse;
use crate::ir::{Module, Operation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Instruction;
#[cfg(verus_keep_ghost)]
use crate::meaning::lines_say::*;
use crate::why::EmitError;
use vstd::prelude::*;

verus! {

/// One value more in a list.
proof fn lemma_one_more(vs: Seq<Val>, j: int, v: int)
    requires
        0 <= j < vs.len(),
    ensures
        times_in(vs.take(j + 1), v) == times_in(vs.take(j), v) + if vs[j].0 == v {
            1nat
        } else {
            0nat
        },
{
    assert(vs.take(j + 1).drop_last() =~= vs.take(j));
    assert(vs.take(j + 1).last() == vs[j]);
}

/// A list of values below `n` has none from there on.
proof fn lemma_none_beyond(vs: Seq<Val>, n: nat, v: int)
    requires
        forall|j: int| 0 <= j < vs.len() ==> (#[trigger] vs[j]).0 < n,
        n <= v,
    ensures
        times_in(vs, v) == 0,
    decreases vs.len(),
{
    if vs.len() > 0 {
        let front = vs.drop_last();
        assert forall|j: int| 0 <= j < front.len() implies (#[trigger] front[j]).0 < n by {
            assert(front[j] == vs[j]);
        }
        lemma_none_beyond(front, n, v);
        assert(vs.last() == vs[vs.len() - 1]);
    }
}

/// One step more.
proof fn lemma_one_step_more(steps: Seq<Instruction>, s: int, v: int)
    requires
        0 <= s < steps.len(),
    ensures
        times_read(steps.take(s + 1), v) == times_read(steps.take(s), v) + times_in(
            steps[s].operands@,
            v,
        ),
{
    assert(steps.take(s + 1).drop_last() =~= steps.take(s));
    assert(steps.take(s + 1).last() == steps[s]);
}

/// What is known of the readers so far: of a value on the way whether it was read, and that none
/// was read twice; and nobody read a value that is not made yet.
spec fn counted(on: Seq<bool>, read: Seq<bool>, times: spec_fn(int) -> nat) -> bool {
    &&& on.len() == read.len()
    &&& forall|v: int|
        0 <= v < on.len() && #[trigger] on[v] ==> times(v) == if read[v] {
            1nat
        } else {
            0nat
        }
    &&& forall|v: int| on.len() <= v ==> #[trigger] times(v) == 0
}

/// Notes that the values `vs` are read once more. Returns whether one of them is on the way.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
fn note_reads(
    vs: &[Val],
    on: &Vec<bool>,
    read: &mut Vec<bool>,
    before: Ghost<spec_fn(int) -> nat>,
) -> (r: Result<bool, EmitError>)
    requires
        counted(on@, old(read)@, before@),
    ensures
        r matches Ok(any) ==> {
            &&& counted(on@, final(read)@, |v: int| before@(v) + times_in(vs@, v))
            &&& any == exists|j: int| 0 <= j < vs@.len() && #[trigger] on@[vs@[j].0 as int]
            &&& forall|j: int| 0 <= j < vs@.len() ==> (#[trigger] vs@[j]).0 < on@.len()
        },
{
    let mut any = false;
    let mut j: usize = 0;
    proof {
        assert(vs@.take(0) =~= Seq::<Val>::empty());
        assert forall|v: int| #[trigger] times_in(vs@.take(0), v) == 0 by {}
    }
    while j < vs.len()
        invariant
            j <= vs@.len() && on@.len() == read@.len(),
            forall|v: int|
                0 <= v < on@.len() && #[trigger] on@[v] ==> before@(v) + times_in(
                    vs@.take(j as int),
                    v,
                ) == if read@[v] {
                    1nat
                } else {
                    0nat
                },
            forall|v: int| on@.len() <= v ==> #[trigger] before@(v) == 0,
            any == exists|i: int| 0 <= i < j && #[trigger] on@[vs@[i].0 as int],
            forall|i: int| 0 <= i < j ==> (#[trigger] vs@[i]).0 < on@.len(),
        decreases vs@.len() - j,
    {
        let v = vs[j].0 as usize;
        if v >= on.len() {
            return refuse("clamp", "a step reads a value that no step before it makes");
        }
        proof {
            assert forall|u: int| #[trigger]
                times_in(vs@.take(j as int + 1), u) == times_in(vs@.take(j as int), u)
                    + if vs@[j as int].0 == u {
                    1nat
                } else {
                    0nat
                } by {
                lemma_one_more(vs@, j as int, u);
            }
        }
        if on[v] {
            if read[v] {
                return refuse(
                    "clamp",
                    "a value made of a clamp's result has two readers, which may find two integers",
                );
            }
            read.set(v, true);
            any = true;
            assert(on@[vs@[j as int].0 as int]);
        }
        j += 1;
    }
    proof {
        assert(vs@.take(vs@.len() as int) =~= vs@);
        assert forall|v: int| on@.len() <= v implies #[trigger] times_in(vs@, v) == 0 by {
            lemma_none_beyond(vs@, on@.len(), v);
        }
    }
    Ok(any)
}

impl Module {
    /// Each clamp's result, and each value made of it, is read once in all, outputs counted.
    ///
    /// # Errors
    /// One of them has two readers, or none.
    pub fn clamps_have_one_reader(&self) -> (r: Result<(), EmitError>)
        ensures
            r is Ok ==> clamps_read_once(*self),
    {
        let mut on: Vec<bool> = Vec::new();
        let mut read: Vec<bool> = Vec::new();
        let ghost n = self.inputs@.len();
        while on.len() < self.inputs.len()
            invariant
                on@.len() <= n && n == self.inputs@.len(),
                on@ =~= Seq::new(on@.len(), |v: int| false),
                read@ =~= Seq::new(on@.len(), |v: int| false),
            decreases n - on@.len(),
        {
            on.push(false);
            read.push(false);
        }
        let ghost mut times = |v: int| 0nat;
        let mut s: usize = 0;
        proof {
            assert(self.steps@.take(0) =~= Seq::<Instruction>::empty());
            reveal_with_fuel(from_clamps, 1);
            assert(on@ =~= from_clamps(n, self.steps@.take(0)));
        }
        while s < self.steps.len()
            invariant
                s <= self.steps@.len() && n == self.inputs@.len(),
                on@ == from_clamps(n, self.steps@.take(s as int)),
                counted(on@, read@, times),
                forall|v: int| #[trigger] times(v) == times_read(self.steps@.take(s as int), v),
            decreases self.steps@.len() - s,
        {
            let step = &self.steps[s];
            let any = note_reads(step.operands.as_slice(), &on, &mut read, Ghost(times))?;
            let own = any || matches!(step.op, Operation::Clamp { .. });
            let ghost was = on@;
            let ghost then = |v: int| times(v) + times_in(step.operands@, v);
            let mut k: usize = 0;
            while k < step.results.len()
                invariant
                    k <= step.results@.len(),
                    on@ == was + Seq::new(k as nat, |i: int| own),
                    counted(on@, read@, then),
                decreases step.results@.len() - k,
            {
                on.push(own);
                read.push(false);
                k += 1;
                assert(on@ =~= was + Seq::new(k as nat, |i: int| own));
            }
            proof {
                let next = self.steps@.take(s as int + 1);
                assert(next.drop_last() =~= self.steps@.take(s as int));
                assert(next.last() == self.steps@[s as int]);
                reveal_with_fuel(from_clamps, 1);
                assert(on@ =~= from_clamps(n, next));
                assert forall|v: int| #[trigger] then(v) == times_read(next, v) by {
                    lemma_one_step_more(self.steps@, s as int, v);
                    assert(times(v) == times_read(self.steps@.take(s as int), v));
                }
                times = then;
            }
            s += 1;
        }
        proof {
            assert(self.steps@.take(s as int) =~= self.steps@);
        }
        let _ = note_reads(self.outputs.as_slice(), &on, &mut read, Ghost(times))?;
        let ghost all = |v: int| times(v) + times_in(self.outputs@, v);
        let mut v: usize = 0;
        while v < on.len()
            invariant
                v <= on@.len() && counted(on@, read@, all),
                forall|u: int| 0 <= u < v && #[trigger] on@[u] ==> all(u) == 1,
            decreases on@.len() - v,
        {
            if on[v] && !read[v] {
                return refuse("clamp", "a value made of a clamp's result that nobody reads");
            }
            v += 1;
        }
        proof {
            assert forall|u: int|
                0 <= u < on@.len() && #[trigger] from_clamps(n, self.steps@)[u] implies times_read(
                self.steps@,
                u,
            ) + times_in(self.outputs@, u) == 1 by {
                assert(on@[u] && all(u) == 1);
                assert(times(u) == times_read(self.steps@, u));
            }
            reveal(clamps_read_once);
        }
        Ok(())
    }
}

} // verus!
