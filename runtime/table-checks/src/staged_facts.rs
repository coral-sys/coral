//! **Do the words that the engine is about to stage meet the plan's facts?** An upload unit
//! promises integer facts about the tables it writes: a count is in range, live pages are distinct,
//! a pick points at a live step. The kernels after it rely on them. The engine fills the tables, so
//! it checks the facts itself, on the bytes in the staging slot, before anything is submitted. A
//! false fact refuses the record by name. A record's own uploads are checked by `check_uploads`
//! (`record_uploads`), which names no memory; [`facts_hold`] speaks of one upload's memories.
//!
//! A fact that held before the upload and bounds one word of a table is checked on the staged words
//! alone ([`Upload::before`]), so a table that stays on the device costs what an update writes, not
//! what it holds.
//!
//! A fact that reads a word this upload does not stage, such as a page of the table that stays on
//! the device, is not decided by the staged words. It passes only where the engine lists a proof of
//! it ([`Upload::needs_proof`]). The evaluation finds such a word, so nothing depends on which
//! table the plan calls persistent.
//!
//! An upload's word equality (the plan verifier's `words_equal`: its device buffer's words are its
//! slot's words) is decided by the two buffers' staged tables at byte 0, compared byte by byte, not
//! evaluated word by word ([`equal`]).
//!
//! The check follows the plan's own data and knows no table by name. Any other fact costs one
//! evaluation of its terms for each point of its box, and allocates nothing once [`FactScratch`]
//! has grown to the largest value it met. For an `AllHold` over two coordinates or more, the values
//! of the last coordinate that the guards rule out are skipped (`last_room`). One over two
//! coordinates whose guards rule out only values of the first is rewritten with the two exchanged,
//! and checked in that form (`turned`).
use coral_plan_ir::data::{AffineData, AssertData, LinearData};
use coral_spec::execution::memory::{Args, Mem, Point};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::data::{affines_den, linears_den},
    coral_spec::model::eval::{CodecEnv, Env},
    coral_spec::execution::memory::{
        addr_plus, agree_on, byte_range, eval_affine, eval_linear, guards_defined, guards_hold,
        holds, in_box, Addr, BufferId, Linear, Names,
    },
    coral_plan_analysis::args::{ints_den, pt_den},
    eval::{extends, lemma_linear_ints, lemma_linear_prefix},
};
use eval::{evaluate_affine, evaluate_guards, evaluate_linear};
pub use eval::StagedTable;
#[cfg(verus_keep_ghost)]
pub use eval::{byte_in, lemma_table_in, params_are, staged_in, table_in};
#[cfg(verus_keep_ghost)]
pub use carried::{carries, lemma_carries};

pub mod apart_kv;
pub mod carried;
pub mod cell_facts;
pub mod elems;
pub mod record_aux_inputs;
pub mod equal;
pub mod exit_lens;
pub mod fact_renamed;
mod eval;
mod last_room;
mod runs;
mod turned;
mod two_families;
use runs::RunWords;
pub mod block_table;
pub mod device_table;
pub mod kept_block;
pub mod leaves;
pub mod unit_rows;
pub mod value_list;
pub mod record_keys;
pub mod record_leaves;
pub mod opened;
pub mod page_words;
pub mod cells_given;
pub mod owned_rows;
pub mod rows_most;
pub mod record_cells;
pub mod record_check;
pub mod record_exits;
pub mod record_feed;
pub mod record_states;
pub mod record_group;
pub mod table_open;
pub mod table_runs;
pub mod table_of;
pub mod table_words;
pub mod copy_chains;
pub mod record_open;
pub mod record_open_aux_inputs;
pub mod record_open_groups;
pub mod record_open_feed;
pub mod record_open_backs;
pub mod record_open_stores;
pub mod record_params;
pub mod record_picks;
pub mod record_uploads;
pub mod rows_param;
pub mod whole_write;
pub mod written;
// How a plan's inbox block is written.
pub mod last_record;
pub mod record_build;
mod record_reads;
pub mod record_group_lists;
pub mod record_numbers;
pub mod row_lists;
mod record_run_facts;
pub mod record_window;
pub mod record_write_leaves;
pub mod record_write_beside;
pub mod record_write_runs;
pub mod record_write_states;
pub mod record_writer;
#[cfg(test)]
mod cell_tests;
#[cfg(test)]
mod apart_kv_tests;
#[cfg(test)]
mod leaves_tests;
#[cfg(test)]
mod last_record_tests;
#[cfg(test)]
mod record_group_tests;
#[cfg(test)]
mod request_slot_lists_tests;
#[cfg(test)]
mod record_window_tests;
#[cfg(test)]
mod tests;

verus! {

/// Why a fact does not hold of the staged words.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FactCause {
    /// Its conclusion is negative at the point.
    False,
    /// A term has no value there: a parameter that is not given, or a sum past 64 bits.
    NoValue,
    /// The point has the value of an earlier point; or, in the second family of an `Apart` fact,
    /// that of a point of the first.
    Repeated,
    /// A value to be distinct is negative or past [`VALUE_CAP`].
    Value,
    /// It is not a fact about integers.
    NotInteger,
    /// Only a proof can give the fact, and the engine did not list one ([`Upload::needs_proof`]):
    /// it reads a word that this upload does not stage, at the point named, or it is an `Apart`
    /// fact with a family of more than one coordinate, which is not evaluated.
    NotProved,
}

/// The fact that does not hold, and the point where it fails.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FactFault {
    /// Its index in the list.
    pub fact: usize,
    /// The point, one number a coordinate; for a fact checked on the staged words alone, the word's
    /// index in its buffer.
    pub point: Vec<i64>,
    /// Why.
    pub cause: FactCause,
}

/// Values that must be distinct lie below this: one byte of scratch each.
pub const VALUE_CAP: i64 = 0x400_0000;

/// An upload about to be submitted: what the check reads, and what it is about.
pub struct Upload<'a> {
    /// The record's parameters, by number.
    pub params: &'a [i64],
    /// The staged bytes.
    pub tables: &'a [StagedTable<'a>],
    /// The unit's integer facts at its start (`int_pre`).
    pub before: &'a [AssertData],
    /// The positions of the facts that the engine proves of this very upload: a fact over a table
    /// that stays on the device and is not staged whole here, or a cache write's `Apart` fact. A
    /// listed fact whose words are all staged is evaluated all the same, so the list switches no
    /// check off.
    pub needs_proof: &'a [usize],
    /// Memory when the upload starts.
    pub start: Ghost<Mem>,
    /// Memory when it ends: any that has the staged bytes and is `start` everywhere else.
    pub end: Ghost<Mem>,
    /// The record's arguments.
    pub args: Ghost<Args>,
}

impl Upload<'_> {
    /// **What the caller owes**: the parameters are the record's, the upload changes memory to the
    /// staged bytes and nowhere else, and the facts of its start hold there.
    // verus-lint: allow(no-new-open-spec): the caller's obligations, each opaque in itself
    pub open spec fn wf(self) -> bool {
        &&& params_are(self.params@, self.args@)
        &&& uploaded(self.start@, self.end@, self.args@, self.tables@)
        &&& facts_in(self.start@, self.args@, self.before@)
    }
}

/// `end` has the staged bytes at the tables' places and is `start` everywhere else.
#[verifier::opaque]
pub open spec fn uploaded(start: Mem, end: Mem, args: Args, tables: Seq<StagedTable>) -> bool {
    staged_in(end, args, tables) && agree_on(start, end, staged_bytes(args, tables).complement())
}

/// The facts at the listed positions hold when this upload ends: a proof about these tables and
/// this record's arguments, not about a fact of the same shape.
// verus-lint: allow(no-new-open-spec): what the caller owes for each listed position
#[verifier::opaque]
pub open spec fn proved_in(facts: Seq<AssertData>, up: Upload) -> bool {
    forall|i: int|
        0 <= i < facts.len() && up.needs_proof@.contains(i as usize) ==> fact_in(
            up.end@,
            up.args@,
            #[trigger] facts[i],
        )
}

/// Memory `m` satisfies every fact of the list.
#[verifier::opaque]
pub open spec fn facts_in(m: Mem, args: Args, facts: Seq<AssertData>) -> bool {
    forall|i: int| 0 <= i < facts.len() ==> fact_in(m, args, #[trigger] facts[i])
}

/// The addresses of the staged bytes.
#[verifier::opaque]
pub open spec fn staged_bytes(args: Args, tables: Seq<StagedTable>) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|t: int|
                0 <= t < tables.len() && #[trigger] table_range(args, tables[t]).contains(x),
    )
}

/// The addresses of one table's bytes.
// verus-lint: allow(no-new-open-spec): one table's part of the opaque `staged_bytes`
pub open spec fn table_range(args: Args, t: StagedTable) -> ISet<Addr> {
    byte_range(addr_plus(args.base[BufferId(t.buffer.0 as nat)], t.offset as int), t.bytes@.len())
}

/// Memory the check reuses from one record to the next.
pub struct FactScratch {
    /// The point being looked at.
    point: Vec<i64>,
    /// `seen[v]`: an earlier point of the fact, or of its first family, has value `v`.
    seen: Vec<bool>,
    /// The values set in `seen`, to clear it.
    set: Vec<usize>,
    /// The words of the run being looked at.
    words: RunWords,
}

impl FactScratch {
    /// Empty scratch.
    pub fn new() -> Self {
        FactScratch { point: Vec::new(), seen: Vec::new(), set: Vec::new(), words: RunWords::new() }
    }

    /// No point, no mark.
    fn clear(&mut self)
        ensures
            final(self).point@.len() == 0,
    {
        while let Some(at) = self.set.pop()
            decreases self.set@.len(),
        {
            if at < self.seen.len() {
                self.seen[at] = false;
            }
        }
        self.point.clear();
    }
}

/// What the walk of a `Distinct` box knows so far: the points done, and the value of each (none
/// where its guards fail).
type Known = (ISet<Point>, Map<Point, Option<int>>);

/// One fact's box, guards and term, with the parameters and staged tables that it is checked on.
struct FactBox<'a> {
    bounds: &'a [LinearData],
    guards: &'a [AffineData],
    term: &'a AffineData,
    params: &'a [i64],
    tables: &'a [StagedTable<'a>],
}

/// Marks `v`, unless it is marked.
fn mark(v: i64, seen: &mut Vec<bool>, set: &mut Vec<usize>) -> (r: Result<(), FactCause>)
    ensures
        old(seen)@.len() <= final(seen)@.len(),
        forall|i: int| 0 <= i < old(seen)@.len() && old(seen)@[i] ==> #[trigger] final(seen)@[i],
        r is Ok ==> 0 <= v < final(seen)@.len() && final(seen)@[v as int] && !(v < old(seen)@.len()
            && old(seen)@[v as int]),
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
            forall|i: int| old(seen)@.len() <= i < seen@.len() ==> !seen@[i],
        decreases at + 1 - seen@.len(),
    {
        seen.push(false);
    }
    if seen[at] {
        return Err(FactCause::Repeated);
    }
    seen[at] = true;
    set.push(at);
    Ok(())
}

impl FactBox<'_> {
    /// The arguments that the parameters give, with no buffer: the box is read there. All arguments
    /// with these parameters read the same box (`lemma_box_ints`).
    spec fn param_only_args(self) -> Args {
        Args { ints: ints_den(self.params@), base: IMap::empty() }
    }

    /// The memories and arguments the check speaks of: they hold the staged tables and give the
    /// record's parameters.
    spec fn ok(self, m: Mem, args: Args) -> bool {
        staged_in(m, args, self.tables@) && params_are(self.params@, args)
    }

    /// `q` is a point of the box.
    spec fn boxed(self, q: Point) -> bool {
        in_box(self.param_only_args(), q, self.bounds@.len(), linears_den(self.bounds@))
    }

    /// At `q`, in every memory the check speaks of, the guards evaluate, and where they hold the
    /// term is at least 0.
    #[verifier::opaque]
    spec fn point_ok(self, q: Point) -> bool {
        forall|m: Mem, args: Args| #[trigger]
            self.ok(m, args) ==> guards_defined(m, args, q, affines_den(self.guards@)) && (
            guards_hold(m, args, q, affines_den(self.guards@)) ==> eval_affine(
                m,
                args,
                q,
                self.term.den(),
            ) is Some && eval_affine(m, args, q, self.term.den())->Some_0 >= 0)
    }

    /// At `q`, in every memory the check speaks of, the guards evaluate, they hold exactly when `o`
    /// is a value, and the term is that value.
    #[verifier::opaque]
    spec fn point_val(self, q: Point, o: Option<int>) -> bool {
        forall|m: Mem, args: Args| #[trigger]
            self.ok(m, args) ==> guards_defined(m, args, q, affines_den(self.guards@)) && (
            guards_hold(m, args, q, affines_den(self.guards@)) == o is Some) && (o is Some
                ==> eval_affine(m, args, q, self.term.den()) == o)
    }

    /// The bound of the next coordinate, or `Err` if the terms give none.
    fn next_bound(&self, pt: &Vec<i64>) -> (r: Result<i64, FactCause>)
        requires
            pt@.len() < self.bounds@.len(),
        ensures
            r matches Ok(b) ==> forall|q: Point| #[trigger]
                self.boxed(q) && extends(q, pt_den(pt@)) ==> 0 <= q[pt@.len() as int] < b,
    {
        let k = pt.len();
        match evaluate_linear(&self.bounds[k], self.params, pt.as_slice()) {
            Some(b) => {
                proof {
                    reveal(params_are);
                    assert(params_are(self.params@, self.param_only_args()));
                    let ds = linears_den(self.bounds@);
                    assert(ds[k as int] == self.bounds@[k as int].den());
                    assert forall|q: Point| #[trigger]
                        self.boxed(q) && extends(q, pt_den(pt@)) implies 0 <= q[k as int] < b by {
                        lemma_linear_prefix(self.param_only_args(), pt_den(pt@), q, ds[k as int]);
                        assert(eval_linear(self.param_only_args(), q, ds[k as int]) == Some(
                            b as int,
                        ));
                    }
                }
                Ok(b)
            },
            None => Err(FactCause::NoValue),
        }
    }

    /// **Every point of the box that starts with `pt` satisfies the conclusion**, or the first that
    /// does not, left in `pt`.
    fn check_points_from(&self, pt: &mut Vec<i64>) -> (r: Result<(), FactCause>)
        requires
            old(pt)@.len() <= self.bounds@.len(),
        ensures
            r is Ok ==> final(pt)@ == old(pt)@,
            r is Ok ==> forall|q: Point| #[trigger]
                self.boxed(q) && extends(q, pt_den(old(pt)@)) ==> self.point_ok(q),
        decreases self.bounds@.len() - old(pt)@.len(),
    {
        let ghost p0 = pt@;
        if pt.len() == self.bounds.len() {
            let live = evaluate_guards(self.guards, self.params, pt.as_slice(), self.tables)?;
            if live {
                let x = evaluate_affine(self.term, self.params, pt.as_slice(), self.tables)?;
                if x < 0 {
                    return Err(FactCause::False);
                }
            }
            proof {
                reveal(FactBox::point_ok);
                assert forall|q: Point| #[trigger]
                    self.boxed(q) && extends(q, pt_den(p0)) implies self.point_ok(q) by {
                    assert(q =~= pt_den(p0));
                }
            }
            return Ok(());
        }
        let b = self.next_bound(pt)?;
        let last = !pt.is_empty() && pt.len() + 1 == self.bounds.len() && !self.guards.is_empty();
        let (from, to) = if last {
            self.room(pt, b)
        } else {
            (0, b)
        };
        let ghost left = |v: int| 0 <= v < b && !(from <= v < to);
        proof {
            assert forall|q: Point| #[trigger]
                self.boxed(q) && extends(q, pt_den(p0)) && left(
                    q[p0.len() as int],
                ) implies self.point_ok(q) by {
                self.lemma_outside(pt_den(p0), b as int, (from, to), q);
            }
        }
        let mut v: i64 = from;
        while v < to
            invariant
                0 <= from <= v && to <= b,
                pt@ == p0,
                p0 == old(pt)@,
                p0.len() < self.bounds@.len(),
                forall|q: Point| #[trigger]
                    self.boxed(q) && extends(q, pt_den(p0)) && from <= q[p0.len() as int] < v
                        ==> self.point_ok(q),
            decreases to - v,
        {
            pt.push(v);
            self.check_points_from(pt)?;
            let _ = pt.pop();
            assert(pt@ =~= p0);
            assert forall|q: Point| #[trigger]
                self.boxed(q) && extends(q, pt_den(p0)) && from <= q[p0.len() as int] < v
                    + 1 implies self.point_ok(q) by {
                if q[p0.len() as int] == v {
                    assert(extends(q, pt_den(p0.push(v))));
                }
            }
            v += 1;
        }
        proof {
            assert forall|q: Point| #[trigger]
                self.boxed(q) && extends(q, pt_den(p0)) implies self.point_ok(q) by {
                assert(0 <= q[p0.len() as int] < b);
                assert(left(q[p0.len() as int]) || from <= q[p0.len() as int] < v);
            }
        }
        Ok(())
    }

    /// What is known of the points `done`: each has its value in `vals` (none where its guards
    /// fail), a value is marked in `seen`, and no two of them share a value.
    spec fn apart(self, done: ISet<Point>, vals: Map<Point, Option<int>>, seen: Seq<bool>) -> bool {
        &&& forall|q: Point| #[trigger]
            done.contains(q) ==> vals.contains_key(q) && self.point_val(q, vals[q]) && (
            vals[q] is Some ==> 0 <= vals[q]->Some_0 < seen.len() && seen[vals[q]->Some_0])
        &&& forall|q1: Point, q2: Point| #[trigger]
            done.contains(q1) && #[trigger] done.contains(q2) && q1 != q2 && vals[q1] is Some
                && vals[q2] is Some ==> vals[q1] != vals[q2]
    }

    /// **No two live points of the box that start with `pt`, or of `done`, share a value**, or the
    /// first that does, left in `pt`. `st` is `done` and the values known so far.
    fn all_apart(
        &self,
        pt: &mut Vec<i64>,
        seen: &mut Vec<bool>,
        set: &mut Vec<usize>,
        st: Ghost<Known>,
    ) -> (r: Result<Ghost<Known>, FactCause>)
        requires
            old(pt)@.len() <= self.bounds@.len(),
            self.apart(st@.0, st@.1, old(seen)@),
            forall|q: Point| #[trigger] st@.0.contains(q) ==> !extends(q, pt_den(old(pt)@)),
        ensures
            r is Ok ==> final(pt)@ == old(pt)@,
            r matches Ok(d) ==> self.apart(d@.0, d@.1, final(seen)@) && forall|q: Point| #[trigger]
                d@.0.contains(q) <==> st@.0.contains(q) || (self.boxed(q) && extends(
                    q,
                    pt_den(old(pt)@),
                )),
        decreases self.bounds@.len() - old(pt)@.len(),
    {
        let ghost p0 = pt@;
        let ghost done = st@.0;
        let ghost vals = st@.1;
        if pt.len() == self.bounds.len() {
            let ghost p = pt_den(p0);
            let live = evaluate_guards(self.guards, self.params, pt.as_slice(), self.tables)?;
            let ghost mut o: Option<int> = None;
            if live {
                let v = evaluate_affine(self.term, self.params, pt.as_slice(), self.tables)?;
                mark(v, seen, set)?;
                proof {
                    o = Some(v as int);
                }
            }
            proof {
                reveal(FactBox::point_val);
                assert(self.point_val(p, o));
            }
            let ghost e = ISet::new(
                |q: Point| done.contains(q) || (self.boxed(q) && extends(q, p)),
            );
            let ghost vals2 = vals.insert(p, o);
            assert forall|q: Point| #[trigger] self.boxed(q) && extends(q, p) implies q == p by {
                assert(q =~= p);
            }
            assert(!done.contains(p)) by {
                if done.contains(p) {
                    assert(extends(p, pt_den(p0)));
                }
            }
            assert forall|q: Point| #[trigger] done.contains(q) implies vals2[q] == vals[q] by {}
            assert(self.apart(e, vals2, seen@));
            return Ok(Ghost((e, vals2)));
        }
        let b = self.next_bound(pt)?;
        let ghost mut d = done;
        let ghost mut ds = vals;
        let mut v: i64 = 0;
        while v < b
            invariant
                0 <= v,
                pt@ == p0,
                p0 == old(pt)@,
                p0.len() < self.bounds@.len(),
                done == st@.0,
                self.apart(d, ds, seen@),
                forall|q: Point| #[trigger] done.contains(q) ==> !extends(q, pt_den(p0)),
                forall|q: Point| #[trigger]
                    d.contains(q) <==> done.contains(q) || (self.boxed(q) && extends(q, pt_den(p0))
                        && q[p0.len() as int] < v),
            decreases b - v,
        {
            pt.push(v);
            assert forall|q: Point| #[trigger] d.contains(q) implies !extends(q, pt_den(pt@)) by {
                if extends(q, pt_den(pt@)) {
                    assert(pt_den(pt@)[p0.len() as int] == v);
                    assert forall|k: int| 0 <= k < p0.len() implies q[k] == pt_den(p0)[k] by {
                        assert(pt_den(pt@)[k] == pt_den(p0)[k]);
                    }
                }
            }
            let ghost p1 = pt@;
            match self.all_apart(pt, seen, set, Ghost((d, ds))) {
                Ok(e) => {
                    proof {
                        d = e@.0;
                        ds = e@.1;
                    }
                },
                Err(e) => return Err(e),
            }
            let _ = pt.pop();
            assert(pt@ =~= p0);
            assert forall|q: Point| #[trigger]
                d.contains(q) <==> done.contains(q) || (self.boxed(q) && extends(q, pt_den(p0))
                    && q[p0.len() as int] < v + 1) by {
                assert(p1 == p0.push(v));
                if extends(q, pt_den(p1)) {
                    assert(pt_den(p1)[p0.len() as int] == v);
                    assert forall|k: int| 0 <= k < p0.len() implies q[k] == pt_den(p0)[k] by {
                        assert(pt_den(p1)[k] == pt_den(p0)[k]);
                    }
                }
                if self.boxed(q) && extends(q, pt_den(p0)) && q[p0.len() as int] == v {
                    assert(extends(q, pt_den(p1)));
                }
            }
            v += 1;
        }
        proof {
            assert forall|q: Point| #[trigger]
                d.contains(q) <==> done.contains(q) || (self.boxed(q) && extends(
                    q,
                    pt_den(p0),
                )) by {}
        }
        Ok(Ghost((d, ds)))
    }
}

/// The box read under arguments with the same parameters is the same box.
proof fn lemma_box_ints(a1: Args, a2: Args, q: Point, n: nat, bs: Seq<Linear>)
    requires
        a1.ints == a2.ints,
    ensures
        in_box(a1, q, n, bs) == in_box(a2, q, n, bs),
{
    assert forall|k: int| 0 <= k < bs.len() implies eval_linear(a1, q, bs[k]) == eval_linear(
        a2,
        q,
        bs[k],
    ) by {
        lemma_linear_ints(a1, a2, q, bs[k]);
    }
}

/// Memory `m` satisfies `fact`, whatever the names and the weights are.
#[verifier::opaque]
pub open spec fn fact_in(m: Mem, args: Args, fact: AssertData) -> bool {
    forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, fact.den(), env)
}

/// An integer fact that holds under some names and weights holds under all.
pub proof fn lemma_fact_in(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    fact: AssertData,
    env: Env,
)
    requires
        holds(cx, m, args, names, fact.den(), env),
        !(fact is Stores),
    ensures
        fact_in(m, args, fact),
{
    reveal(fact_in);
    reveal(AssertData::den);
}

/// An `AllHold` fact, evaluated at every point of its box in the order of its coordinates. A point
/// where it does not hold is left in `pt`, which is empty before.
fn box_holds(fact: &AssertData, params: &[i64], tables: &[StagedTable], pt: &mut Vec<i64>) -> (r:
    Result<(), FactCause>)
    requires
        old(pt)@.len() == 0,
    ensures
        r is Ok ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> fact_in(m, args, *fact),
{
    let (rank, bounds, guards, conclusion) = match fact {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return Err(FactCause::NotInteger),
    };
    if *rank != bounds.len() as u64 {
        return Err(FactCause::NoValue);
    }
    let ghost none = pt_den(Seq::<i64>::empty());
    let range = FactBox {
        bounds: bounds.as_slice(),
        guards: guards.as_slice(),
        term: conclusion,
        params,
        tables,
    };
    assert(pt@ =~= Seq::<i64>::empty());
    let r = range.check_points_from(pt);
    proof {
        if r is Ok {
            assert forall|m: Mem, args: Args| #[trigger]
                staged_in(m, args, tables@) && params_are(params@, args) implies fact_in(
                m,
                args,
                *fact,
            ) by {
                lemma_all_hold_fact(range, *fact, m, args);
            }
        }
    }
    r
}

/// One fact, evaluated at every point of its box: it then holds in every memory that holds the
/// staged tables, under all arguments with these parameters.
fn fact_holds(
    fact: &AssertData,
    params: &[i64],
    tables: &[StagedTable],
    scratch: &mut FactScratch,
) -> (r: Result<(), FactCause>)
    ensures
        r is Ok ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> fact_in(m, args, *fact),
{
    scratch.clear();
    let ghost none = pt_den(Seq::<i64>::empty());
    match fact {
        AssertData::AllHold { .. } => {
            let Some(x) = turned::exchange_coordinates(fact) else {
                return box_holds(fact, params, tables, &mut scratch.point);
            };
            let r = box_holds(&x, params, tables, &mut scratch.point);
            if r.is_err() && scratch.point.len() == 2 {
                // The point in the order of the fact's own coordinates.
                let (first, last) = (scratch.point[1], scratch.point[0]);
                scratch.point.clear();
                scratch.point.push(first);
                scratch.point.push(last);
            }
            proof {
                if r is Ok {
                    assert forall|m: Mem, args: Args| #[trigger]
                        staged_in(m, args, tables@) && params_are(params@, args) implies fact_in(
                        m,
                        args,
                        *fact,
                    ) by {
                        turned::lemma_turned(*fact, x, m, args);
                    }
                }
            }
            r
        },
        AssertData::Apart { left, right } => two_families::apart_holds(
            left,
            right,
            params,
            tables,
            &mut scratch.point,
            &mut scratch.seen,
            &mut scratch.set,
        ),
        AssertData::Distinct { rank, bounds, guards, value } => {
            if *rank != bounds.len() as u64 {
                return Err(FactCause::NoValue);
            }
            let range = FactBox {
                bounds: bounds.as_slice(),
                guards: guards.as_slice(),
                term: value,
                params,
                tables,
            };
            let r = range.all_apart(
                &mut scratch.point,
                &mut scratch.seen,
                &mut scratch.set,
                Ghost((ISet::empty(), Map::empty())),
            );
            match r {
                Ok(d) => {
                    proof {
                        assert forall|m: Mem, args: Args| #[trigger]
                            staged_in(m, args, tables@) && params_are(
                                params@,
                                args,
                            ) implies fact_in(m, args, *fact) by {
                            lemma_all_apart_fact(range, *fact, m, args, d@.0, d@.1, scratch.seen@);
                        }
                    }
                    Ok(())
                },
                Err(e) => Err(e),
            }
        },
        AssertData::Stores { .. } => Err(FactCause::NotInteger),
    }
}

/// Every point of an `AllHold`'s box is `point_ok`: the fact holds in each memory the check speaks
/// of.
proof fn lemma_all_hold_fact(range: FactBox, fact: AssertData, m: Mem, args: Args)
    requires
        fact matches AssertData::AllHold { rank, bounds, guards, conclusion } && rank
            == bounds@.len() && range.bounds@ == bounds@ && range.guards@ == guards@ && *range.term
            == conclusion,
        forall|q: Point| #[trigger]
            range.boxed(q) && extends(q, pt_den(Seq::<i64>::empty())) ==> range.point_ok(q),
        range.ok(m, args),
    ensures
        fact_in(m, args, fact),
{
    reveal(fact_in);
    reveal(AssertData::den);
    reveal(params_are);
    reveal(FactBox::point_ok);
    if let AssertData::AllHold { rank, bounds, guards, conclusion } = fact {
        assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
            holds(cx, m, args, names, fact.den(), env) by {
            assert forall|q: Point| #[trigger]
                in_box(args, q, rank as nat, linears_den(bounds@)) implies guards_defined(
                m,
                args,
                q,
                affines_den(guards@),
            ) && (guards_hold(m, args, q, affines_den(guards@)) ==> eval_affine(
                m,
                args,
                q,
                conclusion.den(),
            ) is Some && eval_affine(m, args, q, conclusion.den())->Some_0 >= 0) by {
                lemma_box_ints(args, range.param_only_args(), q, rank as nat, linears_den(bounds@));
                assert(range.boxed(q) && extends(q, pt_den(Seq::<i64>::empty())));
                assert(range.point_ok(q));
            }
        }
    }
}

/// The points of a `Distinct`'s box are `apart` with their values: the fact holds in each memory
/// the check speaks of.
proof fn lemma_all_apart_fact(
    range: FactBox,
    fact: AssertData,
    m: Mem,
    args: Args,
    d: ISet<Point>,
    vals: Map<Point, Option<int>>,
    seen: Seq<bool>,
)
    requires
        fact matches AssertData::Distinct { rank, bounds, guards, value } && rank == bounds@.len()
            && range.bounds@ == bounds@ && range.guards@ == guards@ && *range.term == value,
        range.apart(d, vals, seen),
        forall|q: Point| #[trigger]
            d.contains(q) <==> ISet::<Point>::empty().contains(q) || (range.boxed(q) && extends(
                q,
                pt_den(Seq::<i64>::empty()),
            )),
        range.ok(m, args),
    ensures
        fact_in(m, args, fact),
{
    reveal(fact_in);
    reveal(AssertData::den);
    reveal(params_are);
    reveal(FactBox::point_val);
    if let AssertData::Distinct { rank, bounds, guards, value } = fact {
        let bs = linears_den(bounds@);
        let gs = affines_den(guards@);
        assert forall|q: Point| #[trigger] in_box(args, q, rank as nat, bs) implies d.contains(
            q,
        ) by {
            lemma_box_ints(args, range.param_only_args(), q, rank as nat, bs);
            assert(range.boxed(q) && extends(q, pt_den(Seq::<i64>::empty())));
        }
        assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
            holds(cx, m, args, names, fact.den(), env) by {
            assert forall|q: Point| #[trigger]
                in_box(args, q, rank as nat, bs) implies guards_defined(m, args, q, gs) && (
            guards_hold(m, args, q, gs) ==> eval_affine(m, args, q, value.den()) is Some) by {
                assert(d.contains(q));
                assert(range.point_val(q, vals[q]));
            }
            assert forall|p1: Point, p2: Point| #[trigger]
                in_box(args, p1, rank as nat, bs) && #[trigger] in_box(args, p2, rank as nat, bs)
                    && p1 != p2 && guards_hold(m, args, p1, gs) && guards_hold(
                    m,
                    args,
                    p2,
                    gs,
                ) implies eval_affine(m, args, p1, value.den()) != eval_affine(
                m,
                args,
                p2,
                value.den(),
            ) by {
                assert(d.contains(p1) && d.contains(p2));
                assert(range.point_val(p1, vals[p1]));
                assert(range.point_val(p2, vals[p2]));
            }
        }
    }
}

/// Fact `i` passes when the engine listed it as proved, and is refused by name otherwise.
fn listed(facts: &[AssertData], i: usize, up: &Upload) -> (r: Result<(), FactCause>)
    requires
        i < facts@.len(),
        proved_in(facts@, *up),
    ensures
        r is Ok ==> fact_in(up.end@, up.args@, facts@[i as int]),
{
    let mut k: usize = 0;
    while k < up.needs_proof.len()
        invariant
            k <= up.needs_proof.len(),
            i < facts@.len(),
            proved_in(facts@, *up),
        decreases up.needs_proof.len() - k,
    {
        if up.needs_proof[k] == i {
            proof {
                reveal(proved_in);
                assert(up.needs_proof@[k as int] == i);
                assert(up.needs_proof@.contains(i));
            }
            return Ok(());
        }
        k += 1;
    }
    Err(FactCause::NotProved)
}

/// Fact `fact` holds in every memory that holds the staged `tables`, under all arguments with the
/// parameters `params`.
#[verifier::opaque]
pub closed spec fn decided(params: Seq<i64>, tables: Seq<StagedTable>, fact: AssertData) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        staged_in(m, args, tables) && params_are(params, args) ==> fact_in(m, args, fact)
}

/// What `decided` says, for one memory and arguments.
pub proof fn lemma_decided(
    params: Seq<i64>,
    tables: Seq<StagedTable>,
    fact: AssertData,
    m: Mem,
    args: Args,
)
    requires
        decided(params, tables, fact),
        staged_in(m, args, tables),
        params_are(params, args),
    ensures
        fact_in(m, args, fact),
{
    reveal(decided);
}

/// What the staged words say of one fact.
pub enum FactVerdict {
    /// It holds in every memory with the staged tables (`decided`).
    Decided,
    /// It is a fact of the unit's start that the staged words keep (`carries`): it holds at the end
    /// if it held at the start.
    Carried,
    /// The staged words do not decide it (a word this upload does not stage, or an `Apart` fact of
    /// more than one coordinate): only a proof can give it.
    NeedsProof,
}

/// **What the staged words say of `fact`**; a refusal names its cause, with the point in
/// `scratch.point`.
fn decide(
    fact: &AssertData,
    before: &[AssertData],
    params: &[i64],
    tables: &[StagedTable],
    scratch: &mut FactScratch,
) -> (r: Result<FactVerdict, FactCause>)
    ensures
        r matches Ok(FactVerdict::Decided) ==> decided(params@, tables@, *fact),
        r matches Ok(FactVerdict::Carried) ==> carries(params@, tables@, *fact) && exists|i: int|
            0 <= i < before@.len() && (#[trigger] before@[i]).den() == fact.den(),
{
    scratch.point.clear();
    if carried::known_before(fact, before) {
        match carried::carried(fact, params, tables, &mut scratch.point) {
            Some(Ok(())) => return Ok(FactVerdict::Carried),
            Some(Err(FactCause::NotProved)) => return Ok(FactVerdict::NeedsProof),
            Some(Err(e)) => return Err(e),
            None => {},
        }
    }
    // An upload's word equality, decided by its two staged tables' bytes, not word by word.

    let r = if equal::staged_equal(fact, tables) {
        Ok(())
    } else {
        scratch.clear();
        if runs::check_run_fact(
            fact,
            params,
            tables,
            &mut scratch.words,
            &mut scratch.seen,
            &mut scratch.set,
        ) {
            // A rank-1 fact over a run of indices: each word's table is found once, and each index
            // costs one load a word.
            Ok(())
        } else {
            fact_holds(fact, params, tables, scratch)
        }
    };
    match r {
        Ok(()) => {
            proof {
                reveal(decided);
            }
            Ok(FactVerdict::Decided)
        },
        Err(FactCause::NotProved) => Ok(FactVerdict::NeedsProof),
        Err(e) => Err(e),
    }
}

/// What the staged words decide of a unit's integer facts, by position: those in neither list are
/// `decided`.
pub struct UndecidedFacts {
    /// Facts of the unit's start that the staged words keep (`carries`).
    pub carried: Vec<usize>,
    /// Facts the staged words do not decide: only a proof can give them.
    pub needs_proof: Vec<usize>,
}

/// **What the staged words decide of `facts`**, with no memory named: the check that building a
/// record's block runs. `before` is the unit's facts at its start (`int_pre`), plan data. A fact
/// that the staged words break is refused by name.
pub fn facts_decided(
    facts: &[AssertData],
    before: &[AssertData],
    params: &[i64],
    tables: &[StagedTable],
    scratch: &mut FactScratch,
) -> (r: Result<UndecidedFacts, FactFault>)
    ensures
        r matches Ok(d) ==> {
            &&& forall|j: int|
                0 <= j < d.carried@.len() ==> {
                    &&& (#[trigger] d.carried@[j]) < facts@.len()
                    &&& carries(params@, tables@, facts@[d.carried@[j] as int])
                    &&& exists|k: int|
                        0 <= k < before@.len() && (#[trigger] before@[k]).den()
                            == facts@[d.carried@[j] as int].den()
                }
            &&& forall|j: int|
                0 <= j < d.needs_proof@.len() ==> (#[trigger] d.needs_proof@[j]) < facts@.len()
            &&& forall|i: int|
                0 <= i < facts@.len() && !d.carried@.contains(i as usize)
                    && !d.needs_proof@.contains(i as usize) ==> decided(
                    params@,
                    tables@,
                    #[trigger] facts@[i],
                )
        },
{
    let mut carried: Vec<usize> = Vec::new();
    let mut proved: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < facts.len()
        invariant
            i <= facts.len(),
            forall|j: int|
                0 <= j < carried@.len() ==> {
                    &&& (#[trigger] carried@[j]) < i
                    &&& carries(params@, tables@, facts@[carried@[j] as int])
                    &&& exists|k: int|
                        0 <= k < before@.len() && (#[trigger] before@[k]).den()
                            == facts@[carried@[j] as int].den()
                },
            forall|j: int| 0 <= j < proved@.len() ==> (#[trigger] proved@[j]) < i,
            forall|i2: int|
                0 <= i2 < i && !carried@.contains(i2 as usize) && !proved@.contains(i2 as usize)
                    ==> decided(params@, tables@, #[trigger] facts@[i2]),
        decreases facts.len() - i,
    {
        let r = decide(&facts[i], before, params, tables, scratch);
        let kind = match r {
            Ok(k) => k,
            Err(cause) => return Err(FactFault { fact: i, point: scratch.point.clone(), cause }),
        };
        let ghost c0 = carried@;
        let ghost p0 = proved@;
        match kind {
            FactVerdict::Decided => {},
            FactVerdict::Carried => carried.push(i),
            FactVerdict::NeedsProof => proved.push(i),
        }
        proof {
            assert forall|i2: int|
                0 <= i2 < i + 1 && !carried@.contains(i2 as usize) && !proved@.contains(
                    i2 as usize,
                ) implies decided(params@, tables@, #[trigger] facts@[i2]) by {
                if i2 < i {
                    if c0.contains(i2 as usize) {
                        lemma_push_keeps(c0, i, i2 as usize);
                    }
                    if p0.contains(i2 as usize) {
                        lemma_push_keeps(p0, i, i2 as usize);
                    }
                } else if kind is Carried {
                    lemma_push_has(c0, i);
                } else if kind is NeedsProof {
                    lemma_push_has(p0, i);
                }
            }
        }
        i += 1;
    }
    Ok(UndecidedFacts { carried, needs_proof: proved })
}

/// **Every fact holds when the upload ends.** The check runs before the upload: `up.start` and
/// `up.end` are the memories the submission will see. It is `facts_decided`'s check at this
/// upload's memories: a carried fact held at the start (`up.before`), and a fact the staged words
/// do not decide must be listed in `up.needs_proof`.
pub fn facts_hold(facts: &[AssertData], up: &Upload, scratch: &mut FactScratch) -> (r: Result<
    (),
    FactFault,
>)
    requires
        up.wf(),
        proved_in(facts@, *up),
    ensures
        r is Ok ==> forall|i: int, cx: CodecEnv, names: Names, env: Env|
            0 <= i < facts@.len() ==> #[trigger] holds(
                cx,
                up.end@,
                up.args@,
                names,
                facts@[i].den(),
                env,
            ),
{
    assert(staged_in(up.end@, up.args@, up.tables@)) by {
        reveal(uploaded);
    }
    let mut i: usize = 0;
    while i < facts.len()
        invariant
            i <= facts.len(),
            up.wf(),
            staged_in(up.end@, up.args@, up.tables@),
            proved_in(facts@, *up),
            forall|j: int| 0 <= j < i ==> fact_in(up.end@, up.args@, #[trigger] facts@[j]),
        decreases facts.len() - i,
    {
        let r = match decide(&facts[i], up.before, up.params, up.tables, scratch) {
            Ok(FactVerdict::Decided) => {
                proof {
                    lemma_decided(up.params@, up.tables@, facts@[i as int], up.end@, up.args@);
                }
                Ok(())
            },
            Ok(FactVerdict::Carried) => {
                proof {
                    lemma_start_fact(*up, facts@[i as int]);
                    lemma_carries(
                        up.params@,
                        up.tables@,
                        facts@[i as int],
                        up.start@,
                        up.end@,
                        up.args@,
                    );
                }
                Ok(())
            },
            // Not decided by the staged words: the engine's own proof, if it listed one.
            Ok(FactVerdict::NeedsProof) => listed(facts, i, up),
            Err(e) => Err(e),
        };
        match r {
            Ok(()) => {},
            Err(cause) => return Err(FactFault { fact: i, point: scratch.point.clone(), cause }),
        }
        i += 1;
    }
    proof {
        assert forall|j: int, cx: CodecEnv, names: Names, env: Env|
            0 <= j < facts@.len() implies #[trigger] holds(
            cx,
            up.end@,
            up.args@,
            names,
            facts@[j].den(),
            env,
        ) by {
            reveal(fact_in);
            assert(fact_in(up.end@, up.args@, facts@[j]));
        }
    }
    Ok(())
}

/// A position on a list stays on it after a push.
proof fn lemma_push_keeps(s: Seq<usize>, v: usize, x: usize)
    requires
        s.contains(x),
    ensures
        s.push(v).contains(x),
{
    let j = choose|j: int| 0 <= j < s.len() && s[j] == x;
    assert(s.push(v)[j] == x);
}

/// A pushed position is on the list.
proof fn lemma_push_has(s: Seq<usize>, v: usize)
    ensures
        s.push(v).contains(v),
{
    assert(s.push(v)[s.len() as int] == v);
}

/// A fact with the meaning of one of the unit's start facts holds at the upload's start.
proof fn lemma_start_fact(up: Upload, fact: AssertData)
    requires
        up.wf(),
        exists|i: int| 0 <= i < up.before@.len() && (#[trigger] up.before@[i]).den() == fact.den(),
    ensures
        fact_in(up.start@, up.args@, fact),
{
    let i = choose|i: int|
        0 <= i < up.before@.len() && (#[trigger] up.before@[i]).den() == fact.den();
    assert(fact_in(up.start@, up.args@, up.before@[i])) by {
        reveal(facts_in);
    }
    reveal(fact_in);
}

} // verus!
impl Default for FactScratch {
    fn default() -> Self {
        Self::new()
    }
}
