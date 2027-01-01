//! **No two experts of a row are one** (`check_none_alike`). The contract says it of the whole
//! table at once: `experts * t + ids[t][c]` is another number for each place `(t, c)`. The note of
//! a choice of experts says that the numbers of a row differ and are below `experts`, so two rows
//! have no such number in common either.
use super::super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::super::blocks::{has_types, lemma_has_types, number_of};
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::super::note::{all_hold, ModuleValues};
use super::super::origin::Steps;
#[cfg(verus_keep_ghost)]
use super::super::outputs::{are_left, is_left};
use super::super::outputs::Left;
use super::super::pool::flat::{flat, word_sum, Flat, WordSum};
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{coordinate, lemma_factors};
use super::*;
use crate::ir::Module;
use coral_plan_schema::data::LinearWire;
use coral_spec::execution::kernel_contract::Launch;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    experts::choice::{all_hold_ids, chooses_for_all, holds_ids, one_choice},
    rows::cell,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::choice::distinct_below;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;

verus! {

/// The number at place `j` of row `t`, as chip `c` has it.
pub(crate) open spec fn expert_at(
    f: ModuleValues,
    note: LoweringNote,
    w: RunStart,
    (c, t): (int, int),
    j: int,
) -> HloNum {
    number_of((f.m)(note->Experts_value)(w), c, t * note->Experts_words@[1] + j)
}

/// **Two numbers of row `t` are experts', and not the same one.** With one place named twice it
/// says the first of it alone.
pub(crate) proof fn lemma_experts_at(
    f: ModuleValues,
    note: LoweringNote,
    w: RunStart,
    (c, t): (int, int),
    (j, k): (int, int),
)
    requires
        note.holds(f) && has_types(f) && note is Experts,
        is_own(w.own) && w.chips == f.chips && 0 <= c < f.chips,
        0 <= t < note->Experts_rows,
        0 <= j < note->Experts_words@[1] && 0 <= k < note->Experts_words@[1],
    ensures
        f.has(note->Experts_value),
        expert_at(f, note, w, (c, t), j) matches HloNum::Int(q) && 0 <= q < note->Experts_words@[0],
        j != k ==> expert_at(f, note, w, (c, t), j) != expert_at(f, note, w, (c, t), k),
{
    let (v, words, rows) = (note->Experts_value, note->Experts_words@, note->Experts_rows);
    let (experts, chosen) = (words[0] as nat, words[1] as nat);
    let z = (f.m)(v)(w);
    reveal(LoweringNote::holds);
    assert(one_choice(z, f.chips, t, experts, chosen)) by {
        reveal(chooses_for_all);
    }
    let ids = choose|ids: Seq<int>|
        distinct_below(ids, chosen, experts) && #[trigger] all_hold_ids(z, f.chips, t, ids);
    reveal(distinct_below);
    assert(z.ty == f.ty(v)) by {
        reveal(has_types);
    }
    lemma_two(rows, words[1], t, j);
    lemma_two(rows, words[1], t, k);
    assert(holds_ids(z, c, t, ids));
    assert(cell(z, c, t, j) == HloNum::Int(ids[j]) && cell(z, c, t, k) == HloNum::Int(ids[k]));
}

/// The word sum with its words counted one by one, for points of one coordinate.
fn one_by_one(w: WordSum) -> (r: WordSum)
    ensures
        r.table == w.table && r.kind == w.kind && counts_from(r.index, w.index.constant as int),
{
    let index = Flat {
        constant: w.index.constant,
        d0: 1,
        d1: 0,
        d2: 0,
        d3: 0,
        d4: 0,
        times: 0,
        param: None,
    };
    WordSum { index, ..w }
}

/// Word `n` behind the first of a table that begins at this one.
spec fn counts_from(i: Flat, first: int) -> bool {
    i.constant == first && i.param is None && i.d0 == 1 && i.d1 == 0 && i.d2 == 0 && i.d3 == 0
        && i.d4 == 0
}

/// The fact's sum: a constant and `experts * t + word[k * t + c]`.
spec fn is_row_and_expert(w: WordSum, experts: int, k: int) -> bool {
    &&& w.sum.param is None && w.sum.d0 == experts && w.sum.d1 == 0 && w.sum.d2 == 0
    &&& w.sum.d3 == 0 && w.sum.d4 == 0 && w.times == 1
    &&& w.index.param is None && w.index.d0 == k && w.index.d1 == 1 && w.index.d2 == 0
    &&& w.index.d3 == 0 && w.index.d4 == 0
}

/// Its value at a point, where the word is known.
proof fn lemma_sum_at(
    (w, one): (WordSum, WordSum),
    (experts, k): (int, int),
    (m, args): (Mem, Args),
    pt: Point,
    q: int,
)
    requires
        is_row_and_expert(w, experts, k) && pt.len() == 2,
        one.table == w.table && one.kind == w.kind,
        counts_from(one.index, w.index.constant as int),
        one.word(m, args, seq![pt[0] * k + pt[1]]) == Some(q),
    ensures
        w.at(m, args, pt) == Some(w.sum.constant + experts * pt[0] + q),
{
    let n = pt[0] * k + pt[1];
    lemma_factors(w.sum, pt);
    lemma_factors(w.index, pt);
    lemma_factors(one.index, seq![n]);
    assert(coordinate(pt, 0) == pt[0] && coordinate(pt, 1) == pt[1]);
    assert(coordinate(seq![n], 0) == n);
    lemma_mul_is_commutative(k, pt[0]);
    assert(one.index.at(args, seq![n]) == Some(w.index.constant + n));
    assert(w.index.at(args, pt) == Some(w.index.constant + n));
    assert(w.sum.at(args, pt) == Some(w.sum.constant + experts * pt[0]));
}

/// Two numbers of different rows are different.
proof fn lemma_rows_apart(n: int, (t1, a): (int, int), (t2, b): (int, int))
    requires
        0 <= a < n && 0 <= b < n && t1 != t2,
    ensures
        n * t1 + a != n * t2 + b,
{
    lemma_mul_is_commutative(n, t1);
    lemma_mul_is_commutative(n, t2);
    lemma_fundamental_div_mod_converse(n * t1 + a, n, t1, a);
    lemma_fundamental_div_mod_converse(n * t2 + b, n, t2, b);
}

/// A table of experts' numbers that a result has, and the sum that the fact asks of its words.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct ExpertTable<'a> {
    /// The module and the types that the check keeps.
    pub module: (Module, Seq<Type>),
    /// The launch.
    pub launch: Launch,
    /// The result that has the table, with its number.
    pub result: (int, Left<'a>),
    /// The fact's sum, and the same with its words counted one by one.
    pub sums: (WordSum, WordSum),
    /// The note of the choice.
    pub note: LoweringNote,
}

impl ExpertTable<'_> {
    /// The module's values.
    spec fn f(self) -> ModuleValues {
        values_of(self.module.0, self.module.1)
    }

    /// The rows, the numbers of one, and the experts.
    spec fn size(self) -> (int, int, int) {
        let words = self.note->Experts_words@;
        (self.note->Experts_rows as int, words[1] as int, words[0] as int)
    }

    /// The result has the choice of the note, and the sum is that of a row and an expert.
    #[verifier::opaque]
    spec fn right(self) -> bool {
        let ((module, types), (g, left), (w, one)) = (self.module, self.result, self.sums);
        let (rows, k, experts) = self.size();
        &&& has_types(self.f()) && is_left(module, types, self.launch, g, left)
        &&& are_words_of(one, left) && one.table == w.table && one.kind == w.kind
        &&& counts_from(one.index, w.index.constant as int) && is_row_and_expert(w, experts, k)
        &&& self.note.holds(self.f()) && self.note is Experts
        &&& self.note->Experts_value == left.value && rows * k <= volume(left.array.shape@)
    }

    /// A place of the table.
    spec fn has(self, pt: Point) -> bool {
        pt.len() == 2 && 0 <= pt[0] < self.size().0 && 0 <= pt[1] < self.size().1
    }

    /// A launch of the unit.
    spec fn is_run(self, (u, r): (UnitBytes, ByteLaunch)) -> bool {
        u.p == self.module.0.program() && launch_of(u.k) == self.launch && u.happened(r)
    }

    /// What it starts from.
    spec fn start(self, (u, r): (UnitBytes, ByteLaunch)) -> RunStart {
        world(self.module.0.program(), u.rd, launch_of(u.k), r.args, r.m0, u.exact, r.own)
    }

    /// The expert at a place, as the result's chip has it.
    spec fn id(self, w: RunStart, pt: Point) -> int {
        expert_at(self.f(), self.note, w, (self.result.1.chip as int, pt[0]), pt[1])->Int_0
    }

    /// **The sum at a place is the row's first number and the expert's**, which is one of them.
    proof fn lemma_sum(self, by: (UnitBytes, ByteLaunch), pt: Point)
        requires
            self.right() && self.is_run(by) && self.has(pt),
        ensures
            ({
                let (w, q) = (self.sums.0, self.id(self.start(by), pt));
                &&& w.at(by.1.m1, by.1.args, pt) == Some(w.sum.constant + self.size().2 * pt[0] + q)
                &&& 0 <= q < self.size().2
            }),
    {
        reveal(ExpertTable::right);
        let ((module, types), (w, one), (rows, k, experts)) = (self.module, self.sums, self.size());
        let c = self.result.1.chip as int;
        lemma_run_starts(module, types, self.result, by);
        lemma_experts_at(self.f(), self.note, self.start(by), (c, pt[0]), (pt[1], pt[1]));
        lemma_two(self.note->Experts_rows, self.note->Experts_words@[1], pt[0], pt[1]);
        lemma_word_is(module, types, self.result, one, by, pt[0] * k + pt[1]);
        lemma_sum_at((w, one), (experts, k), (by.1.m1, by.1.args), pt, self.id(self.start(by), pt));
    }

    /// **Two places have two such numbers.**
    proof fn lemma_apart(self, by: (UnitBytes, ByteLaunch), p1: Point, p2: Point)
        requires
            self.right() && self.is_run(by) && self.has(p1) && self.has(p2) && p1 != p2,
        ensures
            ({
                let (w, n) = (self.start(by), self.size().2);
                n * p1[0] + self.id(w, p1) != n * p2[0] + self.id(w, p2)
            }),
    {
        let (w, c, n) = (self.start(by), self.result.1.chip as int, self.size().2);
        self.lemma_sum(by, p1);
        self.lemma_sum(by, p2);
        if p1[0] == p2[0] {
            if p1[1] == p2[1] {
                assert(p1 =~= p2);
            }
            reveal(ExpertTable::right);
            lemma_run_starts(self.module.0, self.module.1, self.result, by);
            lemma_experts_at(self.f(), self.note, w, (c, p1[0]), (p1[1], p2[1]));
            lemma_experts_at(self.f(), self.note, w, (c, p2[0]), (p2[1], p1[1]));
        } else {
            lemma_rows_apart(n, (p1[0], self.id(w, p1)), (p2[0], self.id(w, p2)));
        }
    }

    /// The fact is of this table: its two bounds are the rows and the numbers of one, and its value
    /// is the sum. `of` are its bounds and its value.
    #[verifier::opaque]
    spec fn is_asked(self, of: (Seq<Linear>, Affine)) -> bool {
        &&& of.0.len() == 2
        &&& forall|args: Args, pt: Point|
            pt.len() == 2 ==> #[trigger] eval_linear(args, pt, of.0[0]) == Some(self.size().0)
        &&& forall|args: Args, pt: Point|
            pt.len() == 2 ==> #[trigger] eval_linear(args, pt, of.0[1]) == Some(self.size().1)
        &&& forall|m: Mem, args: Args, pt: Point|
            pt.len() == 2 ==> #[trigger] eval_affine(m, args, pt, of.1) == self.sums.0.at(
                m,
                args,
                pt,
            )
    }

    /// A point of the fact's box is a place of the table, and its value the sum there.
    proof fn lemma_in_box(self, of: (Seq<Linear>, Affine), by: (UnitBytes, ByteLaunch), pt: Point)
        requires
            self.right() && self.is_run(by) && self.is_asked(of),
            in_box(by.1.args, pt, 2, of.0),
        ensures
            self.has(pt),
            eval_affine(by.1.m1, by.1.args, pt, of.1) == Some(
                self.sums.0.sum.constant + self.size().2 * pt[0] + self.id(self.start(by), pt),
            ),
    {
        reveal(ExpertTable::is_asked);
        assert(eval_linear(by.1.args, pt, of.0[0]) == Some(self.size().0));
        assert(eval_linear(by.1.args, pt, of.0[1]) == Some(self.size().1));
        self.lemma_sum(by, pt);
    }

    /// **The fact holds after each run.**
    proof fn lemma_none_alike(self, a: AssertWire, of: (Seq<Linear>, Affine))
        requires
            self.right() && self.is_asked(of),
            read_assert(a) == (MemAssert::Distinct {
                rank: 2,
                bounds: of.0,
                guards: Seq::empty(),
                value: of.1,
            }),
        ensures
            is_kept(self.module.0, self.launch, a),
    {
        assert forall|u: UnitBytes, r: ByteLaunch|
            u.p == self.module.0.program() && launch_of(u.k) == self.launch
                && #[trigger] u.happened(r) implies !(read_assert(a) is Stores) && holds(
            no_codecs(),
            r.m1,
            r.args,
            IMap::empty(),
            read_assert(a),
            IMap::empty(),
        ) by {
            assert(self.is_run((u, r)));
            assert forall|pt: Point| #[trigger] in_box(r.args, pt, 2, of.0) implies eval_affine(
                r.m1,
                r.args,
                pt,
                of.1,
            ) is Some by {
                self.lemma_in_box(of, (u, r), pt);
            }
            assert forall|p1: Point, p2: Point| #[trigger]
                in_box(r.args, p1, 2, of.0) && #[trigger] in_box(r.args, p2, 2, of.0) && p1
                    != p2 implies eval_affine(r.m1, r.args, p1, of.1) != eval_affine(
                r.m1,
                r.args,
                p2,
                of.1,
            ) by {
                self.lemma_in_box(of, (u, r), p1);
                self.lemma_in_box(of, (u, r), p2);
                self.lemma_apart((u, r), p1, p2);
            }
        }
    }
}

/// The note of a choice of experts whose value this is.
fn choice_of(notes: &[LoweringNote], v: Val) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> {
            &&& n < notes@.len() && notes@[n as int] is Experts
            &&& notes@[n as int]->Experts_value == v
        },
{
    let mut n = notes.len();
    while n > 0
        invariant
            n <= notes@.len(),
        decreases n,
    {
        n -= 1;
        if let LoweringNote::Experts { value, .. } = &notes[n] {
            if value.0 == v.0 {
                assert(*value == v);
                return Some(n);
            }
        }
    }
    None
}

/// Whether a bound is one number, and which.
fn count_of(l: &LinearWire) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> forall|args: Args, pt: Point|
            pt.len() == 2 ==> #[trigger] eval_linear(args, pt, read_linear(*l)) == Some(n as int),
{
    let f = flat(l, 2)?;
    let n = f.constant;
    if n < 0 || !f.is(n, (0, 0, 0), (0, 0)) {
        return None;
    }
    proof {
        assert forall|args: Args, pt: Point| pt.len() == 2 implies #[trigger] eval_linear(
            args,
            pt,
            read_linear(*l),
        ) == Some(n as int) by {
            lemma_factors(f, pt);
        }
    }
    Some(n as u64)
}

/// Whether fact `a`, that a sum over a table is another number at each place, holds after each run.
pub(crate) fn check_none_alike(
    asked: Asked<'_>,
    (steps, notes, results): (&Steps<'_>, &[LoweringNote], &[Left<'_>]),
    a: &AssertWire,
) -> (r: Result<(), No>)
    requires
        steps.right() && all_hold(notes@, steps.values()),
        are_left(*steps, read_launch(*asked.launch), results@),
    ensures
        r is Ok ==> is_kept(steps.it(), read_launch(*asked.launch), *a),
{
    let (rank, bounds, guards, value) = match a {
        AssertWire::Distinct { rank, bounds, guards, value } => (*rank, bounds, guards, value),
        _ => return Err("another fact than that no two numbers are alike"),
    };
    if rank != 2 || bounds.len() != 2 || !guards.is_empty() {
        return Err("that no two numbers are alike, of other places than a table's rows");
    }
    let (Some(rows), Some(k), Some(w)) = (
        count_of(&bounds[0]),
        count_of(&bounds[1]),
        word_sum(value, 2),
    ) else {
        return Err("that no two numbers are alike, of no single word");
    };
    let one = one_by_one(w);
    let all = match rows.checked_mul(k) {
        Some(all) if all <= i64::MAX as u64 && k <= i64::MAX as u64 => all,
        _ => return Err("a table of more words than 63 bits count"),
    };
    let Some(g) = table_of(results, &one, all as i64) else {
        return Err("that no two numbers are alike, of words that no result of the program has");
    };
    let Some(n) = choice_of(notes, results[g].value) else {
        return Err("that no two numbers are alike, where no note says it of a choice");
    };
    let experts = match &notes[n] {
        LoweringNote::Experts { words, rows: own, .. } => {
            if words.len() < 2 || *own != rows || words[1] != k || words[0] > i64::MAX as u64 {
                return Err("that no two numbers are alike, of another table than the choice's");
            }
            words[0] as i64
        },
        _ => return Err("that no two numbers are alike, where no note says it of a choice"),
    };
    let adds = w.sum.is(w.sum.constant, (experts, 0, 0), (0, 0)) && w.times == 1;
    if !adds || !w.index.is(w.index.constant, (k as i64, 1, 0), (0, 0)) {
        return Err("another sum than a row's first number and an expert's");
    }
    proof {
        let (module, types, l) = (steps.it(), steps.kept_types(), read_launch(*asked.launch));
        let of = (read_linears(bounds@), read_affine(*value));
        assert(read_affines(guards@) =~= Seq::empty());
        assert(read_assert(*a) == (MemAssert::Distinct {
            rank: 2,
            bounds: of.0,
            guards: Seq::empty(),
            value: of.1,
        })) by {
            reveal(read_assert);
        }
        lemma_has_types(steps);
        let t = ExpertTable {
            module: (module, types),
            launch: l,
            result: (g as int, results@[g as int]),
            sums: (w, one),
            note: notes@[n as int],
        };
        assert(t.right()) by {
            reveal(all_hold);
            assert(notes@[n as int].holds(steps.values()));
            assert(is_left(module, types, l, g as int, results@[g as int]));
            reveal(ExpertTable::right);
        }
        assert(t.is_asked(of)) by {
            reveal(ExpertTable::is_asked);
        }
        t.lemma_none_alike(*a, of);
    }
    Ok(())
}

} // verus!
