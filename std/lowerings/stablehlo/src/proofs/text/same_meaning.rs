//! **A module says nothing that its lines do not say** (`theorem_lines_say`): whatever the lines of
//! a text say, whichever integers each of them finds where nothing is said, the module that was
//! written out into them says nothing else, for some record of what the run has of its own
//! ([`crate::meaning::lines`], [`crate::meaning::lines_say`]).
//!
//! It is for the reading that says nothing of floats, and for every module, whatever its pinned
//! kernels give. By going through the module's steps: an ordinary one is one line, and an
//! abbreviation's lines are read at their own numbers.
//!
//! **Of a pinned kernel the module says only what it gives whatever the unknown numbers are**
//! (`known_of`, [`crate::proofs::unknown_filled`]): the lines hand it the integers that the chip
//! has there, and of a result that hangs on them the module says nothing.
//!
//! **The record is made of what the lines read** (`ModuleBesideLines::own`): a clamp's integers are
//! those that the line which reads its operand finds there, and a sort's order is the one that its
//! line's keys give. Another clamp of the same operand has another line, and so may have other
//! integers.
#[cfg(verus_keep_ghost)]
use super::follows::*;
#[cfg(verus_keep_ghost)]
use super::follows_runs::*;
#[cfg(verus_keep_ghost)]
use super::follows_steps::*;
#[cfg(verus_keep_ghost)]
use super::run_values::*;
#[cfg(verus_keep_ghost)]
use crate::builder::lemma_result_typed;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Instruction, Number, Operation, Order, Ty, Val};
use crate::ir::Module;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    drawn::*, lines::*, lines_say::*, num::*, ops::*, result, text::*, values, RunsOwn,
};
use crate::meaning::{lines::LinePlaces, lines_say::LinePicks, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::unknown_filled::known_of;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
#[cfg(verus_keep_ghost)]
use crate::proofs::sorting::{lemma_comparable, lemma_sorting, sorting};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// What the lines of `l` say.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn text_says(w: RunStart, picks: LinePicks, l: Module) -> Seq<HloValue> {
    lines_say(w, picks, specs(l.inputs@), l.calls@, l.steps@)
}

/// What `m` says.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn module_says(w: RunStart, m: Module) -> Seq<HloValue> {
    values(w, specs(m.inputs@), m.calls@, m.steps@)
}

/// **The module's run beside that of its lines**: it has this of its own, and of the pinned kernels
/// what they give whatever the numbers are that nobody knows.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn modules_run(w: RunStart, own: RunsOwn) -> RunStart {
    RunStart { own, kernels: known_of(w.kernels), ..w }
}

/// All that `m` says of its outputs, for this record of its run, the lines say.
#[verifier::opaque]
pub open spec fn outputs_follow(
    w: RunStart,
    picks: LinePicks,
    l: Module,
    m: Module,
    own: RunsOwn,
) -> bool {
    forall|o: int|
        0 <= o < m.outputs@.len() ==> follows(
            text_says(w, picks, l)[l.outputs@[o].0 as int],
            module_says(modules_run(w, own), m)[(#[trigger] m.outputs@[o]).0 as int],
        )
}

// ---------------------------------------------------------------- The lines and the module
/// The lines, the module, and where the module's steps and values are in the lines.
pub ghost struct ModuleBesideLines {
    /// The module.
    pub m: Module,
    /// Its lines.
    pub l: Module,
    /// Where the steps and the values are.
    pub z: LinePlaces,
    /// The run of the lines, but for what they find of their own.
    pub w: RunStart,
    /// The integers that the lines find.
    pub picks: LinePicks,
}

/// Value `u` of `m` is the first result of step `s`.
spec fn is_first_of(m: Module, s: int, u: int) -> bool {
    0 <= s < m.steps@.len() && m.steps@[s].results@.len() > 0 && made_before(
        specs(m.inputs@),
        m.steps@,
        s,
    ) == u
}

/// The step among the first `n` whose first result is value `u`; 0 where there is none.
spec fn step_giving(m: Module, u: int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else if is_first_of(m, n - 1, u) {
        n - 1
    } else {
        step_giving(m, u, n - 1)
    }
}

/// Where there is one it is one.
proof fn lemma_step_giving(m: Module, u: int, n: int, s: int)
    requires
        0 <= s < n && is_first_of(m, s, u),
    ensures
        is_first_of(m, step_giving(m, u, n), u),
    decreases n,
{
    if !is_first_of(m, n - 1, u) {
        lemma_step_giving(m, u, n - 1, s);
    }
}

/// The order that the keys `x` give to a line of `n`.
spec fn order_by(x: HloValue, c: int, i: HloIndex, n: nat) -> Seq<int> {
    let ks = line(x, c, i.push(0));
    if all_whole(x) && ks.len() == n {
        sorting(ks)
    } else {
        Seq::new(n, |j: int| j)
    }
}

impl ModuleBesideLines {
    spec fn ins(self) -> Seq<Ty> {
        specs(self.m.inputs@)
    }

    /// What the lines say.
    spec fn hs(self) -> Seq<HloValue> {
        text_says(self.w, self.picks, self.l)
    }

    /// The first value of the module's step `s`, and of its first line.
    spec fn first(self, s: int) -> int {
        made_before(self.ins(), self.m.steps@, s)
    }

    spec fn next(self, s: int) -> int {
        made_before(self.ins(), self.l.steps@, self.z.line[s])
    }

    /// The first result of the line that reads step `s`'s operand: of a clamp its second line, else
    /// its first.
    spec fn reader(self, s: int) -> int {
        if self.m.steps@[s].op is Clamp {
            self.next(s) + 1
        } else {
            self.next(s)
        }
    }

    /// Step `s`'s first operand as that line reads it.
    spec fn operand(self, s: int) -> HloValue {
        read_as(
            self.hs()[self.z.value[self.m.steps@[s].operands@[0].0 as int]],
            pick_of(self.picks, self.reader(s), 0),
        )
    }

    /// The same of the step that gives value `u` first.
    spec fn operand_of(self, u: int) -> HloValue {
        self.operand(step_giving(self.m, u, self.m.steps@.len() as int))
    }

    /// **What the module's run has of its own.**
    spec fn own(self) -> RunsOwn {
        RunsOwn {
            orders: |u: int, c: int, i: HloIndex, n: nat| order_by(self.operand_of(u), c, i, n),
            integers: |u: int, c: int, i: HloIndex| (self.operand_of(u).at)(c, i)->Int_0,
            numbers: |u: int, c: int, i: HloIndex| 0real,
        }
    }

    /// The module's run.
    spec fn v(self) -> RunStart {
        modules_run(self.w, self.own())
    }

    /// What the module says.
    spec fn ms(self) -> Seq<HloValue> {
        module_says(self.v(), self.m)
    }

    #[verifier::opaque]
    spec fn right(self) -> bool {
        &&& self.l.inputs == self.m.inputs && self.l.calls == self.m.calls
        &&& all_stand(self.m, self.l, self.z) && writes(self.l)
        &&& !self.w.exact && inputs_whole(self.w, self.ins())
    }

    /// What the module says of its values before step `s`, the lines say.
    #[verifier::opaque]
    spec fn follow_until(self, s: int) -> bool {
        forall|u: int|
            0 <= u < self.first(s) ==> 0 <= #[trigger] self.z.value[u] < self.hs().len() && follows(
                self.hs()[self.z.value[u]],
                self.ms()[u],
            )
    }
}

/// Keys that are integers put a line in order.
proof fn lemma_order_by(x: HloValue, c: int, i: HloIndex, n: nat)
    ensures
        is_order(order_by(x, c, i, n), n),
{
    reveal(is_order);
    let ks = line(x, c, i.push(0));
    if all_whole(x) && ks.len() == n {
        assert forall|k: int| 0 <= k < ks.len() implies #[trigger] ks[k] is Int by {
            assert((x.at)(c, i.push(0).drop_last().push(k)) is Int);
        }
        lemma_integers_compare(ks);
        lemma_comparable(ks);
        lemma_sorting(ks);
    } else {
        assert(order_by(x, c, i, n) =~= Seq::new(n, |j: int| j));
    }
}

/// The record is what a run can have.
proof fn lemma_own_right(x: ModuleBesideLines)
    ensures
        is_own(x.own()),
{
    reveal(is_order);
    let own = x.own();
    assert forall|u: int, c: int, i: HloIndex, n: nat|
        is_order(#[trigger] (own.orders)(u, c, i, n), n) by {
        lemma_order_by(x.operand_of(u), c, i, n);
    }
    reveal(are_orders);
}

/// A value is the first result of one step alone, so the record names that step's operand.
proof fn lemma_operand_of(x: ModuleBesideLines, s: int)
    requires
        is_first_of(x.m, s, x.first(s)),
    ensures
        x.operand_of(x.first(s)) == x.operand(s),
{
    let (ins, steps, u) = (x.ins(), x.m.steps@, x.first(s));
    let n = steps.len() as int;
    lemma_step_giving(x.m, u, n, s);
    let t = step_giving(x.m, u, n);
    if s < t {
        lemma_made_next(ins, steps, s);
        lemma_made_grow(ins, steps, s + 1, t);
    } else if t < s {
        lemma_made_next(ins, steps, t);
        lemma_made_grow(ins, steps, t + 1, s);
    }
}

/// The orders are those of the keys that the sort's line reads, where these are integers.
proof fn lemma_own_orders(x: ModuleBesideLines, u: int)
    requires
        all_whole(x.operand_of(u)),
    ensures
        orders_of(x.own(), u, x.operand_of(u)),
{
    let (own, k) = (x.own(), x.operand_of(u));
    assert forall|c: int, i: HloIndex|
        (own.orders)(u, c, #[trigger] i.drop_last(), line(k, c, i).len()) == sorting(
            #[trigger] line(k, c, i),
        ) by {
        let f = i.drop_last();
        assert(f.push(0).drop_last() =~= f);
        assert(line(k, c, f.push(0)) =~= line(k, c, i));
    }
    reveal(orders_of);
}

// ---------------------------------------------------------------- Up to a step
/// A step of the module stands among the lines, and reads what is made before it.
proof fn lemma_step_there(x: ModuleBesideLines, s: int)
    requires
        x.right() && 0 <= s < x.m.steps@.len(),
    ensures
        step_stands(x.m, x.l.steps@, x.z, s) && reads_made(x.m, s),
{
    reveal(ModuleBesideLines::right);
    reveal(all_stand);
}

/// An abbreviation has a line or more and one result, and that is the value of one of its lines.
proof fn lemma_lines_there(
    m: Module,
    lines: Seq<Instruction>,
    z: LinePlaces,
    s: int,
    own: Seq<Instruction>,
    r: Val,
)
    requires
        replaced_by(m, lines, z, s, own, r),
    ensures
        own.len() > 0 && z.line[s + 1] == z.line[s] + own.len(),
        m.steps@[s].results@.len() == 1,
{
    reveal(replaced_by);
}

/// A clamp and "is no number" read one value and have four lines, of which the last gives their
/// result.
proof fn lemma_four_lines(
    m: Module,
    lines: Seq<Instruction>,
    z: LinePlaces,
    s: int,
    own: Seq<Instruction>,
    r: Val,
)
    requires
        replaced_by(m, lines, z, s, own, r),
        m.steps@[s].op is Clamp || m.steps@[s].op is IsNone,
    ensures
        ({
            let (a, from) = (m.steps@[s], z.line[s]);
            let o = a.operands@[0].0 as int;
            let (of, to) = (types_before(m, m.steps@, s)[o], a.results@[0].spec());
            let next = values_before(m, lines, from);
            &&& a.operands@.len() == 1 && a.results@.len() == 1
            &&& own.len() == 4 && r == Val(4) && z.line[s + 1] == from + 4
            &&& z.value[values_before(m, m.steps@, s)] == next + 3
            &&& forall|j: int|
                0 <= j < 4 ==> is_line(
                    #[trigger] lines[from + j],
                    own[j],
                    inner_place(seq![z.value[o]], next),
                )
            &&& a.op matches Operation::Clamp { least, most } ==> to == of && are_clamp_lines(
                own,
                r,
                of,
                (least, most),
            )
            &&& a.op is IsNone ==> to == truths_of(of) && are_none_lines(own, r, of)
        }),
{
    reveal(replaced_by);
    reveal(lines_are);
    let a = m.steps@[s];
    let o = a.operands@[0].0 as int;
    let of = picked(types_before(m, m.steps@, s), a.operands@);
    assert(of.len() == a.operands@.len());
    assert(own.len() == 4 && r == Val(4)) by {
        reveal(are_clamp_lines);
        reveal(are_none_lines);
    }
    assert(placed(read_by_lines(a.op, a.operands@), z.value) =~= seq![z.value[o]]);
}

/// The lines of the steps lie behind each other among all lines.
proof fn lemma_line_ends(x: ModuleBesideLines, s: int)
    requires
        x.right() && 0 <= s <= x.m.steps@.len(),
    ensures
        0 <= x.z.line[s],
        s < x.m.steps@.len() ==> x.z.line[s] < x.z.line[s + 1],
    decreases s,
{
    reveal(ModuleBesideLines::right);
    reveal(all_stand);
    if s < x.m.steps@.len() {
        assert(step_stands(x.m, x.l.steps@, x.z, s));
        reveal(step_stands);
        if is_abbreviation(x.m.steps@[s].op) {
            let (own, r) = choose|own: Seq<Instruction>, r: Val| #[trigger]
                replaced_by(x.m, x.l.steps@, x.z, s, own, r);
            lemma_lines_there(x.m, x.l.steps@, x.z, s, own, r);
        }
    }
    if s > 0 {
        lemma_line_ends(x, s - 1);
    }
}

proof fn lemma_line_below(x: ModuleBesideLines, s: int)
    requires
        x.right() && 0 <= s <= x.m.steps@.len(),
    ensures
        x.z.line[s] <= x.l.steps@.len(),
    decreases x.m.steps@.len() - s,
{
    if s < x.m.steps@.len() {
        lemma_line_ends(x, s);
        lemma_line_below(x, s + 1);
    } else {
        reveal(ModuleBesideLines::right);
        reveal(all_stand);
    }
}

/// **What line `n` says.** It can be written, so it reads what is made before it.
proof fn lemma_line_says_so(x: ModuleBesideLines, n: int)
    requires
        x.right() && 0 <= n < x.l.steps@.len(),
    ensures
        ({
            let (b, at) = (x.l.steps@[n], made_before(x.ins(), x.l.steps@, n));
            let xs = line_reads(b, x.hs(), x.picks, at);
            &&& step_writes(x.l, n) && reads_before(b, at) && x.l.inputs == x.m.inputs
            &&& made_before(x.ins(), x.l.steps@, n + 1) == at + b.results@.len() <= x.hs().len()
            &&& forall|k: int|
                0 <= k < b.results@.len() ==> #[trigger] x.hs()[at + k] == result(
                    x.w,
                    b.op,
                    x.l.calls@,
                    xs,
                    (at, k),
                    b.results@[k].spec(),
                )
        }),
{
    reveal(step_writes);
    reveal(ModuleBesideLines::right);
    reveal(all_stand);
    let b = x.l.steps@[n];
    assert(step_writes(x.l, n)) by {
        reveal(writes);
    }
    assert(reads_before(b, made_before(x.ins(), x.l.steps@, n)));
    lemma_line_says((x.w, x.picks), x.ins(), x.l.calls@, x.l.steps@, n);
    lemma_made_next(x.ins(), x.l.steps@, n);
}

/// What the module says of the values that a step reads, its line reads there.
proof fn lemma_reads_follow(x: ModuleBesideLines, s: int, b: Instruction, at: int)
    requires
        x.right() && x.follow_until(s) && 0 <= s < x.m.steps@.len(),
        is_line(b, x.m.steps@[s], by_number(x.z.value)),
    ensures
        all_follow(line_reads(b, x.hs(), x.picks, at), read_by(x.m.steps@[s], x.ms())),
{
    reveal(reads_made);
    let a = x.m.steps@[s];
    reveal(is_line);
    reveal(ModuleBesideLines::follow_until);
    assert(reads_made(x.m, s)) by {
        reveal(ModuleBesideLines::right);
        lemma_step_there(x, s);
    }
    let (xs, ys) = (line_reads(b, x.hs(), x.picks, at), read_by(a, x.ms()));
    assert forall|j: int| 0 <= j < ys.len() implies follows(xs[j], #[trigger] ys[j]) by {
        let u = a.operands@[j].0 as int;
        assert(b.operands@[j].0 == by_number(x.z.value)(u));
        assert(u < x.first(s));
        assert(0 <= x.z.value[u] < x.hs().len());
        lemma_read_follows(x.hs()[x.z.value[u]], x.ms()[u], pick_of(x.picks, at, j));
    }
}

/// The types that a line reads are those of what the module says of them.
proof fn lemma_types_read(x: ModuleBesideLines, n: int, ys: Seq<HloValue>)
    requires
        x.right() && 0 <= n < x.l.steps@.len(),
        all_follow(
            line_reads(x.l.steps@[n], x.hs(), x.picks, made_before(x.ins(), x.l.steps@, n)),
            ys,
        ),
    ensures
        picked(types_made(x.ins(), x.l.steps@.take(n)), x.l.steps@[n].operands@) == ys.map_values(
            |y: HloValue| y.ty,
        ),
{
    let b = x.l.steps@[n];
    lemma_line_says_so(x, n);
    let ts = types_made(x.ins(), x.l.steps@.take(n));
    let xs = line_reads(b, x.hs(), x.picks, made_before(x.ins(), x.l.steps@, n));
    lemma_types_prefix(x, n);
    let (p, q) = (picked(ts, b.operands@), ys.map_values(|y: HloValue| y.ty));
    assert forall|j: int| 0 <= j < p.len() implies p[j] == q[j] by {
        let u = b.operands@[j].0 as int;
        assert(u < ts.len());
        assert(ts[u] == x.hs()[u].ty);
        assert(follows(xs[j], ys[j]));
        lemma_one_type(xs[j], ys[j]);
    }
    assert(p =~= q);
}

/// Each value that the lines hold has its type, whichever line asks.
proof fn lemma_types_prefix(x: ModuleBesideLines, n: int)
    requires
        x.right() && 0 <= n <= x.l.steps@.len(),
    ensures
        ({
            let ts = types_made(x.ins(), x.l.steps@.take(n));
            ts.len() <= x.hs().len() && forall|u: int|
                0 <= u < ts.len() ==> #[trigger] ts[u] == x.hs()[u].ty
        }),
    decreases x.l.steps@.len() - n,
{
    let steps = x.l.steps@;
    if n < steps.len() {
        lemma_types_prefix(x, n + 1);
        lemma_made_next(x.ins(), steps, n);
        let (ts, us) = (types_made(x.ins(), steps.take(n)), types_made(x.ins(), steps.take(n + 1)));
        assert forall|u: int| 0 <= u < ts.len() implies #[trigger] ts[u] == x.hs()[u].ty by {
            assert(us[u] == ts[u]);
        }
    } else {
        reveal(ModuleBesideLines::right);
        reveal(all_stand);
        assert(steps.take(n) =~= steps);
        lemma_lines_typed((x.w, x.picks), x.ins(), x.l.calls@, steps);
        assert forall|u: int| 0 <= u < x.hs().len() implies x.hs()[u].ty == #[trigger] types_made(
            x.ins(),
            steps,
        )[u] by {
            assert(x.hs()[u].ty == types_made(x.ins(), steps)[u]);
        }
    }
}

/// **What a line that can be written reads and gives**, by its operation; `ts` are the types that
/// it reads.
proof fn lemma_line_shape(l: Module, n: int, ts: Seq<Ty>)
    requires
        step_writes(l, n),
        picked(types_made(specs(l.inputs@), l.steps@.take(n)), l.steps@[n].operands@) == ts,
    ensures
        ({
            let (op, to) = (l.steps@[n].op, specs(l.steps@[n].results@));
            &&& ts.len() == l.steps@[n].operands@.len() && !is_abbreviation(op)
            &&& op is PutRows || op is PutRowsAllDiffer ==> ts.len() == 3 && to.len() == 1
                && ts[0].element == to[0].element && ts[2].element == to[0].element
            &&& op is SortDescending ==> ts.len() > 0 && to.len() == ts.len() && forall|i: int|
                0 <= i < ts.len() ==> (#[trigger] ts[i]).element == to[i].element
            &&& !(op is PutRows || op is PutRowsAllDiffer || op is SortDescending || op is Call)
                ==> to.len() == 1 && is_ordinary(op, ts.len()) && keeps_elements(op, ts, to)
        }),
{
    reveal(step_writes);
    let op = l.steps@[n].op;
    assert(specs(l.steps@[n].results@).len() == l.steps@[n].results@.len());
    if op is PutRows || op is PutRowsAllDiffer || op is SortDescending {
        reveal(keeps_elements);
    }
}

/// One result of a step that is one line.
proof fn lemma_result_of_line(x: ModuleBesideLines, s: int, k: int)
    requires
        x.right() && x.follow_until(s) && 0 <= s < x.m.steps@.len(),
        !is_abbreviation(x.m.steps@[s].op) && 0 <= k < x.m.steps@[s].results@.len(),
    ensures
        x.next(s) + k < x.hs().len(),
        follows(x.hs()[x.next(s) + k], x.ms()[x.first(s) + k]),
{
    reveal(reads_made);
    reveal(same_form);
    let (a, n) = (x.m.steps@[s], x.z.line[s]);
    let b = x.l.steps@[n];
    let (at, to_be, calls) = (x.next(s), x.first(s), x.l.calls@);
    lemma_line_ends(x, s);
    lemma_line_below(x, s + 1);
    assert(is_line(b, a, by_number(x.z.value)) && reads_made(x.m, s) && calls == x.m.calls@
        && !x.w.exact) by {
        reveal(ModuleBesideLines::right);
        lemma_step_there(x, s);
        reveal(step_stands);
    }
    lemma_line_says_so(x, n);
    lemma_reads_follow(x, s, b, at);
    assert(reads_before(a, to_be));
    lemma_said_step(x.v(), x.ins(), x.m.calls@, x.m.steps@, s);
    let (xs, ys) = (line_reads(b, x.hs(), x.picks, at), read_by(a, x.ms()));
    lemma_types_read(x, n, ys);
    lemma_line_shape(x.l, n, ys.map_values(|y: HloValue| y.ty));
    let to = a.results@[k].spec();
    assert(same_form(a.op, b.op) && b.results@.len() == a.results@.len() && b.results@[k].spec()
        == to) by {
        reveal(is_line);
        assert(specs(b.results@)[k] == specs(a.results@)[k]);
        assert(specs(b.results@).len() == b.results@.len());
        assert(specs(a.results@).len() == a.results@.len());
    }
    assert(specs(b.results@).len() == b.results@.len() && specs(b.results@)[k] == to);
    let (runs, ops, both, ats) = ((x.w, x.v()), (a.op, b.op), (xs, ys), ((at, k), (to_be, k)));
    assert(x.hs()[at + k] == result(x.w, b.op, calls, xs, (at, k), to));
    assert(x.ms()[to_be + k] == result(x.v(), a.op, calls, ys, (to_be, k), to));
    match b.op {
        Operation::PutRows | Operation::PutRowsAllDiffer => {
            assert(k == 0);
            lemma_store_follows(runs, calls, ops, both, ats, to);
        },
        Operation::SortDescending => {
            lemma_sort_step(x, s, k);
        },
        Operation::Call { .. } => {
            lemma_call_follows(runs, calls, ops, both, ats, to);
        },
        _ => {
            assert(k == 0);
            assert(specs(b.results@) =~= seq![to]);
            lemma_ordinary_follows(runs, calls, ops, both, ats, to);
        },
    }
}

/// A sort: the record has the order of the keys that its line reads.
proof fn lemma_sort_step(x: ModuleBesideLines, s: int, k: int)
    requires
        x.right() && 0 <= s < x.m.steps@.len(),
        0 <= x.z.line[s] < x.l.steps@.len(),
        ({
            let (a, b) = (x.m.steps@[s], x.l.steps@[x.z.line[s]]);
            let ys = read_by(a, x.ms());
            &&& a.op is SortDescending && b.op is SortDescending && 0 <= k < a.results@.len()
            &&& is_line(b, a, by_number(x.z.value)) && b.results@.len() == a.results@.len()
            &&& b.results@[k].spec() == a.results@[k].spec()
            &&& all_follow(line_reads(b, x.hs(), x.picks, x.next(s)), ys)
            &&& picked(types_made(x.ins(), x.l.steps@.take(x.z.line[s])), b.operands@)
                == ys.map_values(|v: HloValue| v.ty)
        }),
    ensures
        ({
            let (a, b) = (x.m.steps@[s], x.l.steps@[x.z.line[s]]);
            let (at, to_be, to) = (x.next(s), x.first(s), a.results@[k].spec());
            let xs = line_reads(b, x.hs(), x.picks, at);
            follows(
                result(x.w, b.op, x.l.calls@, xs, (at, k), to),
                result(x.v(), a.op, x.l.calls@, read_by(a, x.ms()), (to_be, k), to),
            )
        }),
{
    let (a, n) = (x.m.steps@[s], x.z.line[s]);
    let b = x.l.steps@[n];
    let (xs, ys) = (line_reads(b, x.hs(), x.picks, x.next(s)), read_by(a, x.ms()));
    let to = a.results@[k].spec();
    lemma_line_says_so(x, n);
    assert(!x.w.exact) by {
        reveal(ModuleBesideLines::right);
        reveal(all_stand);
    }
    let ts = ys.map_values(|v: HloValue| v.ty);
    lemma_line_shape(x.l, n, ts);
    assert(ts.len() == b.operands@.len() && k < ts.len());
    assert(ts[k] == ys[k].ty && specs(b.results@)[k] == to);
    assert(follows(xs[0], ys[0]) && follows(xs[k], ys[k]));
    let u = x.first(s);
    assert(is_first_of(x.m, s, u));
    lemma_operand_of(x, s);
    assert(x.operand_of(u) == xs[0]) by {
        reveal(is_line);
        assert(b.operands@[0].0 == by_number(x.z.value)(a.operands@[0].0 as int));
    }
    if !float_format(xs[0].ty.element) {
        assert(all_whole(xs[0]));
        lemma_own_orders(x, u);
    }
    reveal(result);
    lemma_sorted_follows((x.w, x.v()), (x.next(s), u), (xs[0], xs[k]), (ys[0], ys[k]), to);
}

/// **What line `j` of an abbreviation says**: its own operation, of what it reads of the operand
/// and of the lines before it.
proof fn lemma_own_line(
    x: ModuleBesideLines,
    (from, j): (int, int),
    own: Instruction,
    (op, reads, to): (Operation, Seq<Val>, Ty),
    (at, first): (int, int),
)
    requires
        x.right() && 0 <= from && 0 <= j && from + j < x.l.steps@.len(),
        one_of(own, op, reads, to),
        op is Constant || op is Binary || op is Compare,
        is_line(x.l.steps@[from + j], own, inner_place(seq![at], first)),
        made_before(x.ins(), x.l.steps@, from + j) == first + j,
    ensures
        made_before(x.ins(), x.l.steps@, from + j + 1) == first + j + 1,
        first + j < x.hs().len(),
        ({
            let hs = x.hs();
            let xs = Seq::new(
                reads.len(),
                |t: int|
                    read_as(
                        hs[inner_place(seq![at], first)(reads[t].0 as int)],
                        pick_of(x.picks, first + j, t),
                    ),
            );
            hs[first + j] == result(x.w, op, x.l.calls@, xs, (first + j, 0), to)
        }),
{
    let (n, place) = (from + j, inner_place(seq![at], first));
    let b = x.l.steps@[n];
    let hs = x.hs();
    lemma_line_says_so(x, n);
    reveal(is_line);
    reveal(same_form);
    assert(specs(b.results@).len() == b.results@.len() && specs(b.results@)[0] == to);
    assert(b.op == op);
    let xs = Seq::new(
        reads.len(),
        |t: int| read_as(hs[place(reads[t].0 as int)], pick_of(x.picks, first + j, t)),
    );
    let ys = line_reads(b, hs, x.picks, first + j);
    assert forall|t: int| 0 <= t < reads.len() implies ys[t] == xs[t] by {
        assert(own.operands@[t] == reads[t]);
        assert(b.operands@[t].0 == place(own.operands@[t].0 as int));
    }
    assert(ys =~= xs);
    assert(hs[(first + j) + 0] == result(
        x.w,
        b.op,
        x.l.calls@,
        ys,
        (first + j, 0),
        b.results@[0].spec(),
    ));
}

/// The four lines: a number, an operation on the operand and it, a number, and an operation on
/// these two.
proof fn lemma_own_four(
    x: ModuleBesideLines,
    from: int,
    own: Seq<Instruction>,
    ops: (Operation, Operation, Operation, Operation),
    (of, to): (Ty, Ty),
    (at, first): (int, int),
)
    requires
        x.right() && 0 <= from && from + 4 <= x.l.steps@.len() && own.len() == 4,
        made_before(x.ins(), x.l.steps@, from) == first,
        ops.0 is Constant && ops.1 is Binary && ops.2 is Constant && (ops.3 is Binary
            || ops.3 is Compare),
        one_of(own[0], ops.0, Seq::empty(), of),
        one_of(own[1], ops.1, seq![Val(0), Val(1)], of),
        one_of(own[2], ops.2, Seq::empty(), of),
        one_of(own[3], ops.3, seq![Val(2), Val(3)], to),
        forall|j: int|
            0 <= j < 4 ==> is_line(
                #[trigger] x.l.steps@[from + j],
                own[j],
                inner_place(seq![at], first),
            ),
    ensures
        ({
            let (hs, c) = (x.hs(), x.l.calls@);
            let none = Seq::<HloValue>::empty();
            let read = |u: int, n: int, j: int| read_as(hs[u], pick_of(x.picks, n, j));
            &&& first + 3 < hs.len()
            &&& hs[first] == result(x.w, ops.0, c, none, (first, 0), of)
            &&& hs[first + 1] == result(
                x.w,
                ops.1,
                c,
                seq![read(at, first + 1, 0), read(first, first + 1, 1)],
                (first + 1, 0),
                of,
            )
            &&& hs[first + 2] == result(x.w, ops.2, c, none, (first + 2, 0), of)
            &&& hs[first + 3] == result(
                x.w,
                ops.3,
                c,
                seq![read(first + 1, first + 3, 0), read(first + 2, first + 3, 1)],
                (first + 3, 0),
                to,
            )
        }),
{
    let (hs, place, picks) = (x.hs(), inner_place(seq![at], first), x.picks);
    let (none, p, q) = (Seq::<Val>::empty(), seq![Val(0), Val(1)], seq![Val(2), Val(3)]);
    let read = |u: int, n: int, j: int| read_as(hs[u], pick_of(picks, n, j));
    let reads = |v: Seq<Val>, n: int|
        Seq::new(v.len(), |t: int| read_as(hs[place(v[t].0 as int)], pick_of(picks, n, t)));
    assert(is_line(x.l.steps@[from + 0], own[0], place));
    lemma_own_line(x, (from, 0), own[0], (ops.0, none, of), (at, first));
    assert(is_line(x.l.steps@[from + 1], own[1], place));
    lemma_own_line(x, (from, 1), own[1], (ops.1, p, of), (at, first));
    assert(is_line(x.l.steps@[from + 2], own[2], place));
    lemma_own_line(x, (from, 2), own[2], (ops.2, none, of), (at, first));
    assert(is_line(x.l.steps@[from + 3], own[3], place));
    lemma_own_line(x, (from, 3), own[3], (ops.3, q, to), (at, first));
    assert(reads(none, first) =~= Seq::<HloValue>::empty());
    assert(reads(none, first + 2) =~= Seq::<HloValue>::empty());
    assert(reads(p, first + 1) =~= seq![read(at, first + 1, 0), read(first, first + 1, 1)]);
    assert(reads(q, first + 3) =~= seq![
        read(first + 1, first + 3, 0),
        read(first + 2, first + 3, 1),
    ]);
}

/// What the operations of the abbreviations' lines, and the abbreviations, make. The table of all
/// operations is opened in these alone.
proof fn lemma_result_constant(w: RunStart, n: Number, c: Seq<PinnedCall>, at: (int, int), to: Ty)
    ensures
        result(w, Operation::Constant(n), c, Seq::empty(), at, to) == constant(w, n, to),
{
    reveal(result);
}

proof fn lemma_result_binary(
    w: RunStart,
    op: BinaryOperation,
    c: Seq<PinnedCall>,
    (x, y): (HloValue, HloValue),
    at: (int, int),
    to: Ty,
)
    ensures
        result(w, Operation::Binary(op), c, seq![x, y], at, to) == binary(w, op, x, y, to),
{
    reveal(result);
}

proof fn lemma_result_clamp(
    w: RunStart,
    (least, most): (i64, i64),
    c: Seq<PinnedCall>,
    x: HloValue,
    at: (int, int),
    to: Ty,
)
    ensures
        result(w, Operation::Clamp { least, most }, c, seq![x], at, to) == clamp(
            w,
            at.0,
            (least as int, most as int),
            x,
            to,
        ),
{
    reveal(result);
}

proof fn lemma_result_none(w: RunStart, c: Seq<PinnedCall>, x: HloValue, at: (int, int), to: Ty)
    ensures
        result(w, Operation::IsNone, c, seq![x], at, to) == is_none(w, x, to),
{
    reveal(result);
}

/// What an abbreviation of one operand reads, and that it is the module's operation of it.
proof fn lemma_reads_one(x: ModuleBesideLines, s: int, own: Seq<Instruction>, r: Val)
    requires
        x.right() && x.follow_until(s) && 0 <= s < x.m.steps@.len(),
        x.m.steps@[s].op is Clamp || x.m.steps@[s].op is IsNone,
        replaced_by(x.m, x.l.steps@, x.z, s, own, r),
    ensures
        ({
            let (a, u) = (x.m.steps@[s], x.first(s));
            let o = a.operands@[0].0 as int;
            let (at, y) = (x.z.value[o], x.ms()[o]);
            &&& 0 <= x.z.line[s] && x.z.line[s] + 4 <= x.l.steps@.len()
            &&& 0 <= at < x.hs().len() && follows(x.hs()[at], y)
            &&& y.ty == types_before(x.m, x.m.steps@, s)[o]
            &&& x.ms()[u] == result(x.v(), a.op, x.l.calls@, seq![y], (u, 0), a.results@[0].spec())
            &&& !x.w.exact && is_first_of(x.m, s, u)
        }),
{
    reveal(reads_made);
    lemma_four_lines(x.m, x.l.steps@, x.z, s, own, r);
    let (a, u) = (x.m.steps@[s], x.first(s));
    let o = a.operands@[0].0 as int;
    lemma_line_ends(x, s);
    lemma_line_below(x, s + 1);
    assert(reads_made(x.m, s) && !x.w.exact && x.l.calls@ == x.m.calls@) by {
        reveal(ModuleBesideLines::right);
        lemma_step_there(x, s);
    }
    assert(o < u && reads_before(a, u));
    lemma_said_step(x.v(), x.ins(), x.m.calls@, x.m.steps@, s);
    assert(0 <= x.z.value[o] < x.hs().len() && follows(x.hs()[x.z.value[o]], x.ms()[o])) by {
        reveal(ModuleBesideLines::follow_until);
    }
    lemma_said_types(x, s, o);
    assert(read_by(a, x.ms()) =~= seq![x.ms()[o]]);
    assert(x.ms()[u + 0] == result(
        x.v(),
        a.op,
        x.m.calls@,
        read_by(a, x.ms()),
        (u, 0),
        a.results@[0].spec(),
    ));
}

/// The result of a clamp.
proof fn lemma_result_of_clamp(
    x: ModuleBesideLines,
    s: int,
    own: Seq<Instruction>,
    r: Val,
    (least, most): (i64, i64),
)
    requires
        x.right() && x.follow_until(s) && 0 <= s < x.m.steps@.len(),
        x.m.steps@[s].op == (Operation::Clamp { least, most }),
        replaced_by(x.m, x.l.steps@, x.z, s, own, r),
    ensures
        x.z.value[x.first(s)] == x.next(s) + 3 < x.hs().len(),
        follows(x.hs()[x.next(s) + 3], x.ms()[x.first(s)]),
{
    lemma_four_lines(x.m, x.l.steps@, x.z, s, own, r);
    reveal(are_clamp_lines);
    let (a, from, first, u) = (x.m.steps@[s], x.z.line[s], x.next(s), x.first(s));
    let o = a.operands@[0].0 as int;
    let at = x.z.value[o];
    let of = types_before(x.m, x.m.steps@, s)[o];
    assert(own.len() == 4 && a.results@[0].spec() == of);
    lemma_reads_one(x, s, own, r);
    let (hs, y, picks, c) = (x.hs(), x.ms()[o], x.picks, x.l.calls@);
    let ops = (
        Operation::Constant(Number::Int(most)),
        Operation::Binary(BinaryOperation::Minimum),
        Operation::Constant(Number::Int(least)),
        Operation::Binary(BinaryOperation::Maximum),
    );
    lemma_own_four(x, from, own, ops, (of, of), (at, first));
    let (h, p, q, t) = (
        read_as(hs[at], pick_of(picks, first + 1, 0)),
        pick_of(picks, first + 1, 1),
        pick_of(picks, first + 3, 0),
        pick_of(picks, first + 3, 1),
    );
    lemma_read_follows(hs[at], y, pick_of(picks, first + 1, 0));
    lemma_one_type(hs[at], y);
    lemma_operand_of(x, s);
    assert(x.operand_of(u) == h);
    lemma_result_constant(x.w, Number::Int(most), c, (first, 0), of);
    lemma_result_binary(
        x.w,
        BinaryOperation::Minimum,
        c,
        (h, read_as(hs[first], p)),
        (first + 1, 0),
        of,
    );
    lemma_result_constant(x.w, Number::Int(least), c, (first + 2, 0), of);
    lemma_result_binary(
        x.w,
        BinaryOperation::Maximum,
        c,
        (read_as(hs[first + 1], q), read_as(hs[first + 2], t)),
        (first + 3, 0),
        of,
    );
    lemma_result_clamp(x.v(), (least, most), c, y, (u, 0), of);
    lemma_clamp_follows((x.w, x.v()), (least, most), of, h, y, u, (p, q, t));
}

/// The result of "is no number".
proof fn lemma_result_of_none(x: ModuleBesideLines, s: int, own: Seq<Instruction>, r: Val)
    requires
        x.right() && x.follow_until(s) && 0 <= s < x.m.steps@.len(),
        x.m.steps@[s].op is IsNone && replaced_by(x.m, x.l.steps@, x.z, s, own, r),
    ensures
        x.z.value[x.first(s)] == x.next(s) + 3 < x.hs().len(),
        follows(x.hs()[x.next(s) + 3], x.ms()[x.first(s)]),
{
    lemma_four_lines(x.m, x.l.steps@, x.z, s, own, r);
    reveal(are_none_lines);
    let (a, from, first, u) = (x.m.steps@[s], x.z.line[s], x.next(s), x.first(s));
    let o = a.operands@[0].0 as int;
    let at = x.z.value[o];
    let (of, to) = (types_before(x.m, x.m.steps@, s)[o], a.results@[0].spec());
    assert(own.len() == 4);
    lemma_reads_one(x, s, own, r);
    let (hs, y, c) = (x.hs(), x.ms()[o], x.l.calls@);
    let ones = Operation::Constant(Number::Int(infinite_bits(of.element)));
    let ops = (ones, Operation::Binary(BinaryOperation::And), ones, Operation::Compare(Order::Eq));
    lemma_own_four(x, from, own, ops, (of, to), (at, first));
    assert(hs[first + 3].ty == to) by {
        let read = |u: int, n: int, j: int| read_as(hs[u], pick_of(x.picks, n, j));
        lemma_result_typed(
            x.w,
            ops.3,
            c,
            seq![read(first + 1, first + 3, 0), read(first + 2, first + 3, 1)],
            (first + 3, 0),
            to,
        );
    }
    lemma_result_none(x.v(), c, y, (u, 0), to);
    lemma_none_follows(x.v(), hs[at], y, hs[first + 3], to);
}

/// The lines of an abbreviation give one value each.
proof fn lemma_own_places(x: ModuleBesideLines, s: int, (own, r): (Seq<Instruction>, Val), j: int)
    requires
        x.right() && 0 <= s < x.m.steps@.len() && is_abbreviation(x.m.steps@[s].op),
        replaced_by(x.m, x.l.steps@, x.z, s, own, r) && 0 <= j <= own.len(),
    ensures
        0 <= x.z.line[s] && x.z.line[s] + own.len() <= x.l.steps@.len(),
        made_before(x.ins(), x.l.steps@, x.z.line[s] + j) == x.next(s) + j,
    decreases j,
{
    lemma_lines_there(x.m, x.l.steps@, x.z, s, own, r);
    lemma_line_ends(x, s);
    lemma_line_below(x, s + 1);
    if j > 0 {
        lemma_own_places(x, s, (own, r), j - 1);
        let n = x.z.line[s] + (j - 1);
        lemma_made_next(x.ins(), x.l.steps@, n);
        lemma_one_result(x, s, (own, r), j - 1);
    }
}

/// Each of them names one type, that of the abbreviation's own line.
proof fn lemma_one_result(x: ModuleBesideLines, s: int, (own, r): (Seq<Instruction>, Val), j: int)
    requires
        replaced_by(x.m, x.l.steps@, x.z, s, own, r) && 0 <= j < own.len(),
    ensures
        x.l.steps@[x.z.line[s] + j].results@.len() == 1,
        specs(x.l.steps@[x.z.line[s] + j].results@) == specs(own[j].results@),
{
    reveal(replaced_by);
    reveal(is_line);
    let b = x.l.steps@[x.z.line[s] + j];
    assert(specs(b.results@).len() == b.results@.len());
    assert(specs(own[j].results@).len() == own[j].results@.len());
}

/// Where the result of an abbreviation stands among the lines' values, and that it has the type
/// that the module's step names.
proof fn lemma_result_there(x: ModuleBesideLines, s: int, own: Seq<Instruction>, r: Val)
    requires
        x.right() && 0 <= s < x.m.steps@.len() && is_abbreviation(x.m.steps@[s].op),
        replaced_by(x.m, x.l.steps@, x.z, s, own, r),
    ensures
        ({
            let p = x.z.value[x.first(s)];
            0 <= p < x.hs().len() && x.hs()[p].ty == x.m.steps@[s].results@[0].spec()
        }),
{
    let (a, from, first) = (x.m.steps@[s], x.z.line[s], x.next(s));
    let to = a.results@[0].spec();
    let many = read_by_lines(a.op, a.operands@).len();
    let j = r.0 - many;
    assert(0 <= j < own.len() && specs(own[j].results@) == seq![to] && x.z.value[x.first(s)]
        == first + j) by {
        reveal(replaced_by);
    }
    lemma_own_places(x, s, (own, r), j);
    lemma_one_result(x, s, (own, r), j);
    let b = x.l.steps@[from + j];
    lemma_line_says_so(x, from + j);
    let xs = line_reads(b, x.hs(), x.picks, first + j);
    assert(specs(b.results@)[0] == to);
    assert(x.hs()[(first + j) + 0] == result(x.w, b.op, x.l.calls@, xs, (first + j, 0), to));
    lemma_result_typed(x.w, b.op, x.l.calls@, xs, (first + j, 0), to);
}

/// **A draw, a key and a front say nothing where nothing is said of floats.** `xs` are what they
/// read: no element of these is a number that is known.
proof fn lemma_drawn_says_nothing(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        !w.exact && (op is Luck || op is RankKey || op is Front),
        op is Luck ==> float_format(to.element),
        op is RankKey ==> forall|c: int, i: HloIndex| !(#[trigger] (xs[0].at)(c, i) is Real),
    ensures
        result(w, op, calls, xs, at, to).ty == to,
        forall|c: int, i: HloIndex| #[trigger]
            (result(w, op, calls, xs, at, to).at)(c, i) is Unknown,
{
    reveal(result);
    reveal(ranked_by_bits);
    reveal(front_of);
}

/// The result of a draw, of a key or of a front: the module says nothing of it.
proof fn lemma_result_of_drawn(x: ModuleBesideLines, s: int, own: Seq<Instruction>, r: Val)
    requires
        x.right() && x.follow_until(s) && 0 <= s < x.m.steps@.len(),
        x.m.steps@[s].op is Luck || x.m.steps@[s].op is RankKey || x.m.steps@[s].op is Front,
        replaced_by(x.m, x.l.steps@, x.z, s, own, r),
    ensures
        0 <= x.z.value[x.first(s)] < x.hs().len(),
        follows(x.hs()[x.z.value[x.first(s)]], x.ms()[x.first(s)]),
{
    let (a, u) = (x.m.steps@[s], x.first(s));
    let (ys, to) = (read_by(a, x.ms()), a.results@[0].spec());
    lemma_result_there(x, s, own, r);
    lemma_lines_there(x.m, x.l.steps@, x.z, s, own, r);
    assert(reads_made(x.m, s) && !x.w.exact) by {
        reveal(ModuleBesideLines::right);
        lemma_step_there(x, s);
    }
    assert(reads_before(a, u)) by {
        reveal(reads_made);
    }
    lemma_said_step(x.v(), x.ins(), x.m.calls@, x.m.steps@, s);
    assert(x.ms()[u + 0] == result(x.v(), a.op, x.m.calls@, ys, (u, 0), to));
    let of = picked(types_before(x.m, x.m.steps@, s), a.operands@);
    assert(lines_are(a.op, own, r, (of, to))) by {
        reveal(replaced_by);
    }
    reveal(lines_are);
    if a.op is Luck {
        crate::builder::luck::lemma_luck_row(own, r, of, to);
    }
    if a.op is RankKey {
        assert(a.operands@.len() == 2);
        let o = a.operands@[0].0 as int;
        assert(o < u);
        assert forall|c: int, i: HloIndex| !(#[trigger] (ys[0].at)(c, i) is Real) by {
            assert(follows(x.hs()[x.z.value[o]], x.ms()[o])) by {
                reveal(ModuleBesideLines::follow_until);
                assert(0 <= x.z.value[o] < x.hs().len());
            }
            lemma_at(x.hs()[x.z.value[o]], x.ms()[o], c, i);
        }
    }
    lemma_drawn_says_nothing(x.v(), a.op, x.m.calls@, ys, (u, 0), to);
    reveal(follows);
}

/// **The result of an abbreviation**: what the module says of it, one of its lines says.
proof fn lemma_result_of_lines(x: ModuleBesideLines, s: int, own: Seq<Instruction>, r: Val)
    requires
        x.right() && x.follow_until(s) && 0 <= s < x.m.steps@.len(),
        is_abbreviation(x.m.steps@[s].op) && replaced_by(x.m, x.l.steps@, x.z, s, own, r),
    ensures
        0 <= x.z.value[x.first(s)] < x.hs().len(),
        follows(x.hs()[x.z.value[x.first(s)]], x.ms()[x.first(s)]),
{
    match x.m.steps@[s].op {
        Operation::Clamp { least, most } => {
            lemma_line_ends(x, s);
            lemma_result_of_clamp(x, s, own, r, (least, most));
        },
        Operation::IsNone => {
            lemma_line_ends(x, s);
            lemma_result_of_none(x, s, own, r);
        },
        _ => {
            lemma_result_of_drawn(x, s, own, r);
        },
    }
}

/// What the module says of a value has the value's type.
proof fn lemma_said_types(x: ModuleBesideLines, s: int, u: int)
    requires
        x.right() && 0 <= s <= x.m.steps@.len() && 0 <= u < x.first(s),
        x.follow_until(s),
    ensures
        x.ms()[u].ty == types_made(x.ins(), x.m.steps@.take(s))[u],
{
    assert(each_reads(x.ins(), x.m.steps@, s)) by {
        reveal(each_reads);
        assert forall|t: int| 0 <= t < s implies reads_before(
            #[trigger] x.m.steps@[t],
            made_before(x.ins(), x.m.steps@, t),
        ) by {
            lemma_step_there(x, t);
            reveal(reads_made);
        }
    }
    lemma_module_typed(x.v(), x.ins(), x.m.calls@, x.m.steps@, s, u);
}

/// What a step gives has the types that it says.
proof fn lemma_step_typed(
    w: RunStart,
    ins: Seq<Ty>,
    calls: Seq<crate::calls::PinnedCall>,
    steps: Seq<Instruction>,
    (s, k): (int, int),
)
    requires
        0 <= s < steps.len() && 0 <= k < steps[s].results@.len(),
        reads_before(steps[s], made_before(ins, steps, s)),
    ensures
        values(w, ins, calls, steps)[made_before(ins, steps, s) + k].ty
            == steps[s].results@[k].spec(),
{
    let (a, first) = (steps[s], made_before(ins, steps, s));
    lemma_said_step(w, ins, calls, steps, s);
    let xs = read_by(a, values(w, ins, calls, steps));
    lemma_result_typed(w, a.op, calls, xs, (first, k), a.results@[k].spec());
}

/// The types before step `s`, by the step that gives each value.
proof fn lemma_type_there(ins: Seq<Ty>, steps: Seq<Instruction>, s: int, u: int)
    requires
        0 < s <= steps.len() && 0 <= u < made_before(ins, steps, s),
    ensures
        ({
            let first = made_before(ins, steps, s - 1);
            let to = types_made(ins, steps.take(s))[u];
            &&& u < first ==> to == types_made(ins, steps.take(s - 1))[u]
            &&& u >= first ==> u - first < steps[s - 1].results@.len() && to == steps[s
                - 1].results@[u - first].spec()
        }),
{
    lemma_made_next(ins, steps, s - 1);
}

/// Each of the first `s` steps reads what is made before it.
#[verifier::opaque]
spec fn each_reads(ins: Seq<Ty>, steps: Seq<Instruction>, s: int) -> bool {
    forall|t: int| 0 <= t < s ==> reads_before(#[trigger] steps[t], made_before(ins, steps, t))
}

/// The same of any program.
proof fn lemma_module_typed(
    w: RunStart,
    ins: Seq<Ty>,
    calls: Seq<crate::calls::PinnedCall>,
    steps: Seq<Instruction>,
    s: int,
    u: int,
)
    requires
        0 <= s <= steps.len() && 0 <= u < made_before(ins, steps, s),
        each_reads(ins, steps, s),
    ensures
        values(w, ins, calls, steps)[u].ty == types_made(ins, steps.take(s))[u],
    decreases s,
{
    if s == 0 {
        assert(steps.take(0) =~= Seq::<Instruction>::empty());
        lemma_said_input(w, ins, calls, steps, u);
    } else {
        lemma_type_there(ins, steps, s, u);
        assert(each_reads(ins, steps, s - 1) && reads_before(
            steps[s - 1],
            made_before(ins, steps, s - 1),
        )) by {
            reveal(each_reads);
        }
        let first = made_before(ins, steps, s - 1);
        if u < first {
            lemma_module_typed(w, ins, calls, steps, s - 1, u);
        } else {
            let (a, k) = (steps[s - 1], u - first);
            lemma_step_typed(w, ins, calls, steps, (s - 1, k));
        }
    }
}

/// Before the first step there are the inputs.
proof fn lemma_follow_at_start(x: ModuleBesideLines)
    requires
        x.right(),
    ensures
        x.follow_until(0),
{
    let (w, v) = (x.w, x.v());
    assert(x.m.steps@.take(0) =~= Seq::<Instruction>::empty());
    assert(x.first(0) == x.ins().len() == x.m.inputs@.len());
    assert forall|u: int| 0 <= u < x.first(0) implies 0 <= #[trigger] x.z.value[u] < x.hs().len()
        && follows(x.hs()[x.z.value[u]], x.ms()[u]) by {
        reveal(ModuleBesideLines::right);
        reveal(all_stand);
        assert(x.z.value[u] == u);
        lemma_line_input((w, x.picks), x.ins(), x.l.calls@, x.l.steps@, u);
        lemma_said_input(v, x.ins(), x.m.calls@, x.m.steps@, u);
        let to = x.ins()[u];
        if !float_format(to.element) {
            assert forall|c: int, i: HloIndex|
                follows_at(#[trigger] (w.inputs[u])(c, i), (v.inputs[u])(c, i)) by {
                reveal(inputs_whole);
            }
        }
        lemma_made_follows((w, v), to, w.inputs[u], v.inputs[u]);
    }
    reveal(ModuleBesideLines::follow_until);
}

/// One step more.
proof fn lemma_follow_next(x: ModuleBesideLines, s: int)
    requires
        x.right() && x.follow_until(s) && 0 <= s < x.m.steps@.len(),
    ensures
        x.follow_until(s + 1),
{
    reveal(step_stands);
    let (a, first, next) = (x.m.steps@[s], x.first(s), x.next(s));
    lemma_made_next(x.ins(), x.m.steps@, s);
    assert(step_stands(x.m, x.l.steps@, x.z, s)) by {
        reveal(ModuleBesideLines::right);
        reveal(all_stand);
    }
    assert forall|u: int| 0 <= u < x.first(s + 1) implies 0 <= #[trigger] x.z.value[u]
        < x.hs().len() && follows(x.hs()[x.z.value[u]], x.ms()[u]) by {
        if u < first {
            reveal(ModuleBesideLines::follow_until);
        } else if is_abbreviation(a.op) {
            let (own, r) = choose|own: Seq<Instruction>, r: Val| #[trigger]
                replaced_by(x.m, x.l.steps@, x.z, s, own, r);
            lemma_lines_there(x.m, x.l.steps@, x.z, s, own, r);
            lemma_result_of_lines(x, s, own, r);
        } else {
            let k = u - first;
            assert(x.z.value[values_before(x.m, x.m.steps@, s) + k] == next + k);
            lemma_result_of_line(x, s, k);
        }
    }
    reveal(ModuleBesideLines::follow_until);
}

/// All of them.
proof fn lemma_follow_until(x: ModuleBesideLines, s: int)
    requires
        x.right() && 0 <= s <= x.m.steps@.len(),
    ensures
        x.follow_until(s),
    decreases s,
{
    if s == 0 {
        lemma_follow_at_start(x);
    } else {
        lemma_follow_until(x, s - 1);
        lemma_follow_next(x, s - 1);
    }
}

/// An output is a value of the module, and the lines' output is that value's place.
proof fn lemma_output_place(x: ModuleBesideLines, o: int)
    requires
        x.right() && 0 <= o < x.m.outputs@.len(),
    ensures
        ({
            let u = x.m.outputs@[o].0 as int;
            x.l.outputs@[o].0 == x.z.value[u] && u < x.first(x.m.steps@.len() as int)
        }),
{
    reveal(ModuleBesideLines::right);
    reveal(all_stand);
    assert(x.z.value.len() == values_before(x.m, x.m.steps@, x.m.steps@.len() as int));
    assert(x.l.outputs@[o].0 == x.z.value[x.m.outputs@[o].0 as int]);
}

/// **Whatever the lines of the text say, the module says nothing else**, for some record of what
/// the run has of its own, whichever integers each line finds where nothing is said.
pub proof fn theorem_lines_say(m: Module, l: Module, w: RunStart, picks: LinePicks) -> (own:
    RunsOwn)
    requires
        is_written_out(m, l) && writes(l),
        !w.exact && inputs_whole(w, specs(m.inputs@)),
    ensures
        is_own(own) && outputs_follow(w, picks, l, m, own),
{
    reveal(is_written_out);
    let z = choose|z: LinePlaces| #[trigger] all_stand(m, l, z);
    let x = ModuleBesideLines { m, l, z, w, picks };
    assert(x.right()) by {
        reveal(ModuleBesideLines::right);
        reveal(all_stand);
    }
    let n = m.steps@.len() as int;
    lemma_follow_until(x, n);
    lemma_own_right(x);
    assert(m.steps@.take(n) =~= m.steps@);
    assert(outputs_follow(w, picks, l, m, x.own())) by {
        reveal(outputs_follow);
        assert forall|o: int| 0 <= o < m.outputs@.len() implies follows(
            x.hs()[l.outputs@[o].0 as int],
            x.ms()[(#[trigger] m.outputs@[o]).0 as int],
        ) by {
            let u = m.outputs@[o].0 as int;
            lemma_output_place(x, o);
            reveal(ModuleBesideLines::follow_until);
            assert(0 <= x.z.value[u] < x.hs().len());
        }
    }
    x.own()
}

} // verus!
