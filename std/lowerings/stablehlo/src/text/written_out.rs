//! **A module with a line for each step, in checked code** (`Module::written_out`), and the text of
//! any finished module (`Module::checked_text`). A value's name has the number of its line, so the
//! text of the module that comes of it is the text of the module that went in.
use crate::builder::{
    all_copied, copied, fits::same_type, front::front_lines, luck::luck_lines, rank::key_lines,
    refuse,
};
use crate::checked::alike::are_alike;
use crate::ir::{
    BinaryOperation, DimensionLists, Element, Instruction, Module, Number, Operation, Order, Type,
    Val,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{lines::*, text::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{a_run::has_runs, module::specs};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};

verus! {

// ---------------------------------------------------------------- The table of abbreviations
/// Whether the step stands for several lines.
fn abbreviates(op: &Operation) -> (r: bool)
    ensures
        r == is_abbreviation(*op),
{
    matches!(
        op,
        Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::Front { .. }
    )
}

/// A line that gives one value.
fn line_of(op: Operation, operands: Vec<Val>, of: &Type) -> (r: Instruction)
    ensures
        one_of(r, op, operands@, of.spec()),
{
    let results: Vec<Type> = vec![copied(of)];
    proof {
        assert(results@.len() == 1 && results@[0].spec() == of.spec());
        assert(specs(results@) =~= seq![of.spec()]);
    }
    Instruction { op, operands, results }
}

/// The lines of a clamp.
fn clamp_steps(of: &Type, least: i64, most: i64) -> (r: Vec<Instruction>)
    ensures
        are_clamp_lines(r@, Val(4), of.spec(), (least, most)),
{
    proof {
        reveal(are_clamp_lines);
    }
    let mut steps: Vec<Instruction> = Vec::new();
    let (smaller, larger) = (vec![Val(0), Val(1)], vec![Val(2), Val(3)]);
    proof {
        assert(smaller@ =~= seq![Val(0), Val(1)]);
        assert(larger@ =~= seq![Val(2), Val(3)]);
    }
    steps.push(line_of(Operation::Constant(Number::Int(most)), Vec::new(), of));
    steps.push(line_of(Operation::Binary(BinaryOperation::Minimum), smaller, of));
    steps.push(line_of(Operation::Constant(Number::Int(least)), Vec::new(), of));
    steps.push(line_of(Operation::Binary(BinaryOperation::Maximum), larger, of));
    steps
}

/// The lines of "is no number", of the bits of a bf16 or an f32.
fn none_steps(of: &Type) -> (r: Vec<Instruction>)
    requires
        of.element is U16 || of.element is U32,
    ensures
        are_none_lines(r@, Val(4), of.spec()),
{
    proof {
        reveal(are_none_lines);
    }
    let ones: i64 = match of.element {
        Element::U16 => 0x7F80,
        _ => 0x7F80_0000,
    };
    let to = Type { element: Element::Bool, shape: slice_to_vec(&of.shape) };
    let mut steps: Vec<Instruction> = Vec::new();
    let (masked, compared) = (vec![Val(0), Val(1)], vec![Val(2), Val(3)]);
    proof {
        assert(masked@ =~= seq![Val(0), Val(1)]);
        assert(compared@ =~= seq![Val(2), Val(3)]);
        assert(to.spec() == truths_of(of.spec()));
    }
    steps.push(line_of(Operation::Constant(Number::Int(ones)), Vec::new(), of));
    steps.push(line_of(Operation::Binary(BinaryOperation::And), masked, of));
    steps.push(line_of(Operation::Constant(Number::Int(ones)), Vec::new(), of));
    steps.push(line_of(Operation::Compare(Order::Eq), compared, &to));
    steps
}

/// **The lines of an abbreviation** whose operands are of the types `of` and whose result is of
/// type `to`, and which value is the result. A new abbreviation has its row here.
fn lines_for(op: &Operation, of: &[Type], to: &Type) -> (r: Result<
    (Vec<Instruction>, Val),
    EmitError,
>)
    ensures
        r matches Ok((own, v)) ==> lines_are(*op, own@, v, (specs(of@), to.spec())),
{
    if of.is_empty() {
        return refuse("lines", "an abbreviation that reads nothing");
    }
    proof {
        reveal(lines_are);
        assert(specs(of@).len() == of@.len() && specs(of@)[0] == of@[0].spec());
    }
    let first = &of[0];
    match op {
        Operation::Clamp { least, most } => {
            if of.len() != 1 || !same_type(to, first) {
                return refuse("clamp", "a result of another type");
            }
            Ok((clamp_steps(first, *least, *most), Val(4)))
        },
        Operation::IsNone => {
            if of.len() != 1 || !matches!(first.element, Element::U16 | Element::U32)
                || !are_truths(to, first) {
                return refuse("no number", "the bits of neither a bf16 nor an f32");
            }
            Ok((none_steps(first), Val(4)))
        },
        Operation::Luck => luck_lines(of, to),
        Operation::RankKey { none_first } => {
            if of.len() != 2 || !same_type(to, &of[1]) {
                return refuse("rank key", "a result of another type");
            }
            proof {
                assert(specs(of@)[1] == of@[1].spec());
            }
            key_lines(of, *none_first)
        },
        Operation::Front { bits } => {
            if !are_truths(to, first) {
                return refuse("front", "a result of another type");
            }
            front_lines(of, *bits)
        },
        _ => refuse("lines", "a step that is one line"),
    }
}

/// Whether `to` are truth values of the shape of `of`.
fn are_truths(to: &Type, of: &Type) -> (r: bool)
    ensures
        r == (to.spec() == truths_of(of.spec())),
{
    let truths = Type { element: Element::Bool, shape: slice_to_vec(&of.shape) };
    proof {
        assert(truths.spec() == truths_of(of.spec()));
    }
    same_type(to, &truths)
}

/// Those of the step's operands that the lines read; `None` for a key of nothing.
fn lines_read(op: &Operation, operands: &[Val]) -> (r: Option<Vec<Val>>)
    ensures
        r matches Some(read) ==> read@ == read_by_lines(*op, operands@),
{
    if !matches!(op, Operation::RankKey { .. }) {
        return Some(slice_to_vec(operands));
    }
    if operands.is_empty() {
        return None;
    }
    let read = slice_to_vec(slice_subrange(operands, 1, operands.len()));
    proof {
        assert(read@ =~= operands@.skip(1));
    }
    Some(read)
}

/// The types of these values, by those of all so far; `None` if one of them is not made yet.
fn types_read(vs: &[Val], types: &[Type]) -> (r: Option<Vec<Type>>)
    ensures
        r matches Some(of) ==> specs(of@) == picked(specs(types@), vs@) && forall|j: int|
            0 <= j < vs@.len() ==> (#[trigger] vs@[j]).0 < types@.len(),
{
    let mut of: Vec<Type> = Vec::new();
    let mut j: usize = 0;
    while j < vs.len()
        invariant
            j <= vs@.len() && of@.len() == j,
            forall|i: int| 0 <= i < j ==> (#[trigger] vs@[i]).0 < types@.len(),
            forall|i: int|
                0 <= i < j ==> (#[trigger] of@[i]).spec() == types@[vs@[i].0 as int].spec(),
        decreases vs@.len() - j,
    {
        let v = vs[j].0 as usize;
        if v >= types.len() {
            return None;
        }
        of.push(copied(&types[v]));
        j += 1;
    }
    proof {
        let all = picked(specs(types@), vs@);
        assert forall|i: int| 0 <= i < vs@.len() implies specs(of@)[i] == all[i] by {
            assert(of@[i].spec() == types@[vs@[i].0 as int].spec());
        }
        assert(specs(of@) =~= all);
    }
    Some(of)
}

/// Whether value `v` is made by one of these lines, which read `many` values, and has this type.
pub(crate) fn makes(own: &[Instruction], many: usize, v: Val, to: &Type) -> (r: bool)
    ensures
        r ==> is_made(own@, many as nat, v, to.spec()),
{
    let v = v.0 as usize;
    if v < many || v - many >= own.len() {
        return false;
    }
    let line = &own[v - many];
    let r = line.results.len() == 1 && same_type(&line.results[0], to);
    proof {
        if r {
            assert(specs(line.results@) =~= seq![to.spec()]);
        }
    }
    r
}

// ---------------------------------------------------------------- One line
fn lists_copied(d: &DimensionLists) -> (r: DimensionLists)
    ensures
        r.first@ == d.first@ && r.second@ == d.second@,
{
    DimensionLists { first: slice_to_vec(&d.first), second: slice_to_vec(&d.second) }
}

/// The same operation once more.
fn operation_copied(op: &Operation) -> (r: Operation)
    ensures
        same_form(*op, r),
{
    proof {
        reveal(same_form);
    }
    match op {
        Operation::Constant(n) => Operation::Constant(*n),
        Operation::Iota { dim } => Operation::Iota { dim: *dim },
        Operation::ChipIndex => Operation::ChipIndex,
        Operation::Convert => Operation::Convert,
        Operation::BitcastConvert => Operation::BitcastConvert,
        Operation::Unary(u) => Operation::Unary(*u),
        Operation::Binary(b) => Operation::Binary(*b),
        Operation::Compare(o) => Operation::Compare(*o),
        Operation::Select => Operation::Select,
        Operation::Reshape => Operation::Reshape,
        Operation::Barrier => Operation::Barrier,
        Operation::Transpose { perm } => Operation::Transpose { perm: slice_to_vec(perm) },
        Operation::BroadcastInDim { dims } => Operation::BroadcastInDim {
            dims: slice_to_vec(dims),
        },
        Operation::Slice { from, to } => Operation::Slice {
            from: slice_to_vec(from),
            to: slice_to_vec(to),
        },
        Operation::Concatenate { dim } => Operation::Concatenate { dim: *dim },
        Operation::DotGeneral { batch, contract } => Operation::DotGeneral {
            batch: lists_copied(batch),
            contract: lists_copied(contract),
        },
        Operation::TakeRows => Operation::TakeRows,
        Operation::TakeAlong => Operation::TakeAlong,
        Operation::PutRows => Operation::PutRows,
        Operation::PutRowsAllDiffer => Operation::PutRowsAllDiffer,
        Operation::Reduce { fold, dims } => Operation::Reduce {
            fold: *fold,
            dims: slice_to_vec(dims),
        },
        Operation::Clamp { least, most } => Operation::Clamp { least: *least, most: *most },
        Operation::IsNone => Operation::IsNone,
        Operation::Luck => Operation::Luck,
        Operation::RankKey { none_first } => Operation::RankKey { none_first: *none_first },
        Operation::Front { bits } => Operation::Front { bits: *bits },
        Operation::SortDescending => Operation::SortDescending,
        Operation::AllReduce { parts } => Operation::AllReduce { parts: *parts },
        Operation::AllGather(cut) => Operation::AllGather(*cut),
        Operation::AllToAll { from, to } => Operation::AllToAll { from: *from, to: *to },
        Operation::Call { call } => Operation::Call { call: *call },
    }
}

/// The numbers of values.
pub(crate) open spec fn numbers_of(now: Seq<Val>) -> Seq<int> {
    now.map_values(|v: Val| v.0 as int)
}

/// The step reads values of the first `many`.
spec fn reads_known(a: Instruction, many: int) -> bool {
    forall|j: int| 0 <= j < a.operands@.len() ==> (#[trigger] a.operands@[j]).0 < many
}

/// The new numbers of these values, which all have one.
spec fn are_numbers(t: Seq<Val>, vs: Seq<Val>, now: Seq<Val>) -> bool {
    &&& t.len() == vs.len()
    &&& forall|j: int| 0 <= j < vs.len() ==> (#[trigger] vs[j]).0 < now.len()
    &&& forall|j: int| 0 <= j < vs.len() ==> (#[trigger] t[j]).0 == now[vs[j].0 as int].0
}

/// They; `None` if one has none.
fn numbers_now(vs: &[Val], now: &[Val]) -> (r: Option<Vec<Val>>)
    ensures
        r matches Some(t) ==> are_numbers(t@, vs@, now@),
{
    let mut t: Vec<Val> = Vec::new();
    let mut j: usize = 0;
    while j < vs.len()
        invariant
            j <= vs@.len(),
            t@.len() == j,
            forall|i: int| 0 <= i < j ==> (#[trigger] vs@[i]).0 < now@.len(),
            forall|i: int| 0 <= i < j ==> (#[trigger] t@[i]).0 == now@[vs@[i].0 as int].0,
        decreases vs@.len() - j,
    {
        let v = vs[j].0 as usize;
        if v >= now.len() {
            return None;
        }
        t.push(now[v]);
        j += 1;
    }
    Some(t)
}

/// Step `a` with its operands by their new numbers; `None` if it reads a value that has none.
fn renumbered(a: &Instruction, now: &[Val]) -> (r: Option<Instruction>)
    ensures
        r matches Some(b) ==> reads_known(*a, now@.len() as int) && is_line(
            b,
            *a,
            by_number(numbers_of(now@)),
        ),
{
    let Some(operands) = numbers_now(a.operands.as_slice(), now) else {
        return None;
    };
    let results = all_copied(&a.results);
    let op = operation_copied(&a.op);
    proof {
        reveal(is_line);
        assert(specs(results@) =~= specs(a.results@));
    }
    Some(Instruction { op, operands, results })
}

/// A line is one for every way to number values that gives the same numbers to what it reads.
proof fn lemma_line_by(
    b: Instruction,
    a: Instruction,
    p: spec_fn(int) -> int,
    q: spec_fn(int) -> int,
    many: int,
)
    requires
        is_line(b, a, p),
        reads_known(a, many),
        forall|u: int| 0 <= u < many ==> #[trigger] p(u) == q(u),
    ensures
        is_line(b, a, q),
{
    reveal(is_line);
    assert forall|j: int| 0 <= j < a.operands@.len() implies (#[trigger] b.operands@[j]).0 == q(
        a.operands@[j].0 as int,
    ) by {
        assert(p(a.operands@[j].0 as int) == q(a.operands@[j].0 as int));
    }
}

// ---------------------------------------------------------------- So far
/// The values that one step more has made.
proof fn lemma_one_more(m: Module, steps: Seq<Instruction>, s: int)
    requires
        0 <= s < steps.len(),
    ensures
        types_before(m, steps, s + 1) == types_before(m, steps, s) + specs(steps[s].results@),
        values_before(m, steps, s + 1) == values_before(m, steps, s) + steps[s].results@.len(),
{
    let now = steps.take(s + 1);
    assert(now.drop_last() =~= steps.take(s));
    assert(now.last() == steps[s]);
    assert(specs(steps[s].results@).len() == steps[s].results@.len());
}

/// The first `n` steps of `m` stand in `lines`: step `s` from line `line[s]` on, and value `v` of
/// `m` has the number `now[v]`.
#[verifier::opaque]
spec fn so_far(m: Module, lines: Seq<Instruction>, line: Seq<int>, now: Seq<Val>, n: int) -> bool {
    let z = LinePlaces { line, value: numbers_of(now) };
    &&& line.len() == n + 1 && line[0] == 0 && line[n] == lines.len()
    &&& now.len() == values_before(m, m.steps@, n)
    &&& m.inputs@.len() <= now.len()
    &&& forall|i: int| 0 <= i < m.inputs@.len() ==> #[trigger] z.value[i] == i
    &&& forall|s: int|
        #![trigger step_stands(m, lines, z, s)]
        0 <= s < n ==> step_stands(m, lines, z, s) && in_reach(m, lines, z, s)
}

/// What step `s` speaks of is there: its lines, what it reads, and what it gives.
spec fn in_reach(m: Module, lines: Seq<Instruction>, z: LinePlaces, s: int) -> bool {
    let first = values_before(m, m.steps@, s);
    &&& 0 <= z.line[s] <= z.line[s + 1] <= lines.len()
    &&& reads_known(m.steps@[s], first)
    &&& 0 <= first && first + m.steps@[s].results@.len() <= z.value.len()
}

/// What the lines of an abbreviation read is among what the step reads.
proof fn lemma_read_known(a: Instruction, many: int)
    requires
        reads_known(a, many),
        a.op is RankKey ==> a.operands@.len() == 2,
    ensures
        forall|j: int|
            0 <= j < read_by_lines(a.op, a.operands@).len() ==> (#[trigger] read_by_lines(
                a.op,
                a.operands@,
            )[j]).0 < many,
{
    let read = read_by_lines(a.op, a.operands@);
    assert forall|j: int| 0 <= j < read.len() implies (#[trigger] read[j]).0 < many by {
        if a.op is RankKey {
            assert(read[j] == a.operands@[j + 1]);
        } else {
            assert(read[j] == a.operands@[j]);
        }
    }
}

/// A step stands where it stood when lines and values are added.
proof fn lemma_still(
    m: Module,
    (lines, more): (Seq<Instruction>, Seq<Instruction>),
    (z, y): (LinePlaces, LinePlaces),
    s: int,
)
    requires
        0 <= s < m.steps@.len(),
        s + 1 < z.line.len() && z.line.len() <= y.line.len(),
        y.line[s] == z.line[s] && y.line[s + 1] == z.line[s + 1],
        z.value == y.value.take(z.value.len() as int) && z.value.len() <= y.value.len(),
        step_stands(m, lines, z, s) && in_reach(m, lines, z, s),
    ensures
        step_stands(m, lines + more, y, s) && in_reach(m, lines + more, y, s),
{
    reveal(replaced_by);
    reveal(step_stands);
    let (a, from, all) = (m.steps@[s], z.line[s], lines + more);
    let first = values_before(m, m.steps@, s);
    assert(all.take(from) =~= lines.take(from));
    assert forall|u: int| 0 <= u < z.value.len() implies #[trigger] y.value[u] == z.value[u] by {}
    if is_abbreviation(a.op) {
        let (own, v) = choose|own: Seq<Instruction>, v: Val| #[trigger]
            replaced_by(m, lines, z, s, own, v);
        assert(replaced_by(m, lines, z, s, own, v));
        reveal(lines_are);
        let read = read_by_lines(a.op, a.operands@);
        let place = inner_place(placed(read, z.value), values_before(m, lines, from));
        lemma_read_known(a, first);
        assert(placed(read, y.value) =~= placed(read, z.value));
        assert(y.value[first] == z.value[first]);
        assert(values_before(m, all, from) == values_before(m, lines, from));
        assert forall|j: int| 0 <= j < own.len() implies is_own_line(
            #[trigger] all[from + j],
            own[j],
            place,
        ) by {
            let b = lines[from + j];
            assert(is_own_line(b, own[j], place));
            assert(all[from + j] == b);
        }
        assert(replaced_by(m, all, y, s, own, v));
    } else {
        assert(all[from] == lines[from]);
        lemma_line_by(all[from], a, by_number(z.value), by_number(y.value), first);
        assert forall|k: int| 0 <= k < a.results@.len() implies y.value[#[trigger] (first + k)]
            == values_before(m, all, from) + k by {
            assert(z.value[first + k] == values_before(m, lines, from) + k);
        }
    }
}

/// **One step more**: if it stands in the lines behind those so far, all do.
proof fn lemma_grown(
    m: Module,
    (lines, more): (Seq<Instruction>, Seq<Instruction>),
    line: Seq<int>,
    (now, new): (Seq<Val>, Seq<Val>),
    n: int,
)
    requires
        so_far(m, lines, line, now, n),
        0 <= n < m.steps@.len(),
        reads_known(m.steps@[n], now.len() as int),
        new.len() == m.steps@[n].results@.len(),
        step_stands(
            m,
            lines + more,
            LinePlaces {
                line: line.push((lines + more).len() as int),
                value: numbers_of(now + new),
            },
            n,
        ),
    ensures
        so_far(m, lines + more, line.push((lines + more).len() as int), now + new, n + 1),
{
    reveal(so_far);
    let all = lines + more;
    let z = LinePlaces { line, value: numbers_of(now) };
    let y = LinePlaces { line: line.push(all.len() as int), value: numbers_of(now + new) };
    lemma_one_more(m, m.steps@, n);
    assert(z.value =~= y.value.take(z.value.len() as int));
    assert forall|i: int| 0 <= i < m.inputs@.len() implies #[trigger] y.value[i] == i by {
        assert(z.value[i] == i);
    }
    assert forall|s: int| #![trigger step_stands(m, all, y, s)] 0 <= s < n + 1 implies step_stands(
        m,
        all,
        y,
        s,
    ) && in_reach(m, all, y, s) by {
        if s < n {
            assert(step_stands(m, lines, z, s));
            lemma_still(m, (lines, more), (z, y), s);
        }
    }
}

// ---------------------------------------------------------------- One step written out
/// What a step adds: its lines, and the numbers of its results.
struct Added {
    /// The lines.
    lines: Vec<Instruction>,
    /// The numbers.
    now: Vec<Val>,
}

/// The step stands in these lines behind the ones so far, and gives as many values as it has
/// results.
spec fn added_right(
    m: Module,
    lines: Seq<Instruction>,
    line: Seq<int>,
    now: Seq<Val>,
    s: int,
    more: Added,
) -> bool {
    let all = lines + more.lines@;
    &&& reads_known(m.steps@[s], now.len() as int)
    &&& more.now@.len() == m.steps@[s].results@.len()
    &&& step_stands(
        m,
        all,
        LinePlaces { line: line.push(all.len() as int), value: numbers_of(now + more.now@) },
        s,
    )
}

/// A step that is one line. `next`: how many values the lines have.
fn one_line(
    m: &Module,
    s: usize,
    now: &[Val],
    next: u32,
    Ghost(lines): Ghost<Seq<Instruction>>,
    Ghost(line): Ghost<Seq<int>>,
) -> (r: Result<Added, EmitError>)
    requires
        s < m.steps@.len() && !is_abbreviation(m.steps@[s as int].op),
        line.len() == s + 1 && line[s as int] == lines.len(),
        now@.len() == values_before(*m, m.steps@, s as int),
        next == values_before(*m, lines, lines.len() as int),
    ensures
        r matches Ok(more) ==> added_right(*m, lines, line, now@, s as int, more),
{
    proof {
        reveal(step_stands);
    }
    let a = &m.steps[s];
    let Some(b) = renumbered(a, now) else {
        return refuse("lines", "a step reads a value that is not made before it");
    };
    let many = a.results.len();
    if many as u64 > (u32::MAX - next) as u64 {
        return refuse("lines", "more values than 32 bits count");
    }
    let mut new: Vec<Val> = Vec::new();
    while new.len() < many
        invariant
            new@.len() <= many,
            many as u64 <= (u32::MAX - next) as u64,
            forall|k: int| 0 <= k < new@.len() ==> (#[trigger] new@[k]).0 == next + k,
        decreases many - new@.len(),
    {
        new.push(Val(next + new.len() as u32));
    }
    let own: Vec<Instruction> = vec![b];
    proof {
        assert(own@ =~= seq![b]);
    }
    let more = Added { lines: own, now: new };
    proof {
        let (all, i) = (lines + more.lines@, s as int);
        let (first, had) = (now@.len() as int, numbers_of(now@));
        let z = LinePlaces { line: line.push(all.len() as int), value: numbers_of(now@ + new@) };
        assert(all[lines.len() as int] == b);
        assert(all.take(lines.len() as int) =~= lines);
        assert(lines.take(lines.len() as int) =~= lines);
        lemma_line_by(b, *a, by_number(had), by_number(z.value), first);
        assert forall|k: int| 0 <= k < a.results@.len() implies z.value[#[trigger] (first + k)]
            == next + k by {
            assert((now@ + new@)[first + k] == new@[k]);
        }
    }
    Ok(more)
}

/// The lines of an abbreviation stand behind the ones so far.
proof fn lemma_several_stand(
    m: Module,
    (lines, out): (Seq<Instruction>, Seq<Instruction>),
    line: Seq<int>,
    (now, new): (Seq<Val>, Seq<Val>),
    s: int,
    xs: Seq<Val>,
    (own, v): (Seq<Instruction>, Val),
)
    requires
        0 <= s < m.steps@.len() && is_abbreviation(m.steps@[s].op),
        m.steps@[s].results@.len() == 1,
        line.len() == s + 1 && line[s] == lines.len(),
        now.len() == values_before(m, m.steps@, s),
        out.len() == own.len() && new.len() == 1,
        ({
            let (a, to) = (m.steps@[s], m.steps@[s].results@[0].spec());
            let read = read_by_lines(a.op, a.operands@);
            let place = inner_place(numbers_of(xs), values_before(m, lines, lines.len() as int));
            &&& lines_are(a.op, own, v, (picked(types_before(m, m.steps@, s), a.operands@), to))
            &&& is_made(own, read.len(), v, to) && are_numbers(xs, read, now)
            &&& new[0].0 == place(v.0 as int)
            &&& forall|i: int| 0 <= i < own.len() ==> is_own_line(#[trigger] out[i], own[i], place)
        }),
    ensures
        step_stands(
            m,
            lines + out,
            LinePlaces {
                line: line.push((lines + out).len() as int),
                value: numbers_of(now + new),
            },
            s,
        ),
{
    reveal(replaced_by);
    reveal(step_stands);
    let (all, from, a) = (lines + out, lines.len() as int, m.steps@[s]);
    let first = now.len() as int;
    let read = read_by_lines(a.op, a.operands@);
    let z = LinePlaces { line: line.push(all.len() as int), value: numbers_of(now + new) };
    assert(all.take(from) =~= lines);
    assert(lines.take(from) =~= lines);
    let next = values_before(m, lines, from);
    let place = inner_place(numbers_of(xs), next);
    assert(z.line[s] == from && z.line[s + 1] == from + own.len());
    assert forall|j: int| 0 <= j < read.len() implies placed(read, z.value)[j]
        == #[trigger] xs[j].0 by {
        assert(read[j].0 < now.len());
        assert((now + new)[read[j].0 as int] == now[read[j].0 as int]);
    }
    assert(placed(read, z.value) =~= numbers_of(xs));
    assert((now + new)[first] == new[0] && z.value[first] == new[0].0);
    assert(values_before(m, all, from) == next);
    assert forall|j: int| 0 <= j < own.len() implies is_own_line(
        #[trigger] all[from + j],
        own[j],
        place,
    ) by {
        assert(all[from + j] == out[j]);
    }
    assert(replaced_by(m, all, z, s, own, v));
}

/// The lines of an abbreviation by their new numbers, and the numbers of its values: first those of
/// what it reads, `xs`, and then one of each line, from `next` on.
pub(crate) fn own_renumbered(own: &[Instruction], xs: Vec<Val>, next: u32) -> (r: Result<
    (Vec<Instruction>, Vec<Val>),
    EmitError,
>)
    requires
        own@.len() as u64 <= (u32::MAX - next) as u64,
    ensures
        r matches Ok((out, inner)) ==> {
            let place = inner_place(numbers_of(xs@), next as int);
            &&& out@.len() == own@.len() && inner@.len() == xs@.len() + own@.len()
            &&& forall|u: int| 0 <= u < inner@.len() ==> (#[trigger] inner@[u]).0 == place(u)
            &&& forall|i: int|
                0 <= i < own@.len() ==> is_own_line(#[trigger] out@[i], own@[i], place)
        },
{
    let ghost (many, place) = (xs@.len(), inner_place(numbers_of(xs@), next as int));
    let mut inner = xs;
    let mut out: Vec<Instruction> = Vec::new();
    let mut j: usize = 0;
    while j < own.len()
        invariant
            j <= own@.len(),
            own@.len() as u64 <= (u32::MAX - next) as u64,
            out@.len() == j && inner@.len() == many + j,
            many == xs@.len() && place == inner_place(numbers_of(xs@), next as int),
            forall|u: int| 0 <= u < inner@.len() ==> (#[trigger] inner@[u]).0 == place(u),
            forall|i: int| 0 <= i < j ==> is_own_line(#[trigger] out@[i], own@[i], place),
        decreases own@.len() - j,
    {
        let line = &own[j];
        if line.results.len() != 1 || abbreviates(&line.op)
            || matches!(
            line.op,
            Operation::Call { .. }
        ) {
            return refuse("lines", "a line of an abbreviation that is no plain one");
        }
        let Some(b) = renumbered(line, inner.as_slice()) else {
            return refuse("lines", "a step reads a value that is not made before it");
        };
        proof {
            let p = by_number(numbers_of(inner@));
            assert forall|u: int| 0 <= u < inner@.len() implies #[trigger] p(u) == place(u) by {
                assert(p(u) == inner@[u].0);
            }
            lemma_line_by(b, own@[j as int], p, place, inner@.len() as int);
        }
        out.push(b);
        inner.push(Val(next + j as u32));
        j += 1;
    }
    Ok((out, inner))
}

/// A step that stands for several lines.
fn several_lines(
    m: &Module,
    s: usize,
    types: &[Type],
    now: &[Val],
    next: u32,
    Ghost(lines): Ghost<Seq<Instruction>>,
    Ghost(line): Ghost<Seq<int>>,
) -> (r: Result<Added, EmitError>)
    requires
        s < m.steps@.len() && is_abbreviation(m.steps@[s as int].op),
        line.len() == s + 1 && line[s as int] == lines.len(),
        now@.len() == values_before(*m, m.steps@, s as int),
        specs(types@) == types_before(*m, m.steps@, s as int),
        next == values_before(*m, lines, lines.len() as int),
    ensures
        r matches Ok(more) ==> added_right(*m, lines, line, now@, s as int, more),
{
    let a = &m.steps[s];
    if a.results.len() != 1 {
        return refuse("lines", "an abbreviation of another form");
    }
    let (Some(of), Some(read)) = (
        types_read(a.operands.as_slice(), types),
        lines_read(&a.op, a.operands.as_slice()),
    ) else {
        return refuse("lines", "a step reads a value that is not made before it");
    };
    let Some(xs) = numbers_now(read.as_slice(), now) else {
        return refuse("lines", "a step reads a value that is not made before it");
    };
    let (own, v) = lines_for(&a.op, of.as_slice(), &a.results[0])?;
    if own.len() as u64 > (u32::MAX - next) as u64 {
        return refuse("lines", "more values than 32 bits count");
    }
    if !makes(own.as_slice(), xs.len(), v, &a.results[0]) {
        return refuse("lines", "a result that no line of the abbreviation makes");
    }
    let ghost at = xs@;
    let (out, inner) = own_renumbered(own.as_slice(), xs, next)?;
    let new: Vec<Val> = vec![inner[v.0 as usize]];
    let more = Added { lines: out, now: new };
    proof {
        assert(specs(types@).len() == types@.len());
        assert(new@ =~= seq![inner@[v.0 as int]]);
        assert(new@[0] == inner@[v.0 as int]);
        lemma_several_stand(*m, (lines, out@), line, (now@, new@), s as int, at, (own@, v));
    }
    Ok(more)
}

// ---------------------------------------------------------------- The whole
/// What a step adds, whichever it is. `types` are those of the values so far.
fn step_lines(
    m: &Module,
    s: usize,
    types: &[Type],
    now: &[Val],
    next: u32,
    Ghost(lines): Ghost<Seq<Instruction>>,
    Ghost(line): Ghost<Seq<int>>,
) -> (r: Result<Added, EmitError>)
    requires
        s < m.steps@.len(),
        line.len() == s + 1 && line[s as int] == lines.len(),
        now@.len() == values_before(*m, m.steps@, s as int),
        specs(types@) == types_before(*m, m.steps@, s as int),
        next == values_before(*m, lines, lines.len() as int),
    ensures
        r matches Ok(more) ==> added_right(*m, lines, line, now@, s as int, more),
{
    if abbreviates(&m.steps[s].op) {
        several_lines(m, s, types, now, next, Ghost(lines), Ghost(line))
    } else {
        one_line(m, s, now, next, Ghost(lines), Ghost(line))
    }
}

/// The module's inputs: their types, and each by its own number.
fn inputs_first(m: &Module) -> (r: (Vec<Type>, Vec<Val>))
    requires
        m.inputs@.len() <= u32::MAX,
    ensures
        specs(r.0@) == specs(m.inputs@),
        so_far(*m, Seq::empty(), seq![0int], r.1@, 0),
        r.1@.len() == values_before(*m, m.steps@, 0),
{
    let mut now: Vec<Val> = Vec::new();
    let mut j: usize = 0;
    while j < m.inputs.len()
        invariant
            j <= m.inputs@.len() <= u32::MAX,
            now@.len() == j,
            forall|i: int| 0 <= i < j ==> (#[trigger] now@[i]).0 == i,
        decreases m.inputs@.len() - j,
    {
        now.push(Val(j as u32));
        j += 1;
    }
    proof {
        assert(m.steps@.take(0) =~= Seq::<Instruction>::empty());
        assert(specs(m.inputs@).len() == m.inputs@.len());
        reveal(so_far);
    }
    (all_copied(&m.inputs), now)
}

/// **Where all steps stand, the lines are the module written out.**
proof fn lemma_whole(m: Module, l: Module, line: Seq<int>, now: Seq<Val>)
    requires
        l.chips == m.chips && l.takes == m.takes && l.gives == m.gives && l.inputs == m.inputs,
        l.in_place == m.in_place && l.calls == m.calls,
        so_far(m, l.steps@, line, now, m.steps@.len() as int),
        are_numbers(l.outputs@, m.outputs@, now),
    ensures
        is_written_out(m, l),
{
    let z = LinePlaces { line, value: numbers_of(now) };
    let n = m.steps@.len() as int;
    reveal(so_far);
    assert forall|k: int| 0 <= k < n implies #[trigger] step_stands(m, l.steps@, z, k)
        && reads_made(m, k) by {
        assert(step_stands(m, l.steps@, z, k));
        assert(in_reach(m, l.steps@, z, k));
        assert(reads_known(m.steps@[k], values_before(m, m.steps@, k)));
        reveal(reads_made);
    }
    assert forall|o: int|
        #![trigger l.outputs@[o]]
        0 <= o < m.outputs@.len() implies m.outputs@[o].0 < z.value.len() && l.outputs@[o].0
        == z.value[m.outputs@[o].0 as int] by {
        assert(m.outputs@[o].0 < now.len());
    }
    assert(all_stand(m, l, z)) by {
        reveal(all_stand);
    }
    reveal(is_written_out);
}

impl Module {
    /// **This module with each abbreviation written out.**
    ///
    /// # Errors
    /// A step that reads a value which is not made before it, an abbreviation without lines, or
    /// more values than 32 bits count. The builder makes none of them.
    pub fn written_out(self) -> (r: Result<Module, EmitError>)
        ensures
            r matches Ok(l) ==> is_written_out(self, l),
    {
        if self.inputs.len() as u64 > u32::MAX as u64 {
            return refuse("lines", "more values than 32 bits count");
        }
        let (mut types, mut now) = inputs_first(&self);
        let mut lines: Vec<Instruction> = Vec::new();
        let mut next: u32 = self.inputs.len() as u32;
        let ghost mut line: Seq<int> = seq![0int];
        let mut s: usize = 0;
        proof {
            assert(self.steps@.take(0) =~= Seq::<Instruction>::empty());
            assert(lines@ =~= Seq::<Instruction>::empty());
            assert(lines@.take(0) =~= Seq::<Instruction>::empty());
            assert(specs(self.inputs@).len() == self.inputs@.len());
        }
        while s < self.steps.len()
            invariant
                s <= self.steps@.len(),
                so_far(self, lines@, line, now@, s as int),
                line.len() == s + 1 && line[s as int] == lines@.len(),
                now@.len() == values_before(self, self.steps@, s as int),
                specs(types@) == types_before(self, self.steps@, s as int),
                next == values_before(self, lines@, lines@.len() as int),
            decreases self.steps@.len() - s,
        {
            let mut more = step_lines(
                &self,
                s,
                types.as_slice(),
                now.as_slice(),
                next,
                Ghost(lines@),
                Ghost(line),
            )?;
            let ghost (had, all) = (lines@, lines@ + more.lines@);
            proof {
                lemma_grown(self, (lines@, more.lines@), line, (now@, more.now@), s as int);
                lemma_one_more(self, self.steps@, s as int);
                line = line.push(all.len() as int);
            }
            let Some(count) = values_with(more.lines.as_slice(), next, &self, Ghost(had)) else {
                return refuse("lines", "more values than 32 bits count");
            };
            next = count;
            let mut results = all_copied(&self.steps[s].results);
            let ghost (before, new) = (types@, results@);
            types.append(&mut results);
            proof {
                assert(specs(new) =~= specs(self.steps@[s as int].results@));
                assert(specs(types@) =~= specs(before) + specs(new));
            }
            now.append(&mut more.now);
            lines.append(&mut more.lines);
            s += 1;
        }
        let Some(outputs) = numbers_now(self.outputs.as_slice(), now.as_slice()) else {
            return refuse("lines", "an output that is no value of the module");
        };
        let ghost m = self;
        let l = Module {
            chips: self.chips,
            takes: self.takes,
            inputs: self.inputs,
            steps: lines,
            gives: self.gives,
            outputs,
            in_place: self.in_place,
            calls: self.calls,
        };
        proof {
            lemma_whole(m, l, line, now@);
        }
        Ok(l)
    }

    /// **The text of a finished module**: that of the lines that it stands for. This is the one
    /// function that who checks a text calls.
    ///
    /// # Errors
    /// A module that no text says.
    pub fn checked_text(self) -> (r: Result<Vec<u8>, EmitError>)
        ensures
            r matches Ok(t) ==> exists|l: Module| #[trigger]
                is_written_out(self, l) && writes(l) && t@ == text_of(l),
    {
        Ok(self.text_and_runs()?.0)
    }

    /// The same, and whether each line gives elements of the type that it names, so that what the
    /// lines say is what a run can give (`has_runs`).
    ///
    /// # Errors
    /// A module that no text says.
    pub(crate) fn text_and_runs(self) -> (r: Result<(Vec<u8>, bool), EmitError>)
        ensures
            r matches Ok((t, runs)) ==> exists|l: Module| #[trigger]
                is_written_out(self, l) && writes(l) && t@ == text_of(l) && (runs ==> has_runs(l)),
    {
        let ghost m = self;
        let l = self.written_out()?;
        let runs = are_alike(&l);
        match l.written() {
            Some(t) => {
                proof {
                    assert(is_written_out(m, l) && writes(l) && t@ == text_of(l));
                }
                Ok((t, runs))
            },
            None => refuse("text", "a step that no line says"),
        }
    }
}

/// How many values there are behind `more` lines.
fn values_with(
    more: &[Instruction],
    next: u32,
    m: &Module,
    Ghost(lines): Ghost<Seq<Instruction>>,
) -> (r: Option<u32>)
    requires
        next == values_before(*m, lines, lines.len() as int),
    ensures
        r matches Some(n) ==> n == values_before(*m, lines + more@, (lines + more@).len() as int),
{
    let mut n: u32 = next;
    let mut j: usize = 0;
    let ghost all = lines + more@;
    proof {
        assert(all.take(lines.len() as int) =~= lines);
        assert(lines.take(lines.len() as int) =~= lines);
    }
    while j < more.len()
        invariant
            j <= more@.len(),
            all == lines + more@,
            n == values_before(*m, all, lines.len() + j),
        decreases more@.len() - j,
    {
        let many = more[j].results.len();
        if many as u64 > (u32::MAX - n) as u64 {
            return None;
        }
        proof {
            assert(all[lines.len() + j] == more@[j as int]);
            lemma_one_more(*m, all, lines.len() + j);
        }
        n += many as u32;
        j += 1;
    }
    Some(n)
}

} // verus!
