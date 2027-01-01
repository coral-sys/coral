//! **A program as data**, read from its text ([`crate::text`]) and checked: each operation's
//! operands and results have types that fit it ([`fits`]).
use std::collections::BTreeMap;

use coral_backend_compiled_driver::arrays::{ArrayType, Element, ProgramParameter, ProgramSignature};

use crate::numbers::is_real;

/// An operation on each element alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs, reason = "each is the StableHLO operation of its name")]
pub enum SingleOp {
    Negate,
    Exponential,
    Log,
    LogPlusOne,
    Sqrt,
    Rsqrt,
    Tanh,
    Cosine,
    Sine,
    Not,
}

/// An operation on two elements at the same place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs, reason = "each is the StableHLO operation of its name")]
pub enum PairOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
    Maximum,
    Minimum,
    And,
    Or,
    Xor,
    ShiftLeft,
    ShiftRightLogical,
}

/// How two elements are compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs, reason = "the usual names")]
pub enum CompareWay {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// The number that stands at every place of a constant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Splat {
    /// Of a floating-point type.
    Real(f32),
    /// Of an integer type, or a truth value.
    Whole(i64),
}

/// The chips in groups of one size. Each chip is in one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Groups {
    /// The chips, group after group.
    pub chips: Vec<usize>,
    /// How many chips a group has, at least one.
    pub parts: usize,
}

/// An operation, in the one form in which the emitter writes it.
#[derive(Clone, Debug, PartialEq)]
pub enum TextOp {
    /// One number everywhere.
    Constant(Splat),
    /// Each element is its index along this dimension.
    Iota(usize),
    /// The chip's own number.
    ReplicaId,
    /// The same numbers in another type.
    Convert,
    /// The same bits in another type of the same size.
    BitcastConvert,
    /// Each element alone.
    Unary(SingleOp),
    /// Two at the same place.
    Binary(PairOp),
    /// A truth value a place.
    Compare(CompareWay),
    /// The second operand where the first is true, else the third.
    Select,
    /// The same elements in the same order under another shape.
    Reshape,
    /// The operand as it is.
    Barrier,
    /// Dimension `i` of the result is this dimension of the operand.
    Transpose(Vec<usize>),
    /// Dimension `i` of the operand is this dimension of the result.
    BroadcastInDim(Vec<usize>),
    /// The indices from the first list on, to before the second.
    Slice(Vec<u64>, Vec<u64>),
    /// One operand behind the other along this dimension.
    Concatenate(usize),
    /// Sums of products.
    DotGeneral(Dot),
    /// `gather` of whole entries of the first dimension. An index outside is taken to the nearest
    /// one inside.
    TakeRows,
    /// `gather` of elements along the last dimension, for each index of the others.
    TakeAlong,
    /// `scatter` that replaces whole entries of the first dimension. An index outside writes
    /// nothing. With `true` the text promises that no two indices are equal, those outside
    /// included; a program that breaks this has no known result.
    PutRows(bool),
    /// These dimensions folded away, beginning with the second operand.
    Reduce(PairOp, Vec<usize>),
    /// The operands in the descending order of the first along the last dimension. Equal ones keep
    /// their order.
    SortDescending,
    /// The fold of a group's operands, on each of its chips.
    AllReduce(PairOp, Groups),
    /// A group's operands one behind the other along this dimension, on each of its chips.
    AllGather(usize, Groups),
    /// The parts that a chip of a group gets from each, one behind the other along `join` in the
    /// group's order. Each cuts its own operand along `split` into as many equal parts as the group
    /// has chips, and a chip's place in the group says which are its own.
    AllToAll {
        /// The dimension that is cut.
        split: usize,
        /// The dimension along which the parts lie then.
        join: usize,
        /// The chips that give one another their parts.
        groups: Groups,
    },
    /// A function of the module, by its name: a pinned kernel, or one in
    /// [`TextProgram::functions`].
    Call(String),
}

impl TextOp {
    /// Whether it needs the operands of all chips.
    pub fn joins(&self) -> bool {
        matches!(
            self,
            TextOp::AllReduce(..) | TextOp::AllGather(..) | TextOp::AllToAll { .. }
        )
    }
}

/// The dimensions of a `dot_general`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Dot {
    /// Batch dimensions of the first and of the second operand.
    pub batch: (Vec<usize>, Vec<usize>),
    /// Contracted dimensions of each.
    pub contract: (Vec<usize>, Vec<usize>),
}

impl Dot {
    /// The dimensions of an operand with the lengths `of` that are neither batch nor contracted.
    pub fn rest(of: &[u64], batch: &[usize], contract: &[usize]) -> Vec<usize> {
        (0..of.len())
            .filter(|d| !batch.contains(d) && !contract.contains(d))
            .collect()
    }
}

/// One operation of the program.
#[derive(Clone, Debug, PartialEq)]
pub struct TextStep {
    /// What it does.
    pub op: TextOp,
    /// The values that it reads.
    pub operands: Vec<usize>,
    /// The first value that it makes. The others follow it.
    pub first: usize,
    /// What it makes.
    pub results: Vec<ArrayType>,
    /// Its line in the text, from 1.
    pub line: usize,
}

/// A program for all chips. Values are numbered: the inputs, then what each step makes.
#[derive(Clone, Debug, PartialEq)]
pub struct TextProgram {
    /// How many chips run it.
    pub chips: usize,
    /// What it takes and gives.
    pub signature: ProgramSignature,
    /// For each input, the output that is written into its memory.
    pub into: Vec<Option<usize>>,
    /// The operations, in order.
    pub steps: Vec<TextStep>,
    /// The values that it gives.
    pub outputs: Vec<usize>,
    /// How many values there are.
    pub values: usize,
    /// The functions that it may call and that say themselves what they do: plain operations of one
    /// chip alone, without a call. A kernel's is not among them.
    pub functions: BTreeMap<String, TextProgram>,
}

/// The input of a program with this mark of donation.
pub fn parameter(of: ArrayType, into: Option<usize>) -> ProgramParameter {
    ProgramParameter {
        of,
        donated: into.is_some(),
    }
}

/// The number of elements. `None` when they do not fit the number.
pub fn count(dims: &[u64]) -> Option<usize> {
    let n = dims.iter().try_fold(1u64, |n, d| n.checked_mul(*d))?;
    usize::try_from(n).ok()
}

fn ascending(dims: &[usize], rank: usize) -> bool {
    dims.windows(2).all(|w| w[0] < w[1]) && dims.iter().all(|d| *d < rank)
}

fn permutes(perm: &[usize], rank: usize) -> bool {
    perm.len() == rank && (0..rank).all(|d| perm.contains(&d))
}

/// The dimensions but `out`, in order.
fn without(dims: &[u64], out: &[usize]) -> Vec<u64> {
    let left = dims.iter().enumerate().filter(|(d, _)| !out.contains(d));
    left.map(|(_, n)| *n).collect()
}

/// The dimensions with `n` at `dim`.
fn with(dims: &[u64], dim: usize, n: u64) -> Vec<u64> {
    let each = dims.iter().enumerate();
    each.map(|(d, m)| if d == dim { n } else { *m }).collect()
}

fn dot_shape(a: &[u64], b: &[u64], dot: &Dot) -> Option<Vec<u64>> {
    let pairs = |x: &[usize], y: &[usize]| {
        x.len() == y.len()
            && x.iter()
                .zip(y)
                .all(|(i, j)| a.get(*i).is_some() && a.get(*i) == b.get(*j))
    };
    let once = |x: &[usize], y: &[usize]| {
        let all: Vec<_> = x.iter().chain(y).collect();
        (1..all.len()).all(|i| !all[..i].contains(&all[i]))
    };
    let (batch, contract) = (&dot.batch, &dot.contract);
    if !pairs(&batch.0, &batch.1)
        || !pairs(&contract.0, &contract.1)
        || !once(&batch.0, &contract.0)
        || !once(&batch.1, &contract.1)
    {
        return None;
    }
    let mut to: Vec<u64> = batch.0.iter().map(|d| a[*d]).collect();
    to.extend(Dot::rest(a, &batch.0, &contract.0).iter().map(|d| a[*d]));
    to.extend(Dot::rest(b, &batch.1, &contract.1).iter().map(|d| b[*d]));
    Some(to)
}

fn unary_has(op: SingleOp, e: Element) -> bool {
    match op {
        SingleOp::Not => !is_real(e),
        SingleOp::Negate => e != Element::Bool,
        _ => is_real(e),
    }
}

fn binary_has(op: PairOp, e: Element) -> bool {
    match op {
        PairOp::And | PairOp::Or | PairOp::Xor => !is_real(e),
        PairOp::ShiftLeft | PairOp::ShiftRightLogical => !is_real(e) && e != Element::Bool,
        PairOp::Maximum | PairOp::Minimum => true,
        _ => e != Element::Bool,
    }
}

/// Whether `op` on operands of the types `from` gives results of the types `to`. A [`TextOp::Call`]
/// is judged by its function's own types.
pub fn fits(op: &TextOp, from: &[&ArrayType], to: &[ArrayType]) -> bool {
    let is_index = |t: &ArrayType| t.element == Element::I32;
    if let TextOp::Call(_) = op {
        return true;
    }
    if let TextOp::SortDescending = op {
        return from.first().is_some_and(|k| !k.dims.is_empty())
            && from.iter().all(|t| t.dims == from[0].dims)
            && from.len() == to.len()
            && from.iter().zip(to).all(|(f, t)| *f == t);
    }
    let [to] = to else { return false };
    let same = |dims: &[u64]| to.dims == dims;
    match (op, from) {
        (TextOp::Constant(n), []) => matches!(n, Splat::Real(_)) == is_real(to.element),
        (TextOp::Iota(d), []) => *d < to.dims.len() && to.element != Element::Bool,
        (TextOp::ReplicaId, []) => same(&[]) && to.element == Element::U32,
        (TextOp::Convert, [x]) => same(&x.dims),
        (TextOp::BitcastConvert, [x]) => same(&x.dims) && x.element.bytes() == to.element.bytes(),
        (TextOp::Unary(op), [x]) => *x == to && unary_has(*op, x.element),
        (TextOp::Binary(op), [a, b]) => a == b && *a == to && binary_has(*op, a.element),
        (TextOp::Compare(_), [a, b]) => a == b && same(&a.dims) && to.element == Element::Bool,
        (TextOp::Select, [on, yes, no]) => {
            on.element == Element::Bool && on.dims == yes.dims && yes == no && *yes == to
        }
        (TextOp::Barrier, [x]) => *x == to,
        (TextOp::Reshape, [x]) => {
            x.element == to.element && count(&x.dims).is_some() && count(&x.dims) == count(&to.dims)
        }
        (TextOp::Transpose(perm), [x]) => {
            x.element == to.element
                && permutes(perm, x.dims.len())
                && same(&perm.iter().map(|d| x.dims[*d]).collect::<Vec<_>>())
        }
        (TextOp::BroadcastInDim(at), [x]) => {
            x.element == to.element
                && at.len() == x.dims.len()
                && ascending(at, to.dims.len())
                && at
                    .iter()
                    .zip(&x.dims)
                    .all(|(d, n)| *n == 1 || to.dims[*d] == *n)
        }
        (TextOp::Slice(first, end), [x]) => {
            let r = x.dims.len();
            x.element == to.element
                && first.len() == r
                && end.len() == r
                && (0..r).all(|d| first[d] <= end[d] && end[d] <= x.dims[d])
                && same(&(0..r).map(|d| end[d] - first[d]).collect::<Vec<_>>())
        }
        (TextOp::Concatenate(d), [x, ..]) => {
            let all = from.iter().map(|t| t.dims.get(*d).copied().unwrap_or(0));
            let fit = |t: &&ArrayType| {
                t.element == to.element
                    && t.dims.len() == x.dims.len()
                    && without(&t.dims, &[*d]) == without(&x.dims, &[*d])
            };
            *d < x.dims.len() && from.iter().all(fit) && same(&with(&x.dims, *d, all.sum()))
        }
        (TextOp::DotGeneral(dot), [a, b]) => {
            a.element == b.element
                && is_real(a.element) == is_real(to.element)
                && a.element != Element::Bool
                && dot_shape(&a.dims, &b.dims, dot).is_some_and(|s| same(&s))
        }
        (TextOp::TakeRows, [x, at]) => {
            x.dims.first().is_some_and(|n| *n > 0)
                && x.element == to.element
                && is_index(at)
                && same(&[&at.dims, &x.dims[1..]].concat())
        }
        (TextOp::TakeAlong, [x, at]) => {
            let last = x.dims.len().wrapping_sub(1);
            x.element == to.element
                && is_index(at)
                && x.dims.last().is_some_and(|n| *n > 0)
                && at.dims.len() == x.dims.len()
                && at.dims[..last] == x.dims[..last]
                && same(&at.dims)
        }
        (TextOp::PutRows(_), [x, at, rows]) => {
            *x == to
                && x.element == rows.element
                && is_index(at)
                && at.dims.len() == 1
                && !x.dims.is_empty()
                && rows.dims == with(&x.dims, 0, at.dims[0])
        }
        (TextOp::Reduce(op, dims), [x, start]) => {
            x.element == to.element
                && start.element == x.element
                && start.dims.is_empty()
                && binary_has(*op, x.element)
                && ascending(dims, x.dims.len())
                && same(&without(&x.dims, dims))
        }
        (TextOp::AllReduce(op, _), [x]) => *x == to && binary_has(*op, x.element),
        (TextOp::AllGather(d, groups), [x]) => {
            let n = |n: &u64| n.checked_mul(groups.parts as u64);
            x.element == to.element
                && x.dims
                    .get(*d)
                    .and_then(n)
                    .is_some_and(|n| same(&with(&x.dims, *d, n)))
        }
        (
            TextOp::AllToAll {
                split,
                join,
                groups,
            },
            [x],
        ) => {
            let parts = groups.parts.max(1) as u64;
            let (Some(cut), Some(own)) = (x.dims.get(*split), x.dims.get(*join)) else {
                return false;
            };
            x.element == to.element
                && split != join
                && cut.is_multiple_of(parts)
                && own
                    .checked_mul(parts)
                    .is_some_and(|all| same(&with(&with(&x.dims, *split, cut / parts), *join, all)))
        }
        _ => false,
    }
}
