//! **A program run on all chips in step.** Between two collectives each chip runs in a thread of
//! its own.
use std::sync::Arc;
use std::time::{Duration, Instant};

use coral_backend_compiled_driver::arrays::ArrayType;

use crate::calls::{KernelStandIns, NanOrder};
use crate::places::{
    broadcast, concatenate, equal_pair, put_rows, slice, take_along, take_rows, transpose,
};
use crate::program::{count, Groups, TextOp, TextProgram, TextStep};
use crate::value::ChipValue;
use crate::{compute, value};

/// One chip's inputs or outputs, in the program's order.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgramValues {
    /// The values.
    pub values: Vec<Arc<ChipValue>>,
}

/// The values of one chip that a later operation reads.
type Values = Vec<Option<Arc<ChipValue>>>;

/// The step after which nobody reads each value; past the last step for an output.
fn last_reads(program: &TextProgram) -> Vec<usize> {
    let mut last = vec![0; program.values];
    for (at, step) in program.steps.iter().enumerate() {
        for v in &step.operands {
            last[*v] = at;
        }
    }
    for v in &program.outputs {
        last[*v] = program.steps.len();
    }
    last
}

/// The operands of step `at`. A value that nobody reads later is taken away, so its one owner may
/// change it where it lies.
fn operands(
    values: &mut Values,
    step: &TextStep,
    at: usize,
    last: &[usize],
) -> Result<Vec<Arc<ChipValue>>, String> {
    let read: Option<Vec<_>> = step.operands.iter().map(|v| values[*v].clone()).collect();
    for v in &step.operands {
        if last[*v] == at {
            values[*v] = None;
        }
    }
    read.ok_or_else(|| "it reads a value that nobody has made".to_string())
}

fn put(values: &mut Values, step: &TextStep, made: Vec<ChipValue>) {
    for (k, v) in made.into_iter().enumerate() {
        values[step.first + k] = Some(Arc::new(v));
    }
}

/// `x` under the shape of `to`.
fn reshape(x: &Arc<ChipValue>, to: &ArrayType) -> ChipValue {
    value::ChipValue {
        of: to.clone(),
        ..ChipValue::clone(x)
    }
}

/// An operation that takes longer than this is named with its time, so that a slow program says
/// which of its operations are.
const LONG: Duration = Duration::from_millis(250);

/// Says that `step` on chip `chip` took long since `began`, if it did.
fn say_if_long(step: &TextStep, chip: usize, began: Instant) {
    let took = began.elapsed();
    if took > LONG {
        println!(
            "line {} took {took:?} on chip {chip}: {:?} to {:?}",
            step.line, step.op, step.results
        );
    }
}

/// What the function `own` gives chip `chip` for `x`.
fn called(
    own: &TextProgram,
    chip: usize,
    x: Vec<Arc<ChipValue>>,
    kernels: &KernelStandIns,
) -> Result<Vec<ChipValue>, String> {
    let last = last_reads(own);
    let mut values: Values = x.into_iter().map(Some).collect();
    values.resize(own.values, None);
    for (at, step) in own.steps.iter().enumerate() {
        let made = operands(&mut values, step, at, &last)
            .and_then(|x| one(own, step, chip, x, kernels))
            .map_err(|why| format!("line {}, {:?}: {why}", step.line, step.op))?;
        put(&mut values, step, made);
    }
    let given = own.outputs.iter().map(|v| values[*v].as_deref().cloned());
    let given: Option<Vec<ChipValue>> = given.collect();
    given.ok_or_else(|| "nothing made what it gives".to_string())
}

/// What `step` of `program` makes on chip `chip`.
fn one(
    program: &TextProgram,
    step: &TextStep,
    chip: usize,
    x: Vec<Arc<ChipValue>>,
    kernels: &KernelStandIns,
) -> Result<Vec<ChipValue>, String> {
    if let TextOp::Call(name) = &step.op {
        let made = match (kernels.find(name), program.functions.get(name)) {
            (Some(kernel), _) => kernel(&x, &step.results)?,
            (None, Some(own)) => called(own, chip, x, kernels)?,
            (None, None) => return Err(format!("no kernel stands for the function `{name}`")),
        };
        let types: Vec<&ArrayType> = made.iter().map(|v| &v.of).collect();
        let whole = |v: &ChipValue| count(&v.of.dims) == Some(v.numbers.len());
        if types != step.results.iter().collect::<Vec<_>>() || !made.iter().all(whole) {
            return Err(format!("the kernel for `{name}` gave {types:?}"));
        }
        return Ok(made);
    }
    if let TextOp::SortDescending = step.op {
        // Another order on each chip: nothing makes them agree.
        let nans = match kernels.nans {
            NanOrder::Any(seed) => NanOrder::Any(seed << 8 | chip as u64),
            other => other,
        };
        let x: Vec<_> = x.iter().map(|v| &**v).collect();
        return Ok(compute::sort_descending(&x, nans));
    }
    let to = step.results.first().ok_or("it makes nothing")?;
    let n = count(&to.dims).ok_or("its result is too large")?;
    let made = match (&step.op, &x[..]) {
        (TextOp::Constant(number), _) => compute::constant(*number, to, n),
        (TextOp::ReplicaId, _) => {
            compute::constant(crate::program::Splat::Whole(chip as i64), to, 1)
        }
        (TextOp::Iota(dim), _) => compute::iota(to, *dim),
        (TextOp::Convert, [x]) => compute::convert(x, to),
        (TextOp::BitcastConvert, [x]) => compute::bitcast(x, to),
        (TextOp::Unary(op), [x]) => compute::unary(*op, x),
        (TextOp::Binary(op), [a, b]) => compute::binary(*op, a, b),
        (TextOp::Compare(order), [a, b]) => compute::compare(*order, a, b, to),
        (TextOp::Select, [on, yes, no]) => compute::select(on, yes, no),
        (TextOp::Reshape, [x]) => reshape(x, to),
        (TextOp::Barrier, [x]) => ChipValue::clone(x),
        (TextOp::Transpose(perm), [x]) => transpose(x, to, perm),
        (TextOp::BroadcastInDim(at), [x]) => broadcast(x, to, at),
        (TextOp::Slice(from, _), [x]) => slice(x, to, from),
        (TextOp::Concatenate(dim), parts) => {
            concatenate(&parts.iter().map(|p| &**p).collect::<Vec<_>>(), to, *dim)
        }
        (TextOp::DotGeneral(d), [a, b]) => compute::dot(a, b, d, to),
        (TextOp::TakeRows, [x, at]) => take_rows(x, at, to),
        (TextOp::TakeAlong, [x, at]) => take_along(x, at, to),
        (TextOp::Reduce(op, dims), [x, start]) => compute::reduce(*op, x, start, dims, to),
        (TextOp::PutRows(all_differ), _) => {
            let mut x = x.into_iter();
            let (Some(own), Some(at), Some(rows)) = (x.next(), x.next(), x.next()) else {
                return Err("it lacks an operand".into());
            };
            if let (true, Some([a, b])) = (*all_differ && kernels.holds_promises, equal_pair(&at)) {
                return Err(format!(
                    "rows {a} and {b} both go to entry {}, and the text promises that no two \
                     indices are equal",
                    at.whole(a)
                ));
            }
            put_rows(Arc::unwrap_or_clone(own), &at, &rows, *all_differ)
        }
        _ => return Err("it lacks an operand".into()),
    };
    Ok(vec![made])
}

/// What a collective gives each chip of `x`, which has every chip's operand.
fn join(step: &TextStep, x: &[Arc<ChipValue>]) -> Result<Vec<ChipValue>, String> {
    let to = step.results.first().ok_or("it makes nothing")?;
    let mut out: Vec<Option<ChipValue>> = vec![None; x.len()];
    let groups: &Groups = match &step.op {
        TextOp::AllReduce(_, groups)
        | TextOp::AllGather(_, groups)
        | TextOp::AllToAll { groups, .. } => groups,
        _ => return Err("it is no collective".into()),
    };
    for group in groups.chips.chunks(groups.parts.max(1)) {
        let parts: Vec<&ChipValue> = group.iter().map(|c| &*x[*c]).collect();
        let given: Vec<ChipValue> = match &step.op {
            TextOp::AllReduce(op, _) => vec![compute::fold_chips(*op, &parts); group.len()],
            TextOp::AllGather(dim, _) => vec![concatenate(&parts, to, *dim); group.len()],
            TextOp::AllToAll { split, join, .. } => {
                let mut piece = parts[0].of.clone();
                piece.dims[*split] = to.dims[*split];
                let own = |at: usize| {
                    let mut from = vec![0; piece.dims.len()];
                    from[*split] = at as u64 * piece.dims[*split];
                    let cut: Vec<_> = parts.iter().map(|p| slice(p, &piece, &from)).collect();
                    concatenate(&cut.iter().collect::<Vec<_>>(), to, *join)
                };
                (0..group.len()).map(own).collect()
            }
            _ => return Err("it is no collective".into()),
        };
        for (chip, given) in group.iter().zip(given) {
            out[*chip] = Some(given);
        }
    }
    let all: Option<Vec<ChipValue>> = out.into_iter().collect();
    all.ok_or_else(|| "a chip is in no group".to_string())
}

/// Runs `program` once on every chip. `inputs` has one list for each chip, as the program's
/// signature says. An error names the line of the text and the chip.
pub fn run(
    program: &TextProgram,
    inputs: Vec<ProgramValues>,
    kernels: &KernelStandIns,
) -> Result<Vec<ProgramValues>, String> {
    let last = last_reads(program);
    let mut chips: Vec<Values> = inputs
        .into_iter()
        .map(|own| {
            let mut values: Values = own.values.into_iter().map(Some).collect();
            values.resize(program.values, None);
            values
        })
        .collect();
    let steps = &program.steps;
    let mut at = 0;
    while at < steps.len() {
        let step = &steps[at];
        let say =
            |step: &TextStep, why: String| format!("line {}, {:?}: {why}", step.line, step.op);
        if step.op.joins() {
            let began = Instant::now();
            let read: Result<Vec<_>, String> = chips
                .iter_mut()
                .map(|v| operands(v, step, at, &last))
                .collect();
            let read = read.map_err(|why| say(step, why))?;
            let own: Vec<_> = read.into_iter().flatten().collect();
            let made = join(step, &own).map_err(|why| say(step, why))?;
            for (values, made) in chips.iter_mut().zip(made) {
                put(values, step, vec![made]);
            }
            say_if_long(step, 0, began);
            at += 1;
            continue;
        }
        let end = steps[at..]
            .iter()
            .position(|s| s.op.joins())
            .map_or(steps.len(), |n| at + n);
        let (last, from) = (&last, at);
        let stretch = |chip: usize, values: &mut Values| -> Result<(), String> {
            for (at, step) in steps.iter().enumerate().take(end).skip(from) {
                let began = Instant::now();
                let made = operands(values, step, at, last)
                    .and_then(|x| one(program, step, chip, x, kernels))
                    .map_err(|why| format!("chip {chip}, {}", say(step, why)))?;
                put(values, step, made);
                if chip == 0 {
                    say_if_long(step, chip, began);
                }
            }
            Ok(())
        };
        if let [values] = &mut chips[..] {
            stretch(0, values)?;
        } else {
            std::thread::scope(|s| {
                let running: Vec<_> = chips
                    .iter_mut()
                    .enumerate()
                    .map(|(chip, values)| s.spawn(move || stretch(chip, values)))
                    .collect();
                running.into_iter().try_for_each(|r| {
                    r.join()
                        .unwrap_or_else(|_| Err("a chip's thread broke off".into()))
                })
            })?;
        }
        at = end;
    }
    let outputs = |own: &Values| {
        let values: Option<Vec<_>> = program.outputs.iter().map(|v| own[*v].clone()).collect();
        Some(ProgramValues { values: values? })
    };
    let all: Option<Vec<ProgramValues>> = chips.iter().map(outputs).collect();
    all.ok_or_else(|| "nothing made an output".to_string())
}
