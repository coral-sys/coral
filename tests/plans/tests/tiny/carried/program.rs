//! **The made-up convolution as a program for the CPU**, so that a session runs a model with a kept
//! state. The word `kept * r + j` of the table `to` is the unit of the state after row `j` of piece
//! `r`; with `kept` 1 it is that of the state after the piece's last row.
use super::draft_writes::in_form;
use super::*;
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_plan_schema::data::ArgWire;
use coral_plan_schema::kernel::BatchBucketListWire;
use std::cell::Cell;

thread_local! {
    static FAR: Cell<bool> = const { Cell::new(false) };
}

/// Planted as long as it lives: the state after a row is the one after the row after it, where the
/// piece has one.
pub(crate) struct OneTooFar(());

impl OneTooFar {
    pub(crate) fn plant() -> OneTooFar {
        FAR.set(true);
        OneTooFar(())
    }
}

/// The next test may run on this thread.
impl Drop for OneTooFar {
    fn drop(&mut self) {
        FAR.set(false);
    }
}

/// The contract of the program, whose facts have the form of the library's ([`library_facts`]),
/// with two numbers more: the requests of the class, and how many states of each are kept. A class
/// with [`kernel::KEPT`] rows for each request keeps them all.
fn build(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let each = need.bucket.tokens == need.bucket.requests * kernel::KEPT;
    let mut b = if each {
        in_form(need)?
    } else {
        kernel::build(need)?
    };
    let number = |n: u64| {
        let linear = LinearWire {
            constant: n as i64,
            terms: vec![],
            stride_terms: vec![],
        };
        ArgWire::Scalar {
            value: AffineWire {
                linear,
                words: vec![],
            },
            width: 8,
        }
    };
    let kept = if each { kernel::KEPT } else { 1 };
    b.contract.events[0].int_pre = library_facts::of(need, &b, kept as i64)?;
    b.contract.events[0].launches[0]
        .args
        .extend([need.bucket.requests, kept].map(number));
    Ok(b)
}

/// The kernels of a server for `classes`, each with more rows than requests, and of the passes
/// after them, which have one row for each request.
pub(crate) fn catalog(classes: &[BatchBucketWire]) -> KernelCatalogWire {
    let further = classes.iter().map(|c| BatchBucketWire {
        requests: c.requests,
        tokens: c.requests,
    });
    let mut all = with(
        &classes.iter().copied().chain(further).collect::<Vec<_>>(),
        build,
    );
    all.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: classes.to_vec(),
    }];
    all
}

/// The programs of those kernels.
pub(crate) fn table() -> KernelTable {
    let plain = crate::cpu_open::table();
    let mut entries: Vec<([u8; 32], CpuKernel)> = vec![([kernel::DIGEST; 32], run)];
    for digest in coral_cpu_kernels::codes().map(|c| c.digest()) {
        if !entries.iter().any(|e| e.0 == digest) {
            entries.push((digest, plain.get(&digest).expect("the kernel")));
        }
    }
    KernelTable::new(entries).unwrap_or_else(|_| panic!("two kernels with one digest"))
}

fn floats(mem: &DeviceMem, at: u64, first: usize, n: usize) -> Result<Vec<f32>, OutOfRange> {
    let bytes = mem.read(at + 4 * first as u64, 4 * n)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn ints(mem: &DeviceMem, at: u64, n: usize) -> Result<Vec<usize>, OutOfRange> {
    let one = |b: &[u8]| {
        usize::try_from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])).map_err(|_| OutOfRange)
    };
    mem.read(at, 4 * n)?.chunks_exact(4).map(one).collect()
}

/// Every read is made before the first write.
fn run(
    grid: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let [store, x, weight, from, to, started, out, starts, rows, kept] = args else {
        return Err(OutOfRange);
    };
    let (rows, kept) = (rows.word as usize, kept.word as usize);
    let (channels, taps) = (CHANNELS as usize, TAPS as usize);
    let unit = channels * taps;
    let weight = floats(mem, weight.word, 0, channels * (taps + 1))?;
    let (from, started) = (ints(mem, from.word, rows)?, ints(mem, started.word, rows)?);
    let (to, starts) = (
        ints(mem, to.word, rows * kept)?,
        ints(mem, starts.word, rows + 1)?,
    );
    let mut writes = vec![];
    for r in 0..rows {
        let (first, end) = (starts[r], starts[r + 1]);
        if first > end || end > grid[0] as usize || (kept > 1 && end - first > kept) {
            return Err(OutOfRange);
        }
        let mut state = if first < end && started[r] == 1 {
            floats(mem, store.word, from[r] * unit, unit)?
        } else {
            vec![0.0; unit]
        };
        let mut recurrent_states = vec![];
        for t in first..end {
            // The inputs by row, the oldest first.
            let inputs = [state, floats(mem, x.word, t * channels, channels)?].concat();
            let sum = |c: usize| -> f64 {
                (0..=taps)
                    .map(|i| {
                        f64::from(inputs[i * channels + c]) * f64::from(weight[c * (taps + 1) + i])
                    })
                    .sum()
            };
            let y = (0..channels)
                .map(|c| (sum(c) / (1.0 + (-sum(c)).exp())) as f32)
                .collect();
            writes.push((out.word, t * channels, y));
            state = inputs[channels..].to_vec();
            recurrent_states.push(state.clone());
        }
        let last = recurrent_states.len().saturating_sub(1);
        for j in if kept > 1 {
            0..recurrent_states.len()
        } else {
            last..recurrent_states.len()
        } {
            let place = to[if kept > 1 { kept * r + j } else { r }];
            // Unit 0 is nobody's, and each row that a request has leaves its state.
            if place == 0 {
                return Err(OutOfRange);
            }
            let far = FAR.get() && j < last;
            writes.push((
                store.word,
                place * unit,
                recurrent_states[j + usize::from(far)].clone(),
            ));
        }
    }
    for (at, first, row) in writes {
        let bytes: Vec<u8> = row.iter().flat_map(|x: &f32| x.to_le_bytes()).collect();
        mem.write(at + 4 * first as u64, &bytes)?;
    }
    Ok(())
}
