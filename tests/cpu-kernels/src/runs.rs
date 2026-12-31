//! What a kernel over a prompt's rows does with a request's state. Request `r` runs the rows `starts[r] .. starts[r + 1]`, one after another, from the state in unit `from[r]`, or from
//! zeros where `started[r]` is 0. The state after its last row goes to unit `to[requests + r]`. The state after row `cut[r + 1] - 1`, in the middle of its rows, goes to unit `to[r]` as well,
//! where that is not 0: unit 0 belongs to nobody. A request whose last state goes to unit 0 is no request, and nothing is written for it.
use super::words::{cell, floats, index, store};
use crate::device::{DeviceMem, OutOfRange};

/// The store with its unit's numbers, the tables, i32, and the requests that they have room for.
pub(super) struct Runs {
    pub(super) store: u64,
    pub(super) from: u64,
    pub(super) to: u64,
    pub(super) started: u64,
    pub(super) starts: u64,
    pub(super) cut: u64,
    pub(super) requests: usize,
    pub(super) state: usize,
}

impl Runs {
    /// Runs `row` over each request's rows: it takes the row's number and the state before it, leaves the state after it, and gives the row's result, `len` numbers at `out`. Every read is made,
    /// and every place that will be written looked up, before the first write: so a launch that is refused has written nothing.
    pub(super) fn run(
        &self,
        mem: &mut DeviceMem,
        (out, len): (u64, usize),
        row: impl Fn(&DeviceMem, usize, &mut Vec<f64>) -> Result<Vec<f64>, OutOfRange>,
    ) -> Result<(), OutOfRange> {
        let unit = |u: usize| {
            u.checked_mul(self.state)
                .ok_or(OutOfRange)
                .and_then(|i| cell(self.store, i))
        };
        let mut made: Vec<(u64, Vec<f64>)> = vec![];
        for r in 0..self.requests {
            let last = index(mem, self.to, self.requests + r)?;
            if last == 0 {
                continue;
            }
            let (on_the_way, cut) = (index(mem, self.to, r)?, index(mem, self.cut, r + 1)?);
            let mut state = match index(mem, self.started, r)? {
                0 => vec![0.0; self.state],
                _ => floats(mem, unit(index(mem, self.from, r)?)?, self.state)?,
            };
            for t in index(mem, self.starts, r)?..index(mem, self.starts, r + 1)? {
                let result = row(mem, t, &mut state)?;
                // As the store has it, so a request says the same words wherever its rows are cut into steps.
                state.iter_mut().for_each(|x| *x = f64::from(*x as f32));
                made.push((cell(out, t.checked_mul(len).ok_or(OutOfRange)?)?, result));
                if on_the_way != 0 && t + 1 == cut {
                    made.push((unit(on_the_way)?, state.clone()));
                }
            }
            made.push((unit(last)?, state));
        }
        for (at, numbers) in &made {
            floats(mem, *at, numbers.len())?;
        }
        made.iter()
            .try_for_each(|(at, numbers)| store(mem, *at, numbers))
    }
}
