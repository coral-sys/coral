//! What a kernel here does beside its formula: it takes a launch's arguments, reads each row's
//! inputs and its state, and writes the results. A launch has a row a grid step. Its arguments are
//! the inputs, for a kernel with a state the store, each request's unit and whether it has a state,
//! then the results, then the operators' words. It computes in 64 bits and rounds to f32 once, as a
//! number is stored.
//!
//! A kernel with a state may take several rows of a request, its piece. The grid then has the
//! requests first and the token rows second, and the table of where the pieces start stands behind
//! the words of the units. A request with one row needs no such table: the grid has one step in its
//! second place.
use coral_simulated_driver::device::{ArgKind, DeviceMem, KernelArg, OutOfRange};

/// The text of this file, which is a part of each kernel's code.
pub const SOURCE: &str = include_str!("launch.rs");

/// How a launch ends.
pub type Ran = Result<(), OutOfRange>;

/// How an input lies.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Lies {
    /// A row for each row of the launch.
    Rows,
    /// One for all.
    Shared,
}
use Lies::Rows;

/// The arguments: the pointers, then the words.
pub struct Args {
    pub at: Vec<u64>,
    pub words: Vec<usize>,
}

/// Takes a launch's arguments apart.
pub fn args(all: &[KernelArg]) -> Result<Args, OutOfRange> {
    let pointers = all.iter().take_while(|a| a.kind == ArgKind::Ptr).count();
    let (at, words) = all.split_at(pointers);
    let word = |a: &KernelArg| {
        if a.kind == ArgKind::Scalar {
            usize::try_from(a.word).map_err(|_| OutOfRange)
        } else {
            Err(OutOfRange)
        }
    };
    Ok(Args {
        at: at.iter().map(|a| a.word).collect(),
        words: words.iter().map(word).collect::<Result<_, _>>()?,
    })
}

impl Args {
    /// The first `N` words.
    pub fn words<const N: usize>(&self) -> Result<[usize; N], OutOfRange> {
        self.words
            .get(..N)
            .and_then(|w| w.try_into().ok())
            .ok_or(OutOfRange)
    }

    fn pointer(&self, i: usize) -> Result<u64, OutOfRange> {
        self.at.get(i).copied().ok_or(OutOfRange)
    }
}

/// Row `r` of rows of `n` numbers.
fn place(at: u64, r: usize, n: usize) -> Result<u64, OutOfRange> {
    r.checked_mul(n)
        .and_then(|k| (k as u64).checked_mul(4))
        .and_then(|b| at.checked_add(b))
        .ok_or(OutOfRange)
}

fn load(mem: &DeviceMem, at: u64, n: usize) -> Result<Vec<f64>, OutOfRange> {
    let bytes = mem.read(at, n.checked_mul(4).ok_or(OutOfRange)?)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        .collect())
}

fn store(mem: &mut DeviceMem, at: u64, x: &[f64]) -> Ran {
    mem.write(
        at,
        &x.iter()
            .flat_map(|x| (*x as f32).to_le_bytes())
            .collect::<Vec<u8>>(),
    )
}

fn word(mem: &DeviceMem, at: u64, r: usize) -> Result<usize, OutOfRange> {
    let b = mem.read(place(at, r, 1)?, 4)?;
    usize::try_from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])).map_err(|_| OutOfRange)
}

/// The inputs of row `r`, each of so many numbers.
fn inputs(
    mem: &DeviceMem,
    a: &Args,
    of: &[(Lies, usize)],
    r: usize,
) -> Result<Vec<Vec<f64>>, OutOfRange> {
    of.iter()
        .enumerate()
        .map(|(i, (lies, n))| {
            load(
                mem,
                place(a.pointer(i)?, if *lies == Rows { r } else { 0 }, *n)?,
                *n,
            )
        })
        .collect()
}

/// A kernel with one result a row and no state.
pub fn each_row(
    grid: [u32; 3],
    a: &Args,
    mem: &mut DeviceMem,
    of: &[(Lies, usize)],
    f: impl Fn(&[Vec<f64>]) -> Vec<f64>,
) -> Ran {
    let out = a.pointer(of.len())?;
    for r in 0..grid[0] as usize {
        let y = f(&inputs(mem, a, of, r)?);
        store(mem, place(out, r, y.len())?, &y)?;
    }
    Ok(())
}

/// The table of where the pieces start is one more pointer, if `grid` says that the launch has
/// pieces.
pub fn tables(grid: [u32; 3]) -> usize {
    usize::from(grid[1] > 1)
}

/// A kernel that makes each request's state from the one before, in place, and the results that `f`
/// gives for a row. `f` has the old state, zeros where the request has none, and the row's inputs.
/// A row of a piece goes on from the state that the row before it made, rounded as the store would
/// have it, so a request gets the same numbers wherever its rows are cut into pieces. The store
/// gets the state after the last. Every row is read before one is written. Unit 0 is nobody's: such
/// a request is padding.
pub fn each_state(
    grid: [u32; 3],
    a: &Args,
    mem: &mut DeviceMem,
    (of, state): (&[(Lies, usize)], usize),
    f: impl Fn(&[f64], &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>),
) -> Ran {
    let [kept, unit, has] = [0, 1, 2].map(|i| a.pointer(of.len() + i));
    let (kept, unit, has) = (kept?, unit?, has?);
    let results = of.len() + 3 + tables(grid);
    let mut done = vec![];
    for r in 0..grid[0] as usize {
        let u = word(mem, unit, r)?;
        if u == 0 {
            continue;
        }
        let cell = place(kept, u, state)?;
        let mut now = if word(mem, has, r)? == 0 {
            vec![0.0; state]
        } else {
            load(mem, cell, state)?
        };
        let rows = if tables(grid) == 0 {
            r..r + 1
        } else {
            let starts = a.pointer(of.len() + 3)?;
            word(mem, starts, r)?..word(mem, starts, r + 1)?
        };
        for t in rows {
            let (new, outs) = f(&now, &inputs(mem, a, of, t)?);
            now = new.iter().map(|x| f64::from(*x as f32)).collect();
            for (i, y) in outs.into_iter().enumerate() {
                done.push((place(a.pointer(results + i)?, t, y.len())?, y));
            }
        }
        done.push((cell, now));
    }
    done.into_iter().try_for_each(|(at, x)| store(mem, at, &x))
}
