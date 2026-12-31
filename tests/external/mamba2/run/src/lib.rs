//! A tiny Mamba-2 with made-up weights in Coral's session on the simulated CPU device, through the
//! start that a server uses and with the server's scheduler. The harness is the outside RWKV-7's
//! (`rwkv7_run::served`), which takes any model that says what [`Tiny`] asks. **A test run, not
//! verified**: its kernels are declared by the test, and nobody tested one.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test's own library fails the test loudly"
)]
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, OutOfRange};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_test_plans::made_up;
use mamba2_library::Rule;
use mamba2_model::Mamba2;
use rwkv7_kernels::launch::{tables, Ran};
use rwkv7_run::served::Tiny;
use rwkv7_run::{hashed, watch};
use serde_json::Value;
use std::cell::Cell;

/// What the reference said (`reference/tiny_mamba2.py`): the `config.json`, the digest of the
/// weights, and for six prompts the tokens, how far each one led the next best, and two rows of
/// logits.
pub fn reference() -> Value {
    serde_json::from_str(include_str!("../../reference/tiny_mamba2.json")).expect("json")
}

/// The tiny Mamba-2.
pub struct Mamba;

impl Tiny for Mamba {
    type Library = mamba2_library::Library<made_up::Kernels>;
    type Rule = Rule;
    const NAME: &'static str = "mamba2-tiny";

    fn model() -> Result<TokenModel, String> {
        Mamba2
            .read(coral_test_plans::config(
                &reference()["config"].to_string(),
            )?)
            .map_err(|e| format!("{e:?}"))
    }

    /// As the reference makes them.
    fn numbers(name: &str, n: u64) -> Vec<f32> {
        let leaf = name.rsplit('.').next().unwrap_or(name);
        let number = |y: f64| match leaf {
            _ if name.contains("norm") => 1.0 + y,
            "D" => 1.0 + y,
            "A_log" => y * 2.0,
            "dt_bias" => y * 2.0 - 1.0,
            _ => y * 3.0,
        };
        hashed(name, n).map(|y| number(y) as f32).collect()
    }

    fn catalog(classes: &[BatchBucketWire]) -> KernelCatalogWire {
        mamba2_kernels::catalog(classes)
    }

    fn kernels() -> Vec<([u8; 32], CpuKernel)> {
        let watched = |name: &str| -> CpuKernel {
            if name == "conv" {
                conv
            } else {
                state
            }
        };
        mamba2_kernels::table()
            .into_iter()
            .map(|(d, name, _)| (d, watched(name)))
            .collect()
    }
}

thread_local! {
    static OFF: Cell<bool> = const { Cell::new(false) };
    static STRUCK: Cell<usize> = const { Cell::new(0) };
}

/// A planted fault from here on, or none: the convolution reads each kept input one token later
/// than it was, so the newest kept one is missing. What it keeps for the next step is right.
/// Returns how many rows the fault struck since the last call.
pub fn window_off(on: bool) -> usize {
    OFF.set(on);
    STRUCK.take()
}

/// The convolution as a test wants it. Its arguments: the row, the weight, the bias; the store,
/// each request's unit and whether it has a state, and for pieces where they start; the result;
/// channels and taps.
fn conv(grid: [u32; 3], _: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let at = |i: usize| args.get(i).map(|a| a.word).ok_or(OutOfRange);
    let (store, unit, has) = (at(3)?, at(4)?, at(5)?);
    let sizes = 7 + tables(grid);
    let (row, all) = (4 * at(sizes)?, 4 * at(sizes)? * at(sizes + 1)?);
    let word = |mem: &DeviceMem, table: u64, r: u64| -> Result<u64, OutOfRange> {
        let b = mem.read(table + 4 * r, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]).into())
    };
    let mut kept = vec![];
    for r in 0..u64::from(grid[0]) {
        let (u, had) = (word(mem, unit, r)?, word(mem, has, r)? != 0);
        if OFF.get() && u != 0 && had {
            let cell = store + u * all;
            let old = mem.read(cell, all as usize)?;
            let mut late = vec![0; row as usize];
            late.extend_from_slice(&old[..(all - row) as usize]);
            mem.write(cell, &late)?;
            kept.push((cell, old[row as usize..].to_vec()));
        }
    }
    watch::faulty(mamba2_kernels::run::conv, grid, args, mem, 3, all)?;
    STRUCK.set(STRUCK.get() + kept.len());
    kept.into_iter()
        .try_for_each(|(cell, right)| mem.write(cell, &right))
}

/// The state's kernel as a test wants it: seven inputs, three pointers for the state and one for
/// its pieces, the result, then heads, size and states.
fn state(grid: [u32; 3], _: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let words = [11, 12, 13].map(|i| args.get(i + tables(grid)).map_or(0, |a| a.word));
    watch::faulty(
        mamba2_kernels::run::state,
        grid,
        args,
        mem,
        7,
        4 * words.iter().product::<u64>(),
    )
}
