//! What the tests share: a program's text from a few lines, and arrays from numbers.
#![allow(dead_code, reason = "each test file uses a part of it")]
use std::sync::Arc;

use coral_backend_compiled_driver::arrays::{ArrayType, CompiledProgram, Element};
use coral_simulated_programs::calls::KernelStandIns;
use coral_simulated_programs::evaluate::{run, ProgramValues};
use coral_simulated_programs::numbers::{encode, is_real, round, ChipNumbers};
use coral_simulated_programs::text;
use coral_simulated_programs::value::ChipValue;

pub fn of(element: Element, dims: &[u64]) -> ArrayType {
    ArrayType {
        element,
        dims: dims.to_vec(),
    }
}

/// The type as the text writes it.
pub fn written(t: &ArrayType) -> String {
    let e = match t.element {
        Element::Bool => "i1",
        Element::I8 => "i8",
        Element::I32 => "i32",
        Element::I64 => "i64",
        Element::U8 => "ui8",
        Element::U16 => "ui16",
        Element::U32 => "ui32",
        Element::F8E4M3Fn => "f8E4M3FN",
        Element::Bf16 => "bf16",
        Element::F16 => "f16",
        Element::F32 => "f32",
    };
    let dims: String = t.dims.iter().map(|d| format!("{d}x")).collect();
    format!("tensor<{dims}{e}>")
}

pub fn list(items: impl IntoIterator<Item = String>) -> String {
    items.into_iter().collect::<Vec<_>>().join(", ")
}

/// A module whose main function takes `inputs`, each with the output that is written into its
/// memory, has `body` and returns `outputs`.
pub fn module(
    chips: usize,
    inputs: &[(ArrayType, Option<usize>)],
    body: &str,
    outputs: &[(&str, ArrayType)],
    functions: &str,
) -> String {
    let takes = list(inputs.iter().enumerate().map(|(i, (t, into))| {
        let mark = into.map_or(String::new(), |k| {
            format!(" {{tf.aliasing_output = {k} : i32}}")
        });
        format!("%arg{i}: {}{mark}", written(t))
    }));
    let types = list(outputs.iter().map(|o| written(&o.1)));
    let names = list(outputs.iter().map(|o| o.0.to_string()));
    format!("module @step attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = {chips} : i32}} {{\nfunc.func public @main({takes}) -> ({types}) {{\n{body}\n  \"func.return\"({names}) : ({types}) -> ()\n}}\n{functions}}}\n")
}

pub fn numbers(t: &ArrayType, x: &[f64]) -> ChipNumbers {
    if is_real(t.element) {
        ChipNumbers::Real(x.iter().map(|x| round(*x, t.element)).collect())
    } else {
        ChipNumbers::Whole(x.iter().map(|x| *x as i64).collect())
    }
}

pub fn value(t: &ArrayType, x: &[f64]) -> ChipValue {
    ChipValue::new(t.clone(), numbers(t, x))
}

pub fn plain(v: &ChipValue) -> Vec<f64> {
    match &v.numbers {
        ChipNumbers::Real(x) => x.iter().map(|x| f64::from(*x)).collect(),
        ChipNumbers::Whole(x) => x.iter().map(|x| *x as f64).collect(),
    }
}

/// Runs one operation: `name(%arg0, ..) attributes` from the types of `inputs` to `to`, on as many
/// chips as an input has lists.
pub fn one(
    name: &str,
    attributes: &str,
    inputs: &[(ArrayType, Vec<ChipValue>)],
    to: &[ArrayType],
) -> Result<Vec<Vec<ChipValue>>, String> {
    one_on(&KernelStandIns::known(), name, attributes, inputs, to)
}

/// The same on a device that does `kernels`.
pub fn one_on(
    kernels: &KernelStandIns,
    name: &str,
    attributes: &str,
    inputs: &[(ArrayType, Vec<ChipValue>)],
    to: &[ArrayType],
) -> Result<Vec<Vec<ChipValue>>, String> {
    let chips = inputs.first().map_or(1, |i| i.1.len());
    let args = list((0..inputs.len()).map(|i| format!("%arg{i}")));
    let from = list(inputs.iter().map(|i| written(&i.0)));
    let types = list(to.iter().map(written));
    let left = if to.len() == 1 {
        "%v0".into()
    } else {
        format!("%v0:{}", to.len())
    };
    let names: Vec<String> = (0..to.len())
        .map(|k| {
            if to.len() == 1 {
                "%v0".into()
            } else {
                format!("%v0#{k}")
            }
        })
        .collect();
    let types = if to.len() == 1 {
        types
    } else {
        format!("({types})")
    };
    let body = format!("  {left} = \"{name}\"({args}) {attributes} : ({from}) -> {types}");
    let takes: Vec<_> = inputs.iter().map(|i| (i.0.clone(), None)).collect();
    let gives: Vec<_> = names
        .iter()
        .map(String::as_str)
        .zip(to.iter().cloned())
        .collect();
    let program = text::program(&module(chips, &takes, &body, &gives, ""))?;
    let given = (0..chips)
        .map(|c| ProgramValues {
            values: inputs.iter().map(|i| Arc::new(i.1[c].clone())).collect(),
        })
        .collect();
    let made = run(&program, given, kernels)?;
    Ok(made
        .iter()
        .map(|own| own.values.iter().map(|v| ChipValue::clone(v)).collect())
        .collect())
}

/// A program as its maker hands it over, with the signature that its text has.
pub fn compiled(text: &str) -> CompiledProgram {
    let program = text::program(text).unwrap_or_else(|why| panic!("{why}\n{text}"));
    CompiledProgram {
        bytes: text.as_bytes().to_vec(),
        sha256: coral_tcb::digest::sha256(text.as_bytes()),
        signature: program.signature,
    }
}

pub fn bytes(t: &ArrayType, x: &[f64]) -> Arc<Vec<u8>> {
    encode(&numbers(t, x), t.element).into()
}
