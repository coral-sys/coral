//! **What a compiled program says of its inputs** ([`inputs_of`]): their types, and which of them
//! it takes for good.
//!
//! The library gives the compiler's own form of the program, a protocol buffer of XLA. Few of its
//! fields are read here, by their numbers in XLA's `hlo.proto` and `xla_data.proto`; the
//! computations are stepped over. What cannot be read is an error, never a guess.
use coral_backend_compiled_driver::arrays::{ArrayType, Element, ProgramParameter};

/// The module, in the message that also has its configuration.
const MODULE: u64 = 1;
/// `host_program_shape` of a module.
const PROGRAM_SHAPE: u64 = 4;
/// `input_output_alias` of a module: inputs whose memory one output takes over.
const ALIAS: u64 = 8;
/// `buffer_donor` of a module: inputs whose memory any output may take over.
const DONOR: u64 = 18;
/// `parameters` of a program's shape.
const PARAMETERS: u64 = 1;
/// `element_type` of a shape.
const ELEMENT_TYPE: u64 = 2;
/// `dimensions` of a shape.
const DIMENSIONS: u64 = 3;
/// `is_dynamic_dimension` of a shape.
const IS_DYNAMIC: u64 = 6;
/// `entries`, in the alias list and in the donors'.
const ENTRIES: u64 = 1;
/// `parameter_number` and `parameter_shape_index` of an alias.
const ALIAS_FIELDS: (u64, u64) = (2, 3);
/// `parameter_number` and `parameter_shape_index` of a donor.
const DONOR_FIELDS: (u64, u64) = (1, 2);

/// The inputs of the program that `bytes` say in the format `format`, in its order.
pub(crate) fn inputs_of(format: &str, bytes: &[u8]) -> Result<Vec<ProgramParameter>, String> {
    let module = match format {
        "hlo" => bytes,
        "hlo_with_config" => one(bytes, MODULE)?.ok_or("there is no module in it")?,
        other => return Err(format!("its format is {other:?}, which is not read here")),
    };
    let shape = one(module, PROGRAM_SHAPE)?.ok_or("it does not say what it takes")?;
    let mut inputs = Vec::new();
    for (at, parameter) in all(shape, PARAMETERS)?.into_iter().enumerate() {
        let of = array_type(parameter).map_err(|why| format!("input {at}: {why}"))?;
        inputs.push(ProgramParameter { of, donated: false });
    }
    for (list, (number, index)) in [(ALIAS, ALIAS_FIELDS), (DONOR, DONOR_FIELDS)] {
        let Some(list) = one(module, list)? else {
            continue;
        };
        for entry in all(list, ENTRIES)? {
            // A number that is 0 is left out of the bytes.
            let at = numbers(entry, number)?.last().copied().unwrap_or(0);
            if !numbers(entry, index)?.is_empty() {
                return Err(format!("it takes a part of input {at} for good"));
            }
            let count = inputs.len();
            usize::try_from(at)
                .ok()
                .and_then(|at| inputs.get_mut(at))
                .ok_or_else(|| format!("it takes input {at} for good, and has {count} inputs"))?
                .donated = true;
        }
    }
    Ok(inputs)
}

/// An array's type from the message of its shape.
fn array_type(shape: &[u8]) -> Result<ArrayType, String> {
    let number = numbers(shape, ELEMENT_TYPE)?.last().copied().unwrap_or(0);
    let element = element(number)
        .ok_or_else(|| format!("its element type is number {number}, which no array here has"))?;
    if numbers(shape, IS_DYNAMIC)?.iter().any(|d| *d != 0) {
        return Err("one of its lengths is not fixed".into());
    }
    Ok(ArrayType {
        element,
        dims: numbers(shape, DIMENSIONS)?,
    })
}

/// An element type by its number in XLA. It is not the numbering of the C interface.
fn element(number: u64) -> Option<Element> {
    Some(match number {
        1 => Element::Bool,
        2 => Element::I8,
        4 => Element::I32,
        5 => Element::I64,
        6 => Element::U8,
        7 => Element::U16,
        8 => Element::U32,
        10 => Element::F16,
        11 => Element::F32,
        16 => Element::Bf16,
        20 => Element::F8E4M3Fn,
        _ => return None,
    })
}

/// A field's value.
enum Value<'a> {
    Number(u64),
    Bytes(&'a [u8]),
    /// Four or eight bytes. No field that is read here is one.
    Fixed,
}

const CUT: &str = "its bytes end in the middle of a field";

fn varint(rest: &mut &[u8]) -> Result<u64, String> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let (first, after) = rest.split_first().ok_or(CUT)?;
        *rest = after;
        let part = u64::from(first & 0x7f);
        if shift == 63 && part > 1 {
            break;
        }
        value |= part << shift;
        if first & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err("a number in it is longer than 64 bits".into())
}

fn take<'a>(rest: &mut &'a [u8], n: u64) -> Result<&'a [u8], String> {
    let n = usize::try_from(n).map_err(|_| CUT)?;
    let (taken, after) = rest.split_at_checked(n).ok_or(CUT)?;
    *rest = after;
    Ok(taken)
}

/// Calls `see` with each field of a message, by its number.
fn fields<'a>(
    mut rest: &'a [u8],
    mut see: impl FnMut(u64, Value<'a>) -> Result<(), String>,
) -> Result<(), String> {
    while !rest.is_empty() {
        let key = varint(&mut rest)?;
        let value = match key & 7 {
            0 => Value::Number(varint(&mut rest)?),
            1 => take(&mut rest, 8).map(|_| Value::Fixed)?,
            2 => {
                let n = varint(&mut rest)?;
                Value::Bytes(take(&mut rest, n)?)
            }
            5 => take(&mut rest, 4).map(|_| Value::Fixed)?,
            kind => return Err(format!("a field in it is of the unknown kind {kind}")),
        };
        see(key >> 3, value)?;
    }
    Ok(())
}

/// Every message in the field `wanted`.
fn all(message: &[u8], wanted: u64) -> Result<Vec<&[u8]>, String> {
    let mut found = Vec::new();
    fields(message, |number, value| {
        match value {
            Value::Bytes(bytes) if number == wanted => found.push(bytes),
            _ if number == wanted => return Err(format!("field {wanted} in it is no message")),
            _ => {}
        }
        Ok(())
    })?;
    Ok(found)
}

/// The one message in the field `wanted`, if it is there.
fn one(message: &[u8], wanted: u64) -> Result<Option<&[u8]>, String> {
    let found = all(message, wanted)?;
    if found.len() > 1 {
        return Err(format!("field {wanted} is in it {} times", found.len()));
    }
    Ok(found.first().copied())
}

/// Every number in the field `wanted`, whether they stand alone or packed together.
fn numbers(message: &[u8], wanted: u64) -> Result<Vec<u64>, String> {
    let mut found = Vec::new();
    fields(message, |number, value| {
        if number != wanted {
            return Ok(());
        }
        match value {
            Value::Number(n) => found.push(n),
            Value::Bytes(mut packed) => {
                while !packed.is_empty() {
                    found.push(varint(&mut packed)?);
                }
            }
            Value::Fixed => return Err(format!("field {wanted} in it is no plain number")),
        }
        Ok(())
    })?;
    Ok(found)
}
