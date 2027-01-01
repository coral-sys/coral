//! The bytes of coded rows on numbers: every code of the format and every power of two, against the
//! bytes themselves, and rows with a number that is none.
use super::coded;
use crate::cases::{builder, finish, given, shown, write_case};
use crate::ir::{Element, Module, Val};
use crate::why::EmitError;

/// The number of an 8-bit code with 4 bits of exponent and 3 of digits.
fn number(code: u32) -> f64 {
    let (e, m) = (code >> 3 & 15, f64::from(code & 7));
    let size = match (e, code & 7) {
        (15, 7) => return f64::NAN,
        (0, _) => m / 512.0,
        _ => (1.0 + m / 8.0) * 2f64.powi(e as i32 - 7),
    };
    if code & 0x80 != 0 {
        -size
    } else {
        size
    }
}

fn module(of: Element, shapes: [&[u64]; 3]) -> Result<Module, EmitError> {
    let inputs = shapes.map(|s| given(of, s, []));
    let mut b = builder(1, &inputs);
    let made = coded(&mut b, Val(0), Val(1), Val(2))?;
    Ok(finish(b, vec![made.codes, made.scales]))
}

/// Rows 0 to 3 have every code but the two that are none, 64 each, with the powers of two from
/// `2^-126` on, 64 a row, so all 254 of them; then a row each that was made of a number that is
/// none, and one with an endless number; and behind them a healthy row, whose bytes are its own.
#[test]
fn every_code_and_every_power_is_its_byte() {
    const N: usize = 64;
    let byte = |r: usize, k: usize| (r * N + k) as u32;
    // The two codes of no number stand for 1 here, and a power past the last for the last.
    let code = |b: u32| if b & 0x7F == 0x7F { 0x38 } else { b };
    let power = |b: u32| (b + 1).min(254);
    let (mut codes, mut scales, mut row) = (vec![], vec![], vec![]);
    let (mut bytes, mut powers) = (vec![], vec![]);
    for r in 0..7 {
        let of = if r < 4 { r } else { 1 };
        let own: Vec<f64> = (0..N).map(|k| number(code(byte(of, k)))).collect();
        let by: Vec<f64> = (0..N)
            .map(|k| 2f64.powi(power(byte(of, k)) as i32 - 127))
            .collect();
        let mut rest = vec![1.5, -3.0, 0.0];
        match r {
            4 => rest[2] = f64::NAN,
            5 => rest[1] = f64::NEG_INFINITY,
            _ => {}
        }
        let sick = r == 4 || r == 5;
        let kept = |b: u32, mark: u32| f64::from(if sick { mark } else { b });
        bytes.extend((0..N).map(|k| kept(code(byte(of, k)), 0)));
        powers.extend((0..N).map(|k| kept(power(byte(of, k)), 255)));
        codes.extend(own);
        scales.extend(by);
        row.extend(rest);
    }
    let wide = [7, N as u64];
    for (name, of) in [("bf16", Element::Bf16), ("f32", Element::F32)] {
        let module = module(of, [&wide, &wide, &[7, 3]]).expect("fits");
        write_case(
            &format!("coded-rows-{name}"),
            &module,
            &[&codes, &scales, &row].map(|x| vec![x.clone()]),
            &[&bytes, &powers].map(|x| vec![x.clone()]),
            0.0,
        );
        assert!(!shown(&module).contains("\"stablehlo.gather\""));
    }
}

#[test]
fn what_is_no_row_is_refused() {
    let tried = |shapes| module(Element::Bf16, shapes).is_ok();
    assert!(tried([&[2, 448], &[2, 7], &[2, 512]]));
    assert!(
        !tried([&[2, 448], &[3, 7], &[2, 512]]),
        "scales of other rows"
    );
    assert!(!tried([&[2, 448], &[2, 7], &[3, 512]]), "other rows");
    assert!(!tried([&[2, 448], &[2, 0], &[2, 512]]), "no scale");
    let i32s = module(Element::I32, [&[2, 448], &[2, 7], &[2, 512]]);
    assert!(i32s.is_err(), "whole numbers");
}
