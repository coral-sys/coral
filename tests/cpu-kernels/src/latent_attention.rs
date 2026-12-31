//! `coral/mla-attend-latent` in f32, causal, for the rows of several requests whose latents lie in pages ([`Pages::seen`]). A
//! place keeps one latent, which the weight turns into every head's key and value, and one key of `rope` numbers that all heads
//! share, turned by its position already. The keys and values come first and attention after, as the model's authors write it.
//! A row of no request gets zeros.
use super::heads::{dot, softmax};
use super::pages::Pages;
use super::words::{cell, floats, store, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};

/// Arguments: query rows of `heads x nope`, latents, shared keys, result rows, block table, lengths, query starts (the tables
/// i32), query rows of `heads x rope`, the weight (for each head `nope` rows that make its key, then `value` rows that make its
/// value, each of `latent` numbers); requests, heads, nope, rope, latent, value, the gain's numerator and denominator, table
/// entries a request, rows a page, bytes a page. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let (plain, latents, keys, out) = (a.ptr(0)?, a.ptr(1)?, a.ptr(2)?, a.ptr(3)?);
    let (turned, weight) = (a.ptr(7)?, a.ptr(8)?);
    let (heads, nope, rope, latent, value) = (
        a.count(10)?,
        a.count(11)?,
        a.count(12)?,
        a.count(13)?,
        a.count(14)?,
    );
    let gain = a.scalar(15)? as f64 / a.scalar(16)? as f64;
    let pages = Pages::of(&a, 4, 9, 17)?;
    let made = nope.checked_add(value).ok_or(OutOfRange)?;
    let rows = heads.checked_mul(made).ok_or(OutOfRange)?;
    let weight = floats(mem, weight, rows.checked_mul(latent).ok_or(OutOfRange)?)?;
    let scale = gain * gain / ((nope + rope) as f64).sqrt();
    for t in 0..grid[0] as usize {
        let kept = |at| {
            let c = pages.row(mem, latents, at, latent)?;
            // Every head's key and value, one after another.
            let whole: Vec<f64> = weight
                .chunks_exact(latent.max(1))
                .map(|w| dot(w, &c))
                .collect();
            Ok((whole, pages.row(mem, keys, at, rope)?))
        };
        let places = pages
            .seen(mem, t, 0)?
            .into_iter()
            .map(kept)
            .collect::<Result<Vec<_>, OutOfRange>>()?;
        let qn = floats(mem, cell(plain, t * heads * nope)?, heads * nope)?;
        let qr = floats(mem, cell(turned, t * heads * rope)?, heads * rope)?;
        let mut row = vec![0.0; heads * value];
        for h in 0..heads {
            let (qn, qr) = (&qn[h * nope..(h + 1) * nope], &qr[h * rope..(h + 1) * rope]);
            let key = h * made..h * made + nope;
            let scores: Vec<f64> = places
                .iter()
                .map(|(kv, k)| (dot(qn, &kv[key.clone()]) + dot(qr, k)) * scale)
                .collect();
            for (p, (kv, _)) in softmax(&scores).iter().zip(&places) {
                for (x, v) in row[h * value..]
                    .iter_mut()
                    .zip(&kv[key.end..(h + 1) * made])
                {
                    *x += p * v;
                }
            }
        }
        store(mem, cell(out, t * heads * value)?, &row)?;
    }
    Ok(())
}
