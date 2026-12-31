//! **The feed word** (`coral/feed-word`, `coral_op_dense::feed_token`): the one token a step takes
//! in, made a token of the vocabulary.
use super::Value;

/// The value over the leaf's word `leaf` and the output of the step before `last`, if the step
/// reads one: `last` if it is there, else `leaf`; 0 for anything but a whole number in
/// `[0, vocab)`. A decoded i64 far from the vocabulary may be rounded: it stays outside.
///
/// # Errors
/// An operand that is not one element.
pub fn feed_token(leaf: &[f64], last: Option<&[f64]>, vocab: usize) -> Result<Value, String> {
    let one = |i: usize, x: &[f64]| match x {
        [w] => Ok(*w),
        _ => Err(format!(
            "operand {i}: {} elements, the op reads one word",
            x.len()
        )),
    };
    let host = one(0, leaf)?;
    let x = last.map_or(Ok(host), |w| one(1, w))?;
    let legal = x.fract() == 0.0 && (0.0..vocab as f64).contains(&x);
    Ok(Value::exact(vec![if legal { x } else { 0.0 }]))
}

#[cfg(test)]
#[path = "feed_token_tests.rs"]
mod tests;
