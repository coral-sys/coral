//! `coral/attention-scaled`: attention over the root of a number of the model's, behind a window or
//! over all positions. What it shares with the plain attention is [`attend`]'s.
use super::{attend, tensor, Items, Mistake};
use crate::oracle::attention::{attention, Attention, Mask};
use crate::oracle::Op;

/// The attention with `change` made to its words.
fn changed(
    words: &[u64],
    items: &Items<'_>,
    change: fn(&mut Attention),
) -> Result<Vec<f64>, String> {
    let (Op::Attention(mut a), _) = Op::from_attributes("coral/attention-scaled", words)? else {
        return Err("no attention".into());
    };
    if a.skip {
        return Err("the list has no mistake of an attention with marks".into());
    }
    change(&mut a);
    let members = |i: usize| -> Result<Vec<&[f64]>, String> {
        let of = items
            .own()
            .get(i)
            .ok_or_else(|| format!("no operand {i}"))?;
        Ok(of.0.iter().map(|m| m.values).collect())
    };
    Ok(attention(
        &a,
        tensor(items.own(), 0)?,
        &members(1)?,
        &members(2)?,
        None,
    )?
    .values)
}

/// [`changed`], of an attention with a sliding window.
///
/// # Errors
/// One without a window.
fn windowed(
    words: &[u64],
    items: &Items<'_>,
    change: fn(&mut Attention),
) -> Result<Vec<f64>, String> {
    if words.get(4) != Some(&2) {
        return Err("an attention without a window".into());
    }
    changed(words, items, change)
}

/// The window `by` positions longer.
fn longer(a: &mut Attention, by: isize) {
    if let Mask::Sliding(n) = &mut a.mask {
        *n = n.saturating_add_signed(by);
    }
}

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "scaled-by-the-heads-size",
        wrong: |words, items| changed(words, items, |a| a.divisor = a.dim),
    },
    Mistake {
        name: "no-scale",
        wrong: |words, items| changed(words, items, |a| a.divisor = 1),
    },
    attend::OWN_POSITION_LEFT_OUT,
    attend::MIDDLE_PAGE_EXCHANGED,
    attend::TWO_HEADS_EXCHANGED,
    attend::NEXT_ROWS_KEY_SEEN,
    attend::LOUDEST_HEAD_LARGER,
    attend::QUIETEST_HEAD_LARGER,
];

/// What is asked beside the list. A windowed layer's contract asks for the positions before the
/// window too, so nothing but a case refuses a kernel that sees them.
pub const MORE: &[Mistake] = &[
    Mistake {
        name: "divisor-without-its-root",
        wrong: |words, items| changed(words, items, |a| a.divisor *= a.divisor),
    },
    Mistake {
        name: "window-ignored",
        wrong: |words, items| windowed(words, items, |a| a.mask = Mask::Causal),
    },
    Mistake {
        name: "window-one-too-long",
        wrong: |words, items| windowed(words, items, |a| longer(a, 1)),
    },
    Mistake {
        name: "window-one-too-short",
        wrong: |words, items| windowed(words, items, |a| longer(a, -1)),
    },
];

/// A scale one sixteenth off: for a divisor of 168 `sqrt(168 / 148)`, 1.065, and `sqrt(190 / 168)`,
/// 1.063. Not in the list, for among plain keys whose scores lie close together it moves a result
/// by little: the cases whose queries lean to one key show it.
pub const A_SIXTEENTH_OFF: &[Mistake] = &[
    Mistake {
        name: "scale-a-sixteenth-larger",
        wrong: |words, items| changed(words, items, |a| a.divisor = a.divisor * 256 / 289),
    },
    Mistake {
        name: "scale-a-sixteenth-smaller",
        wrong: |words, items| {
            changed(words, items, |a| {
                a.divisor = (a.divisor * 289).div_ceil(256)
            })
        },
    },
];
