//! **The plain mistakes of latent attention** (`coral/mla-attend-latent`, one query place an item):
//! each is the exact value over operands that one fault changes. The case that worked them out by
//! hand is in the tests of [`crate::oracle::mla`].
use super::{Items, Mistake};
use crate::oracle::mla::{attend_latent, LatentAttention, LatentOperands};
use crate::oracle::{Members, Op};
use std::borrow::Cow;

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    // The root of `nope` in the place of the root of `nope + rope`.
    Mistake {
        name: "scaled-by-the-part-without-position",
        wrong: |w, i| {
            changed(w, i, |x| {
                let by = ((x.a.nope + x.a.rope) as f64 / x.a.nope as f64).sqrt();
                for q in [&mut x.qn, &mut x.qr] {
                    q.to_mut().iter_mut().for_each(|q| *q *= by);
                }
                Ok(())
            })
        },
    },
    Mistake {
        name: "gain-left-out",
        wrong: |w, i| {
            changed(w, i, |x| {
                (x.a.gain_num, x.a.gain_den) = (1, 1);
                Ok(())
            })
        },
    },
    Mistake {
        name: "latents-turned",
        wrong: |w, i| changed(w, i, turned),
    },
    Mistake {
        name: "key-weight-by-columns",
        wrong: |w, i| changed(w, i, key_by_columns),
    },
    Mistake {
        name: "two-heads-exchanged",
        wrong: heads_exchanged,
    },
    Mistake {
        name: "next-rows-key-seen",
        wrong: next_rows_key,
    },
    super::attend::LOUDEST_HEAD_LARGER,
    super::attend::QUIETEST_HEAD_LARGER,
];

/// What is asked beside the list, which has six already.
pub const MORE: &[Mistake] = &[
    // As `attend.rs` names it: a mask one position short, or a length read one too small.
    Mistake {
        name: "own-position-left-out",
        wrong: |w, i| {
            changed(w, i, |x| {
                x.latents.pop();
                x.keys.pop();
                if x.keys.is_empty() {
                    return Err("one key place, and none without it".into());
                }
                Ok(())
            })
        },
    },
];

/// The places of a page.
const PAGE: usize = 16;

/// **The fewest places of a window in which [`BEFORE_THE_LAST`] and [`OF_A_LONG_WINDOW`] are
/// mistakes.** In a shorter text one place or page has so much weight that any numbers show it in
/// some row, and a step holds short texts beside long ones: a mistake that is made in both would be
/// told as seen by the short one, and nothing would be said of a kernel that is wrong in the long
/// one alone. Asked on a pretend card, texts of 526 and 591 places still told them so.
pub const LONG: usize = 1024;

/// **What a kernel does wrong in a long window's row that is not its text's last one**: the row's
/// newest place left out, or the next row's seen. Asked where a step has two rows of one text, one
/// behind the other ([`crate::fused::before_the_last`]). In any other row there nothing is wrong.
pub const BEFORE_THE_LAST: &[Mistake] = &[
    Mistake {
        name: "own-position-left-out-before-the-last-row-of-a-long-text",
        wrong: |w, i| {
            if !goes_on(w, i)? {
                return Ok(i.right().to_vec());
            }
            changed(w, i, |x| x.without(x.keys.len() - 1))
        },
    },
    Mistake {
        name: "next-place-seen-before-the-last-row-of-a-long-text",
        wrong: |w, i| {
            if !goes_on(w, i)? {
                return Ok(i.right().to_vec());
            }
            next_rows_key(w, i)
        },
    },
];

/// **What a kernel does wrong with a long window**: its oldest place left out, or the page in its
/// middle read from the one before. In a shorter one nothing is wrong.
pub const OF_A_LONG_WINDOW: &[Mistake] = &[
    Mistake {
        name: "oldest-place-left-out-of-a-long-window",
        wrong: |w, i| {
            changed(w, i, |x| {
                if x.keys.len() < LONG {
                    return Ok(());
                }
                x.without(0)
            })
        },
    },
    Mistake {
        name: "middle-page-exchanged-in-a-long-window",
        wrong: |w, i| {
            changed(w, i, |x| {
                if x.keys.len() < LONG {
                    return Ok(());
                }
                let at = x.keys.len() / 2 / PAGE * PAGE;
                for j in at..at + PAGE {
                    x.latents[j] = x.latents[j - PAGE].clone();
                    x.keys[j] = x.keys[j - PAGE];
                }
                Ok(())
            })
        },
    },
];

/// Whether the asked row sees a long window and the next row is one of the same text.
fn goes_on(words: &[u64], items: &Items<'_>) -> Result<bool, String> {
    let (own, next) = (
        Item::of(words, items.own())?,
        Item::of(words, items.next()?)?,
    );
    Ok(own.keys.len() >= LONG && own.goes_on_in(&next))
}

/// One item's words and operands, each borrowed until a fault changes it.
struct Item<'a> {
    a: LatentAttention,
    qn: Cow<'a, [f64]>,
    qr: Cow<'a, [f64]>,
    weight: Cow<'a, [f64]>,
    latents: Vec<Cow<'a, [f64]>>,
    keys: Vec<&'a [f64]>,
}

impl<'a> Item<'a> {
    fn of(words: &[u64], operands: &'a [Members<'a>]) -> Result<Item<'a>, String> {
        let (Op::AttendLatent(a), _) = Op::from_attributes("coral/mla-attend-latent", words)?
        else {
            return Err("no latent attention".into());
        };
        if a.places != 1 {
            return Err("the list reads one query place an item".into());
        }
        let [_, _, _, latents, keys] = operands else {
            return Err(format!(
                "{} operands of a latent attention, not 5",
                operands.len()
            ));
        };
        let one = |i| super::tensor(operands, i).map(Cow::Borrowed);
        Ok(Item {
            a,
            qn: one(0)?,
            qr: one(1)?,
            weight: one(2)?,
            latents: latents.0.iter().map(|t| Cow::Borrowed(t.values)).collect(),
            keys: keys.0.iter().map(|t| t.values).collect(),
        })
    }

    /// Whether `next` is the next row of the same text: it sees the same places and one more.
    fn goes_on_in(&self, next: &Item<'_>) -> bool {
        let n = self.keys.len();
        next.keys.len() == n + 1
            && next.keys[n - 1] == self.keys[n - 1]
            && next.latents[n - 1] == self.latents[n - 1]
    }

    /// Leaves place `at` out.
    fn without(&mut self, at: usize) -> Result<(), String> {
        if self.keys.len() < 2 {
            return Err("one key place, and none without it".into());
        }
        self.latents.remove(at);
        self.keys.remove(at);
        Ok(())
    }

    fn value(&self) -> Result<Vec<f64>, String> {
        let latents: Vec<&[f64]> = self.latents.iter().map(|x| &x[..]).collect();
        let x = LatentOperands {
            qn: &self.qn,
            qr: &self.qr,
            weight: &self.weight,
            latents: &latents,
            keys: &self.keys,
        };
        Ok(attend_latent(&self.a, &x)?.values)
    }
}

/// The value after `change`.
fn changed(
    words: &[u64],
    items: &Items<'_>,
    change: fn(&mut Item<'_>) -> Result<(), String>,
) -> Result<Vec<f64>, String> {
    let mut x = Item::of(words, items.own())?;
    change(&mut x)?;
    x.value()
}

/// **The latents turned by their place, as the parts with position are**: each entry with the one
/// half a row further, by the plain angles of a rotary embedding over 10,000. The first place is
/// turned by nothing.
fn turned(x: &mut Item<'_>) -> Result<(), String> {
    if x.latents.len() < 2 {
        return Err("one key place, which a turn leaves as it is".into());
    }
    let half = x.a.latent / 2;
    for (place, row) in x.latents.iter_mut().enumerate().skip(1) {
        let row = row.to_mut();
        for i in 0..half {
            let (s, c) = (place as f64 * 10_000f64.powf(-(i as f64) / half as f64)).sin_cos();
            (row[i], row[i + half]) = (
                row[i] * c - row[i + half] * s,
                row[i] * s + row[i + half] * c,
            );
        }
    }
    Ok(())
}

/// The key rows of every head's weight read by columns; its value rows rightly.
fn key_by_columns(x: &mut Item<'_>) -> Result<(), String> {
    let (nope, latent) = (x.a.nope, x.a.latent);
    for head in x
        .weight
        .to_mut()
        .chunks_exact_mut((nope + x.a.value) * latent)
    {
        let right = head[..nope * latent].to_vec();
        for (i, to) in head[..nope * latent].iter_mut().enumerate() {
            *to = right[i / latent + i % latent * nope];
        }
    }
    Ok(())
}

/// The results of the first two heads change places.
fn heads_exchanged(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let a = Item::of(words, items.own())?.a;
    let mut out = items.right().to_vec();
    if a.heads < 2 || out.len() != a.heads * a.value {
        return Err(format!("{} numbers of {} heads", out.len(), a.heads));
    }
    out[..2 * a.value].rotate_left(a.value);
    Ok(out)
}

/// The query sees the newest place of the next row too, a place of another request.
fn next_rows_key(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let (mut x, mut next) = (
        Item::of(words, items.own())?,
        Item::of(words, items.next()?)?,
    );
    let (Some(latent), Some(key)) = (next.latents.pop(), next.keys.pop()) else {
        return Err("the next row has no key".into());
    };
    x.latents.push(latent);
    x.keys.push(key);
    x.value()
}

#[cfg(test)]
#[path = "latent_tests.rs"]
mod tests;
