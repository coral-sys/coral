//! **The plain mistakes of a lookup** (`coral/lookup`: the embedding's row of a token) **and of a
//! concat** (`coral/concat`: two GPUs' halves of a row of logits, or the turned and the other
//! values of each head), **of a slice** (`coral/slice`: some columns of each row) **and of a
//! repeat-slice** (`coral/repeat-slice`: a rope row's half, twice). They move bytes, so the judge
//! asks every bit.
use super::{tensor, Items, Mistake};
use crate::judge::stored::Elem;
use crate::oracle::{dense, format_of, Members};

/// A lookup's list.
pub const LOOKUP: &[Mistake] = &[
    Mistake {
        name: "next-table-row",
        wrong: |w, i| rows(w, i.own(), i.own(), 1, 1.0),
    },
    Mistake {
        name: "next-items-row",
        wrong: |w, i| rows(w, i.next()?, i.own(), 0, 1.0),
    },
    // A model that scales its embedding does so by the root of the width.
    Mistake {
        name: "scaled-by-the-root-of-the-width",
        wrong: |w, i| rows(w, i.own(), i.own(), 0, (w[2] as f64).sqrt()),
    },
];

/// The list of a lookup in a run of a table's rows, whose other rows another card holds.
pub const LOOKUP_ROWS: &[Mistake] = &[
    Mistake {
        name: "next-table-row",
        wrong: |w, i| held(w, i.own(), i.own(), |own, _| own + 1.0),
    },
    Mistake {
        name: "next-items-row",
        wrong: |w, i| held(w, i.next()?, i.own(), |own, _| own),
    },
    // As where a card takes the number for one of its own rows.
    Mistake {
        name: "number-not-moved",
        wrong: |w, i| held(w, i.own(), i.own(), |own, from| own + from),
    },
    // As where a card gives a row of its own for a number that another card has: the sum has two
    // rows in it.
    Mistake {
        name: "another-cards-row-kept",
        wrong: |w, i| {
            let rows = w[1] as f64;
            held(w, i.own(), i.own(), |own, _| {
                if (0.0..rows).contains(&own) {
                    own
                } else {
                    0.0
                }
            })
        },
    },
];

/// The rows of the run in `own` that `other` makes of the numbers of `ids`: of each less the run's
/// first row, and that first row.
fn held(
    words: &[u64],
    ids: &[Members<'_>],
    own: &[Members<'_>],
    other: impl Fn(f64, f64) -> f64,
) -> Result<Vec<f64>, String> {
    let from = words[3] as f64;
    let named: Vec<f64> = tensor(ids, 0)?
        .iter()
        .map(|x| other(x - from, from))
        .collect();
    dense::lookup(tensor(own, 1)?, &named, words[2] as usize).map(|v| v.values)
}

/// The list of a lookup in the table or in an auxiliary input of the request.
pub const LOOKUP_OR_AUX_INPUT: &[Mistake] = &[
    Mistake {
        name: "next-table-row",
        wrong: |w, i| of_table(w, i, |n| (n + 1) % w[0], 1),
    },
    Mistake {
        name: "scale-left-out",
        wrong: |w, i| of_table(w, i, |n| n, 0),
    },
    // As where the table's rows were scaled when they were loaded.
    Mistake {
        name: "scale-twice",
        wrong: |w, i| of_table(w, i, |n| n, 2),
    },
    // As where the kernel takes the token of an auxiliary row for one of the vocabulary.
    Mistake {
        name: "auxiliary-row-from-the-table",
        wrong: |w, i| {
            let n = place(w, i)?;
            either(w, (n % w[0]) as f64, i.own(), i.own())
        },
    },
    // As where a row that is copied goes through arithmetic: within a unit of right, and another
    // number.
    Mistake {
        name: "auxiliary-row-one-bit-off",
        wrong: |w, i| {
            place(w, i)?;
            let elem: Elem = w
                .get(5)
                .and_then(|word| format_of(*word))
                .ok_or("no format")?;
            let other = |x: &f64| {
                let mut bytes = elem.encode(*x);
                bytes[0] ^= 1;
                elem.get(&bytes, 0).ok_or_else(|| "no element".to_string())
            };
            i.right().iter().map(other).collect()
        },
    },
    // As a processor does that has no numbers below the smallest normal one, which both formats
    // have alike.
    Mistake {
        name: "auxiliary-small-numbers-to-zero",
        wrong: |w, i| {
            place(w, i)?;
            let small = |x: &f64| x.abs() < f64::from(f32::MIN_POSITIVE);
            Ok(i.right()
                .iter()
                .map(|x| if small(x) { 0.0f64.copysign(*x) } else { *x })
                .collect())
        },
    },
    Mistake {
        name: "auxiliary-row-beside-it",
        wrong: |w, i| {
            either(
                w,
                (w[0] + (place(w, i)? + 1) % w[4]) as f64,
                i.own(),
                i.own(),
            )
        },
    },
    // As where the token is moved to another request's value.
    Mistake {
        name: "next-items-auxiliary-rows",
        wrong: |w, i| either(w, (w[0] + place(w, i)?) as f64, i.own(), i.next()?),
    },
];

/// The auxiliary row that the item's word stands for.
fn place(words: &[u64], items: &Items<'_>) -> Result<u64, String> {
    let word = tensor(items.own(), 0)?[0] as u64;
    word.checked_sub(words[0])
        .ok_or_else(|| "the word is one of the vocabulary".into())
}

/// The value of `word` with the table of `own` and the auxiliary rows of `there`.
fn either(
    words: &[u64],
    word: f64,
    own: &[Members<'_>],
    there: &[Members<'_>],
) -> Result<Vec<f64>, String> {
    let auxiliary = there.get(2).and_then(|m| m.0.first()).map(|t| t.values);
    let by = (words[2], words[3]);
    dense::lookup_or_auxiliary(word, tensor(own, 1)?, auxiliary, words[1] as usize, by)
        .map(|v| v.values)
}

/// For a token of the vocabulary, the row of the table that `other` names, scaled so many `times`.
fn of_table(
    words: &[u64],
    items: &Items<'_>,
    other: impl Fn(u64) -> u64,
    times: u32,
) -> Result<Vec<f64>, String> {
    let word = tensor(items.own(), 0)?[0] as u64;
    if word >= words[0] {
        return Err("the word stands for an auxiliary row".into());
    }
    let by = (words[2].pow(times), words[3].pow(times));
    let table = tensor(items.own(), 1)?;
    dense::lookup_or_auxiliary(other(word) as f64, table, None, words[1] as usize, by)
        .map(|v| v.values)
}

/// A concat's list.
pub const CONCAT: &[Mistake] = &[Mistake {
    name: "parts-exchanged",
    wrong: |w, i| {
        let mut parts = (0..i.own().len())
            .map(|p| tensor(i.own(), p))
            .collect::<Result<Vec<_>, _>>()?;
        let places = w.first().map_or(0, |places| *places as usize);
        if parts.len() < 2 || places == 0 || parts.iter().any(|x| !x.len().is_multiple_of(places)) {
            return Err("not a concat of two parts, each of whole rows".into());
        }
        parts.swap(0, 1);
        // In each row by itself, as the turned and the unturned values of each head.
        let row = |r: usize| {
            parts
                .iter()
                .flat_map(move |x| x.chunks((x.len() / places).max(1)).nth(r).unwrap_or(&[]))
        };
        Ok((0..places).flat_map(row).copied().collect())
    },
}];

/// A slice's list.
pub const SLICE: &[Mistake] = &[
    Mistake {
        name: "one-column-off",
        wrong: |w, i| columns(w, tensor(i.own(), 0)?, 1),
    },
    Mistake {
        name: "next-items-row",
        wrong: |w, i| {
            let (own, next) = (tensor(i.own(), 0)?, tensor(i.next()?, 0)?);
            // The weights of all experts are gigabytes, and a cut a row says nothing: it is the
            // right one.
            if std::ptr::eq(own, next) {
                return Err("every row reads this operand, so the next row's is the same".into());
            }
            columns(w, next, 0)
        },
    },
];

/// The columns that the slice of words `words` takes of each row of `x`, all of them `late`
/// elements further on: past a row's end lies the next row, and after the last one the first.
fn columns(words: &[u64], x: &[f64], late: usize) -> Result<Vec<f64>, String> {
    let &[rows, width, first, count] = words else {
        return Err("not a slice's words".into());
    };
    let (width, first, count) = (width as usize, first as usize + late, count as usize);
    if x.is_empty() || x.len() != rows as usize * width || count > x.len() {
        return Err(format!("{} elements for words {words:?}", x.len()));
    }
    let mut out = Vec::with_capacity(rows as usize * count);
    for from in (0..x.len()).step_by(width).map(|row| row + first) {
        let (own, past) = (
            from.min(x.len())..(from + count).min(x.len()),
            (from + count).saturating_sub(x.len()),
        );
        out.extend_from_slice(&x[own]);
        out.extend_from_slice(&x[..past.min(count)]);
    }
    Ok(out)
}

/// A repeat-slice's list.
pub const REPEAT_SLICE: &[Mistake] = &[
    // Of a rope row, the sines for the cosines.
    Mistake {
        name: "run-beside-it-read",
        wrong: |w, i| {
            let (width, start, length) = (w[0], w[1], w[2]);
            run(
                w,
                tensor(i.own(), 0)?,
                if start + 2 * length <= width {
                    start + length
                } else {
                    start.saturating_sub(length)
                },
            )
        },
    },
    Mistake {
        name: "one-element-late",
        wrong: |w, i| run(w, tensor(i.own(), 0)?, w[1] + 1),
    },
];

/// The run that starts at `start`, the input taken round at its end, as often as the words `words`
/// say.
fn run(words: &[u64], x: &[f64], start: u64) -> Result<Vec<f64>, String> {
    let (length, times) = (words[2], words[3]);
    let one: Vec<f64> = (start..start + length)
        .filter_map(|e| x.get(e as usize % x.len().max(1)).copied())
        .collect();
    if one.len() as u64 != length {
        return Err("a run of an empty input".into());
    }
    Ok(one.repeat(times as usize))
}

/// The table's rows `past` the ones that `index` names (after the last row the first), `scale`
/// times. The table is `own`'s.
fn rows(
    words: &[u64],
    index: &[Members<'_>],
    own: &[Members<'_>],
    past: usize,
    scale: f64,
) -> Result<Vec<f64>, String> {
    let (ids, table) = (tensor(index, 0)?, tensor(own, 1)?);
    let (n, width) = (words[1] as f64, words[2] as usize);
    let ids: Vec<f64> = ids.iter().map(|id| (id + past as f64) % n).collect();
    Ok(dense::lookup(table, &ids, width)?
        .values
        .into_iter()
        .map(|x| scale * x)
        .collect())
}

#[cfg(test)]
#[path = "embed_tests.rs"]
mod tests;
