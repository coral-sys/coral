//! **The plain mistakes of a matrix product** (`coral/matmul`: `y[n] = sum_k x[k] w[n][k]`, one row
//! an item, or several, of which some are asked, each by itself: `each_row`).
//!
//! No mistake of a second addend stands here: the product has none. A split product's other half is
//! the add that joins the ranks' parts.
//!
//! The library sums some products in parts of the inner elements, in its own memory, and adds them.
//! How many parts is not known here, so the table of mistakes asks for an eighth.
use super::{Items, Mistake, Operands};
use crate::oracle::{Members, Term};

/// The inner elements that a kernel takes at once: the shortest run a kernel's last step holds. A
/// longer one left out shows more.
const TILE: usize = 16;

/// The list.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "first-term-left-out",
        wrong: |w, i| each_row(w, i, |w, i| without(w, i, |_| 0..1)),
    },
    Mistake {
        name: "last-term-left-out",
        wrong: |w, i| each_row(w, i, |w, i| without(w, i, |k| k - 1..k)),
    },
    Mistake {
        name: "next-row-read",
        wrong: next_row,
    },
    Mistake {
        name: "weight-by-its-other-axis",
        wrong: |w, i| each_row(w, i, other_axis),
    },
    Mistake {
        name: "twice-the-result",
        wrong: |_, i| Ok(i.right().iter().map(|y| 2.0 * y).collect()),
    },
];

/// What the table of mistakes asks beside the list: more of the sum left out than one term, which
/// is easier to see.
pub const LONGER: &[Mistake] = &[
    Mistake {
        name: "last-sixteen-terms-left-out",
        wrong: |w, i| each_row(w, i, |w, i| without(w, i, |k| k - TILE..k)),
    },
    Mistake {
        name: "last-eighth-left-out",
        wrong: |w, i| each_row(w, i, |w, i| without(w, i, |k| k - k / 8..k)),
    },
];

/// One item's operands: its row, the weight, the outputs and the inner width.
struct Row<'a> {
    x: &'a [f64],
    w: &'a [f64],
    out: usize,
    inner: usize,
}

fn row<'a>(words: &[u64], own: &'a [Members<'a>]) -> Result<Row<'a>, String> {
    let (&[places, out, inner, _], [x, w]) = (words, own) else {
        return Err("not a product's words and operands".into());
    };
    let ([x], [w]) = (x.0.as_slice(), w.0.as_slice()) else {
        return Err("a product's operand of several members".into());
    };
    let (out, inner) = (out as usize, inner as usize);
    if places != 1
        || out == 0
        || inner == 0
        || x.values.len() != inner
        || w.values.len() != out * inner
    {
        return Err(format!(
            "{} and {} elements for words {words:?}, one row an item",
            x.values.len(),
            w.values.len()
        ));
    }
    Ok(Row {
        x: x.values,
        w: w.values,
        out,
        inner,
    })
}

/// The rows of an item that has many which are asked: from the first on and evenly apart, and the
/// last one. The others stay right.
const ASKED: usize = 64;

/// The mistake `wrong` of a product of one row, in some rows of an item that has several.
fn each_row(
    words: &[u64],
    items: &Items<'_>,
    wrong: fn(&[u64], &Items<'_>) -> Result<Vec<f64>, String>,
) -> Result<Vec<f64>, String> {
    let (&[places, out, inner, format], [x, w]) = (words, items.own()) else {
        return wrong(words, items);
    };
    let ([x], [w]) = (x.0.as_slice(), w.0.as_slice()) else {
        return wrong(words, items);
    };
    let (places, out, inner) = (places as usize, out as usize, inner as usize);
    let mut all = items.right().to_vec();
    if places <= 1 || x.values.len() != places * inner || all.len() != places * out {
        return wrong(words, items);
    }
    for r in (0..places)
        .step_by(places.div_ceil(ASKED))
        .chain([places - 1])
    {
        let one = Term {
            values: &x.values[r * inner..][..inner],
            bounds: &[],
        };
        let alone = [Operands(vec![Members(vec![one]), Members(vec![*w])])];
        let asked =
            Items::new(&alone, &[0], 0, &items.right()[r * out..][..out]).ok_or("no item")?;
        all[r * out..][..out]
            .copy_from_slice(&wrong(&[1, out as u64, inner as u64, format], &asked)?);
    }
    Ok(all)
}

/// `sum x w`, eight lanes at a time.
pub(super) fn dot(x: &[f64], w: &[f64]) -> f64 {
    let mut lanes = [0.0; 8];
    let (a, b) = (x.chunks_exact(8), w.chunks_exact(8));
    let rest: f64 = a
        .remainder()
        .iter()
        .zip(b.remainder())
        .map(|(x, w)| x * w)
        .sum();
    for (a, b) in a.zip(b) {
        for ((l, x), w) in lanes.iter_mut().zip(a).zip(b) {
            *l += x * w;
        }
    }
    lanes.iter().sum::<f64>() + rest
}

/// The product without the inner elements `out` of the inner width: the right one less their terms.
fn without(
    words: &[u64],
    items: &Items<'_>,
    out: fn(usize) -> std::ops::Range<usize>,
) -> Result<Vec<f64>, String> {
    let r = row(words, items.own())?;
    let out = out(r.inner);
    let lost =
        r.w.chunks(r.inner)
            .map(|w| dot(&r.x[out.clone()], &w[out.clone()]));
    Ok(items
        .right()
        .iter()
        .zip(lost)
        .map(|(y, lost)| y - lost)
        .collect())
}

/// The item's result from the next item's row.
fn next_row(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let r = row(words, items.next()?)?;
    Ok(r.w.chunks(r.inner).map(|w| dot(r.x, w)).collect())
}

/// The weight read as `inner` rows of `out`: element `[n][k]` taken from place `k out + n`.
fn other_axis(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let r = row(words, items.own())?;
    let mut y = vec![0.0; r.out];
    for (x, w) in r.x.iter().zip(r.w.chunks(r.out)) {
        y.iter_mut().zip(w).for_each(|(y, w)| *y += x * w);
    }
    Ok(y)
}

#[cfg(test)]
#[path = "product_tests.rs"]
mod tests;
