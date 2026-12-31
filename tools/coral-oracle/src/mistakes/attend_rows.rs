//! **The mistakes of attention for some of the rows** (`coral/attention-rows`): those of
//! `coral/attention` in a row that sees every key place, asked row by row (`attend_places`), and
//! one of its own. A row has no key place that is its own by the operator's words. Here it is the
//! one of the row's number, to which the rows of numbers let it lean
//! (`inputs::attention::of_some_rows`).
use super::attend::{
    weighed, LOUDEST_HEAD_LARGER, MIDDLE_PAGE_EXCHANGED, MISTAKES as OF_ONE, OWN_POSITION_LEFT_OUT,
    QUIETEST_HEAD_LARGER, TWO_HEADS_EXCHANGED,
};
use super::attend_places::{asked, term, turned, WrongFunction};
use super::{tensor, Items, Mistake, Operands};
use crate::oracle::attend_rows::RowsOp;
use crate::oracle::plain::softmax;
use crate::oracle::Members;
use crate::policy::mistakes::{Required, When, ALWAYS};

/// The heads are the third word, the rows the first and a member's key places the second.
const HEADS: &[When] = &[When::Above(2, 1)];

/// What a kernel has to refuse.
pub const REQUIRED: &[Required] = &[
    ("one-key-left-out", ALWAYS),
    ("scale-a-sixteenth-larger", ALWAYS),
    ("scale-a-sixteenth-larger-in-the-first-tiles", ALWAYS),
    ("middle-page-exchanged", ALWAYS),
    ("two-heads-exchanged", HEADS),
    ("loudest-head-a-twentieth-larger", ALWAYS),
    ("quietest-head-a-twentieth-larger", HEADS),
    ("only-as-many-keys-as-rows", &[When::Over(1, 0)]),
];

/// The wrong function of each.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "one-key-left-out",
        wrong: |w, i| each_row(w, i, OWN_POSITION_LEFT_OUT.wrong),
    },
    Mistake {
        name: "scale-a-sixteenth-larger",
        wrong: |w, i| each_row(w, i, OF_ONE[0].wrong),
    },
    Mistake {
        name: "scale-a-sixteenth-larger-in-the-first-tiles",
        wrong: |w, i| each_row(w, i, OF_ONE[1].wrong),
    },
    Mistake {
        name: "middle-page-exchanged",
        wrong: |w, i| each_row(w, i, MIDDLE_PAGE_EXCHANGED.wrong),
    },
    Mistake {
        name: "two-heads-exchanged",
        wrong: |w, i| each_row(w, i, TWO_HEADS_EXCHANGED.wrong),
    },
    Mistake {
        name: "loudest-head-a-twentieth-larger",
        wrong: |w, i| each_row(w, i, LOUDEST_HEAD_LARGER.wrong),
    },
    Mistake {
        name: "quietest-head-a-twentieth-larger",
        wrong: |w, i| each_row(w, i, QUIETEST_HEAD_LARGER.wrong),
    },
    Mistake {
        name: "only-as-many-keys-as-rows",
        wrong: few_keys,
    },
];

/// A step of this operator, its keys and values place by place.
struct Step<'a> {
    of: RowsOp,
    q: &'a [f64],
    k: Vec<&'a [f64]>,
    v: Vec<&'a [f64]>,
    /// The words of `coral/attention` for one row that sees every key place.
    one: [u64; 8],
}

impl<'a> Step<'a> {
    fn of(words: &[u64], items: &Items<'a>) -> Result<Step<'a>, String> {
        let (of, _) = RowsOp::read(words)?;
        let member = of.kv_heads * of.dim;
        let places = |i: usize| {
            Ok::<_, String>(
                of.members(items.own(), i)?
                    .iter()
                    .flat_map(|m| m.chunks(member))
                    .collect(),
            )
        };
        let (q, k, v): (_, Vec<&[f64]>, Vec<&[f64]>) =
            (tensor(items.own(), 0)?, places(1)?, places(2)?);
        if q.len() != of.rows * of.heads * of.dim
            || items.right().len() != q.len()
            || k.is_empty()
            || k.len() != v.len()
        {
            return Err(format!(
                "{} numbers of queries, {} keys and {} values for {words:?}",
                q.len(),
                k.len(),
                v.len()
            ));
        }
        Ok(Step {
            of,
            q,
            k,
            v,
            one: [1, words[2], words[3], words[4], 0, 0, 0, words[5]],
        })
    }

    /// The right result, with some rows as `wrong` makes them of the row's number and its query.
    fn with(
        &self,
        right: &[f64],
        wrong: &dyn Fn(usize, &'a [f64]) -> Result<Vec<f64>, String>,
    ) -> Result<Vec<f64>, String> {
        let row = self.of.heads * self.of.dim;
        let mut out = right.to_vec();
        for r in asked(self.of.rows) {
            out[r * row..][..row].copy_from_slice(&wrong(r, &self.q[r * row..][..row])?);
        }
        Ok(out)
    }
}

/// The mistake `wrong` of one row that sees every key place, in some of the rows; the key of the
/// row's number is the last one that it sees.
fn each_row(words: &[u64], items: &Items<'_>, wrong: WrongFunction) -> Result<Vec<f64>, String> {
    let step = Step::of(words, items)?;
    let row = step.of.heads * step.of.dim;
    step.with(items.right(), &|r, q| {
        let own = r % step.k.len();
        let alone = [Operands(vec![
            Members(vec![term(q)]),
            turned(&step.k, own),
            turned(&step.v, own),
        ])];
        wrong(
            &step.one,
            &Items::new(&alone, &[0], 0, &items.right()[r * row..][..row]).ok_or("no item")?,
        )
    })
}

/// The keys, or the values, of the first `few` places.
fn first<'a>(of: &[&'a [f64]], few: usize) -> Members<'a> {
    Members(of[..few].iter().map(|x| term(x)).collect())
}

/// **A row sees only as many key places as there are rows**, the first ones: a kernel that takes
/// one count for both.
///
/// # Errors
/// No more key places than rows.
fn few_keys(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let step = Step::of(words, items)?;
    let few = step.of.rows;
    if few >= step.k.len() {
        return Err(format!("{few} rows over {} key places", step.k.len()));
    }
    step.with(items.right(), &|_, q| {
        let alone = [Operands(vec![
            Members(vec![term(q)]),
            first(&step.k, few),
            first(&step.v, few),
        ])];
        weighed(
            &step.one,
            &Items::new(&alone, &[0], 0, q).ok_or("no item")?,
            &softmax,
        )
    })
}
