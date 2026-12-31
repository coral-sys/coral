//! **Which tables of a step the launches of a unit are given**, and which facts of its contract are
//! over the others alone. A contract's facts tie the tables that its launches get to others that
//! they do not get, such as the lengths beside the rows that a write of K and V goes to. That a
//! launch goes by none of the others is a claim about its kernel: all tables of a step lie side by
//! side, so one that reads past the end of its own finds the next. The contract does not show it, a
//! run does: [`super::memory::blind_to`] lays other words there. Only who holds a [`Blind`], which
//! such a run alone gives, may leave a table or a fact out.
use super::ranges::{both, joined, Span};
use super::unit::At;
use coral_plan_ir::data::{
    kind_width, AffineData, ArgData, AssertData, ContractData, FamilyData, FrameData, LinearData,
    VarData, WordData,
};
use coral_plan_analysis::args::{affine_at, linear_at, RealArgs};
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_spec::model::value::WordKindData;
use std::collections::BTreeSet;

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// The most coordinates of a fact whose words are placed by the corners of its box.
const RANK: usize = 8;

/// The bytes of the word `w` at the point `x`.
fn bytes_of(at: &At<'_>, w: &WordData, x: &[i64]) -> Option<Span> {
    let base = at.args.base.get(to_usize(w.buffer.0))?;
    let gpu = to_usize(base.device.checked_sub(at.first_row)?);
    let bytes = kind_width(&w.kind);
    let by = linear_at(at.args, x, &w.index)?.checked_mul(i64::try_from(bytes).ok()?)?;
    Some(Span {
        gpu,
        at: base.offset.checked_add_signed(by)?,
        bytes,
    })
}

/// **The tables among [`At::members`] that a launch of `c` is given**: a pointer that it gets goes
/// into the table; it gets a word of the table by value, in an argument, a grid or a block; or an
/// event touches bytes of it, `touched`. `None` where one of these cannot be worked out: then
/// nobody may say that a table is not seen.
pub fn seen(at: &At<'_>, c: &ContractData, touched: &[Span]) -> Option<Vec<Span>> {
    let mut of = touched.to_vec();
    for l in c.events.iter().flat_map(|e| &e.launches) {
        let mut values: Vec<&AffineData> = l.grid.iter().chain(&l.block).collect();
        for a in &l.args {
            match a {
                ArgData::Ptr { buffer, offset } => {
                    values.push(offset);
                    let base = at.args.base.get(to_usize(buffer.0))?;
                    // One into the host's memory goes into no table of a GPU.
                    if let Some(gpu) = base.device.checked_sub(at.first_row) {
                        let by = affine_at(at.mem, at.args, &[], offset)?;
                        of.push(Span {
                            gpu: to_usize(gpu),
                            at: base.offset.checked_add_signed(by)?,
                            bytes: 1,
                        });
                    }
                }
                ArgData::Scalar { value, .. } => values.push(value),
                ArgData::Null => {}
            }
        }
        for (_, w) in values.into_iter().flat_map(|v| &v.words) {
            of.push(bytes_of(at, w, &[])?);
        }
    }
    let of = joined(of);
    // By their places: the members have the upload blocks first and the block tables after them,
    // wherever those lie.
    Some(joined(
        at.members
            .iter()
            .filter(|m| !both(&[**m], &of).is_empty())
            .copied()
            .collect(),
    ))
}

/// **The tables that no launch of a unit went by in one run of a check**: its launches are not
/// given them, and with other words there everything came out the same. It is of that unit, that
/// step, what its earlier units made then, and the kernels that ran: so it is a value that each
/// check gets for itself and hands on to nobody.
pub struct Blind {
    tables: Vec<Span>,
}

impl Blind {
    /// None: nothing is left out.
    pub fn none() -> Blind {
        Blind { tables: vec![] }
    }

    /// Of `tables`, which the launches are not given, by the run that lays other words into each of
    /// them and says what was odd then. Where something was, it is none.
    ///
    /// # Errors
    /// The run's.
    pub fn by_run(
        tables: &[Span],
        run: impl FnOnce() -> Result<Option<String>, String>,
    ) -> Result<(Blind, Option<String>), String> {
        if tables.is_empty() {
            return Ok((Blind::none(), None));
        }
        let odd = run()?;
        let tables = if odd.is_none() {
            tables.to_vec()
        } else {
            vec![]
        };
        Ok((Blind { tables }, odd))
    }

    /// Whether `x` lies in one of them.
    pub fn has(&self, x: &Span) -> bool {
        lies(x, &self.tables)
    }

    /// Whether each of them is one of `not_given`, those that another step's launches, or other
    /// words', are not given.
    pub fn within(&self, not_given: &[Span]) -> bool {
        self.tables.iter().all(|t| lies(t, not_given))
    }

    pub fn tables(&self) -> &[Span] {
        &self.tables
    }
}

/// Whether `x` lies whole in one of `of`.
pub fn lies(x: &Span, of: &[Span]) -> bool {
    of.iter()
        .any(|t| t.gpu == x.gpu && t.at <= x.at && x.end() <= t.end())
}

/// How many words [`to_edge`] gives for one fact: the first may break another one, as that a row's
/// numbers all differ.
const TRIED: usize = 16;
/// The points of a fact's box that it looks at.
const POINTS: i64 = 1 << 16;

/// A word with another number: where it lies, the number, and its bytes.
pub type Numbered = (Span, i64, Vec<u8>);

/// **Words with which the fact `f`, which holds, would stand at its edge**, each with its number
/// and its bytes there: at a point where its guards hold, one word that lies whole in one of
/// `values` takes the number with which what `f` keeps from falling below 0 is 0. Whether another
/// fact forbids it is the caller's to ask.
pub fn to_edge(at: &At<'_>, f: &AssertData, values: &[Span]) -> Vec<Numbered> {
    let AssertData::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = f
    else {
        return vec![];
    };
    let sizes: Option<Vec<i64>> = bounds.iter().map(|b| linear_at(at.args, &[], b)).collect();
    let Some(sizes) = sizes.filter(|all| all.iter().all(|n| *n > 0)) else {
        return vec![];
    };
    let points = sizes
        .iter()
        .fold(1i64, |n, s| n.saturating_mul(*s))
        .min(POINTS);
    let value = |a: &AffineData, x: &[i64]| affine_at(at.mem, at.args, x, a);
    let mut out = vec![];
    for n in 0..points {
        let (mut rest, mut x) = (n, vec![0; sizes.len()]);
        for (x, size) in x.iter_mut().zip(&sizes).rev() {
            (*x, rest) = (rest % size, rest / size);
        }
        if !guards.iter().all(|g| value(g, &x).is_some_and(|v| v >= 0)) {
            continue;
        }
        let Some(number) = value(conclusion, &x) else {
            continue;
        };
        for (by, w) in &conclusion.words {
            let Some(place) =
                bytes_of(at, w, &x).filter(|s| *by != 0 && number % by == 0 && lies(s, values))
            else {
                continue;
            };
            let alone = AffineData {
                linear: LinearData {
                    constant: 0,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: vec![(1, w.clone())],
            };
            let new = value(&alone, &x).and_then(|own| own.checked_sub(number / by));
            if let Some((new, bytes)) = new.and_then(|new| Some((new, stored(&w.kind, new)?))) {
                out.push((place, new, bytes));
            }
        }
        if out.len() >= TRIED {
            break;
        }
    }
    out.truncate(TRIED);
    out
}

/// `x` as a word of `kind` holds it, the low byte first. `None` where it is none.
fn stored(kind: &WordKindData, x: i64) -> Option<Vec<u8>> {
    Some(match kind {
        WordKindData::U8 => u8::try_from(x).ok()?.to_le_bytes().to_vec(),
        WordKindData::U32 => u32::try_from(x).ok()?.to_le_bytes().to_vec(),
        WordKindData::I32 => i32::try_from(x).ok()?.to_le_bytes().to_vec(),
        WordKindData::U64 => u64::try_from(x).ok()?.to_le_bytes().to_vec(),
        WordKindData::I64 => x.to_le_bytes().to_vec(),
    })
}

/// The boxes of the fact `f`, each with the words at its points.
pub fn boxes(f: &AssertData) -> Vec<(&[LinearData], Vec<&WordData>)> {
    fn words<'a>(of: &[&'a AffineData]) -> Vec<&'a WordData> {
        of.iter().flat_map(|a| &a.words).map(|w| &w.1).collect()
    }
    fn side(x: &FamilyData) -> Vec<&WordData> {
        words(&x.guards.iter().chain([&x.value]).collect::<Vec<_>>())
    }
    match f {
        AssertData::Stores { .. } => vec![],
        AssertData::AllHold {
            bounds,
            guards,
            conclusion: value,
            ..
        }
        | AssertData::Distinct {
            bounds,
            guards,
            value,
            ..
        } => {
            vec![(
                bounds,
                words(&guards.iter().chain([value]).collect::<Vec<_>>()),
            )]
        }
        AssertData::Apart { left, right } => {
            vec![(&left.bounds, side(left)), (&right.bounds, side(right))]
        }
    }
}

/// The bytes of the word `w` at the corners of a box of `sizes`. Its place is linear in the
/// coordinates, so it is least and most there. `None` where a coordinate is cut, or there are too
/// many.
fn corners(at: &At<'_>, w: &WordData, sizes: &[i64]) -> Option<Vec<Span>> {
    let plain = |t: &(i64, VarData)| matches!(t.1, VarData::Dim(_) | VarData::Param(_));
    if sizes.len() > RANK || !w.index.terms.iter().all(plain) {
        return None;
    }
    let corner = |n: usize| -> Vec<i64> {
        sizes
            .iter()
            .enumerate()
            .map(|(i, s)| if n >> i & 1 == 1 { (s - 1).max(0) } else { 0 })
            .collect()
    };
    (0..1usize << sizes.len())
        .map(|n| bytes_of(at, w, &corner(n)))
        .collect()
}

/// **The bytes of one word of the table `x`**, where the facts of the plan's contracts name one
/// width for it. `None` where they name none, or two.
pub fn width(at: &At<'_>, x: &Span) -> Option<usize> {
    let plan = &at.d.plans[at.plan];
    let contracts: BTreeSet<usize> = plan.units.iter().map(|u| to_usize(u.contract.0)).collect();
    let events = contracts
        .into_iter()
        .filter_map(|c| at.d.contracts.get(c))
        .flat_map(|c| &c.events);
    let mut named = BTreeSet::new();
    for (bounds, words) in events.flat_map(|e| &e.int_pre).flat_map(boxes) {
        let sizes: Option<Vec<i64>> = bounds.iter().map(|b| linear_at(at.args, &[], b)).collect();
        // A box without a point names no word: what stands after the live entries has none in a
        // full step, and its first place is another table's then.
        let Some(sizes) = sizes.filter(|all| all.iter().all(|n| *n > 0)) else {
            continue;
        };
        let here = |w: &&WordData| {
            corners(at, w, &sizes).is_some_and(|all| all.iter().any(|b| lies(b, &[*x])))
        };
        named.extend(
            words
                .into_iter()
                .filter(here)
                .map(|w| to_usize(kind_width(&w.kind))),
        );
    }
    let [one] = named.into_iter().collect::<Vec<_>>()[..] else {
        return None;
    };
    x.bytes.is_multiple_of(one as u64).then_some(one)
}

/// The most steps of a plan whose places are worked out for one fact.
const STEPS: usize = 1 << 13;

/// The numbers of the parameters that the lines `of` speak of.
fn params<'a>(of: impl IntoIterator<Item = &'a LinearData>) -> Vec<usize> {
    let terms = of.into_iter().flat_map(|l| &l.terms);
    let named = terms.filter_map(|(_, v)| {
        if let VarData::Param(p) = v {
            Some(to_usize(p.0))
        } else {
            None
        }
    });
    named.collect::<BTreeSet<_>>().into_iter().collect()
}

/// **Whether each of `words` lies in a table of `blind` at every point of the box `bounds`, in each
/// step of the plan that has a point**, of which there has to be one. A step differs from this one
/// by the parameters that the fact speaks of, within the plan's ranges: what stands after the live
/// entries has a point in each step but a full one. False where these are too many, where a buffer
/// of the words lies elsewhere in another step, and where a place cannot be worked out.
fn unseen_in_each_step(
    at: &At<'_>,
    bounds: &[LinearData],
    words: &[&WordData],
    blind: &Blind,
) -> bool {
    let named = params(bounds.iter().chain(words.iter().map(|w| &w.index)));
    let frame = &at.d.plans[at.plan].frame;
    let one = |p: &usize| {
        let (lo, hi) = *frame.params.get(*p)?;
        Some((
            *p,
            lo,
            to_usize(hi.checked_sub(lo)?.checked_add(1)?.try_into().ok()?),
        ))
    };
    let Some(ranges) = named.iter().map(one).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let steps = ranges
        .iter()
        .try_fold(1usize, |n, r| n.checked_mul(r.2))
        .filter(|n| *n <= STEPS);
    let spans = |ints: &[i64]| -> Option<Vec<(i64, i64)>> {
        let all = frame_sizes(frame, ints).ok()?.spans;
        words
            .iter()
            .map(|w| all.get(to_usize(w.buffer.0)).copied())
            .collect()
    };
    let (Some(steps), Some(here)) = (steps, spans(&at.args.ints)) else {
        return false;
    };
    let mut had = false;
    for step in 0..steps {
        let (mut args, mut n) = (
            RealArgs {
                ints: at.args.ints.clone(),
                base: at.args.base.clone(),
            },
            step,
        );
        for (p, lo, count) in &ranges {
            let Some(int) = args.ints.get_mut(*p) else {
                return false;
            };
            *int = lo + i64::try_from(n % count).unwrap_or(0);
            n /= count;
        }
        let there = At { args: &args, ..*at };
        let Some(sizes) = bounds
            .iter()
            .map(|b| linear_at(&args, &[], b))
            .collect::<Option<Vec<i64>>>()
        else {
            return false;
        };
        if sizes.iter().any(|n| *n <= 0) {
            continue;
        }
        had = true;
        let gone = |w: &&WordData| {
            corners(&there, w, &sizes).is_some_and(|all| all.iter().all(|x| blind.has(x)))
        };
        if spans(&args.ints).as_ref() != Some(&here) || !words.iter().all(gone) {
            return false;
        }
    }
    had
}

/// **Whether no launch went by a word of the fact `f`**: each of its words lies, at every point of
/// its box, in one of the tables of `blind`. One word that lies elsewhere, or whose place is not
/// worked out, and it is false. So is it for a fact that speaks of no word. A step without a point
/// of it says nothing of where its words lie, so the plan's other steps are looked at
/// ([`unseen_in_each_step`]). Which tables a launch goes by is a matter of its kernel and not of
/// the step, so a full step does not leave a question open that a smaller one of the plan has no
/// cause to ask.
pub fn nobody_sees(at: &At<'_>, f: &AssertData, blind: &Blind) -> bool {
    let AssertData::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = f
    else {
        return false;
    };
    let words: Vec<&WordData> = guards
        .iter()
        .chain([conclusion])
        .flat_map(|a| &a.words)
        .map(|w| &w.1)
        .collect();
    let sizes: Option<Vec<i64>> = bounds.iter().map(|b| linear_at(at.args, &[], b)).collect();
    let Some(sizes) = sizes.filter(|_| !words.is_empty()) else {
        return false;
    };
    if sizes.iter().any(|n| *n <= 0) {
        return unseen_in_each_step(at, bounds, &words, blind);
    }
    words
        .iter()
        .all(|w| corners(at, w, &sizes).is_some_and(|all| all.iter().all(|x| blind.has(x))))
}

/// **Whether the fact `f` says of one word that `changed` holds no more than how it lies to words
/// that no launch goes by**, as that a request lists as many rows as its length asks for. Beside
/// another request's word it breaks, and no launch could tell: so such a word may be asked without
/// it. It is a bound for all points of a box, its conclusion has a word in a table of `blind` at
/// every point, and one word more, in a table that holds one of `changed`; no other word is in it,
/// in a guard neither. Every other fact stays: a bound on that word alone, one that ties it to
/// another word that a launch goes by, one that only holds where a word of `blind` says so, and
/// that places lie apart. A launch may rest on each of these.
pub fn hangs_on(at: &At<'_>, f: &AssertData, blind: &Blind, changed: &[Span]) -> bool {
    let AssertData::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = f
    else {
        return false;
    };
    let sizes: Option<Vec<i64>> = bounds.iter().map(|b| linear_at(at.args, &[], b)).collect();
    let Some(sizes) = sizes.filter(|all| all.iter().all(|n| *n > 0)) else {
        return false;
    };
    let tables: Vec<Span> = at
        .members
        .iter()
        .filter(|m| changed.iter().any(|x| lies(x, &[**m])))
        .copied()
        .collect();
    let all_in = |w: &WordData, of: &dyn Fn(&Span) -> bool| {
        corners(at, w, &sizes).is_some_and(|all| all.iter().all(of))
    };
    let gone = |w: &WordData| all_in(w, &|x| blind.has(x));
    let guarded = guards.iter().flat_map(|a| &a.words).all(|(_, w)| gone(w));
    let (hidden, others): (Vec<_>, Vec<_>) = conclusion
        .words
        .iter()
        .map(|(_, w)| w)
        .partition(|w| gone(w));
    let [one] = others[..] else { return false };
    guarded && !hidden.is_empty() && all_in(one, &|x| lies(x, &tables))
}

/// The most that `l` can be in a step of the plan with `frame`, by the ranges of its sizes. `None`
/// where it speaks of anything else.
fn most(frame: &FrameData, l: &LinearData) -> Option<i128> {
    let terms = l.terms.iter().map(|(n, v)| {
        let VarData::Param(p) = v else { return None };
        let (lo, hi) = *frame.params.get(to_usize(p.0))?;
        i128::from(*n).checked_mul(i128::from(if *n > 0 { hi } else { lo }))
    });
    let sum = terms
        .collect::<Option<Vec<i128>>>()?
        .into_iter()
        .sum::<i128>();
    l.stride_terms
        .is_empty()
        .then_some(i128::from(l.constant) + sum)
}

/// **Whether the fact `f` has no point in any step that the plan with `frame` takes**, such as one
/// over the rows after the live ones in a plan of one row. A fact whose box is empty in one step
/// and not in another is not one of these.
pub fn never_has_a_point(frame: &FrameData, f: &AssertData) -> bool {
    let AssertData::AllHold { bounds, .. } = f else {
        return false;
    };
    bounds
        .iter()
        .any(|b| most(frame, b).is_some_and(|n| n <= 0))
}
