//! The store and the attention against numbers worked out from what they mean, position by
//! position.
use crate::calls::{Generation, PinnedCall, PinnedCalls};
use super::*;
use crate::cases::write_case;
use crate::ir::Module;
use crate::layout::MeshShape;
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
};

mod large_scores;
mod not_finite;
mod sizes;
mod groups;
mod window;

pub(crate) fn array(element: Element, shape: &[u64]) -> ProgramArrayWire {
    ProgramArrayWire {
        element,
        shape: shape.to_vec(),
        place: ProgramPlaceWire::Whole,
    }
}

/// A module on one chip that takes `arrays`, the first of them for good if `keeps`: then the first
/// output goes back into its memory.
pub(crate) fn module(
    arrays: &[ProgramArrayWire],
    keeps: bool,
    made: impl FnOnce(&mut ModuleBuilder) -> Result<Vec<Val>, EmitError>,
) -> Result<Module, EmitError> {
    module_on(1, arrays, keeps, made)
}

/// The same on `chips` chips, each with such arrays of its own.
pub(in crate::emit) fn module_on(
    chips: u64,
    arrays: &[ProgramArrayWire],
    keeps: bool,
    made: impl FnOnce(&mut ModuleBuilder) -> Result<Vec<Val>, EmitError>,
) -> Result<Module, EmitError> {
    let takes = arrays.iter().enumerate().map(|(i, a)| ProgramTakesWire {
        slot: i as u32,
        array: a.clone(),
        donated: keeps && i == 0,
    });
    let mut b = ModuleBuilder::new(MeshShape { chips }, takes.collect())?;
    let outputs = made(&mut b)?;
    let gives = outputs.iter().enumerate().map(|(i, v)| ProgramGivesWire {
        into: if keeps && i == 0 {
            ProgramResultWire::InPlace(0)
        } else {
            ProgramResultWire::Fresh((arrays.len() + i) as u32)
        },
        array: array(b.element(*v), b.shape(*v)),
    });
    let gives = gives.collect();
    b.finish(outputs, gives)
}

/// The integer type that a pool of such numbers has.
pub(in crate::emit) fn kept(number: Element) -> Element {
    if number == Element::Bf16 {
        Element::U16
    } else {
        Element::U32
    }
}

/// The bits of a number that `number` has exactly.
pub(in crate::emit) fn bits(number: Element, x: f64) -> f64 {
    let all = (x as f32).to_bits();
    assert_eq!(f64::from(x as f32), x);
    if number == Element::F32 {
        return f64::from(all);
    }
    assert_eq!(all & 0xffff, 0, "{x} is no bf16");
    f64::from(all >> 16)
}

/// Bits of anything, for places that nobody wrote: every fourth a NaN with a payload, every fourth
/// a denormal, the others as they come.
pub(in crate::emit) fn anything(number: Element, at: usize) -> f64 {
    let h = (at as u32 + 1).wrapping_mul(2_654_435_761);
    let all = match at % 4 {
        0 => 0x7f81_0001 | h & 0x803f_ffff,
        1 => 1 | h & 0x807f_ffff,
        _ => h,
    };
    f64::from(if number == Element::F32 {
        all
    } else {
        all >> 16
    })
}

/// Small numbers that bf16 has exactly, of both signs, different from place to place.
pub(in crate::emit) fn small(seed: usize, at: usize) -> f64 {
    let h = ((at * 31 + seed * 977 + 7) as u32).wrapping_mul(2_654_435_761) >> 16;
    f64::from(h % 127) / 32.0 - 2.0 + 1.0 / 32.0
}

#[test]
fn a_kept_row_changes_its_own_place_and_no_other_bit() {
    let (pages, page, heads, dim) = (5, 4, 2, 3);
    let shape = [pages, page, 2, heads, dim];
    let wide = (heads * dim) as usize;
    // Two rows store nothing. The last one's number is a place of the pool if its upper half is cut
    // away.
    for ((name, number, slot, slots), once) in [
        (
            "bf16",
            Element::Bf16,
            Element::I64,
            [13, 0, -1, 19, 6, 5 - (1_i64 << 32)],
        ),
        (
            "f32",
            Element::F32,
            Element::I32,
            [13, 0, -1, 19, 6, i64::from(i32::MIN)],
        ),
    ]
    .into_iter()
    .flat_map(|x| [(x, false), (x, true)])
    {
        let rows = slots.len() as u64;
        let row = array(kept(number), &[rows, heads * dim]);
        let given = [
            array(kept(number), &shape),
            array(slot, &[rows]),
            row.clone(),
            row,
        ];
        let m = module(&given, true, |b| {
            Ok(vec![keep(b, Val(0), Val(1), (Val(2), Val(3)), once)?])
        });
        let count = shape.iter().product::<u64>() as usize;
        let before: Vec<f64> = (0..count).map(|i| anything(number, i)).collect();
        // The new rows are any bits too.
        let half = |seed: usize| -> Vec<f64> {
            let new = |i| anything(number, i + 1000 * seed);
            (0..slots.len() * wide).map(new).collect()
        };
        let (keys, values) = (half(1), half(2));
        let mut after = before.clone();
        for (t, slot) in slots.iter().enumerate().filter(|(_, s)| **s >= 0) {
            for g in 0..heads as usize {
                for e in 0..dim as usize {
                    // All heads' keys, then all heads' values.
                    let (row, own) = (*slot as usize * 2 * wide, g * dim as usize + e);
                    after[row + own] = keys[t * wide + own];
                    after[row + wide + own] = values[t * wide + own];
                }
            }
        }
        let slots = slots.iter().map(|s| *s as f64).collect();
        write_case(
            &format!("keep-{name}{}", if once { "-once" } else { "" }),
            &m.expect("fits"),
            &[vec![before], vec![slots], vec![keys], vec![values]],
            &[vec![after]],
            0.0,
        );
    }
}

/// **No place comes twice**: rows without a slot get a negative number each, no two the same, and
/// all others keep theirs. Two that had one would make the promise to the compiler false.
#[test]
fn each_row_without_a_slot_has_a_place_of_its_own() {
    let given = [array(Element::I32, &[6])];
    let m = module(&given, false, |b| Ok(vec![each_its_own(b, Val(0), 6)?]));
    let (at, own) = (
        [13.0, -1.0, -1.0, 19.0, 0.0, -1.0],
        [13.0, -2.0, -3.0, 19.0, 0.0, -6.0],
    );
    write_case(
        "keep-each-its-own",
        &m.expect("fits"),
        &[vec![at.to_vec()]],
        &[vec![own.to_vec()]],
        0.0,
    );
    let many = module(&given, false, |b| {
        Ok(vec![each_its_own(b, Val(0), 1 << 31)?])
    });
    assert!(matches!(many, Err(EmitError::Shape { at: "keep", why }) if why.contains("an i32")));
}

#[test]
fn a_store_that_does_not_fit_is_refused() {
    let (bf16, ints) = (Element::Bf16, Element::I32);
    let refused = |pool: ProgramArrayWire, keys: ProgramArrayWire, why: &str| {
        let given = [pool, array(ints, &[6]), keys.clone(), keys];
        let m = module(&given, false, |b| {
            Ok(vec![keep(b, Val(0), Val(1), (Val(2), Val(3)), false)?])
        });
        assert!(
            matches!(m, Err(EmitError::Shape { at: "keep", why: w }) if w.contains(why)),
            "{why}: {m:?}"
        );
    };
    let (pool, keys) = (
        array(Element::U16, &[5, 4, 2, 2, 3]),
        array(Element::U16, &[6, 6]),
    );
    refused(array(bf16, &[5, 4, 2, 2, 3]), keys.clone(), "no ui16");
    refused(
        array(Element::U16, &[5, 4, 2, 6]),
        keys.clone(),
        "is not [pages",
    );
    refused(
        array(Element::U16, &[1 << 20, 1 << 11, 2, 2, 3]),
        keys,
        "an i32",
    );
    refused(pool.clone(), array(Element::U32, &[6, 6]), "not the pool's");
    refused(pool.clone(), array(Element::U16, &[5, 6]), "not the pool's");
    refused(pool, array(bf16, &[6, 6]), "are floats");
}

/// Positions a page, pages of the pool, and places in a request's list of pages.
pub(in crate::emit) const C: usize = 4;
pub(in crate::emit) const P: usize = 10;
pub(in crate::emit) const M: usize = 3;

/// Four requests and room for six; ten rows and room for twelve.
/// - Request 0 adds one row to its five. Its first page is request 1's too.
/// - Request 1 brings the second part of a prompt behind that page.
/// - Request 2 is one row long.
/// - Request 3 brings the second part of a prompt, over a page's border.
///
/// The requests past the live ones have lengths and pages that nobody may look at, some outside the
/// pool.
pub(in crate::emit) struct Step {
    pub(in crate::emit) pages: [[i64; M]; 6],
    pub(in crate::emit) lens: [i64; 6],
    pub(in crate::emit) starts: [i64; 7],
}

pub(in crate::emit) const ROWS: usize = 12;

pub(in crate::emit) const STEP: Step = Step {
    pages: [
        [3, 1, 0],
        [3, 7, 0],
        [5, 0, 0],
        [2, 8, 6],
        [99, -5, 1 << 30],
        [-1, i32::MIN as i64, 12],
    ],
    lens: [6, 7, 1, 9, 77, -7],
    starts: [0, 1, 4, 5, 10, 10, 10],
};

impl Step {
    /// The live rows: each one's request and position.
    pub(in crate::emit) fn rows(&self) -> Vec<(usize, usize)> {
        let of = |r: usize| {
            let own = self.starts[r + 1] - self.starts[r];
            (self.lens[r] - own..self.lens[r]).map(move |p| (r, p as usize))
        };
        (0..4).flat_map(of).collect()
    }

    /// Where position `p` of request `r` lies in the pool.
    pub(in crate::emit) fn place(&self, r: usize, p: usize) -> usize {
        self.pages[r][p / C] as usize * C + p % C
    }

    pub(in crate::emit) fn tables(&self) -> [Vec<f64>; 3] {
        let numbers = |x: &[i64]| x.iter().map(|v| *v as f64).collect();
        [
            numbers(&self.pages.concat()),
            numbers(&self.lens),
            numbers(&self.starts),
        ]
    }
}

/// Heads of one chip and their numbers.
#[derive(Clone, Copy)]
struct Heads {
    number: Element,
    heads: usize,
    kv_heads: usize,
}

const DIM: usize = 6;

impl Heads {
    fn words(self) -> [u64; 8] {
        let format = u64::from(self.number == Element::F32);
        let (h, g) = (self.heads as u64, self.kv_heads as u64);
        [1, h, g, DIM as u64, 1, 0, 0, format]
    }

    fn name(self) -> String {
        let of = if self.number == Element::F32 {
            "f32"
        } else {
            "bf16"
        };
        format!("{of}-{}-over-{}", self.heads, self.kv_heads)
    }

    /// How far a right result may be off, by the roundings. All numbers are below 2 and there are
    /// [`DIM`] = 6 of them in a head, so a score's products sum to 24 at the most and a score is
    /// below 10.
    ///
    /// In f32, with `u = 2^-24` and at most 12 positions: a sum of products is off by `6 * 24 u`,
    /// over the root of 6 by `59 u`; the root and the quotient add `2 * 10 u`; the greatest score
    /// is off as much, and taking it away adds `20 u`. So an exponent is off by `178 u`, and its
    /// exponential, itself good to `4 u`, by `182 u` of its size. Their sum is off by `11 u` more,
    /// a weight by `182 + 193 + 1 = 376 u` of its size. The weights sum to 1 and a value is below
    /// 2: the result is off by `2 * (376 + 12) u`, less than `800 u`.
    ///
    /// In bf16, of 8 significant bits, one rounding is off by up to `2^-8` of the number. The
    /// weights are rounded so, which moves the result by `2 * 2^-8`, and then the result itself,
    /// which is compared with the larger of 1 and its size: `2^-8`, and `2^-15` for what the first
    /// rounding had moved.
    fn tolerance(self) -> f64 {
        let f32 = 800.0 * (-24_f64).exp2();
        if self.number == Element::F32 {
            f32
        } else {
            3.0 * (-8_f64).exp2() + (-15_f64).exp2() + f32
        }
    }

    /// The number of element `e` of the key (0) or the value (1) of head `g` at `place`, and its
    /// index in the pool.
    fn cell(self, place: usize, g: usize, half: usize, e: usize) -> (f64, usize) {
        let at = ((place * 2 + half) * self.kv_heads + g) * DIM + e;
        (small(5, at), at)
    }

    /// The pool once `written` places have their keys and values; the others hold anything.
    fn pool(self, written: &[usize]) -> Vec<f64> {
        let mut pool: Vec<f64> = (0..P * C * self.kv_heads * 2 * DIM)
            .map(|i| anything(self.number, i))
            .collect();
        for place in written {
            for i in 0..self.kv_heads * 2 * DIM {
                let (half, g, e) = (i / DIM / self.kv_heads, i / DIM % self.kv_heads, i % DIM);
                let (x, at) = self.cell(*place, g, half, e);
                pool[at] = bits(self.number, x);
            }
        }
        pool
    }

    /// The queries of all rows; those past the live ones are no numbers.
    fn queries(self, live: usize) -> Vec<f64> {
        let wide = self.heads * DIM;
        let q = |i| {
            if i < live * wide {
                small(3, i)
            } else {
                f64::NAN
            }
        };
        (0..ROWS * wide).map(q).collect()
    }

    /// What `coral/attention` is for each live row, position by position; a row past them is not
    /// looked at.
    fn attended(self, step: &Step) -> Vec<f64> {
        self.attended_by(step, 0, |r| r)
    }

    /// The same if a row saw `later` positions behind its own too, or request `r` had the pages of
    /// request `whose(r)`.
    fn attended_by(self, step: &Step, later: usize, whose: impl Fn(usize) -> usize) -> Vec<f64> {
        let sees = |r, own| (0..=own + later).map(|j| step.place(whose(r), j)).collect();
        self.attended_over(step, DIM as f64, sees, |g| g)
    }

    /// What each live row gets if row `own` of request `r` sees the places `sees(r, own)` of the
    /// pool, its scores are divided by the root of `divisor`, and the query heads that share key
    /// head `g` read head `head(g)`.
    fn attended_over(
        self,
        step: &Step,
        divisor: f64,
        sees: impl Fn(usize, usize) -> Vec<usize>,
        head: impl Fn(usize) -> usize,
    ) -> Vec<f64> {
        let mut out = vec![f64::NAN; ROWS * self.heads * DIM];
        let queries = self.queries(ROWS);
        for (t, (r, own)) in step.rows().into_iter().enumerate() {
            let seen = sees(r, own);
            for h in 0..self.heads {
                let q = &queries[(t * self.heads + h) * DIM..][..DIM];
                let g = head(h * self.kv_heads / self.heads);
                let score = |place: &usize| -> f64 {
                    let dot: f64 = (0..DIM).map(|e| q[e] * self.cell(*place, g, 0, e).0).sum();
                    (dot / divisor.sqrt()).exp()
                };
                let scores: Vec<f64> = seen.iter().map(score).collect();
                let total: f64 = scores.iter().sum();
                for e in 0..DIM {
                    let of = |(s, place): (&f64, &usize)| s / total * self.cell(*place, g, 1, e).0;
                    out[(t * self.heads + h) * DIM + e] = scores.iter().zip(&seen).map(of).sum();
                }
            }
        }
        out
    }

    /// The arrays of an attention: the pool, the queries and the tables.
    fn arrays(self) -> Vec<ProgramArrayWire> {
        let (p, c, g, d) = (P as u64, C as u64, self.kv_heads as u64, DIM as u64);
        let rows = ROWS as u64;
        vec![
            array(kept(self.number), &[p, c, 2, g, d]),
            array(self.number, &[rows, self.heads as u64 * d]),
            array(Element::I32, &[6, M as u64]),
            array(Element::I32, &[6]),
            array(Element::I32, &[7]),
        ]
    }
}

const OVER: KeyValuePages = KeyValuePages {
    pool: Val(0),
    pages: Val(2),
    lens: Val(3),
    starts: Val(4),
    high: None,
};

fn heads(number: Element, heads: usize, kv_heads: usize) -> Heads {
    Heads {
        number,
        heads,
        kv_heads,
    }
}

/// Each place that a request of the step has.
pub(in crate::emit) fn written(step: &Step) -> Vec<usize> {
    let of = |r: usize| (0..step.lens[r] as usize).map(move |p| step.place(r, p));
    (0..4).flat_map(of).collect()
}

#[test]
fn a_row_attends_to_its_own_request_up_to_itself() {
    let (bf16, f32) = (Element::Bf16, Element::F32);
    let none = crate::calls::plain();
    for (z, at_once) in [
        (heads(bf16, 4, 1), AT_ONCE),
        (heads(bf16, 4, 2), AT_ONCE),
        (heads(bf16, 4, 4), AT_ONCE),
        (heads(f32, 4, 1), AT_ONCE),
        (heads(f32, 4, 2), AT_ONCE),
        // Five rows of the twelve at a time.
        (heads(f32, 4, 4), (5 * M * C * 4 * 2 * DIM * 4) as u64),
    ] {
        let m = module(&z.arrays(), false, |b| {
            let words = z.words();
            if at_once == AT_ONCE {
                let (out, pool) = attend(b, &words, Val(1), OVER, &none)?;
                assert_eq!(pool, OVER.pool);
                return Ok(vec![out]);
            }
            let (pool, words, _) = fits(b, &words, Val(1), OVER)?;
            Ok(vec![plain(b, pool, words, Val(1), OVER, at_once)?])
        })
        .expect("fits");
        let gathers = m
            .steps
            .iter()
            .filter(|s| s.results[0].shape.len() == 6)
            .count();
        assert_eq!(gathers, if at_once == AT_ONCE { 1 } else { 3 });
        let [pages, lens, starts] = STEP.tables();
        let parts = if at_once == AT_ONCE { "" } else { "-in-parts" };
        write_case(
            &format!("attend-{}{parts}", z.name()),
            &m,
            &[
                vec![z.pool(&written(&STEP))],
                vec![z.queries(STEP.rows().len())],
                vec![pages],
                vec![lens],
                vec![starts],
            ],
            &[vec![z.attended(&STEP)]],
            z.tolerance(),
        );
    }
}

/// The two faults that the cases are there for, on numbers that are all finite: each moves a result
/// by far more than a right one may be off.
#[test]
fn a_position_too_many_and_another_requests_pages_are_far_past_the_tolerance() {
    let (bf16, f32) = (Element::Bf16, Element::F32);
    for (z, least) in [
        (heads(bf16, 4, 1), 150.0),
        (heads(bf16, 4, 2), 150.0),
        (heads(bf16, 4, 4), 150.0),
        (heads(f32, 4, 1), 40_000.0),
        (heads(f32, 4, 2), 40_000.0),
        (heads(f32, 4, 4), 40_000.0),
    ] {
        let right = z.attended(&STEP);
        let past = |wrong: Vec<f64>| {
            let off = right.iter().zip(&wrong);
            let off = off.map(|(a, b)| (a - b).abs() / a.abs().max(1.0));
            off.filter(|o| o.is_finite()).fold(0.0, f64::max) / z.tolerance()
        };
        let later = past(z.attended_by(&STEP, 1, |r| r));
        let others = past(z.attended_by(&STEP, 0, |r| (r + 1) % 4));
        assert!(
            later > least && others > least,
            "{}: {later}, {others}",
            z.name()
        );
    }
}

/// The arrays of a unit that keeps and attends: those of an attention, the slots, the keys and the
/// values.
fn both(z: Heads) -> Vec<ProgramArrayWire> {
    let mut arrays = z.arrays();
    let row = array(z.number, &[ROWS as u64, (z.kv_heads * DIM) as u64]);
    arrays.extend([array(Element::I64, &[ROWS as u64]), row.clone(), row]);
    arrays
}

const NEW: (Val, Val, Val) = (Val(5), Val(6), Val(7));

/// [`keep`], and then [`attend`] over the pool that it leaves: rows of one request see each other's
/// keys of this step.
fn keep_and_attend(
    b: &mut ModuleBuilder,
    words: &[u64],
    queries: Val,
    (slots, keys, values): (Val, Val, Val),
    over: KeyValuePages,
    calls: &PinnedCalls,
) -> Result<(Val, Val), EmitError> {
    let kept = b.element(over.pool);
    let keys = b.bits_as(keys, kept)?;
    let values = b.bits_as(values, kept)?;
    let pool = keep(b, over.pool, slots, (keys, values), true)?;
    attend(b, words, queries, KeyValuePages { pool, ..over }, calls)
}

#[test]
fn rows_attend_to_what_their_own_step_keeps() {
    for z in [heads(Element::Bf16, 4, 2), heads(Element::F32, 4, 1)] {
        let none = crate::calls::plain();
        let m = module(&both(z), true, |b| {
            let (out, pool) = keep_and_attend(b, &z.words(), Val(1), NEW, OVER, &none)?;
            Ok(vec![pool, out])
        })
        .expect("fits");
        let rows = STEP.rows();
        let slots: Vec<usize> = rows.iter().map(|(r, p)| STEP.place(*r, *p)).collect();
        let after = written(&STEP);
        let mut before = after.clone();
        before.retain(|p| !slots.contains(p));
        // Rows past the live ones have numbers, which go nowhere.
        let half = |half: usize| -> Vec<f64> {
            let at = |i: usize| (i / (z.kv_heads * DIM), i / DIM % z.kv_heads, i % DIM);
            let x = |(t, g, e): (usize, usize, usize)| match slots.get(t) {
                Some(place) => z.cell(*place, g, half, e).0,
                None => 1.5,
            };
            (0..ROWS * z.kv_heads * DIM).map(|i| x(at(i))).collect()
        };
        let mut told: Vec<f64> = slots.iter().map(|s| *s as f64).collect();
        told.resize(ROWS, -1.0);
        let [pages, lens, starts] = STEP.tables();
        let given = [
            z.pool(&before),
            z.queries(rows.len()),
            pages,
            lens,
            starts,
            told,
            half(0),
            half(1),
        ]
        .map(|x| vec![x]);
        let (pool, out) = (z.pool(&after), z.attended(&STEP));
        let not = |x: &Vec<f64>| vec![vec![f64::NAN; x.len()]];
        let name = format!("keep-and-attend-{}", z.name());
        let seen = [not(&pool), vec![out.clone()]];
        write_case(&name, &m, &given, &seen, z.tolerance());
        let seen = [vec![pool], not(&out)];
        write_case(&format!("{name}-pool"), &m, &given, &seen, 0.0);
    }
}

/// What the kernel would compute that a program with a list lacks.
fn missing_in(why: &EmitError) -> CallRole {
    match why {
        EmitError::NoKernel { role, inputs } if !inputs.is_empty() => *role,
        why => panic!("{why:?}"),
    }
}

/// A kernel that reads pages, with these types and heads of 6. Its text is never run.
fn kernel(inputs: Vec<Type>, outputs: Vec<Type>) -> PinnedCall {
    PinnedCall {
        role: CallRole::AttendPagedRead,
        generation: Generation::V5e,
        name: "attend".into(),
        text: String::new(),
        sha256: [0; 32],
        inputs,
        outputs,
        constants: vec![("score_scale_squared".into(), 1, 6)],
    }
}

#[test]
fn a_kernel_that_fits_is_taken() {
    let z = heads(Element::Bf16, 4, 1);
    let ty = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let row = |n| ty(Element::Bf16, &[12, n, 6]);
    let pool = |element| ty(element, &[10, 4, 1, 2, 6]);
    let ints = |shape: &[u64]| ty(Element::I32, shape);
    let reads = |element| {
        let given = vec![row(4), pool(element), ints(&[6, 3]), ints(&[6]), ints(&[7])];
        kernel(given, vec![row(4)])
    };
    let mut other = reads(Element::U16);
    other.inputs[2] = ints(&[6, 4]);

    let attends = |z: Heads, calls: Vec<PinnedCall>| {
        let calls = PinnedCalls::of(Generation::V5e, calls);
        let m = module(&z.arrays(), false, |b| {
            Ok(vec![attend(b, &z.words(), Val(1), OVER, &calls)?.0])
        });
        m.map(|m| m.calls).map_err(|why| missing_in(&why))
    };
    assert_eq!(
        attends(z, vec![other.clone(), reads(Element::U16)]),
        Ok(vec![reads(Element::U16)])
    );
    // A program with a list gets no plain attention where none of the list fits, nor by an empty
    // one.
    let missing = Err(CallRole::AttendPagedRead);
    assert_eq!(attends(z, vec![other.clone()]), missing);
    assert_eq!(attends(z, vec![]), missing);
    // The module of a v6e gets no kernel of a v5e, and is not written without one either.
    let calls = PinnedCalls::of(Generation::V6e, vec![reads(Element::U16)]);
    let refused = module(&z.arrays(), false, |b| {
        Ok(vec![attend(b, &z.words(), Val(1), OVER, &calls)?.0])
    });
    let refused = format!("{:?}", refused.map(|m| m.text()).expect_err("a refusal"));
    assert!(refused.starts_with("OtherChips"), "{refused}");
    // One that takes the pool as numbers would need a cast of the whole pool.
    assert_eq!(attends(z, vec![other, reads(Element::Bf16)]), missing);
    // The scale of a score is no part of a type: a kernel says its own, and the operator's is one
    // over the length of a head.
    let scaled = |constants: &[(&str, u64, u64)]| {
        let own = constants.iter().map(|(n, a, b)| (n.to_string(), *a, *b));
        let constants = own.collect();
        let call = reads(Element::U16);
        attends(z, vec![PinnedCall { constants, ..call }]).map(|calls| calls.len())
    };
    let missing = Err(CallRole::AttendPagedRead);
    assert_eq!(scaled(&[("score_scale_squared", 2, 12)]), Ok(1));
    assert_eq!(scaled(&[("score_scale_squared", 1, 8)]), missing);
    assert_eq!(scaled(&[("score_scale_squared", 1, 0)]), missing);
    assert_eq!(scaled(&[("epsilon", 1, 6)]), missing);
    assert_eq!(scaled(&[]), missing);

    let both_of = |z: Heads, calls: Vec<PinnedCall>| {
        let calls = PinnedCalls::of(Generation::V5e, calls);
        let m = module(&both(z), true, |b| {
            let (out, pool) = keep_and_attend(b, &z.words(), Val(1), NEW, OVER, &calls)?;
            Ok(vec![pool, out])
        });
        m.map(|m| m.calls).map_err(|why| missing_in(&why))
    };
    // With two key heads the pool's bytes are not in the order of the kernels' library: one of
    // these very types that does not say that it reads ours is not called, and the module is
    // refused.
    let two = heads(Element::Bf16, 4, 2);
    let mut of_two = reads(Element::U16);
    of_two.inputs[1] = ty(Element::U16, &[10, 4, 2, 2, 6]);
    let missing = Err(CallRole::AttendPagedRead);
    assert_eq!(both_of(two, vec![of_two]), missing);
    assert_eq!(
        both_of(z, vec![reads(Element::U16)]),
        Ok(vec![reads(Element::U16)])
    );
}

/// **The kernel that stores and attends takes the place of both**, and only where its types are the
/// step's: else nothing is written and the two stand apart.
#[test]
fn a_kernel_that_stores_too_is_taken_for_both() {
    let z = heads(Element::Bf16, 4, 1);
    let ty = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let stores = |generation, rows: u64, pool: Type| PinnedCall {
        role: CallRole::AttendPaged,
        generation,
        name: "attend_paged".into(),
        ..kernel(
            vec![
                ty(Element::Bf16, &[rows, 4, 6]),
                ty(Element::Bf16, &[rows, 1, 6]),
                ty(Element::Bf16, &[rows, 1, 6]),
                pool.clone(),
                ty(Element::I32, &[6, 3]),
                ty(Element::I32, &[6]),
                ty(Element::I32, &[7]),
            ],
            vec![ty(Element::Bf16, &[rows, 4, 6]), pool],
        )
    };
    let bits = ty(Element::U16, &[10, 4, 1, 2, 6]);
    let v6e = Generation::V6e;
    let of = |z: Heads, calls: Vec<PinnedCall>| {
        let calls = PinnedCalls::of(v6e, calls);
        module(&both(z), true, |b| {
            let (words, new) = (z.words(), [NEW.1, NEW.2, NEW.0]);
            let of = (ROWS as u64, OVER.pool);
            let Some(call) = storing_call(b, &words, of, [6, 3], &calls)? else {
                let (out, pool) = keep_and_attend(b, &words, Val(1), NEW, OVER, &calls)?;
                return Ok(vec![pool, out]);
            };
            let (out, pool) = attend_and_keep(b, call, &words, Val(1), new, OVER)?;
            Ok(vec![pool, out])
        })
    };
    let fits = stores(v6e, ROWS as u64, bits.clone());
    let m = of(z, vec![fits.clone()]).expect("fits");
    assert_eq!(m.calls, [fits]);
    let shown = |m: &Module| String::from_utf8(m.text()).expect("a text is UTF-8");
    let text = shown(&m);
    assert!(!text.contains("stablehlo.scatter"), "{text}");
    assert_eq!(text.matches("callee = @attend_paged").count(), 1);
    // Rows of another step size and a pool as numbers: the two stand apart, as if the list had the
    // kernel that reads alone.
    let more = stores(v6e, ROWS as u64 + 1, bits.clone());
    let cast = stores(v6e, ROWS as u64, ty(Element::Bf16, &[10, 4, 1, 2, 6]));
    let mut read = stores(v6e, ROWS as u64, bits.clone());
    (read.role, read.name) = (CallRole::AttendPagedRead, "reads".into());
    read.inputs.drain(1..3);
    read.outputs.truncate(1);
    let alone = of(z, vec![read.clone()]).expect("fits");
    assert!(shown(&alone).contains("stablehlo.scatter"));
    for call in [&more, &cast] {
        let m = of(z, vec![call.clone(), read.clone()]).expect("fits");
        assert_eq!(m.calls, [read.clone()]);
        assert_eq!(m.text(), alone.text());
    }
    // With two key heads it is not taken either, and without a kernel that reads the module is
    // refused: a list never leads to plain operations.
    let two = heads(Element::Bf16, 4, 2);
    let of_two = stores(v6e, ROWS as u64, bits.clone());
    for (z, call) in [(z, more), (z, cast), (two, of_two)] {
        let why = of(z, vec![call]).expect_err("a refusal");
        assert_eq!(missing_in(&why), CallRole::AttendPagedRead);
    }
    let other = of(z, vec![stores(Generation::V5e, ROWS as u64, bits)]);
    let refused = format!("{:?}", other.map(|m| m.text()).expect_err("a refusal"));
    assert!(refused.starts_with("OtherChips"), "{refused}");
}

#[test]
fn words_and_shapes_that_do_not_fit_are_refused() {
    let z = heads(Element::Bf16, 4, 2);
    let none = crate::calls::plain();
    let refused = |words: &[u64], arrays: &[ProgramArrayWire], why: &str| {
        let m = module(arrays, false, |b| {
            Ok(vec![attend(b, words, Val(1), OVER, &none)?.0])
        });
        assert!(
            matches!(m, Err(EmitError::Shape { at: "attend", why: w }) if w.contains(why)),
            "{why}: {m:?}"
        );
    };
    for (at, word, why) in [
        (0, 2, "one place"),
        (6, 1, "without marks"),
        (1, 3, "do not divide"),
        (2, 0, "do not divide"),
        (4, 2, "a window"),
        (4, 3, "a window"),
        (5, 3, "a window"),
        (2, 4, "other heads"),
        (3, 5, "other heads"),
        (7, 1, "number format"),
    ] {
        let mut words = z.words();
        words[at] = word;
        refused(&words, &z.arrays(), why);
    }
    for (at, shape, why) in [
        (1, vec![12, 12], "the queries"),
        (2, vec![5, 3], "the tables"),
        (3, vec![5], "the tables"),
        (4, vec![6], "the tables"),
        (2, vec![18], "the pages are not"),
    ] {
        let mut arrays = z.arrays();
        arrays[at].shape = shape;
        refused(&z.words(), &arrays, why);
    }
    let mut arrays = z.arrays();
    arrays[3].element = Element::I64;
    refused(&z.words(), &arrays, "no i32");
}
