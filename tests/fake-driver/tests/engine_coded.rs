//! **The values' check over codes of 8 bits with scales, on host memory**
//! (tests/graph_order/engine/coded.rs): a product and a rounding, right ones that pass and show
//! every listed mistake, and wrong ones that are told. No GPU is here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/engine/coded.rs"]
mod coded;
#[path = "graph_order/engine/ranges.rs"]
#[allow(
    dead_code,
    reason = "the sorting of a unit's bytes is tested in engine_ranges.rs"
)]
mod ranges;
#[path = "graph_order/engine/values.rs"]
#[allow(
    dead_code,
    reason = "the check over plain numbers is tested in engine_values.rs"
)]
mod values;

use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg;
use ranges::Span;
use values::{check, Out, Port, Said, Shape, Unit, R};

/// The first address.
const BASE: u64 = 0x1000;

fn range(s: Span) -> std::ops::Range<usize> {
    let from = usize::try_from(s.at - BASE).expect("an address");
    from..from + usize::try_from(s.bytes).expect("a size")
}

/// Rows of `WIDE` codes in groups of 128, a weight of `TALL` such rows in blocks of 128 by 128, and
/// the plain rows that a rounding reads.
const G: usize = 128;
const WIDE: usize = 4 * G;
const TALL: usize = 2 * G;
const FEW: usize = 3;
/// Codes and scales of the rows, the scales group by group as the kernels have them; those of the
/// weight; the results; the plain rows.
const C: usize = 0;
const CS: usize = C + WIDE * FEW;
const M: usize = CS + 4 * WIDE / G * FEW;
const MS: usize = M + WIDE * TALL;
const D: usize = MS + 4 * TALL / G * (WIDE / G);
const P: usize = D + 2 * TALL * FEW;
const LAST: usize = P + 2 * WIDE * FEW;

/// What a kernel over codes does wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    Nothing,
    /// A product takes the scale of the row's next group, of the weight's next block along the
    /// inputs, or along the outputs.
    RowsScale,
    BlockBeside,
    BlockBelow,
    /// It takes a byte of the row for a whole number with a sign.
    Signed,
    /// The last group is not read, or by the rounding not written.
    LastGroup,
    /// The rounding goes toward zero.
    TowardZero,
    /// The rounding gives the code after it for one code, and is right at every other.
    OneCode,
    NoKernel,
}

struct Coded {
    bytes: Vec<u8>,
    fault: Fault,
    /// The unit is the rounding of the plain rows, and else the product.
    rounds: bool,
}

/// The place of the scale of group `g` of row `t`, and of block `b`, `g` of the weight.
fn rows_scale(t: usize, g: usize) -> usize {
    CS + 4 * (g * FEW + t)
}

fn blocks_scale(b: usize, g: usize) -> usize {
    MS + 4 * (b * WIDE / G + g)
}

fn span(at: usize, bytes: usize) -> Span {
    Span {
        gpu: 0,
        at: BASE + at as u64,
        bytes: bytes as u64,
    }
}

impl Coded {
    fn new(fault: Fault, rounds: bool) -> Coded {
        let mut h = Coded {
            bytes: vec![0; LAST],
            fault,
            rounds,
        };
        for i in 0..WIDE * FEW {
            h.bytes[C + i] = u8::try_from(i * 37 % 127).expect("a code");
            let x = ((i * 53 % 191) as f64 - 95.0) / 64.0;
            h.bytes[P + 2 * i..][..2].copy_from_slice(&Elem::Bf16.encode(x));
        }
        for i in 0..WIDE * TALL {
            // The largest code in each block, and mostly large ones, as in a checkpoint.
            let code = if (i / WIDE) % G == i % G {
                126
            } else {
                64 + i * 31 % 62
            };
            h.bytes[M + i] =
                u8::try_from(code).expect("a code") | if i * 7 % 3 == 0 { 0x80 } else { 0 };
        }
        (0..FEW * WIDE / G)
            .for_each(|i| h.put_scale(rows_scale(i % FEW, i / FEW), 0.01 * (1 + i) as f32));
        (0..TALL / G * (WIDE / G))
            .for_each(|i| h.put_scale(MS + 4 * i, 1e-4 * (1 + 3 * i % 8) as f32));
        h
    }

    fn put_scale(&mut self, at: usize, s: f32) {
        self.bytes[at..at + 4].copy_from_slice(&s.to_le_bytes());
    }

    fn scale(&self, at: usize) -> f64 {
        Elem::F32.get(&self.bytes[at..at + 4], 0).expect("a scale")
    }

    fn code(&self, at: usize) -> f64 {
        Elem::E4m3.get(&self.bytes[at..=at], 0).expect("a code")
    }

    fn product(&mut self) {
        let (groups, fault) = (WIDE / G, self.fault);
        for t in 0..FEW {
            for o in 0..TALL {
                let mut sum = 0.0;
                for k in 0..if fault == Fault::LastGroup {
                    WIDE - G
                } else {
                    WIDE
                } {
                    let g = k / G;
                    let next = |on: bool| if on { (g + 1) % groups } else { g };
                    let block = (o / G + usize::from(fault == Fault::BlockBelow)) % (TALL / G);
                    let at = C + t * WIDE + k;
                    let x = if fault == Fault::Signed {
                        f64::from(self.bytes[at] as i8)
                    } else {
                        self.code(at)
                    };
                    sum += x
                        * self.scale(rows_scale(t, next(fault == Fault::RowsScale)))
                        * self.code(M + o * WIDE + k)
                        * self.scale(blocks_scale(block, next(fault == Fault::BlockBeside)));
                }
                self.bytes[D + 2 * (t * TALL + o)..][..2].copy_from_slice(&Elem::Bf16.encode(sum));
            }
        }
    }

    fn rounding(&mut self) {
        for (t, g) in (0..FEW).flat_map(|t| (0..WIDE / G).map(move |g| (t, g))) {
            if self.fault == Fault::LastGroup && g + 1 == WIDE / G {
                continue;
            }
            let from = t * WIDE + g * G;
            let x = Elem::Bf16.values(&self.bytes[P + 2 * from..][..2 * G]);
            let s = Elem::F32.round(x.iter().fold(1e-10f64, |m, x| m.max(x.abs())) / 448.0);
            for (j, x) in x.iter().enumerate() {
                let y = x / s;
                let mut code = Elem::E4m3.encode(y);
                if self.fault == Fault::TowardZero && Elem::E4m3.values(&code)[0].abs() > y.abs() {
                    code[0] -= 1;
                }
                if self.fault == Fault::OneCode && code[0] == 0x35 {
                    code[0] += 1;
                }
                self.bytes[C + from + j] = code[0];
            }
            self.bytes[rows_scale(t, g)..][..4].copy_from_slice(&Elem::F32.encode(s));
        }
    }
}

impl Unit for Coded {
    fn shape(&self) -> R<Shape> {
        let runs = |at: usize, rows: usize| (0..rows * WIDE / G).map(move |i| span(at + i * G, G));
        let rows = |t: usize| {
            runs(C + t * WIDE, 1)
                .chain((0..WIDE / G).map(move |g| span(rows_scale(t, g), 4)))
                .collect::<Vec<_>>()
        };
        let rows: Vec<Vec<Span>> = (0..FEW).map(rows).collect();
        let port = |elem, shared, places| Port {
            elem,
            shared,
            still: false,
            places: values::places::own(places),
            largest: None,
        };
        let step = |id: &str, words, args| {
            vec![UnitStep {
                id: id.into(),
                words,
                args,
            }]
        };
        if self.rounds {
            let plain = (0..FEW)
                .map(|t| vec![span(P + 2 * t * WIDE, 2 * WIDE)])
                .collect();
            return Ok(Shape {
                steps: step(
                    "coral/quant-fp8-e4m3",
                    vec![1, WIDE as u64, G as u64, 0],
                    vec![OpArg::Input(0)],
                ),
                ports: vec![port(Elem::Bf16, false, plain)],
                outputs: vec![Out {
                    of: OpArg::Body(0),
                    elem: Elem::Scaled,
                    places: rows,
                }],
                items: FEW,
                requests: vec![],
                carried: None,
                absent: vec![],
                target: String::new(),
            });
        }
        // 128 rows of the weight share each scale.
        let scales =
            (0..TALL * WIDE / G).map(|i| span(blocks_scale(i / (WIDE / G) / G, i % (WIDE / G)), 4));
        let weight = runs(M, TALL).chain(scales).collect();
        let results = (0..FEW)
            .map(|t| vec![span(D + 2 * t * TALL, 2 * TALL)])
            .collect();
        let args = vec![OpArg::Input(0), OpArg::Input(1)];
        Ok(Shape {
            steps: step("coral/matmul", vec![1, TALL as u64, WIDE as u64, 0], args),
            ports: vec![
                port(Elem::Scaled, false, rows),
                port(Elem::Scaled, true, vec![weight]),
            ],
            outputs: vec![Out {
                of: OpArg::Body(0),
                elem: Elem::Bf16,
                places: results,
            }],
            items: FEW,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        })
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        match (self.fault, self.rounds) {
            (Fault::NoKernel, _) => {}
            (_, true) => self.rounding(),
            (_, false) => self.product(),
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        self.fault != Fault::NoKernel
    }
}

fn of_codes(fault: Fault, rounds: bool) -> Said {
    let mut h = Coded::new(fault, rounds);
    let before = h.bytes.clone();
    let said = check(&mut h).expect("asked");
    println!("{fault:?}, rounds {rounds}: {said:#?}");
    assert!(h.bytes == before, "{fault:?}: codes and scales go back");
    said
}

/// **A right kernel over codes with scales passes, every listed mistake of it shows, and so where
/// no kernel runs**: the product, and the rounding whose output is codes.
#[test]
fn right_kernels_over_codes_pass_and_show_every_mistake() {
    for (fault, rounds) in [Fault::Nothing, Fault::NoKernel]
        .into_iter()
        .flat_map(|f| [(f, false), (f, true)])
    {
        let said = of_codes(fault, rounds);
        assert!(
            said.faults.is_empty() && said.missed.is_empty() && said.compared > 0,
            "{fault:?} {rounds}: {said:?}"
        );
        let of = if rounds {
            "coral/quant-fp8-e4m3 rounded-toward-zero: by"
        } else {
            "weights-scale-of-the-block-below: by"
        };
        assert!(
            said.caught.iter().any(|x| x.contains(of)),
            "{:?}",
            said.caught
        );
    }
}

/// **A rounding makes numbers, it does not move them**: so the check does not ask it about patterns
/// of bits that no row brings, as it asks a move. Its rows for each code and for what lies between
/// two codes tell a rounding that is wrong at a single code.
#[test]
fn a_rounding_is_not_asked_as_a_move() {
    let right = of_codes(Fault::Nothing, true);
    assert!(
        !right.open.iter().any(|x| x.starts_with("every-pattern")),
        "{:?}",
        right.open
    );
    let wrong = of_codes(Fault::OneCode, true);
    assert!(
        wrong.faults.iter().any(|f| f.starts_with("every-code")),
        "{:?}",
        wrong.faults
    );
}

/// **Codes of zeros are no weight either, though their scales are 1**, as a made-up checkpoint has
/// them for a run without a kernel: others stand in their place while the unit is asked, so that a
/// mistake shows, and zeros and scales go back.
#[test]
fn codes_of_zeros_with_scales_of_one_are_replaced() {
    let mut h = Coded::new(Fault::NoKernel, false);
    h.bytes[M..MS].fill(0);
    (0..TALL / G * (WIDE / G)).for_each(|i| h.put_scale(MS + 4 * i, 1.0));
    let before = h.bytes.clone();
    let said = check(&mut h).expect("asked");
    assert!(
        said.faults.is_empty() && said.missed.is_empty() && said.compared > 0,
        "{said:?}"
    );
    assert!(h.bytes == before, "zeros and scales go back");
}

/// **A wrong kernel over codes is told**, by a row that is there for its fault.
#[test]
fn a_wrong_kernel_over_codes_is_told() {
    for (fault, rounds, row) in [
        (Fault::RowsScale, false, "every-code"),
        (Fault::BlockBeside, false, "first-group-alone"),
        (Fault::BlockBelow, false, "the-second-group-alone"),
        (Fault::Signed, false, "every-code"),
        (Fault::LastGroup, false, "last-group-alone"),
        (Fault::LastGroup, true, "every-code"),
        (Fault::TowardZero, true, "between-codes"),
    ] {
        let said = of_codes(fault, rounds);
        assert!(
            said.faults.iter().any(|f| f.starts_with(row)),
            "{fault:?} {rounds}: {:?}",
            said.faults
        );
    }
}

/// Qwen3.6's folded experts over codes, at the oracle's small sizes: five routed experts and the
/// shared one as one matrix more, 256 numbers a row and inside. The oracle stands in the kernel's
/// place.
struct Experts {
    bytes: Vec<u8>,
    shape: Shape,
}

impl Experts {
    fn new() -> Experts {
        Experts::of(5, 3, false)
    }

    /// Of `e` routed experts, of which a row takes `k`; with `zeros` the weights are codes of 0
    /// with scales of 1, and a gate of zeros, as a made-up checkpoint has them.
    fn of(e: usize, k: usize, zeros: bool) -> Experts {
        use OpArg::{Body as B, Input as I};
        const EIGHT: usize = 8;
        let (h, i) = (2 * G, 2 * G);
        let (both, down) = (2 * i * h, h * i);
        let one = |id: &str, words: &[usize], args: &[OpArg]| UnitStep {
            id: id.into(),
            words: words.iter().map(|w| *w as u64).collect(),
            args: args.to_vec(),
        };
        let rounded =
            |places, width, of| one("coral/quant-fp8-e4m3", &[places, width, G, 0], &[of]);
        let slice = |words: [usize; 4], of| one("coral/slice", &words, &[of]);
        let many = |inner, out, each| [e, k, inner, out, each, 0, e, 1, 0];
        let steps = vec![
            rounded(1, h, I(0)),
            slice([1, (e + 1) * both, 0, e * both], I(3)),
            slice([e, both, 0, i * h], B(1)),
            slice([e, both, i * h, i * h], B(1)),
            one("coral/expert-product", &many(h, i, 0), &[B(0), I(1), B(2)]),
            one("coral/expert-product", &many(h, i, 0), &[B(0), I(1), B(3)]),
            one("coral/gated-silu", &[k * i, 0], &[B(4), B(5)]),
            rounded(k, i, B(6)),
            slice([1, (e + 1) * down, 0, e * down], I(4)),
            one("coral/expert-product", &many(i, h, 1), &[B(7), I(1), B(8)]),
            one("coral/expert-sum", &[k, h, 0], &[I(2), B(9)]),
            rounded(1, h, I(6)),
            slice([1, (e + 1) * both, e * both, both], I(3)),
            slice([1, both, 0, i * h], B(12)),
            slice([1, both, i * h, i * h], B(12)),
            one("coral/matmul", &[1, i, h, 0], &[B(11), B(13)]),
            one("coral/matmul", &[1, i, h, 0], &[B(11), B(14)]),
            one("coral/gated-silu", &[i, 0], &[B(15), B(16)]),
            rounded(1, i, B(17)),
            slice([1, (e + 1) * down, e * down, down], I(4)),
            one("coral/matmul", &[1, h, i, 0], &[B(18), B(19)]),
            one("coral/matmul", &[1, 1, h, 1], &[I(0), I(5)]),
            one("coral/gated-sigmoid", &[1, h, 0], &[B(21), B(20)]),
            one("coral/add", &[h, 2, 0], &[B(10), B(22)]),
        ];
        let mut bytes: Vec<u8> = vec![];
        let mut put = |of: Vec<u8>| {
            let at = span(bytes.len(), of.len());
            bytes.extend(of);
            at
        };
        let mut plain = |elem: Elem, n: usize, of: &dyn Fn(usize) -> f64| {
            put((0..n).flat_map(|i| elem.encode(of(i))).collect())
        };
        let small = |i: usize| ((i * 53 % 97) as f64 - 48.0) / 128.0;
        let rows: Vec<Vec<Span>> = (0..EIGHT)
            .map(|t| vec![plain(Elem::Bf16, h, &|i| small(i + 7 * t))])
            .collect();
        let ids = (0..EIGHT)
            .map(|t| vec![plain(Elem::I32, k, &|i| ((i + t) % e) as f64)])
            .collect();
        let weights = (0..EIGHT)
            .map(|_| vec![plain(Elem::F32, k, &|i| 0.5 / (1 + i) as f64)])
            .collect();
        let gate = vec![plain(Elem::Bf16, h, &|i| {
            if zeros {
                0.0
            } else {
                small(i)
            }
        })];
        let results = (0..EIGHT)
            .map(|_| vec![plain(Elem::Bf16, h, &|_| 0.0)])
            .collect();
        // A matrix of `tall` rows of `wide` codes, mostly large ones as in a checkpoint, and the
        // largest in each block; a scale for 128 rows by 128 columns.
        let mut matrix = |tall: usize, wide: usize| {
            let code = |i: usize| {
                if zeros {
                    return 0;
                }
                let large = if (i / wide) % G == i % wide % G {
                    126
                } else {
                    64 + (i.wrapping_mul(0x9E37_79B9) >> 7) % 62
                };
                u8::try_from(large).expect("a code")
                    | if (i.wrapping_mul(0x85EB_CA6B) >> 9).is_multiple_of(2) {
                        0
                    } else {
                        0x80
                    }
            };
            let groups = wide / G;
            let codes = put((0..tall * wide).map(code).collect());
            let scales = put((0..tall / G * groups)
                .flat_map(|b| {
                    (if zeros {
                        1.0
                    } else {
                        1e-3 * (1 + 3 * b % 7) as f32
                    })
                    .to_le_bytes()
                })
                .collect());
            let part = |of: Span, at: usize, bytes: usize| Span {
                at: of.at + at as u64,
                bytes: bytes as u64,
                ..of
            };
            let runs = 0..tall * groups;
            let scale = |n: usize| part(scales, 4 * (n / groups / G * groups + n % groups), 4);
            coded::place(
                runs.clone().map(|n| part(codes, n * G, G)).collect(),
                runs.map(scale).collect(),
            )
            .expect("a place")
        };
        let (gate_up, down) = (matrix((e + 1) * 2 * i, h), matrix((e + 1) * h, i));
        let port = |elem, shared, places| Port {
            elem,
            shared,
            still: false,
            places: values::places::own(places),
            largest: None,
        };
        let ports = vec![
            port(Elem::Bf16, false, rows.clone()),
            port(Elem::I32, false, ids),
            port(Elem::F32, false, weights),
            port(Elem::Scaled, true, vec![gate_up]),
            port(Elem::Scaled, true, vec![down]),
            port(Elem::Bf16, true, vec![gate]),
            port(Elem::Bf16, false, rows),
        ];
        let outputs = vec![Out {
            of: B(23),
            elem: Elem::Bf16,
            places: results,
        }];
        Experts {
            bytes,
            shape: Shape {
                steps,
                ports,
                outputs,
                items: EIGHT,
                requests: vec![],
                carried: None,
                absent: vec![],
                target: String::new(),
            },
        }
    }
}

impl Unit for Experts {
    fn shape(&self) -> R<Shape> {
        Ok(self.shape.clone())
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of.iter().map(|s| self.bytes[range(*s)].to_vec()).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[range(at)].copy_from_slice(bytes);
        Ok(())
    }

    fn run(&mut self) -> R<()> {
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        false
    }
}

/// **The experts over codes show every listed mistake through this check**, those too that one
/// number alone shows: whether a rounding is made at all, and by which scale. For these a set
/// writes a part of the experts' matrices, which goes back.
#[test]
fn the_experts_over_codes_show_every_mistake() {
    let mut unit = Experts::new();
    let before = unit.bytes.clone();
    let said = check(&mut unit).expect("asked");
    println!("{said:#?}");
    assert!(unit.bytes == before, "codes and scales go back");
    assert!(
        said.faults.is_empty() && said.missed.is_empty(),
        "{:?} {:?}",
        said.faults,
        said.missed
    );
    assert_eq!(
        said.caught
            .iter()
            .filter(|x| x.contains("not-rounded-at-all"))
            .count(),
        4,
        "one a rounding: {:?}",
        said.caught
    );
    assert!(
        !said
            .open
            .iter()
            .chain(&said.left_out)
            .any(|x| x.contains("one-number")),
        "{:?}",
        said.open
    );
    // Eight steps take a part of a weight. The rows of the experts are made for the whole unit, and
    // each of these steps' mistakes is refused in one of them.
    let slices = unit
        .shape
        .steps
        .iter()
        .filter(|s| s.id == "coral/slice")
        .count();
    let shown = |x: &&String| x.starts_with("coral/slice one-column-off at step ");
    assert_eq!(
        (slices, said.caught.iter().filter(shown).count()),
        (8, 8),
        "{:?}",
        said.caught
    );
    assert!(
        !said.open.iter().any(|x| x.contains("coral/slice")),
        "{:?}",
        said.open
    );
}

/// The product of [`Coded`] with the lower half of its weight alone, which a step before it takes
/// out.
struct Lower(Coded);

impl Unit for Lower {
    fn shape(&self) -> R<Shape> {
        let mut shape = self.0.shape()?;
        let half = TALL / 2;
        let step = |id: &str, words: [usize; 4], args: [OpArg; 1]| UnitStep {
            id: id.into(),
            words: words.iter().map(|w| *w as u64).collect(),
            args: args.to_vec(),
        };
        let mut product = step("coral/matmul", [1, half, WIDE, 0], [OpArg::Input(0)]);
        product.args.push(OpArg::Body(0));
        shape.steps = vec![
            step(
                "coral/slice",
                [1, TALL * WIDE, half * WIDE, half * WIDE],
                [OpArg::Input(1)],
            ),
            product,
        ];
        shape.outputs[0].of = OpArg::Body(1);
        shape.outputs[0].places = (0..FEW)
            .map(|t| vec![span(D + 2 * (t * TALL + half), 2 * half)])
            .collect();
        Ok(shape)
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        self.0.get(of)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.0.put(at, bytes)
    }

    fn run(&mut self) -> R<()> {
        self.0.run()
    }

    fn kernels_run(&self) -> bool {
        self.0.kernels_run()
    }
}

/// **A part of a weight is told with the rows of the step after it**, which refused each of its
/// mistakes, and leaves nothing open; a kernel that takes the other part is told.
#[test]
fn a_part_of_a_weight_is_shown_by_the_product_after_it() {
    let said = check(&mut Lower(Coded::new(Fault::Nothing, false))).expect("asked");
    println!("{said:#?}");
    assert!(
        said.faults.is_empty() && said.missed.is_empty(),
        "{:?} {:?}",
        said.faults,
        said.missed
    );
    let told = |x: &&String| {
        x.starts_with("a weight's part, shown by the steps behind 0 coral/slice: ")
            && x.contains("one-column-off by ")
    };
    assert_eq!(
        said.caught.iter().filter(told).count(),
        1,
        "{:?}",
        said.caught
    );
    assert!(
        !said.open.iter().any(|x| x.contains("coral/slice")),
        "{:?}",
        said.open
    );
    // The block below the lower half is the upper one.
    let wrong = check(&mut Lower(Coded::new(Fault::BlockBelow, false))).expect("asked");
    assert!(!wrong.faults.is_empty(), "{:?}", wrong.caught);
}

/// **A part of a weight stays an open question** where one of the step's mistakes was refused by
/// nothing, or only by the step's own numbers, and where the step has none.
#[test]
fn a_part_of_a_weight_that_nothing_shows_stays_open() {
    let line =
        "1 coral/slice: a slice of a weight: every step takes the same, and no row can set it"
            .to_string();
    let steps = Experts::new().shape.steps;
    let of = |by: [Option<&str>; 2]| {
        let own = coral_oracle::fused::mistakes(&steps, 8).expect("the mistakes");
        let mut own: Vec<_> = own.into_iter().filter(|m| m.0 == 1).collect();
        assert!(!own.is_empty(), "a slice has listed mistakes");
        own.push(own[0]);
        let last = own.len() - 1;
        let by = |n: usize| by[usize::from(n == last)].map(str::to_string);
        let all: Vec<_> = own
            .into_iter()
            .enumerate()
            .map(|(n, (j, m))| (j, m, by(n)))
            .collect();
        let mut said = Said::default();
        values::of_weights(&mut said, vec![line.clone()], &all);
        said
    };
    let right = of([
        Some("4 coral/expert-product plain"),
        Some("5 coral/expert-product plain"),
    ]);
    assert!(
        right.open.is_empty() && right.caught.len() == 1,
        "{right:?}"
    );
    for by in [
        [Some("plain"), None],
        [None, None],
        [Some("plain"), Some("the step's own")],
    ] {
        let said = of(by);
        assert!(
            said.caught.is_empty() && said.open == [format!("the row {line}")],
            "{by:?}: {said:?}"
        );
    }
    let mut none = Said::default();
    values::of_weights(&mut none, vec![line.clone()], &[]);
    assert_eq!(none.open, [format!("the row {line}")]);
}

/// **A mistake that reads the next row shows in a step of 8 rows too, for rows that take 8
/// experts**, as FP8's do: the two rows that show it beside each other are the 16th and the 17th,
/// so they fall into two launches. The weights are the made ones, as in a dry walk.
#[test]
fn two_rows_that_show_a_mistake_come_into_one_launch() {
    let said = check(&mut Experts::of(9, 8, true)).expect("asked");
    assert!(
        said.faults.is_empty() && said.missed.is_empty(),
        "{:?} {:?}",
        said.faults,
        said.missed
    );
    assert!(
        said.caught.iter().any(|x| x.contains("next-rows-gate")),
        "{:?}",
        said.caught
    );
}

/// **Numbers that a block can hold come back as they were written**, and others as the nearest
/// codes; the rows of a block share one scale.
#[test]
fn numbers_go_into_codes_and_back() {
    let of = coded::place(
        vec![span(0, 4), span(4, 4), span(8, 4)],
        vec![span(16, 4), span(16, 4), span(20, 4)],
    )
    .expect("a place");
    assert_eq!((coded::count(&of), coded::group(&of)), (12, Some(8)));
    // Two rows of two groups in blocks of two rows: the second row has the same scales again.
    let block = coded::place(
        (0..4).map(|k| span(4 * k, 4)).collect(),
        [16, 20, 16, 20].map(|at| span(at, 4)).into(),
    );
    assert_eq!(coded::group(&block.expect("a place")), Some(4));
    let x = [
        448.0, -1.0, 0.5, 0.0, 3.5, 416.0, -0.25, 7.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let bytes = coded::written(&of, &x).expect("written");
    assert_eq!((bytes.len(), coded::read(&of, &bytes)), (24, x.to_vec()));
    let near = coded::read(
        &of,
        &coded::written(&of, &x.map(|x| x * 1.03)).expect("written"),
    );
    assert!(
        near.iter()
            .zip(&x)
            .all(|(a, x)| (a - x * 1.03).abs() <= 0.07 * x.abs()),
        "{near:?}"
    );
    for (from, to) in [(0, 12), (3, 9), (4, 8), (11, 12), (5, 5)] {
        assert_eq!(
            coded::part(&of, &bytes, &(from..to)),
            Ok(x[from..to].to_vec()),
            "{from} to {to}"
        );
    }
    assert!(coded::part(&of, &bytes, &(8..13)).is_err());
    assert!(
        coded::written(&of, &x[1..]).is_err() && coded::place(vec![span(0, 4)], vec![]).is_err()
    );
    let mixed = coded::place(vec![span(0, 4), span(4, 2)], vec![span(16, 4), span(20, 4)]);
    assert!(mixed.is_err_and(|why| why.contains("more than one length")));
}

/// **What was rounded with a power of two as the scale comes back as it was**, though its largest
/// number has not the largest code: that one over 448 would be another scale, and no number of the
/// block would be the same. A block that no power of two holds keeps the scale of its largest
/// number.
#[test]
fn numbers_rounded_by_a_power_of_two_stand_as_they_are() {
    let of =
        coded::place(vec![span(0, 4), span(4, 4)], vec![span(8, 4), span(12, 4)]).expect("a place");
    let small = 2f64.powi(-33);
    let x = [
        512.0,
        -6.0,
        1.25,
        0.0,
        3.0 * small,
        -0.5 * small,
        small / 512.0,
        0.0,
    ];
    let bytes = coded::written(&of, &x).expect("written");
    assert_eq!(coded::read(&of, &bytes), x);
    let scales = Elem::F32.values(&bytes[8..]);
    assert_eq!(scales[0], 2.0);
    // 300 over 448 is no power of two, and 17 is no code beside it.
    let x = [300.0, 17.0, -1.0, 0.0, 448.0, 1.0, 0.0, 0.0];
    let bytes = coded::written(&of, &x).expect("written");
    assert_eq!(
        Elem::F32.values(&bytes[8..]),
        [Elem::F32.round(300.0 / 448.0), 1.0]
    );
}

/// **A part of a port of codes is its whole blocks with their scales**: it goes in and the rest
/// stays; a part of a block, whose scale the others have too, is refused.
#[test]
fn a_part_of_the_codes_goes_with_its_scales() {
    let of = coded::place(
        vec![span(0, 4), span(4, 4), span(8, 4)],
        vec![span(16, 4), span(16, 4), span(20, 4)],
    )
    .expect("a place");
    let x: Vec<f64> = (0..12)
        .map(|i| if i % 4 == 0 { 448.0 } else { f64::from(i) })
        .collect();
    let first = coded::written(&of, &x).expect("written");
    for (from, n) in [(0, 8), (8, 4), (0, 12)] {
        let at = coded::some(&of, from, n).expect("whole blocks");
        assert_eq!((coded::count(&at), at.len()), (n, 2 * n / 4), "from {from}");
        // Four times as large, so the scale is another one.
        let new: Vec<f64> = x[from..from + n].iter().map(|x| 4.0 * x).collect();
        let bytes = coded::written(&at, &new).expect("written");
        let mut all = first.clone();
        coded::lay(&mut all, &of, from, &bytes).expect("laid");
        let mut want = x.clone();
        want[from..from + n].copy_from_slice(&new);
        assert_eq!(coded::read(&of, &all), want, "from {from}");
        assert!(coded::lay(&mut all, &of, from, &bytes[1..]).is_err());
    }
    for (from, n, why) in [
        (4, 4, "share a scale"),
        (0, 4, "share a scale"),
        (2, 4, "whole runs"),
        (8, 8, "whole runs"),
    ] {
        let said = coded::some(&of, from, n).expect_err("no whole blocks");
        assert!(said.contains(why), "{from}, {n}: {said}");
        let mut all = first.clone();
        let said = coded::lay(&mut all, &of, from, &vec![0; n + 4 * (n / 4)])
            .expect_err("no whole blocks");
        assert!(said.contains(why) && all == first, "{from}, {n}: {said}");
    }
}
