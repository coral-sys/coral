//! A picture's encoder that the plan itself cuts by its patches over eight chips: the first chip's
//! patches are given to all, each chip takes its own run of them, and asks with its own rows over
//! the keys and the values of all.
use super::by_hand::Hand;
use super::ranks::{case_given, small};
use super::together::{each, refused_with_bytes, with_bytes, BYTES};
use crate::checked::unit::Unchecked;
use crate::emit::together::tests::one_head;
use crate::ir::Element::{Bf16, U16, U8};
use crate::ir::{Module, Operation};
use crate::cases::write_text;
use crate::tests::near::{is_seen, limit, numbers_of, NearNumber, BF16};
use coral_plan_schema::data::OperandWire;

const CHIPS: usize = 8;

/// The sizes of an encoder of one layer.
#[derive(Clone, Copy)]
struct Sizes {
    /// Patches a side, numbers a side of a patch.
    grid: usize,
    patch: usize,
    heads: usize,
    dim: usize,
    /// Whether the rows are normed before the attention.
    norm: bool,
}

/// Three channels.
const CHANNELS: usize = 3;

const SMALL: Sizes = Sizes {
    grid: 4,
    patch: 2,
    heads: 2,
    dim: 2,
    norm: false,
};

impl Sizes {
    fn places(self) -> usize {
        self.grid * self.grid
    }

    fn of_a_patch(self) -> usize {
        CHANNELS * self.patch * self.patch
    }

    fn pixels(self) -> usize {
        self.places() * self.of_a_patch()
    }

    fn width(self) -> usize {
        self.heads * self.dim
    }

    /// The patches of a chip.
    fn own(self) -> usize {
        self.places() / CHIPS
    }

    /// The unit: the bytes as numbers, cut into patches; for each chip its run of them, its
    /// product, bias and positions; the rows of all chips gathered; for each chip the queries that
    /// it has, the rows of all as keys and their product with a weight as values.
    fn unit(self) -> Hand {
        let n = |x: usize| x as u64;
        let i = |x: usize| x as i64;
        let (width, places, own) = (self.width(), self.places(), self.own());
        let (of_a_patch, pixels) = (self.of_a_patch(), self.pixels());
        let mut h = Hand::new(1, 0);
        let picture = h.array(U8, &[1, n(pixels)]);
        let weights = each(&mut h, Bf16, &[width, of_a_patch]);
        let biases = each(&mut h, Bf16, &[width]);
        let positions = each(&mut h, Bf16, &[own, width]);
        let turns = each(&mut h, Bf16, &[width, width]);
        let out = each(&mut h, Bf16, &[1, own * width]);
        let live = h.contract.items.linear.clone();
        let mut port = Hand::rows_view(picture, U8, live, (i(pixels), 0, i(pixels)));
        port.codec = BYTES;
        let bytes = h.port(port);
        let words = [n(pixels), 2, 255, 255, 0];
        let scaled = h.node("coral/affine", &words, &[bytes], i(pixels));
        let words = [
            1,
            n(CHANNELS),
            n(self.grid),
            n(self.patch * self.grid * self.patch),
        ];
        let apart = h.node("coral/swap-axes", &words, &[scaled], i(pixels));
        let words = [
            n(self.grid),
            n(CHANNELS * self.patch),
            n(self.grid),
            n(self.patch),
        ];
        let patches = h.node("coral/swap-axes", &words, &[apart], i(pixels));
        let mut rows = vec![];
        for chip in 0..CHIPS {
            let run = pixels / CHIPS;
            let words = [1, n(pixels), n(chip * run), n(run)];
            let mine = h.node(
                "coral/slice",
                &words,
                std::slice::from_ref(&patches),
                i(run),
            );
            let w = h.shared(weights[chip], Bf16, 0, i(width * of_a_patch));
            let words = [n(own), n(width), n(of_a_patch), 0];
            let made = h.node("coral/matmul", &words, &[mine, w], i(own * width));
            let bias = h.shared(biases[chip], Bf16, 0, i(width));
            let words = [n(width), 0, n(width), n(own)];
            let bias = h.node("coral/repeat-slice", &words, &[bias], i(own * width));
            let words = [n(own * width), 2, 0];
            let biased = h.node("coral/add", &words, &[made, bias.clone()], i(own * width));
            let at = h.shared(positions[chip], Bf16, 0, i(own * width));
            let mut made = h.node("coral/add", &words, &[biased, at], i(own * width));
            if self.norm {
                let w = h.shared(biases[chip], Bf16, 0, i(width));
                let words = [n(own), n(width), 1, 1_000_000, 0];
                let args = [made, w.clone(), w];
                made = h.node("coral/layer-norm", &words, &args, i(own * width));
            }
            rows.push(made);
        }
        let mut words = vec![1];
        words.extend([n(own * width); CHIPS]);
        let all = h.node("coral/concat", &words, &rows, i(places * width));
        for chip in 0..CHIPS {
            // Each chip computes the values of all patches with its own weight.
            let w = h.shared(turns[chip], Bf16, 0, i(width * width));
            let words = [n(places), n(width), n(width), 0];
            let turned = h.node("coral/matmul", &words, &[all.clone(), w], i(places * width));
            let words = [
                n(own),
                n(places),
                n(self.heads),
                n(self.heads),
                n(self.dim),
                0,
            ];
            let args = [rows[chip].clone(), all.clone(), turned];
            let made = h.node("coral/attention-rows", &words, &args, i(own * width));
            h.store(out[chip], Bf16, i(own * width), made);
        }
        h
    }

    /// The number of the picture that stands at number `at` of the patch `place`.
    fn pixel(self, place: usize, at: usize) -> usize {
        let p = self.patch;
        let (channel, y, x) = (at / (p * p), at / p % p, at % p);
        let side = self.grid * p;
        let (row, column) = (place / self.grid, place % self.grid);
        (channel * side + row * p + y) * side + column * p + x
    }
}

/// The numbers that a small encoder is given: the picture, the weight, the bias, the positions of
/// all patches, the weight of the values.
struct Given {
    bytes: Vec<f64>,
    w: Vec<f64>,
    c: Vec<f64>,
    p: Vec<f64>,
    v: Vec<f64>,
}

impl Given {
    /// All so that each value before the attention is a number that bf16 has: a byte is 0 or 255,
    /// which are -1 and 1, and the others are eighths.
    fn small(seed: usize) -> Self {
        let s = SMALL;
        let part = |n, most, seed, of: f64| -> Vec<f64> {
            small(n, most, seed).iter().map(|x| x / of).collect()
        };
        let byte = |i: usize| {
            if (i * i + i / 5 + seed).is_multiple_of(3) {
                255.0
            } else {
                0.0
            }
        };
        Given {
            bytes: (0..s.pixels()).map(byte).collect(),
            w: part(s.width() * s.of_a_patch(), 2, 1, 8.0),
            c: part(s.width(), 3, 2, 4.0),
            p: part(s.places() * s.width(), 5, 3, 4.0),
            v: part(s.width() * s.width(), 1, 4, 1.0),
        }
    }

    /// The rows of all patches before the attention.
    fn rows(&self) -> Vec<f64> {
        let s = SMALL;
        let mut out = vec![];
        for place in 0..s.places() {
            for i in 0..s.width() {
                let of = |at: usize| {
                    let x = (2.0 * self.bytes[s.pixel(place, at)] - 255.0) / 255.0;
                    x * self.w[i * s.of_a_patch() + at]
                };
                let made: f64 = (0..s.of_a_patch()).map(of).sum();
                out.push(made + self.c[i] + self.p[place * s.width() + i]);
            }
        }
        out
    }

    /// The values of all patches.
    fn values(&self) -> Vec<f64> {
        let (rows, width) = (self.rows(), SMALL.width());
        let one = |x: &[f64], w: &[f64]| x.iter().zip(w).map(|(x, w)| x * w).sum();
        let of = |x: &[f64]| -> Vec<f64> { self.v.chunks(width).map(|w| one(x, w)).collect() };
        rows.chunks(width).flat_map(of).collect()
    }
}

/// What place `ask(p)` gets as place `p` from the keys `k` and the values `v` of the places that
/// `p` sees.
fn attended(
    [q, k, v]: [&[f64]; 3],
    ask: impl Fn(usize) -> usize,
    sees: impl Fn(usize) -> std::ops::Range<usize>,
) -> Vec<NearNumber> {
    let (heads, dim) = (SMALL.heads, SMALL.dim);
    let mut out = vec![];
    for (p, h) in (0..SMALL.places() * heads).map(|i| (i / heads, i % heads)) {
        let of = |x: &'_ [f64], p: usize| x[(p * heads + h) * dim..][..dim].to_vec();
        let seen: Vec<[Vec<f64>; 2]> = sees(p).map(|t| [of(k, t), of(v, t)]).collect();
        let seen: Vec<[&[f64]; 2]> = seen.iter().map(|[k, v]| [&k[..], &v[..]]).collect();
        out.extend(one_head(&of(q, ask(p)), &seen, BF16));
    }
    out
}

#[test]
fn each_chip_asks_with_its_own_patches_over_those_of_all() {
    let s = SMALL;
    let module = with_bytes(&s.unit()).expect("one text");
    let (own, places) = (s.own(), s.places());
    // The other chips are given another picture: all go on with the first one's.
    let (given, others) = (Given::small(0), Given::small(1));
    let (x, v) = (given.rows(), given.values());
    let all = |_: usize| 0..places;
    let same = |p: usize| p;
    let wanted = attended([&x, &x, &v], same, all);
    let (y, z) = (others.rows(), others.values());
    let faults = [
        (
            "the next chip's queries",
            attended([&x, &x, &v], |p| (p + own) % places, all),
        ),
        ("the keys for the values", attended([&x, &x, &x], same, all)),
        ("the values for the keys", attended([&x, &v, &v], same, all)),
        (
            "a chip's own places alone",
            attended([&x, &x, &v], same, |p| p / own * own..(p / own + 1) * own),
        ),
        ("another chip's picture", attended([&y, &y, &z], same, all)),
        ("its own picture asks", attended([&y, &x, &v], same, all)),
    ];
    for (name, fault) in &faults {
        is_seen(name, &wanted, fault);
    }
    let run = |of: &[f64], chip: usize| {
        let long = of.len() / CHIPS;
        of[chip * long..][..long].to_vec()
    };
    let mut numbers = vec![given.bytes.clone()];
    numbers.extend(vec![given.w.clone(); CHIPS]);
    numbers.extend(vec![given.c.clone(); CHIPS]);
    numbers.extend((0..CHIPS).map(|chip| run(&given.p, chip)));
    numbers.extend(vec![given.v.clone(); CHIPS]);
    numbers.extend((0..CHIPS).map(|chip| run(&numbers_of(&wanted), chip)));
    let has = |chip: u64, buffer: usize| match (chip, buffer) {
        (1.., 0) => others.bytes.clone(),
        _ => numbers[buffer].clone(),
    };
    case_given("unit-cut-picture", &module, &has, &numbers, limit(&wanted));
}

/// How many exchanges between the chips a text has, and the longest last dimension of one.
fn exchanges(module: &Module) -> (usize, usize, u64) {
    let of = |is: fn(&Operation) -> bool| module.steps.iter().filter(move |s| is(&s.op));
    let sums = of(|op| matches!(op, Operation::AllReduce { .. }));
    let lists = of(|op| matches!(op, Operation::AllGather(_)));
    let last = sums.clone().chain(lists.clone());
    let last = last.flat_map(|s| &s.results);
    let last = last.filter_map(|t| t.shape.last().copied()).max();
    (sums.count(), lists.count(), last.unwrap_or(0))
}

/// The real sizes, with a norm: a chip's 512 patches are not cut once more, the patches go to all
/// once and the rows are gathered once, and both go as tables.
#[test]
fn the_encoders_own_sizes_are_cut_once() {
    let sizes = Sizes {
        grid: 64,
        patch: 14,
        heads: 16,
        dim: 72,
        norm: true,
    };
    let module = with_bytes(&sizes.unit()).expect("one text");
    let (sums, lists, longest) = exchanges(&module);
    assert_eq!((sums, lists), (1, 1));
    assert!(
        longest <= 1152,
        "a row of {longest} numbers goes over the chips"
    );
    write_text("size-cut-picture-4096", &module);
}

/// **The proved check takes no picture encoder.** Its first operators have no proof, so they leave
/// no note, and the unit is refused at each of them by that word. Whoever proves them changes this.
#[test]
fn the_check_of_a_unit_refuses_the_encoder_by_name() {
    let said = refused_with_bytes(&SMALL.unit(), CHIPS as u64);
    let unnoted = |at| said.contains(&Unchecked::Node(at, "a node without a note"));
    // The bytes as numbers, and the two moves that cut them into patches.
    assert!((0..3).all(unnoted), "{said:?}");
}

/// A unit on one chip that moves four of eight numbers: bytes, as a picture has them, or bf16,
/// which lie in an array of their bits where they are only moved.
fn moves(bytes: bool) -> Hand {
    let mut h = Hand::new(1, 0);
    let (format, held) = if bytes { (U8, U8) } else { (Bf16, U16) };
    let (from, to) = (h.array(held, &[1, 8]), h.array(held, &[1, 4]));
    let live = h.contract.items.linear.clone();
    let mut port = Hand::rows_view(from, format, live, (8, 0, 8));
    if bytes {
        port.codec = BYTES;
    }
    let row = h.port(port);
    let some = h.node("coral/slice", &[1, 8, 2, 4], &[row], 4);
    h.store(to, format, 4, some);
    if bytes {
        h.contract.outputs[0].view.codec = BYTES;
    }
    h
}

/// **A unit that only moves bytes is taken**, as one that moves bf16 is.
///
/// What makes it right is the row `coral/u8` of `names_format` (`compose/formats.rs`). By it
/// `reads_codecs` (`checked/tables.rs`), a condition of the check's promise, says that this codec
/// reads a byte as the whole number that it is; and that is not believed, it is shown of the
/// number formats that a server has (`lemma_served_tables` of coral-backend-compiled-texts).
///
/// It says nothing of the encoder, which makes bf16 of the bytes: that operator has no proof, and
/// the check refuses it by name ([`the_check_of_a_unit_refuses_the_encoder_by_name`]).
#[test]
fn the_check_of_a_unit_takes_a_move_of_bytes() {
    for bytes in [false, true] {
        let h = moves(bytes);
        assert_eq!(h.checked(&h, 1), [], "bytes: {bytes}");
    }
}

/// **But bytes are no other numbers, and no others are bytes**: the text that moves the ones is
/// refused where the contract reads or stores the others, the port and the output each by its word.
#[test]
fn the_check_of_a_unit_takes_no_bytes_for_other_numbers() {
    let port = Unchecked::Node(0, "numbers that are read in another format than the port's");
    let output = Unchecked::Output(0, "a result in another format than the output's");
    let (of_bytes, of_bf16) = (moves(true), moves(false));
    let (bf16, f32_) = (0, 1);
    for (made, other) in [(&of_bytes, bf16), (&of_bytes, f32_), (&of_bf16, BYTES)] {
        let mut asked = made.clone();
        asked.contract.inputs[0].view.codec = other;
        let said = made.checked(&asked, 1);
        assert!(said.contains(&port), "a port by codec {other}: {said:?}");
        let mut asked = made.clone();
        asked.contract.outputs[0].view.codec = other;
        let said = made.checked(&asked, 1);
        assert!(
            said.contains(&output),
            "an output by codec {other}: {said:?}"
        );
    }
}

/// What is not the same on every chip, or gives a run to another chip, is no text.
#[test]
fn chips_that_do_not_do_the_same_are_refused() {
    let refused = |fault: &str, says: &str, plant: &dyn Fn(&mut Hand)| {
        let mut h = SMALL.unit();
        plant(&mut h);
        let why = with_bytes(&h).expect_err(fault);
        let why = format!("{why:?}");
        assert!(why.contains(says), "{fault}: {why}");
    };
    let named = |h: &Hand, id: &str| -> Vec<usize> {
        let body = h.contract.body.iter().enumerate();
        let own = body.filter(|(_, n)| h.ops[n.op as usize].id == id);
        own.map(|(at, _)| at).collect()
    };
    let another = "the chips do not all do the same";
    refused("chip 3 reads the keys for the values", another, &|h| {
        let at = named(h, "coral/attention-rows")[3];
        let keys = h.contract.body[at].args[1].clone();
        h.contract.body[at].args[2] = keys;
    });
    refused("chip 3 asks with chip 4's rows", "several chips", &|h| {
        let all = named(h, "coral/attention-rows");
        let rows: OperandWire = h.contract.body[all[4]].args[0].clone();
        h.contract.body[all[3]].args[0] = rows;
    });
    refused("two chips' runs exchanged", another, &|h| {
        let all = named(h, "coral/slice");
        let (one, other) = (h.contract.body[all[0]].op, h.contract.body[all[1]].op);
        h.contract.body[all[0]].op = other;
        h.contract.body[all[1]].op = one;
    });
    refused("all chips take the first run", another, &|h| {
        let all = named(h, "coral/slice");
        let first = h.contract.body[all[0]].op;
        for at in all {
            h.contract.body[at].op = first;
        }
    });
}
