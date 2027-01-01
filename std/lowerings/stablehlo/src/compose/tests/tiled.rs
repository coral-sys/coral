//! V4's experts from their nodes: one a chip, each with its own first expert in its words, over
//! bytes that lie where each chip has its own, and the sum of the chips' parts. The kernel has a
//! stand-in whose text a processor can run (`emit/experts/tiled/tests.rs`), so every number is
//! whole and none is off.
use super::by_hand::Hand;
use crate::calls::PinnedCalls;
use crate::checked::unit::Unchecked;
use crate::cases::{write_case, Given};
use crate::emit::experts::tiled::tests::{numbers, stand_in, wanted_from, ROWS, WORDS};
use crate::ir::Element::{Bf16, F32, I32};
use crate::ir::Module;
use crate::why::EmitError;

const CHIPS: u64 = 4;
/// A chip's arrays behind the choice and its shares, which stand once: the rows, the four of bytes,
/// what goes into the last product, its weight, and the result.
const EACH: usize = 8;

/// The words of chip `chip`: of the 16 experts it has the 4 from its own number times 4 on.
fn words(chip: u64) -> [u64; 15] {
    let mut words = WORDS;
    words[9] = chip * WORDS[10];
    words
}

/// The contract: each chip's node over arrays of `held` experts, its own being those from `moved`
/// on, then the sum of all four, which each chip stores.
fn contract(held: u64, moved: u64) -> Hand {
    let shapes = numbers(held).map(|g| (g.element, g.shape));
    let mut h = Hand::new(ROWS as i64, 0);
    let choice = h.array(I32, &shapes[1].1);
    let shares = h.array(F32, &shapes[2].1);
    let taken = WORDS[1] as i64;
    let (choice, shares) = (h.row(choice, I32, taken), h.row(shares, F32, taken));
    let (width, of) = (WORDS[2] as i64, WORDS[14] as i64);
    let (mut parts, mut out) = (vec![], vec![]);
    for chip in 0..CHIPS {
        let x = h.array(Bf16, &shapes[0].1);
        let bytes: Vec<_> = shapes[3..7].iter().map(|(e, s)| h.array(*e, s)).collect();
        let inside = h.array(Bf16, &shapes[7].1);
        let weight = h.array(Bf16, &shapes[8].1);
        out.push(h.array(F32, &[ROWS, WORDS[2]]));
        for own in 0..EACH {
            h.on_chip(2 + chip as usize * EACH + own, chip as usize);
        }
        let mut args = vec![h.row(x, Bf16, width), choice.clone(), shares.clone()];
        for (at, (buffer, (_, shape))) in bytes.iter().zip(&shapes[3..7]).enumerate() {
            let one: u64 = shape[1..].iter().product();
            args.push(h.bytes(*buffer, (moved * one) as i64, (WORDS[10] * one) as i64));
            if at % 2 == 1 {
                // As the real contract has the scales: bytes, of which 118 to 129 are numbers.
                h.read_last_as("coral/u8-within");
            }
        }
        args.push(h.row(inside, Bf16, of));
        args.push(h.shared(weight, Bf16, 0, width * of));
        let id = "coral/rounded-experts-and-product";
        parts.push(h.node(id, &words(chip), &args, width));
    }
    let sum = h.node("coral/add", &[WORDS[2], CHIPS, 1], &parts, width);
    for out in out {
        h.store(out, F32, width, sum.clone());
    }
    h
}

fn module(h: &Hand, held: u64) -> Result<Module, EmitError> {
    h.with_kernels(CHIPS, vec![stand_in(held)])
}

/// Each chip's arrays: the same rows, choice and shares, and other bytes and matrices on each.
fn on_chips(held: u64) -> Vec<[Given; 9]> {
    let turned = |chip: u64| {
        let mut all = numbers(held);
        for array in &mut all[3..] {
            let by = (chip as usize * 5) % array.numbers.len();
            array.numbers.rotate_left(by);
        }
        all
    };
    (0..CHIPS).map(turned).collect()
}

/// `x` a little off, by less than half a step of FP8 where it is 1 or more in size: rounded, it is
/// `x` again.
fn before_the_rounding(x: &[f64]) -> Vec<f64> {
    let off = |v: &f64| {
        if v.abs() >= 1.0 {
            v + v.signum() / 32.0
        } else {
            *v
        }
    };
    x.iter().map(off).collect()
}

/// **Each chip gives the part of its own experts, and all have the sum**: with arrays of one layer,
/// and with the third layer of three in one array, where the text still reads the whole array and
/// takes nothing out of it. The rows come in unrounded, and the kernel gets them rounded.
#[test]
fn the_chips_parts_of_the_experts_add_up() {
    for (name, held, moved) in [("alone", 4, 0), ("stacked", 12, 8)] {
        let module = module(&contract(held, moved), held).expect("one text");
        assert_eq!(module.calls.len(), 1, "{name}");
        let each = on_chips(held);
        let part = |chip: u64| wanted_from(words(chip)[9], &each[chip as usize], moved);
        let parts: Vec<Vec<f64>> = (0..CHIPS).map(part).collect();
        let sum: Vec<f64> = (0..parts[0].len())
            .map(|i| parts.iter().map(|p| p[i]).sum())
            .collect();
        // Whole numbers and 32nds below 2^24.
        assert!(sum.iter().all(|x| x.abs() * 32.0 < f64::from(1 << 24)));
        // With the first chip's experts on every chip it would be another sum.
        let of_first: Vec<f64> = (0..CHIPS)
            .map(|chip| wanted_from(0, &each[chip as usize], moved))
            .fold(vec![0.0; sum.len()], |all, p| {
                all.iter().zip(p).map(|(a, b)| a + b).collect()
            });
        assert!(sum != of_first, "{name}");

        let on_all = |x: &[f64]| vec![x.to_vec(); CHIPS as usize];
        let own = |at: usize| -> Vec<Vec<f64>> {
            each.iter().map(|all| all[at].numbers.clone()).collect()
        };
        let rows = before_the_rounding(&each[0][0].numbers);
        assert!(rows != each[0][0].numbers);
        let mut given = vec![on_all(&each[0][1].numbers), on_all(&each[0][2].numbers)];
        given.push(on_all(&rows));
        given.extend((3..9).map(own));
        let name = format!("unit-experts-of-bytes-{name}");
        write_case(&name, &module, &given, &[on_all(&sum)], 0.0);
    }
}

/// **Bytes that are not the node's own experts are refused**: a view of fewer, one that begins
/// inside an expert, the scales of another layer than the codes, an array of another shape, bytes
/// read as scales that name powers of two; and a chip whose words name another chip's experts.
#[test]
fn other_bytes_are_refused() {
    let (held, moved) = (12, 8);
    let said = |change: &dyn Fn(&mut Hand)| {
        let mut h = contract(held, moved);
        change(&mut h);
        match module(&h, held) {
            Ok(_) => "taken".to_owned(),
            Err(why) => format!("{why:?}"),
        }
    };
    assert_eq!(said(&|_| ()), "taken");
    // The first of each chip's ports of bytes, behind the choice, the shares and its rows; a chip
    // has seven ports.
    let port = |chip: usize, at: usize| 2 + chip * 7 + 1 + at;
    let all = |h: &mut Hand, at: usize, change: &dyn Fn(&mut coral_plan_schema::data::ViewWire)| {
        for chip in 0..CHIPS as usize {
            change(&mut h.contract.inputs[port(chip, at)].view);
        }
    };
    let bytes = "no whole experts of an array of bytes";
    for at in 0..4 {
        let fewer = said(&|h| all(h, at, &|v| v.bounds[2].constant -= 1));
        assert!(fewer.contains(bytes), "{at}: {fewer}");
        let inside = said(&|h| all(h, at, &|v| v.cells[0].offset.linear.constant -= 1));
        assert!(inside.contains(bytes), "{at}: {inside}");
        let powers = said(&|h| all(h, at, &|v| v.codec = 5));
        assert!(powers != "taken", "{at}: bytes that name powers of two");
    }
    let one_layer = 4 * 2 * 4 * 2;
    let other = said(&|h| all(h, 1, &|v| v.cells[0].offset.linear.constant -= one_layer));
    assert!(other.contains("of other experts"), "{other}");
    let shape = said(&|h| h.arrays.arrays[3].array.shape = vec![held, 8, 4]);
    assert!(shape != "taken", "an array of another shape");
    // The second chip's words name the third one's experts.
    let node = said(&|h| {
        let second = h.contract.body[1].op as usize;
        h.ops[second].attributes[9] = 2 * WORDS[10];
    });
    assert!(node.contains("do not all do the same"), "{node}");
}

/// **A program with this kernel is refused by name while its digest is not listed**: each chip's
/// node is, and nothing else. The list has no text of this role, so that is any kernel of it.
#[test]
fn a_kernel_that_is_not_listed_is_refused_by_name() {
    for (held, moved) in [(4, 0), (12, 8)] {
        let (h, own) = (contract(held, moved), stand_in(held));
        let calls = PinnedCalls::of(own.generation, vec![own]);
        let said = h.checked_with(&h, CHIPS, &calls, |_| {});
        for chip in 0..CHIPS as usize {
            let why = Unchecked::Node(chip, "a pinned kernel that is not listed");
            assert!(said.contains(&why), "chip {chip} of {held}: {said:?}");
        }
    }
}
