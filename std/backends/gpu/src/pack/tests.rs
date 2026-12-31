//! Tests of the packer: each kind of argument becomes its slot, and each wrong argument is refused.
use super::*;
use crate::layout::{check_map, ByteRun, Holds, Map, SizeExpr, StructBytes};
use std::cell::RefCell;

/// A pointer, a 4-byte scalar, a null and an 8-byte scalar become slots of 8, 4, 8 and 8 bytes
/// holding exactly those values; the pointer is the one slot marked as a pointer. Control of the
/// kind: the null is a zero that is not marked as a pointer, and neither is a pointer's value
/// passed as an 8-byte scalar.
#[test]
fn each_kind_becomes_its_slot() {
    let slots = [
        Slot::Ptr(0x7000_0000_1000),
        Slot::Scalar {
            value: 4096,
            width: 4,
        },
        Slot::Null,
        Slot::Scalar {
            value: 0x7000_0000_1000,
            width: 8,
        },
    ];
    let packed = kernel_args(&slots, &[8, 4, 8, 8]).unwrap();
    assert_eq!(
        packed.sizes(),
        &[8, 4, 8, 8],
        "the sizes it was checked against"
    );
    let args = packed.args();
    assert_eq!(args.sizes(), &[8, 4, 8, 8]);
    assert_eq!(args.words(), [0x7000_0000_1000, 4096, 0, 0x7000_0000_1000]);
    assert_eq!(args.masks().0, 1, "only the pointer is reported");
    let mut want = 0x7000_0000_1000u64.to_le_bytes().to_vec();
    want.extend_from_slice(&4096u32.to_le_bytes());
    want.extend_from_slice(&[0; 8]);
    want.extend_from_slice(&0x7000_0000_1000u64.to_le_bytes());
    assert_eq!(args.param_bytes(), want);
}

/// Negative controls, each naming the parameter: a slot too few or too many; a pointer or null
/// where the kernel takes 4 bytes; a scalar whose width is not the parameter's size, or 0, or 9; a
/// value wider than its width.
#[test]
fn bad_slots_are_refused() {
    let p = Slot::Ptr(0x1000);
    assert_eq!(
        kernel_args(&[p], &[8, 8]).err(),
        Some(ArgumentPackingRefusal::Count {
            given: 1,
            declared: 2
        })
    );
    assert_eq!(
        kernel_args(&[p, p], &[8]).err(),
        Some(ArgumentPackingRefusal::Count {
            given: 2,
            declared: 1
        })
    );
    assert_eq!(
        kernel_args(&[p, p], &[8, 4]).err(),
        Some(ArgumentPackingRefusal::Size { slot: 1 })
    );
    assert_eq!(
        kernel_args(&[Slot::Null], &[4]).err(),
        Some(ArgumentPackingRefusal::Size { slot: 0 })
    );
    let s = |value, width| Slot::Scalar { value, width };
    assert_eq!(
        kernel_args(&[s(1, 4)], &[8]).err(),
        Some(ArgumentPackingRefusal::Size { slot: 0 })
    );
    assert_eq!(
        kernel_args(&[s(0, 0)], &[0]).err(),
        Some(ArgumentPackingRefusal::Size { slot: 0 })
    );
    assert_eq!(
        kernel_args(&[s(1, 9)], &[9]).err(),
        Some(ArgumentPackingRefusal::Size { slot: 0 })
    );
    assert_eq!(
        kernel_args(&[s(0x1_0000_0000, 4)], &[4]).err(),
        Some(ArgumentPackingRefusal::Value { slot: 0 })
    );
    assert_eq!(
        kernel_args(&[s(0x100, 1)], &[1]).err(),
        Some(ArgumentPackingRefusal::Value { slot: 0 })
    );
    assert!(
        kernel_args(&[s(0xff, 1), s(u64::MAX, 8)], &[1, 8]).is_ok(),
        "the widest values that fit"
    );
}

fn span(at: u32, bytes: u32, run: Holds) -> ByteRun {
    ByteRun { at, bytes, run }
}

/// Parameter `param`, passed by value: `bytes` bytes in the runs `spans`, with no tensor map.
fn plain(param: u32, bytes: u32, spans: &[ByteRun]) -> ByValue {
    ByValue {
        param,
        fields: StructBytes {
            bytes,
            spans: spans.to_vec(),
        },
        steps: vec![],
        maps: vec![],
    }
}

const POINTER: Holds = Holds::Pointer {
    near: false,
    multiple: 1,
};

fn number(value: u64, width: u8) -> Slot {
    Slot::Scalar { value, width }
}

/// The struct of a C++ kernel `{ int n; const void* p; unsigned char on; int unread; }` as its
/// second parameter.
fn mixed() -> ByValue {
    let runs = [
        span(0, 4, Holds::Number),
        span(4, 4, Holds::Pad),
        span(8, 8, POINTER),
        span(16, 1, Holds::Number),
        span(17, 3, Holds::Pad),
        span(20, 4, Holds::Unread),
    ];
    plain(1, 24, &runs)
}

/// **A struct's bytes are its fields', in place, and 0 elsewhere**: with a pointer before it and a
/// number after it, five arguments make three parameters. The struct is not marked as a pointer.
/// The field of one byte takes a 4-byte number that fits it.
#[test]
fn a_struct_takes_one_argument_a_field() {
    let slots = [
        Slot::Ptr(0x1000),
        number(0x0102_0304, 4),
        Slot::Ptr(0x7000_0000_2000),
        number(0xab, 4),
        number(9, 8),
    ];
    let packed = launch_args(&slots, &[8, 24, 8], &[mixed()], &encodes_none).expect("packs");
    assert_eq!(packed.sizes(), [8, 24, 8]);
    assert_eq!(
        (packed.args().sizes(), packed.args().masks().0),
        (&[8, 24, 8][..], 1)
    );
    let mut want = vec![0, 0x10, 0, 0, 0, 0, 0, 0];
    want.extend([4, 3, 2, 1, 0, 0, 0, 0]);
    want.extend([0, 0x20, 0, 0, 0, 0x70, 0, 0]);
    want.extend([0xab, 0, 0, 0, 0, 0, 0, 0]);
    want.extend([9, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(packed.args().param_bytes(), want);
}

/// Negative controls: an argument too few or too many, a struct of another size, a table with the
/// pointer at byte 4 or with a gap in no run, a number too large for its field, an argument of
/// another width than its field, a number for the pointer and a pointer for a number, and a struct
/// for a parameter that the kernel does not have. A null passes for the pointer.
#[test]
fn a_struct_that_is_not_the_kernels_is_refused() {
    let slots = [
        Slot::Ptr(0x1000),
        number(4, 4),
        Slot::Ptr(0x2000),
        number(1, 4),
        number(9, 8),
    ];
    let ask = |slots: &[Slot], sizes: &[usize], b: ByValue| {
        launch_args(slots, sizes, &[b], &encodes_none).err()
    };
    let sizes = [8, 24, 8];
    let edit = |f: &dyn Fn(&mut ByValue)| {
        let mut b = mixed();
        f(&mut b);
        b
    };
    assert_eq!(ask(&slots, &sizes, mixed()), None, "the right one packs");
    assert_eq!(
        ask(&slots[..4], &sizes, mixed()),
        Some(ArgumentPackingRefusal::Count {
            given: 4,
            declared: 5
        })
    );
    let more = [&slots[..], &[Slot::Null]].concat();
    assert_eq!(
        ask(&more, &sizes, mixed()),
        Some(ArgumentPackingRefusal::Count {
            given: 6,
            declared: 5
        })
    );
    assert_eq!(
        ask(&slots, &[8, 16, 8], mixed()),
        Some(ArgumentPackingRefusal::Size { slot: 1 })
    );
    let table = Some(ArgumentPackingRefusal::ByValue { param: 1 });
    let moved = |b: &mut ByValue| {
        b.fields.spans[2].at = 4;
        b.fields.spans.remove(1);
    };
    assert_eq!(
        ask(&slots, &sizes, edit(&moved)),
        table,
        "a pointer at byte 4"
    );
    assert_eq!(
        ask(
            &slots,
            &sizes,
            edit(&|b| {
                b.fields.spans.remove(1);
            })
        ),
        table,
        "a gap in no run"
    );
    let with = |i: usize, s: Slot| {
        let mut x = slots;
        x[i] = s;
        x
    };
    assert_eq!(
        ask(&with(3, number(0x100, 4)), &sizes, mixed()),
        Some(ArgumentPackingRefusal::Value { slot: 3 }),
        "256 in a byte"
    );
    assert_eq!(
        ask(&with(1, number(4, 8)), &sizes, mixed()),
        Some(ArgumentPackingRefusal::Size { slot: 1 }),
        "8 bytes in 4"
    );
    assert_eq!(
        ask(&with(1, Slot::Ptr(0x2000)), &sizes, mixed()),
        Some(ArgumentPackingRefusal::Size { slot: 1 })
    );
    assert_eq!(
        ask(&with(2, number(4, 4)), &sizes, mixed()),
        Some(ArgumentPackingRefusal::Size { slot: 2 }),
        "4 bytes in 8"
    );
    let kind = Some(ArgumentPackingRefusal::Kind { slot: 2 });
    assert_eq!(
        ask(&with(2, number(0x7000_0000_2000, 8)), &sizes, mixed()),
        kind,
        "a number of 8 bytes for the pointer"
    );
    assert_eq!(
        ask(&with(2, Slot::Null), &sizes, mixed()),
        None,
        "a null for the pointer"
    );
    let wide = || plain(0, 8, &[span(0, 8, Holds::Number)]);
    assert_eq!(
        ask(&[Slot::Ptr(0x1000)], &[8], wide()),
        Some(ArgumentPackingRefusal::Kind { slot: 0 }),
        "a pointer for the number"
    );
    assert_eq!(ask(&[number(9, 8)], &[8], wide()), None);
    let past = [Slot::Ptr(0x1000), Slot::Ptr(0x1000), Slot::Ptr(0x1000)];
    let far = plain(3, 8, &[span(0, 8, Holds::Number)]);
    assert_eq!(
        ask(&past, &[8; 3], far),
        Some(ArgumentPackingRefusal::ByValue { param: 3 })
    );
}

/// A tensor map of `[2048, rows]` bf16 over the pointer, `rows` being argument 1.
fn tensor() -> ByValue {
    let steps = vec![
        SizeExpr::Constant(2048),
        SizeExpr::Arg(1),
        SizeExpr::Constant(4096),
        SizeExpr::Constant(64),
        SizeExpr::Least(1, 3),
    ];
    let map = Map {
        elem: 9,
        dims: vec![0, 1],
        strides: vec![2],
        tile: vec![3, 4],
        swizzle: 3,
        l2: 3,
        fill: 0,
        written: false,
    };
    ByValue {
        param: 0,
        fields: StructBytes {
            bytes: 128,
            spans: vec![span(0, 128, Holds::Map)],
        },
        steps,
        maps: vec![map],
    }
}

/// **A tensor map is asked for with this launch's own sizes**, and its 128 bytes are the parameter:
/// at 32 rows and at 16 the driver is asked for two different maps. Negative controls, refused
/// without asking the driver: a number where the pointer belongs, an address or a stride that is
/// not a multiple of 16, no rows, a negative number of them, a row of 128 bytes with a swizzle over
/// 64, and a size that is a pointer or that the map does not have. A refusal by the driver refuses
/// the launch.
#[test]
fn a_tensor_map_has_the_launchs_sizes() {
    let asked = RefCell::new(Vec::new());
    let encode = |m: &MapAt| {
        asked.borrow_mut().push(m.clone());
        Ok([u8::try_from(m.dims[1]).expect("few rows"); 128])
    };
    let ask = |slots: &[Slot], b: ByValue| {
        launch_args(slots, &[128, 4], &[b], &encode).map(|p| p.args().param_bytes())
    };
    let at = |rows| [Slot::Ptr(0x4000), number(rows, 4)];
    for rows in [32, 16] {
        let bytes = ask(&at(rows), tensor()).expect("packs");
        assert_eq!(bytes[..128], [u8::try_from(rows).expect("few"); 128]);
        let m = asked.borrow_mut().pop().expect("asked");
        let want = (
            0x4000,
            9,
            vec![2048, rows],
            vec![4096],
            vec![64, rows],
            (3, 3, 0),
        );
        assert_eq!(
            (
                m.addr,
                m.elem,
                m.dims,
                m.strides,
                m.tile,
                (m.swizzle, m.l2, m.fill)
            ),
            want
        );
    }
    let edit = |f: &dyn Fn(&mut ByValue)| {
        let mut b = tensor();
        f(&mut b);
        ask(&at(32), b).err()
    };
    let refused = Some(ArgumentPackingRefusal::Map { slot: 0 });
    assert_eq!(
        ask(&[number(0x4000, 8), number(32, 4)], tensor()).err(),
        refused,
        "a number for the pointer"
    );
    assert_eq!(
        ask(&[Slot::Ptr(0x4008), number(32, 4)], tensor()).err(),
        refused,
        "an address off 16"
    );
    assert_eq!(ask(&at(0), tensor()).err(), refused, "no rows");
    assert_eq!(
        ask(&at(0xffff_ffff), tensor()).err(),
        refused,
        "minus one row"
    );
    assert_eq!(
        edit(&|b| b.steps[2] = SizeExpr::Constant(4104)),
        refused,
        "a stride off 16"
    );
    assert_eq!(
        edit(&|b| b.maps[0].swizzle = 2),
        refused,
        "a row past the swizzle"
    );
    assert_eq!(
        edit(&|b| b.steps[1] = SizeExpr::Arg(0)),
        refused,
        "a size that is a pointer"
    );
    assert_eq!(
        edit(&|b| b.maps[0].dims[1] = 9),
        refused,
        "a size that is not there"
    );
    assert!(asked.borrow().is_empty(), "no driver was asked");
    let none = launch_args(&at(32), &[128, 4], &[tensor()], &encodes_none).err();
    assert_eq!(
        none,
        Some(ArgumentPackingRefusal::Encode {
            slot: 0,
            err: VendorError::INVALID_VALUE
        })
    );
}

/// **Two exchanged fields of one kind pack without a refusal, into other bytes**: no check of a
/// table can tell them apart. That a launch gives its arguments in the order of the struct's bytes
/// rests on the kernel's declaration, which is trusted, not on a check here.
#[test]
fn two_fields_exchanged_are_other_bytes() {
    let b = || {
        plain(
            0,
            8,
            &[span(0, 4, Holds::Number), span(4, 4, Holds::Number)],
        )
    };
    let bytes = |x, y| {
        let packed =
            launch_args(&[number(x, 4), number(y, 4)], &[8], &[b()], &encodes_none).expect("packs");
        packed.args().param_bytes()
    };
    assert_eq!(
        (bytes(3, 5), bytes(5, 3)),
        (vec![3, 0, 0, 0, 5, 0, 0, 0], vec![5, 0, 0, 0, 3, 0, 0, 0])
    );
}

/// **The driver's limits are those of its header** (cuda.h, the text above
/// `cuTensorMapEncodeTiled`), and maps of committed kernels are inside them: one of the form of
/// FlashAttention-3's query map (`fa3_fwd_hd192_vd128_bf16_causal`: bf16, swizzle over 128 bytes,
/// 512 rows and 16 heads here, a fourth dimension of size 1 with the manifest's stride of 0) and an
/// FP8 product's activation scales (`tensor_map_sfa`: f32, 256 in a row, no swizzle, L2 promotion
/// of 256 bytes). At each swizzle the widest row is taken and one of 16 bytes more is not.
#[test]
fn the_drivers_limits_are_its_headers() {
    let fa3 = MapAt {
        addr: 0x7828_96e0_0000,
        elem: 9,
        dims: vec![192, 512, 16, 1],
        strides: vec![384, 384 * 512, 0],
        tile: vec![64, 128, 1, 1],
        swizzle: 3,
        l2: 2,
        fill: 0,
    };
    let scales = MapAt {
        addr: 0x1000,
        elem: 7,
        dims: vec![32, 16],
        strides: vec![128],
        tile: vec![256, 1],
        swizzle: 0,
        l2: 3,
        fill: 0,
    };
    assert!(check_map(&fa3) && check_map(&scales));
    // A matrix of f32 that the map rounds to TF32, as vLLM's kernel for the hyper-connections takes
    // it (`hc_tf32_*`): 32 numbers in a row, since 64 are more than the swizzle's 128 bytes. The
    // codes 10 and 12 are f32 and TF32 with subnormal numbers flushed to 0, which no kernel here
    // asks for.
    let rounded = |elem, row| MapAt {
        addr: 0x1000,
        elem,
        dims: vec![16_384, 24],
        strides: vec![4 * 16_384],
        tile: vec![row, 32],
        swizzle: 3,
        l2: 3,
        fill: 0,
    };
    let asked =
        [(11, 32), (11, 64), (10, 32), (12, 32)].map(|(elem, row)| check_map(&rounded(elem, row)));
    assert_eq!(asked, [true, false, false, false]);
    let bytes = |swizzle, row| MapAt {
        elem: 0,
        tile: vec![row, 1, 1, 1],
        swizzle,
        ..fa3.clone()
    };
    for (swizzle, most) in [(1, 32), (2, 64), (3, 128), (4, 128), (5, 128), (6, 128)] {
        assert!(
            check_map(&bytes(swizzle, most)) && !check_map(&bytes(swizzle, most + 16)),
            "swizzle {swizzle}"
        );
    }
    assert!(check_map(&bytes(0, 256)), "no swizzle, no limit");
    let with = |f: &dyn Fn(&mut MapAt)| {
        let mut m = fa3.clone();
        f(&mut m);
        check_map(&m)
    };
    assert!(with(&|m| m.l2 = 3) && !with(&|m| m.l2 = 4) && !with(&|m| m.swizzle = 7));
    assert!(
        with(&|m| m.fill = 1) && !with(&|m| m.fill = 2),
        "a NaN for bf16"
    );
    assert!(!with(&|m| (m.elem, m.fill) = (0, 1)), "a NaN for bytes");
    assert!(!with(&|m| m.elem = 8), "f64 is on no list");
}

/// **Three flags side by side are three bytes**, as three parameters of a kernel (as
/// FlashAttention-3's `fa3_prepare_varlen_*` takes them) and as three runs of one struct, where the
/// padding byte after them stays 0. A flag takes a number of 4 bytes. Negative controls: a flag of
/// 2, a pointer for a flag, and a plain parameter of one byte, whose size alone does not say that
/// it is a flag.
#[test]
fn flags_are_one_byte_each() {
    let flag = |at| span(at, 1, Holds::Flag);
    let alone = |param| plain(param, 1, &[flag(0)]);
    let three = [alone(1), alone(2), alone(3)];
    let slots = |x| {
        [
            number(7, 4),
            number(1, 4),
            x,
            number(1, 4),
            number(0x0102_0304, 4),
        ]
    };
    let ask = |x| {
        launch_args(&slots(x), &[4, 1, 1, 1, 4], &three, &encodes_none)
            .map(|p| p.args().param_bytes())
    };
    assert_eq!(ask(number(0, 4)), Ok(vec![7, 0, 0, 0, 1, 0, 1, 4, 3, 2, 1]));
    assert_eq!(
        ask(number(2, 4)),
        Err(ArgumentPackingRefusal::Value { slot: 2 })
    );
    assert_eq!(
        ask(Slot::Ptr(1)),
        Err(ArgumentPackingRefusal::Size { slot: 2 })
    );
    let one = plain(
        0,
        8,
        &[
            flag(0),
            flag(1),
            flag(2),
            span(3, 1, Holds::Pad),
            span(4, 4, Holds::Number),
        ],
    );
    let packed = launch_args(
        &[number(1, 4), number(0, 4), number(1, 4), number(9, 4)],
        &[8],
        &[one],
        &encodes_none,
    );
    assert_eq!(
        packed.map(|p| p.args().param_bytes()),
        Ok(vec![1, 0, 1, 0, 9, 0, 0, 0])
    );
    assert_eq!(
        kernel_args(&[number(1, 4)], &[1]).err(),
        Some(ArgumentPackingRefusal::Size { slot: 0 })
    );
}

/// **Each field and each tensor map of a struct stands at its own place**, after a parameter that
/// is not a struct: a number, two maps with a flag between them, and a pointer take the arguments 1
/// to 5 in this order. Negative control: with one argument fewer nothing is packed.
#[test]
fn two_maps_and_their_neighbours_keep_their_places() {
    let map = tensor().maps[0].clone();
    let runs = [
        span(0, 4, Holds::Number),
        span(4, 60, Holds::Pad),
        span(64, 128, Holds::Map),
        span(192, 1, Holds::Flag),
        span(193, 63, Holds::Pad),
        span(256, 128, Holds::Map),
        span(384, 8, POINTER),
    ];
    let fields = StructBytes {
        bytes: 392,
        spans: runs.to_vec(),
    };
    let b = ByValue {
        param: 1,
        fields,
        steps: tensor().steps,
        maps: vec![map.clone(), map],
    };
    let slots = [
        Slot::Ptr(0x10),
        number(32, 4),
        Slot::Ptr(0x4000),
        number(1, 4),
        Slot::Ptr(0x8000),
        Slot::Ptr(0x0102),
    ];
    let encode = |m: &MapAt| Ok([u8::try_from(m.addr >> 12).expect("small"); 128]);
    let packed = |slots: &[Slot]| {
        launch_args(slots, &[8, 392], std::slice::from_ref(&b), &encode)
            .map(|p| p.args().param_bytes())
    };
    let mut want = vec![0; 392];
    want[0] = 32;
    want[64..192].fill(4);
    want[192] = 1;
    want[256..384].fill(8);
    (want[384], want[385]) = (2, 1);
    assert_eq!(packed(&slots).expect("packs")[8..], want);
    assert_eq!(
        packed(&slots[..5]),
        Err(ArgumentPackingRefusal::Count {
            given: 5,
            declared: 6
        })
    );
}

/// A bf16 map whose box has 8 elements in each dimension.
fn map(addr: u64, dims: &[u64], strides: &[u64]) -> MapAt {
    let (dims, strides, tile) = (dims.to_vec(), strides.to_vec(), vec![8; dims.len()]);
    MapAt {
        addr,
        elem: 9,
        dims,
        strides,
        tile,
        swizzle: 0,
        l2: 0,
        fill: 0,
    }
}

/// **A map whose end does not fit 64 bits is refused before the driver is asked**: seven rows that
/// end below the last address are taken, the same rows are not where the last one passes it. Sizes
/// and strides whose product does not fit 64 bits are refused too.
#[test]
fn a_map_past_the_last_address_is_refused() {
    // 7 rows of 128 bytes, one every 256 bytes: the map ends 6 * 256 + 128 bytes after its start.
    let last = |back: u64| map(u64::MAX - 15 - back, &[64, 7], &[256]);
    assert!(check_map(&last(7 * 256)));
    assert!(!check_map(&last(6 * 256 + 128 - 32)));
    assert!(!check_map(&map(u64::MAX - 15, &[64], &[])));
    assert!(
        !check_map(&map(0x1000, &[64, 1 << 31, 1 << 31], &[1 << 34, 1 << 39])),
        "a product past 64 bits"
    );
}

/// **A dimension of 2^31 elements goes to the driver, one of one element more does not**, whether
/// it is the innermost one or not.
#[test]
fn a_dimension_past_the_drivers_limit_is_refused() {
    const MOST: u64 = 1 << 31;
    for (n, taken) in [(MOST, true), (MOST + 1, false), (2 * MOST, false)] {
        assert_eq!(check_map(&map(0x1000, &[n], &[])), taken, "{n} elements");
        assert_eq!(check_map(&map(0x1000, &[64, n], &[128])), taken, "{n} rows");
    }
}
