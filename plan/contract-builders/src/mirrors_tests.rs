//! An input holds the values of another one if it is the same buffer on another GPU, and is refused
//! else.
use super::*;
use crate::buffer::{dim, live_rows, Buf, OnGpu};
use crate::contract::{AskedSizes, Builder};
use crate::formats::f32;
use coral_plan_ir::ids::ParamIx;

/// Shows `x` on GPU 0, and as the holder of its values what `other` makes of the buffers `x` and
/// `y`.
fn mirrored(other: fn(Buf, Buf) -> Buf) -> Option<WhyNot> {
    let asked = AskedSizes {
        sizes: vec![4],
        params: vec![ParamIx(0)],
    };
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    b.together(2);
    let shape = || vec![dim(8usize), dim(4usize)];
    let x = Buf::input(&mut b, "x", f32, shape());
    let y = Buf::input(&mut b, "y", f32, shape());
    let shown = b.port(live_rows(x.on(0)));
    b.mirror(live_rows(other(x, y)), shown);
    assert_eq!(b.refused, None);
    refuses_mirrors(&b.contract, 2)
}

#[test]
fn a_mirror_is_the_same_buffer_on_another_gpu() {
    let why = Some("an input holds the values of another one: the same buffer on another GPU");
    assert_eq!(mirrored(|x, _| x.on(1)), None);
    assert_eq!(mirrored(|x, _| x.on(0)), why);
    assert_eq!(mirrored(|_, y| y.on(1)), why);
    assert_eq!(mirrored(|_, y| y.on(0)), why);
}

#[test]
fn a_mirror_is_no_input_of_its_own() {
    let asked = AskedSizes {
        sizes: vec![4],
        params: vec![ParamIx(0)],
    };
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    b.together(2);
    let x = Buf::input(&mut b, "x", f32, vec![dim(8usize), dim(4usize)]);
    let first = b.port(live_rows(x.on(0)));
    b.mirror(live_rows(x.on(1)), first);
    assert_eq!(refuses_mirrors(&b.contract, 2), None);
    b.port(live_rows(x.on(1)));
    assert!(refuses_mirrors(&b.contract, 2).is_some_and(|w| w.ends_with("of its own too")));
}
