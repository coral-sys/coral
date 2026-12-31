//! What a key and a format may not be, each refused by its own words.
use super::*;
use crate::boxes::ViewOf;
use crate::buffer::{dim, live_rows, Buf, OnGpu};
use crate::contract::{AskedSizes, Builder};
use crate::formats::{f32, fp8_e4m3};
use crate::num::num;
use coral_plan_ir::ids::ParamIx;

/// Two buffers of a contract: rows of numbers, and a pool.
fn buffers() -> [Buf; 2] {
    let asked = AskedSizes {
        sizes: vec![4],
        params: vec![ParamIx(0)],
    };
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    let n = b.live("n", "PAGES", 1);
    let x = Buf::input(&mut b, "x", f32, vec![dim(8usize), dim(4usize)]);
    [x, Buf::pool(&mut b, "pool", f32, n)]
}

fn refusal(v: &ViewOf) -> Option<WhyNot> {
    v.refused
}

#[test]
fn a_key_is_one_and_its_numbers_are_none_that_were_refused() {
    let [x, _] = buffers();
    let one = live_rows(x).key(place(1usize, 2usize));
    assert_eq!(refusal(&one), None);
    assert_eq!(
        refusal(&one.key(position(0usize))),
        Some("a port has one key")
    );
    let bad = num(1usize << 63);
    assert!(bad.why().is_some());
    for k in [position(bad.again()), place(bad.again(), 0usize)] {
        assert_eq!(refusal(&live_rows(x).key(k)), bad.why());
    }
}

#[test]
fn only_cells_of_a_pool_have_a_format_of_their_own() {
    let [x, pool] = buffers();
    let mut q = crate::boxes::bounds();
    let e = q.below(4usize);
    let v = q.view(pool.byte(e)).holds(fp8_e4m3);
    assert_eq!(refusal(&v), None);
    let why = "`holds` stands at a view of a pool: any other buffer has its own format";
    assert_eq!(refusal(&live_rows(x).holds(fp8_e4m3)), Some(why));
}
