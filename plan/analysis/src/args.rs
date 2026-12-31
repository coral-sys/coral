//! A launch's real arguments ([`RealArgs`]), and the value of a linear or affine term at them
//! ([`linear_at`], [`affine_at`]). Sound, not exact: a term has no value here when it leaves `i64`.
#![allow(
    clippy::question_mark,
    clippy::len_zero,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::byte_memory::ByteMemory;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_nonincreasing, lemma_div_pos_is_pos, lemma_mod_decreases};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Real arguments and memory
/// A device address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceAddr {
    /// The device.
    pub device: u64,
    /// The byte address on it.
    pub offset: u64,
}

impl DeviceAddr {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the launch data; the callers' statements name it
    pub open spec fn den(self) -> Addr {
        let DeviceAddr { device, offset } = self;
        Addr { device: DeviceId(device as nat), offset: offset as int }
    }
}

/// The integer parameters a list denotes.
// verus-lint: allow(no-new-open-spec): the meaning of a parameter list, read by every statement here
pub open spec fn ints_den(s: Seq<i64>) -> IMap<ParamId, int> {
    IMap::new(|p: ParamId| p.0 < s.len(), |p: ParamId| s[p.0 as int] as int)
}

/// A launch's arguments: parameter `p` is `ints[p]`, and buffer `b` starts at `base[b]`.
pub struct RealArgs {
    /// The integer parameters.
    pub ints: Vec<i64>,
    /// The buffers' base addresses.
    pub base: Vec<DeviceAddr>,
}

impl RealArgs {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the launch data; the callers' statements name it
    pub open spec fn den(self) -> Args {
        let RealArgs { ints, base } = self;
        Args {
            ints: ints_den(ints@),
            base: IMap::new(|b: BufferId| b.0 < base@.len(), |b: BufferId| base@[b.0 as int].den()),
        }
    }
}

// ---------------------------------------------------------------- Index terms at a point
/// The point a list of coordinates denotes.
// verus-lint: allow(no-new-open-spec): the meaning of a coordinate list, read by every statement here
pub open spec fn pt_den(s: Seq<i64>) -> Point {
    s.map_values(|x: i64| x as int)
}

/// The value of coordinate or parameter `v` at point `pt` under integer parameters `ints`; `None`
/// when it has none.
pub fn var_at(Ghost(args): Ghost<Args>, ints: &[i64], pt: &[i64], v: &VarData) -> (r: Option<i64>)
    requires
        args.ints == ints_den(ints@),
    ensures
        r matches Some(x) ==> var_val(args, pt_den(pt@), v.den()) == Some(x as int),
{
    proof {
        reveal(var_val);
    }
    match v {
        VarData::Dim(d) => if *d < pt.len() as u64 {
            Some(pt[*d as usize])
        } else {
            None
        },
        VarData::Param(p) => if p.0 < ints.len() as u64 {
            Some(ints[p.0 as usize])
        } else {
            None
        },
        VarData::ItemDiv(m) => if pt.len() >= 1 && pt[0] >= 0 && *m > 0 {
            proof {
                lemma_div_nonincreasing(pt@[0] as int, *m as int);
                lemma_div_pos_is_pos(pt@[0] as int, *m as int);
            }
            Some((pt[0] as u64 / *m) as i64)
        } else {
            None
        },
        VarData::ItemMod(m) => if pt.len() >= 1 && pt[0] >= 0 && *m > 0 {
            proof {
                lemma_mod_decreases(pt@[0] as nat, *m as nat);
            }
            Some((pt[0] as u64 % *m) as i64)
        } else {
            None
        },
    }
}

/// `acc + x * y`, if it and the product fit.
pub fn mul_add(acc: i64, x: i64, y: i64) -> (r: Option<i64>)
    ensures
        r matches Some(z) ==> z == acc + x * y,
{
    match x.checked_mul(y) {
        Some(p) => acc.checked_add(p),
        None => None,
    }
}

/// The terms a list denotes.
spec fn terms_den(ts: Seq<(i64, VarData)>) -> Seq<(int, Var)> {
    ts.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den()))
}

spec fn strides_den(ts: Seq<(u64, u64)>) -> Seq<(DimId, ParamId)> {
    ts.map_values(|t: (u64, u64)| (DimId(t.0 as nat), ParamId(t.1 as nat)))
}

proof fn lemma_terms_step(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat, s: int, x: int)
    requires
        n < ts.len(),
        sum_terms(args, pt, ts, n) == Some(s),
        var_val(args, pt, ts[n as int].1) == Some(x),
    ensures
        sum_terms(args, pt, ts, n + 1) == Some(s + ts[n as int].0 * x),
{
    reveal_with_fuel(sum_terms, 2);
}

proof fn lemma_strides_step(
    args: Args,
    pt: Point,
    ss: Seq<(DimId, ParamId)>,
    n: nat,
    s: int,
    x: int,
    y: int,
)
    requires
        n < ss.len(),
        sum_strides(args, pt, ss, n) == Some(s),
        var_val(args, pt, Var::Dim(ss[n as int].0)) == Some(x),
        var_val(args, pt, Var::Param(ss[n as int].1)) == Some(y),
    ensures
        sum_strides(args, pt, ss, n + 1) == Some(s + x * y),
{
    reveal_with_fuel(sum_strides, 2);
}

fn terms_at(Ghost(args): Ghost<Args>, ints: &[i64], pt: &[i64], ts: &[(i64, VarData)]) -> (r:
    Option<i64>)
    requires
        args.ints == ints_den(ints@),
    ensures
        r matches Some(x) ==> sum_terms(args, pt_den(pt@), terms_den(ts@), ts@.len()) == Some(
            x as int,
        ),
{
    let mut s: i64 = 0;
    let mut i: usize = 0;
    assert(sum_terms(args, pt_den(pt@), terms_den(ts@), 0) == Some(0int)) by {
        reveal(sum_terms);
    }
    while i < ts.len()
        invariant
            i <= ts@.len(),
            args.ints == ints_den(ints@),
            sum_terms(args, pt_den(pt@), terms_den(ts@), i as nat) == Some(s as int),
        decreases ts@.len() - i,
    {
        let t = &ts[i];
        let x = match var_at(Ghost(args), ints, pt, &t.1) {
            Some(x) => x,
            None => return None,
        };
        let z = match mul_add(s, t.0, x) {
            Some(z) => z,
            None => return None,
        };
        proof {
            assert(terms_den(ts@)[i as int] == (t.0 as int, t.1.den()));
            lemma_terms_step(args, pt_den(pt@), terms_den(ts@), i as nat, s as int, x as int);
        }
        s = z;
        i += 1;
    }
    Some(s)
}

fn strides_at(Ghost(args): Ghost<Args>, ints: &[i64], pt: &[i64], ss: &[(u64, u64)]) -> (r: Option<
    i64,
>)
    requires
        args.ints == ints_den(ints@),
    ensures
        r matches Some(x) ==> sum_strides(args, pt_den(pt@), strides_den(ss@), ss@.len()) == Some(
            x as int,
        ),
{
    let mut s: i64 = 0;
    let mut i: usize = 0;
    assert(sum_strides(args, pt_den(pt@), strides_den(ss@), 0) == Some(0int)) by {
        reveal(sum_strides);
    }
    while i < ss.len()
        invariant
            i <= ss@.len(),
            args.ints == ints_den(ints@),
            sum_strides(args, pt_den(pt@), strides_den(ss@), i as nat) == Some(s as int),
        decreases ss@.len() - i,
    {
        let (d, p) = ss[i];
        let x = match var_at(Ghost(args), ints, pt, &VarData::Dim(d)) {
            Some(x) => x,
            None => return None,
        };
        let y = match var_at(Ghost(args), ints, pt, &VarData::Param(ParamIx(p))) {
            Some(y) => y,
            None => return None,
        };
        let z = match mul_add(s, x, y) {
            Some(z) => z,
            None => return None,
        };
        proof {
            assert(strides_den(ss@)[i as int] == (DimId(d as nat), ParamId(p as nat)));
            lemma_strides_step(
                args,
                pt_den(pt@),
                strides_den(ss@),
                i as nat,
                s as int,
                x as int,
                y as int,
            );
        }
        s = z;
        i += 1;
    }
    Some(s)
}

/// The value of a linear term under the parameters `ints`. The engine's check of staged facts uses
/// it too.
pub fn linear_ints(Ghost(args): Ghost<Args>, ints: &[i64], pt: &[i64], l: &LinearData) -> (r:
    Option<i64>)
    requires
        args.ints == ints_den(ints@),
    ensures
        r matches Some(x) ==> eval_linear(args, pt_den(pt@), l.den()) == Some(x as int),
{
    let a = match terms_at(Ghost(args), ints, pt, l.terms.as_slice()) {
        Some(a) => a,
        None => return None,
    };
    let b = match strides_at(Ghost(args), ints, pt, l.stride_terms.as_slice()) {
        Some(b) => b,
        None => return None,
    };
    assert(l.den().terms == terms_den(l.terms@) && l.den().stride_terms == strides_den(
        l.stride_terms@,
    ));
    match l.constant.checked_add(a) {
        Some(s) => s.checked_add(b),
        None => None,
    }
}

/// The value of a linear term at real arguments.
pub fn linear_at(args: &RealArgs, pt: &[i64], l: &LinearData) -> (r: Option<i64>)
    ensures
        r matches Some(x) ==> eval_linear(args.den(), pt_den(pt@), l.den()) == Some(x as int),
{
    linear_ints(Ghost(args.den()), args.ints.as_slice(), pt, l)
}

fn word_at(m: &ByteMemory, args: &RealArgs, pt: &[i64], w: &WordData) -> (r: Option<i64>)
    ensures
        r matches Some(x) ==> word_value(m.mem(), args.den(), pt_den(pt@), w.den()) == Some(
            x as int,
        ),
{
    if w.buffer.0 >= args.base.len() as u64 {
        return None;
    }
    let base = args.base[w.buffer.0 as usize];
    let i = match linear_ints(Ghost(args.den()), args.ints.as_slice(), pt, &w.index) {
        Some(i) => i,
        None => return None,
    };
    let k = kind_width(&w.kind);
    if base.offset > i64::MAX as u64 {
        return None;
    }
    let off = match mul_add(base.offset as i64, k as i64, i) {
        Some(o) => o,
        None => return None,
    };
    if off < 0 {
        return None;
    }
    let at = DeviceAddr { device: base.device, offset: off as u64 };
    assert(word_addr(args.den(), pt_den(pt@), w.den()) == Some(at.den()));
    m.word(at, w.kind)
}

/// The words a list denotes.
// verus-lint: allow(no-new-open-spec): part of den (a list field's denotation), unfolded with it
pub open spec fn words_den(ws: Seq<(i64, WordData)>) -> Seq<(int, Word)> {
    ws.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den()))
}

proof fn lemma_words_step(
    m: Mem,
    args: Args,
    pt: Point,
    ws: Seq<(int, Word)>,
    n: nat,
    s: int,
    x: int,
)
    requires
        n < ws.len(),
        sum_words(m, args, pt, ws, n) == Some(s),
        word_value(m, args, pt, ws[n as int].1) == Some(x),
    ensures
        sum_words(m, args, pt, ws, n + 1) == Some(s + ws[n as int].0 * x),
{
    reveal_with_fuel(sum_words, 2);
}

/// The weighted sum of words `ws` read from memory `m` at point `pt`; `None` when a word is unknown
/// or the sum leaves `i64`.
pub fn words_at(m: &ByteMemory, args: &RealArgs, pt: &[i64], ws: &[(i64, WordData)]) -> (r: Option<
    i64,
>)
    ensures
        r matches Some(x) ==> sum_words(m.mem(), args.den(), pt_den(pt@), words_den(ws@), ws@.len())
            == Some(x as int),
{
    let mut s: i64 = 0;
    let mut i: usize = 0;
    assert(sum_words(m.mem(), args.den(), pt_den(pt@), words_den(ws@), 0) == Some(0int)) by {
        reveal(sum_words);
    }
    while i < ws.len()
        invariant
            i <= ws@.len(),
            sum_words(m.mem(), args.den(), pt_den(pt@), words_den(ws@), i as nat) == Some(s as int),
        decreases ws@.len() - i,
    {
        let w = &ws[i];
        let x = match word_at(m, args, pt, &w.1) {
            Some(x) => x,
            None => return None,
        };
        let z = match mul_add(s, w.0, x) {
            Some(z) => z,
            None => return None,
        };
        proof {
            assert(words_den(ws@)[i as int] == (w.0 as int, w.1.den()));
            lemma_words_step(
                m.mem(),
                args.den(),
                pt_den(pt@),
                words_den(ws@),
                i as nat,
                s as int,
                x as int,
            );
        }
        s = z;
        i += 1;
    }
    Some(s)
}

/// The value of an affine term.
pub fn affine_at(m: &ByteMemory, args: &RealArgs, pt: &[i64], a: &AffineData) -> (r: Option<i64>)
    ensures
        r matches Some(x) ==> eval_affine(m.mem(), args.den(), pt_den(pt@), a.den()) == Some(
            x as int,
        ),
{
    let l = match linear_at(args, pt, &a.linear) {
        Some(l) => l,
        None => return None,
    };
    let w = match words_at(m, args, pt, a.words.as_slice()) {
        Some(w) => w,
        None => return None,
    };
    assert(a.den().words == words_den(a.words@));
    l.checked_add(w)
}

} // verus!
