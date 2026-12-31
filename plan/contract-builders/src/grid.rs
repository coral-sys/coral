//! The numbers of a launch's grid: quotients rounded down, a number that is held against a need,
//! and the threads of a block.
use crate::contract::{Builder, LaunchBuild};
use crate::ids::PickedSize;
use crate::num::*;
use crate::said::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// A size of a tensor map that a text works out: a constant of 1 or more. Where only the launch
/// knows a size the text says 0 itself, and no sum may come to it.
pub fn map_size<X: IntoNum>(x: X) -> (r: Num)
    ensures
        r.ok() ==> exists|n: int| n > 0 && #[trigger] always(x, n) && always(r, n),
{
    proof {
        reveal(always::<usize>);
    }
    let r = num(x);
    match r.size() {
        Some(0) => refused("a tensor map has a size of 0"),
        Some(n) => {
            assert(always(r, n as int));
            assert(always(x, n as int)) by {
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    x.val(m, args, pt) == Some(n as int) by {
                    assert(r.says(m, args, pt) == x.val(m, args, pt));
                }
            }
            r
        },
        None => if r.why().is_some() {
            r
        } else {
            refused("a size of a tensor map is a constant of 0 or more")
        },
    }
}

/// `a / b` of two constants, rounded down.
pub fn div_floor<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Num)
    ensures
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == match (a.val(m, args, pt), b.val(m, args, pt)) {
                (Some(x), Some(y)) if y > 0 => Some(x / y),
                _ => None,
            },
{
    let (x, y) = (a.num(), b.num());
    match (x.constant(), y.constant()) {
        (Some(n), Some(d)) if n >= 0 && d > 0 => {
            let q = n as u64 / d as u64;
            if q as u128 <= usize::MAX as u128 {
                let r = (q as usize).num();
                proof {
                    assert forall|m: Mem, args: Args, pt: Point| r.ok() implies #[trigger] r.says(
                        m,
                        args,
                        pt,
                    ) == match (a.val(m, args, pt), b.val(m, args, pt)) {
                        (Some(x), Some(y)) if y > 0 => Some(x / y),
                        _ => None,
                    } by {
                        assert(x.says(m, args, pt) == Some(n as int) && y.says(m, args, pt) == Some(
                            d as int,
                        ));
                        assert((q as usize).val(m, args, pt) == Some(n as int / d as int));
                    }
                }
                r
            } else {
                refused("a size of the contract does not fit 64 bits")
            }
        },
        _ => refused("only constants of 0 or more are divided, and not by 0"),
    }
}

/// `n` is no less than `need`, and at most `more` over it.
pub closed spec fn held_to<B: IntoNum, C: IntoNum>(n: PickedSize, need: B, more: C) -> bool {
    exists|x: int, y: int| #[trigger]
        always(need, x) && #[trigger] always(more, y) && x <= n.value() <= x + y
}

/// `n`, which the caller picks, no less than `need` and at most `more` over it.
pub fn within<B: IntoNum, C: IntoNum>(n: PickedSize, need: B, more: C) -> (r: Num)
    ensures
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == Some(n.value()),
        r.ok() ==> held_to(n, need, more),
{
    let ghost (need_, more_) = (need, more);
    let (picked, need, more) = (n.n.num(), need.num(), more.num());
    match (picked.constant(), need.constant(), more.constant()) {
        (Some(x), Some(least), Some(over)) => {
            if x < least {
                return refused("fewer blocks than the launch needs");
            }
            if x as i128 - least as i128 > over as i128 {
                return refused("more blocks over the need than the contract allows");
            }
            proof {
                reveal(always::<usize>);
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    need_.val(m, args, pt) == Some(least as int) by {
                    assert(need.says(m, args, pt) == need_.val(m, args, pt));
                }
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    more_.val(m, args, pt) == Some(over as int) by {
                    assert(more.says(m, args, pt) == more_.val(m, args, pt));
                }
                assert(always(need_, least as int) && always(more_, over as int));
                let (m, args, pt) = (arbitrary::<Mem>(), arbitrary::<Args>(), arbitrary::<Point>());
                assert(picked.says(m, args, pt) == Some(x as int));
                assert(picked.says(m, args, pt) == n.n.val(m, args, pt));
            }
            picked
        },
        _ => refused("a number of blocks is a constant"),
    }
}

impl Builder {
    /// The size `name` that the caller picks: no count of rows and no fact.
    pub fn size(&mut self, name: &'static str) -> (r: PickedSize)
        ensures
            final(self).ok() ==> old(self).ok() && exists|n: usize|
                n == r.value() && #[trigger] is_size(n, name, final(self).said()),
            final(self).said() == (Said {
                names: old(self).said().names.push(name),
                ..old(self).said()
            }),
    {
        proof {
            reveal(always::<usize>);
            reveal(is_size);
        }
        let at = self.names.len();
        self.names.push(name);
        let n = if at < self.asked.sizes.len() {
            self.asked.sizes[at]
        } else {
            self.refuse("the caller gives fewer sizes than the header has");
            0
        };
        proof {
            let s = self.said();
            if self.ok() {
                assert(s.names[at as int]@ == name@ && s.sizes[at as int] == n);
                assert(is_size(n, name, s));
            }
        }
        let r = PickedSize { n };
        self.picked.push(r);
        proof {
            if self.ok() {
                assert(is_size(n, name, self.said()));
            }
        }
        r
    }

    /// The threads of a block of `build`.
    pub fn threads(&mut self, build: &LaunchBuild) -> (r: usize)
        ensures
            build.block matches Some(b) ==> r == b.0,
            final(self).ok() ==> old(self).ok() && build.block is Some,
            final(self).said() == old(self).said(),
    {
        match build.block {
            Some((x, _, _)) => x,
            None => {
                self.refuse("a call of a library has no block");
                0
            },
        }
    }
}

} // verus!
