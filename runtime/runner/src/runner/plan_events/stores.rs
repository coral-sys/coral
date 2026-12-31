//! **Where a host fill stores** (`fill_stores`, once a fill when a plan is opened): some write unit
//! of the event lies in the host buffer that the list takes for it, and none lies in another host
//! buffer. The list takes the buffer from the cells of the event's write views, but the core's "the
//! event writes buffer `b`" speaks of their write units. Without this a listed fill might store
//! nothing in its buffer, so that its upload read bytes that nobody wrote, or store in a second one
//! that no list names.
use super::*;

verus! {

/// Write unit `k` of view `i` of `vs` lies in host buffer `b`.
spec fn unit_in(vs: Seq<ViewData>, i: int, k: int, b: u64) -> bool {
    0 <= i < vs.len() && 0 <= k < vs[i].write_units@.len() && vs[i].write_units@[k].buffer.0 == b
}

/// **The write views `vs` store in host buffer `b`, and in no other host buffer.**
#[verifier::opaque]
pub closed spec fn stores_in(d: DeploymentData, f: FrameData, vs: Seq<ViewData>, b: u64) -> bool {
    &&& exists|i: int, k: int| #[trigger] unit_in(vs, i, k, b)
    &&& forall|i: int, k: int|
        0 <= i < vs.len() && 0 <= k < vs[i].write_units@.len() && host_buffer(
            d,
            f,
            #[trigger] vs[i].write_units@[k].buffer.0,
        ) ==> vs[i].write_units@[k].buffer.0 == b
}

/// Whether the write views `vs` store in host buffer `b` (the first), and whether in another host
/// buffer (the second).
pub fn fill_stores(d: &DeploymentData, f: &FrameData, vs: &[ViewData], b: u64) -> (r: (bool, bool))
    ensures
        r.0 && !r.1 ==> stores_in(*d, *f, vs@, b),
{
    let (mut here, mut other) = (false, false);
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            here ==> exists|i2: int, k2: int| #[trigger] unit_in(vs@, i2, k2, b),
            !other ==> forall|i2: int, k2: int|
                0 <= i2 < i && 0 <= k2 < vs@[i2].write_units@.len() && host_buffer(
                    *d,
                    *f,
                    #[trigger] vs@[i2].write_units@[k2].buffer.0,
                ) ==> vs@[i2].write_units@[k2].buffer.0 == b,
        decreases vs@.len() - i,
    {
        let us = &vs[i].write_units;
        let mut k: usize = 0;
        while k < us.len()
            invariant
                i < vs@.len(),
                *us == vs@[i as int].write_units,
                k <= us@.len(),
                here ==> exists|i2: int, k2: int| #[trigger] unit_in(vs@, i2, k2, b),
                !other ==> forall|i2: int, k2: int|
                    0 <= i2 < i && 0 <= k2 < vs@[i2].write_units@.len() && host_buffer(
                        *d,
                        *f,
                        #[trigger] vs@[i2].write_units@[k2].buffer.0,
                    ) ==> vs@[i2].write_units@[k2].buffer.0 == b,
                !other ==> forall|k2: int|
                    0 <= k2 < k && host_buffer(
                        *d,
                        *f,
                        #[trigger] vs@[i as int].write_units@[k2].buffer.0,
                    ) ==> vs@[i as int].write_units@[k2].buffer.0 == b,
            decreases us@.len() - k,
        {
            let c = us[k].buffer.0;
            if c == b {
                proof {
                    assert(unit_in(vs@, i as int, k as int, b));
                }
                here = true;
            } else if check_host_buffer(d, f, c) {
                other = true;
            }
            k += 1;
        }
        i += 1;
    }
    proof {
        reveal(stores_in);
    }
    (here, other)
}

} // verus!
