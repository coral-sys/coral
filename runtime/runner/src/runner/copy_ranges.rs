//! **Which bytes a copy moves**: the source and destination ranges of an upload or a readback, from
//! its launch in the plan and the record's arguments. The builder of a record names them in its
//! list (`EventWork`), and the backend's call for them is the launch's own call (`packs` with
//! `copy_sent`). For a copy whose ranges depend only on the bases, `kept_copy` gives the same
//! ranges without evaluating the launch again.
use coral_runtime_plugin::plugin::backend::{DevRange, PackIn};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, pack_denotation, packs};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::resolve::three_sent;
use coral_runtime_plugin::plugin::resolve::{resolve_three, ResolvedWord};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Launch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::launches_on;
use vstd::prelude::*;

verus! {

/// Exactly one launch of `x` is on device `dev`, and its call is a copy of `from` onto `to` under
/// its own code, at every memory.
#[verifier::opaque]
pub open spec fn copies(x: PackIn, dev: DeviceId, from: DevRange, to: DevRange) -> bool {
    let (ls, args) = pack_denotation(x);
    let on = launches_on(ls, dev);
    on.len() == 1 && forall|m: Mem| #[trigger]
        packs(ls, dev, args, m, seq![copy_sent(ls[on[0]].digest, seq![(from, to)])])
}

/// Reads the words as a copy's: two addresses and a byte count of at least 1, passed in 8 bytes.
fn as_copy(c: &[ResolvedWord; 3]) -> (r: Option<(DevRange, DevRange)>)
    ensures
        r matches Some(x) ==> x.0.len() == x.1.len() && x.0.len() >= 1 && forall|l: Launch|
         #[trigger]
            three_sent(l, *c) == copy_sent(l.digest, seq![x]),
{
    match (&c[0], &c[1], &c[2]) {
        (
            ResolvedWord::Ptr { device: a, offset: x },
            ResolvedWord::Ptr { device: b, offset: y },
            ResolvedWord::Scalar { value, width },
        ) => {
            if *width != 8 || *value < 1 || *value > u64::MAX as i128 {
                return None;
            }
            let n = *value as u64;
            let (from, to) = (DevRange::new(*a, *x, n), DevRange::new(*b, *y, n));
            assert forall|l: Launch| #[trigger]
                three_sent(l, *c) == copy_sent(l.digest, seq![(from, to)]) by {
                reveal(copy_sent);
                let (t, s) = (three_sent(l, *c), copy_sent(l.digest, seq![(from, to)]));
                assert(t.words.len() == 3 && s.words.len() == 3);
                assert(from.addr().offset == *x && to.addr().offset == *y);
                assert(t.words =~= s.words);
                assert(t.grid =~= s.grid);
                assert(t.block =~= s.block);
            }
            Some((from, to))
        },
        _ => None,
    }
}

/// **The source and destination of a copy event** on device `dev`, at the record's arguments.
/// `None`: its launches on that device are not a single copy, there is no byte to move, or a term
/// of the copy has no value at the arguments. In a plan that passed the copy check no term of a
/// copy reads a memory word, so a copy with a byte to move has its ranges.
pub fn copy_ranges(x: &PackIn, dev: u64) -> (r: Option<(DevRange, DevRange)>)
    ensures
        r matches Some((from, to)) ==> copies(*x, DeviceId(dev as nat), from, to) && from.len()
            == to.len() && from.len() >= 1,
{
    // A copy is alone on its device, has three words and names no communicator. Any other launch is
    // no copy.
    let (k, w) = resolve_three(x, dev)?;
    let r = as_copy(&w)?;
    proof {
        reveal(copies);
        let (ls, args) = pack_denotation(*x);
        let (d, l) = (DeviceId(dev as nat), ls[k as int]);
        assert(launches_on(ls, d)[0] == k as int);
        assert forall|m: Mem| #[trigger]
            packs(ls, d, args, m, seq![copy_sent(l.digest, seq![(r.0, r.1)])]) by {
            assert(three_sent(l, w) == copy_sent(l.digest, seq![r]));
            assert(packs(ls, d, args, m, seq![three_sent(l, w)]));
        }
    }
    Some(r)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData, VarData};
    use coral_plan_ir::ids::{BufferIx, ParamIx};
    use coral_runtime_plugin::plugin::backend::InvocationFrame;

    fn affine_term(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
        AffineData {
            linear: LinearData {
                constant,
                terms,
                stride_terms: vec![],
            },
            words: vec![],
        }
    }

    /// A copy of `4 * p0 + 8` bytes from byte 16 of buffer 0 (host 0, at 1,000) to buffer 1 (device
    /// 1, at 5,000).
    fn copy() -> LaunchData {
        let ptr = |b, at| ArgData::Ptr {
            buffer: BufferIx(b),
            offset: affine_term(at, vec![]),
        };
        LaunchData {
            kernel: 0,
            rank: 0,
            device: 1,
            digest: vec![7; 32],
            grid: vec![],
            block: vec![],
            peer: Some(0),
            args: vec![
                ptr(0, 16),
                ptr(1, 0),
                ArgData::Scalar {
                    value: affine_term(8, vec![(4, VarData::Param(ParamIx(0)))]),
                    width: 8,
                },
            ],
            comm: None,
        }
    }

    /// The ranges with the parameter at `p`, as (device, first byte, bytes).
    fn ranges(ls: &[LaunchData], p: i64) -> Option<[(u64, u64, u64); 2]> {
        let frame = InvocationFrame {
            bases: vec![(0, 0, 1000), (1, 1, 5000)],
            params: vec![(0, p)],
        };
        let (from, to) = copy_ranges(
            &PackIn {
                launches: ls,
                frame: &frame,
            },
            1,
        )?;
        Some([&from, &to].map(|r| (r.device_id(), r.base_addr(), r.length())))
    }

    #[test]
    fn a_copy_moves_what_its_launch_says() {
        assert_eq!(ranges(&[copy()], 3), Some([(0, 1016, 20), (1, 5000, 20)]));
        assert_eq!(ranges(&[copy()], 10), Some([(0, 1016, 48), (1, 5000, 48)]));
    }

    #[test]
    fn what_is_no_copy_has_no_ranges() {
        // No byte to move, two launches, none on the device, a fourth word, a count in 4 bytes, a
        // grid, a communicator, a missing base.
        assert_eq!(ranges(&[copy()], -2), None);
        assert_eq!(ranges(&[copy(), copy()], 3), None);
        assert_eq!(
            ranges(
                &[LaunchData {
                    device: 2,
                    ..copy()
                }],
                3
            ),
            None
        );
        let mut l = copy();
        l.args.push(ArgData::Null);
        assert_eq!(ranges(&[l], 3), None);
        let mut l = copy();
        l.args[2] = ArgData::Scalar {
            value: affine_term(8, vec![]),
            width: 4,
        };
        assert_eq!(ranges(&[l], 3), None);
        assert_eq!(
            ranges(
                &[LaunchData {
                    grid: vec![affine_term(1, vec![])],
                    ..copy()
                }],
                3
            ),
            None
        );
        assert_eq!(
            ranges(
                &[LaunchData {
                    comm: Some(0),
                    ..copy()
                }],
                3
            ),
            None
        );
        let mut l = copy();
        l.args[1] = ArgData::Ptr {
            buffer: BufferIx(9),
            offset: affine_term(0, vec![]),
        };
        assert_eq!(ranges(&[l], 3), None);
    }
}
