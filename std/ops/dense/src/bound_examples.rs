//! What a proof can use of the operators' input bounds. This is a module of its own because Verus
//! gives each proof of a module whatever any other proof there uses, and the examples of the values
//! (`examples`) do not pass when lists of operators and bounds are in their module.
#[cfg(verus_keep_ghost)]
use crate::linear::Matmul;
#[cfg(verus_keep_ghost)]
use crate::norm::RmsNorm;
#[cfg(verus_keep_ghost)]
use crate::norm_plus_one::RmsNormPlusOne;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::Cons;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{bound_at, OpList, OpSpec, PortBound};
use vstd::prelude::*;

verus! {

/// **A proof can use the input bounds of the norms**: the second input of `rms-norm` is a weight of
/// at most `2^16`, that of `rms-norm-plus-one` a weight of at most `2^15`, and the first input of
/// each takes any value. The example is outside the operators' own modules, so an operator that hid
/// its bounds would not pass here.
pub proof fn example_norm_bounds()
    ensures
        RmsNorm::ports() == (
            seq![PortBound::Unlimited, PortBound::AtMost { exp: 16, case: "norm.weight_edge" }],
            None::<PortBound>,
        ),
        RmsNormPlusOne::ports() == (
            seq![
                PortBound::Unlimited,
                PortBound::AtMost { exp: 15, case: "norm_plus_one.weight_edge" },
            ],
            None::<PortBound>,
        ),
{
}

/// The same through a list of operators, which is what verified startup reads. An operator without
/// a bound says so of each input.
pub proof fn example_bounds_in_a_list()
    ensures
        <Cons<Matmul, Cons<RmsNorm, ()>> as OpList>::ports_at(1) matches Some(p) && bound_at(p, 0)
            == Some(PortBound::Unlimited) && bound_at(p, 1) == Some(
            PortBound::AtMost { exp: 16, case: "norm.weight_edge" },
        ) && bound_at(p, 2) is None,
        Matmul::ports().0 =~= seq![PortBound::Unlimited, PortBound::Unlimited]
            && Matmul::ports().1 is None,
{
    assert(<Cons<RmsNorm, ()> as OpList>::ports_at(0) == Some(RmsNorm::ports()));
    assert(<Cons<Matmul, Cons<RmsNorm, ()>> as OpList>::ports_at(1) == Some(RmsNorm::ports()));
}

} // verus!
