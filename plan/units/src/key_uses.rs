//! **Which uses the key of a port can have** ([`find_port_uses`]): the step's own positions, those
//! from before it, a value fed or kept, and so on (`key_forms::Use`). A port whose key is that of a
//! position is of the first two at once, unless it is seen to leave the token's own position out.
//! What a use is, and what a stage has to hold for it, is said in `key_forms`.
use crate::key_forms::*;
use crate::key_ranges::check_by_number;
use coral_plan_ir::data::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The entries of `r` are the uses that the key `(g, x)` is of.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the check of a stage reveals it
pub(crate) open spec fn key_uses(b: Binding, g: Affine, x: Affine, r: StageUses) -> bool {
    forall|w: Use| #[trigger] r.at(w) == names_step_as(b, g, x, w)
}

/// Each use at which port `p` may read its node (`port_step_as`) is an entry of `r`.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the check of a stage reveals it
pub(crate) open spec fn port_uses(k: KernelContract, b: Binding, p: int, r: StageUses) -> bool {
    forall|w: Use| #[trigger] port_step_as(k, b, p, w) ==> r.at(w)
}

/// Which uses the key `(g, x)` is of.
pub(crate) fn find_key_uses(g: &AffineData, x: &AffineData, b: Ghost<Binding>) -> (r: StageUses)
    ensures
        key_uses(b@, g.den(), x.den(), r),
{
    proof {
        reveal(key_uses);
    }
    let token = check_by_number(g, x);
    let place = token_word_x(g) && token_word_x(x);
    StageUses {
        batch_token: token || place,
        pick: check_is_constant(g, -2) && !token,
        load: check_is_constant(g, -1),
        kept: check_is_variable(g, &VarData::Dim(3)) || check_is_param(g),
        older: false,
        back: check_is_constant(g, -3),
        past: check_is_constant(g, 0),
        feed: check_is_constant(g, -4),
        value: value_kind(g).is_some(),
    }
}

/// `leaves_own_out`, soundly.
fn check_leaves_own_out(t: &TargetData, members: &AffineData) -> (r: bool)
    ensures
        r ==> leaves_own_out(t.den(), members.den()),
{
    check_is_variable(&t.group, &VarData::Dim(3)) && matches!(find_block_size(&t.index), Some(1))
        && check_before_own(members)
}

/// A port that leaves the token's own position out has the key of a position.
proof fn lemma_leaves_own_out(b: Binding, t: TargetName, members: Affine)
    ensures
        leaves_own_out(t, members) ==> names_step_as(b, t.group, t.index, Use::Kept),
{
}

/// The uses `r` have each that `port_step_as` says of port `p`, where `base` are its key's and
/// `older` says that it was seen to leave the token's own position out.
proof fn lemma_port_uses(
    k: KernelContract,
    b: Binding,
    p: int,
    base: StageUses,
    older: bool,
    r: StageUses,
)
    requires
        key_uses(b, b.inputs[p].group, b.inputs[p].index, base),
        own_seen(k, b, p, older),
        r == (StageUses { older: older || base.kept, kept: base.kept && !older, ..base }),
    ensures
        port_uses(k, b, p, r),
{
    reveal(key_uses);
    reveal(own_seen);
    reveal(port_uses);
    let t = b.inputs[p];
    lemma_leaves_own_out(b, t, k.inputs[p].members);
    assert(base.at(Use::Kept) == names_step_as(b, t.group, t.index, Use::Kept));
    assert forall|w: Use| #[trigger] port_step_as(k, b, p, w) implies r.at(w) by {
        assert(base.at(w) == names_step_as(b, t.group, t.index, w));
    }
}

/// `older` is seen of port `p` only where it leaves the token's own position out.
#[verifier::opaque]
spec fn own_seen(k: KernelContract, b: Binding, p: int, older: bool) -> bool {
    older ==> leaves_own_out(b.inputs[p], k.inputs[p].members)
}

/// Whether port `p` is seen to leave the token's own position out.
fn check_own_left_out(k: &ContractData, b: &BindingData, p: usize) -> (r: bool)
    requires
        p < b.inputs@.len(),
    ensures
        own_seen(k.den(), b.den(), p as int, r),
{
    proof {
        reveal(own_seen);
        reveal(ContractData::den);
    }
    p < k.inputs.len() && check_leaves_own_out(&b.inputs[p], &k.inputs[p].members)
}

/// The uses by which port `p` may read its node: all that `port_step_as` says, and where the port
/// is not seen to leave the token's own position out, both uses of a position.
pub(crate) fn find_port_uses(k: &ContractData, b: &BindingData, p: usize) -> (r: StageUses)
    requires
        p < b.inputs@.len(),
    ensures
        port_uses(k.den(), b.den(), p as int, r),
{
    let t = &b.inputs[p];
    let ghost db = b.den();
    assert(db.inputs[p as int] == t.den());
    let base = find_key_uses(&t.group, &t.index, Ghost(db));
    let older = check_own_left_out(k, b, p);
    let mut r = base;
    r.older = older || base.kept;
    r.kept = base.kept && !older;
    proof {
        lemma_port_uses(k.den(), db, p as int, base, older, r);
    }
    r
}

} // verus!
