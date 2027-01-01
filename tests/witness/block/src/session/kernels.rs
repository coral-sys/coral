//! **What this deployment's target declares of its kernels** ([`BlockKernels`]): one kernel, which
//! runs a round. It is made up: nobody wrote its code, and nothing here is evidence for a real one.
//!
//! The copies need no declaration, since the plan verifier checks their form, and what the host
//! does is proved code. So contract 2 alone has an origin ([`origins`]).
use super::data::round_rows;
use super::parts::round;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::plugin::kernels::{
    DeclaredKernel, DeclaredOp, KernelDeclarations, RoleData, PartAsked,
};
use coral_graph_ir::plugin::text::same_text;
use coral_plan_devices::contract_bytes::placed::{OriginData, RolePlace};
use vstd::prelude::*;

verus! {

/// The kernels of the block deployment's target.
pub struct BlockKernels;

/// The name of the kernel that runs a round.
pub fn round_name() -> (r: &'static str)
    ensures
        r@ == "round"@,
{
    "round"
}

/// A buffer of the kernel with `bytes` that it may touch.
fn role(bytes: u64) -> RoleData {
    RoleData { bytes: Some(bytes), rank: 0, align: 4, scratch: false }
}

/// An op of the deployment as the kernel's own.
fn own_op(spec: &RegisteredSpec) -> DeclaredOp {
    let mut words: Vec<Option<u64>> = Vec::new();
    let mut i: usize = 0;
    while i < spec.attributes.len()
        decreases spec.attributes@.len() - i,
    {
        words.push(Some(spec.attributes[i]));
        i += 1;
    }
    DeclaredOp { id: spec.id.clone(), words }
}

/// **What is declared of the round's kernel**, by numbers of its own: the weight, the prompt and
/// the blocks are its buffers 0 to 2, and the ids, the logits and the block its operators 0 to 2.
/// It takes one row with one word, a block from the round before or none, and one request slot.
fn round_kernel() -> DeclaredKernel {
    let (ids, logits, block, codecs) = round_rows();
    DeclaredKernel {
        contract: round(0, (0, 1, 2)),
        ops: vec![own_op(&ids), own_op(&logits), own_op(&block)],
        codecs,
        params: vec![(1, 1), (1, 1), (0, 1), (0, 0)],
        roles: vec![role(24), role(4), role(8)],
        places: vec![],
        masked: vec![],
    }
}

impl KernelDeclarations for BlockKernels {
    fn target() -> &'static str {
        proof {
            assert(Self::is_target("cpu"@));
        }
        "cpu"
    }

    closed spec fn is_target(t: Seq<char>) -> bool {
        t == "cpu"@
    }

    /// An answer is for the round's kernel, row 0, which has no sizes.
    closed spec fn answered(name: Seq<char>, row: u64, args: Seq<i64>, x: DeclaredKernel) -> bool {
        name == "round"@ && row == 0 && args.len() == 0
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        if same_text(name, round_name()) && row == 0 && args.is_empty() {
            Some(round_kernel())
        } else {
            None
        }
    }

    /// No answer.
    // verus-lint: allow(bytes): a digest is bytes
    closed spec fn program_answered(
        parts: Seq<PartAsked>,
        inner: Seq<bool>,
        digest: Seq<u8>,
    ) -> bool {
        false
    }

    fn program(_parts: &[PartAsked], _inner: &[bool]) -> Option<Vec<u8>> {
        None
    }
}

/// Buffer `b` of the plan, from its first byte.
fn first_byte(b: u64) -> RolePlace {
    RolePlace {
        buffer: BufferIx(b),
        at: LinearData { constant: 0, terms: vec![], stride_terms: vec![] },
    }
}

/// **Where each contract of the deployment comes from**: the round's kernel from its declaration,
/// and nothing is said of the others.
pub fn origins() -> Vec<Option<OriginData>> {
    let round = OriginData {
        name: round_name().to_string(),
        variant: 0,
        args: vec![],
        places: vec![first_byte(0), first_byte(1), first_byte(2)],
        params: vec![ParamIx(0), ParamIx(1), ParamIx(2), ParamIx(3)],
        ops: vec![1, 3, 4],
        codecs: vec![(0, 0), (1, 1)],
        cards: vec![(0, 1)],
        values: true,
        join: None,
    };
    vec![None, None, Some(round), None, None, None, None]
}

} // verus!
