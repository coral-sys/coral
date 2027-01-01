//! **The kernels of this crate's four deployments, made up** ([`OneKernels`]): the lookup and the
//! sampler of each, declared as its plan runs them, in the plan's own numbers, for the parameters
//! that the plan has. No device has them and nothing is trusted of them: they are what the
//! libraries of this crate name, so that the plan verifier asks for a declaration here as it does
//! of a real card.
//!
//! An example's contracts are declared from the deployment that the example's own `data` makes,
//! never from the one that is checked: a contract that is changed is not declared. [`origins`] says
//! which contracts have a declaration; an upload, a copy and a host's work have none, and need
//! none.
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

/// A deployment of this crate.
#[derive(Clone, Copy)]
pub enum Example {
    /// The token example.
    Token,
    /// The one whose lookup may take its word on the GPU.
    Fed,
    /// The one with a draft token.
    Draft,
    /// The one that the servers' plan builder makes.
    Built,
}

impl Example {
    /// The name of its kernels.
    fn name(self) -> &'static str {
        match self {
            Example::Token => "token",
            Example::Fed => "fed",
            Example::Draft => "guess",
            Example::Built => "built",
        }
    }

    /// The example whose kernels have this name.
    fn named(name: &str) -> (r: Option<Example>)
        ensures
            r is Some ==> name@ == "token"@ || name@ == "fed"@ || name@ == "guess"@ || name@
                == "built"@,
    {
        if same_text(name, "token") {
            Some(Example::Token)
        } else if same_text(name, "fed") {
            Some(Example::Fed)
        } else if same_text(name, "guess") {
            Some(Example::Draft)
        } else if same_text(name, "built") {
            Some(Example::Built)
        } else {
            None
        }
    }

    /// Its plan data.
    fn deployment(self) -> DeploymentData {
        match self {
            Example::Token => crate::data::deployment(),
            Example::Fed => crate::fed::data::deployment(),
            Example::Draft => crate::draft::data::deployment(),
            Example::Built => crate::built::data::deployment(),
        }
    }

    /// The plan that runs both kernels, and the lookup's contract; the sampler's is the next.
    fn runs_at(self) -> (usize, usize) {
        match self {
            Example::Built => (crate::built::plan_numbers::TOKEN_PLAN, 0),
            _ => (crate::plan_numbers::TOKEN_PLAN, 4),
        }
    }
}

/// These words, each of which the kernel hangs on.
fn words_of(own: &[u64]) -> (r: Vec<Option<u64>>) {
    let mut r = vec![];
    let mut n: usize = 0;
    while n < own.len()
        decreases own.len() - n,
    {
        r.push(Some(own[n]));
        n += 1;
    }
    r
}

/// The declared operators: those of the plan, by its numbers.
fn ops_of(specs: &[RegisteredSpec]) -> (r: Vec<DeclaredOp>) {
    let mut r = vec![];
    let mut n: usize = 0;
    while n < specs.len()
        decreases specs.len() - n,
    {
        r.push(
            DeclaredOp { id: specs[n].id.clone(), words: words_of(specs[n].attributes.as_slice()) },
        );
        n += 1;
    }
    r
}

/// The declared formats: those of the plan, by its numbers.
fn codecs_of(specs: &[RegisteredSpec]) -> (r: Vec<(u64, RegisteredSpec)>) {
    let mut r = vec![];
    let mut n: usize = 0;
    while n < specs.len()
        decreases specs.len() - n,
    {
        r.push(
            (
                n as u64,
                RegisteredSpec { id: specs[n].id.clone(), attributes: specs[n].attributes.clone() },
            ),
        );
        n += 1;
    }
    r
}

/// The declared buffers: those of the plan `f`, by its numbers, each on the device that it has
/// there. No length is told, so no two may lie in one buffer.
fn roles_of(f: &FrameData) -> (r: Option<Vec<RoleData>>) {
    let mut r = vec![];
    let mut n: usize = 0;
    while n < f.buffers.len()
        decreases f.buffers.len() - n,
    {
        let alloc = f.buffers[n].alloc;
        if alloc >= f.allocs.len() as u64 {
            return None;
        }
        r.push(
            RoleData {
                bytes: None,
                rank: f.allocs[alloc as usize].device,
                align: 1,
                scratch: false,
            },
        );
        n += 1;
    }
    Some(r)
}

/// **The lookup and the sampler of each example.**
pub struct OneKernels;

impl KernelDeclarations for OneKernels {
    fn target() -> &'static str {
        proof {
            assert(Self::is_target("cpu"@));
        }
        "cpu"
    }

    closed spec fn is_target(t: Seq<char>) -> bool {
        t == "cpu"@
    }

    /// An answer is for the lookup or the sampler of an example, which have no sizes.
    closed spec fn answered(name: Seq<char>, row: u64, args: Seq<i64>, x: DeclaredKernel) -> bool {
        (name == "token"@ || name == "fed"@ || name == "guess"@ || name == "built"@) && row < 2
            && args.len() == 0
    }

    /// Row 0 is the lookup, row 1 the sampler. They have no sizes.
    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        let of = Example::named(name)?;
        let (d, (plan, first)) = (of.deployment(), of.runs_at());
        if !args.is_empty() || row >= 2 || first >= 8 {
            return None;
        }
        let at = first + row as usize;
        if at >= d.contracts.len() || plan >= d.plans.len() {
            return None;
        }
        let frame = &d.plans[plan].frame;
        Some(
            DeclaredKernel {
                contract: d.contracts[at].clone(),
                ops: ops_of(d.policy.ops.as_slice()),
                codecs: codecs_of(d.policy.codecs.as_slice()),
                params: frame.params.clone(),
                roles: roles_of(frame)?,
                places: vec![],
                masked: vec![],
            },
        )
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

/// The numbers from 0, as many as `n`.
fn numbers(n: usize) -> (r: Vec<u64>) {
    let mut r = vec![];
    let mut i: usize = 0;
    while i < n
        decreases n - i,
    {
        r.push(i as u64);
        i += 1;
    }
    r
}

/// The numbers from 0, each beside itself.
fn pairs(n: usize) -> (r: Vec<(u64, u64)>) {
    let mut r = vec![];
    let mut i: usize = 0;
    while i < n
        decreases n - i,
    {
        r.push((i as u64, i as u64));
        i += 1;
    }
    r
}

/// Where the contract of row `variant` of `of`'s kernels comes from, with every number as the plan
/// has it.
fn origin(of: Example, variant: u64, d: &DeploymentData, frame: &FrameData) -> (r: OriginData) {
    let mut places = vec![];
    let mut b: usize = 0;
    while b < frame.buffers.len()
        decreases frame.buffers.len() - b,
    {
        places.push(
            RolePlace {
                buffer: BufferIx(b as u64),
                at: LinearData { constant: 0, terms: vec![], stride_terms: vec![] },
            },
        );
        b += 1;
    }
    let mut params = vec![];
    let mut p: usize = 0;
    while p < frame.params.len()
        decreases frame.params.len() - p,
    {
        params.push(ParamIx(p as u64));
        p += 1;
    }
    OriginData {
        name: of.name().to_string(),
        variant,
        args: vec![],
        places,
        params,
        ops: numbers(d.policy.ops.len()),
        codecs: pairs(d.policy.codecs.len()),
        cards: pairs(d.devices.len()),
        values: true,
        join: None,
    }
}

/// **Where each contract of the example comes from**, by its number.
pub fn origins(of: Example) -> (r: Vec<Option<OriginData>>) {
    let (d, (plan, first)) = (of.deployment(), of.runs_at());
    let mut r = vec![];
    let mut at: usize = 0;
    while at < d.contracts.len()
        decreases d.contracts.len() - at,
    {
        let of_device = at >= first && at - first < 2 && plan < d.plans.len();
        r.push(
            if of_device {
                Some(origin(of, (at - first) as u64, &d, &d.plans[plan].frame))
            } else {
                None
            },
        );
        at += 1;
    }
    r
}

} // verus!
