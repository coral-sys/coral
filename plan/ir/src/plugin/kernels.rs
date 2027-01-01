//! **The kernels of a target, declared apart from every plan** ([`KernelDeclarations`]). A root
//! names them as the last part of its library ([`NamesKernels`]).
use super::library::Plugins;
use coral_graph_ir::data::*;
use crate::data::*;
use vstd::prelude::*;

verus! {

/// A buffer of a declared kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RoleData {
    /// The bytes that the kernel may touch in it, from its first byte. `None`: their number depends
    /// on a parameter, as a page pool's does, and then no other buffer of the kernel may lie in the
    /// same buffer of the plan, unless both are only read and the contract's cells show that they
    /// share no byte.
    pub bytes: Option<u64>,
    /// The declaration's rank on whose device it lies.
    pub rank: u64,
    /// What the byte at which it begins must divide by; at least 1.
    pub align: u64,
    /// It holds no value before the launch or after it.
    pub scratch: bool,
}

/// An operator of a declared kernel.
pub struct DeclaredOp {
    /// Its registered id.
    pub id: String,
    /// Its attribute words; `None` for one that the kernel does the same for, whatever it is.
    pub words: Vec<Option<u64>>,
}

/// **What a target declares of one kernel, one row and sizes**: the whole contract, with numbers of
/// its own. Buffers, parameters, operators, formats, and ranks with their devices are counted
/// from 0.
pub struct DeclaredKernel {
    /// The contract. A position is told from the first byte of its own buffer.
    pub contract: ContractData,
    /// Its operators, by its own numbers.
    pub ops: Vec<DeclaredOp>,
    /// Its number formats, each with its own number, by id and words.
    pub codecs: Vec<(u64, RegisteredSpec)>,
    /// The legal range of each parameter, by its own number: the least and the largest value.
    pub params: Vec<(i64, i64)>,
    /// Its buffers, by its own numbers.
    pub roles: Vec<RoleData>,
    /// The inputs whose numbers say where the kernel puts other rows of a call; none for most
    /// kernels.
    pub places: Vec<u64>,
    /// The cells that a launch of it loads and that count for nothing. Each has to be one that an
    /// event of the contract reads.
    pub masked: Vec<ViewData>,
}

/// **One part of a merged unit, as a target is asked for the unit's program**: the kernel that is
/// declared, and how it is wired to the other parts.
pub struct PartAsked {
    /// The kernel.
    pub name: String,
    /// Its row.
    pub row: u64,
    /// Its sizes.
    pub args: Vec<i64>,
    /// For each buffer of its declaration which buffer of the unit it is, and the byte there at
    /// which it begins. The buffers of a unit are counted from 0 over all its parts, so two parts
    /// that name one share it.
    pub wires: Vec<(u64, i64)>,
    /// For each parameter of its declaration the plan's.
    pub params: Vec<u64>,
}

/// **The kernels that a target has.** Plain Rust behind it, trusted (assumption
/// `kernel-declarations`): what is trusted of a kernel is that it does what is declared here, for
/// every row and size that has a declaration. A plan is asked for its contract and never the other
/// way round. The type itself holds nothing, and several threads may ask it.
pub trait KernelDeclarations: Sized + Send + Sync + 'static {
    /// The backend string of its devices, for example `hip:gfx90a:64`.
    fn target() -> (r: &'static str)
        ensures
            Self::is_target(r@),
    ;

    /// `t` is an answer of `target`.
    spec fn is_target(t: Seq<char>) -> bool;

    /// **`x` is an answer of `declared`** for the kernel `name`, the row and the sizes. A target
    /// whose declarations are trusted leaves it without a definition: then a proof has it from a
    /// call alone. One that is defined says of an answer what its definition says, so never `true`:
    /// then every contract would count as declared.
    spec fn answered(name: Seq<char>, row: u64, args: Seq<i64>, x: DeclaredKernel) -> bool;

    /// What is declared of row `row` of kernel `name` at the sizes `args`. `None`: there is no such
    /// row, or the kernel is not made for these sizes.
    fn declared(name: &str, row: u64, args: &[i64]) -> (r: Option<DeclaredKernel>)
        ensures
            r matches Some(x) ==> Self::answered(name@, row, args@, x),
    ;

    /// **`digest` is an answer of `program`** for these parts, in this order and wired so, of whose
    /// buffers those stay inside that `inner` says. Without a definition where the answers are
    /// trusted, and never `true`, as `answered`.
    // verus-lint: allow(bytes): a digest is bytes
    spec fn program_answered(parts: Seq<PartAsked>, inner: Seq<bool>, digest: Seq<u8>) -> bool;

    /// **The code of the one program that does what `parts` do, one after the other**: its digest.
    /// `None`: the target has no such program, and then no merged unit of these parts is declared.
    /// Trusted like `declared`: that the program with this digest keeps the parts' joined contract
    /// (`joined` of `coral-plan-devices`) is a sentence of its own, and does not follow from what
    /// the parts' declarations say.
    fn program(parts: &[PartAsked], inner: &[bool]) -> (r: Option<Vec<u8>>)
        ensures
            r matches Some(x) ==> Self::program_answered(parts@, inner@, x@),
    ;
}

/// No kernels: every plan with a kernel of a device is refused.
pub struct NoKernels;

impl KernelDeclarations for NoKernels {
    fn target() -> &'static str {
        proof {
            reveal_strlit("");
        }
        ""
    }

    closed spec fn is_target(t: Seq<char>) -> bool {
        t.len() == 0
    }

    /// No answer.
    closed spec fn answered(name: Seq<char>, row: u64, args: Seq<i64>, x: DeclaredKernel) -> bool {
        false
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        None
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

    fn program(parts: &[PartAsked], inner: &[bool]) -> Option<Vec<u8>> {
        None
    }
}

/// **A library that names the kernels of its target.**
pub trait NamesKernels {
    /// The kernels.
    type Kernels: KernelDeclarations;
}

impl<O, L, C, D, S, K: KernelDeclarations> NamesKernels for Plugins<O, L, C, D, S, K> {
    type Kernels = K;
}

} // verus!
