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

/// Why a launch may read bytes that no launch before it is stated to write and that do not come
/// from outside.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OwnReadWhy {
    /// It finds there only what it wrote itself in this call.
    WrittenInside,
    /// Whatever stands there changes no result.
    ChangesNothing,
}

/// A read that a declaration names for itself: the launch, by its event, and the cell.
#[derive(Clone)]
pub struct OwnRead {
    /// The event of the contract that reads.
    pub event: u64,
    /// The one cell that it reads, at each point of the view.
    pub view: ViewData,
    /// Why no result hangs on what stood there.
    pub why: OwnReadWhy,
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
    /// The reads of its own scratch that a launch makes before any launch is stated to write there.
    /// `own_reads` adds nothing to what is believed: it names reads of which the row above already
    /// believes that no result hangs on them. The start's check and a reader use it; no theorem
    /// does.
    pub own_reads: Vec<OwnRead>,
    /// The facts that its launches ask for the value alone: with numbers of which they do not hold
    /// a launch still touches what the contract says and nothing else, and what it computes is not
    /// what the contract says. A plan that states a value of the contract has to ask them, and one
    /// that states none has to leave them out.
    pub for_value: Vec<AssertData>,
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
