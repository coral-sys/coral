//! A finished module with what its lowerings said of it.
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::checked::note::{all_hold, ModuleValues};
use crate::ir::{Module, Type};
#[cfg(verus_keep_ghost)]
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::meaning::RunStart;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
use vstd::prelude::*;

verus! {

/// **A finished module, the types of its values, and its notes, each true of it.** Nobody can
/// change it: what is checked is what the text is printed from.
#[derive(Debug)]
pub struct NotedModule {
    module: Module,
    types: Vec<Type>,
    notes: Vec<LoweringNote>,
}

/// The values of a module whose types are these.
pub(crate) open spec fn values_of(module: Module, types: Seq<Type>) -> ModuleValues {
    ModuleValues { m: |v: Val| module.m(v), types: specs(types), chips: module.chips as int }
}

/// In every run each value of the module has the type that is kept for it.
#[verifier::opaque]
pub(crate) open spec fn typed(module: Module, types: Seq<Type>) -> bool {
    forall|w: RunStart|
        {
            let vs = #[trigger] module.all_values(w);
            vs.len() == types.len() && forall|v: int|
                0 <= v < vs.len() ==> (#[trigger] vs[v]).ty == types[v].spec()
        }
}

impl NotedModule {
    /// What Verus checks where one is made, and gives to who has one.
    #[verifier::type_invariant]
    pub(crate) closed spec fn is_right(self) -> bool {
        &&& self.module.right() && typed(self.module, self.types@)
        &&& all_hold(self.notes@, values_of(self.module, self.types@))
    }

    /// The module.
    pub closed spec fn it(self) -> Module {
        self.module
    }

    /// Its values.
    pub(crate) closed spec fn values(self) -> ModuleValues {
        values_of(self.module, self.types@)
    }

    /// Its notes.
    pub closed spec fn noted(self) -> Seq<LoweringNote> {
        self.notes@
    }

    /// A module with these notes. It has a premise, so the builder alone may call it, in the one
    /// place where Verus shows that premise.
    pub(super) fn of(module: Module, types: Vec<Type>, notes: Vec<LoweringNote>) -> (r: Self)
        requires
            module.right() && typed(module, types@),
            all_hold(notes@, values_of(module, types@)),
        ensures
            r.it() == module && r.values() == values_of(module, types@) && r.noted() == notes@,
    {
        NotedModule { module, types, notes }
    }

    /// The module, to be read.
    #[must_use]
    pub fn module(&self) -> (r: &Module)
        ensures
            *r == self.it(),
    {
        &self.module
    }

    /// The module alone.
    #[must_use]
    pub fn into_module(self) -> (r: Module)
        ensures
            r == self.it(),
    {
        self.module
    }

    /// Its notes, to be read, and that each is true.
    pub(crate) fn notes(&self) -> (r: &Vec<LoweringNote>)
        ensures
            r@ == self.noted() && all_hold(r@, self.values()),
    {
        proof {
            use_type_invariant(self);
        }
        &self.notes
    }

    /// The type of each value, to be read, and that it is so in every run.
    pub(crate) fn types(&self) -> (r: &Vec<Type>)
        ensures
            specs(r@) == self.values().types,
            typed(self.it(), r@) && self.it().right(),
            self.values() == values_of(self.it(), r@),
    {
        proof {
            use_type_invariant(self);
        }
        &self.types
    }
}

} // verus!
#[cfg(test)]
impl NotedModule {
    /// The same with one step changed by hand: a planted fault, which the builder would not make.
    pub(crate) fn with_step(
        mut self,
        s: usize,
        change: impl FnOnce(&mut crate::ir::Instruction),
    ) -> Self {
        change(&mut self.module.steps[s]);
        self
    }
}
