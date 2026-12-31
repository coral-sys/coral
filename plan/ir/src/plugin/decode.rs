//! The part of a decode rule the static checks read, and lists of rules. What a rule does with a
//! record's outputs is `StepRule` in `coral-runtime-plugin`, which builds on [`DecodeSpec`].
use crate::data::DeploymentData;
use crate::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_graph_ir::plugin::list::{Cons, IdList, Named};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::{Pos0, OpList, There};
use vstd::prelude::*;

verus! {

/// A decode rule over the op list `O`: like a law, it names the ops it reasons about by their
/// types, and `op::Holds` finds them in `O`. A row of the deployment's `policy.decode` holds the
/// rule's id and its words.
pub trait DecodeSpec<O: OpList>: Named + Sized {
    /// The words this rule was made from.
    spec fn words(&self) -> Seq<nat>;

    /// The rule those words describe, or `None` when they are refused.
    fn of_words(w: &[u64]) -> (r: Option<Self>)
        ensures
            r matches Some(x) ==> x.words() == attr_words(w@),
    ;

    /// The rule's place in the graph. Verified startup asks of every rule that its steps go on over
    /// one edge, `across == within`, and that the input edge is that one or one of `kept`
    /// (`links::steps_follow_links`): a rule with other edges is refused.
    spec fn links(w: Seq<nat>) -> LinksV;

    /// `links`, executable.
    fn links_exec(w: &[u64]) -> (l: Links)
        ensures
            l@ == Self::links(attr_words(w@)),
    ;

    /// The words fit the deployment, beyond `links_ok`, which the library checks for every rule:
    /// the output node is the op the rule reasons about, and its width and sizes are those of the
    /// graph and the plans.
    spec fn matches_deployment(w: Seq<nat>, d: DeploymentData) -> bool;

    /// `matches_deployment`, decided. It may refuse more. The error is a fixed phrase that names
    /// what does not fit.
    fn check_matches_deployment(w: &[u64], d: &DeploymentData) -> (r: Result<(), &'static str>)
        ensures
            r is Ok ==> Self::matches_deployment(attr_words(w@), *d),
    ;
}

/// The decode rules a root links: `()` and `Cons<A, T>`.
pub trait DecodeList<O: OpList>: IdList {
    /// Entry `i`'s `matches_deployment`; false outside the list.
    spec fn matches_at(i: int, w: Seq<nat>, d: DeploymentData) -> bool;

    /// Entry `i`'s `links`; `None` outside the list.
    spec fn links_at(i: int, w: Seq<nat>) -> Option<LinksV>;

    /// Entry `i`'s `links_exec`.
    fn links_at_exec(i: usize, w: &[u64]) -> (l: Option<Links>)
        requires
            i < Self::len(),
        ensures
            l matches Some(x) ==> Self::links_at(i as int, attr_words(w@)) == Some(x@),
    ;

    /// Entry `i`'s `check_matches_deployment`.
    fn check_matches_deployment_at(i: usize, w: &[u64], d: &DeploymentData) -> (r: Result<
        (),
        &'static str,
    >)
        requires
            i < Self::len(),
        ensures
            r is Ok ==> Self::matches_at(i as int, attr_words(w@), *d),
    ;
}

impl<O: OpList> DecodeList<O> for () {
    open spec fn matches_at(i: int, w: Seq<nat>, d: DeploymentData) -> bool {
        false
    }

    open spec fn links_at(i: int, w: Seq<nat>) -> Option<LinksV> {
        None
    }

    fn links_at_exec(i: usize, w: &[u64]) -> (l: Option<Links>) {
        None
    }

    fn check_matches_deployment_at(i: usize, w: &[u64], d: &DeploymentData) -> (r: Result<
        (),
        &'static str,
    >) {
        Err("no decode rule is linked")
    }
}

impl<O: OpList, A: DecodeSpec<O>, T: DecodeList<O>> DecodeList<O> for Cons<A, T> {
    open spec fn matches_at(i: int, w: Seq<nat>, d: DeploymentData) -> bool {
        if i == 0 {
            A::matches_deployment(w, d)
        } else {
            T::matches_at(i - 1, w, d)
        }
    }

    open spec fn links_at(i: int, w: Seq<nat>) -> Option<LinksV> {
        if i == 0 {
            Some(A::links(w))
        } else {
            T::links_at(i - 1, w)
        }
    }

    fn links_at_exec(i: usize, w: &[u64]) -> (l: Option<Links>) {
        if i == 0 {
            Some(A::links_exec(w))
        } else {
            T::links_at_exec(i - 1, w)
        }
    }

    fn check_matches_deployment_at(i: usize, w: &[u64], d: &DeploymentData) -> (r: Result<
        (),
        &'static str,
    >) {
        if i == 0 {
            A::check_matches_deployment(w, d)
        } else {
            T::check_matches_deployment_at(i - 1, w, d)
        }
    }
}

/// Decode rule `R` is at position `I` of this list (as `op::At` for ops). The position is a type,
/// so a root that names a wrong position does not compile, and a proof about "the rule of row i"
/// can name `R` by its type.
pub trait DecodeAt<O: OpList, R: DecodeSpec<O>, I>: DecodeList<O> {
    /// The position as a number.
    spec fn pos() -> nat;

    /// `pos`, executable; `None` when it does not fit a machine word.
    fn pos_exec() -> (n: Option<usize>)
        ensures
            n matches Some(i) ==> i == Self::pos(),
    ;

    /// The entry at `pos()` is `R`: its id, its links and what it asks of the deployment.
    proof fn lemma_at()
        ensures
            Self::pos() < Self::len(),
            Self::id_at(Self::pos() as int) == R::id(),
            forall|w: Seq<nat>| #[trigger]
                Self::links_at(Self::pos() as int, w) == Some(R::links(w)),
            forall|w: Seq<nat>, d: DeploymentData| #[trigger]
                Self::matches_at(Self::pos() as int, w, d) == R::matches_deployment(w, d),
    ;
}

impl<O: OpList, R: DecodeSpec<O>, T: DecodeList<O>> DecodeAt<O, R, Pos0> for Cons<R, T> {
    open spec fn pos() -> nat {
        0
    }

    fn pos_exec() -> (n: Option<usize>) {
        Some(0)
    }

    proof fn lemma_at() {
    }
}

impl<O: OpList, R: DecodeSpec<O>, B: DecodeSpec<O>, T: DecodeAt<O, R, I>, I> DecodeAt<
    O,
    R,
    There<I>,
> for Cons<B, T> {
    open spec fn pos() -> nat {
        1 + T::pos()
    }

    fn pos_exec() -> (n: Option<usize>) {
        match T::pos_exec() {
            Some(i) => if i < usize::MAX {
                Some(i + 1)
            } else {
                None
            },
            None => None,
        }
    }

    proof fn lemma_at() {
        T::lemma_at();
    }
}

} // verus!
