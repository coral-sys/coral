//! What the tree needs of the marks that a caller gives it ([`Mark`]), and the number by which it
//! finds a mark ([`Numbered`]).
use vstd::prelude::*;

verus! {

/// What the tree keeps at a page's end: the caller's resources for the tokens up to there.
pub trait Mark: Sized {
    /// The name of a session. A mark holds the resources of one session.
    type Session;

    /// The mark belongs to session `sid` and is what a run over exactly `bytes` left behind.
    spec fn stands_for(&self, sid: Self::Session, bytes: Seq<u8>) -> bool;

    /// The mark belongs to session `sid`, whatever it stands for. This is all that giving its
    /// resources back needs.
    spec fn belongs(&self, sid: Self::Session) -> bool;

    /// A mark that stands for some bytes belongs to the session.
    proof fn lemma_belongs(&self, sid: Self::Session, bytes: Seq<u8>)
        requires
            self.stands_for(sid, bytes),
        ensures
            self.belongs(sid),
    ;
}

/// A mark with a number: its page's number, by which it is found from outside the tree.
pub(crate) trait Numbered: Mark {
    /// The mark's number.
    spec fn numbered(&self) -> usize;

    /// Returns the mark's number.
    fn number(&self) -> (n: usize)
        ensures
            n == self.numbered(),
    ;
}

} // verus!
