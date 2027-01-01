//! **A text and a named module that it is of** (`is_text_of`), for whoever says something of both:
//! what is believed of the file that was compiled from the text, what the check of it found. The
//! text begins with the module's own data (`lemma_says_its_data`).
//!
//! The module is always a named one, that which the check made. "Each module with this text" would
//! be too many: a text prints of a pinned call its name, its body and its types, and neither its
//! role nor its digest, so there are others whose calls are of other kernels.
#[cfg(verus_keep_ghost)]
use crate::ir::Module;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    lines::is_written_out,
    text::{text_of, writes},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{a_run::has_runs, module::*};
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::text_says;
use vstd::prelude::*;

verus! {

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **`text` is that of the finished module `m`**, each of its abbreviations written out as its
/// lines, and those can be written: the bytes are those of `l`, which is `m` so written out.
///
/// **That there is an `l` leaves no doubt what the text means.** `m` may be written out in more
/// than one way, where other lines compute the same; the text in hand has the lines of one, and all
/// modules that can be written, call the kernels of one list by their names and have this text give
/// the same in every run (`theorem_one_text_one_module`).
#[verifier::opaque]
pub open spec fn is_text_of(m: Module, text: Seq<u8>) -> bool {
    &&& m.right()
    &&& exists|l: Module| #[trigger] is_written_out(m, l) && writes(l) && text == text_of(l)
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **Each line of the text gives elements of the type that it names**, and no result is a chip's
/// own number (`has_runs`): so what is believed of a file and the lines of this text is said of
/// runs that there are ([`crate::proofs::text::lines_run`]).
#[verifier::opaque]
pub open spec fn text_has_runs(m: Module, text: Seq<u8>) -> bool {
    exists|l: Module| #[trigger]
        is_written_out(m, l) && writes(l) && text == text_of(l) && has_runs(l)
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **Its first lines say the module's own data.**
pub proof fn lemma_says_its_data(m: Module, text: Seq<u8>)
    requires
        is_text_of(m, text),
    ensures
        m.right() && m.says(text),
{
    reveal(is_text_of);
    let l = choose|l: Module| #[trigger] is_written_out(m, l) && writes(l) && text == text_of(l);
    assert(l.own_data() == m.own_data()) by {
        reveal(is_written_out);
    }
    lemma_right_chips(m);
    assert(text_says(text, m.own_data())) by {
        reveal(text_of);
        reveal(text_says);
    }
    assert(m.has_data(m.own_data()));
    reveal(Module::says);
}

} // verus!
