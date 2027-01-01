//! **What is believed of a module's file follows from what is believed of its lines**
//! (`theorem_file_keeps_meaning`): a file that holds what the written-out lines say
//! (`file_holds_lines`) keeps the meaning of the module (`file_keeps_meaning`,
//! [`crate::meaning::believed`]).
//!
//! That no input of integers is said by its bits alone is asked of nobody: a run starts from the
//! bytes of its arrays, and those are integers (`lemma_world_whole`).
//!
//! **What is believed of a pinned kernel is said of the kernel**, in the lines' reading `rd`. The
//! module's reading, `known(rd)`, has of each kernel only what it gives whatever the numbers are
//! that nobody knows ([`crate::proofs::unknown_filled`]).
#[cfg(verus_keep_ghost)]
use super::same_meaning::*;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Module};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    believed::*, border::*, lines::*, lines_say::*, num::*, ops::*, text::writes, RunStart, RunsOwn,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{unknown_filled::known_of, module::*};
use vstd::prelude::*;

verus! {

/// The borders of the two modules are one.
pub(crate) proof fn lemma_one_border(m: Module, l: Module)
    requires
        is_written_out(m, l),
    ensures
        l.chips == m.chips && l.inputs == m.inputs,
        l.program().chips == m.program().chips,
        taken_arrays(l.program()) == taken_arrays(m.program()),
        given_arrays(l.program()) == given_arrays(m.program()),
        given_arrays(m.program()) == arrays_given(m.gives@),
        taken_arrays(m.program()) == arrays_taken(m.takes@),
{
    reveal(is_written_out);
    assert(taken_arrays(m.program()) =~= arrays_taken(m.takes@));
    assert(given_arrays(m.program()) =~= arrays_given(m.gives@));
    assert(taken_arrays(l.program()) =~= taken_arrays(m.program()));
    assert(given_arrays(l.program()) =~= given_arrays(m.program()));
}

/// The reading `rd`, but of each pinned kernel only what it gives whatever the numbers are that
/// nobody knows.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn known(rd: ByteReading) -> ByteReading {
    ByteReading { kernels: known_of(rd.kernels), ..rd }
}

/// The module's run starts from the same as that of its lines, but for that.
proof fn lemma_known_world(
    p: Program,
    rd: ByteReading,
    takes: Seq<ChipHolds>,
    o: RunsOwn,
    own: RunsOwn,
)
    ensures
        given_world(p, known(rd), takes, own) == modules_run(given_world(p, rd, takes, o), own),
{
    reveal(given_world);
    let (a, b) = (
        given_world(p, known(rd), takes, own),
        modules_run(given_world(p, rd, takes, o), own),
    );
    assert forall|v: int| 0 <= v < a.inputs.len() implies a.inputs[v] == b.inputs[v] by {
        assert(a.inputs[v] =~= b.inputs[v]);
    }
    assert(a.inputs =~= b.inputs);
    assert(a.decode =~= b.decode);
}

/// So both start from the same.
pub(crate) proof fn lemma_one_world(
    m: Module,
    l: Module,
    rd: ByteReading,
    takes: Seq<ChipHolds>,
    own: RunsOwn,
)
    requires
        is_written_out(m, l),
    ensures
        given_world(l.program(), rd, takes, own) == given_world(m.program(), rd, takes, own),
{
    lemma_one_border(m, l);
    reveal(given_world);
    let (a, b) = (
        given_world(l.program(), rd, takes, own),
        given_world(m.program(), rd, takes, own),
    );
    assert forall|v: int| 0 <= v < a.inputs.len() implies a.inputs[v] == b.inputs[v] by {
        assert(a.inputs[v] =~= b.inputs[v]);
    }
    assert(a.inputs =~= b.inputs);
}

/// **No input of integers is said by its bits alone**: each element is what its bytes are, or
/// nothing is said.
pub(crate) proof fn lemma_world_whole(
    m: Module,
    rd: ByteReading,
    takes: Seq<ChipHolds>,
    own: RunsOwn,
)
    requires
        m.right(),
    ensures
        ({
            let w = given_world(m.program(), rd, takes, own);
            !w.exact && w.own == own && inputs_whole(w, specs(m.inputs@))
        }),
{
    let (p, w) = (m.program(), given_world(m.program(), rd, takes, own));
    assert(taken_arrays(p) =~= arrays_taken(m.takes@));
    let own_there = those_on(taken_arrays(p), 0);
    assert(own_types_are(arrays_taken(m.takes@), 0, specs(m.inputs@))) by {
        reveal(Module::right);
        assert(m.right_in(w));
        reveal(Module::right_in);
        reveal(border_is);
        reveal(types_on_all);
    }
    reveal(own_types_are);
    reveal(given_world);
    reveal(inputs_whole);
    let tys = specs(m.inputs@);
    assert forall|v: int, c: int, i: HloIndex|
        0 <= v < tys.len() && !float_format(tys[v].element) implies ({
        let x = #[trigger] (w.inputs[v])(c, i);
        x is Int || x is Unknown
    }) by {
        assert(own_type(taken_arrays(p)[own_there[v]]) == tys[v]);
    }
}

/// How many outputs each chip has.
proof fn lemma_outputs_there(m: Module, w: RunStart, c: int)
    requires
        m.right() && 0 <= c < m.chips,
    ensures
        those_on(arrays_given(m.gives@), c).len() == m.outputs@.len(),
{
    reveal(Module::right);
    assert(m.right_in(w));
    reveal(Module::right_in);
    reveal(border_is);
    reveal(types_on_all);
    let tys = m.outputs@.map_values(|v: crate::ir::Val| m.m(v)(w).ty);
    assert(own_types_are(arrays_given(m.gives@), c, tys));
    reveal(own_types_are);
}

/// One output: the bytes that hold what the lines say hold what the module says.
proof fn lemma_output_kept(
    (m, l): (Module, Module),
    rd: ByteReading,
    (w, picks): (RunStart, LinePicks),
    own: RunsOwn,
    gives: Seq<ChipHolds>,
    (c, v): (int, int),
)
    requires
        is_written_out(m, l) && outputs_follow(w, picks, l, m, own),
        0 <= v < m.outputs@.len() && v < those_on(given_arrays(m.program()), c).len(),
        line_output_kept(l, rd, text_says(w, picks, l), gives, c, v),
    ensures
        output_kept(m.program(), known(rd), modules_run(w, own), gives, c, v),
{
    let (p, x) = (m.program(), modules_run(w, own));
    lemma_one_border(m, l);
    let given = given_arrays(p);
    let g = those_on(given, c)[v];
    let kind = own_type(given[g]);
    let array = gives[c].arrays[v].bytes;
    let said = text_says(w, picks, l)[l.outputs@[v].0 as int];
    let meant = module_says(x, m)[m.outputs@[v].0 as int];
    assert(follows(said, meant)) by {
        reveal(outputs_follow);
        assert(0 <= v < m.outputs@.len());
    }
    assert(p.outputs[v](x) == meant);
    lemma_those_on(given, c);
    assert(own_type(p.gives[g].array) == kind);
    reveal(line_output_kept);
    assert forall|i: HloIndex| #[trigger] inside(kind.shape, i) implies holds_element(
        known(rd),
        kind.element,
        (p.outputs[v](x).at)(c, i),
        bytes_at(array, kind.element, flat(kind.shape, i)),
    ) by {
        reveal(follows);
        assert(follows_at((said.at)(c, i), (meant.at)(c, i)));
    }
    reveal(output_kept);
}

/// **A file that holds what the lines say keeps the meaning of the module that was written out
/// into them.**
pub proof fn theorem_file_keeps_meaning(
    m: Module,
    l: Module,
    rd: ByteReading,
    file: Seq<u8>,
    file_ran: spec_fn(Seq<u8>, Seq<ChipHolds>, Seq<ChipHolds>) -> bool,
)
    requires
        is_written_out(m, l) && writes(l),
        m.right(),
        file_holds_lines(l, rd, file, file_ran),
    ensures
        file_keeps_meaning(m.program(), known(rd), file, file_ran),
{
    let (p, kd) = (m.program(), known(rd));
    assert forall|takes: Seq<ChipHolds>, gives: Seq<ChipHolds>| #[trigger]
        file_ran(file, takes, gives) implies exists|own: RunsOwn| #[trigger]
        is_own(own) && forall|c: int, v: int|
            0 <= c < p.chips && 0 <= v < those_on(given_arrays(p), c).len()
                ==> #[trigger] output_kept(p, kd, given_world(p, kd, takes, own), gives, c, v) by {
        reveal(file_holds_lines);
        let (o, picks) = choose|o: RunsOwn, picks: LinePicks| #[trigger]
            lines_held(l, rd, (o, picks), takes, gives);
        let w = given_world(p, rd, takes, o);
        lemma_one_world(m, l, rd, takes, o);
        lemma_one_border(m, l);
        lemma_world_whole(m, rd, takes, o);
        let own = theorem_lines_say(m, l, w, picks);
        lemma_known_world(p, rd, takes, o, own);
        assert forall|c: int, v: int|
            0 <= c < p.chips && 0 <= v < those_on(
                given_arrays(p),
                c,
            ).len() implies #[trigger] output_kept(
            p,
            kd,
            given_world(p, kd, takes, own),
            gives,
            c,
            v,
        ) by {
            lemma_outputs_there(m, w, c);
            assert(line_output_kept(l, rd, text_says(w, picks, l), gives, c, v)) by {
                reveal(lines_held);
            }
            lemma_output_kept((m, l), rd, (w, picks), own, gives, (c, v));
        }
        assert(is_own(own));
    }
    reveal(file_keeps_meaning);
}

} // verus!
