//! **A plan's entry facts, classified once when the plan is opened**: which positions are client
//! leaves, with the integer word that their view holds (`entry`). So each record's check of the
//! values in the block (`check_leaves`) walks only those. A client leaf whose view is not one
//! integer word that its codec decodes as the core does is refused here, by position, and not at
//! each record. An upload's word equality needs no entry here: the copy gives it, and it is known
//! at open (`record_uploads::FactFrom::Copy`).
use coral_graph_ir::data::GraphData;
use coral_plan_ir::data::{AssertData, ViewData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::plugin::library::FormatData;
use coral_plan_ir::plugin::links::is_client_leaf_exec;
use coral_plan_dataflow::kept_covers::paged_x;
use coral_spec::model::eval::CodecEnv;
use coral_spec::model::graph::OperatorGraph;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::leaves::client_fact,
    coral_graph_ir::data::reference_node_id,
    coral_plan_ir::plugin::links::is_client_leaf,
    coral_plan_ir::plugin::library::{decodes_word, format_ok, formats_ok},
    coral_plan_verifier::formats::one_word,
};

pub use kinds::EntryKind;
use coral_plan_ir::data::kind_width;

mod kinds {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_spec::model::value::WordKindData;
    use vstd::prelude::*;

    verus! {

/// What an entry fact of the plan is to the record check.
#[derive(Clone, Copy)]
pub enum EntryKind {
    /// A client leaf whose view holds one integer word of this kind.
    ClientLeaf {
        /// The word's kind.
        word: WordKindData,
    },
    /// Anything else.
    Other,
}

} // verus!
}

verus! {

/// The view's element is one word of kind `k`, in lane 0 (`one_word`).
pub(super) fn check_one_word(v: &ViewData, k: &WordKindData) -> (r: bool)
    ensures
        r == one_word(v.den(), k.den()),
{
    proof {
        reveal(ViewData::den);
    }
    assert(v.den().cells.len() == v.cells@.len());
    if v.cells.len() != 1 {
        return false;
    }
    assert(v.den().cells[0] == v.cells@[0].den());
    v.cells[0].width == kind_width(k) && v.lane.constant == 0 && v.lane.terms.is_empty()
        && v.lane.stride_terms.is_empty()
}

/// The word kind of view `v`, if its registered codec decodes one integer word and the view has
/// that one cell.
pub(super) fn word_kind_of(v: &ViewData, formats: &[FormatData], cx: Ghost<CodecEnv>) -> (r: Option<
    WordKindData,
>)
    requires
        formats_ok(cx@, formats@),
    ensures
        r matches Some(k) ==> one_word(v.den(), k.den()) && decodes_word(
            cx@,
            v.den().codec,
            k.den(),
        ),
{
    proof {
        reveal(ViewData::den);
    }
    if v.codec >= formats.len() as u64 {
        return None;
    }
    let f = &formats[v.codec as usize];
    let k = match &f.word {
        Some(k) => k,
        None => return None,
    };
    if !check_one_word(v, k) {
        return None;
    }
    proof {
        reveal(formats_ok);
        let c: int = v.codec as int;
        assert(0 <= c < formats@.len());
        assert(format_ok(cx@, coral_spec::model::eval::CodecId(c as nat), formats@[c]));
        assert(formats@[c] == *f);
        assert(f.word == Some(*k));
    }
    Some(*k)
}

/// **A plan, opened**: the kind of each of its entry facts, and the facts, graph and codecs it was
/// opened against.
pub struct OpenedPlan {
    entry: Vec<EntryKind>,
    #[allow(dead_code, reason = "read by the closed specs below, which plain builds erase")]
    made: Ghost<(Seq<AssertData>, OperatorGraph, CodecEnv)>,
}

impl OpenedPlan {
    /// The plan's entry facts.
    pub closed spec fn facts(self) -> Seq<AssertData> {
        self.made@.0
    }

    /// The graph whose kinds say which nodes are client inputs.
    pub closed spec fn graph(self) -> OperatorGraph {
        self.made@.1
    }

    /// The codecs.
    pub closed spec fn cx(self) -> CodecEnv {
        self.made@.2
    }

    /// The kind of each entry fact.
    pub closed spec fn kinds(self) -> Seq<EntryKind> {
        self.entry@
    }

    /// Each kind is right: a client leaf is a `Stores` on a client input whose view holds one
    /// integer word of its kind, decoded as the core does; every other position is not a client
    /// leaf.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& self.kinds().len() == self.facts().len()
        &&& forall|x: int|
            0 <= x < self.kinds().len() ==> kind_ok(
                self.facts(),
                self.graph(),
                self.cx(),
                x,
                #[trigger] self.kinds()[x],
            )
    }

    /// One list per fact.
    pub proof fn lemma_len(self)
        requires
            self.wf(),
        ensures
            self.kinds().len() == self.facts().len(),
    {
        reveal(OpenedPlan::wf);
    }

    /// What the kind at `x` says.
    pub proof fn lemma_kind(self, x: int)
        requires
            self.wf(),
            0 <= x < self.kinds().len(),
        ensures
            kind_ok(self.facts(), self.graph(), self.cx(), x, self.kinds()[x]),
    {
        reveal(OpenedPlan::wf);
    }

    /// The kind of entry fact `x`.
    pub fn kind(&self, x: usize) -> (k: EntryKind)
        requires
            x < self.kinds().len(),
        ensures
            k == self.kinds()[x as int],
    {
        self.entry[x]
    }
}

/// Kind `k` is right for entry fact `x` of `facts`, under graph `g` and codecs `cx`.
// verus-lint: allow(no-new-open-spec): what an entry kind says; OpenedPlan::wf and check_leaves read it
pub open spec fn kind_ok(
    facts: Seq<AssertData>,
    g: OperatorGraph,
    cx: CodecEnv,
    x: int,
    k: EntryKind,
) -> bool {
    match k {
        EntryKind::ClientLeaf { word } => client_fact(g, facts[x]) && match facts[x] {
            AssertData::Stores { view, .. } => one_word(view.den(), word.den()) && decodes_word(
                cx,
                view.den().codec,
                word.den(),
            ),
            _ => false,
        },
        EntryKind::Other => !client_fact(g, facts[x]) && !copy_of_client(g, facts[x]),
    }
}

/// Entry fact `a` is a `Stores` on a copy (sub > 0) of a client input: refused at open (no plan
/// states one; a fact on a replicated leaf names its base).
// verus-lint: allow(no-new-open-spec): the refused case of open_plan; OpenedPlan::wf reads it
pub open spec fn copy_of_client(g: OperatorGraph, a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && target.node.sub != 0 && is_client_leaf(
        g,
        reference_node_id(target.node.base.0),
    )
}

/// **Open a plan**: classify each entry fact. A client's word that a page table finds is no input
/// of the record (`client_fact`). `Err(x)`: entry fact `x` is a client leaf whose view is not one
/// integer word its codec decodes as the core does, or a `Stores` on a copy of a client input.
pub fn open_plan(
    facts: &[AssertData],
    graph: &GraphData,
    formats: &[FormatData],
    cx: Ghost<CodecEnv>,
) -> (r: Result<OpenedPlan, usize>)
    requires
        formats_ok(cx@, formats@),
    ensures
        r matches Ok(o) ==> o.wf() && o.facts() == facts@ && o.graph() == graph.den() && o.cx()
            == cx@,
{
    let mut entry: Vec<EntryKind> = Vec::new();
    let ghost made = (facts@, graph.den(), cx@);
    let ghost g = graph.den();
    let mut x: usize = 0;
    while x < facts.len()
        invariant
            x <= facts@.len(),
            entry@.len() == x,
            formats_ok(cx@, formats@),
            made == (facts@, graph.den(), cx@),
            g == graph.den(),
            forall|y: int| 0 <= y < x ==> kind_ok(facts@, g, cx@, y, #[trigger] entry@[y]),
        decreases facts@.len() - x,
    {
        let k = match &facts[x] {
            AssertData::Stores { view, target } => if is_client_leaf_exec(
                graph,
                target.node.base.0,
            ) {
                if target.node.sub != 0 {
                    return Err(x);
                }
                if paged_x(&facts[x]) {
                    EntryKind::Other
                } else {
                    match word_kind_of(view, formats, cx) {
                        Some(w) => EntryKind::ClientLeaf { word: w },
                        None => return Err(x),
                    }
                }
            } else {
                EntryKind::Other
            },
            _ => EntryKind::Other,
        };
        entry.push(k);
        x += 1;
    }
    let o = OpenedPlan { entry, made: Ghost(made) };
    proof {
        reveal(OpenedPlan::wf);
        assert forall|y: int| 0 <= y < o.kinds().len() implies kind_ok(
            o.facts(),
            o.graph(),
            o.cx(),
            y,
            #[trigger] o.kinds()[y],
        ) by {
            assert(kind_ok(facts@, g, cx@, y, entry@[y]));
        }
    }
    Ok(o)
}

} // verus!
