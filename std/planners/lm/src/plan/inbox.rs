//! Rewrites a plan's facts and names so that they read a step's tables in the inbox. The tables
//! (row counts, query starts, slots, the pick table) hold the values of this plan invocation in its
//! inbox block from its start, and in the device block only after the upload. So a plan's entry
//! facts read them in the inbox, and every name that loads a word of a pick table (a picked row is
//! named through it) loads it from the first rank's inbox. Names only say which value is meant and
//! no kernel reads them, so the kernels still read the device block. The guards and views of
//! kernels and of exit facts stay on the device block, which holds the values by the time they are
//! read.
use coral_plan_schema::data::{
    AffineWire, AssertWire, BindingWire, PinWire, TargetWire, ViewWire, WordWire,
};
use super::frame::Home;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire};

/// One member of an upload block: its rank, whether it is in the picks' block, its home, its first
/// byte and its bytes.
pub(crate) struct Member {
    pub(crate) rank: u64,
    pub(crate) picks: bool,
    pub(crate) home: Home,
    pub(crate) at: u64,
    pub(crate) bytes: u64,
}

/// An upload block: its rank, whether it is the picks' block, its device buffer and its inbox
/// buffer.
pub(crate) type Block = (u64, bool, BufferIxWire, BufferIxWire);

/// The upload blocks of a plan, each with its device and inbox buffers, and their members.
pub(crate) struct ToInbox {
    pub(crate) blocks: Vec<Block>,
    pub(crate) members: Vec<Member>,
    /// The members that names read to pick rows (a unit's items are keyed by a word of a pick
    /// table).
    pub(crate) picked: Vec<Home>,
}

impl ToInbox {
    /// The block whose device buffer is `b`, and its member that holds byte `byte`.
    fn member_at(&self, b: BufferIxWire, byte: i64) -> Option<(&Block, &Member)> {
        let blk = self.blocks.iter().find(|x| x.2 == b)?;
        let m = self.members.iter().find(|m| {
            (m.rank, m.picks) == (blk.0, blk.1)
                && m.at as i64 <= byte
                && byte < (m.at + m.bytes) as i64
        })?;
        Some((blk, m))
    }

    /// Finds the members whose words the items of `bindings` read (a pick table). `bindings` are
    /// those of the plan's units.
    pub(crate) fn find_picked(&mut self, bindings: &[&BindingWire]) {
        let mut picked: Vec<Home> = vec![];
        for b in bindings {
            for (_, w) in &b.item_index.words {
                let byte = w.index.constant * w.kind.width() as i64;
                if let Some((_, m)) = self.member_at(w.buffer, byte) {
                    if !picked.contains(&m.home) {
                        picked.push(m.home.clone());
                    }
                }
            }
        }
        self.picked = picked;
    }

    /// Moves a word to its own rank's inbox block, at the same place.
    fn word_to_inbox(&self, w: &mut WordWire) {
        if let Some(blk) = self.blocks.iter().find(|x| x.2 == w.buffer) {
            w.buffer = blk.3;
        }
    }

    /// Moves a name's word of a pick table to the first rank's inbox block, so that a value has one
    /// name on every rank. Any other word stays.
    fn name_word(&self, w: &mut WordWire) {
        let width = w.kind.width() as i64;
        let Some((_, m)) = self.member_at(w.buffer, w.index.constant * width) else {
            return;
        };
        if !self.picked.contains(&m.home) {
            return;
        }
        let Some(first) = self
            .members
            .iter()
            .filter(|x| x.home == m.home)
            .min_by_key(|x| x.rank)
        else {
            return;
        };
        let Some(to) = self
            .blocks
            .iter()
            .find(|x| (x.0, x.1) == (first.rank, first.picks))
        else {
            return;
        };
        w.index.constant += (first.at as i64 - m.at as i64) / width;
        w.buffer = to.3;
    }

    fn name_affine(&self, a: &mut AffineWire) {
        a.words.iter_mut().for_each(|(_, w)| self.name_word(w));
    }

    fn pin(&self, p: &mut Option<PinWire>) {
        if let Some(p) = p {
            p.guards.iter_mut().for_each(|g| self.name_affine(g));
        }
    }

    fn target(&self, t: &mut TargetWire) {
        self.name_affine(&mut t.group);
        self.name_affine(&mut t.index);
        self.name_affine(&mut t.element);
        self.pin(&mut t.pin);
    }

    fn view(&self, v: &mut ViewWire) {
        for g in &mut v.guards {
            g.words.iter_mut().for_each(|(_, w)| self.word_to_inbox(w));
        }
        for c in v.cells.iter_mut().chain(v.write_units.iter_mut()) {
            c.offset
                .words
                .iter_mut()
                .for_each(|(_, w)| self.word_to_inbox(w));
        }
    }

    /// Rewrites the names in a unit's binding: its items and the value of every port and output.
    pub(crate) fn binding(&self, b: &mut BindingWire) {
        self.name_affine(&mut b.item_group);
        self.name_affine(&mut b.item_index);
        b.inputs
            .iter_mut()
            .chain(b.outputs.iter_mut())
            .for_each(|t| self.target(t));
    }

    /// Rewrites the name of a stored value in an exit fact. Its view stays on the device block,
    /// where the values are at the end.
    pub(crate) fn name(&self, a: &mut AssertWire) {
        if let AssertWire::Stores { target, .. } = a {
            self.target(target);
        }
    }

    /// Rewrites the names of the entry facts on the values that a plan invocation finds by a word,
    /// those of the nodes `recurrent_states`: the first row of a request's piece, or the unit of a
    /// request's auxiliary input. They read the word in the inbox, since the device block holds
    /// that of the last plan invocation until the upload. The name of a state that the plan
    /// invocation leaves reads the device block, as the kernel that stored it names it.
    pub(crate) fn found_names(&self, recurrent_states: &[NodeIxWire], entry: &mut [AssertWire]) {
        for a in entry {
            let AssertWire::Stores { target, .. } = a else {
                continue;
            };
            if recurrent_states.contains(&target.node.base) {
                for t in [&mut target.group, &mut target.index, &mut target.element] {
                    t.words.iter_mut().for_each(|(_, w)| self.word_to_inbox(w));
                }
            }
        }
    }

    /// Rewrites an entry fact: every word that its view loads moves to its own rank's inbox, and
    /// its name changes as every name does.
    pub(crate) fn entry(&self, a: &mut AssertWire) {
        if let AssertWire::Stores { view, target } = a {
            self.view(view);
            self.target(target);
        }
    }
}
