//! **The builds that a contract launches, and what it says of each**: [`Builder::pick`],
//! [`Builder::constant`] and [`Builder::built`]. [`Builder::finish`] asks `Builder::unanswered` at
//! the end, so a build with a constant of which the contract says nothing is refused, whatever the
//! order of the text.
#![allow(
    clippy::ptr_arg,
    reason = "verified exec code keeps the forms that Verus has specifications for: a Vec, whose view the statements read"
)]
use crate::contract::{LaunchBuild, Builder};
use crate::num::{first, WhyNot};
use crate::table::{number, pick, check_stated, together, StatedWord, BuildTable};
#[cfg(verus_keep_ghost)]
use crate::table::{answered, dense, go_together, number_of, spoken, takes};
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;

verus! {

/// What a contract says of one build.
pub(crate) struct Known {
    entry: &'static str,
    table: BuildTable,
    chosen: bool,
    launched: bool,
    said: Vec<StatedWord>,
    read: Vec<&'static str>,
}

impl Known {
    /// What [`check_stated`] finds of it.
    closed spec fn told(self) -> bool {
        &&& forall|i: int|
            0 <= i < self.said@.len() ==> (#[trigger] self.said@[i]).holds(self.table)
        &&& forall|i: int|
            0 <= i < self.table.consts@.len() ==> dense(#[trigger] self.table.consts@[i])
                || answered(
                self.table,
                self.said@,
                self.read@,
                self.chosen,
                self.table.consts@[i].0@,
            )
        &&& forall|i: int|
            0 <= i < self.table.texts@.len() ==> spoken(
                self.said@,
                (#[trigger] self.table.texts@[i]).0@,
            )
    }
}

/// The place of the build `entry` in `all`.
fn index_of(all: &Vec<Known>, entry: &str) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < all@.len(),
{
    for i in 0..all.len() {
        if same_text(all[i].entry, entry) {
            return Some(i);
        }
    }
    None
}

/// `all`, with one entry for `build` and its place.
fn known(all: &mut Vec<Known>, build: &LaunchBuild) -> (r: usize)
    ensures
        r < final(all)@.len(),
{
    if let Some(i) = index_of(all, build.entry) {
        return i;
    }
    all.push(
        Known {
            entry: build.entry,
            table: build.table,
            chosen: build.chosen,
            launched: false,
            said: Vec::new(),
            read: Vec::new(),
        },
    );
    all.len() - 1
}

impl Builder {
    /// The list that this row picked a build from first.
    pub closed spec fn first_list(self) -> Option<Seq<BuildTable>> {
        match self.list {
            Some((all, _)) => Some(all@),
            None => None,
        }
    }

    /// The build of the list `all` that takes `rows` rows: the first one that does. The lists of a
    /// row go together: each later one has, at each place, a build for the rows of the first one's,
    /// and is picked at the same place.
    pub fn pick(&mut self, all: Vec<BuildTable>, rows: usize) -> (r: usize)
        ensures
            r < all@.len() && takes(all@[r as int], rows as int) || final(self).is_refused(),
            final(self).ok() ==> (old(self).first_list() matches Some(one) ==> go_together(
                one,
                all@,
            )),
            final(self).first_list() == match old(self).first_list() {
                Some(one) => Some(one),
                None => Some(all@),
            },
            final(self).said() == old(self).said(),
            final(self).ok() ==> old(self).ok(),
    {
        let nth = match pick(all.as_slice(), rows) {
            Ok(i) => i,
            Err(why) => {
                self.refused = first(self.refused, Some(why));
                0
            },
        };
        let why = match &self.list {
            Some((one, at)) => match together(one.as_slice(), all.as_slice()) {
                Ok(()) => if *at == nth {
                    None
                } else {
                    Some("the lists of a row go together, and two counts pick them at two places")
                },
                Err(why) => Some(why),
            },
            None => None,
        };
        if self.list.is_none() {
            self.list = Some((all, nth));
        }
        self.refused = first(self.refused, why);
        nth
    }

    /// The number that `build` was compiled with under `name`.
    pub fn constant(&mut self, build: &LaunchBuild, name: &'static str) -> (r: usize)
        ensures
            number_of(build.table, name@) == Some(r) || final(self).is_refused(),
            final(self).said() == old(self).said(),
            final(self).ok() ==> old(self).ok(),
    {
        let at = known(&mut self.known, build);
        self.known[at].read.push(name);
        match number(&build.table, name) {
            Ok(n) => n,
            Err(why) => {
                self.refuse(why);
                0
            },
        }
    }

    /// `build` was compiled with these.
    pub fn built(&mut self, build: &LaunchBuild, said: Vec<StatedWord>)
        ensures
            final(self).said() == old(self).said(),
            final(self).ok() == old(self).ok(),
    {
        let mut said = said;
        let at = known(&mut self.known, build);
        self.known[at].said.append(&mut said);
    }

    /// `build` is launched.
    pub(crate) fn launched(&mut self, build: &LaunchBuild)
        ensures
            final(self).said() == old(self).said(),
            final(self).ok() == old(self).ok(),
    {
        let at = known(&mut self.known, build);
        self.known[at].launched = true;
    }

    /// Of every build that is launched: what the contract says of it is true, and nothing that it
    /// was compiled with goes without a word.
    pub closed spec fn builds_told(self) -> bool {
        forall|i: int|
            0 <= i < self.known@.len() && (#[trigger] self.known@[i]).launched
                ==> self.known@[i].told()
    }

    /// Why what the contract says of its builds is not true, or not all.
    pub(crate) fn unanswered(&self) -> (r: Option<WhyNot>)
        ensures
            r is None ==> self.builds_told(),
    {
        for i in 0..self.known.len()
            invariant
                forall|j: int|
                    0 <= j < i && (#[trigger] self.known@[j]).launched ==> self.known@[j].told(),
        {
            let k = &self.known[i];
            if k.launched {
                if let Err(why) = check_stated(&k.table, &k.said, &k.read, k.chosen) {
                    return Some(why);
                }
            }
        }
        None
    }
}

} // verus!
