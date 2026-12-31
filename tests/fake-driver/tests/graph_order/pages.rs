//! **The stores of pages on a GPU**: where each layer's part of a page lies, by the buffers of a
//! plan ([`pool_of`]). Every layer's part may stand in one page, or each layer has a region of
//! pages of its own; then a page may have other bytes in each region, as where one store holds two
//! kinds of rows.

use std::collections::{BTreeMap, BTreeSet};

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// **The stores of pages**, in the session's order. Their pages have one row of numbers: those of
/// the second store go on behind the last one of the first. So a page's number says its store too,
/// and the pages of one store are none of another's.
///
/// The second field: whether a layer's part of a page is K and then V, two halves. It is the
/// model's word and the same on every GPU: a GPU that holds one layer alone could not tell.
pub struct Pools(pub Vec<Pages>, pub bool);

impl Pools {
    /// The bytes of `pages`, store by store.
    pub fn pieces(&self, pages: &[u64]) -> Vec<(u64, usize)> {
        self.0
            .iter()
            .flat_map(|p| p.pieces(&p.own(pages)))
            .collect()
    }

    /// The piece of a page that begins at `x`: what it is called, and its bytes. A half of a
    /// layer's part, K or V; where a store's layers have parts of other sizes, which are no halves
    /// of K and V, the whole part.
    pub fn piece_at(&self, x: u64) -> (&'static str, u64) {
        let (_, _, byte, half) = self.of(x);
        match self.alike() {
            true => (if byte < half { "K" } else { "V" }, half),
            false => ("part", 2 * half),
        }
    }

    /// What the piece at `x` is for a planted fault, of which each kind gets one: K, V, or the part
    /// of a layer with its store and the words of its blocks.
    pub fn kind_at(&self, x: u64) -> String {
        let (kind, _) = self.piece_at(x);
        let store = self.0.iter().position(|p| p.holds(x)).unwrap_or(0);
        match self.alike() {
            true => kind.into(),
            false => format!(
                "a page of store {store}, blocks of {}",
                self.0[store].blocks[self.0[store].of(x).0]
            ),
        }
    }

    /// The layer and the page of the byte at `x`, and which piece of the layer's part it lies in,
    /// as [`Pools::changed_by`] counts them.
    pub fn piece_of(&self, x: u64) -> (usize, u64, usize) {
        let (layer, page, byte, half) = self.of(x);
        (
            layer,
            page,
            if self.alike() {
                to_usize(byte / half)
            } else {
                0
            },
        )
    }

    /// **The pieces of the page `page` that a step changes by the row it has at place `at` there**:
    /// in each layer of its store a layer, the page and the piece. With parts of one size it is K
    /// and V, or with `by_rows` the half in which the row lies. With parts of other sizes it is the
    /// whole part of each layer: where a layer has one entry for a block of tokens
    /// ([`Pages::blocks`]) only the last row of a block changes it.
    ///
    /// `only`: of these layers, for a record that writes others than a step does.
    pub fn changed_by(
        &self,
        (page, at): (u64, u32),
        by_rows: bool,
        only: Option<&BTreeSet<usize>>,
    ) -> Vec<(usize, u64, usize)> {
        let Some(p) = self
            .0
            .iter()
            .find(|p| (p.first..p.first + p.count).contains(&page))
        else {
            return vec![];
        };
        let pieces = |block: u64| match (self.alike(), by_rows) {
            (true, false) => vec![0, 1],
            (true, true) => vec![usize::from(at >= p.cells / 2)],
            (false, _) if (u64::from(at) + 1).is_multiple_of(block) => vec![0],
            (false, _) => vec![],
        };
        let every = p.layers.iter().copied().zip(p.blocks.iter().copied());
        let each = only
            .map_or_else(
                || p.written(),
                |l| every.filter(|x| l.contains(&x.0)).collect(),
            )
            .into_iter();
        each.flat_map(|(layer, block)| {
            pieces(block)
                .into_iter()
                .map(move |piece| (layer, page, piece))
        })
        .collect()
    }

    /// Which layer, page and byte of its part address `x` is, and the bytes of half a part: K, or
    /// V.
    pub fn of(&self, x: u64) -> (usize, u64, u64, u64) {
        let p = self
            .0
            .iter()
            .find(|p| p.holds(x))
            .or(self.0.iter().find(|p| !p.layers.is_empty()));
        let Some(p) = p else { return (0, 0, 0, 0) };
        let (l, page, byte) = p.of(x);
        (p.layers[l], p.first + page, byte, p.part[l] / 2)
    }

    /// **The layers that calls are seen to write**: each call with the pointers that it is given
    /// and the layers that it writes by the plan's contract. A layer counts where both name it, by
    /// a pointer into its part of the first page.
    pub fn seen(
        &self,
        calls: impl IntoIterator<Item = (Vec<u64>, BTreeSet<usize>)>,
    ) -> BTreeSet<usize> {
        let into = |p: u64| {
            self.0
                .iter()
                .filter_map(move |pool| Some(pool.layers[pool.in_page_0(p)?]))
        };
        let one = |(given, writes): (Vec<u64>, BTreeSet<usize>)| {
            let given: BTreeSet<usize> = given.into_iter().flat_map(into).collect();
            given.intersection(&writes).copied().collect::<Vec<_>>()
        };
        calls.into_iter().flat_map(one).collect()
    }

    /// The layers that some step writes here.
    pub fn due(&self) -> BTreeSet<usize> {
        self.0
            .iter()
            .flat_map(Pages::written)
            .map(|x| x.0)
            .collect()
    }

    /// **Every layer of `due` is among those that the calls on GPU `gpu` are seen to write**,
    /// `seen`: for a step those of [`Pools::due`], for a drafter's passes their own.
    ///
    /// # Errors
    /// The GPU, and the layers that no call is seen to write.
    pub fn all_seen(
        gpu: usize,
        due: &BTreeSet<usize>,
        seen: &BTreeSet<usize>,
    ) -> Result<(), String> {
        let none: Vec<&usize> = due.difference(seen).collect();
        if none.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "GPU {gpu}: no launch of the step is seen to write the regions {none:?}"
            ))
        }
    }

    /// Whether a layer's part of a page is two halves, K and V.
    pub fn alike(&self) -> bool {
        self.1
    }
}

/// One region of a store of states: a state for each unit, one behind the other.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct States {
    /// Where unit 0 starts. It is nobody's.
    pub at: u64,
    /// The bytes of a state.
    pub bytes: u64,
    /// The units, unit 0 among them.
    pub units: u64,
}

/// What a model keeps from step to step, whatever GPU holds it.
pub struct Model<'a> {
    /// Its regions: the units of a region of states, or `None` for one of pages; and the store that
    /// has it.
    pub regions: &'a [(Option<u64>, u64)],
    /// For how many words each region has one entry.
    pub blocks: &'a [u64],
    /// Its stores of pages in the session's order: the number, the pages, and the bytes of a page
    /// on a GPU that holds all of the store's regions.
    pub stores: &'a [(u64, u64, u64)],
    /// The rows of a page.
    pub cells: u32,
    /// As [`Pools`] has it.
    pub halves: bool,
}

/// **What one GPU keeps, by the regions that it holds**: `held` has their numbers in the model,
/// each with its first byte and its end by the plan's buffers on that GPU. How many bytes a page or
/// a state has there is read from those buffers alone: nothing is divided by the number of GPUs,
/// and a GPU may hold some of the regions, or none. `idle`: those that no plan writes there.
///
/// # Errors
/// A region that the model does not have, one that is no whole number of its units, and what
/// [`pool_of`] refuses.
pub fn held_on(
    (held, idle): (&[(usize, u64, u64)], &BTreeSet<usize>),
    m: &Model<'_>,
) -> Result<(Pools, Vec<States>), String> {
    let mut states = vec![];
    for (l, lo, hi) in held {
        let (units, _) = m
            .regions
            .get(*l)
            .ok_or(format!("region {l}, and the model has {}", m.regions.len()))?;
        let Some(units) = *units else { continue };
        let bytes = hi
            .checked_sub(*lo)
            .filter(|n| *n > 0 && units > 0 && n.is_multiple_of(units));
        let bytes = bytes.ok_or(format!(
            "region {l}, from {lo:#x} to {hi:#x}, is no whole number of {units} states"
        ))?;
        states.push(States {
            at: *lo,
            bytes: bytes / units,
            units,
        });
    }
    let (mut pages, mut first) = (vec![], 0);
    for (store, units, bytes) in m.stores {
        let of = |l: usize| m.regions.get(l) == Some(&(None, *store));
        let mine: Vec<_> = held.iter().filter(|x| of(x.0)).collect();
        let layers: Vec<usize> = mine.iter().map(|x| x.0).collect();
        let blocks = layers
            .iter()
            .map(|l| m.blocks.get(*l).copied().unwrap_or(1))
            .collect();
        let whole = layers.len() == (0..m.regions.len()).filter(|l| of(*l)).count();
        let spans: Vec<(u64, u64)> = mine.iter().map(|x| (x.1, x.2)).collect();
        let pool = if spans.is_empty() {
            Pages {
                first,
                count: *units,
                layers: vec![],
                at: vec![],
                part: vec![],
                cells: 1,
                blocks: vec![],
                whole: None,
                idle: BTreeSet::new(),
            }
        } else {
            pool_of(&spans, *units, whole.then_some(*bytes))
                .map_err(|why| format!("store {store}: {why}"))?
        };
        let idle = idle
            .iter()
            .copied()
            .filter(|l| layers.contains(l))
            .collect();
        pages.push(Pages {
            first,
            layers,
            blocks,
            cells: m.cells,
            idle,
            ..pool
        });
        first += units;
    }
    let had = states.len() + pages.iter().map(|p| p.layers.len()).sum::<usize>();
    if had != held.len() {
        return Err(format!(
            "{had} regions of {} are in a store of pages or of states",
            held.len()
        ));
    }
    Ok((Pools(pages, m.halves), states))
}

/// **The regions that are a step's own memory on a GPU, and no place that lasts**: those that do
/// not lie at one place in all plans, or whose place another plan calls otherwise. `plans` has, for
/// each plan, the place of each of its allocations on the GPU and the regions that it has there.
///
/// The engine keeps a place from step to step only where some plan says at its start what lies
/// there. What a GPU writes and no plan reads there it gives to each record anew, by size: another
/// plan has it elsewhere, and other plans' storage lies over it. So nothing in it outlives a step,
/// though the plan calls it a region of the pool.
pub fn own_regions(plans: &[Vec<(usize, BTreeSet<usize>)>]) -> BTreeSet<usize> {
    let (mut places, mut names) = (
        BTreeMap::<usize, BTreeSet<usize>>::new(),
        BTreeMap::<usize, BTreeSet<_>>::new(),
    );
    for (place, regions) in plans.iter().flatten() {
        names.entry(*place).or_default().insert(regions);
        regions.iter().for_each(|l| {
            places.entry(*l).or_default().insert(*place);
        });
    }
    let own = |at: &BTreeSet<usize>| at.len() > 1 || at.iter().any(|place| names[place].len() > 1);
    places
        .iter()
        .filter(|(_, at)| own(at))
        .map(|(l, _)| *l)
        .collect()
}

/// **Every one of `regions` regions is written on some GPU**, by the numbers of those that the
/// plans write on each: else what a step leaves there is compared nowhere.
///
/// # Errors
/// Those that are written on no GPU.
pub fn all_written(on_each: &[Vec<usize>], regions: usize) -> Result<(), String> {
    let none: Vec<usize> = (0..regions)
        .filter(|l| !on_each.iter().any(|written| written.contains(l)))
        .collect();
    if none.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "on no GPU of {} a plan writes the regions {none:?}",
            on_each.len()
        ))
    }
}

/// **Both ways to say which of the regions `here` last on GPU `gpu` agree**: `kept` by the plans'
/// entry facts, which is the engine's own rule, and `own`, a step's own memory by the places of
/// every plan ([`own_regions`]).
///
/// # Errors
/// The GPU, and the regions that a fact keeps though they have not one place, or that no fact keeps
/// though they have.
pub fn agree(
    gpu: u64,
    here: &BTreeSet<usize>,
    kept: &BTreeSet<usize>,
    own: &BTreeSet<usize>,
) -> Result<(), String> {
    let moved: Vec<_> = kept.intersection(own).collect();
    if !moved.is_empty() {
        return Err(format!(
            "GPU {gpu}: an entry fact keeps the regions {moved:?}, and they have not one place in all plans"
        ));
    }
    let chance: Vec<_> = here
        .iter()
        .filter(|l| !kept.contains(l) && !own.contains(l))
        .collect();
    if !chance.is_empty() {
        return Err(format!(
            "GPU {gpu}: no entry fact keeps the regions {chance:?}, though they have one place in all plans"
        ));
    }
    Ok(())
}

/// One store of pages.
pub struct Pages {
    /// The number of its page 0 among those of all stores.
    pub first: u64,
    /// How many pages it has.
    pub count: u64,
    /// The layers that it holds, by their numbers in the model.
    pub layers: Vec<usize>,
    /// Where each layer's part of page 0 starts.
    pub at: Vec<u64>,
    /// The bytes of each layer's part of a page.
    pub part: Vec<u64>,
    /// The rows of a page. 1 until whoever knows the model says it.
    pub cells: u32,
    /// For how many words each layer keeps one entry: 1 where it keeps a row of each. 1 until
    /// whoever knows the model says it.
    pub blocks: Vec<u64>,
    /// The bytes of a page that has every layer's part. `None` where each layer has a region of
    /// pages of its own.
    pub whole: Option<u64>,
    /// Those of its layers for which the GPU has memory and that no plan writes there. No step
    /// changes them.
    pub idle: BTreeSet<usize>,
}

impl Pages {
    /// How far layer `l`'s part of the next page is.
    pub fn stride(&self, l: usize) -> u64 {
        self.whole.unwrap_or(self.part[l])
    }

    /// Those of `pages` that are its own, by their places here.
    pub fn own(&self, pages: &[u64]) -> Vec<u64> {
        pages
            .iter()
            .filter_map(|p| p.checked_sub(self.first))
            .filter(|p| *p < self.count)
            .collect()
    }

    /// The runs of equal pieces that the store is: the layer, where its page 0 starts, and the
    /// bytes of a page there. One run where a page holds every layer.
    pub fn runs(&self) -> Vec<(usize, u64, u64)> {
        match self.whole {
            Some(bytes) => vec![(0, self.at[0], bytes)],
            None => (0..self.at.len())
                .map(|l| (l, self.at[l], self.part[l]))
                .collect(),
        }
    }

    /// Whether the byte at `x` is one of its pages'.
    pub fn holds(&self, x: u64) -> bool {
        self.runs()
            .into_iter()
            .any(|(_, at, bytes)| (at..at + self.count * bytes).contains(&x))
    }

    /// The layer in whose part of page 0 the byte at `x` lies.
    pub fn in_page_0(&self, x: u64) -> Option<usize> {
        self.at
            .iter()
            .zip(&self.part)
            .position(|(at, bytes)| (*at..at + bytes).contains(&x))
    }

    /// How many entries of each layer the rows `rows`, pages and places there, end: the layer, for
    /// how many words it keeps an entry, and the entries.
    pub fn ends(&self, rows: &[(u64, u32)]) -> Vec<(usize, u64, usize)> {
        let mine = |r: &&(u64, u32)| (self.first..self.first + self.count).contains(&r.0);
        let ended = |block: u64| {
            rows.iter()
                .filter(mine)
                .filter(|r| (u64::from(r.1) + 1).is_multiple_of(block))
                .count()
        };
        self.written()
            .into_iter()
            .map(|(layer, block)| (layer, block, ended(block)))
            .collect()
    }

    /// The layers that some plan writes on this GPU, each with the words of its blocks.
    pub fn written(&self) -> Vec<(usize, u64)> {
        let of = self
            .layers
            .iter()
            .zip(&self.blocks)
            .map(|(layer, block)| (*layer, *block));
        of.filter(|x| !self.idle.contains(&x.0)).collect()
    }

    /// The bytes of `pages`, neighbours joined: whole pages where a page holds every layer, else
    /// each layer's parts.
    pub fn pieces(&self, pages: &[u64]) -> Vec<(u64, usize)> {
        let mut sorted = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut out: Vec<(u64, usize)> = vec![];
        for (_, base, bytes) in self.runs() {
            for (i, p) in sorted.iter().enumerate() {
                let at = base + p * bytes;
                match out.last_mut() {
                    // A layer's first piece begins anew: the layers are allocations of their own,
                    // and those may lie side by side.
                    Some(l) if i > 0 && l.0 + l.1 as u64 == at => l.1 += to_usize(bytes),
                    _ => out.push((at, to_usize(bytes))),
                }
            }
        }
        out
    }

    /// Which layer, page and byte of the part address `x` is.
    fn of(&self, x: u64) -> (usize, u64, u64) {
        if let Some(bytes) = self.whole {
            let (from, part) = (x - self.at[0], self.part[0]);
            return (
                to_usize(from % bytes / part),
                from / bytes,
                from % bytes % part,
            );
        }
        let l = (0..self.at.len())
            .filter(|l| self.at[*l] <= x)
            .max_by_key(|l| self.at[*l])
            .unwrap_or(0);
        (
            l,
            (x - self.at[l]) / self.part[l],
            (x - self.at[l]) % self.part[l],
        )
    }
}

/// A store of pages on a GPU, of `count` pages of `bytes` bytes in all its layers, by where the
/// plan's buffers of it, `pools`, lie: with every layer's part in a page, each buffer goes to the
/// store's end; else each layer has a region of pages of its own. Its layers and its pages have the
/// numbers that they have there.
///
/// `bytes`: those of a page in all of these layers, where somebody says it.
///
/// # Errors
/// The buffers lie in neither way.
pub fn pool_of(pools: &[(u64, u64)], count: u64, bytes: Option<u64>) -> Result<Pages, String> {
    let at: Vec<u64> = pools.iter().map(|x| x.0).collect();
    let layers = at.len() as u64;
    let end = pools.first().ok_or("a model without pages")?.1;
    let neither =
        || format!("the pool's {layers} layers lie neither page by page nor layer by layer");
    if count == 0 {
        return Err("a store without a page".into());
    }
    // One layer has its region, whatever the layout.
    let (part, whole) = if at.len() > 1 && pools.iter().all(|x| x.1 == end) {
        let part = at[1].checked_sub(at[0]).ok_or_else(neither)?;
        let right = at.iter().zip(0..).all(|(lo, l)| *lo == at[0] + l * part)
            && end == at[0] + count * part * layers;
        (right.then(|| vec![part; at.len()]), Some(part * layers))
    } else {
        let part = |(lo, hi): &(u64, u64)| {
            hi.checked_sub(*lo)
                .filter(|n| n.is_multiple_of(count))
                .map(|n| n / count)
        };
        (pools.iter().map(part).collect(), None)
    };
    let part = part
        .filter(|p| p.iter().all(|n| *n > 0))
        .ok_or_else(neither)?;
    if let Some(bytes) = bytes.filter(|bytes| part.iter().sum::<u64>() != *bytes) {
        return Err(format!(
            "the layers have {part:?} bytes of a page, and the store says {bytes} in all"
        ));
    }
    Ok(Pages {
        first: 0,
        count,
        layers: (0..at.len()).collect(),
        blocks: vec![1; at.len()],
        cells: 1,
        at,
        part,
        whole,
        idle: BTreeSet::new(),
    })
}
