//! The choice of a kernel by need. **Untrusted**: a plan builder asks [`KernelCatalogWire::select`]
//! for the kernel that covers the next nodes of the model graph. The checks never call it. A wrong
//! pick is refused by `verify_plan`, or costs speed.
//!
//! A kernel crate exports one `KernelCatalogWire` value; a root joins the crates it links
//! ([`KernelCatalogWire::join`]). An entry says what it covers as data ([`CoversWire`]), so one
//! `select` serves every catalog, whoever wrote it.
use crate::declared::OpModeWire;
use crate::data::{NodeIdWire, RegisteredSpecWire};
use crate::ids::ParamIxWire;
use crate::kernel::*;
use crate::normal::normal;
use std::collections::BTreeMap;
use std::fmt::Debug;

impl NeedWire<'_> {
    /// The policy row of `op`, if the table has it.
    pub fn op_spec(&self, op: &NeedOpWire) -> Option<&RegisteredSpecWire> {
        self.policy.ops.get(usize::try_from(op.op).ok()?)
    }

    /// The number format the model fixes for this node; `None` for a node that is no client input
    /// or output.
    pub fn leaf_format(&self, node: &NodeIdWire) -> Option<&RegisteredSpecWire> {
        self.leaves
            .iter()
            .find(|l| node.sub == 0 && l.node == node.base)
            .map(|l| &l.codec)
    }

    /// The frame parameter with this role.
    pub fn param(&self, role: &str) -> Option<ParamIxWire> {
        self.params.iter().find(|p| p.0 == role).map(|p| p.1)
    }

    /// The number the plan gives the codec with this id and these words. A contract's views name
    /// it.
    pub fn codec(&self, id: &str, words: &[u64]) -> Option<u64> {
        self.policy
            .codecs
            .iter()
            .position(|c| c.id == id && c.attributes == words)
            .map(|i| i as u64)
    }
}

impl WordRuleWire {
    /// The word `w` meets the condition.
    pub fn admits(&self, w: u64) -> bool {
        match self {
            WordRuleWire::Any => true,
            WordRuleWire::Is(x) => *x == w,
            WordRuleWire::OneOf(xs) => xs.contains(&w),
        }
    }
}

impl CoversWire {
    /// The entry covers the first `self.ops.len()` ops of `need`.
    pub fn matches(&self, need: &NeedWire<'_>) -> bool {
        !self.ops.is_empty() && self.takes(need) == self.ops.len() && self.followed(need)
    }

    /// Behind the ops that the entry covers stands the one that it names
    /// ([`CoversWire::followed_by`]), or it names none.
    fn followed(&self, need: &NeedWire<'_>) -> bool {
        self.followed_by.as_ref().is_none_or(|(op, words)| {
            need.ops
                .get(self.ops.len())
                .and_then(|o| need.op_spec(o))
                .is_some_and(|spec| {
                    spec.id == *op
                        && words.len() <= spec.attributes.len()
                        && words
                            .iter()
                            .zip(&spec.attributes)
                            .all(|(r, w)| r.admits(*w))
                })
        })
    }

    /// How many of `need`'s ops the entry takes, one by one from the first on: 0 where the entry as
    /// a whole (its target, rows, items and parts) is not for this need.
    pub fn takes(&self, need: &NeedWire<'_>) -> usize {
        let whole = self.target == need.target
            && self.buckets.contains(&need.bucket)
            && self.items.contains(&need.item)
            && self.takes_part(need);
        if !whole {
            return 0;
        }
        let same = |(p, o): &(&OpPatternWire, &NeedOpWire)| {
            p.mode == o.mode
                && p.steps == o.steps
                && need.op_spec(o).is_some_and(|spec| {
                    p.op == spec.id
                        && p.words.len() == spec.attributes.len()
                        && p.words
                            .iter()
                            .zip(&spec.attributes)
                            .all(|(r, w)| r.admits(*w))
                })
                && p.len.admits(o.len)
        };
        self.ops.iter().zip(&need.ops).take_while(same).count()
    }

    /// One of the entry's parts is the need's.
    fn takes_part(&self, need: &NeedWire<'_>) -> bool {
        self.parts.iter().any(|p| match (p, need.part) {
            (PartPatternWire::Whole, PartNeedWire::Whole) => true,
            (
                PartPatternWire::Split { axis, count },
                PartNeedWire::Split {
                    axis: a,
                    index,
                    count: n,
                },
            ) => *axis == a && *count == n && index < n,
            (PartPatternWire::Copy { count }, PartNeedWire::Copy { rank, count: n }) => {
                *count == n && rank < n
            }
            (PartPatternWire::AllRanks { count }, PartNeedWire::AllRanks { count: n }) => {
                // The step that has to follow is no part of the unit, and the need lists it.
                let listed = self.ops.len() + usize::from(self.followed_by.is_some());
                *count == n && listed == need.ops.len()
            }
            (PartPatternWire::ByRows { count }, PartNeedWire::ByRows { count: n })
            | (PartPatternWire::Alike { count }, PartNeedWire::Alike { count: n }) => *count == n,
            _ => false,
        })
    }

    /// **What the entry has otherwise than `need` asks**, a line for each thing that
    /// [`CoversWire::matches`] compares: of the entry as a whole, and of its op `at` against the
    /// need's op there. At the op where [`CoversWire::takes`] ends there is no line exactly when
    /// the entry matches. For a refusal's words alone: nothing is chosen by it.
    pub fn mismatches(&self, need: &NeedWire<'_>, at: usize) -> Vec<String> {
        fn line(same: bool, what: &str, has: impl Debug, asked: impl Debug) -> Option<String> {
            (!same).then(|| format!("{what}: {asked:?} is asked for, and the entry has {has:?}"))
        }
        let part = self.takes_part(need);
        let mut all = vec![
            line(
                self.target == need.target,
                "target",
                &self.target,
                &need.target,
            ),
            line(
                self.buckets.contains(&need.bucket),
                "rows",
                &self.buckets,
                need.bucket,
            ),
            line(
                self.items.contains(&need.item),
                "item",
                &self.items,
                need.item,
            ),
            // An entry over all ranks takes its need whole, so there the number of ops is a part of
            // the match.
            match need.part {
                PartNeedWire::AllRanks { .. } => line(
                    part,
                    "part and ops",
                    (&self.parts, self.ops.len()),
                    (need.part, need.ops.len()),
                ),
                _ => line(part, "part", &self.parts, need.part),
            },
        ];
        if self.ops.is_empty() {
            all.push(Some("op: the entry covers none".into()));
        }
        match (self.ops.get(at), need.ops.get(at)) {
            (Some(p), Some(o)) => {
                all.push(line(p.mode == o.mode, "mode", p.mode, o.mode));
                all.push(line(p.steps == o.steps, "steps", p.steps, o.steps));
                if let Some(spec) = need.op_spec(o) {
                    all.push(line(p.op == spec.id, "op", &p.op, &spec.id));
                    let words = p.words.len() == spec.attributes.len()
                        && p.words
                            .iter()
                            .zip(&spec.attributes)
                            .all(|(rule, word)| rule.admits(*word));
                    all.push(line(words, "words", &p.words, &spec.attributes));
                } else {
                    all.push(Some(format!(
                        "op: the plan's table has no row {}, which is asked for",
                        o.op
                    )));
                }
                all.push(line(p.len.admits(o.len), "len", &p.len, o.len));
            }
            (Some(p), None) => all.push(Some(format!(
                "op: the entry goes on with {:?}, and no such node follows",
                p.op
            ))),
            (None, behind) => {
                let row = behind
                    .and_then(|o| need.op_spec(o))
                    .map(|spec| (&spec.id, &spec.attributes));
                all.push(line(
                    self.followed(need),
                    "op behind them",
                    &self.followed_by,
                    row,
                ));
            }
        }
        all.into_iter().flatten().collect()
    }
}

/// Why catalogs were not joined.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum JoinError {
    /// Two entries have this id.
    DuplicateEntry(String),
    /// This entry covers no op, so it would never be chosen.
    EmptyPattern(String),
    /// Two code objects have this digest and different bytes.
    ImageConflict([u8; 32]),
    /// Two lists of classes are for this number of GPUs.
    DuplicateClasses(u64),
}

/// Why no kernel was chosen.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SelectError {
    /// The need lists no op.
    EmptyNeed,
    /// The need's op, at this position, is not in the plan's op table.
    NoSuchOp(usize),
    /// No entry covers the need's first op.
    Uncovered(Box<Uncovered>),
    /// These entries cover equally many ops, and no other covers more.
    Ambiguous {
        /// The number of ops each covers.
        ops: usize,
        /// Their ids, sorted.
        entries: Vec<String>,
    },
    /// The chosen entry could not build its contract, for this cause.
    NotBuilt(String, &'static str),
}

/// The op no entry covers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Uncovered {
    /// The target.
    pub target: String,
    /// The node, as base and sub.
    pub node: (u64, u64),
    /// The op family's id.
    pub op: String,
    /// The attribute words.
    pub words: Vec<u64>,
    /// The value's element count.
    pub len: u64,
    /// The rows.
    pub bucket: BatchBucketWire,
    /// The item form.
    pub item: ItemFormWire,
    /// The part.
    pub part: PartNeedWire,
    /// What is to be done with the node's value.
    pub mode: OpModeWire,
    /// The steps that it is wanted for: every step, or those that give an output.
    pub steps: StepsWire,
}

/// The entry that comes closest to a need that none covers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ClosestEntry {
    /// Its id.
    pub entry: String,
    /// How many of the need's ops it takes, from the first on. 0: it begins with the same op, and
    /// does not take it.
    pub matched_ops: usize,
    /// How many ops it covers.
    pub total_ops: usize,
    /// Why it takes no more ([`CoversWire::mismatches`]).
    pub differs: Vec<String>,
}

/// The chosen kernel.
pub struct ChosenKernel<'a> {
    /// The entry.
    pub entry: &'a KernelEntryWire,
    /// How many of the need's ops it covers.
    pub covered: usize,
    /// Its contract for this need.
    pub built: BuiltWire,
}

impl KernelCatalogWire {
    /// One catalog of `parts`. All parts are treated alike.
    pub fn join(parts: Vec<KernelCatalogWire>) -> Result<KernelCatalogWire, JoinError> {
        let mut out = KernelCatalogWire::default();
        let mut ids = BTreeMap::new();
        let mut images: BTreeMap<[u8; 32], usize> = BTreeMap::new();
        for part in parts {
            for e in part.entries {
                if e.covers.ops.is_empty() {
                    return Err(JoinError::EmptyPattern(e.id));
                }
                if ids.insert(e.id.clone(), ()).is_some() {
                    return Err(JoinError::DuplicateEntry(e.id));
                }
                out.entries.push(e);
            }
            for l in part.weight_relayouts {
                if ids.insert(l.id.clone(), ()).is_some() {
                    return Err(JoinError::DuplicateEntry(l.id));
                }
                out.weight_relayouts.push(l);
            }
            for i in part.images {
                match images.get(&i.digest) {
                    Some(at) if out.images[*at].bytes != i.bytes => {
                        return Err(JoinError::ImageConflict(i.digest))
                    }
                    Some(_) => {}
                    None => {
                        images.insert(i.digest, out.images.len());
                        out.images.push(i);
                    }
                }
            }
            for c in part.batch_buckets {
                if out.classes_on(c.devices).is_some() {
                    return Err(JoinError::DuplicateClasses(c.devices));
                }
                out.batch_buckets.push(c);
            }
        }
        Ok(out)
    }

    /// The classes of steps on `devices` GPUs, if there is a list for that number.
    pub fn classes_on(&self, devices: u64) -> Option<&[BatchBucketWire]> {
        self.batch_buckets
            .iter()
            .find(|c| c.devices == devices)
            .map(|c| c.buckets.as_slice())
    }

    /// The entry named `id`, for a builder that wants one exact kernel.
    pub fn by_id(&self, id: &str) -> Option<&KernelEntryWire> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// The entry that covers the most ops of `need`, from its first op on. Two that cover equally
    /// many are refused, never ordered; a need that no entry covers is refused with the node and
    /// its shape. The contract comes back in its sorted form ([`normal`]): one with an origin was
    /// sorted in its declaration's numbers ([`crate::contract_entry::built`]), any other is here.
    pub fn select(&self, need: &NeedWire<'_>) -> Result<ChosenKernel<'_>, SelectError> {
        self.select_by(need, |build| build.of(need))
    }

    /// [`KernelCatalogWire::select`], with the entry's contract for `need` as `ask` has it of the
    /// entry's build.
    ///
    /// # Errors
    /// As [`KernelCatalogWire::select`].
    pub fn select_by(
        &self,
        need: &NeedWire<'_>,
        ask: impl FnOnce(&KernelBuild) -> Result<BuiltWire, &'static str>,
    ) -> Result<ChosenKernel<'_>, SelectError> {
        let first = need.ops.first().ok_or(SelectError::EmptyNeed)?;
        if let Some(at) = need.ops.iter().position(|o| need.op_spec(o).is_none()) {
            return Err(SelectError::NoSuchOp(at));
        }
        let spec = need.op_spec(first).ok_or(SelectError::NoSuchOp(0))?;
        let fits: Vec<&KernelEntryWire> = self
            .entries
            .iter()
            .filter(|e| e.covers.matches(need))
            .collect();
        let Some(covered) = fits.iter().map(|e| e.covers.ops.len()).max() else {
            return Err(SelectError::Uncovered(Box::new(Uncovered {
                target: need.target.clone(),
                node: (first.node.base.0, first.node.sub),
                op: spec.id.clone(),
                words: spec.attributes.clone(),
                len: first.len,
                bucket: need.bucket,
                item: need.item,
                part: need.part,
                mode: first.mode,
                steps: first.steps,
            })));
        };
        let best: Vec<&KernelEntryWire> = fits
            .into_iter()
            .filter(|e| e.covers.ops.len() == covered)
            .collect();
        match best[..] {
            [entry] => {
                let sorted = |built: BuiltWire| {
                    if built.origin.is_some() {
                        return Ok(built);
                    }
                    let before = built.run_first.map(normal).transpose()?;
                    Ok(BuiltWire {
                        contract: normal(built.contract)?,
                        run_first: before,
                        ..built
                    })
                };
                match ask(&entry.build).and_then(sorted) {
                    Ok(built) => Ok(ChosenKernel {
                        entry,
                        covered,
                        built,
                    }),
                    Err(cause) => Err(SelectError::NotBuilt(entry.id.clone(), cause)),
                }
            }
            _ => {
                let mut entries: Vec<String> = best.iter().map(|e| e.id.clone()).collect();
                entries.sort();
                Err(SelectError::Ambiguous {
                    ops: covered,
                    entries,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{AffineWire, AxisWire, BindingWire, ContractWire, LinearWire, PolicyWire};
    use crate::ids::NodeIxWire;

    const ROWS: BatchBucketWire = BatchBucketWire {
        requests: 8,
        tokens: 8,
    };

    fn build(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
        let linear = LinearWire {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        };
        let zero = || AffineWire {
            linear: LinearWire {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        };
        need.codec("t/bf16", &[]).ok_or("the plan has no bf16")?;
        Ok(BuiltWire {
            origin: None,
            contract: ContractWire {
                events: vec![],
                items: AffineWire {
                    linear,
                    words: vec![],
                },
                inputs: vec![],
                body: vec![],
                outputs: vec![],
            },
            run_first: None,
            binding: BindingWire {
                body_nodes: vec![],
                item_group: zero(),
                item_index: zero(),
                inputs: vec![],
                outputs: vec![],
            },
            buffers: vec![],
        })
    }

    fn entry(id: &str, ops: &[&str]) -> KernelEntryWire {
        let op = |o: &&str| OpPatternWire {
            mode: OpModeWire::Compute,
            steps: StepsWire::All,
            op: o.to_string(),
            words: vec![WordRuleWire::Is(4096)],
            len: WordRuleWire::Any,
        };
        let covers = CoversWire {
            target: "cpu".into(),
            ops: ops.iter().map(op).collect(),
            buckets: vec![ROWS],
            items: vec![ItemFormWire::Row],
            parts: vec![PartPatternWire::Whole],
            followed_by: None,
        };
        KernelEntryWire {
            id: id.into(),
            covers,
            build: KernelBuild::Whole(build),
        }
    }

    /// Ops 0, 1 and 2 are add, norm and mul at 4096; op 3 is add at 4097 and op 4 has a word more.
    fn policy() -> PolicyWire {
        let row = |id: &str, words: Vec<u64>| RegisteredSpecWire {
            id: id.into(),
            attributes: words,
        };
        let ops = vec![
            row("add", vec![4096]),
            row("norm", vec![4096]),
            row("mul", vec![4096]),
            row("add", vec![4097]),
            row("add", vec![4096, 0]),
        ];
        PolicyWire {
            ops,
            codecs: vec![row("t/bf16", vec![])],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        }
    }

    fn need<'a>(policy: &'a PolicyWire, ops: &[u64]) -> NeedWire<'a> {
        let op = |(i, o): (usize, &u64)| NeedOpWire {
            node: NodeIdWire {
                base: NodeIxWire(i as u64 + 7),
                sub: 0,
            },
            mode: OpModeWire::Compute,
            steps: StepsWire::All,
            inputs: vec![],
            op: *o,
            len: 4096,
        };
        NeedWire {
            policy,
            leaves: &[],
            target: "cpu".into(),
            ops: ops.iter().enumerate().map(op).collect(),
            bucket: ROWS,
            max_picked_tokens: ROWS.requests,
            item: ItemFormWire::Row,
            part: PartNeedWire::Whole,
            second_state_layout: None,
            state_layout: None,
            params: vec![],
            rank: 0,
            device: 1,
            ranks: vec![1],
        }
    }

    fn catalog(entries: Vec<KernelEntryWire>) -> KernelCatalogWire {
        KernelCatalogWire::join(vec![KernelCatalogWire {
            entries,
            ..Default::default()
        }])
        .expect("distinct ids")
    }

    /// The id chosen, or the refusal.
    fn chosen(c: &KernelCatalogWire, n: &NeedWire<'_>) -> Result<(String, usize), SelectError> {
        c.select(n).map(|p| (p.entry.id.clone(), p.covered))
    }

    #[test]
    fn the_longer_cover_wins() {
        let p = policy();
        let c = catalog(vec![
            entry("t/add", &["add"]),
            entry("t/add-norm", &["add", "norm"]),
        ]);
        assert_eq!(
            chosen(&c, &need(&p, &[0, 1, 2])),
            Ok(("t/add-norm".into(), 2))
        );
        assert_eq!(chosen(&c, &need(&p, &[0, 2])), Ok(("t/add".into(), 1)));
    }

    #[test]
    fn a_tie_is_refused() {
        let p = policy();
        let c = catalog(vec![entry("t/b", &["add"]), entry("t/a", &["add"])]);
        let e = SelectError::Ambiguous {
            ops: 1,
            entries: vec!["t/a".into(), "t/b".into()],
        };
        assert_eq!(chosen(&c, &need(&p, &[0])), Err(e));
    }

    #[test]
    fn a_row_bucket_off_by_one_is_refused_with_its_node() {
        let p = policy();
        let c = catalog(vec![entry("t/add", &["add"])]);
        for bucket in [
            BatchBucketWire {
                requests: 9,
                ..ROWS
            },
            BatchBucketWire { tokens: 9, ..ROWS },
            BatchBucketWire { tokens: 7, ..ROWS },
        ] {
            match chosen(
                &c,
                &NeedWire {
                    bucket,
                    ..need(&p, &[0])
                },
            ) {
                Err(SelectError::Uncovered(u)) => {
                    assert_eq!(
                        (u.node, u.bucket, u.op),
                        ((7, 0), bucket, "add".to_string())
                    )
                }
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn target_words_item_and_part_must_match() {
        let p = policy();
        let c = catalog(vec![entry("t/add", &["add"])]);
        let part = PartNeedWire::Split {
            axis: AxisWire::Output,
            index: 0,
            count: 2,
        };
        let words = need(&p, &[3]);
        let arity = need(&p, &[4]);
        let base = || need(&p, &[0]);
        let target = NeedWire {
            target: "cuda:sm_90a:32".into(),
            ..base()
        };
        for n in [
            words,
            arity,
            target,
            NeedWire {
                item: ItemFormWire::Request,
                ..base()
            },
            NeedWire { part, ..base() },
        ] {
            assert!(matches!(chosen(&c, &n), Err(SelectError::Uncovered(_))));
        }
        assert_eq!(chosen(&c, &need(&p, &[])), Err(SelectError::EmptyNeed));
        assert_eq!(
            chosen(&c, &need(&p, &[0, 9])),
            Err(SelectError::NoSuchOp(1))
        );
    }

    /// An entry over all ranks covers a need of all ranks whole, of its own number of ranks, and no
    /// other need; and no other entry covers such a need.
    #[test]
    fn an_entry_over_all_ranks_covers_its_whole_need_or_nothing() {
        let p = policy();
        let mut all = entry("t/all", &["add", "norm"]);
        all.covers.parts = vec![PartPatternWire::AllRanks { count: 2 }];
        let c = catalog(vec![all, entry("t/add", &["add"])]);
        let asked = |ops: &[u64], part| {
            chosen(
                &c,
                &NeedWire {
                    part,
                    ..need(&p, ops)
                },
            )
            .ok()
        };
        let over = |count| PartNeedWire::AllRanks { count };
        assert_eq!(asked(&[0, 1], over(2)), Some(("t/all".into(), 2)));
        for (ops, part) in [
            (&[0, 1, 2][..], over(2)),
            (&[0], over(2)),
            (&[0, 1], over(4)),
        ] {
            assert_eq!(asked(ops, part), None, "{ops:?} {part:?}");
        }
        assert_eq!(
            asked(&[0, 1], PartNeedWire::Whole),
            Some(("t/add".into(), 1))
        );
    }

    /// An entry over all ranks that wants a step to follow is asked with that step behind its own,
    /// and covers its own alone.
    #[test]
    fn an_entry_over_all_ranks_sees_the_step_that_has_to_follow() {
        let p = policy();
        let mut last = entry("t/last", &["add", "norm"]);
        last.covers.parts = vec![PartPatternWire::AllRanks { count: 2 }];
        last.covers.followed_by = Some(("mul".into(), vec![]));
        let c = catalog(vec![last]);
        let asked = |ops: &[u64]| {
            let part = PartNeedWire::AllRanks { count: 2 };
            let need = NeedWire {
                part,
                ..need(&p, ops)
            };
            chosen(&c, &need).ok()
        };
        assert_eq!(asked(&[0, 1, 2]), Some(("t/last".into(), 2)));
        for ops in [&[0, 1][..], &[0, 1, 1], &[0, 1, 2, 2]] {
            assert_eq!(asked(ops), None, "{ops:?}");
        }
    }

    /// The lines of [`CoversWire::mismatches`] and the match go together: none where the entry
    /// matches, and one, which begins with what was changed, for each change that ends the match.
    #[test]
    fn what_differs_is_said_where_the_match_ends() {
        let p = policy();
        let e = entry("t/add", &["add"]).covers;
        let base = || need(&p, &[0]);
        let of = |change: fn(&mut NeedOpWire)| {
            let mut n = base();
            change(&mut n.ops[0]);
            n
        };
        assert!(e.matches(&base()) && e.mismatches(&base(), 0).is_empty());
        let split = PartNeedWire::Split {
            axis: AxisWire::Output,
            index: 0,
            count: 2,
        };
        for (n, what) in [
            (
                NeedWire {
                    target: "cuda:sm_90a:32".into(),
                    ..base()
                },
                "target",
            ),
            (
                NeedWire {
                    bucket: BatchBucketWire { tokens: 9, ..ROWS },
                    ..base()
                },
                "rows",
            ),
            (
                NeedWire {
                    item: ItemFormWire::Request,
                    ..base()
                },
                "item",
            ),
            (
                NeedWire {
                    part: split,
                    ..base()
                },
                "part",
            ),
            (of(|o| o.mode = OpModeWire::Gather), "mode"),
            (of(|o| o.steps = StepsWire::Emitting), "steps"),
            (need(&p, &[1]), "op"),
            (need(&p, &[3]), "words"),
        ] {
            let said = e.mismatches(&n, 0);
            assert!(
                !e.matches(&n) && said.len() == 1 && said[0].starts_with(&format!("{what}: ")),
                "{what}: {said:?}"
            );
        }
        let mut short = entry("t/add", &["add"]).covers;
        short.ops[0].len = WordRuleWire::Is(8);
        assert_eq!(
            short.mismatches(&base(), 0),
            ["len: 4096 is asked for, and the entry has Is(8)"]
        );
        let two = entry("t/add-norm", &["add", "norm"]).covers;
        assert_eq!(
            two.mismatches(&base(), 1),
            [r#"op: the entry goes on with "norm", and no such node follows"#]
        );
    }

    /// An op that the plan's table lacks ends the match, and is named.
    #[test]
    fn an_op_without_a_row_is_named() {
        let p = policy();
        let e = entry("t/add-norm", &["add", "norm"]).covers;
        for (ops, at) in [([9, 1], 0), ([0, 9], 1)] {
            let n = need(&p, &ops);
            assert!(!e.matches(&n));
            assert_eq!(
                e.mismatches(&n, at),
                ["op: the plan's table has no row 9, which is asked for"]
            );
        }
    }

    /// **An entry matches exactly when nothing differs at the op where it takes no more**, for each
    /// of these entries and needs; and an entry that is not over all ranks takes as many ops as its
    /// longest beginning that matches has.
    #[test]
    fn nothing_differs_exactly_where_the_entry_matches() {
        let p = policy();
        let split = PartPatternWire::Split {
            axis: AxisWire::Output,
            count: 2,
        };
        let mut entries = vec![entry("t/none", &[]).covers];
        for ops in [
            &["add"][..],
            &["norm"],
            &["add", "norm"],
            &["add", "mul"],
            &["add", "norm", "mul"],
        ] {
            for part in [
                PartPatternWire::Whole,
                split,
                PartPatternWire::Copy { count: 2 },
                PartPatternWire::AllRanks { count: 2 },
            ] {
                entries.push(CoversWire {
                    parts: vec![part],
                    ..entry("t/x", ops).covers
                });
            }
        }
        let mut needs = vec![];
        for ops in [
            &[][..],
            &[0],
            &[1],
            &[3],
            &[9],
            &[0, 1],
            &[0, 2],
            &[0, 9],
            &[0, 1, 2],
            &[0, 1, 2, 0],
        ] {
            for part in [
                PartNeedWire::Whole,
                PartNeedWire::Split {
                    axis: AxisWire::Output,
                    index: 1,
                    count: 2,
                },
                PartNeedWire::Copy { rank: 1, count: 2 },
                PartNeedWire::AllRanks { count: 2 },
                PartNeedWire::AllRanks { count: 4 },
            ] {
                let n = NeedWire {
                    part,
                    ..need(&p, ops)
                };
                needs.extend([
                    NeedWire {
                        item: ItemFormWire::Request,
                        ..n.clone()
                    },
                    n,
                ]);
            }
        }
        let (mut same, mut other) = (0, 0);
        for e in &entries {
            for n in &needs {
                let (takes, matches) = (e.takes(n), e.matches(n));
                let said = e.mismatches(n, takes);
                assert_eq!(
                    said.is_empty(),
                    matches,
                    "{e:?} takes {takes} of {:?}, {:?}: {said:?}",
                    n.ops,
                    n.part
                );
                if matches {
                    same += 1;
                } else {
                    other += 1;
                }
                if !matches!(n.part, PartNeedWire::AllRanks { .. }) {
                    let begins = |k: &usize| {
                        CoversWire {
                            ops: e.ops[..*k].to_vec(),
                            ..e.clone()
                        }
                        .matches(n)
                    };
                    assert_eq!(
                        takes,
                        (1..=e.ops.len()).rev().find(begins).unwrap_or(0),
                        "{e:?}: {:?}",
                        n.ops
                    );
                }
            }
        }
        assert!(same > 0 && other > 0, "{same} match, {other} do not");
    }

    #[test]
    fn a_kernel_that_stores_a_value_is_not_one_that_computes_it() {
        let p = policy();
        let mut store = entry("t/store", &["add"]);
        store.covers.ops[0].mode = OpModeWire::Store(1);
        let c = catalog(vec![entry("t/add", &["add"]), store]);
        let mut n = need(&p, &[0]);
        assert_eq!(chosen(&c, &n), Ok(("t/add".into(), 1)));
        n.ops[0].mode = OpModeWire::Store(1);
        assert_eq!(chosen(&c, &n), Ok(("t/store".into(), 1)));
        // Nor is it one that keeps the ends of blocks, and one for blocks of 4 is none for blocks
        // of 128.
        n.ops[0].mode = OpModeWire::Store(4);
        assert!(matches!(chosen(&c, &n), Err(SelectError::Uncovered(_))));
        let mut ends = entry("t/ends", &["add"]);
        ends.covers.ops[0].mode = OpModeWire::Store(4);
        let c = catalog(vec![ends]);
        assert_eq!(chosen(&c, &n), Ok(("t/ends".into(), 1)));
        for other in [OpModeWire::Store(128), OpModeWire::Store(1)] {
            n.ops[0].mode = other;
            assert!(
                matches!(chosen(&c, &n), Err(SelectError::Uncovered(_))),
                "{other:?}"
            );
        }
    }

    /// Two kernels for the same op, each for its own reader. Without the word they are refused as
    /// equals; a need that ends there, or goes on otherwise, has none of them.
    #[test]
    fn the_op_that_follows_tells_two_kernels_of_one_op_apart() {
        let p = policy();
        let [plain, by_group, by_row] =
            ["t/plain", "t/by-group", "t/by-row"].map(|id| entry(id, &["add"]));
        let c = catalog(vec![by_group.clone(), by_row.clone()]);
        assert!(matches!(
            chosen(&c, &need(&p, &[0, 1])),
            Err(SelectError::Ambiguous { ops: 1, .. })
        ));
        let c = catalog(vec![
            by_group.before("norm", &[]),
            by_row.before("mul", &[WordRuleWire::Is(4096)]),
        ]);
        assert_eq!(chosen(&c, &need(&p, &[0, 1])), Ok(("t/by-group".into(), 1)));
        assert_eq!(
            chosen(&c, &need(&p, &[0, 2, 1])),
            Ok(("t/by-row".into(), 1))
        );
        for other in [&[0][..], &[0, 0], &[0, 0, 1]] {
            assert!(
                matches!(chosen(&c, &need(&p, other)), Err(SelectError::Uncovered(_))),
                "{other:?}"
            );
        }
        // The same family with another word is another op: ops 0 and 3 are both adds, of 4,096 and
        // of 4,097.
        let wide = catalog(vec![
            entry("t/norm", &["norm"]).before("add", &[WordRuleWire::Is(4097)])
        ]);
        assert_eq!(chosen(&wide, &need(&p, &[1, 3])), Ok(("t/norm".into(), 1)));
        assert!(matches!(
            chosen(&wide, &need(&p, &[1, 0])),
            Err(SelectError::Uncovered(_))
        ));
        // It is no op that the kernel computes: one that covers more goes first all the same.
        let c = catalog(vec![
            plain.before("norm", &[]),
            entry("t/both", &["add", "norm"]),
        ]);
        assert_eq!(chosen(&c, &need(&p, &[0, 1])), Ok(("t/both".into(), 2)));
    }

    #[test]
    fn an_entry_for_every_step_is_not_chosen_for_an_op_of_emitting_steps_only() {
        let p = policy();
        let mut head = entry("t/head", &["mul"]);
        head.covers.ops[0].steps = StepsWire::Emitting;
        let mut gather = entry("t/gather", &["norm"]);
        gather.covers.ops[0].mode = OpModeWire::Gather;
        let c = catalog(vec![entry("t/mul", &["mul"]), head, gather]);
        let mut n = need(&p, &[2]);
        assert_eq!(chosen(&c, &n), Ok(("t/mul".into(), 1)));
        n.ops[0].steps = StepsWire::Emitting;
        assert_eq!(chosen(&c, &n), Ok(("t/head".into(), 1)));
        let only_all = catalog(vec![entry("t/mul", &["mul"])]);
        assert!(matches!(
            chosen(&only_all, &n),
            Err(SelectError::Uncovered(_))
        ));
        let mut g = need(&p, &[1]);
        assert!(matches!(chosen(&c, &g), Err(SelectError::Uncovered(_))));
        g.ops[0].mode = OpModeWire::Gather;
        assert_eq!(chosen(&c, &g), Ok(("t/gather".into(), 1)));
    }

    #[test]
    fn a_copy_entry_serves_each_rank_and_nothing_else() {
        let p = policy();
        let mut e = entry("t/add-copy", &["add"]);
        e.covers.parts = vec![PartPatternWire::Copy { count: 2 }];
        let c = catalog(vec![e]);
        let copy = |rank, count| NeedWire {
            part: PartNeedWire::Copy { rank, count },
            ..need(&p, &[0])
        };
        assert!(chosen(&c, &copy(0, 2)).is_ok() && chosen(&c, &copy(1, 2)).is_ok());
        let split = NeedWire {
            part: PartNeedWire::Split {
                axis: AxisWire::Output,
                index: 0,
                count: 2,
            },
            ..need(&p, &[0])
        };
        for n in [copy(2, 2), copy(0, 4), split, need(&p, &[0])] {
            assert!(matches!(chosen(&c, &n), Err(SelectError::Uncovered(u)) if u.part == n.part));
        }
    }

    #[test]
    fn a_split_entry_serves_each_of_its_parts() {
        let p = policy();
        let mut e = entry("t/add-2", &["add"]);
        e.covers.parts = vec![PartPatternWire::Split {
            axis: AxisWire::Output,
            count: 2,
        }];
        let c = catalog(vec![e]);
        let part = |axis, index, count| NeedWire {
            part: PartNeedWire::Split { axis, index, count },
            ..need(&p, &[0])
        };
        assert!(chosen(&c, &part(AxisWire::Output, 1, 2)).is_ok());
        for n in [
            part(AxisWire::Output, 2, 2),
            part(AxisWire::Output, 0, 4),
            part(AxisWire::Reduction, 0, 2),
            need(&p, &[0]),
        ] {
            assert!(matches!(chosen(&c, &n), Err(SelectError::Uncovered(u)) if u.part == n.part));
        }
    }

    #[test]
    fn an_entry_that_cannot_build_says_why() {
        let p = PolicyWire {
            codecs: vec![],
            ..policy()
        };
        let c = catalog(vec![entry("t/add", &["add"])]);
        assert_eq!(
            chosen(&c, &need(&p, &[0])),
            Err(SelectError::NotBuilt(
                "t/add".into(),
                "the plan has no bf16"
            ))
        );
    }

    #[test]
    fn join_refuses_repeated_ids_empty_patterns_and_forged_images() {
        let one = |e| KernelCatalogWire {
            entries: vec![e],
            ..Default::default()
        };
        let twice = KernelCatalogWire::join(vec![
            one(entry("t/add", &["add"])),
            one(entry("t/add", &["mul"])),
        ]);
        assert_eq!(twice.err(), Some(JoinError::DuplicateEntry("t/add".into())));
        let empty = KernelCatalogWire::join(vec![one(entry("t/none", &[]))]);
        assert_eq!(empty.err(), Some(JoinError::EmptyPattern("t/none".into())));
        let image = |b: u8| KernelCatalogWire {
            weight_relayouts: vec![],
            images: vec![CodeImageWire {
                digest: [1; 32],
                bytes: vec![b],
            }],
            ..Default::default()
        };
        assert_eq!(
            KernelCatalogWire::join(vec![image(1), image(1)])
                .expect("same image")
                .images
                .len(),
            1
        );
        assert_eq!(
            KernelCatalogWire::join(vec![image(1), image(2)]).err(),
            Some(JoinError::ImageConflict([1; 32]))
        );
    }

    #[test]
    fn join_keeps_one_class_list_for_each_number_of_gpus() {
        let list = |devices, steps| BatchBucketListWire {
            devices,
            buckets: vec![BatchBucketWire {
                requests: 1,
                tokens: steps,
            }],
        };
        let part = |c| KernelCatalogWire {
            batch_buckets: vec![c],
            ..Default::default()
        };
        let both = KernelCatalogWire::join(vec![part(list(1, 1)), part(list(2, 8))])
            .expect("two numbers of GPUs");
        assert_eq!(both.classes_on(1), Some(&list(1, 1).buckets[..]));
        assert_eq!(both.classes_on(2), Some(&list(2, 8).buckets[..]));
        assert_eq!(both.classes_on(3), None);
        let twice = KernelCatalogWire::join(vec![part(list(2, 1)), part(list(2, 8))]);
        assert_eq!(twice.err(), Some(JoinError::DuplicateClasses(2)));
    }

    #[test]
    fn an_exact_kernel_is_found_by_id() {
        let c = catalog(vec![entry("t/add", &["add"])]);
        assert!(c.by_id("t/add").is_some() && c.by_id("t/mul").is_none());
    }
}
