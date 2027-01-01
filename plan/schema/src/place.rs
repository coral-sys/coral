//! Putting a built contract into a plan's frame. A kernel entry numbers its contract's buffers from
//! 0 and addresses each from its first byte ([`BuiltWire`]); [`place`] renames them to the frame's
//! buffers and moves what they hold. Plain Rust and **untrusted**, like the rest of a plan builder:
//! `verify_plan` checks what comes out.
use crate::data::*;
use crate::ids::BufferIxWire;
use crate::kernel::BuiltWire;

/// Where one buffer of a built contract lies in the frame.
pub struct Placed {
    /// The frame's buffer.
    pub buffer: BufferIxWire,
    /// The byte of that buffer where the contract's buffer starts. It reads parameters only.
    pub offset: LinearWire,
}

impl Placed {
    /// The whole buffer.
    pub fn whole(buffer: BufferIxWire) -> Placed {
        Placed {
            buffer,
            offset: LinearWire {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
        }
    }

    fn moved(&self) -> bool {
        self.offset.constant != 0 || !self.offset.terms.is_empty()
    }
}

/// Why a contract was not placed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlaceError {
    /// The list has another number of places than the entry has buffers.
    Count,
    /// The contract names this buffer of its own, and the list has no place for it.
    NoPlace(BufferIxWire),
    /// The place of this contract buffer starts at a byte that depends on more than parameters.
    NotFixed(BufferIxWire),
    /// The contract loads index words from this buffer of its own, and its place starts at a byte
    /// that is no constant multiple of the word's width.
    MovedTable(BufferIxWire),
    /// The start of a place does not fit in 64 bits when it is added to an offset.
    Overflow,
    /// The answer has a contract that runs before it, which is a unit of its own: it is taken out
    /// first.
    Before,
}

/// `built` with buffer `i` put at `places[i]`, in every view, index word, launch argument and
/// target of the contract and the binding.
pub fn place(
    built: BuiltWire,
    places: &[Placed],
) -> Result<(ContractWire, BindingWire), PlaceError> {
    let BuiltWire {
        contract,
        run_first: before,
        binding,
        buffers,
        origin: _,
    } = built;
    if buffers.len() != places.len() {
        return Err(PlaceError::Count);
    }
    if before.is_some() {
        return Err(PlaceError::Before);
    }
    put(contract, binding, places)
}

/// [`place`] of a contract and its binding whose buffers are those of a whole plan: `places` has
/// one for each of them, and is made once for all its units.
///
/// # Errors
/// What [`place`] says of a buffer without a place, or of a place that does not fit.
pub fn put(
    mut contract: ContractWire,
    mut binding: BindingWire,
    places: &[Placed],
) -> Result<(ContractWire, BindingWire), PlaceError> {
    let p = Places(places);
    p.contract(&mut contract)?;
    p.binding(&mut binding)?;
    Ok((contract, binding))
}

struct Places<'a>(&'a [Placed]);

type Done = Result<(), PlaceError>;

impl Places<'_> {
    fn of(&self, b: BufferIxWire) -> Result<&Placed, PlaceError> {
        let place = usize::try_from(b.0)
            .ok()
            .and_then(|i| self.0.get(i))
            .ok_or(PlaceError::NoPlace(b))?;
        let fixed = place.offset.stride_terms.is_empty()
            && place
                .offset
                .terms
                .iter()
                .all(|t| matches!(t.1, VarWire::Param(_)));
        if fixed {
            Ok(place)
        } else {
            Err(PlaceError::NotFixed(b))
        }
    }

    // Every function here takes its record apart with no `..`, so a new field fails to compile
    // until it is handled.
    fn contract(&self, k: &mut ContractWire) -> Done {
        let ContractWire {
            events,
            items,
            inputs,
            body,
            outputs,
        } = k;
        self.affine(items)?;
        for e in events {
            self.event(e)?;
        }
        for PortWire {
            view,
            members,
            zero,
            mirror: _,
            pin,
        } in inputs
        {
            self.view(view)?;
            self.affine(members)?;
            self.affines(zero)?;
            self.pin(pin)?;
        }
        for BodyNodeWire { op: _, args, len } in body {
            for a in args {
                match a {
                    OperandWire::Input(_) | OperandWire::Body(_) => {}
                    OperandWire::Carry {
                        init: _,
                        body: _,
                        cont,
                    } => self.affine(cont)?,
                    OperandWire::Extended {
                        init: _,
                        body: _,
                        count,
                        own: OwnItemsWire { last, every: _ },
                    } => {
                        self.affine(count)?;
                        self.affine(last)?;
                    }
                }
            }
            self.affine(len)?;
        }
        for OutputWire {
            view,
            source: _,
            live,
            pin,
        } in outputs
        {
            self.view(view)?;
            self.affines(live)?;
            self.pin(pin)?;
        }
        Ok(())
    }

    fn event(&self, e: &mut EventWire) -> Done {
        let EventWire {
            launches,
            preds: _,
            reads,
            writes,
            int_pre,
            int_post,
        } = e;
        for LaunchWire {
            kernel: _,
            rank: _,
            device: _,
            digest: _,
            grid,
            block,
            peer: _,
            args,
            comm: _,
        } in launches
        {
            self.affines(grid)?;
            self.affines(block)?;
            for a in args {
                match a {
                    ArgWire::Ptr { buffer, offset } => self.address(buffer, offset)?,
                    ArgWire::Scalar { value, width: _ } => self.affine(value)?,
                    ArgWire::Null => {}
                }
            }
        }
        for v in reads.iter_mut().chain(writes) {
            self.view(v)?;
        }
        for a in int_pre.iter_mut().chain(int_post) {
            self.fact(a)?;
        }
        Ok(())
    }

    fn binding(&self, b: &mut BindingWire) -> Done {
        let BindingWire {
            body_nodes: _,
            item_group,
            item_index,
            inputs,
            outputs,
        } = b;
        self.affine(item_group)?;
        self.affine(item_index)?;
        for t in inputs.iter_mut().chain(outputs) {
            self.target(t)?;
        }
        Ok(())
    }

    fn fact(&self, a: &mut AssertWire) -> Done {
        match a {
            AssertWire::Stores { view, target } => {
                self.view(view)?;
                self.target(target)
            }
            AssertWire::AllHold {
                rank: _,
                bounds: _,
                guards,
                conclusion: value,
            }
            | AssertWire::Distinct {
                rank: _,
                bounds: _,
                guards,
                value,
            } => {
                self.affines(guards)?;
                self.affine(value)
            }
            AssertWire::Apart { left, right } => {
                self.affines(&mut left.guards)?;
                self.affine(&mut left.value)?;
                self.affines(&mut right.guards)?;
                self.affine(&mut right.value)
            }
        }
    }

    fn target(&self, t: &mut TargetWire) -> Done {
        let TargetWire {
            node: _,
            group,
            index,
            element,
            pin,
        } = t;
        self.affine(group)?;
        self.affine(index)?;
        self.affine(element)?;
        self.pin(pin)
    }

    fn pin(&self, p: &mut Option<PinWire>) -> Done {
        match p {
            Some(PinWire { guards, count: _ }) => self.affines(guards),
            None => Ok(()),
        }
    }

    fn view(&self, v: &mut ViewWire) -> Done {
        let ViewWire {
            rank: _,
            bounds: _,
            guards,
            cells,
            write_units,
            codec: _,
            lane: _,
        } = v;
        self.affines(guards)?;
        for CellWire {
            buffer,
            offset,
            width: _,
        } in cells.iter_mut().chain(write_units)
        {
            self.address(buffer, offset)?;
        }
        Ok(())
    }

    /// Byte `offset` of the contract's `buffer`, as a byte of the frame's buffer.
    fn address(&self, buffer: &mut BufferIxWire, offset: &mut AffineWire) -> Done {
        self.affine(offset)?;
        let place = self.of(*buffer)?;
        let AffineWire { linear, words: _ } = offset;
        linear.constant = linear
            .constant
            .checked_add(place.offset.constant)
            .ok_or(PlaceError::Overflow)?;
        for (k, var) in &place.offset.terms {
            if let VarWire::Param(p) = var {
                linear.terms.push((*k, VarWire::Param(*p)));
            }
        }
        *buffer = place.buffer;
        Ok(())
    }

    fn affines(&self, s: &mut [AffineWire]) -> Done {
        s.iter_mut().try_for_each(|a| self.affine(a))
    }

    /// The index words of `a`, each moved with its buffer: a word's index counts words, so a buffer
    /// that starts `c` bytes into its place moves its words by `c / width`, which must divide and
    /// may not depend on parameters.
    fn affine(&self, a: &mut AffineWire) -> Done {
        let AffineWire { linear: _, words } = a;
        for (
            _,
            WordWire {
                buffer,
                index,
                kind,
            },
        ) in words
        {
            let place = self.of(*buffer)?;
            if place.moved() {
                let width = match kind {
                    WordKindWire::U8 => 1,
                    WordKindWire::U32 | WordKindWire::I32 => 4,
                    WordKindWire::U64 | WordKindWire::I64 => 8,
                };
                let c = place.offset.constant;
                if !place.offset.terms.is_empty() || c % width != 0 {
                    return Err(PlaceError::MovedTable(*buffer));
                }
                index.constant = index
                    .constant
                    .checked_add(c / width)
                    .ok_or(PlaceError::Overflow)?;
            }
            *buffer = place.buffer;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::{NodeIxWire, ParamIxWire};
    use crate::kernel::BufferRoleWire;

    fn linear(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
        LinearWire {
            constant,
            terms,
            stride_terms: vec![],
        }
    }

    /// `word`: the contract buffer it loads from.
    fn affine(word: u64) -> AffineWire {
        let w = WordWire {
            buffer: BufferIxWire(word),
            index: linear(0, vec![]),
            kind: WordKindWire::I32,
        };
        AffineWire {
            linear: linear(1, vec![(4, VarWire::Dim(0))]),
            words: vec![(1, w)],
        }
    }

    fn plain() -> AffineWire {
        AffineWire {
            linear: linear(8, vec![(4, VarWire::Dim(0))]),
            words: vec![],
        }
    }

    /// A view whose cells lie in buffer 0 and whose guard loads from buffer 1.
    fn view() -> ViewWire {
        let cell = || CellWire {
            buffer: BufferIxWire(0),
            offset: plain(),
            width: 4,
        };
        let (cells, write_units) = (vec![cell()], vec![cell()]);
        ViewWire {
            rank: 1,
            bounds: vec![],
            guards: vec![affine(1)],
            cells,
            write_units,
            codec: 0,
            lane: linear(0, vec![]),
        }
    }

    fn pin() -> Option<PinWire> {
        Some(PinWire {
            guards: vec![affine(1)],
            count: linear(1, vec![]),
        })
    }

    fn target() -> TargetWire {
        let node = NodeIdWire {
            base: NodeIxWire(0),
            sub: 0,
        };
        TargetWire {
            node,
            group: affine(1),
            index: affine(1),
            element: affine(1),
            pin: pin(),
        }
    }

    fn facts() -> Vec<AssertWire> {
        let (bounds, guards) = (Vec::new, || vec![affine(1)]);
        vec![
            AssertWire::Stores {
                view: view(),
                target: target(),
            },
            AssertWire::AllHold {
                rank: 0,
                bounds: bounds(),
                guards: guards(),
                conclusion: affine(1),
            },
            AssertWire::Distinct {
                rank: 0,
                bounds: bounds(),
                guards: guards(),
                value: affine(1),
            },
        ]
    }

    /// A contract and a binding that name a buffer in every place that can hold one.
    fn built() -> BuiltWire {
        let (grid, block) = (vec![affine(1)], vec![affine(1)]);
        let args = vec![
            ArgWire::Ptr {
                buffer: BufferIxWire(0),
                offset: plain(),
            },
            ArgWire::Null,
            ArgWire::Scalar {
                value: affine(1),
                width: 8,
            },
        ];
        let launch = LaunchWire {
            kernel: 0,
            rank: 0,
            device: 0,
            digest: vec![],
            grid,
            block,
            peer: None,
            args,
            comm: None,
        };
        let event = EventWire {
            launches: vec![launch],
            preds: vec![],
            reads: vec![view()],
            writes: vec![view()],
            int_pre: facts(),
            int_post: facts(),
        };
        let contract = ContractWire {
            events: vec![event],
            items: affine(1),
            inputs: vec![PortWire {
                view: view(),
                members: affine(1),
                zero: vec![affine(1)],
                mirror: None,
                pin: pin(),
            }],
            body: vec![BodyNodeWire {
                op: 0,
                args: vec![
                    OperandWire::Carry {
                        init: 0,
                        body: 0,
                        cont: affine(1),
                    },
                    OperandWire::Extended {
                        init: 0,
                        body: 0,
                        count: affine(1),
                        own: OwnItemsWire {
                            last: affine(1),
                            every: 1,
                        },
                    },
                ],
                len: affine(1),
            }],
            outputs: vec![OutputWire {
                view: view(),
                source: OperandWire::Body(0),
                live: vec![affine(1)],
                pin: pin(),
            }],
        };
        let (item_group, item_index) = (affine(1), affine(1));
        let binding = BindingWire {
            body_nodes: vec![],
            item_group,
            item_index,
            inputs: vec![target()],
            outputs: vec![target()],
        };
        let role = |b| BufferRoleWire {
            buffer: BufferIxWire(b),
            role: String::new(),
            bytes: Some(0),
            scratch: false,
            rank: None,
            persistent: false,
        };
        BuiltWire {
            origin: None,
            contract,
            run_first: None,
            binding,
            buffers: vec![role(0), role(1)],
        }
    }

    /// Every (buffer, offset) of the cells, and every buffer that index words are loaded from.
    #[derive(Default)]
    struct Named {
        cells: Vec<(u64, i64, usize)>,
        words: Vec<u64>,
    }

    impl Named {
        fn affines(&mut self, s: &[AffineWire]) {
            self.words
                .extend(s.iter().flat_map(|a| &a.words).map(|w| w.1.buffer.0));
        }

        fn address(&mut self, buffer: BufferIxWire, offset: &AffineWire) {
            self.affines(std::slice::from_ref(offset));
            self.cells
                .push((buffer.0, offset.linear.constant, offset.linear.terms.len()));
        }

        fn view(&mut self, v: &ViewWire) {
            self.affines(&v.guards);
            for c in v.cells.iter().chain(&v.write_units) {
                self.address(c.buffer, &c.offset);
            }
        }

        fn args(&mut self, args: &[ArgWire]) {
            for a in args {
                match a {
                    ArgWire::Ptr { buffer, offset } => self.address(*buffer, offset),
                    ArgWire::Scalar { value, .. } => self.affines(std::slice::from_ref(value)),
                    ArgWire::Null => {}
                }
            }
        }

        fn target(&mut self, t: &TargetWire) {
            for a in [&t.group, &t.index, &t.element] {
                self.words.extend(a.words.iter().map(|w| w.1.buffer.0));
            }
            self.affines(&t.pin.as_ref().expect("a pin").guards);
        }

        fn facts(&mut self, s: &[AssertWire]) {
            for a in s {
                match a {
                    AssertWire::Stores { view, target } => {
                        self.view(view);
                        self.target(target);
                    }
                    AssertWire::AllHold {
                        guards,
                        conclusion: value,
                        ..
                    }
                    | AssertWire::Distinct { guards, value, .. } => {
                        self.affines(guards);
                        self.affines(std::slice::from_ref(value));
                    }
                    AssertWire::Apart { left, right } => {
                        for f in [left, right] {
                            self.affines(&f.guards);
                            self.affines(std::slice::from_ref(&f.value));
                        }
                    }
                }
            }
        }
    }

    fn named(k: &ContractWire, b: &BindingWire) -> Named {
        let mut n = Named::default();
        let (e, port, out) = (&k.events[0], &k.inputs[0], &k.outputs[0]);
        n.args(&e.launches[0].args);
        for s in [
            &e.launches[0].grid,
            &e.launches[0].block,
            &port.zero,
            &out.live,
        ] {
            n.affines(s);
        }
        let [OperandWire::Carry { cont, .. }, OperandWire::Extended { count, own, .. }] =
            &k.body[0].args[..]
        else {
            panic!("a carry and an extended operand")
        };
        for a in [
            &k.items,
            &port.members,
            cont,
            count,
            &own.last,
            &k.body[0].len,
            &b.item_group,
            &b.item_index,
        ] {
            n.affines(std::slice::from_ref(a));
        }
        for v in [&e.reads[0], &e.writes[0], &port.view, &out.view] {
            n.view(v);
        }
        for p in [&port.pin, &out.pin] {
            n.affines(&p.as_ref().expect("a pin").guards);
        }
        n.facts(&e.int_pre);
        n.facts(&e.int_post);
        n.target(&b.inputs[0]);
        n.target(&b.outputs[0]);
        n
    }

    fn start(terms: Vec<(i64, VarWire)>) -> Placed {
        Placed {
            buffer: BufferIxWire(7),
            offset: linear(16, terms),
        }
    }

    #[test]
    fn every_buffer_is_renamed_and_every_cell_moved() {
        let before = named(&built().contract, &built().binding);
        assert!(
            before.cells.iter().all(|c| *c == (0, 8, 1)) && before.words.iter().all(|w| *w == 1)
        );
        let places = [
            start(vec![(32, VarWire::Param(ParamIxWire(3)))]),
            Placed::whole(BufferIxWire(9)),
        ];
        let (k, b) = place(built(), &places).expect("placed");
        let after = named(&k, &b);
        assert_eq!(
            (after.cells.len(), after.words.len()),
            (before.cells.len(), before.words.len())
        );
        assert!(
            after.cells.iter().all(|c| *c == (7, 24, 2)),
            "{:?}",
            after.cells
        );
        assert!(after.words.iter().all(|w| *w == 9), "{:?}", after.words);
        // 4 views and 2 facts that hold one, with a cell and a write unit each, and a pointer
        // argument.
        assert_eq!(after.cells.len(), 13);
    }

    #[test]
    fn a_missing_a_moving_and_a_shifted_table_place_are_refused() {
        let table = || Placed::whole(BufferIxWire(9));
        let refused = |places: &[Placed]| place(built(), places).err();
        assert_eq!(refused(&[start(vec![])]), Some(PlaceError::Count));
        let mut unlisted = built();
        unlisted.buffers.pop();
        assert_eq!(
            place(unlisted, &[start(vec![])]).err(),
            Some(PlaceError::NoPlace(BufferIxWire(1)))
        );
        assert_eq!(
            refused(&[start(vec![(1, VarWire::Dim(0))]), table()]),
            Some(PlaceError::NotFixed(BufferIxWire(0)))
        );
        // A table may start a multiple of its words' width into its place; any other start, or one
        // that reads a parameter, is refused.
        let at = |constant: i64, terms: Vec<(i64, VarWire)>| Placed {
            buffer: BufferIxWire(9),
            offset: linear(constant, terms),
        };
        assert_eq!(
            refused(&[table(), at(6, vec![])]),
            Some(PlaceError::MovedTable(BufferIxWire(1)))
        );
        assert_eq!(
            refused(&[table(), at(8, vec![(4, VarWire::Param(ParamIxWire(0)))])]),
            Some(PlaceError::MovedTable(BufferIxWire(1)))
        );
        // 8 bytes are two i32 words: every index word of that buffer moves by 2.
        let (k, _) = place(built(), &[table(), at(8, vec![])]).expect("placed");
        assert_eq!(k.events[0].reads[0].guards[0].words[0].1.index.constant, 2);
        let far = Placed {
            buffer: BufferIxWire(7),
            offset: linear(i64::MAX, vec![]),
        };
        assert_eq!(refused(&[far, table()]), Some(PlaceError::Overflow));
        assert_eq!(refused(&[table(), table()]), None);
    }
}
