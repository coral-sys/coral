//! Linear terms over a view's coordinates, the parameters and index words, for the search of
//! [`super::pieces`].
use crate::data::*;
use crate::ids::{BufferIxWire, ParamIxWire};

/// A variable of a [`Form`].
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum VarKey {
    Dim(u64),
    Param(u64),
    /// The word of a buffer (its integer type and its index).
    Word(u64, u8, Box<Form>),
}

/// A linear term with one coefficient a variable, none of them 0.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Form {
    pub constant: i64,
    pub terms: Terms,
}

/// The coefficient of each variable, the variables in their order. A form has a few, and a search
/// makes millions of forms, so they stand in one short list.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Terms(Vec<(VarKey, i64)>);

impl Terms {
    /// Of terms in the order of their variables, each once, as a filter of another form's are.
    pub fn in_order(all: impl Iterator<Item = (VarKey, i64)>) -> Terms {
        let all: Vec<(VarKey, i64)> = all.collect();
        debug_assert!(all.windows(2).all(|x| x[0].0 < x[1].0));
        Terms(all)
    }

    fn place(&self, v: &VarKey) -> Result<usize, usize> {
        self.0.binary_search_by(|(x, _)| x.cmp(v))
    }

    pub fn get(&self, v: &VarKey) -> Option<&i64> {
        self.place(v).ok().map(|at| &self.0[at].1)
    }

    pub fn contains_key(&self, v: &VarKey) -> bool {
        self.place(v).is_ok()
    }

    pub fn remove(&mut self, v: &VarKey) -> Option<i64> {
        self.place(v).ok().map(|at| self.0.remove(at).1)
    }

    pub fn first_key_value(&self) -> Option<(&VarKey, &i64)> {
        self.iter().next()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&VarKey, &i64)> + Clone {
        self.0.iter().map(|(v, k)| (v, k))
    }

    pub fn keys(&self) -> impl Iterator<Item = &VarKey> {
        self.0.iter().map(|(v, _)| v)
    }

    pub fn values(&self) -> impl Iterator<Item = &i64> {
        self.0.iter().map(|(_, k)| k)
    }

    pub fn into_keys(self) -> impl Iterator<Item = VarKey> {
        self.0.into_iter().map(|(v, _)| v)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The sums with `k` times `other`; one that comes to 0 is left out.
    fn with(&self, other: &Terms, k: i64) -> Option<Terms> {
        let mut all = Vec::with_capacity(self.0.len() + other.0.len());
        let mut mine = self.0.iter().peekable();
        for (v, c) in &other.0 {
            let more = c.checked_mul(k)?;
            while let Some(x) = mine.next_if(|(x, _)| x < v) {
                all.push(x.clone());
            }
            let sum = match mine.next_if(|(x, _)| x == v) {
                Some((_, had)) => had.checked_add(more)?,
                None => more,
            };
            if sum != 0 {
                all.push((v.clone(), sum));
            }
        }
        all.extend(mine.cloned());
        Some(Terms(all))
    }
}

const KINDS: [WordKindWire; 4] = [
    WordKindWire::U8,
    WordKindWire::U32,
    WordKindWire::I32,
    WordKindWire::U64,
];

impl Form {
    pub fn constant(constant: i64) -> Form {
        Form {
            constant,
            terms: Terms::default(),
        }
    }

    pub fn var(v: VarKey) -> Form {
        Form {
            constant: 0,
            terms: Terms(vec![(v, 1)]),
        }
    }

    /// `l`, or `None` when it has a product or an item's quotient or remainder, which no
    /// certificate covers.
    pub fn of(l: &LinearWire) -> Option<Form> {
        let mut f = Form::constant(l.constant);
        for (k, v) in &l.terms {
            let key = match v {
                VarWire::Dim(d) => VarKey::Dim(*d),
                VarWire::Param(p) => VarKey::Param(p.0),
                _ => return None,
            };
            f.add(key, *k)?;
        }
        l.stride_terms.is_empty().then_some(f)
    }

    /// `a`, with its words as variables.
    pub fn of_affine(a: &AffineWire) -> Option<Form> {
        let mut f = Form::of(&a.linear)?;
        for (k, w) in &a.words {
            f.add(word_key(w)?, *k)?;
        }
        Some(f)
    }

    fn add(&mut self, v: VarKey, k: i64) -> Option<()> {
        match self.terms.place(&v) {
            Ok(at) => {
                let sum = self.terms.0[at].1.checked_add(k)?;
                if sum == 0 {
                    self.terms.0.remove(at);
                } else {
                    self.terms.0[at].1 = sum;
                }
            }
            Err(at) if k != 0 => self.terms.0.insert(at, (v, k)),
            Err(_) => {}
        }
        Some(())
    }

    /// The sum with `k` times `other`.
    pub fn with(&self, other: &Form, k: i64) -> Option<Form> {
        Some(Form {
            constant: self.constant.checked_add(other.constant.checked_mul(k)?)?,
            terms: self.terms.with(&other.terms, k)?,
        })
    }

    pub fn plus(mut self, c: i64) -> Option<Form> {
        self.constant = self.constant.checked_add(c)?;
        Some(self)
    }

    pub fn scaled(&self, k: i64) -> Option<Form> {
        Form::constant(0).with(self, k)
    }

    /// The term divided by `k`, if it divides every part.
    pub fn divided(&self, k: i64) -> Option<Form> {
        let part = |c: i64| (c.checked_rem(k)? == 0).then(|| c / k);
        let terms = self
            .terms
            .iter()
            .map(|(v, c)| Some((v.clone(), part(*c)?)))
            .collect::<Option<Vec<_>>>()?;
        Some(Form {
            constant: part(self.constant)?,
            terms: Terms(terms),
        })
    }

    /// The term with `with[k]` for coordinate `k`, in the words' indices too; `None` when one is
    /// missing.
    pub fn at(&self, with: &[Option<Form>]) -> Option<Form> {
        let mut f = Form::constant(self.constant);
        for (v, k) in self.terms.iter() {
            match v {
                VarKey::Dim(d) => f = f.with(with.get(*d as usize)?.as_ref()?, *k)?,
                VarKey::Param(_) => f.add(v.clone(), *k)?,
                VarKey::Word(b, kind, index) => {
                    f.add(VarKey::Word(*b, *kind, Box::new(index.at(with)?)), *k)?
                }
            }
        }
        Some(f)
    }

    /// The words of the term.
    pub fn words(&self) -> impl Iterator<Item = (u64, u8, &Form)> {
        self.terms.keys().filter_map(|v| match v {
            VarKey::Word(b, kind, index) => Some((*b, *kind, &**index)),
            _ => None,
        })
    }

    /// The term without its words.
    pub fn wordless(&self) -> Form {
        let terms = self
            .terms
            .iter()
            .filter(|(v, _)| !matches!(v, VarKey::Word(..)));
        Form {
            constant: self.constant,
            terms: Terms::in_order(terms.map(|(v, k)| (v.clone(), *k))),
        }
    }

    /// The plan data of the term's part without words.
    pub fn linear(&self) -> LinearWire {
        let term = |(v, k): (&VarKey, &i64)| match v {
            VarKey::Dim(d) => Some((*k, VarWire::Dim(*d))),
            VarKey::Param(p) => Some((*k, VarWire::Param(ParamIxWire(*p)))),
            VarKey::Word(..) => None,
        };
        LinearWire {
            constant: self.constant,
            terms: self.terms.iter().filter_map(term).collect(),
            stride_terms: vec![],
        }
    }

    /// The plan data of the term with each word as a coordinate past the reader's `dims`, less its
    /// shift: `atoms` lists them in order.
    pub fn coordinates(&self, dims: usize, atoms: &[(Form, i64, i64)]) -> Option<LinearWire> {
        let mut f = self.wordless();
        for (v, k) in self
            .terms
            .iter()
            .filter(|(v, _)| matches!(v, VarKey::Word(..)))
        {
            let at = atoms.iter().position(|a| a.0 == Form::var(v.clone()))?;
            f = f.with(
                &Form::var(VarKey::Dim((dims + at) as u64)).plus(atoms[at].1.checked_neg()?)?,
                *k,
            )?;
        }
        Some(f.linear())
    }

    /// The plan data of the term.
    pub fn affine(&self) -> AffineWire {
        let word = |(v, k): (&VarKey, &i64)| match v {
            VarKey::Word(b, kind, index) => Some((
                *k,
                WordWire {
                    buffer: BufferIxWire(*b),
                    index: index.linear(),
                    kind: KINDS[*kind as usize],
                },
            )),
            _ => None,
        };
        AffineWire {
            linear: self.linear(),
            words: self.terms.iter().filter_map(word).collect(),
        }
    }
}

/// The variable a word is.
fn word_key(w: &WordWire) -> Option<VarKey> {
    Some(VarKey::Word(
        w.buffer.0,
        w.kind as u8,
        Box::new(Form::of(&w.index)?),
    ))
}
