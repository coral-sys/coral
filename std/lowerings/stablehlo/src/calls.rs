//! Kernels that a program takes as they are, each behind a fixed signature. One is a private
//! StableHLO function, whose text stands in the module byte for byte and is called by its name.
//! What it computes its role says, with the numbers that its [`PinnedCall::constants`] name; that
//! its body does so is trusted. Each text is made for the chips of one [`Generation`], and a
//! program takes those for its own alone. With an empty list every operator is emitted as plain
//! operations.
use crate::emit::NormInput;
use crate::ir::{Element, Type};
use crate::why::EmitError;
use vstd::prelude::*;

pub mod believed;
mod served;
#[cfg(test)]
mod tests;

verus! {

/// What a pinned kernel computes. The tables and shapes of each stand in `calls/calls.json` beside
/// this crate's source.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CallRole {
    /// Attends from each row over the pages of its request, which it only reads. It names by what a
    /// score is scaled, `score_scale_squared`. One whose pool may be read in two orders, or that
    /// has a window, names two numbers more: `keys_before_values`, 1 where a position has all
    /// heads' keys and then their values, and `window`, 0 for none.
    AttendPagedRead,
    /// The same over pages of latents, of which one weight makes every head's key and value.
    AttendLatentRead,
    /// What one chip gives to that from the pages that it has: its largest score, the sum of its
    /// weights and its weighed values.
    AttendLatentPart,
    /// Stores the keys and values of the step's rows, each at the place of its position in its
    /// request's pages, and attends over the pages as they are behind that store. The pool comes
    /// back in its own place.
    AttendPaged,
    /// Attends as [`CallRole::AttendPagedRead`] does, and only reads too, but the rows of a picture
    /// see all of it: behind the starts it takes `high`, a word a row, which neighbours of one
    /// request have in common where they are one picture's. What would have to be believed of four
    /// such texts is written down in [`believed::grouped`], and **it is not in force**: no list of
    /// believed kernels has one, and the proved check refuses a unit that calls one.
    AttendRunsRead,
    /// A recurrent layer's step for each request. No text in this tree has this role: the step is
    /// written in plain operations.
    RecurrentStep,
    /// What the experts of each row make of it, added up: 4-bit weights, and a list of tiles that
    /// says which row goes to which expert.
    ExpertsTiled,
}

/// The chips that a pinned kernel's text was made for. The text has sizes in it that were chosen
/// for them, and may name what other chips do not have, so no program for other chips calls it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Generation {
    /// TPU v5e.
    V5e,
    /// TPU v6e.
    V6e,
}

/// One pinned kernel, for one set of shapes. A store that it is given comes back as a result, and
/// only that one may be read afterwards.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PinnedCall {
    /// What it computes.
    pub role: CallRole,
    /// The chips that it is for.
    pub generation: Generation,
    /// The name of its function.
    pub name: String,
    /// The function's text, put into the module without being read.
    pub text: String,
    /// The SHA-256 of `text`, as the kernel's list pins it.
    pub sha256: [u8; 32],
    /// The types that it takes, on one chip.
    pub inputs: Vec<Type>,
    /// The types that it gives.
    pub outputs: Vec<Type>,
    /// The numbers inside it that no type shows, by name, each as a quotient of two whole numbers:
    /// what is added under a root, by what a score is scaled.
    pub constants: Vec<(String, u64, u64)>,
}

/// A pinned kernel, for what is said of a program: its role, and the digest that names its text.
pub ghost struct PinnedKernel {
    /// What it computes.
    pub role: CallRole,
    /// The SHA-256 of its text.
    pub sha256: Seq<u8>,
}

impl PinnedCall {
    /// The kernel, for what is said of a program.
    // verus-lint: allow(no-new-open-spec): one view of a kernel, which every proof about a call unfolds
    pub open spec fn kernel(self) -> PinnedKernel {
        PinnedKernel { role: self.role, sha256: self.sha256@ }
    }
}

} // verus!
impl PinnedCall {
    /// It has just these constants. Quotients are equal by their value, so 2 / 256 is 1 / 128.
    fn has_constants(&self, asked: &[(&str, u64, u64)]) -> bool {
        let is = |own: &(String, u64, u64), (name, over, under): &(&str, u64, u64)| {
            own.0 == *name
                && *under != 0
                && own.2 != 0
                && u128::from(own.1) * u128::from(*under) == u128::from(*over) * u128::from(own.2)
        };
        self.constants.len() == asked.len()
            && asked
                .iter()
                .all(|a| self.constants.iter().any(|own| is(own, a)))
    }
}

/// The kernels that a program may use, and the chips that it is written for.
///
/// There are two lists: [`pinned`], what the kernel library pins, and none, by [`plain`] or
/// [`plain_on`]. Nobody makes a third, so no program holds a kernel that the library does not
/// answer for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PinnedCalls {
    /// `None` with no kernel alone: plain operations are for any chips.
    generation: Option<Generation>,
    /// Whether plain operations are asked for by name. Without that an operator that has no kernel
    /// in the list is refused ([`PinnedCalls::or_plain`]).
    plain: bool,
    /// What a norm computes on, where it is given a rounded sum.
    norms: NormInput,
    calls: Vec<PinnedCall>,
    /// For tests of small units: from how many rows on the chips share out a step's rows, in place
    /// of what the unit itself says ([`crate::compose`]).
    #[cfg(test)]
    pub(crate) shared_from: Option<u64>,
}

impl PinnedCalls {
    /// The same kernels for a test whose small unit's rows are shared out from `rows` on.
    #[cfg(test)]
    pub(crate) const fn sharing_rows_from(mut self, rows: u64) -> Self {
        self.shared_from = Some(rows);
        self
    }

    /// Whether a store of keys and values promises the compiler that no place comes twice, where
    /// the launch asks it. On a v6e chip that is two and a half times as quick. A text for v5e
    /// makes no such promise.
    pub(crate) fn promises_that_places_differ(&self) -> bool {
        self.generation == Some(Generation::V6e)
    }

    /// Whether the first chip gives a row's experts and their weights to all chips in one sum over
    /// them. The texts for v5e stand as they were judged.
    pub(crate) fn sends_a_choice_with_its_weights(&self) -> bool {
        self.generation == Some(Generation::V6e)
    }

    /// The same kernels, for a target whose norms read `norms`. Of itself every list says
    /// [`NormInput::AsStored`], so the texts of a target that does not ask stand as they were
    /// judged.
    #[must_use]
    pub fn with_norms_of(mut self, norms: NormInput) -> Self {
        self.norms = norms;
        self
    }

    /// What a norm of the program computes on.
    pub(crate) fn norms(&self) -> NormInput {
        self.norms
    }

    /// Any kernels, for tests of what is done with a list.
    #[cfg(test)]
    pub(crate) const fn of(generation: Generation, calls: Vec<PinnedCall>) -> Self {
        PinnedCalls {
            generation: Some(generation),
            plain: false,
            norms: NormInput::AsStored,
            calls,
            #[cfg(test)]
            shared_from: None,
        }
    }

    /// All of them, those for other chips too, to be read.
    #[must_use]
    pub fn all(&self) -> &[PinnedCall] {
        &self.calls
    }

    /// The kernel for the program's chips that computes `role` with these constants, which are the
    /// operator's own, and takes and gives these types. One that says another constant, one more or
    /// one fewer computes something else, or nobody knows what.
    ///
    /// # Errors
    /// Two kernels of the list are so: which one a program calls is nobody's to choose by their
    /// order. Or none is so, or every one that is so is for other chips. Without a list ([`plain`])
    /// there is none, and that is no error.
    pub fn fitting(
        &self,
        role: CallRole,
        constants: &[(&str, u64, u64)],
        inputs: &[Type],
        outputs: &[Type],
    ) -> Result<Option<&PinnedCall>, EmitError> {
        let found = self.found(role, constants, inputs, outputs)?;
        if found.is_none() {
            self.or_plain(role, inputs)?;
        }
        Ok(found)
    }

    /// [`PinnedCalls::fitting`] for a kernel that does the work of two operators, which other
    /// kernels do one behind the other: that none is so is no error here, and `None`. **`None` does
    /// not say that the list is whole**: a kernel that is missing shows in the text's digest alone,
    /// and a start takes no text of another digest than its table's.
    ///
    /// # Errors
    /// Two kernels of the list are so, or every one that is so is for other chips.
    pub fn found(
        &self,
        role: CallRole,
        constants: &[(&str, u64, u64)],
        inputs: &[Type],
        outputs: &[Type],
    ) -> Result<Option<&PinnedCall>, EmitError> {
        let fits = |c: &&PinnedCall| {
            c.role == role
                && c.has_constants(constants)
                && c.inputs == inputs
                && c.outputs == outputs
        };
        let (own, others): (Vec<_>, Vec<_>) =
            (self.calls.iter().filter(fits)).partition(|c| Some(c.generation) == self.generation);
        match (&own[..], &others[..]) {
            (&[one], _) => Ok(Some(one)),
            (&[one, other, ..], _) => Err(EmitError::TwoKernels {
                one: one.name.clone(),
                other: other.name.clone(),
            }),
            (&[], &[other, ..]) => Err(EmitError::OtherChips {
                kernel: other.name.clone(),
                of: other.generation,
                wanted: self.generation,
            }),
            (&[], &[]) => Ok(None),
        }
    }

    /// Whether the operator that computes `role` on these types may be written in plain operations.
    ///
    /// # Errors
    /// The program was given a list, and the caller comes here because none of it fits. Plain
    /// operations give the same numbers and only take longer, so a kernel that is missing would not
    /// show. Who wants them asks for them by name, with [`plain`].
    pub fn or_plain(&self, role: CallRole, inputs: &[Type]) -> Result<(), EmitError> {
        if self.plain {
            return Ok(());
        }
        Err(EmitError::NoKernel {
            role,
            inputs: inputs.to_vec(),
        })
    }
}

/// No kernel: every operator is emitted as plain operations.
#[must_use]
pub const fn plain() -> PinnedCalls {
    PinnedCalls {
        generation: None,
        plain: true,
        norms: NormInput::AsStored,
        calls: vec![],
        #[cfg(test)]
        shared_from: None,
    }
}

/// No kernel either, in the form for chips of `generation`. Of its own there is how a store of keys
/// and values is written: a text for v6e promises the compiler that no place comes twice where the
/// launch asks it. For the small models of tests, whose shapes no kernel has.
#[must_use]
pub const fn plain_on(generation: Generation) -> PinnedCalls {
    PinnedCalls {
        generation: Some(generation),
        plain: true,
        norms: NormInput::AsStored,
        calls: vec![],
        #[cfg(test)]
        shared_from: None,
    }
}

/// The kernels that a server takes, for a program on chips of `generation`.
#[must_use]
pub fn pinned(generation: Generation) -> PinnedCalls {
    PinnedCalls {
        generation: Some(generation),
        plain: false,
        norms: NormInput::AsStored,
        calls: served::SERVED.iter().map(Served::call).collect(),
        #[cfg(test)]
        shared_from: None,
    }
}

/// The type of an array on one chip, as the list of served kernels writes it.
pub(crate) type ServedType = (Element, &'static [u64]);

/// One kernel of the list that a server takes its kernels from, as the list is generated:
/// [`PinnedCall`] in constant data.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Served {
    pub role: CallRole,
    pub name: &'static str,
    pub generation: Generation,
    /// Of `text`.
    pub sha256: [u8; 32],
    pub inputs: &'static [ServedType],
    pub outputs: &'static [ServedType],
    /// Name, numerator, denominator.
    pub constants: &'static [(&'static str, u64, u64)],
    pub text: &'static str,
}

impl Served {
    pub(crate) fn call(&self) -> PinnedCall {
        let types = |all: &[ServedType]| {
            let one = |(element, shape): &ServedType| Type {
                element: *element,
                shape: shape.to_vec(),
            };
            all.iter().map(one).collect()
        };
        let constant = |(name, over, under): &(&str, u64, u64)| (name.to_string(), *over, *under);
        PinnedCall {
            role: self.role,
            generation: self.generation,
            name: self.name.into(),
            text: self.text.into(),
            sha256: self.sha256,
            inputs: types(self.inputs),
            outputs: types(self.outputs),
            constants: self.constants.iter().map(constant).collect(),
        }
    }
}
