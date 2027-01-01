//! How the operators of a model are computed by several cards, as the model's crate says it: a line
//! for each operator, none for a node or a layer. Which nodes are cut follows from the graph
//! (`coral-planner-lm`, `plan::halves`): a product cuts its weight, what reads a cut value works on
//! its own part, and a sum or a join gives the whole value again. The names here say half: with two
//! cards a part is one, with N it is one of N equal parts. A wrong line costs a refusal and never a
//! wrong run, since the plan verifier proves each split.

/// Inputs that hold several values side by side, as `[q | k | v]`: a card reads a run of each of
/// them, and not one part of the row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowSections {
    /// The inputs. Each holds the same values.
    pub inputs: &'static [usize],
    /// How wide each value is, in the order of the row: the product of these words of the operator.
    pub width_words: &'static [&'static [usize]],
    /// The word of the operator that says how many more times these values stand in the row, one
    /// time behind the other. None: they stand there once.
    pub more_word: Option<usize>,
}

/// The words of an operator that computes several experts of a mixture, by which a card is told
/// that some of them are its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertWords {
    /// The first expert that it has.
    pub first_expert_word: usize,
    /// How many it has.
    pub count_word: usize,
    /// The number format of its result.
    pub format_word: usize,
    /// Where the cards' parts read the weights in another form than the file's.
    pub weight_layout: Option<ExpertWeightLayout>,
    /// Where the operator adds a product of its own to the experts' sum.
    pub added_product: Option<AddedProduct>,
}

/// A product of one row that an operator adds to the sum of its experts. Each of several cards has
/// its share of the numbers that the product sums over, and one card has all of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AddedProduct {
    /// The input that holds the row. On several cards it has to arrive cut.
    pub row_input: usize,
    /// The input that holds the matrix.
    pub weight_input: usize,
    /// The word that counts the rows of the matrix.
    pub rows_word: usize,
    /// The word that counts the numbers of the row.
    pub columns_word: usize,
}

/// The form in which the cards' parts read the FP4 weights of whole experts: the codes of each
/// expert in tiles, and its scales in the card's order and less by one number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertWeightLayout {
    /// The word of the operator that says the form: a part has 1 there, the whole 0.
    pub form_word: usize,
    /// The word that says what the scales are less by.
    pub shift_word: usize,
    /// That number. It is of the checkpoint: one less than the least scale of its experts.
    pub scale_shift: u64,
    /// The word that counts the codes under one scale.
    pub block_word: usize,
    /// What lays the codes out, and with the counts of a matrix's rows and codes: the first two
    /// attributes.
    pub codes_by: LaidOperator,
    /// What lays the scales out, with the counts of a matrix's rows and of the scales in one.
    /// `shift` stands behind its attributes.
    pub scales_by: LaidOperator,
    /// Every weight that the operator reads, by the matrix that each expert has in it.
    pub matrices: &'static [ExpertMatrixLayout],
}

/// **An operator that lays whole matrices of a weight out anew**, a run of them, as a card's kernel
/// reads them. The host makes the bytes at the load. Its attributes are the rows and the columns of
/// a matrix, how many matrices the weight has, the first of the run, how many it has, and `more`
/// that only the host's kernel reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LaidOperator {
    /// The operator's id.
    pub id: &'static str,
    /// The word by which the host's kernel knows the form.
    pub form: u64,
    /// How many rows and how many columns a block of the form has. A matrix is whole blocks.
    pub block: [u64; 2],
    /// How many columns stand in a byte.
    pub in_a_byte: u64,
    /// How many attributes stand behind the five.
    pub more: usize,
}

/// The matrix that each expert has in a weight of codes, and in the weight of its scales.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertMatrixLayout {
    /// The input that holds the codes.
    pub codes_input: usize,
    /// The input that holds their scales.
    pub scales_input: usize,
    /// How many matrices of the file stand one under the other in it: two where the up is behind
    /// the gate.
    pub stacked_matrices: u64,
    /// The word that counts the rows of one of them.
    pub rows_word: usize,
    /// The word that counts the codes of a row.
    pub columns_word: usize,
}

/// How several cards compute an operator, two or more. How the product `coral/matmul` is split
/// every plan builder knows; a line for it says its law alone. If the inputs of `sliced_inputs`
/// arrive cut, each card computes the part of the result that belongs to its part of them; if none
/// does, each card computes the whole.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DeviceOpSplit {
    /// The operator's id.
    pub op: &'static str,
    /// The inputs of which a card reads its own part. Every other input is read whole. None: the
    /// operator is never cut. A weight among them is cut as the result is, where the other ones
    /// arrive cut.
    pub sliced_inputs: &'static [usize],
    /// The inputs among those that are a row of several values. What makes that row, and what makes
    /// the inputs of that in turn, cuts it in the same places, so this one line says it for all of
    /// them.
    pub row: Option<RowSections>,
    /// The word that counts the rows of a table, the one weight among those inputs, each as wide as
    /// the result: a card has its columns of every row. Such an operator is cut wherever its result
    /// is a row of which a reader wants a part, though nothing that it reads arrives cut.
    pub table_rows_word: Option<usize>,
    /// The operator's words that count what is cut (heads or columns): a part's words have its
    /// share of each.
    pub split_words: &'static [usize],
    /// The first card alone computes the operator, whole. For what one kernel computes together
    /// with a choice, which only one card may make: the experts' weights. Such a line slices
    /// nothing.
    pub on_first_device_only: bool,
    /// The word of the operator that says which card alone computes a node of it, whole, where
    /// several cards share a choice: each makes it of its own part of what there is to choose from,
    /// and all cards together compute what reads them, the choice among what they found. What only
    /// such choices read each card computes whole. On one card it has all of them.
    pub owning_device_word: Option<usize>,
    /// The operator computes experts, and each card some of them, whole: its own run of them, in
    /// the cards' order. Then `sliced_inputs` are the weights, each with as many numbers for every
    /// expert, of which a card reads its own experts'. It reads every other input whole, and the
    /// cards' results are added. One card has them all, as one part, so that it too reads the
    /// weights in the form that `weight_layout` says.
    pub experts: Option<ExpertWords>,
    /// Where each card computes the operator whole and later steps read what it makes, each card
    /// keeps all of it. That takes as many times the memory as there are cards, so a line has to
    /// say it: without it such a value is refused.
    pub replicates_state: bool,
    /// The id of the law that judges the split. The plan verifier refuses a law that its library
    /// does not list, by this name.
    pub law: &'static str,
}

/// The law of a split into equal parts of a dense operator.
pub const PARTITION: &str = "coral/partition";
/// The law of a split that cuts a row of several values inside each of them. A product that makes
/// such a row has this one, if no line says otherwise.
pub const PARTITION_SECTIONS: &str = "coral/partition-sections";

impl DeviceOpSplit {
    /// An operator that each card always computes whole. It has no split, so no plan names the law
    /// of its line.
    pub const fn unsplit(op: &'static str) -> DeviceOpSplit {
        DeviceOpSplit::dense(op, &[], &[])
    }

    /// This line for an operator whose values for later steps each card keeps whole, wherever it
    /// computes them whole.
    pub const fn replicating_state(self) -> DeviceOpSplit {
        DeviceOpSplit {
            replicates_state: true,
            ..self
        }
    }

    /// This line with the split judged by `law`.
    pub const fn by(self, law: &'static str) -> DeviceOpSplit {
        DeviceOpSplit { law, ..self }
    }

    /// Whether each card always computes the operator whole, from whole inputs.
    pub const fn is_unsplit(&self) -> bool {
        self.sliced_inputs.is_empty()
            && !self.on_first_device_only
            && self.owning_device_word.is_none()
            && self.experts.is_none()
    }

    /// An operator that the first card alone computes, whole.
    pub const fn first(op: &'static str) -> DeviceOpSplit {
        DeviceOpSplit {
            on_first_device_only: true,
            ..DeviceOpSplit::unsplit(op)
        }
    }

    /// An operator each node of which one card alone computes, whole: the card that its word `word`
    /// names.
    pub const fn on_card(op: &'static str, word: usize) -> DeviceOpSplit {
        DeviceOpSplit {
            owning_device_word: Some(word),
            ..DeviceOpSplit::unsplit(op)
        }
    }

    /// A dense operator, whose split [`PARTITION`] judges.
    pub const fn dense(
        op: &'static str,
        sliced: &'static [usize],
        halved: &'static [usize],
    ) -> DeviceOpSplit {
        DeviceOpSplit {
            op,
            sliced_inputs: sliced,
            row: None,
            table_rows_word: None,
            split_words: halved,
            on_first_device_only: false,
            owning_device_word: None,
            experts: None,
            replicates_state: false,
            law: PARTITION,
        }
    }

    /// An operator that computes experts, some of them on each card, by the law `law`. `weights`:
    /// the inputs that hold them.
    pub const fn experts(
        op: &'static str,
        weights: &'static [usize],
        words: ExpertWords,
        law: &'static str,
    ) -> DeviceOpSplit {
        DeviceOpSplit {
            experts: Some(words),
            law,
            ..DeviceOpSplit::dense(op, weights, &[])
        }
    }

    /// An operator whose split [`PARTITION_SECTIONS`] judges: it makes or reads a row of several
    /// values. `row`: what it says of that row itself.
    pub const fn sections(
        op: &'static str,
        sliced: &'static [usize],
        halved: &'static [usize],
        row: Option<RowSections>,
    ) -> DeviceOpSplit {
        DeviceOpSplit {
            row,
            law: PARTITION_SECTIONS,
            ..DeviceOpSplit::dense(op, sliced, halved)
        }
    }
}

/// How several cards compute an operator that makes its result row by row, each a run of the rows.
/// The whole's rows lie one behind the other, so a card's part of the result is one run of its
/// numbers. Which nodes are cut so the model's crate names one by one (`plan::halves::ByRows` of
/// coral-planner-lm): of two products of one size, one may be read by its rows and the other whole.
/// The law is [`PARTITION`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DeviceOpRowSplit {
    /// The operator's id.
    pub op: &'static str,
    /// The inputs of which a card reads the rows that its part is made of. Every other input is
    /// read whole, also a weight that is the same for every row.
    pub sliced_inputs: &'static [usize],
    /// The operator's word that counts the rows, or the numbers of all rows: a part's has its
    /// share.
    pub count_word: usize,
    /// The operator that a card computes in its place, and the places of the whole's words that
    /// stand behind the card's own count there. None: the operator itself.
    pub part_op: Option<(&'static str, &'static [usize])>,
}

impl DeviceOpRowSplit {
    /// One whose part is the operator itself with fewer rows.
    pub const fn of(op: &'static str, sliced: &'static [usize], count: usize) -> DeviceOpRowSplit {
        DeviceOpRowSplit {
            op,
            sliced_inputs: sliced,
            count_word: count,
            part_op: None,
        }
    }
}
