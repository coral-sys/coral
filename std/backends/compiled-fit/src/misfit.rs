//! Why a program is not the one that its launch's contract asks for ([`ProgramMisfit`]).
#![allow(
    missing_docs,
    reason = "each variant says what its fields are, and Verus adds undocumented accessors for them"
)]
use vstd::prelude::*;

verus! {

/// The first thing in which the two differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramMisfit {
    /// The contract is not one event of one launch.
    NotOneLaunch,
    /// No program has the text that the launch names, or the unit has no contract.
    NoProgram,
    /// The launch names the text of another program.
    OtherText,
    /// A result comes back in the place of an argument that is not taken for good, is another
    /// array, is of floats, or has another result already.
    InPlace,
    /// A pointer of the launch is not just one argument or new result, the program names a slot
    /// that is no pointer, or the launch has something else than pointers.
    Slots,
    /// An array lies nowhere in the plan's memory, moves from step to step, or is too long.
    NoPlace,
    /// A byte that the event may read lies in no argument.
    ReadNotTaken,
    /// A byte that the event may write lies in no result.
    WriteNotGiven,
    /// A new result does not begin its buffer, or has a byte that the event does not write.
    NewNotWritten,
    /// A result shares bytes with an argument that it does not come back in, so the program would
    /// give away what it reads; or it lies beside one in the same allocation, but not in the same
    /// buffer, where nothing says that the two are apart.
    OverArgument,
    /// Two results share bytes, or lie beside each other in one allocation, but not in one buffer.
    OverResult,
    /// An array has another number format than the contract gives the numbers in it, or the plan
    /// names a format that no array has.
    OtherFormat,
    /// An array with the words of a table has another kind of words than the contract reads there.
    OtherWords,
    /// An array of this unit shares bytes with one that another unit names, and is not the same to
    /// both: another format, other lengths, or other chips.
    OtherArray,
    /// The program is handed an array in a buffer that the contract neither reads nor writes.
    TakenUnread,
    /// The program takes an array for good that the contract only reads.
    TakenUnwritten,
    /// An array of this unit lies in memory that two plans keep, and is not the same to a program
    /// of the other: another format, other lengths, or other chips.
    OtherPlan,
    /// Two programs of the start have one text.
    TextTwice,
    /// An output copies a port, and the array that it comes from or the one that it goes to has
    /// floats: a chip would turn the smallest numbers into 0.
    FloatsCopied,
    /// The same where an operator that makes no numbers of its own hands them on.
    FloatsMoved,
    /// An output copies a port, and the event reads nothing in that port's buffer.
    CopyOtherBuffer,
    /// It reads that buffer, and the port's cell is not the read's with a word as its row: another
    /// width, format or term.
    CopyOtherCell,
    /// The port has other lengths than the read, beside its rows.
    CopyOtherLengths,
    /// No two guards of the port hold the word that picks its row from 0 to below a parameter.
    CopyRowUnguarded,
    /// The plan lets that parameter grow past the rows that the event reads.
    CopyPastRead {
        /// How far. `None`: the plan has no such parameter.
        limit: Option<i64>,
        /// The rows of the read.
        rows: i64,
    },
    /// The event does not read a word that says which numbers the copy has.
    CopyWordUnread,
    /// The event may write over a word that says which numbers the copy has.
    CopyWordWritten,
    /// A word of memory says how many members a copied port has, how many items there are, or that
    /// an element is zero without a read.
    CopyCountedByWord,
    /// The output of a copy is not the first rows of what the event writes in its buffer.
    CopyOtherWrite,
    /// The plan lets it have more rows than the event writes.
    CopyPastWrite {
        /// How many. `None`: the plan has no such parameter.
        limit: Option<i64>,
        /// The rows of the write.
        rows: i64,
    },
    /// A launch names the text of a program and runs none.
    TextNotRun,
    /// An array lies on a chip that the program has not.
    NoSuchChip,
    /// A value is made of arrays on two chips, or of parts that are not one from each chip in the
    /// chips' order.
    SeveralChips,
    /// The chips have the parts of a pool, and they are no whole numbers of its pages: a page lies
    /// half on one chip and half on the next.
    PageCut,
    /// A result lies on a chip that does not make its value.
    OtherChip,
}

impl ProgramMisfit {
    /// The reason in words.
    pub fn words(self) -> &'static str {
        match self {
            ProgramMisfit::NotOneLaunch => "the contract is not one event of one launch",
            ProgramMisfit::NoProgram => "no program has the text that the launch names, or the unit has no contract",
            ProgramMisfit::OtherText => "the program is of another text than the launch names",
            ProgramMisfit::InPlace => "a result comes back in the place of an argument that is not given for good, is another array, is of floats, or has a result already",
            ProgramMisfit::Slots => "a pointer of the launch is not just one argument or new result of the program, or the program names a slot that is no pointer",
            ProgramMisfit::NoPlace => "an array lies nowhere in the plan's memory, moves from step to step, or is too long",
            ProgramMisfit::ReadNotTaken => "a byte that the event may read lies in no argument",
            ProgramMisfit::WriteNotGiven => "a byte that the event may write lies in no result",
            ProgramMisfit::NewNotWritten => "a new result does not begin its buffer, or has a byte that the event does not write",
            ProgramMisfit::OverArgument => "a result shares bytes with an argument that it does not come back in, or lies in another buffer of the same allocation",
            ProgramMisfit::OverResult => "two results share bytes, or lie in two buffers of one allocation",
            ProgramMisfit::OtherFormat => "an array has another number format than the contract gives the numbers in it",
            ProgramMisfit::OtherWords => "an array of a table has another kind of words than the contract reads there",
            ProgramMisfit::OtherArray => "an array shares bytes with one that another unit names, and is not the same to both",
            ProgramMisfit::TakenUnread => "the program is handed an array that its contract neither reads nor writes",
            ProgramMisfit::TakenUnwritten => "the program takes an array for good that its contract only reads, so it could change it",
            ProgramMisfit::OtherPlan => "an array in memory that two plans keep is not the same to a program of the other plan",
            ProgramMisfit::TextTwice => "two programs of the start have one text",
            ProgramMisfit::FloatsCopied => "an output copies a port through an array of floats, and the chips turn the smallest ones into 0",
            ProgramMisfit::FloatsMoved => "it copies floats: an operator that makes no numbers hands on an array of them, and the chips turn the smallest ones into 0",
            ProgramMisfit::CopyOtherBuffer => "an output copies a port in a buffer that the event does not read",
            ProgramMisfit::CopyOtherCell => "an output copies a port whose cell is not that of the event's read with a word as its row",
            ProgramMisfit::CopyOtherLengths => "an output copies a port with other lengths than the event's read",
            ProgramMisfit::CopyRowUnguarded => "an output copies the rows that a table picks, and no two guards hold the picked row from 0 to below a parameter",
            ProgramMisfit::CopyPastRead {
                ..
            } => "an output copies the rows that a table picks, and the plan lets them be past the rows that the event reads",
            ProgramMisfit::CopyWordUnread => "the event does not read a word that says which numbers an output copies",
            ProgramMisfit::CopyWordWritten => "the event may write over a word that says which numbers an output copies",
            ProgramMisfit::CopyCountedByWord => "a word of memory says how many numbers an output copies",
            ProgramMisfit::CopyOtherWrite => "an output that copies a port is not the first rows of what the event writes",
            ProgramMisfit::CopyPastWrite {
                ..
            } => "an output that copies a port may have more rows than the event writes",
            ProgramMisfit::TextNotRun => "the launch names the text of a program and runs none",
            ProgramMisfit::NoSuchChip => "an array lies on a chip that the program does not run on",
            ProgramMisfit::SeveralChips => "a value is made of arrays on two chips, or of parts that are not one from each chip in the chips' order",
            ProgramMisfit::PageCut => "a chip's part of a pool is no whole number of its pages, so a page lies on two chips",
            ProgramMisfit::OtherChip => "a result lies on a chip that does not make its value",
        }
    }
}

} // verus!
