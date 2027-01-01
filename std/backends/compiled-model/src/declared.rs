//! **What is believed of each program that a target declares** (`program_right`): the one trusted
//! statement about programs, and what it gives of a launch that has ended.
//!
//! It is said of a file and of every run of it, and names no backend. A backend cannot use the word
//! for one program of another one's run, since the driver's call names the file that ran.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::calls::*;
#[cfg(verus_keep_ghost)]
use crate::laid::*;
#[cfg(verus_keep_ghost)]
use crate::program::*;
#[cfg(verus_keep_ghost)]
use crate::story::*;
// The types that a ghost struct is made of: plain cargo reads it too.
use crate::{
    calls::{LaunchAt, LaunchNote},
    laid::Laid,
};
use coral_spec::execution::memory::Args;
use vstd::prelude::*;

verus! {

/// The launch of event `e` with the arguments `args` receives `on.sent`: the event is one launch,
/// and these are its code and its words. A call has a grid and a block too. A program has no use
/// for them, so nothing is believed that hangs on them; the backend refuses a launch whose grid or
/// block is not 1, and the log notes them as they were sent.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn receives(e: AtomicEvent, args: Args, on: LaunchAt) -> bool {
    e.launches.len() == 1 && on.sent.code == e.launches[0].digest && on.sent.words == received(
        e.launches[0],
        args,
        on.m,
    )
}

/// The arguments that plan `q` allows: each parameter in its range, each buffer at its place.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn allowed_by(d: Deployment, q: nat) -> spec_fn(Args) -> bool {
    |args: Args| args_ok(d, q, args)
}

/// Any arguments at all.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn any_args() -> spec_fn(Args) -> bool {
    |args: Args| true
}

/// **The declared program `p` is right for the event `e`, launched with arguments that are
/// `allowed`** (trusted, of each program of a target, each event that launches it and the arguments
/// that its plan allows; assumption `xla-program-contract`).
///
/// `file_ran(file, ran)`: the file `file`, given `ran.takes`, may give `ran.gives`. Whenever the
/// file of `p` ran so, on arrays that hold the bytes of the memory where the launch points, and the
/// results are laid where the launch points (`lies_right`), the run kept to the event
/// (`program_ok`): it changed no byte that the event may not write, and left the event's facts
/// about whole numbers.
///
/// **Of other arguments nothing is said.** A program does not look whether a count is larger than
/// its arrays. For the arguments that a plan allows the start has shown that every byte which the
/// event may write lies in them, where the event's facts hold (`fits`). For others only a line of
/// the contract could say so, and an author may leave it out.
///
/// So this holds four beliefs, and no other: the file was compiled from the text that the launch
/// names; the program's data says rightly what goes in and what comes back; the text keeps the
/// contract; and the chips do what the text says. Nothing is said of a computed number.
///
/// **What it does not say, and is believed beside it.** That a program which copies changes no
/// finite number: `device_ok` asks that of every kernel, and assumption `kernel-contracts` believes
/// it. That what a program gives depends on no byte but those that the event's read views name
/// (`xla-reads-what-is-named`): no formula of one run can say it. A proof of the text has to give
/// these two as well.
///
/// **It is asked once for each unit that launches `p`**, not once for each program, since the
/// buffers differ from layer to layer: some 500 units a step of Llama 3.1 8B with one operator a
/// unit, on 31 programs. All those of one program follow from one sentence about its text, which
/// names no buffer: the event's views and the launch's words move together.
// verus-lint: allow(bytes): a file is named by its digest, and an array holds bytes
#[verifier::opaque]
pub open spec fn program_right(
    p: ProgramData,
    e: AtomicEvent,
    allowed: spec_fn(Args) -> bool,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    forall|ran: RanLists, args: Args, laid: Seq<Laid>, on: LaunchAt, l: LaunchNote|
        allowed(args) && file_ran(p.file, ran) && on.m == mem_of(laid) && #[trigger] receives(
            e,
            args,
            on,
        ) && #[trigger] lies_right(p, on, l, ran) ==> #[trigger] program_ok(
            e,
            args,
            run_of_launch(p, laid, l),
        )
}

/// **What is right for more arguments is right for fewer.** So a proof about a text for any
/// arguments (`any_args`) gives what a plan asks.
pub proof fn lemma_right_for_fewer(
    p: ProgramData,
    e: AtomicEvent,
    more: spec_fn(Args) -> bool,
    allowed: spec_fn(Args) -> bool,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        program_right(p, e, more, file_ran),
        forall|args: Args| #[trigger] allowed(args) ==> more(args),
    ensures
        program_right(p, e, allowed, file_ran),
{
    reveal(program_right);
}

/// **One text, one program**: no two programs of the table have the digest of one text. A launch
/// names its program by that digest alone, so without this nobody could say which program's data is
/// meant. It is no belief: the start checks it of the table.
#[verifier::opaque]
pub open spec fn one_text_one_program(table: Seq<ProgramData>) -> bool {
    forall|k: int, k2: int|
        0 <= k < k2 < table.len() ==> (#[trigger] table[k]).text != (#[trigger] table[k2]).text
}

/// **What the start checks of the programs before it takes them**: one text, one program; each
/// program runs on a chip at least, or what is believed of its data would be said of nothing; and
/// each result lies on one chip, so that a launch behind it can take it before anybody has seen the
/// end. A plan that has no such programs gets no claim, however well it serves.
#[verifier::opaque]
pub open spec fn table_taken(table: Seq<ProgramData>) -> bool {
    &&& one_text_one_program(table)
    &&& forall|k: int|
        0 <= k < table.len() ==> 0 < (#[trigger] table[k]).chips && one_chip_each(table[k])
}

/// **Every program of the table is right for every event of the deployment that launches it.** This
/// is `program_right`, asked where it has to hold: of the plans' contracts, the programs that the
/// start was given, and the arguments that each plan allows.
// verus-lint: allow(bytes): a file is named by its digest, and an array holds bytes
#[verifier::opaque]
pub open spec fn programs_declared(
    d: Deployment,
    table: Seq<ProgramData>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    forall|q: nat, u: int, j: int, k: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(
            d,
            q,
            u,
        ).events.len() && 0 <= k < table.len() && (#[trigger] contract_of(
            d,
            q,
            u,
        ).events[j]).launches.len() == 1 && contract_of(d, q, u).events[j].launches[0].digest == (
        #[trigger] table[k]).text ==> program_right(
            table[k],
            contract_of(d, q, u).events[j],
            allowed_by(d, q),
            file_ran,
        )
}

/// A launch as it was made: the arrays before it, its arguments, what it received, and what the
/// backend noted of it.
pub ghost struct EndedLaunch {
    /// The arrays, each laid over those before it.
    pub laid: Seq<Laid>,
    /// The arguments.
    pub args: Args,
    /// Where it was launched, and with which words.
    pub on: LaunchAt,
    /// What it took and gave.
    pub note: LaunchNote,
}

/// **A launch that has ended kept to its event**, by the driver's calls and what is believed of the
/// program: the array that it changed was the memory's, and it changed what it may.
pub proof fn theorem_launch_keeps_event(
    p: ProgramData,
    e: AtomicEvent,
    allowed: spec_fn(Args) -> bool,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    calls: Seq<CallMade>,
    made: EndedLaunch,
)
    requires
        program_right(p, e, allowed, file_ran) && allowed(made.args),
        launch_right(p, calls, made.on, made.note),
        calls[made.note.call] matches CallMade::RanFile { file, ran } ==> file_ran(file, ran),
        made.on.m == mem_of(made.laid),
        receives(e, made.args, made.on),
    ensures
        ({
            let run = run_of_launch(p, made.laid, made.note);
            &&& handed_over(run) && program_ok(e, made.args, run)
            &&& mem_of(run.before) == mem_of(made.laid) && run.given() == made.note.gives
            &&& event_ok(e, made.args, event_of_program(e, made.args, run))
        }),
{
    let EndedLaunch { laid, args, on, note: l } = made;
    reveal(launch_right);
    reveal(program_right);
    let ran = calls[l.call]->ran;
    assert(lies_right(p, on, l, ran));
    lemma_launch_hands_over(p, laid, on, l, ran);
    theorem_program_event(e, args, run_of_launch(p, laid, l));
}

} // verus!
