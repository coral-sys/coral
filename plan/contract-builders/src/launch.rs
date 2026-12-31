//! One launch: its grid, and each parameter of its build given what the slot of its name gives
//! (`event_of` in `said.rs`).
use crate::contract::*;
#[allow(unused_imports)]
use crate::slots::*;
use crate::boxes::*;
use crate::buffer::*;
use crate::num::*;
use crate::launches::*;
use crate::marks::*;
use crate::said::*;
use crate::table::map_fits;
use crate::fields::check_fields;
#[cfg(verus_keep_ghost)]
use crate::fields::fields_in_order;
#[cfg(verus_keep_ghost)]
use crate::table::fits_map;
use crate::words::by_parameter;
use coral_plan_ir::data::*;
use coral_graph_ir::plugin::text::same_text;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::string::*;
use vstd::view::View as _;

verus! {

/// Three sizes, 1 where the text says none.
fn three_sizes(why: &mut Option<WhyNot>, all: Vec<Num>) -> (r: Vec<AffineData>)
    ensures
        *final(why) is None ==> *old(why) is None && affines_den(r@) == three(all@),
        *final(why) is None ==> all@.len() <= 3 && forall|k: int|
            0 <= k < all@.len() ==> (#[trigger] all@[k]).ok(),
{
    if all.len() > 3 {
        refuse_in(why, "a grid has three sizes at the most");
    }
    let mut r: Vec<AffineData> = Vec::new();
    let mut i = 0;
    while i < 3
        invariant
            i <= 3,
            r@.len() == i,
            *why is None ==> all@.len() <= 3,
            *why is None ==> forall|k: int|
                0 <= k < i && k < all@.len() ==> (#[trigger] all@[k]).ok(),
            *why is None ==> *old(why) is None && forall|k: int|
                0 <= k < i ==> (#[trigger] r@[k]).den() == three(all@)[k],
        decreases 3 - i,
    {
        if i < all.len() {
            let n = all[i].again();
            r.push(number(why, n));
        } else {
            r.push(whole(1));
        }
        i += 1;
    }
    assert(*why is None ==> affines_den(r@) =~= three(all@));
    r
}

/// The size `n` of a block.
fn block_size(why: &mut Option<WhyNot>, n: usize) -> (r: AffineData)
    ensures
        *final(why) is None ==> *old(why) is None && r.den() == constant(n as int),
{
    if n as u128 > i64::MAX as u128 {
        refuse_in(why, "a block of 2^63 threads or more");
        return nothing();
    }
    whole(n as i64)
}

/// The threads of a block, 1 for a call of a library.
fn block_sizes(why: &mut Option<WhyNot>, build: &LaunchBuild) -> (r: Vec<AffineData>)
    ensures
        *final(why) is None ==> *old(why) is None && affines_den(r@) == block_of(*build),
{
    let (x, y, z) = match build.block {
        Some(b) => b,
        None => (1, 1, 1),
    };
    let mut r = Vec::new();
    r.push(block_size(why, x));
    r.push(block_size(why, y));
    r.push(block_size(why, z));
    assert(*why is None ==> affines_den(r@) =~= block_of(*build));
    r
}

/// The views on the slots' lines.
fn views_on(why: &mut Option<WhyNot>, slots: &Vec<NamedSlot>, written: bool) -> (r: Vec<ViewData>)
    ensures
        views_den(r@) == views_beside(slots@, written),
        *final(why) is None ==> *old(why) is None && forall|j: int|
            0 <= j < slots@.len() ==> all_fine(
                if written {
                    (#[trigger] slots@[j]).given.writes@
                } else {
                    slots@[j].given.reads@
                },
            ),
{
    let mut r: Vec<ViewData> = Vec::new();
    let mut i = 0;
    assert(views_den(r@) =~= Seq::empty());
    while i < slots.len()
        invariant
            i <= slots@.len(),
            *why is None ==> *old(why) is None && forall|j: int|
                0 <= j < i ==> all_fine(
                    if written {
                        (#[trigger] slots@[j]).given.writes@
                    } else {
                        slots@[j].given.reads@
                    },
                ),
            views_den(r@) == views_beside(slots@.take(i as int), written),
        decreases slots.len() - i,
    {
        let ghost before = r@;
        let given = &slots[i].given;
        let mut more = views_of(
            why,
            if written {
                &given.writes
            } else {
                &given.reads
            },
            written,
        );
        let ghost all = more@;
        r.append(&mut more);
        proof {
            let now = slots@.take(i + 1);
            assert(now.drop_last() =~= slots@.take(i as int));
            assert(now.last() == slots@[i as int]);
            assert(views_den(r@) =~= views_den(before) + views_den(all));
        }
        i += 1;
    }
    assert(slots@.take(i as int) =~= slots@);
    r
}

/// The word `a` for the parameter `p`.
fn argument(why: &mut Option<WhyNot>, a: &SlotArg, p: &BuildParam) -> (r: ArgData)
    ensures
        *final(why) is None ==> *old(why) is None && suits(*a, *p) && r.den() == a.core(p.takes),
{
    proof {
        reveal(suits);
    }
    match (a, p.takes) {
        (SlotArg::Map(x, n, sizes), ParamTakes::Map(elem, fixed)) => {
            keep_in(why, x.absent());
            let sizes = map_sizes(why, sizes);
            if let Err(e) = map_fits(elem, fixed, x.format.elem, &sizes) {
                refuse_in(why, e);
            }
            pointer(why, *x, n, p)
        },
        (SlotArg::Pointer(x, n), ParamTakes::Pointer(to)) => {
            keep_in(why, x.absent());
            if let Some(codec) = to {
                if codec != x.format.codec {
                    refuse_in(why, "a buffer is given to a pointer to another format");
                }
            }
            pointer(why, *x, n, p)
        },
        (SlotArg::As(x, n), ParamTakes::Pointer(to)) => {
            keep_in(why, x.absent());
            match to {
                None => refuse_in(
                    why,
                    "the build does not say what a pointer points to, so `as` says nothing that holds there",
                ),
                Some(codec) => if codec != x.format.codec {
                    refuse_in(why, "a buffer is given to a pointer to another format");
                },
            }
            pointer(why, *x, n, p)
        },
        (SlotArg::Null, ParamTakes::Pointer(_) | ParamTakes::Map(..)) => ArgData::Null,
        (SlotArg::Number(n), ParamTakes::Number { width, .. }) => ArgData::Scalar {
            value: sized(why, n, p),
            width,
        },
        (SlotArg::Bits(word, w), ParamTakes::Bits(width)) => {
            if *w != width {
                refuse_in(why, "a word has another width than the parameter it is given to");
            }
            ArgData::Scalar { value: whole(*word), width }
        },
        _ => {
            // A word that was refused where it was said has its own reason.
            if let SlotArg::Number(n) = a {
                keep_in(why, n.why());
            }
            refuse_in(why, "a parameter of the build takes another thing than it is given");
            ArgData::Null
        },
    }
}

/// The address `n` bytes into `x`; 0 if `x` holds nothing.
fn pointer(why: &mut Option<WhyNot>, x: Buf, n: &Num, p: &BuildParam) -> (r: ArgData)
    ensures
        *final(why) is None ==> *old(why) is None && fits(*n, *p) && r.den() == (if holds_nothing(
            x,
        ) {
            ArgSlot::Null
        } else {
            ArgSlot::Ptr { buffer: BufferId(x.ix.0 as nat), offset: n.sum() }
        }),
{
    let offset = sized(why, n, p);
    if is_nothing(x) {
        ArgData::Null
    } else {
        ArgData::Ptr { buffer: x.ix, offset }
    }
}

/// The sizes of a tensor map.
fn map_sizes(why: &mut Option<WhyNot>, all: &Vec<Num>) -> (r: Vec<usize>)
    ensures
        *final(why) is None ==> *old(why) is None && are_sizes(all@, r@),
{
    proof {
        reveal(always::<usize>);
        reveal(are_sizes);
    }
    let mut r: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            r@.len() == i,
            *why is None ==> *old(why) is None && forall|k: int|
                0 <= k < i ==> always(#[trigger] all@[k], r@[k] as int),
        decreases all.len() - i,
    {
        proof {
            reveal(always::<usize>);
            reveal(are_sizes);
        }
        r.push(
            match all[i].size() {
                Some(n) => n,
                None => {
                    keep_in(why, all[i].why());
                    refuse_in(why, "a size of a tensor map is a constant of 0 or more");
                    0
                },
            },
        );
        i += 1;
    }
    r
}

/// The constant `n`, if it fits the parameter `p`.
fn sized(why: &mut Option<WhyNot>, n: &Num, p: &BuildParam) -> (r: AffineData)
    ensures
        *final(why) is None ==> *old(why) is None && fits(*n, *p) && r.den() == n.sum(),
{
    proof {
        reveal(always::<usize>);
        reveal(fits);
    }
    match n.size() {
        Some(k) => {
            if p.multiple_of == 0 || k as u64 % p.multiple_of != 0 {
                refuse_in(why, "a value is no multiple of what the build takes its parameter for");
            }
            if let ParamTakes::Number { most, .. } = p.takes {
                if k as u128 > i64::MAX as u128 || k as i64 > most {
                    refuse_in(why, "a size does not fit the parameter it is given to");
                }
            }
            assert(n.ok() ==> always(*n, k as int));
        },
        None => match n.why() {
            Some(said) => refuse_in(why, said),
            None => refuse_in(why, "a slot takes a constant of 0 or more"),
        },
    }
    number(why, n.again())
}

/// The one word of the name `name`.
fn find(why: &mut Option<WhyNot>, all: &Vec<(String, SlotArg)>, name: &'static str) -> (r: Option<
    usize,
>)
    ensures
        *final(why) is None ==> *old(why) is None,
        r matches Some(j) ==> is_word(words_den(all@), name@, j as int),
        *final(why) is None ==> forall|k: int| #[trigger]
            is_word(words_den(all@), name@, k) ==> r is Some && k == r->0,
{
    let mut found: Option<usize> = None;
    let mut j = 0;
    while j < all.len()
        invariant
            j <= all@.len(),
            *why is None ==> *old(why) is None,
            found matches Some(f) ==> is_word(words_den(all@), name@, f as int),
            *why is None ==> forall|k: int|
                0 <= k < j && #[trigger] is_word(words_den(all@), name@, k) ==> found == Some(
                    k as usize,
                ),
        decreases all.len() - j,
    {
        if same_text(all[j].0.as_str(), name) {
            if found.is_some() {
                refuse_in(why, "a parameter of the build is given twice");
            }
            found = Some(j);
            assert(is_word(words_den(all@), name@, j as int));
        }
        j += 1;
    }
    found
}

/// The arguments of a launch of `build`, in the order of its parameters.
fn arguments(
    why: &mut Option<WhyNot>,
    build: &LaunchBuild,
    buffers: &Vec<BufferSaid>,
    all: &Vec<(String, SlotArg)>,
) -> (r: Vec<ArgData>)
    ensures
        *final(why) is None ==> {
            &&& *old(why) is None
            &&& all_given(words_den(all@), *build)
            &&& fields_in_order(build.params@, build.unread@)
            &&& r@.map_values(|a: ArgData| a.den()) == build.params@.map_values(
                |p: BuildParam| given_to(words_den(all@), p),
            )
        },
{
    proof {
        reveal(all_given);
        reveal(is_given);
        reveal(names_a_param);
    }
    let mut r: Vec<ArgData> = Vec::new();
    let mut i = 0;
    while i < build.params.len()
        invariant
            i <= build.params@.len(),
            r@.len() == i,
            *why is None ==> {
                &&& *old(why) is None
                &&& forall|k: int|
                    0 <= k < i ==> is_given(words_den(all@), #[trigger] build.params@[k])
                &&& forall|k: int|
                    0 <= k < i ==> (#[trigger] r@[k]).den() == given_to(
                        words_den(all@),
                        build.params@[k],
                    )
            },
        decreases build.params.len() - i,
    {
        proof {
            reveal(all_given);
            reveal(is_given);
            reveal(names_a_param);
        }
        let p = build.params[i];
        let found = find(why, all, p.name);
        let arg = match (found, p.takes) {
            (None, ParamTakes::Null) => ArgData::Null,
            (Some(_), ParamTakes::Null) => {
                refuse_in(why, "the build never reads this parameter, leave it out");
                ArgData::Null
            },
            (None, _) => {
                refuse_in(why, "a parameter of the build is given nothing");
                ArgData::Null
            },
            (Some(j), _) => {
                assert(is_word(words_den(all@), p.name@, j as int));
                keep_in(why, crate::checks::too_far(buffers, &all[j].1, &p));
                argument(why, &all[j].1, &p)
            },
        };
        r.push(arg);
        i += 1;
    }
    let mut j = 0;
    while j < all.len()
        invariant
            j <= all@.len(),
            *why is None ==> {
                &&& *old(why) is None
                &&& forall|k: int|
                    0 <= k < build.params@.len() ==> is_given(
                        words_den(all@),
                        #[trigger] build.params@[k],
                    )
                &&& forall|k: int|
                    0 <= k < build.params@.len() ==> (#[trigger] r@[k]).den() == given_to(
                        words_den(all@),
                        build.params@[k],
                    )
                &&& forall|k: int| 0 <= k < j ==> names_a_param(#[trigger] all@[k].0@, *build)
            },
        decreases all.len() - j,
    {
        if !named_by(build, all[j].0.as_str()) {
            refuse_in(why, "the build has no parameter of this name");
        }
        j += 1;
    }
    if let Err(turned) = check_fields(&build.params, &build.unread) {
        refuse_in(why, turned);
    }
    proof {
        if *why is None {
            assert(r@.map_values(|a: ArgData| a.den()) =~= build.params@.map_values(
                |p: BuildParam| given_to(words_den(all@), p),
            ));
        }
    }
    r
}

/// A parameter of `build` has the name `name`.
fn named_by(build: &LaunchBuild, name: &str) -> (r: bool)
    ensures
        r ==> names_a_param(name@, *build),
{
    let mut i = 0;
    while i < build.params.len()
        decreases build.params.len() - i,
    {
        proof {
            reveal(names_a_param);
        }
        if same_text(name, build.params[i].name) {
            assert(build.params@[i as int].name@ == name@);
            return true;
        }
        i += 1;
    }
    false
}

impl Builder {
    /// One more event with one launch of `build` over the grid `grid`: the slot of each parameter
    /// is what `slots` gives to its name.
    pub fn launch(&mut self, grid: Vec<Num>, build: &LaunchBuild, slots: Vec<NamedSlot>) -> (r:
        LaunchRef)
        ensures
            r.event == old(self).said().contract.events.len(),
            final(self).ok() ==> old(self).ok() && all_given(words_given(slots@), *build),
            final(self).ok() ==> launched_as_it_is(grid@.len(), *build, old(self).calls_all()),
            final(self).ok() ==> slots_fit(slots@),
            final(self).ok() ==> grid@.len() <= 3 && forall|j: int|
                0 <= j < grid@.len() ==> (#[trigger] grid@[j]).ok(),
            final(self).ok() ==> fields_in_order(build.params@, build.unread@),
            final(self).ok() ==> forall|j: int|
                0 <= j < slots@.len() ==> (#[trigger] slots@[j]).given().views_fine(),
            final(self).ok() ==> final(self).said() == launched(
                old(self).said(),
                event_of(old(self).said().gpu, grid@, *build, slots@),
                *build,
            ),
    {
        let ghost was = self.contract;
        let event = self.contract.events.len();
        let mut why: Option<WhyNot> = first(
            refuses_launch(grid.len(), build, self.ranks.calls_all),
            refuses_slots(&slots),
        );
        let reads = views_on(&mut why, &slots, false);
        let writes = views_on(&mut why, &slots, true);
        let ghost given = slots@;
        let words = by_parameter(slots);
        let args = arguments(&mut why, build, &self.buffers, &words);
        let ghost sizes = grid@;
        let grid = three_sizes(&mut why, grid);
        let block = block_sizes(&mut why, build);
        let launch = LaunchData {
            kernel: 0,
            rank: self.gpu.this,
            device: 0,
            digest: Vec::new(),
            grid,
            block,
            peer: None,
            args,
            comm: None,
        };
        let mut launches = Vec::new();
        launches.push(launch);
        let one = EventData {
            launches,
            preds: Vec::new(),
            reads,
            writes,
            int_pre: Vec::new(),
            int_post: Vec::new(),
        };
        proof {
            events_counted(was);
            if why is None {
                let said = event_of(self.gpu, sizes, *build, given);
                reveal(EventData::den);
                reveal(LaunchData::den);
                assert(launch.den().digest =~= said.launches[0].digest);
                assert(launch.den() == said.launches[0]);
                assert(one.den().launches =~= said.launches);
                assert(one.den().preds =~= said.preds);
                assert(one.den().int_pre =~= said.int_pre);
                assert(one.den().int_post =~= said.int_post);
                assert(one.den() == said);
            }
        }
        self.contract.events.push(one);
        proof {
            event_pushed(was, self.contract, one);
        }
        self.builds.push(build.entry);
        self.launched(build);
        crate::checks::near_pools(&mut self.near, event, build, &words);
        if build.masks {
            self.masks = true;
        }
        self.keep(why);
        LaunchRef { event }
    }
}

} // verus!
