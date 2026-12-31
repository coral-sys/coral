//! **On which devices a unit works** (`works_on`), computed: those of the values that it computes
//! and stores, and those of its launches.
use super::*;

verus! {

/// One device more takes none away.
proof fn lemma_push_keeps(was: Seq<u64>, y: u64)
    ensures
        was.push(y).contains(y),
        forall|x: u64| #[trigger] was.contains(x) ==> was.push(y).contains(x),
{
    assert(was.push(y)[was.len() as int] == y);
    assert forall|x: u64| #[trigger] was.contains(x) implies was.push(y).contains(x) by {
        let i = choose|i: int| 0 <= i < was.len() && was[i] == x;
        assert(was.push(y)[i] == x);
    }
}

/// The devices on which the outputs `os` of the contract lie: one for each place of each output, in
/// their order.
pub(super) fn devices_of(f: &FrameData, k: &ContractData, os: &Vec<usize>, steps: &mut u64) -> (r:
    Option<Vec<u64>>)
    requires
        forall|i: int| 0 <= i < os@.len() ==> #[trigger] os@[i] < k.outputs@.len(),
    ensures
        r matches Some(ds) ==> {
            &&& forall|x: int, i: int|
                #![trigger place_of(k.outputs@[os@[x] as int].view, i)]
                0 <= x < os@.len() && 0 <= i < places_in(k.outputs@[os@[x] as int].view)
                    ==> ds@.contains(cell_device(*f, place_of(k.outputs@[os@[x] as int].view, i)))
            &&& forall|n: int| 0 <= n < ds@.len() ==> lies_on(*f, *k, os@, #[trigger] ds@[n])
        },
{
    let mut ds: Vec<u64> = vec![];
    let mut x: usize = 0;
    while x < os.len()
        invariant
            x <= os@.len(),
            forall|i: int| 0 <= i < os@.len() ==> #[trigger] os@[i] < k.outputs@.len(),
            forall|y: int, i: int|
                #![trigger place_of(k.outputs@[os@[y] as int].view, i)]
                0 <= y < x && 0 <= i < places_in(k.outputs@[os@[y] as int].view) ==> ds@.contains(
                    cell_device(*f, place_of(k.outputs@[os@[y] as int].view, i)),
                ),
            forall|n: int| 0 <= n < ds@.len() ==> lies_on(*f, *k, os@, #[trigger] ds@[n]),
        decreases os@.len() - x,
    {
        let v = &k.outputs[os[x]].view;
        let (owned, read) = (v.write_units.len(), v.cells.len());
        if read > usize::MAX - owned {
            return None;
        }
        let mut i: usize = 0;
        while i < owned || i - owned < read
            invariant
                x < os@.len(),
                i <= owned + read <= usize::MAX,
                *v == k.outputs@[os@[x as int] as int].view,
                owned == v.write_units@.len(),
                read == v.cells@.len(),
                forall|y: int, i2: int|
                    #![trigger place_of(k.outputs@[os@[y] as int].view, i2)]
                    (0 <= y < x && 0 <= i2 < places_in(k.outputs@[os@[y] as int].view) || y == x
                        && 0 <= i2 < i) ==> ds@.contains(
                        cell_device(*f, place_of(k.outputs@[os@[y] as int].view, i2)),
                    ),
                forall|n: int| 0 <= n < ds@.len() ==> lies_on(*f, *k, os@, #[trigger] ds@[n]),
            decreases owned + read - i,
        {
            count(steps, 1);
            let c = if i < owned {
                &v.write_units[i]
            } else {
                &v.cells[i - owned]
            };
            let on = match find_cell_device(f, c) {
                Some(on) => on,
                None => return None,
            };
            let ghost was = ds@;
            ds.push(on);
            proof {
                assert(*c == place_of(*v, i as int));
                assert(ds@[was.len() as int] == on);
                lemma_push_keeps(was, ds@[was.len() as int]);
                assert(ds@ == was.push(ds@[was.len() as int]));
                assert(place_of(k.outputs@[os@[x as int] as int].view, i as int) == *c);
                assert forall|n: int| 0 <= n < ds@.len() implies lies_on(
                    *f,
                    *k,
                    os@,
                    #[trigger] ds@[n],
                ) by {
                    if n < was.len() {
                        assert(ds@[n] == was[n]);
                    }
                }
            }
            i += 1;
        }
        x += 1;
    }
    Some(ds)
}

/// The outputs that store a computed value, in order.
fn computed(k: &ContractData, steps: &mut u64) -> (r: Vec<usize>)
    ensures
        forall|i: int|
            0 <= i < r@.len() ==> (#[trigger] r@[i]) < k.outputs@.len()
                && k.outputs@[r@[i] as int].source is Body,
        forall|o: int|
            0 <= o < k.outputs@.len() && (#[trigger] k.outputs@[o]).source is Body ==> listed(
                r@,
                o,
            ),
{
    let mut r: Vec<usize> = vec![];
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|i: int|
                0 <= i < r@.len() ==> (#[trigger] r@[i]) < k.outputs@.len()
                    && k.outputs@[r@[i] as int].source is Body,
            forall|x: int|
                0 <= x < o && (#[trigger] k.outputs@[x]).source is Body ==> listed(r@, x),
        decreases k.outputs@.len() - o,
    {
        count(steps, 1);
        if let OperandData::Body(_) = &k.outputs[o].source {
            let ghost was = r@;
            r.push(o);
            proof {
                lemma_listed_stays(was, o);
            }
        }
        o += 1;
    }
    r
}

/// The devices of what is stored and of what runs are those on which the unit works.
proof fn lemma_works(f: FrameData, k: ContractData, os: Seq<usize>, stored: Seq<u64>, ds: Seq<u64>)
    requires
        forall|i: int|
            0 <= i < os.len() ==> (#[trigger] os[i]) < k.outputs@.len()
                && k.outputs@[os[i] as int].source is Body,
        forall|o: int|
            0 <= o < k.outputs@.len() && (#[trigger] k.outputs@[o]).source is Body ==> listed(
                os,
                o,
            ),
        forall|x: int, i: int|
            #![trigger place_of(k.outputs@[os[x] as int].view, i)]
            0 <= x < os.len() && 0 <= i < places_in(k.outputs@[os[x] as int].view)
                ==> stored.contains(cell_device(f, place_of(k.outputs@[os[x] as int].view, i))),
        forall|n: int| 0 <= n < stored.len() ==> lies_on(f, k, os, #[trigger] stored[n]),
        stored.len() <= ds.len(),
        forall|n: int| 0 <= n < stored.len() ==> #[trigger] ds[n] == stored[n],
        forall|n: int| stored.len() <= n < ds.len() ==> launches_on_device(k, #[trigger] ds[n]),
        forall|i: int, l: int|
            0 <= i < k.events@.len() && 0 <= l < k.events@[i].launches@.len() ==> ds.contains(
                (#[trigger] k.events@[i].launches@[l]).device,
            ),
    ensures
        forall|on: u64| #[trigger] works_on(f, k, on) <==> ds.contains(on),
{
    reveal(works_on);
    reveal(launches_on_device);
    assert forall|on: u64| #[trigger] works_on(f, k, on) <==> ds.contains(on) by {
        if launches_on_device(k, on) {
            let (j, l) = choose|j: int, l: int|
                0 <= j < k.events@.len() && 0 <= l < k.events@[j].launches@.len() && (
                #[trigger] k.events@[j].launches@[l]).device == on;
            assert(ds.contains(k.events@[j].launches@[l].device));
        } else if works_on(f, k, on) {
            let (o, i) = choose|o: int, i: int|
                #![trigger place_of(k.outputs@[o].view, i)]
                0 <= o < k.outputs@.len() && k.outputs@[o].source is Body && 0 <= i < places_in(
                    k.outputs@[o].view,
                ) && cell_device(f, place_of(k.outputs@[o].view, i)) == on;
            let x = choose|x: int| 0 <= x < os.len() && #[trigger] os[x] == o;
            assert(stored.contains(cell_device(f, place_of(k.outputs@[os[x] as int].view, i))));
            let n = choose|n: int| 0 <= n < stored.len() && stored[n] == on;
            assert(ds[n] == on);
        }
        if ds.contains(on) {
            let n = choose|n: int| 0 <= n < ds.len() && ds[n] == on;
            if n < stored.len() {
                assert(stored[n] == on && lies_on(f, k, os, stored[n]));
                let (x, i) = choose|x: int, i: int|
                    #![trigger place_of(k.outputs@[os[x] as int].view, i)]
                    0 <= x < os.len() && 0 <= i < places_in(k.outputs@[os[x] as int].view)
                        && cell_device(f, place_of(k.outputs@[os[x] as int].view, i)) == on;
                let o = os[x] as int;
                assert(k.outputs@[o].source is Body && cell_device(
                    f,
                    place_of(k.outputs@[o].view, i),
                ) == on);
            } else {
                assert(launches_on_device(k, ds[n]));
            }
        }
    }
}

/// The devices on which the unit works, each as often as it is found.
pub(super) fn find_working_devices(f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: Option<
    Vec<u64>,
>)
    ensures
        r matches Some(ds) ==> forall|on: u64| #[trigger]
            works_on(*f, *k, on) <==> ds@.contains(on),
{
    let os = computed(k, steps);
    let mut ds = match devices_of(f, k, &os, steps) {
        Some(ds) => ds,
        None => return None,
    };
    let ghost stored = ds@;
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            stored.len() <= ds@.len(),
            forall|n: int| 0 <= n < stored.len() ==> #[trigger] ds@[n] == stored[n],
            forall|n: int|
                stored.len() <= n < ds@.len() ==> launches_on_device(*k, #[trigger] ds@[n]),
            forall|i: int, l: int|
                0 <= i < j && 0 <= l < k.events@[i].launches@.len() ==> ds@.contains(
                    (#[trigger] k.events@[i].launches@[l]).device,
                ),
        decreases k.events@.len() - j,
    {
        let ls = &k.events[j].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                j < k.events@.len(),
                l <= ls@.len(),
                *ls == k.events@[j as int].launches,
                stored.len() <= ds@.len(),
                forall|n: int| 0 <= n < stored.len() ==> #[trigger] ds@[n] == stored[n],
                forall|n: int|
                    stored.len() <= n < ds@.len() ==> launches_on_device(*k, #[trigger] ds@[n]),
                forall|i: int, m: int|
                    (0 <= i < j && 0 <= m < k.events@[i].launches@.len() || i == j && 0 <= m < l)
                        ==> ds@.contains((#[trigger] k.events@[i].launches@[m]).device),
            decreases ls@.len() - l,
        {
            count(steps, 1);
            let ghost was = ds@;
            ds.push(ls[l].device);
            proof {
                assert(ds@[was.len() as int] == k.events@[j as int].launches@[l as int].device);
                assert(launches_on_device(*k, ds@[was.len() as int])) by {
                    reveal(launches_on_device);
                }
                assert forall|n: int| stored.len() <= n < ds@.len() implies launches_on_device(
                    *k,
                    #[trigger] ds@[n],
                ) by {
                    if n < was.len() {
                        assert(ds@[n] == was[n]);
                    }
                }
                lemma_push_keeps(was, ds@[was.len() as int]);
                assert(ds@ == was.push(ds@[was.len() as int]));
            }
            l += 1;
        }
        j += 1;
    }
    proof {
        lemma_works(*f, *k, os@, stored, ds@);
    }
    Some(ds)
}

} // verus!
