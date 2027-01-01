//! The numbers of a window, checked against a count of the pages one by one.
use super::*;
use coral_runtime_requests::StoreIdWire;

fn store(cells: u32, pages: u32, width: u32, window: Option<u32>) -> StoreSchema {
    StoreSchema {
        store: StoreIdWire(0),
        cells,
        max_request_units: pages,
        width,
        window,
    }
}

fn window(steps: u32, cells: u32) -> Window {
    Window {
        steps,
        cells,
        pages: 1 << 20,
        max_listed_pages: 1 << 20,
    }
}

/// A page leaves when, and only when, the engine's rule allows it: its cells and a whole window fit
/// in the steps that ran. Then no later step reads it.
#[test]
fn a_page_leaves_as_soon_as_the_engine_lets_it() {
    for (steps, cells) in [(1, 1), (1, 4), (3, 4), (4, 4), (10, 4), (16, 5)] {
        let w = window(steps, cells);
        for pos in 0..100 {
            let first = w.pages_left_behind(pos);
            assert!(
                first == 0 || first * cells + steps <= pos,
                "{w:?} at {pos}: a page too early"
            );
            assert!(
                (first + 1) * cells + steps > pos,
                "{w:?} at {pos}: a page too late"
            );
            // The step at `pos` reads back to `pos + 1 - steps`.
            assert!(
                first * cells <= (pos + 1).saturating_sub(steps),
                "{w:?} at {pos}: a page that is read"
            );
        }
    }
    assert_eq!(window(u32::MAX, 1).pages_left_behind(u32::MAX), 0);
}

/// A request that continues after a page's end reads the pages from [`Window::back`] on, by a count
/// of the cells that the next step reads. It is also the number of pages that have left a request
/// there by the engine's rule, so exactly what such a request lists is kept.
#[test]
fn an_end_is_kept_with_the_pages_that_the_next_step_reads() {
    for (steps, cells) in [(1, 1), (1, 4), (3, 4), (4, 4), (10, 4), (16, 5), (1024, 16)] {
        let w = window(steps, cells);
        for end in 0..200 {
            let (back, pos) = (w.back(end), end * cells);
            assert_eq!(back, w.pages_left_behind(pos), "{w:?} behind page {end}");
            // The step at `pos` reads from here on, itself included.
            let reads = (pos + 1).saturating_sub(steps);
            assert!(
                back * cells <= reads,
                "{w:?} behind page {end}: a page is read that is not kept"
            );
        }
    }
    assert_eq!(
        [0, 63, 64, 65, 200].map(|end| window(1024, 16).back(end)),
        [0, 0, 0, 1, 136]
    );
}

/// **A request never holds more than its request slot and its share of the prompt tokens cost**,
/// with `n` prompt tokens and `d` further steps in flight, from every position on. And the bound is
/// tight: some request holds all but one page of it.
#[test]
fn a_request_slot_costs_what_a_request_can_hold() {
    for (steps, cells) in [(1, 1), (3, 4), (4, 4), (5, 4), (10, 4), (16, 5)] {
        let w = window(steps, cells);
        for d in 1..4 {
            let costs = w.costs(1 << 20, d);
            let mut most = 0;
            for n in 0..3 * cells {
                for pos in 0..100 {
                    let holds = w.filled(pos + n + d) - w.pages_left_behind(pos);
                    // Compared in cells, since the pages for prompt tokens are counted over all
                    // requests of a batch together.
                    assert!(
                        holds * cells <= costs * cells + n,
                        "{w:?}: {holds} pages at {pos}, {n} and {d}"
                    );
                    assert!(
                        w.filled(pos + n) - w.pages_left_behind(pos) <= w.listed(n),
                        "{w:?}: a request at {pos} with {n}"
                    );
                    most = most.max(if n == 0 { holds } else { 0 });
                }
            }
            assert!(
                most + 1 >= costs,
                "{w:?}: at most {most} are held of {costs}"
            );
        }
    }
}

/// The numbers for a window of 1,024 steps, pages of 16 and batches of 512 steps, and for the
/// smallest model of the tests.
#[test]
fn the_sizes_of_two_windows() {
    let load = WindowPoolSizing {
        request_slots: 32,
        places: 131_072,
        ahead: 1,
        batches: 1,
        steps: 512,
        kept: 0,
    };
    assert_eq!(window(1024, 16).costs(load.places, 1), 66);
    assert_eq!(
        Window::sized(1024, 16, load),
        Window {
            steps: 1024,
            cells: 16,
            pages: 32 * 66 + 32,
            max_listed_pages: 97
        }
    );
    let more = Window::sized(1024, 16, WindowPoolSizing { kept: 100, ..load });
    assert_eq!(
        more,
        Window {
            pages: 32 * 66 + 32 + 100,
            ..Window::sized(1024, 16, load)
        },
        "beside the request slots"
    );
    // A request that is shorter than the window costs its own pages.
    assert_eq!(window(1024, 16).costs(100, 1), 7);
    let tiny = WindowPoolSizing {
        request_slots: 1,
        places: 64,
        ahead: 1,
        batches: 1,
        steps: 8,
        kept: 0,
    };
    assert_eq!(
        Window::sized(3, 4, tiny),
        Window {
            steps: 3,
            cells: 4,
            pages: 3 + 2,
            max_listed_pages: 4
        }
    );
}

/// **Gemma 3 27B on eight TPU chips**: a window of 1,024 steps on pages of 128, 64 request slots
/// and batches of 1,024. With one batch in flight a slot costs 10 pages and 8 are set apart, with
/// two 10 and 24: the third batch is composed while they run.
#[test]
fn a_second_batch_in_flight_sets_more_pages_apart() {
    let load = |batches| WindowPoolSizing {
        request_slots: 64,
        places: 131_072,
        ahead: batches,
        batches,
        steps: 1_024,
        kept: 0,
    };
    let w = window(1_024, 128);
    let of = |n| {
        (
            w.costs(131_072, n),
            w.apart(1_024, n),
            Window::sized(1_024, 128, load(n)).pages,
        )
    };
    assert_eq!([1, 2].map(of), [(10, 8, 648), (10, 24, 664)]);
    // Held at the most by a request that writes: behind the window of the oldest batch that may
    // read, the steps of two in flight and of the next one.
    let held = |pos: u32| w.filled(pos + 4) - w.pages_left_behind(pos);
    assert_eq!((0..8_192).map(held).max(), Some(10));
}

/// Without a window there is none to report. Of several stores the longest window and the smallest
/// room count.
#[test]
fn several_stores_count_as_one() {
    assert_eq!(Window::of(&[store(4, 9, 9, None)], 4), Ok(None));
    let two = [
        store(4, 9, 9, None),
        store(4, 7, 5, Some(3)),
        store(4, 6, 8, Some(10)),
    ];
    assert_eq!(
        Window::of(&two, 4),
        Ok(Some(Window {
            steps: 10,
            cells: 4,
            pages: 6,
            max_listed_pages: 5
        }))
    );
}

/// **A store whose pages have another number of cells than the scheduler's is refused by its
/// number**, with a window or without one, wherever it is in the list. A store that holds one cell
/// for a request, such as a state that each step makes from the last one's, would otherwise be
/// given a unit for every page.
#[test]
fn a_store_with_other_pages_is_refused_by_its_number() {
    let paged = store(16, 9, 9, None);
    for (cells, window) in [(1, Some(2)), (1, None), (8, Some(3)), (32, None)] {
        let other = StoreSchema {
            store: StoreIdWire(5),
            ..store(cells, 9, 9, window)
        };
        for stores in [vec![paged, other], vec![other, paged], vec![other]] {
            let why = Window::of(&stores, 16).unwrap_err();
            assert_eq!(
                why,
                format!(
                    "store 5 has pages of {cells} cells, and the turn's pages have 16 positions"
                )
            );
        }
    }
    assert_eq!(
        Window::of(
            &[
                paged,
                StoreSchema {
                    store: StoreIdWire(5),
                    ..paged
                }
            ],
            16
        ),
        Ok(None),
        "control: the same pages"
    );
}
