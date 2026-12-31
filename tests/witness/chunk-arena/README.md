# coral-witness-chunk-arena

## Role
Users of the chunk arena (`std/memory/chunk-arena`), written as a model's author would write them and checked by Verus: a paged cache whose pages are shared, convolution states that lie across the border of two chunks, windows, and pictures of any size, all in one arena at the same time (`users`). Whoever wants to give a new kind of state memory from the arena starts here and at `std/memory/chunk-arena/src/store.rs`.

The tests (`tests/shared_memory`) run them and more on a pretend card that has bytes and two queues which run out of step, with chunks of four sizes, one of them no power of two: memory moves between the kinds while launches are in flight, a state goes to the host and comes back to other memory, and every byte is compared.

## Trust
None: a test, never reached by a shipped build. The pretend card stands for a driver: it keeps to the contract of `MemoryBacking` and stops the test at every use of memory that a real card would punish.

## Entry points
- `users::FourKinds`: the four kinds, opened on one arena
- `cargo test -p coral-witness-chunk-arena`
