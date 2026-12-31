# coral-memory-chunk-arena

## Role

Device memory in chunks that move between kinds of state while the server runs, for a model that asks for it. No server uses it yet: the engine allocates every buffer once at the start. Its users are `tests/witness/chunk-arena`.

On a CUDA GPU each call that maps or unmaps a chunk takes a lock of the driver that all processes and all cards of the machine share, so a call can stand as long as another process's call does.

## Trust

Verified code; no trusted code. What a driver does with mapped memory is the contract of the trait `backing::MemoryBacking`, which whoever implements it on a card has to state as trust.

## Entry points

- `store`: one kind of state, for whoever writes a model: start here
- `arena`: whose each chunk is, leases of places, and when a chunk may go to somebody else
- `backing`: what a driver does with mapped memory, and the size of a chunk
