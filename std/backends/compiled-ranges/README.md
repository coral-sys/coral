# coral-backend-compiled-ranges

## Role
A session names memory by ranges of addresses. A device that runs compiled programs keeps arrays, and a call takes and gives whole ones. `RangeMap` stands between: it makes up the addresses
and says which array each byte belongs to, the newest one laid over it. A short array may lie over the front of a long one, which then stays with its tail. An array is named to be freed
once no byte is its own. An array is a number of the caller's; the crate calls no driver and knows no element types.

## Trust
Proved in Verus: every function states what it does to the map from an address to its array (`RangeMap::view`). That the device's array of a number holds the bytes that the session expects is
not said here. The tests hold the map to a slow model with one owner for each byte, and show that the model catches a forgotten tail and an array that is freed too early or never.

## Entry points
`RangeMap`: `alloc`, `lay`, `whole`, `one`, `inside_one`, `inside`, `inside_near`, `pieces`. `LaunchRanges`: `new`, `add`, which holds the ranges of one launch against each other, by a mark on the piece that each lies in. Both `inside_near` and `add` look first behind the place that they found last, since a launch asks in the order of the addresses.
