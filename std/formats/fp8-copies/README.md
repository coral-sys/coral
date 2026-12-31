# coral-format-fp8-copies

## Role
Writes a matrix of a checkpoint once more in FP8, for `coral pin`: 8-bit codes with a 32-bit scale for each block, by vLLM's arithmetic. Which matrix, into which file and in which blocks, the model says
(`TokenFamily::coded_copies` of `plan/schema`); the application gives its model as `WithFp8Copies` of it, and `server/startup` writes what comes back, in whatever format.

Plain Rust, no proof: a start checks the digest of the file and not how it was made. So a model gives such a copy to a network that only proposes tokens, whose proposals the model itself verifies.

## Trust
No trusted code.

## Entry points
`WithFp8Copies`

## Controls
`src/lib.rs`, its tests: every code is the nearest one, by looking at each number of the format; the codes and scales are those of vLLM's formula, with a scale changed by one bit, two scales exchanged and a
code beside its own planted; what is no matrix of finite numbers is refused by its name.
