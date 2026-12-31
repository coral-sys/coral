# The drivers of the standard library

## Role

Copy bytes to a GPU and back, launch a kernel and read what a device says of itself, by CUDA and by HIP, with `coral-std` as the only dependency. It shows that every type which these calls take or return has a name outside.

## Trust

None: test code outside the claim. It is compiled and never run on a GPU here.

## Entry points

`round_trip`, `Loaded` and `about` in [src/lib.rs](src/lib.rs), once for each driver.
