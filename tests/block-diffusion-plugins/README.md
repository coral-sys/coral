# coral-block-diffusion-plugins

## Role
The plugins that a deployment of a block-diffusion model links: its operators, laws, number formats and step rule, as one type. It names no
device. No root (`engines/shared` or `engines/<model>/<card>-session`) picks it, as no device but the CPU of the tests has kernels for such a model: the tests certify plans
under it and run them.

## Trust
No trusted code.

## Entry points
`BlockLibrary`, `Rounds`, `host_kernel`.
