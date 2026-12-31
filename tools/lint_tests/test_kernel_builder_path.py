"""Lint controls for the builder path of served kernel contracts and parts."""

from lint_harness import Base, crate_path


class KernelBuilderPath(Base):
    def test_kernel_code_cannot_redirect_builders(self):
        for package, attribute in self.cases((
            ("coral-kernel-mi210", "kernel_contract(builders = ::other::words, { on: HERE })"),
            ("coral-kernel-contract-parts", "part(builders = ::other::words)"),
            ("coral-cpu-kernels", "part(builders = ::other::words)"),
        )):
            with self.subTest(package=package):
                self.t.append(crate_path(package, "src/lib.rs"), f"#[{attribute}]\npub fn planted() {{}}\n")
                self.only_vla("kernel-builder-path", "builders")
