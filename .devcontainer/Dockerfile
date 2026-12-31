# The development environment of Coral, for Linux on amd64 and without a GPU: Rust, Verus and what they build with.
# docs/development-container.md says how to use it. The build context is coral/, of which .dockerignore lets two files through.
#
# Versions: the Rust channel is read from rust-toolchain.toml and the Verus release from Cargo.toml. The checksum of the Verus archive, the
# base image and rustup are named here alone; where ci/verus-oracle/Dockerfile of the llm-eq repository is present, tools/publish.py holds the two
# checksums of Verus against each other. The lint tools are not in the image: setup.sh installs them, as tools/lint-tools.env pins them.
ARG BASE=ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
FROM --platform=linux/amd64 ${BASE} AS pins
# In a stage of its own, so that an edit elsewhere in Cargo.toml downloads nothing again.
COPY Cargo.toml rust-toolchain.toml /tmp/
RUN set -eu; \
    rust=$(sed -n 's/^channel *= *"\(.*\)"$/\1/p' /tmp/rust-toolchain.toml); \
    verus=$(sed -n '/^\[workspace\.metadata\.verus\]$/,/^$/s/^release *= *"\(.*\)"$/\1/p' /tmp/Cargo.toml); \
    [ -n "$rust" ]; [ -n "$verus" ]; \
    printf 'RUST_TOOLCHAIN=%s\nVERUS_RELEASE=%s\n' "$rust" "$verus" > /pins

FROM --platform=linux/amd64 docker:27-cli@sha256:851f91d241214e7c6db86513b270d58776379aacc5eb9c4a87e5b47115e3065c AS docker-cli

FROM --platform=linux/amd64 ${BASE}

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl unzip git build-essential pkg-config libssl-dev python3 \
      python3-venv \
    && rm -rf /var/lib/apt/lists/*

# The Docker program alone, with no daemon and no socket: for Coral's own build machines. Developing in the container does not use it.
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

COPY --from=pins /pins /opt/pins
ENV RUSTUP_HOME=/opt/rustup PATH=/opt/cargo/bin:/opt/verus-x86-linux:$PATH
ARG RUSTUP_VERSION=1.29.4
ARG RUSTUP_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13
RUN . /opt/pins \
 && curl --proto '=https' --tlsv1.2 -sSfo /tmp/rustup-init \
      "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
 && echo "${RUSTUP_SHA256}  /tmp/rustup-init" | sha256sum --check --strict \
 && chmod +x /tmp/rustup-init \
 && CARGO_HOME=/opt/cargo /tmp/rustup-init -y --no-modify-path --default-toolchain "${RUST_TOOLCHAIN}" --profile minimal \
      -c clippy -c rustfmt -c rust-analyzer -c rust-src \
 && rm /tmp/rustup-init

ARG VERUS_X86_LINUX_SHA256=5ba9497f2f90cf652b3aced4b5cb259cac6345b69f47c4c704c6a8702e78ac75
RUN . /opt/pins \
 && curl -sSfL -o /tmp/verus.zip \
      "https://github.com/verus-lang/verus/releases/download/release/${VERUS_RELEASE}/verus-${VERUS_RELEASE}-x86-linux.zip" \
 && echo "${VERUS_X86_LINUX_SHA256}  /tmp/verus.zip" | sha256sum --check --strict \
 && unzip -q /tmp/verus.zip -d /opt \
 && rm /tmp/verus.zip \
 && grep -qF "\"version\": \"${VERUS_RELEASE}\"" /opt/verus-x86-linux/version.json \
 && verus --version

# Since 1.100 cargo writes no target/debug/deps and no .fingerprint. tools/bar.sh, and ci/sync_mtimes.py and the sweep of the proofs in the llm-eq
# repository, read those: without them a crate built from another checkout could pass as fresh. This is cargo's own way back, and temporary by its name.
ENV __CARGO_TEMPORARY_BUILD_DIR_NEW_LAYOUT_OPT_OUT=1

# Verus's launcher sets this for its own child and tells cargo that the build depends on it. Cargo itself does not see it, so without this line
# it builds vstd and all above it again at every call.
ENV VERUS_Z3_PATH=/opt/verus-x86-linux/z3

# Where the named volumes go (caches.env). Any user may write there, so the container can run as the owner of the checkout, whatever
# that user's number is: a new volume takes these rights over.
RUN mkdir -p /cache/tools /cache/target && chmod 1777 /cache /cache/tools /cache/target

# The base image's own user, number 1000.
USER ubuntu
