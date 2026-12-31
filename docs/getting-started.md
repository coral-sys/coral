# Getting Started

By the end of this tutorial, you have a running OpenAI-compatible Coral server answering requests for DeepSeek-V2-Lite-Chat on one NVIDIA H100 GPU.

[What has been tested on which GPU](serving-reference.md#what-has-been-run) · [Full serving reference](serving-reference.md)

## Prerequisites

- Linux with 1 dedicated NVIDIA H100 GPU (no other user or program on it while the server runs) and driver 580.196.07 (other drivers are refused unless `--allow-untested-driver` is passed, and such a run is outside Coral's guarantee; see [UNTESTED-DRIVER.md](../server/devices/h100/UNTESTED-DRIVER.md))
- `git`, `rustup`, a C++ compiler, Python 3.12 (with `venv`), and network access for the first build
- At least 62.8 GB of free host memory and up to 20 GB of free disk space for the build (plus the model weights)

## 1. Clone Coral

```bash
git clone https://github.com/coral-sys/coral.git
cd coral
```

## 2. Download the model weights

Install the `hf` CLI in a virtual environment and download the pinned weights outside the checkout:

```bash
python3 -m venv ~/hf-cli && ~/hf-cli/bin/pip install huggingface_hub
~/hf-cli/bin/hf download deepseek-ai/DeepSeek-V2-Lite-Chat \
  --revision 85864749cd611b4353ce1decdb286193298f64c7 \
  --exclude "original/*" \
  --local-dir ~/models/deepseek-v2-lite
```

## 3. Build and start the server

```bash
./coral serve h100-deepseek-v2 ~/models/deepseek-v2-lite
```

On a managed cluster, see [Managed Clusters](serving-reference.md#managed-clusters).

The first launch builds the server, kernels, and libraries and takes about 15 to 30 minutes; later launches reuse the build.

## 4. Wait until the server is ready

The server is ready when it prints a line beginning with:

```text
coral-server: ready, listening on 127.0.0.1:8000
```

## 5. Send a first request

In a second terminal, `/v1/models` returns the served model ID, which is the name of the model's folder (`deepseek-v2-lite`), and `/v1/chat/completions` returns a JSON chat completion:

```bash
curl http://127.0.0.1:8000/v1/models
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v2-lite","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

## 6. Stop the server

Press Ctrl-C in the server's terminal. Ctrl-C ends the server with exit code `0` and breaks off any answer in flight with `finish_reason` `abort`.
