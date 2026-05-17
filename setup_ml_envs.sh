#!/usr/bin/env bash
set -e

echo "Select an option:"
echo "1. Install only"
echo "2. Only verify (GPU placement)"
echo "3. Only benchmark (GPU vs CPU, size 1024)"
echo "4. Install and verify (default)"
echo "5. Install, verify, and benchmark"
read -p "Enter choice [4]: " choice
choice=${choice:-4}

install_envs() {
  export UV_LINK_MODE=${UV_LINK_MODE:-clone}

  mkdir -p ~/py_envs/{tf,torch,ml}-seed

  for project in {tf,torch,ml}-seed; do
    cd ~/py_envs/$project
    if [ ! -f pyproject.toml ]; then
      uv init --bare --python 3.12.13
    fi
    if [ ! -d .venv ]; then
      uv venv --python 3.12.13
    fi
  done

  cd ~/py_envs/tf-seed
  uv add "tensorflow==2.19.1" "tensorflow-metal==1.2.0"

  cd ~/py_envs/torch-seed
  uv add torch torchvision torchaudio

  cd ~/py_envs/ml-seed
  uv add "tensorflow==2.19.1" "tensorflow-metal==1.2.0" torch torchvision torchaudio
}

create_scripts() {
  # verify.py for tf-seed
  cat > ~/py_envs/tf-seed/verify.py <<'PY'
import tensorflow as tf
print("TensorFlow version:", tf.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
assert gpus, "No TensorFlow GPU detected"
with tf.device("/GPU:0"):
    a = tf.random.normal([128,128])
    b = tf.random.normal([128,128])
    c = tf.matmul(a, b)
print("Tensor device:", c.device)
assert "GPU:0" in c.device, f"TensorFlow computation did not run on GPU: {c.device}"
print("TensorFlow GPU verification successful.")
PY

  # verify.py for torch-seed
  cat > ~/py_envs/torch-seed/verify.py <<'PY'
import torch
print("PyTorch version:", torch.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())
assert torch.backends.mps.is_built(), "PyTorch was not built with MPS support"
assert torch.backends.mps.is_available(), "PyTorch MPS GPU is not available"
device = torch.device("mps")
a = torch.randn(128,128, device=device)
b = torch.randn(128,128, device=device)
c = torch.matmul(a, b)
print("Tensor device:", c.device)
assert c.device.type == "mps", f"PyTorch computation did not run on MPS: {c.device}"
print("PyTorch GPU verification successful.")
PY

  # verify.py for ml-seed
  cat > ~/py_envs/ml-seed/verify.py <<'PY'
print("=== TensorFlow Check ===")
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow version:", tf.__version__)
print("GPUs:", gpus)
assert gpus, "No TensorFlow GPU detected"
with tf.device("/GPU:0"):
    a = tf.random.normal([128,128])
    b = tf.random.normal([128,128])
    c = tf.matmul(a, b)
print("TensorFlow tensor device:", c.device)
assert "GPU:0" in c.device

print("\n=== PyTorch Check ===")
import torch
print("PyTorch version:", torch.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())
assert torch.backends.mps.is_built()
assert torch.backends.mps.is_available()
device = torch.device("mps")
x = torch.randn(128,128, device=device)
y = torch.randn(128,128, device=device)
z = torch.matmul(x, y)
print("PyTorch tensor device:", z.device)
assert z.device.type == "mps"

print("\nBoth TensorFlow and PyTorch GPU verification successful.")
PY

  # benchmark.py for tf-seed
  cat > ~/py_envs/tf-seed/benchmark.py <<'PY'
import time, tensorflow as tf
N = 1024
for dev in ["/GPU:0", "/CPU:0"]:
    with tf.device(dev):
        a = tf.random.normal([N, N]); b = tf.random.normal([N, N])
        t0 = time.perf_counter()
        c = tf.matmul(a, b); c.numpy()
        dt = time.perf_counter() - t0
        print(f"{dev}: {dt:.6f} s -> {c.device}")
PY

  # benchmark.py for torch-seed
  cat > ~/py_envs/torch-seed/benchmark.py <<'PY'
import time, torch
N = 1024
for dev in ["mps", "cpu"]:
    device = torch.device(dev)
    a = torch.randn(N, N, device=device); b = torch.randn(N, N, device=device)
    t0 = time.perf_counter()
    c = torch.matmul(a, b)
    if dev == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    print(f"{dev}: {dt:.6f} s -> {c.device}")
PY

  # benchmark.py for ml-seed
  cat > ~/py_envs/ml-seed/benchmark.py <<'PY'
print("=== TensorFlow ===")
import time, tensorflow as tf
N = 1024
for dev in ["/GPU:0", "/CPU:0"]:
    with tf.device(dev):
        a = tf.random.normal([N, N]); b = tf.random.normal([N, N])
        t0 = time.perf_counter()
        c = tf.matmul(a, b); c.numpy()
        print(f"{dev}: {time.perf_counter()-t0:.6f} s -> {c.device}")

print("\n=== PyTorch ===")
import torch
for dev in ["mps", "cpu"]:
    device = torch.device(dev)
    a = torch.randn(N, N, device=device); b = torch.randn(N, N, device=device)
    t0 = time.perf_counter()
    c = torch.matmul(a, b)
    if dev == "mps":
        torch.mps.synchronize()
    print(f"{dev}: {time.perf_counter()-t0:.6f} s -> {c.device}")
PY
}

run_verify() {
  for p in tf-seed torch-seed ml-seed; do
    echo "===== $p verify.py ====="
    (cd ~/py_envs/$p && uv run python verify.py)
  done
}

run_benchmark() {
  for p in tf-seed torch-seed ml-seed; do
    echo "===== $p benchmark.py ====="
    (cd ~/py_envs/$p && uv run python benchmark.py)
  done
}

case "$choice" in
  1)
    install_envs
    ;;
  2)
    create_scripts
    run_verify
    ;;
  3)
    create_scripts
    run_benchmark
    ;;
  4)
    install_envs
    create_scripts
    run_verify
    ;;
  5)
    install_envs
    create_scripts
    run_verify
    run_benchmark
    ;;
  *)
    echo "Invalid choice"
    exit 1
    ;;
esac
