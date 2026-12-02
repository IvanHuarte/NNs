"""Temporary: float64/complex128 matmul throughput and error with and without
cuBLAS FP64 emulation (CUBLAS_EMULATE_DOUBLE_PRECISION). Not part of the repo."""

import ctypes
import glob
import json
import os
import subprocess
import sys
import time

SETTINGS = {
    "default": {},
    "off": {"CUBLAS_EMULATE_DOUBLE_PRECISION": "0"},
    "on": {"CUBLAS_EMULATE_DOUBLE_PRECISION": "1"},
    "on_eager": {
        "CUBLAS_EMULATE_DOUBLE_PRECISION": "1",
        "CUBLAS_EMULATION_STRATEGY": "eager",
    },
}
SIZES = [1024, 2048, 4096, 8192]


def cublas_version():
    pattern = os.path.join(sys.prefix, "lib/python3*/site-packages/nvidia/cu13/lib/libcublas.so.13")
    lib = ctypes.CDLL(glob.glob(pattern)[0])
    parts = []
    for prop in range(3):
        value = ctypes.c_int()
        lib.cublasGetProperty(prop, ctypes.byref(value))
        parts.append(value.value)
    return ".".join(map(str, parts))


def measure():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np

    out = {"device": str(jax.devices()[0].device_kind), "cublas": cublas_version()}
    matmul = jax.jit(lambda a, b: a @ b)
    rng = np.random.default_rng(0)
    for dtype in ("float64", "complex128"):
        for n in SIZES:
            a = rng.standard_normal((n, n))
            b = rng.standard_normal((n, n))
            if dtype == "complex128":
                a = a + 1j * rng.standard_normal((n, n))
                b = b + 1j * rng.standard_normal((n, n))
            da, db = jnp.asarray(a), jnp.asarray(b)
            c = matmul(da, db).block_until_ready()
            reps = 3 if n >= 4096 else 10
            t0 = time.perf_counter()
            for _ in range(reps):
                c = matmul(da, db).block_until_ready()
            dt = (time.perf_counter() - t0) / reps
            flops = (8 if dtype == "complex128" else 2) * n**3
            # Error against a CPU reference on a row block (cheap).
            rows = slice(0, 256)
            ref = a[rows] @ b
            err = float(np.abs(np.asarray(c[rows]) - ref).max() / np.abs(ref).max())
            out[f"{dtype}_{n}"] = {"tflops": flops / dt / 1e12, "rel_err": err}
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        print("RESULT " + json.dumps(measure()), flush=True)
        sys.exit(0)
    results = {}
    for name, extra in SETTINGS.items():
        env = {**os.environ, **extra}
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--child"],
            env=env, capture_output=True, text=True,
        )
        line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
        results[name] = json.loads(line[0][7:]) if line else {"error": proc.stderr[-2000:]}
        print(name, json.dumps(results[name]), flush=True)
    print("ALL " + json.dumps(results))
