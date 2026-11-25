#!/usr/bin/env python3
"""Validate the NLP environment without downloading a model."""

import argparse
import importlib
from importlib.metadata import version
import platform
from pathlib import Path
import subprocess
import sys


PACKAGES = {
    "vllm": "vllm",
    "transformers": "transformers",
    "accelerate": "accelerate",
    "datasets": "datasets",
    "scikit-learn": "sklearn",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "numpy": "numpy",
    "huggingface_hub": "huggingface_hub",
    "faiss": "faiss",
}

BASE_IMAGE_PIP_CHECK_WARNINGS = {
    (
        "opentelemetry-exporter-otlp-common 0.66b1 has requirement "
        "opentelemetry-sdk~=1.45.1, but you have opentelemetry-sdk 1.40.0."
    ),
    (
        'torch 2.13.0+cu130 has requirement nvidia-nccl-cu13==2.29.7; '
        'platform_system == "Linux", but you have nvidia-nccl-cu13 2.30.7.'
    ),
    "nvidia-cusparselt-cu13 0.8.1 is not supported on this platform",
}


def check_dependencies():
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"], text=True, capture_output=True
    )
    if result.stdout:
        print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr, flush=True)
    errors = set(result.stdout.splitlines())
    if result.returncode == 0:
        return
    if result.returncode != 1 or not errors or errors - BASE_IMAGE_PIP_CHECK_WARNINGS:
        raise RuntimeError("pip check reported unexpected dependency problems")
    print(
        "WARNING: pip check reported known conflicts inherited from the "
        "pinned base image.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also check a GH200 GPU")
    args = parser.parse_args()

    machine = platform.machine()
    print(f"Architecture: {machine}", flush=True)
    if machine not in ("aarch64", "arm64"):
        raise RuntimeError(f"Expected ARM64, got {machine}")

    modules = {}
    for distribution, module in PACKAGES.items():
        modules[module] = importlib.import_module(module)
        print(f"{distribution}=={version(distribution)}", flush=True)

    for line in Path("/opt/nlp-tools/requirements.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        distribution, expected = line.split("==", 1)
        actual = version(distribution)
        if actual != expected:
            raise RuntimeError(f"Expected {distribution}=={expected}, got {actual}")
    check_dependencies()

    numpy = modules["numpy"]
    pandas = modules["pandas"]
    pyarrow = modules["pyarrow"]
    datasets = modules["datasets"]
    values = numpy.array([1, 2, 3])
    frame = pandas.DataFrame({"value": values})
    table = pyarrow.Table.from_pandas(frame, preserve_index=False)
    dataset = datasets.Dataset.from_dict(table.to_pydict())
    if dataset["value"][:] != [1, 2, 3]:
        raise RuntimeError("NumPy/pandas/PyArrow/datasets round-trip failed")

    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit(values.reshape(-1, 1), values * 2)
    if not numpy.allclose(model.predict([[4]]), [8]):
        raise RuntimeError("scikit-learn smoke test failed")

    if args.gpu:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; run on a GPU node with apptainer --nv"
            )
        faiss_gpu_count = modules["faiss"].get_num_gpus()
        if faiss_gpu_count < 1:
            raise RuntimeError("FAISS cannot access a CUDA GPU")
        print(f"FAISS CUDA GPUs: {faiss_gpu_count}", flush=True)
        name = torch.cuda.get_device_name(0)
        capability = torch.cuda.get_device_capability(0)
        print(f"GPU: {name}, compute capability: {capability}", flush=True)
        if "GH200" not in name or capability != (9, 0):
            raise RuntimeError(
                "Expected a GH200 GPU with compute capability (9, 0), "
                f"got {name} {capability}"
            )
        result = torch.tensor([2.0], device="cuda") * 3
        torch.cuda.synchronize()
        if result.item() != 6:
            raise RuntimeError("CUDA tensor calculation failed")
        ops = importlib.import_module("vllm._custom_ops")
        input_tensor = torch.ones((1, 128), device="cuda", dtype=torch.float16)
        output_tensor = torch.empty_like(input_tensor)
        weight = torch.ones(128, device="cuda", dtype=torch.float16)
        ops.rms_norm(output_tensor, input_tensor, weight, 1e-6)
        torch.cuda.synchronize()
        if not torch.allclose(output_tensor, input_tensor, atol=1e-3, rtol=1e-3):
            raise RuntimeError("vLLM RMS normalization CUDA operation failed")
        print(
            f"PyTorch CUDA: {torch.version.cuda}; vLLM CUDA operation passed",
            flush=True,
        )

    print("Validation passed. Model inference was not tested.", flush=True)


if __name__ == "__main__":
    main()
