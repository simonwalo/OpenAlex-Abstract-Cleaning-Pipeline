# Measured GPU environment

The published study used one NVIDIA GH200 module with 96 GB HBM and 128 GB LPDDR memory on NAISS Arrhenius. This is a tested configuration, not a universally established minimum.

The aarch64 container reported:

| Component | Version |
| --- | --- |
| vLLM | 0.32.0 |
| Transformers | 5.19.0 |
| Accelerate | 1.15.0 |
| Datasets | 5.2.0 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 |
| PyArrow | 26.0.1 |
| NumPy | 2.2.6 |
| huggingface_hub | 2.2.0 |
| FAISS | 1.14.1 |

Measured single-job runtimes were:

- 20,000 Qwen validity labels: 23.13 minutes
- mmBERT training: 14.25 minutes
- mmBERT inference on the study sets: 0.64 minutes
- 18,770 embedding pairs and similarities: 2 minutes
- all-pairs Qwen mismatch judgments: 27.74 minutes

## Container and offline use

The `environment/` directory includes the complete Apptainer definition, pinned Python requirements, and validation script used for the GPU environment. The base image is pinned by digest. Build it from this repository with:

```bash
cd environment
apptainer build nlp-tools-gpu.sif nlp_tools_gpu.def
```

The definition expects the ARM64/aarch64 architecture, builds FAISS GPU for CUDA compute capability 9.0, and therefore targets an NVIDIA GH200. The resulting SIF image itself is intentionally not committed to GitHub.

After building, run the non-GPU validation locally or the full GPU check on a GH200 node:

```bash
apptainer exec nlp-tools-gpu.sif python3 /opt/nlp-tools/validate.py
apptainer exec --nv nlp-tools-gpu.sif python3 /opt/nlp-tools/validate.py --gpu
```

The validator checks package versions, common data round trips, scikit-learn, CUDA, FAISS GPU visibility, a PyTorch CUDA operation, and a vLLM CUDA operation. It does not download or run an inference model.

For offline clusters, pre-download model weights outside the jobs and provide their local paths through `QWEN_MODEL_ID`, `EMBEDDING_MODEL_ID`, `MMBERT_BASE_MODEL_ID`, and `VALIDITY_MODEL_ID`.

The Slurm scripts deliberately do not contain an account, username, project path, or model-cache path. Supply those as environment variables or Slurm submission options.

## Rebuild boundaries

The Docker base image, Python package versions, and FAISS tag are pinned. APT packages and the `cmake>=3.24` build tool are not pinned to immutable package revisions, so an exact byte-for-byte image rebuild is not guaranteed. Record the host Apptainer version and resulting SIF checksum when reproducing a run.

## Approximate model memory

- [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) classifier: GPU practical; tested on the GH200 configuration.
- [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B): GPU recommended.
- [Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8): requires a large-memory GPU configuration; the tested run used 96 GB HBM.

Do not assume the reported GH200 timings transfer to another accelerator, driver, CUDA, quantization, or container build.
