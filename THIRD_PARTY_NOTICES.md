# Third-Party Notices & Upstream Attributions

`secp256k1-gpu-audit` is released under the **MIT License** (see [`LICENSE`](LICENSE)) and includes or links against the following third-party open-source projects:

---

## 1. `G6K-GPU-Tensor` (Patched Copy in `third_party/G6K-GPU-Tensor/`)

* **Original Repository:** <https://github.com/WvanWoerden/G6K-GPU-Tensor>
* **Upstream G6K Project:** <https://github.com/fplll/g6k>
* **Authors:** Léo Ducas, Marc Stevens, Wessel van Woerden, Martin Albrecht, and the G6K / G6K-GPU-Tensor contributors.
* **Modifications in Our Bundled Version:**
  * CUDA 12.0+ and `sm_86` (Ampere / RTX 3050 4 GB VRAM) build & kernel fixes (`cuda/GPUStreamGeneral.cu`, `kernel/gpu_sieve.cpp`, `kernel/simhash.inl`, `kernel/Makefile`).
  * Python 3.12 / Cython 3 compatibility patches (`setup.py`, `g6k/siever.pyx`, `g6k/siever_params.pyx`, `g6k/__init__.py`, `g6k/utils/util.py`).
  * Progressive pump / BKZ / workout stability fixes (`g6k/algorithms/bkz.py`, `g6k/algorithms/pump.py`, `g6k/algorithms/workout.py`).

## 2. `parallel-hashmap` (Bundled Header-Only inside `third_party/G6K-GPU-Tensor/parallel-hashmap/`)

* **Original Repository:** <https://github.com/greg7mdp/parallel-hashmap>
* **License:** Apache License 2.0 (see `third_party/G6K-GPU-Tensor/parallel-hashmap/LICENSE`).

## 3. `libsecp256k1` (Dynamically Linked System Dependency)

* **Original Repository:** <https://github.com/bitcoin-core/secp256k1>
* **License:** MIT License. Used in `cuda/full_256bit_3bit_v4.cu` for final elliptic-curve key verification (`d·G == Q`).
