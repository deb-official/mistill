"""Meta Circuit Distillation (MCD), vendored for DT-013 (PLAN/DT-013-MCD.md).

Source: https://github.com/luoyashuo/meta_circuit_distillation, commit 2fcdac0856b7cec23cb3e09d92c841680f098657
("Release official MCD implementation for NeurIPS 2026"), Apache License 2.0, Copyright 2026 The MCD Authors
(LICENSE and NOTICE in this folder are theirs, unchanged).

Files copied byte for byte from the upstream `src/` (sha256 of the copies = sha256 upstream):

  transcoder_model.py  d46b08e7db6af8823aaddbf2445836528a5a8a322b95b37298d5a15c7e8d0cac  (TranscoderSAE, its loss)
  losses.py            280576cbb9a1a7c6bbfdab0ab6dcd50a75a3aad1e54687a8e0e76f848759022d  (sliced_wasserstein_distance,
                                                                                         AttributionLoss)

This __init__.py is ours: the upstream package __init__ imports the whole training stack (accelerate Trainer, the
modified Qwen3/Llama/Gemma3 modeling files, the data module), none of which DT-013 runs. DT-013 calls the two
modules above unmodified; everything it re-expresses from the rest of upstream (the transcoder streaming loop of
transcoder_trainer.py, the MLP I/O capture of qwen3_modeling.py, the cross-layer cache and the stage-2 wiring of
models.py / trainer.py) is in scripts/dt013/mcd_adapter.py, each piece with the upstream lines it mirrors.

The two modules import loguru, jaxtyping and POT (`ot`) at module level. POT and jaxtyping are never called (an
unused import and an unused annotation type); loguru is logging only. scripts/dt013/mcd_adapter.py registers a
stand-in for whichever of the three is not installed before importing, so the files load unmodified either way.
"""
