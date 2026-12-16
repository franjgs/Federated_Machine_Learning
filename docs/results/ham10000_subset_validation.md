# HAM10000 subset pipeline validation (preliminary)

## Scope and runtime

**Status: preliminary historical smoke test, not definitive experimental results.** It used a deterministic, artificially balanced subset of 350 images (50 per `dx`, random seed 42). It predates the seed/pool index correction; its reported seed/pool counts and metrics must be read as historical output of the faulty selection logic. This does not reproduce HAM10000's original class distribution and cannot estimate performance on the full dataset. Each extractor used a temporary, isolated Parquet cache, removed when the command finished. The machine had the full metadata and image set locally.

Command:

```bash
conda run -n federated-skin-lesion python experiments/validate_ham10000_subset.py \
  --max-images 350 --seed-size 180 --rounds 2 --clients 3 --samples-per-client 4
```

The recorded environment reported `torch 2.5.1`, `torchvision 0.20.1`, MPS built `true`, MPS available `false`, and selected extractor device `cpu`. These timings are CPU timings and do not verify MPS execution. The currently inspected interpreter in this workspace is `/Volumes/Lacie_8Tb/Programs/miniconda3/bin/python` (base), with torch `2.10.0`, torchvision `0.16.2`, and MPS unavailable; no dependencies were reinstalled. The validated Macario environment is reported separately by the project owner and must be checked using the commands in the request before claiming this workspace uses it.

## Extraction and cache results

| Extractor | Width | Rows | Failures | First pass | Per successful image | Cache reload |
|---|---:|---:|---:|---:|---:|---:|
| Handcrafted (ABCD + GLCM) | 11 | 345 | 5 | 11.257 s | 0.0326 s | 0.076 s |
| ResNet18 | 512 | 350 | 0 | 37.171 s | 0.1062 s | 0.033 s |
| Fusion | 523 | 350 | 0 | 55.246 s | 0.1578 s | 0.033 s |

All three cache reloads returned the expected rows with `image_id`, `lesion_id`, and `dx` preserved. Extractor manifests and per-extractor failure CSVs were written and checked. The five handcrafted failures were rejected zero vectors; representative cases showed the segmenter could not identify a valid lesion region. Fusion's 350 rows came from an independent fusion extraction and cache: its deep component kept the concatenated vector nonzero even when handcrafted returned an invalid zero vector. Thus the fusion failure log did not inherit handcrafted failures, and comparing those raw row counts was inconsistent. Fusion now rejects a vector if either component is empty/wrong-width, non-finite, or all-zero; its version change invalidates old fusion caches. Once regenerated, the common cohort is the intersection of valid `image_id`s across all three extractors. The prior 345-row intersection and metrics below predate that correction and are preliminary only.

## Lesion-grouped partitions and logistic baselines

The intersection across extractors contained 345 image IDs because the five handcrafted failures were excluded. The common IDs were split by `lesion_id`; seed/pool/validation/test sizes were 124/118/32/71 images (112/112/32/64 lesions). Every pair of partitions had zero overlapping lesions.

Seven-class logistic results on the 71-image test set (balanced accuracy / macro F1):

| Extractor | Seed only | Federated | Centralized, same client samples | Centralized, all training |
|---|---:|---:|---:|---:|
| Handcrafted | 0.296 / 0.259 | 0.324 / 0.282 | 0.257 / 0.242 | 0.314 / 0.310 |
| ResNet18 | 0.516 / 0.510 | 0.515 / 0.511 | 0.506 / 0.508 | 0.565 / 0.556 |
| Fusion | 0.496 / 0.493 | 0.476 / 0.475 | 0.452 / 0.458 | 0.503 / 0.494 |

These are **preliminary** pipeline checks on a small, artificially balanced sample, not definitive results or performance estimates for HAM10000's original distribution. The test set is small and the seven-class scores are noisy. No binary label mapping was applied. Federated parameters were two rounds, three clients per round, four samples per client, 10 initial epochs, and one local epoch. Since fusion validity has now changed, these metrics are retained only as historical preliminary numbers and must not be presented as the corrected comparison.

## Relation to the main binary experiment

This 350-image artifact remains a historical, preliminary seven-class smoke test from before fusion rejected invalid handcrafted components. It is not replaced by the main experiment. The separate full-cohort binary comparison is documented in [binary logistic extractor comparison](binary_logistic_comparison.md); its handcrafted cache provenance still needs review before that run is called definitive.

The machine-readable report was written locally to `data/artifacts/ham10000_subset_validation.json`; generated artifacts under `data/` are not versioned. Re-run with `--max-images 350` or a different cap; the script never uses the full metadata set by default.

## MPS and `libjpeg.9.dylib`

The report confirms that this run did **not** use MPS: availability was false and the extractor selected CPU. The earlier standalone MPS validation described by the project owner may have used a different interpreter or build; inspect the active environment with:

```bash
conda run -n federated-skin-lesion python -c "import torch; print(torch.__version__, torch.backends.mps.is_built(), torch.backends.mps.is_available())"
```

The `torchvision.io` extension warning says the native image I/O extension could not load because it requests `libjpeg.9.dylib`, while this environment provides the `libjpeg-turbo` 8 ABI. This pipeline opens source images through Pillow (`PIL.Image`) and uses Torchvision's model transform; it does not call `torchvision.io`. The warning therefore did not block any of the 350 deep or fusion extractions. Code paths that call `torchvision.io` image decode/encode operators remain unavailable until the wheel/library mismatch is fixed. The upstream warning and the Apple Silicon dylib issue describe this extension-specific failure ([Torchvision image I/O loader](https://github.com/pytorch/vision/blob/main/torchvision/io/image.py), [Torchvision Apple Silicon dylib issue](https://github.com/pytorch/vision/issues/5413)).

`environment.yml` specifies conda-forge only, with `nodefaults`, and the validated PyTorch/Torchvision versions; it contains no pip wheels. Do not reinstall dependencies as part of this correction.
