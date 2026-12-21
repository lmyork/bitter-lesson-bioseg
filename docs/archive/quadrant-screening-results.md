# Initial candidate dataset screening

Screened 2026-12-16. This is an image/mask geometry screen, not a model evaluation or a test of the hypothesis in `quadrant-followup-hypothesis.md`.

## Method and limitations

We applied the baseline root analysis's median foreground distance-transform width (twice the median distance to background), scaled using `min(1024 / image_width, 1024 / image_height)`. The 1024 × 1024 output grid is an assumed proxy, not an observed model output; the scaling can upscale small inputs. Actual output dimensions, aspect padding, and inference preprocessing must be recorded and the measurements recomputed before comparison with the existing benchmark. Each whole mask contributes one width, so it does not separately describe thin and thick roots within an image.

For comparability with the existing script, contrast is Euclidean distance between the mean OpenCV 8-bit Lab-encoded foreground and 21-pixel dilated background-ring colors. This is not standard CIELAB Delta E: OpenCV's 8-bit Lab channels use scaling and offsets. The exploratory 38 cutoff is in these encoded units. We use thresholds of width 15 and encoded Lab distance 38 solely for provisional screening. Neither threshold is a validated physical boundary. Different ring content, annotations and image geometry can affect results.

Counts are images, not independent specimens; repeated views/time points must be grouped in any analysis. No model calls, segmentation scores, confidence intervals, or causal tests were performed. Spot-checked one PlantRootSeg mask overlay visually; comprehensive mask/label quality auditing remains necessary.

## Results

| Source | Pairs | Q1 large/high | Q2 large/lower | Q3 fine/high | Q4 fine/lower |
|---|---:|---:|---:|---:|---:|
| DeepRootLab (AgML mirror) | 438 | 3 | 273 | 2 | 160 |
| PlantRootSeg v1 partial dataset | 176 | 5 | 30 | 58 | 83 |

**DeepRootLab:** RGB images are 1024 × 1224 pixels; the matching RGBA mask uses transparent background and nonzero alpha for roots. Across all pairs, median proxy width is 20.08 px and median encoded Lab distance 5.52. The source provides 365 train and 73 validation rows, with no test split in this mirror; there are 79 unique PipeIDs. Temporal and pipe dependence and extreme masks require review before sampling. It mainly contributes lower-contrast examples, rather than solving the fine/high gap.

**PlantRootSeg:** The archive's labelled pairs are 176 peanut minirhizotron images. Median proxy width is 11.47 px and median encoded Lab distance 28.69. The 58 Q3 images span 26 tube/location identifiers; all 176 images span 45. These are repeated observations, not 176 independent samples. The high-contrast fine examples are promising for within-task comparisons, but as a minirhizotron root source the dataset may overlap the original PRMI source or acquisition; exact original test image basenames did not match archive filenames, which does not rule out overlap or shared specimens. Confirm provenance and near-duplicates before claiming independent validation. The partial archive also includes other images without paired labels; they are excluded.

## Reproduce

Download files into ignored `data/raw/followup/`:

- DeepRootLab: [Project-AgML parquet at revision a6ec3d64894fb2fae7f38575903d45ae08f91272](https://huggingface.co/datasets/Project-AgML/DeepRootLab_root_segmentation/resolve/a6ec3d64894fb2fae7f38575903d45ae08f91272/data/train-00000-of-00001.parquet), saved as `deeprootlab/data.parquet`. SHA-256 `3939dc890a5ac4c0bdc6229232e0021fd8f61ae5aa7c241dbcef90f97dc85a4f`. The mirror identifies CC BY 4.0; verify the underlying source's terms and attribution for reuse.
- [PlantRootSeg v1.0 archive](https://zenodo.org/records/3462856), saved as `plantrootseg/dataset.zip`. SHA-256 `94484b7f8538ecc161259d16e18815df2f5fd1613f918bba76ab5b5ee1e89af5`. Check source license and provenance before reuse.

Install project dependencies and `pyarrow`, then run `python scripts/09_screen_deeprootlab.py` and `python scripts/10_screen_plantrootseg.py`. Both accept `--input`, `--output`, and `--output-side`; CSVs are in `output/analysis/`. The files are local and ignored; the screen outputs and scripts can be versioned separately.

HALVS and LVD2021 require requests for full access. The PlantSeg repository points to OSF but the OSF storage listing returned no files during this check. The previously identified CHASE_DB1 download URL returned HTTP 403. RootNav annotation suitability remains to be verified. No access request was sent.

## Additional fibre and vessel candidates

**Wastewater microfibres** ([dataset](https://huggingface.co/datasets/femartip/microfibres_CA_filter), revision `502903a9aada7b67fe823a6aee5889231a1006c8`): downloaded all 1,287 rows (SHA-256 `8ffba450f6f49e959e6ff57bd8f2ea6bbc97fa1e58ac50e56c536e26ad11d03b`) and screened 150 deterministic, evenly spaced rows (not a randomized sample). Manually annotated polygon instances were rasterized and combined per image. At the same 1024-square proxy and encoded-Lab thresholds, 3 were Q3 and 147 Q4; median width 2.26 px and contrast 5.52. This is a promising *non-plant fine/low-contrast* extension, but does little to fill the fine/high gap in this sample. One polygon overlay was inspected; comprehensively verify masks, annotation consistency, and specimen independence before use. The mirror's license is labelled only `cc`; check the precise license and permission to use with a third-party API. `python scripts/11_screen_microfibres.py` reproduces the 150-row sample; `--sample 1287` screens all rows. See `output/analysis/microfibres_screening.csv`.

**CHASE_DB1 retinal vessels** ([mirror](https://huggingface.co/datasets/MedOtter/CHASE_DB1), revision `c8051462ef60e5c5ac081415493a7782826f19b5`): downloaded and screened 28 images (14 subjects) with the first observer's mask. All 28 were Q4 under the proxy; median width 4.10 px and contrast 5.54. This provides a separate biological transfer task but not fine/high contrast. Preserve subject grouping and verify mirror/original license and consent terms for reuse. The second observer masks were downloaded but not evaluated. Train parquet SHA-256 `8e4140e5fc789d19d6a133dd593bb3a2a424913917fda6c27ddc059d2861f998`; test SHA-256 `ee29365d770676f9a05beab35546cea06f1ddcb25f023143a2d9328797440e6e`. Reproduce with `python scripts/12_screen_chase.py`; results `output/analysis/chase_screening.csv`.

Other fibre leads, not downloaded or screened: [carbon-fibre composite microscopy](https://research.utwente.nl/en/datasets/annotated-images-of-microscopy-images-from-carbon-fibre-composite-2/) includes masks but images are cross-sections and annotations use fitted circles; [SynthMT](https://huggingface.co/datasets/HTW-KI-Werkstatt/SynthMT) has thin microtubule instance masks but synthetic images, useful for controlled experiments rather than a real-image test. [Chicory root](https://huggingface.co/datasets/Project-AgML/chicory_root_segmentation) and [alpine grassland root](https://huggingface.co/datasets/Project-AgML/alpine_grassland_root_segmentation) are additional plant candidates with masks, not yet downloaded or screened. As with all candidates, quadrant membership requires measurement.

### Provenance update

PlantRootSeg and PRMI share eight authors and a research group; a check of all 36,667 PRMI peanut image filenames found no matching acquisition timestamps for the 176 PlantRootSeg peanut images. This does not establish specimen or site independence. See `plantrootseg-prmi-provenance.md` for methods and limitations; treat this source as related, not independent validation.

**Cotton-fibre lead:** [RifeLab cotton-lumen](https://github.com/RifeLab/cotton-lumen) provides microscopy images and annotations for cotton fibre cross-sections. Its `datasets/dataset_cotton/mask/cotton.json` contains 501 records, of which 100 contain polygon regions; one corresponding crop was downloaded and visually inspected. These are cropped fibre cross-sections rather than longitudinal fibres, so useful as a new plant-tissue instance task but not a direct long-fibre analogue. The 100 regions have not been screened for width or contrast; check the dataset's license and source-level grouping before use. The [associated paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10609321/) describes a measurement network trained using annotated fibre cross-sections.

## RootNav 2.0 initial check

Attempted OPIA's advertised Arabidopsis archive `https://download.cncb.ac.cn/OPIA/RootNav2_Arabidopsis.zip`; the connection reset before download. As an accessible fallback, downloaded the five rapeseed test images and RSML traces from the authors' [RootNav 2.0 repository](https://github.com/robail-yasrab/RootNav-2.0/tree/fc65b26805161323b875dcfe10799d88bf459ca1/training/OSR_Root_dataset/test). These are 1916 × 2500 JPEG images with traced root paths; one trace overlay was spot-checked. Their relationship to the full original RootNav study and independence from other RootNav samples should be respected.

The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6839032/) says its segmentation labels were made by rendering RSML root paths at a fixed 8 input pixels, rather than tracing actual root boundaries. We rendered each available RSML `polyline` at width 8 using OpenCV; this is a simple proxy, not necessarily a bit-identical reproduction of the authors' pipeline. At a hypothetical 1024-square output, encoded Lab contrast from the rendered trace against a 21-pixel surrounding ring is 32.51–47.92, with 2 of 5 at or above the exploratory threshold 38. This is only a proxy: the rendered line may include background or miss actual root pixels, and traces may deviate from root shapes. Our calculated 2.32–2.46 pixel distance-transform widths are **widths of rendered labels**, not measured root widths. Do not assign these images to width quadrants or claim they fill the fine/high gap on that basis. No segmentation model was run.

For reproducibility, download the five `C_osr_0129`, `0132`, `0134`, `0136`, and `0138` `.jpg` and `.rsml` pairs from the pinned repository test folder above into `data/raw/followup/rootnav2-osr-test/` and run `python scripts/13_screen_rootnav_centerlines.py`. Results are in `output/analysis/rootnav2_osr_centerline_screening.csv`. Raw downloads are ignored by Git. Check source data terms before further use.

## RhizoVision Explorer copper-wire images

The [Dhakal et al. 2021 copper-wire dataset](https://doi.org/10.5281/zenodo.4677546) is a particularly relevant controlled reference: 12 physically measured wires in six gauges, scanned individually and in combinations (28 images) at 600 dpi, with measured/calculated geometry. It has trait-level ground truth, not independent pixel-by-pixel human masks. The publication used a manually chosen threshold for software validation; any threshold-derived mask would be a reference derived from the same image and would require an independent audit, not be treated as perfect ground truth.

Using ZIP HTTP range access, downloaded the ground-truth CSV and methods plus `G_40_W2_600_dpi.tif` and `G_10_W2_600_dpi.tif` into ignored `data/raw/followup/copper_wires/`. Only these two of the 28 images were examined, and no model was run. Both are 16-bit grayscale; preserve the original and document any 8-bit model input conversion. The CSV lists measured diameters of 0.071 mm and 2.584 mm, respectively. At 600 dpi these correspond to approximately 1.68 and 61.04 native pixels. Using each complete scan's dimensions (6615 × 3683 and 7520 × 1735) and an aspect-preserving 1024-pixel longest-side proxy, those diameters project to approximately 0.26 and 8.31 output pixels. These are physical-diameter estimates, not measured segmentation widths or actual model output dimensions. Even the thick example falls below the study's exploratory 15-pixel threshold at this full-frame proxy; crops or tiles could provide paired experiments over multiple scales, with field-of-view and preprocessing effects explicitly reported. Contrast should be measured, not assumed; the source describes high-contrast scanning, but no pixel masks or contrast scores were calculated in this check.

The 28 scans reuse the same 12 wires, so neither images nor wire combinations are fully independent. Evaluate single-wire scans and group by physical wire, reserve combinations for separate overlap/mixed-diameter analysis, and compare trait errors against the measured physical values. The threshold-based reference and any 16-bit to 8-bit conversion need independent checks for the subpixel thin wires. This source can test the resolution hypothesis in a well-controlled wire setting; it is not by itself proof for biological roots or a universal cutoff.

### Threshold reference reconstruction (two scans)

The 2021 paper and the original archive's `RVE_metadata.csv` specify RhizoVision Explorer 2.0.2, broken-root mode, threshold 191, background-noise filter 8 mm², 600 dpi, no foreground-hole filter or edge smoothing, and root-pruning threshold 5 pixels. The [v2.0.2 source](https://github.com/predictivephenomics/RhizoVisionExplorer/blob/v2.0.2/RhizoVisionExplorer/main.cpp) applies `img < threshold`; pruning acts later during topology extraction rather than changing the threshold mask. The paper's software used its cvutil dependency for image loading and connected-component filtering; the precise historical implementations have not been independently verified.

`scripts/14_copper_wire_threshold.py` uses OpenCV's 8-bit grayscale load of each 16-bit TIFF, the strict `<191` comparison, and keeps 8-connected foreground components exceeding 8 mm² (at 600 dpi). It writes full-resolution binary masks under ignored `data/raw/followup/copper_wires/masks/` and a tracked-candidate CSV at `output/analysis/copper_wire_threshold_check.csv`. This is a reconstruction of thresholding and filtering, not RVE pruning, length, diameter, or the full pipeline. The original CSVs were extracted from the Zenodo archive.

| Scan | reconstructed mask area (mm²) | archived RVE network area (mm²) | physical projected area (mm²) | kept components |
|---|---:|---:|---:|---:|
| G_10_W2 | 772.009210 | 772.009209 | 787.6032 | 1 |
| G_40_W2 | 23.693501 | 23.693501 | 22.6703 | 2 |

The reconstructed areas match the archived RVE values to reported precision for both scans, a strong aggregate check but not proof that the masks are pixel-identical. The thin-wire mask is split into two retained components. Physical projected area differs from mask area, especially for the finest wire; actual physical geometry and thresholded pixel geometry should remain distinct references. The masks are useful reproducible benchmark references subject to audit, not independent manual ground truth. No model has been run. To repeat for all 28, fetch the remaining TIFFs from the Zenodo ZIP and rerun the script.
