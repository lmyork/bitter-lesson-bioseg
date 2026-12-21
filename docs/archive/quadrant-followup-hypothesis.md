# Resolution and contrast: follow-up hypothesis

Status: proposed, not tested. Recorded 2026-12-16.

## Hypothesis

For a fixed segmentation task and comparable images, larger target features on the model's output grid and greater local foreground–background contrast are associated with better zero-shot segmentation. A 15-pixel feature width and a local contrast value of 38 are exploratory stratification thresholds from the original analysis, not established physical limits or validated decision boundaries. The associations may differ by task, dataset, model, and annotation schema; contrast or resolution may interact.

The original 68-image analysis combines different domains and primary metrics, and the quadrants are unbalanced. Its correlations and p-values cannot isolate these factors or establish causality. In particular, only six images are fine/high-contrast, from root anatomy (4) and PRMI soil roots (2). The proposed follow-up must test within-task relationships and assess generalization on independent data.

## Candidate complementary datasets

Quadrant placement is tentative: run the existing geometry and local contrast calculations on image/mask pairs at the actual output scale before assigning strata. Verify access, license, mask completeness, overlap, and applicable splits before use.

1. **HALVS hierarchical leaf veins** — transmission-scanned soybean, sweet cherry and London planetree leaves with annotated vein orders; a strong candidate for high-contrast fine veins and a complement to the current low-contrast Populus examples. The repository states the complete dataset requires a signed user agreement and approval. Confirm which images have complete tertiary labels. https://github.com/WeizhenLiuBioinform/HALVS-Hierarchical-Vein-Segment
2. **DeepRootLab root segmentation** — 438 RGB images with pixel-level root masks and existing splits, a second root-image source for varying width and background. Confirm independence from PRMI and actual contrast/width distributions. https://huggingface.co/datasets/Project-AgML/DeepRootLab_root_segmentation
3. **RootNav 2.0 wheat seedlings** — 3,526 images and RootNav/RSML annotations; a controlled root-imaging complement to soil. Check whether the available annotations support valid pixel masks rather than only centerlines, and document any conversion or exclusion. https://ngdc.cncb.ac.cn/opia/dataset/datasets?dataId=20
4. **PlantSeg confocal microscopy benchmarks** — raw images and ground-truth cell labels for plant tissues including Arabidopsis ovules. Potential high-contrast microscopy complement; assess representative 2D slices and 3D-to-2D annotation validity. This is the cell-segmentation project, not the disease dataset also named PlantSeg. https://github.com/SNZLab/PlantSeg
5. **LVD2021 leaf veins** — high-resolution images and pixel-level annotations across leaf types, potentially useful for independent replication; access is by request. Verify label coverage and terms. https://uw-madison-datascience.github.io/ML-X-Nexus/Toolbox/Data/LVD2021_Leaf-Vein-Dataset.html
6. **Optional non-plant transfer: CHASE_DB1 retinal vessels** — annotated vessel images with multiple graders can test whether results transfer to other thin structures; this is external validation, not plant evidence. Account for both eyes from the same subject. https://researchdata.kingston.ac.uk/96/

## Proposed test

- Screen a representative, independent set of source images and masks before model inference. Report per-domain width and contrast distributions and populate all four quadrants, prioritizing fine/high-contrast examples and samples near the 15-pixel threshold. Reserve independent images or specimens for confirmation; avoid selecting by observed model performance.
- Where feasible, use matched versions of the same image: vary output feature scale through pre-specified crops or tiling and manipulate contrast independently. Keep ground truth aligned; document interpolation, field-of-view changes, preprocessing, model output dimensions, and costs. Controlled manipulations test interventions; naturally varying external images test generalization.
- Predefine prompts, decoding, primary task-specific metrics, exclusions, and a statistical plan. Analyze continuous width and contrast with dataset/task effects and an interaction; use specimen-level grouping or cluster-aware uncertainty. Keep different task metrics separate or explicitly justify any pooled outcome. Quantify uncertainty and multiplicity, and repeat a subset of calls to estimate generation variability.
- Treat 15 px and 38 as exploratory, report performance across continuous ranges and evaluate any learned threshold on held-out data. Compare with the original results only after verifying labels, splits, and preprocessing. Record null or contradictory results as well as improvements.

No candidate has yet been downloaded, screened, placed in a quadrant, or evaluated as part of this follow-up.

## Additional candidates identified 2026-12-16

These are research leads, not measured quadrant assignments; validate actual pairs, independence, licenses and geometry before selection.

- **Macerated aspen wood fibres and vessels:** real light-microscopy images of elongated, sometimes overlapping plant fibres. The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11325806/) describes an instance-segmentation dataset and raw imagery on Zenodo. This is a closer longitudinal plant-fibre analogue than cotton cross-sections; verify that the shared release contains usable instance annotations as well as raw imagery and whether partial labelling makes semantic masks valid.
- **MicReal_FluoMT:** [real fluorescence microtubule dataset](https://doi.org/10.5281/zenodo.15852660), with paired images and masks listed in the Zenodo API. Very thin biological filaments for an external, non-plant test. Confirm how multi-channel TIFFs are converted and labels are defined before applying the existing RGB proxy. The related [MicSim_FluoMT](https://doi.org/10.5281/zenodo.14696279) provides synthetic easy/hard examples for controlled checks, not as independent natural-image confirmation.
- **HALVS** remains the best targeted leaf-vein lead: transmission scans are described as high contrast, and annotations cover vein orders. Complete data require a user agreement and approval. https://github.com/WeizhenLiuBioinform/HALVS-Hierarchical-Vein-Segment
- **RootNav2A:** Arabidopsis NIR root imagery listed as 277 images with segmentation labels, potentially a complementary controlled root task. Verify actual mask availability and annotation quality. https://ngdc.cncb.ac.cn/opia/dataset/datasets?dataId=21
- **DeepCrack:** annotated cracks could supply a thin, non-biological transfer task; take care to group crops by original source image or structure. https://github.com/yhlleo/DeepCrack
- **TCPVD2025:** annotated apple and poplar plantlet leaf veins; described as fine and low contrast, potentially useful for within-vein comparisons, but the [paper](https://www.mdpi.com/2079-9292/15/7/1531) says data are available by request as part of an ongoing study.
