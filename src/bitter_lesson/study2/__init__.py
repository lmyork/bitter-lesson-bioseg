"""Study 2 (round 1 of the benchmark): pre-registered pipeline.

Everything needed to go from source datasets to the confirmatory tests lives in this package:

    studies/       one adapter per study: eligible pool, image loading, image-only crop, reference
    prepare.py     crop -> pad -> resize to the 1024 canvas; lossless PNG bytes; exact inverse mapping
    prompts.py     model-agnostic prompt templates (one per task type)
    models.py      model manifest: provider, endpoint, settings, price
    providers.py   fal and OpenRouter clients, request cache, spending ledger, call log
    runner.py      job lists per experiment, interleaved scheduling, budget stop
    readout.py     output bytes -> label map at reference resolution (alpha, aspect, unpad)
    decode.py      nearest palette, instance decoder, colony connected components
    validity.py    invalid-output rule and its calibration
    scoring.py     primary, trait and secondary scores per study
    image_metrics.py  thick_p10, bhatt and the descriptive image metrics
    selector.py    balanced sequential draw, prefixes, reserves, frozen selection file
    manipulations.py  matched-context zoom arms, noise separation challenge, optional stretch
    roundtrip.py   per-model round-trip references (pipeline ceilings)
    analysis/      H1-H5' tests, sensitivity analyses, simulations, figures
    prereg.py      code manifest (SHA-256 of every pre-registered file) and the change log

Command line: ``python -m bitter_lesson.study2 --help``.
The design document is docs/study-design-v1.1.md; the registration record is prereg/.
"""

PREREG_VERSION = "1.1"
