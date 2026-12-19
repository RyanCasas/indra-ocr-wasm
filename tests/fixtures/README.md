# Test fixture provenance

`scripts/fixtures.py` creates the synthetic PDF, PNG, and TIFF inputs. Preserve
their multilingual text. They contain no customer data. `locked.pdf` uses public
test passwords: `pw` (user) and `owner` (owner).

| Files | Provenance and license |
| --- | --- |
| PDF, PNG, TIFF | Copyright 2026 Ryan Casas, Apache-2.0; embedded fonts retain the [DejaVu license](../../licenses/DEJAVU-LICENSE). |
| `golden.json` | Model-generated OCR references under the [Modified OpenRAIL-M license](../../licenses/INDRA-MODEL-LICENSE), including its use and redistribution conditions. |
| `golden-tiny.json` | Native Indra Tiny outputs for printed text, rotation and a table using the [Apache-2.0 weights](https://huggingface.co/datalab-to/indra-tiny). |
| `pdfium.json` | Text and character geometry extracted by PDFium without model inference; Apache-2.0. |

The JSON files record upstream revisions, native dependency versions, and model
execution coverage where applicable. See [third-party notices](../../THIRD_PARTY_NOTICES.md)
for model attribution and pins, and [Contributing](../../CONTRIBUTING.md#validation)
for regeneration instructions.

To reproduce the v1.3.1 OCR references, use the versions recorded in the JSON
files. In a separate fixture environment, override the native test requirements
with `numpy==2.2.5`, `opencv-python-headless==4.11.0.86` and
`onnxruntime==1.31.0` before running `scripts/fixtures.py --golden-only`.
The newer native test dependencies can change confidence scores for skewed scans.
