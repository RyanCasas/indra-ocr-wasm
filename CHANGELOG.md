# Changelog

Versions track `@ryancasas/indra-ocr-wasm`, independently of Indra OCR. Dates use UTC.

## [1.2.0] - 2026-12-19

### Added

- Select Indra Tiny with `createIndra({ variant: 'tiny' })` for printed Latin
  text, orientation, reading order and tables. Tiny uses six Apache-2.0 ONNX
  models and rejects `math: true`.
- Prepare both model sets with `indra-ocr-assets` or select one with
  `--variant tiny` or `--variant default`. Each has a separate pinned manifest.
- Compare Tiny against native OCR, word boxes, rotated scans and table output.

### Changed

- Upgrade vendored Indra OCR to v1.3.1 (`ac15e115c730c2a0f01d40d129f6bb045705e944`).
  The default model set stays at v1.2.0 and math remains opt-in.

## [1.1.0] - 2026-12-10

### Added

- Expose optional `words` on `IndraOptions` (`Line.words`) and `rotation` on
  `ConvertOptions` in the TypeScript API and browser worker.
- Forward ONNX input tensor shapes (`inputMetadata`) and `metadata_props`
  (`get_modelmeta().custom_metadata_map`) from the inference worker to Python.
- Expose PDFium form-object and font/loose-charbox helpers (`FPDF_PAGEOBJ_FORM`,
  `FS_RECTF`, `FPDFText_GetFontInfo`, `FPDFText_GetLooseCharBox`) in the browser
  PDFium adapter.

### Changed

- Upgrade unmodified vendored Indra source and tests to `v1.2.0`
  (`0bd59f72b31e2e4dbeded4b59fac80cc7eca3250`) and SHA-256-pinned `v1.2.0`
  Hugging Face models (`a04fa100e778192aa54d040a983983c6d3ee4ce5`). Regenerate
  runtime and model assets together when upgrading.
- Adapt asynchronous browser inference for Indra 1.2.0: split-KV math decoding
  (`math_dec_step_kv.onnx`), learned math read/accept gates and inline span
  taggers, learned table structure models (`tsr_rel.onnx`, `tsr_split.onnx`,
  `tsr_refine.onnx`) and false-table verifier, handwriting routing (`hw.onnx`,
  `rec_hw.onnx`), line thumbnails for reading order, tiled detection, rotated
  line gate (`rotcls.onnx`), symbol-digit repair, and forced-alignment text-layer
  verification.
- Keep `math: false` by default in the browser API to avoid downloading math
  weights unless enabled.
- Update `licenses/INDRA-MODEL-LICENSE` and `THIRD_PARTY_NOTICES.md` for the
  v1.2.0 model license terms ($5M free commercial use threshold).
- Refresh native parity references (`tests/fixtures/golden.json` and
  `tests/fixtures/pdfium.json`) and run 251 upstream and browser tests in WASM
  with 0 parity differences across all suites.

### Fixed

- Patch `table_rel._mean_logit` on 32-bit WebAssembly (`wasm32`) to use
  `np.intp` indices for `np.add.reduceat`.
- Preserve `xscale` session mappings in `scripts/fixtures.py` when tracing
  native group recognizers.

## [1.0.3] - 2026-11-14

### Changed

- Sync unmodified Indra source and tests to `ca81e18f7403435a3545c8c8ae9c4a1cecdd32a4`
  (1.1.2 plus unreleased fixes), with the revision and SHA-256 manifest updated
  together. The pinned models are unchanged.
- Update Pyodide to 314.0.8, Playwright to 1.65.1, native ONNX Runtime to 1.32.0,
  pypdfium2 to 5.15.2, pikepdf to 10.18.1, and compatible npm transitive dependencies.
- Match upstream's optional ONNX run-options argument in the asynchronous
  pipeline, math reader, and browser bridge. CUDA arena configuration remains
  native-only; browser backend selection is unchanged.

### Fixed

- Pad narrow line batches to at least 32 columns so isolated letters do not
  fail script classification. Exercise narrow crops using real browser inference
  alongside all 80 upstream tests and the existing native parity references.
- Include upstream fixes for partial model caches, UTF-8 model metadata on
  Windows, and CUDA memory arena release after inference.

## [1.0.0] - 2026-10-20

### Breaking changes

- `pdfOrder` remains accepted but is ignored: reading order now follows
  upstream's layout-based ordering instead of preserving PDF content order.
- The TypeScript `Page` interface now requires the `vertical` flag.
- Regenerate runtime and model assets and copy the new browser modules together
  when upgrading. Older model manifests are incompatible with this pipeline.

### Changed

- Add `backend: 'webgpu'` for all models, including math, with errors on adapter
  or model failure. Automatic mode retains CPU math and per-model WASM recovery;
  individual unsupported GPU operators can use WASM.
- Benchmark Indra 1.1.2 with WASM, automatic WebGPU, explicit WebGPU math, and
  automatic CPU fallback.
- Update the unmodified vendored Indra source and tests from 0.3.2 to 1.1.2,
  with SHA-256-pinned `v1.1.0` models and language models.
- Adapt asynchronous inference for multilingual script routing, language-model
  decoding, dark scans, larger tilts, vertical writing, picture regions, and
  right-to-left layout.
- Apply upstream fixes for rotated PDF text, visual-order right-to-left layers,
  and legacy-font layers whose codes disagree with the page's script.
- Refresh native parity references and exercise all 74 upstream tests in WASM,
  with additional Arabic, Hindi, dark-background, and tilted-image fixtures.
  The model download is now about 76 MB without math, or 96 MB with math.

### Fixed

- Keep PDF documents alive while a page is still referenced by the PDFium adapter.
- Transfer only requested ONNX outputs and expose output metadata for language
  model initialization. Verify metadata and language-model checksums at runtime.

## [0.3.0] - 2026-10-16

### Added

- Automatic WebGPU inference with per-model WASM fallback during initialization
  and execution, plus `backend: 'wasm'` to force CPU inference.
- Backend selection and recovery messages through `onProgress`.
- Math classification, encoding, and decoding always use CPU/WASM while the
  remaining OCR models can use WebGPU.
- A reproducible browser benchmark comparing WASM, WebGPU, and automatic CPU
  fallback, with startup costs, conversion timings, and native-output checks.
- Measured performance comparisons and reproduction instructions in the README.

### Fixed

- Detect an actual WebGPU adapter instead of treating the presence of the API as
  proof that acceleration is available.

## [0.2.1] - 2026-10-16

### Added

- Stable-release changelog, included in npm and linked from the README.

### Changed

- README installation, upgrades, browser example, CI results, and release rules.

### Fixed

- Release preparation accepts a package version already updated in the
  repository, keeping `package.json` and `package-lock.json` at 0.2.1.

## [0.2.0] - 2026-10-16

### Added

- Automatic npm publishing after Chromium, Firefox, WebKit, and native CI checks
  pass on `main`, with Conventional Commit messages determining SemVer bumps.
- npm trusted publishing with provenance, GitHub releases, and version tags.
- Tests for inference failures, timeouts, late responses, worker disposal,
  transferable tensor data, and release version decisions.
- Browser checks that verify conversion and native-output parity without
  cross-origin isolation or a controlling service worker.

### Changed

- Adapted the browser OCR, document, math, and ONNX inference paths to use
  asynchronous calls while retaining the pinned upstream algorithms and helpers.
- Replaced the shared-memory inference bridge with ordinary worker messages and
  transferable output buffers. ONNX inference continues to use one WASM thread.
- `responseBytes` now limits the total tensor bytes in an inference response
  instead of allocating a fixed shared response buffer.

### Removed

- The requirement for `SharedArrayBuffer`, cross-origin isolation, and COOP/COEP
  hosting headers. A service worker is not needed as a hosting workaround.

## [0.1.0] - 2026-10-16

### Added

- Initial stable npm package with a TypeScript API for converting PDFs and
  images entirely in browser WebAssembly workers.
- OCR and PDF text-layer extraction, reading order, layout blocks, Markdown,
  Chinese recognition, and optional LaTeX recognition.
- Pyodide, NumPy, OpenCV, PDFium, and ONNX Runtime Web adapters for Indra OCR 0.3.2.
- The `indra-ocr-assets` command to prepare self-hosted runtime files and pinned,
  checksum-verified model weights.
- An interactive conversion and test page, upstream tests running in WASM, and
  native-output parity fixtures covering 20 cases / 29 pages.
- Dependency, upstream, model, and fixture license notices.

### Requirements

- The synchronous shared-memory inference bridge requires cross-origin isolation
  and COOP/COEP headers. Version 0.2.0 removes this requirement.

[1.0.0]: https://github.com/RyanCasas/indra-ocr-wasm/releases/tag/v1.0.0
[0.3.0]: https://github.com/RyanCasas/indra-ocr-wasm/releases/tag/v0.3.0
[0.2.1]: https://github.com/RyanCasas/indra-ocr-wasm/releases/tag/v0.2.1
[0.2.0]: https://github.com/RyanCasas/indra-ocr-wasm/releases/tag/v0.2.0
[0.1.0]: https://github.com/RyanCasas/indra-ocr-wasm/tree/536123cd749d54d47bb043603c0b9cc22bc421cb
