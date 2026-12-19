"""Browser entry point for the asynchronous WASM pipeline."""
import json
from dataclasses import asdict
from indra_ocr import model_dir
from web_document import WebConverter
from web_pipeline import WebOCR

_converter = None


def configure(options):
    global _converter
    config = json.loads(options)
    # Accepted by older browser callers; upstream 1.1+ uses model reading order.
    config.pop("pdf_order", None)
    math = config.pop("math", False)
    ocr = WebOCR(
        model_dir("/models", variant=config.pop("variant"), math=math),
        threads=1,
        furniture=config.pop("furniture", False),
        math=math,
        words=config.pop("words", False),
    )
    _converter = WebConverter(ocr, **config)


async def convert(path, options):
    if _converter is None:
        raise RuntimeError("Indra is not initialized")
    opts = json.loads(options)
    if isinstance(opts.get("rotation"), dict):
        opts["rotation"] = {int(k): v for k, v in opts["rotation"].items()}
    return json.dumps(
        [
            {"page": i, **asdict(page), "text": page.text}
            async for i, page in _converter.convert(path, **opts)
        ],
        ensure_ascii=False,
        allow_nan=False,
    )


async def run_tests():
    import pytest
    # Emscripten has no subprocesses, so skip upstream's subprocess-only test.
    code = pytest.main([
        "/upstream/tests",
        "/browser-tests",
        "-k",
        "not test_first_read_equals_later_reads",
        "-ra",
        "--tb=short",
        "-p",
        "no:cacheprovider",
    ])
    if not code:
        from browser_inference import check_narrow_crops
        await check_narrow_crops(_converter.ocr)
    return code
