import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { init } from '@embedpdf/pdfium';
import { shakePdfium } from '../scripts/shake-pdfium.mjs';

test('WasmShake shrinks PDFium and preserves the Python document API', async () => {
  const original = await readFile('node_modules/@embedpdf/pdfium/dist/pdfium.wasm');
  const bytes = await shakePdfium(original);
  assert.ok(bytes.length < original.length);
  const pdf = await init({ wasmBinary: bytes });
  pdf.PDFiumExt_Init();
  const doc = pdf.FPDF_CreateNewDocument();
  assert.ok(doc);
  try {
    const page = pdf.FPDFPage_New(doc, 0, 612, 792);
    assert.ok(page);
    pdf.FPDF_ClosePage(page);
    assert.equal(pdf.FPDF_GetPageCount(doc), 1);
  } finally {
    pdf.FPDF_CloseDocument(doc);
  }
});
