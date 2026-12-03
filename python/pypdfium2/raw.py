"""Adapt pointer-output calls; forward scalar C calls directly."""
import ctypes
from pyodide.ffi import to_js
from indra_bridge import pdfium

FPDF_PAGEOBJ_TEXT = 1
FPDF_PAGEOBJ_FORM = 5
FPDF_TEXTRENDERMODE_INVISIBLE = 3


class FS_RECTF(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_float),
        ("top", ctypes.c_float),
        ("right", ctypes.c_float),
        ("bottom", ctypes.c_float),
    ]


def FPDF_PageToDevice(page, x0, y0, width, height, rotate, x, y, dx, dy):
    if x0 or y0 or rotate:
        raise NotImplementedError("Only the device transform used by Indra is supported")
    dx.value, dy.value = pdfium.device(page, width, height, x, y).to_py()
    return 1


def FPDFText_GetCharBox(tp, index, pl, pr, pb, pt):
    values = pdfium.charbox(tp, index).to_py()
    if not values:
        return 0
    for ptr, value in zip((pl, pr, pb, pt), values):
        ptr._obj.value = value
    return 1


def FPDFText_GetFontInfo(tp, index, buf, buflen, flags):
    length, data, fl = pdfium.fontInfo(tp, index, buflen).to_py()
    if buf is not None and buflen:
        raw = bytes(data)
        buf[:len(raw)] = raw
        if len(raw) < buflen:
            buf[len(raw)] = b"\x00"
    if flags is not None:
        flags._obj.value = fl
    return length


def FPDFText_GetLooseCharBox(tp, index, rect):
    values = pdfium.looseCharbox(tp, index).to_py()
    if not values:
        return 0
    target = rect._obj
    target.left, target.top, target.right, target.bottom = values
    return 1


def FPDFPageObj_NewTextObj(doc, font, size):
    return pdfium.call("FPDFPageObj_NewTextObj", to_js([doc, font.decode(), size.value]))


def FPDFText_SetText(obj, text):
    import numpy as np

    return pdfium.setText(obj, to_js(np.ctypeslib.as_array(text)))


def __getattr__(name):
    if name.startswith("FPDF"):
        return lambda *args: pdfium.call(name, to_js(args))
    raise AttributeError(name)
