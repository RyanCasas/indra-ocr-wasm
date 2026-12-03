"""Asynchronous browser adaptation of Indra document.

Algorithms follow the pinned upstream; inference calls yield to the browser
event loop. Synchronous helpers are inherited from the unmodified vendor copy.
"""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
from indra_ocr.agree import snippet
from indra_ocr.pipeline import InputError, Page, is_pdf, read_images
from indra_ocr.textlayer import (
    BROKEN_FONT_MAP,
    page_turn,
    read_text_layer,
    vertical_layout,
)
from indra_ocr.document import (
    Converter,
    CHECK_DPI,
    CHECK_LINES,
    CHECK_CHARS,
    EASY_GAP,
    SYMBOL_MARGIN,
    NOT_THE_PAGE,
    layer_matches,
    symbol_words,
    symbol_candidates,
    readable,
    _covered,
    _page_rotations,
    _render,
    _line_chars,
    assign_runs,
)


class WebConverter(Converter):
    async def pdf_page(
        self,
        pdf_path: str,
        doc,
        index: int,
        password: str | None = None,
        rotation: int | None = None,
    ) -> Page:
        page = doc[index]
        if self.mode == "ocr":
            return await self._pdf_page(page, None, 0.0, rotation)
        import pypdfium2 as pdfium

        t0 = time.perf_counter()
        check = _render(page, CHECK_DPI / 72.0)
        fresh = pdfium.PdfDocument(pdf_path, password=password)
        try:
            return await self._pdf_page(fresh[index], check, t0, rotation)
        finally:
            fresh.close()

    async def _pdf_page(
        self, page, check: np.ndarray | None, t0: float, rotation: int | None
    ) -> Page:
        t: dict = {}
        note = "mode=ocr"
        if check is not None:
            s = CHECK_DPI / 72.0
            tl = read_text_layer(page, check, s)
            k = page_turn(tl.stats)
            rot = page.get_rotation()
            if k and (rot + 90 * k) % 360 == 0:
                page.set_rotation(0)
                upright = _render(page, s)
                tl = read_text_layer(page, upright, s)
                if tl.lines and (tl.trusted or self.mode == "text"):
                    tl.stats["turn"] = k
                    t["text_ms"] = 1000 * (time.perf_counter() - t0)
                    out = await self._text_page(page, tl, t, check=self.mode == "auto")
                    if out is not None:
                        return out
                page.set_rotation(rot)
                tl = read_text_layer(
                    page, np.ascontiguousarray(np.rot90(check, -k)), s, k
                )
            elif k:
                tl = read_text_layer(
                    page, np.ascontiguousarray(np.rot90(check, -k)), s, k
                )
            elif vertical_layout(tl.stats):
                tl = read_text_layer(
                    page, np.ascontiguousarray(np.rot90(check, 1)), s, 0, 3
                )
                tl.stats["vertical"] = True
            t["text_ms"] = 1000 * (time.perf_counter() - t0)
            unreadable = tl.reason != BROKEN_FONT_MAP and not readable(
                self.ocr, tl.lines
            )
            note = tl.reason
            if tl.lines and (tl.trusted or self.mode == "text" or unreadable):
                out = await self._text_page(
                    page,
                    tl,
                    t,
                    check=self.mode == "auto" and tl.trusted and not unreadable,
                )
                if out is not None:
                    return out
                note = NOT_THE_PAGE
            st = tl.stats
            turn = not (
                tl.reason == BROKEN_FONT_MAP and st["rotated"] < 0.5 * st["chars"]
            )
        else:
            turn = True
        t0 = time.perf_counter()
        gray = _render(page, self.page_scale(page))
        t["render_ms"] = 1000 * (time.perf_counter() - t0)
        out = await self.ocr(gray, turn, rotation)
        out.timings = {**t, **out.timings}
        out.timings["total_ms"] = sum(
            v for k, v in out.timings.items() if k != "total_ms"
        )
        out.note = f"{note}; {out.note}"
        return out

    async def _text_page(self, page, tl, t: dict, check: bool = False) -> Page | None:
        k = self.page_scale(page)
        turn = tl.stats.get("turn", 0)
        frame = tl.stats.get("frame", turn)
        vertical = bool(tl.stats.get("vertical"))
        t0 = time.perf_counter()
        gray = _render(page, k)
        if frame:
            gray = np.ascontiguousarray(np.rot90(gray, -frame))
        t["render_ms"] = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        boxes = await self.ocr.detect(gray)
        t["det_ms"] = 1000 * (time.perf_counter() - t0)
        toks, lost = assign_runs(tl.lines, boxes[:, :4], k)
        rejected = getattr(tl, "rejected", [])
        repair = set()
        if rejected:
            bad, _ = assign_runs(rejected, boxes[:, :4], k)
            repair = {i for i, tk in enumerate(bad) if tk}
            if repair and (not self.image_ocr or not readable(self.ocr, tl.lines)):
                return None
        sym = getattr(tl, "symbol_boxes", None)
        if sym is not None and len(sym) and self.image_ocr and not vertical:
            t0 = time.perf_counter()
            fixed = await self._fix_symbol_digits(gray, boxes, toks, sym * k, repair)
            t["symbol_ms"] = 1000 * (time.perf_counter() - t0)
            tl.stats["symbol_fixed"] = fixed
        rec: list = [None] * len(boxes)
        empty = []
        for i, tk in enumerate(toks):
            text = self.ocr._decode(tk) if tk and i not in repair else ""
            if text:
                rec[i] = (text, 1.0, tk)
            else:
                empty.append(i)
        if check and not vertical:
            t0 = time.perf_counter()
            full = [
                i
                for i, r in enumerate(rec)
                if r and sum(c.isalpha() for c in r[0]) >= 4
            ]
            pick = full[:: max(1, len(full) // CHECK_LINES)][:CHECK_LINES]
            if pick:
                first = [len(pick) // 2]
                reads = await self._layer_gaps(
                    gray, boxes, toks, [pick[j] for j in first]
                )
                if tl.stats.get("bad_runs") or any(
                    r[0] is not None and r[0] > EASY_GAP for r in reads
                ):
                    rest = [i for j, i in enumerate(pick) if j not in first]
                    reads += await self._layer_gaps(gray, boxes, toks, rest)
                    t["check_ms"] = 1000 * (time.perf_counter() - t0)
                    if not layer_matches(reads):
                        return None
                else:
                    t["check_ms"] = 1000 * (time.perf_counter() - t0)
        source = "text"
        side = [r for r in tl.rotated if r.text.strip()]
        side_boxes = np.array([[v * k for v in r.bbox] for r in side], np.float32)
        if len(side) and empty:
            empty = [
                i
                for i in empty
                if i in repair or not _covered(boxes[i, :4], side_boxes)
            ]
        if empty and self.image_ocr and readable(self.ocr, tl.lines):
            t0 = time.perf_counter()
            for i, r in zip(
                empty, await self.ocr.recognize(gray, boxes[empty], vertical=vertical)
            ):
                if r[0].strip():
                    rec[i] = r
                    source = "hybrid"
            t["rec_ms"] = 1000 * (time.perf_counter() - t0)
        if getattr(self.ocr, "math", None) is not None:
            t0 = time.perf_counter()
            self._page_source = source
            await self._read_math(gray, boxes, rec, tl.lines, k)
            t["math_ms"] = 1000 * (time.perf_counter() - t0)
        keep = [i for i, r in enumerate(rec) if r is not None]
        kept_boxes = boxes[keep].reshape(-1, boxes.shape[1])
        kept_rec = [rec[i] for i in keep]
        if len(side):
            extra = np.zeros((len(side), boxes.shape[1]), np.float32)
            extra[:, :4] = side_boxes
            if boxes.shape[1] > 4:
                extra[:, 4] = 1.0
            kept_boxes = np.concatenate([kept_boxes, extra])
            for r, b in zip(side, side_boxes):
                cx = float(b[0] + b[2]) / 2
                kept_rec.append((r.text, 1.0, [(c, cx, r.seq) for c in r.text]))
        out = await self.ocr.assemble(
            (gray.shape[1], gray.shape[0]),
            kept_boxes,
            kept_rec,
            t,
            vertical=vertical,
            gray=gray,
            from_layer=True,
        )
        out.source = source
        out.rotation = 90 * turn
        if vertical:
            W = gray.shape[0]

            def back(b):
                return [W - b[3], b[0], W - b[1], b[2]]

            for ln in out.lines:
                ln.box = back(ln.box)
                for w in ln.words or ():
                    w.box = back(w.box)
            for b in out.blocks:
                b["bbox"] = back(b["bbox"])
            out.vertical = True
        out.note += f"; {lost} chars outside detected lines" if lost else ""
        return out

    async def _fix_symbol_digits(
        self, gray, boxes, toks: list, sym: np.ndarray, skip=()
    ) -> int:
        lines = {}
        for i, tk in enumerate(toks):
            if tk and i not in skip:
                hits = [
                    p for _, _, hs in symbol_words(tk, boxes[i, :4], sym) for p in hs
                ]
                if hits:
                    lines[i] = hits
        if not lines:
            return 0
        idx = sorted(lines)
        rbox = boxes[:, :4].astype(np.float32).copy()
        for i in idx:
            b = rbox[i]
            y0, y1 = float(b[1]), float(b[3])
            over = np.minimum(sym[:, 3], y1) - np.maximum(sym[:, 1], y0)
            near = sym[over > 0.5 * np.minimum(sym[:, 3] - sym[:, 1], y1 - y0)]
            xs = np.array([toks[i][p][1] for p in lines[i]], np.float32)
            near = near[
                ((near[:, None, 0] - 1 <= xs) & (xs <= near[:, None, 2] + 1)).any(1)
            ]
            if len(near):
                pad = 0.3 * (y1 - y0)
                b[0] = min(b[0], float(near[:, 0].min()) - pad)
                b[2] = max(b[2], float(near[:, 2].max()) + pad)
        rbox[:, [0, 2]] = np.clip(rbox[:, [0, 2]], 0, gray.shape[1] - 1)
        reads = await self.ocr.recognize(gray, rbox[idx])
        cand_boxes, cand_toks, owners = [], [], []
        for i, (text, _, _) in zip(idx, reads):
            layer = "".join(t[0] if isinstance(t[0], str) else " " for t in toks[i])
            for p, c in symbol_candidates(layer, text, lines[i]).items():
                alt = list(toks[i])
                alt[p] = (c, *alt[p][1:])
                cand_boxes += [rbox[i], rbox[i]]
                cand_toks += [toks[i], alt]
                owners.append((i, p, c, len(layer.replace(" ", ""))))
        if not owners:
            return 0
        gaps = await self.ocr.layer_gaps(
            gray, np.array(cand_boxes, np.float32), cand_toks
        )
        n = 0
        for k, (i, p, c, length) in enumerate(owners):
            g_layer, g_alt = gaps[2 * k][0], gaps[2 * k + 1][0]
            if g_layer is None or g_alt is None:
                continue
            if (g_layer - g_alt) * max(length, 1) >= SYMBOL_MARGIN:
                toks[i][p] = (c, *toks[i][p][1:])
                n += 1
        return n

    async def _layer_gaps(
        self, gray, boxes, toks: list, lines: list[int]
    ) -> list:
        if not lines:
            return []
        cut = [snippet(toks[i], CHECK_CHARS) for i in lines]
        sb = boxes[lines, :4].copy()
        for b, (_, x) in zip(sb, cut):
            if x is not None:
                b[2] = min(b[2], x)
        return await self.ocr.layer_gaps(gray, sb, [c[0] for c in cut])

    async def _read_math(
        self, gray, boxes, rec: list, runs=None, k: float = 1.0
    ) -> None:
        from indra_ocr.line_mask import crop_lines
        from indra_ocr.math import latin_line

        idx = [
            i
            for i, r in enumerate(rec)
            if r is not None
            and r[2]
            and isinstance(r[2][0][0], str)
            and len(r[2][0]) > 2
            and latin_line(r[0])
        ]
        if not idx:
            return
        crops = crop_lines(gray, boxes[idx, :4], self.ocr.height, None)
        flags = await self.ocr.math.flags(crops)
        math = [i for i, f in zip(idx, flags) if f]
        if math and self.ocr.math.gate_head is not None:
            probs = [p for p, f in zip(self.ocr.math.last_probs, flags) if f]
            keep = self.ocr.math.gate(
                probs,
                [rec[i][0] for i in math],
                len(idx),
                getattr(self, "_page_source", "text"),
            )
            math = [i for i, k_flag in zip(math, keep) if k_flag]
        drafts = [rec[i][0] for i in math]
        read = (
            await self.ocr.math.read(gray, boxes[math], drafts=drafts) if math else []
        )
        done = set()
        for i, (text, conf), draft in zip(math, read, drafts):
            merged = self.ocr.math.accept(text, conf, draft, 1.0)
            if merged is not None:
                self.ocr.math.accepted[merged] = (rec[i], text, conf, draft, 1.0)
                first = min(tk[2] for tk in rec[i][2])
                xc = float(boxes[i, 0] + boxes[i, 2]) / 2
                rec[i] = (merged, 1.0, [(merged, xc, first)])
                done.add(i)
        await self._read_math_spans(
            gray, boxes, rec, [i for i in idx if i not in done], runs, k
        )

    async def _read_math_spans(
        self, gray, boxes, rec: list, idx: list, runs, k: float
    ) -> None:
        tagger = getattr(self.ocr, "math_span", None)
        if tagger is None or runs is None or not idx:
            return
        from indra_ocr.math import MATH_MIN_CONF, accept_math, has_structure

        by = {(r.seq if r.seq is not None else pos): r for pos, r in enumerate(runs)}
        jobs = []
        lines = {}
        index: dict = {}
        for i in idx:
            chars = _line_chars(rec[i][2], by, k, index)
            if not chars:
                continue
            text = rec[i][0]
            pos = [p for p, c in enumerate(text) if not c.isspace()]
            if len(pos) == len(chars):
                lines[i] = (text, pos, chars)
        for i, found in zip(lines, await tagger.spans([v[2] for v in lines.values()])):
            chars = lines[i][2]
            for a, b in found:
                x0 = min(c[1] for c in chars[a:b]) - 3
                x1 = max(c[3] for c in chars[a:b]) + 3
                if a > 0:
                    x0 = max(x0, (chars[a - 1][3] + chars[a][1]) / 2)
                if b < len(chars):
                    x1 = min(x1, (chars[b - 1][3] + chars[b][1]) / 2)
                draft = "".join(c[0] for c in chars[a:b])
                jobs.append(
                    (
                        i,
                        a,
                        b,
                        [max(0.0, x0), float(boxes[i, 1]), x1, float(boxes[i, 3])],
                        draft,
                    )
                )
        if not jobs:
            return
        read = await self.ocr.math.read(
            gray,
            np.array([j[3] for j in jobs], np.float32),
            drafts=[j[4] for j in jobs],
        )
        repl: dict = {}
        for (i, a, b, _, draft), (text, conf) in zip(jobs, read):
            merged = accept_math(text, draft) if conf >= MATH_MIN_CONF else None
            if merged is not None and has_structure(merged):
                repl.setdefault(i, []).append((a, b, merged))
        for i, spans in repl.items():
            text, pos, _ = lines[i]
            for a, b, merged in sorted(spans, reverse=True):
                text = text[: pos[a]] + merged + text[pos[b - 1] + 1 :]
            first = min(tk[2] for tk in rec[i][2])
            xc = float(boxes[i, 0] + boxes[i, 2]) / 2
            rec[i] = (text, 1.0, [(text, xc, first)])

    async def convert(
        self,
        path: str | Path,
        max_pages: int = 0,
        password: str | None = None,
        rotation: int | dict[int, int] | None = None,
    ):
        if max_pages < 0:
            raise ValueError(
                f"max_pages must be 0 (all pages) or more, not {max_pages}"
            )
        rot = _page_rotations(rotation)
        path = Path(path)
        if not path.is_file():
            raise InputError(f"{path}: no such file")
        if not is_pdf(path):
            for i, gray in enumerate(read_images(path)[: max_pages or None]):
                yield (i, await self._safe(lambda: self.ocr(gray, rotation=rot(i))))
            return
        import pypdfium2 as pdfium

        try:
            doc = pdfium.PdfDocument(str(path), password=password)
        except pdfium.PdfiumError as e:
            locked = "password" in str(e).lower()
            raise InputError(
                f"{path}: password-protected PDF (pass password=, or --password)"
                if locked
                else f"{path}: cannot open the PDF ({e})"
            ) from e
        try:
            n = len(doc) if not max_pages else min(len(doc), max_pages)
            for i in range(n):
                yield (
                    i,
                    await self._safe(
                        lambda: self.pdf_page(str(path), doc, i, password, rot(i))
                    ),
                )
        finally:
            doc.close()

    @staticmethod
    async def _safe(read) -> Page:
        try:
            return await read()
        except Exception as e:
            return Page(
                [],
                {"total_ms": 0.0},
                markdown="",
                source="error",
                note=f"{type(e).__name__}: {e}",
            )
