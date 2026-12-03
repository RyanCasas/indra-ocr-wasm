"""Asynchronous browser adaptation of Indra pipeline.

Algorithms follow the pinned upstream; inference calls yield to the browser
event loop. Synchronous helpers are inherited from the unmodified vendor copy.
"""

from __future__ import annotations

import os
import time
import cv2
import numpy as np
from indra_ocr.ctc import lm_inputs, peak_prob
from indra_ocr.det_post import OUT_STRIDE, decode, page_to_input
from indra_ocr.layout_post import TABLE, page_blocks, page_markdown, split_blocks
from indra_ocr.line_mask import crop_lines, line_darkness
from indra_ocr.math import MATH_MIN_CONF, has_math, latin_line
from indra_ocr.math_span_img import page_x, splice, unspliced
from indra_ocr.order_post import (
    BLOCK_CLASSES,
    GRID_LABELS,
    decode_blocks_order,
    decode_order,
    line_features,
    order_xycut,
    xycut_blocks,
)
from indra_ocr.rec_preproc import PAD_X, pad_batch, widen, width_batches
from indra_ocr.rot_gate import (
    ROT_CLS_MIN,
    ROT_MIN_CHARS,
    ROT_MIN_CONF,
    _turn_box,
    candidates,
    column_inputs,
)
from indra_ocr.rtl import is_rtl
from indra_ocr.table_rel import (
    N_FEAT_BASE,
    SPLIT_MAX_SIDE,
    SPLIT_PAD_TO,
    SPLIT_STRIDE,
    SPLIT_TEXT_PX,
    _n_vocab,
    decode as decode_table,
    norm_boxes,
    refine_text_features,
    split_features,
    table_html,
    word_features,
    word_ids,
    words_of,
)
from indra_ocr.pipeline import (
    OrtOCR,
    ADAPTIVE_MIN_H,
    ADAPTIVE_TARGET_H,
    SPLIT_GAP,
    CELL_GAP,
    ADAPTIVE_MAX_SIDE,
    TILE_MIN_SIDE,
    TILE_SCALE,
    TILE,
    TILE_OVERLAP,
    TILE_REGION_P,
    VERTICAL,
    SIDEWAYS_MASS,
    SIDEWAYS_LINES,
    MIN_CONF,
    LM_BEAM,
    LM_CAND_FLOOR,
    OUT_GREEDY,
    OUT_LM,
    OUT_LOGITS,
    GROUPS,
    ROUTE_SURE,
    DESKEW_MIN,
    THUMB_H,
    THUMB_W,
    _has_logits,
    _top_k,
    estimate_skew,
    line_thumbs,
    preview,
    picture_boxes,
    quarter_turns,
    rotate_page,
    unrotate_box,
    orient_input,
    Line,
    Page,
    tidy_lines,
)
from web_math import WebMathReader, WebSpanTagger, WebSpanImgTagger
import indra_ocr.table_rel as _table_rel

if np.dtype(np.intp) != np.dtype(np.int64):
    # NumPy on wasm32 requires intp (int32) indices for reduceat; upstream casts to int64.
    def _mean_logit_wasm32(L: np.ndarray, groups: list[list[int]]) -> np.ndarray:
        order = np.concatenate([np.asarray(g, np.intp) for g in groups])
        size = np.array([len(g) for g in groups], np.float64)
        starts = np.concatenate([[0], np.cumsum(size)[:-1]]).astype(np.intp)
        S = L.astype(np.float64)[np.ix_(order, order)]
        S = np.add.reduceat(np.add.reduceat(S, starts, axis=0), starts, axis=1)
        out = (S / np.outer(size, size)).astype(np.float32)
        np.fill_diagonal(out, 0.0)
        return out

    _table_rel._mean_logit = _mean_logit_wasm32


async def _split_maps_async(sess, gray: np.ndarray, bbox, line_h: float):
    H, W = gray.shape
    m = 1.5 * line_h
    x0, y0 = max(int(bbox[0] - m), 0), max(int(bbox[1] - m), 0)
    x1, y1 = min(int(np.ceil(bbox[2] + m)), W), min(int(np.ceil(bbox[3] + m)), H)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    s = SPLIT_TEXT_PX / max(line_h, 1.0)
    if max(crop.shape) * s > SPLIT_MAX_SIDE:
        s = SPLIT_MAX_SIDE / max(crop.shape)
    nh, nw = max(1, round(crop.shape[0] * s)), max(1, round(crop.shape[1] * s))
    if min(nh, nw) < 16:
        return None
    small = cv2.resize(
        np.ascontiguousarray(crop),
        (nw, nh),
        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
    )
    ph = -(-nh // SPLIT_PAD_TO) * SPLIT_PAD_TO
    pw = -(-nw // SPLIT_PAD_TO) * SPLIT_PAD_TO
    x = np.zeros((1, 1, ph, pw), np.float32)
    x[0, 0, :nh, :nw] = 1.0 - small.astype(np.float32) / 255.0
    logits = (await sess.run(None, {"x": x}))[0][0]
    vh, vw = -(-nh // SPLIT_STRIDE), -(-nw // SPLIT_STRIDE)
    prob = 1.0 / (1.0 + np.exp(-logits[:, :vh, :vw]))
    return prob.astype(np.float32), s / SPLIT_STRIDE, (float(x0), float(y0))


async def _read_table_async(
    sess,
    gray: np.ndarray,
    lines: list,
    is_space,
    decode_text,
    mirror: bool = False,
    col_spans: str = "geo",
    split_sess=None,
    refine_sess=None,
) -> str | None:
    words = words_of(lines, is_space, decode_text)
    if len(words) < 2:
        return None
    if mirror:
        W = float(gray.shape[1])
        gray = gray[:, ::-1]
        for w in words:
            x0, y0, x1, y1 = w["box"]
            w["box"] = [W - x1, y0, W - x0, y1]
        words.sort(key=lambda w: (w["line"], w["box"][0]))
        by_line: dict = {}
        for w in words:
            by_line.setdefault(w["line"], []).append(w)
        for ws in by_line.values():
            for k, w in enumerate(ws):
                w["pos"], w["n"] = k, len(ws)
    boxes = np.array([w["box"] for w in words], np.float32)
    bbox = (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())
    feat = word_features(words, gray, bbox)
    nf = sess.get_inputs()[0].shape[-1]
    if isinstance(nf, int) and nf > N_FEAT_BASE:
        line_h = float(np.median(boxes[:, 3] - boxes[:, 1]))
        maps = (
            await _split_maps_async(split_sess, gray, bbox, line_h)
            if split_sess is not None
            else None
        )
        feat = np.concatenate([feat, split_features(boxes, maps)], 1)
    if isinstance(nf, int) and nf < feat.shape[1]:
        feat = feat[:, :nf]
    inp = {"feat": feat[None], "box": norm_boxes(boxes)[None]}
    n_vocab = _n_vocab(sess)
    if n_vocab:
        inp["wid"] = word_ids([w["text"] for w in words], n_vocab)[None]
    pair, tags = await sess.run(None, inp)
    if refine_sess is not None:
        tags = (
            await refine_sess.run(
                ["tag_out"],
                {
                    "pair": pair,
                    "tag": tags,
                    "box": inp["box"],
                    "feat": inp["feat"],
                    "tfeat": refine_text_features([w["text"] for w in words])[None],
                },
            )
        )[0]
    struct = decode_table(
        pair[0], tags[0], boxes, col_spans, [w["text"] for w in words]
    )
    return table_html(struct, words) if struct else None


async def _read_rotated_async(
    ocr,
    gray: np.ndarray,
    boxes: np.ndarray,
    rec: list,
    pictures: np.ndarray,
    min_conf: float,
    cls=None,
    det_in=None,
):
    if len(boxes) == 0:
        return boxes, rec
    med_h = float(np.median(boxes[:, 3] - boxes[:, 1]))
    cols = candidates(gray, boxes, rec, pictures, med_h, min_conf, det_in)
    if cols and cls is not None:
        logit = (await cls.run(None, {"x": column_inputs(gray, cols, med_h)}))[0]
        cols = [
            c
            for c, z in zip(cols, logit)
            if 1.0 / (1.0 + np.exp(-float(z))) >= ROT_CLS_MIN
        ]
    if not cols:
        return boxes, rec
    H, W = gray.shape
    reads = {}
    for k in (1, 3):
        t = np.ascontiguousarray(np.rot90(gray, k))
        tb = np.zeros((len(cols), boxes.shape[1]), np.float32)
        tb[:, :4] = [_turn_box(c, k, H, W) for c in cols]
        reads[k] = await ocr.recognize(t, tb)
    centres = np.stack(
        [(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1
    )
    drop: set = set()
    new_boxes, new_rec = [], []
    for j, c in enumerate(cols):
        r, other = sorted((reads[1][j], reads[3][j]), key=lambda x: -x[1])
        if (
            sum(ch.isalnum() for ch in r[0]) < ROT_MIN_CHARS
            or r[1] < ROT_MIN_CONF
            or other[1] >= ROT_MIN_CONF
        ):
            continue
        x0, y0, x1, y1 = c
        drop.update(
            int(i)
            for i in np.where(
                (centres[:, 0] >= x0)
                & (centres[:, 0] < x1)
                & (centres[:, 1] >= y0)
                & (centres[:, 1] < y1)
            )[0]
            if not (rec[i][0].strip() and rec[i][1] >= min_conf)
        )
        cx = float(x0 + x1) / 2
        row = np.zeros(boxes.shape[1], np.float32)
        row[:4] = c
        if boxes.shape[1] > 4:
            row[4] = 1.0
        new_boxes.append(row)
        new_rec.append((r[0], r[1], [(tk[0], cx) for tk in r[2]]))
    if not new_boxes:
        return boxes, rec
    keep = [i for i in range(len(boxes)) if i not in drop]
    out_boxes = np.concatenate(
        [boxes[keep].reshape(-1, boxes.shape[1]), np.array(new_boxes, np.float32)]
    )
    return out_boxes, [rec[i] for i in keep] + new_rec


class WebOCR(OrtOCR):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.math is not None:
            self.math = WebMathReader(self.math)
        if self.math_span is not None:
            self.math_span = WebSpanTagger(self.math_span)
        if self.math_span_img is not None:
            self.math_span_img = WebSpanImgTagger(self.math_span_img)

    async def _detect_at(self, gray: np.ndarray, long_side: int):
        x, s = page_to_input(gray, long_side)
        self._det_in = (x, s)
        out = (await self.det.run(None, {"x": x[None, None]}))[0][0]
        self._pic = (out[3], s) if out.shape[0] > 3 else None
        self._prob = (out[0], s)
        return decode(out), s

    async def _detect_tiled(self, gray: np.ndarray) -> np.ndarray:
        logit, s = self._prob
        region = cv2.dilate(
            (logit > np.log(TILE_REGION_P / (1 - TILE_REGION_P))).astype(np.uint8),
            np.ones((5, 5), np.uint8),
        )
        h, w = gray.shape
        k = TILE_SCALE
        step = TILE - TILE_OVERLAP
        span = TILE / k
        sh, sw = int(np.ceil(h * k)), int(np.ceil(w * k))
        ys = list(range(0, max(1, sh - TILE_OVERLAP), step))
        xs = list(range(0, max(1, sw - TILE_OVERLAP), step))
        found = []
        for ty in ys:
            for tx in xs:
                py0, px0 = ty / k, tx / k
                py1, px1 = min(h, py0 + span), min(w, px0 + span)
                r = region[
                    int(py0 * s / OUT_STRIDE) : int(np.ceil(py1 * s / OUT_STRIDE)) + 1,
                    int(px0 * s / OUT_STRIDE) : int(np.ceil(px1 * s / OUT_STRIDE)) + 1,
                ]
                if not r.any():
                    continue
                crop = gray[int(py0) : int(np.ceil(py1)), int(px0) : int(np.ceil(px1))]
                x, cs = page_to_input(crop, int(round(max(crop.shape) * k)))
                out = (await self.det.run(None, {"x": x[None, None]}))[0][0]
                b = decode(out)
                if not len(b):
                    continue
                b[:, :4] = b[:, :4] / cs
                b[:, [0, 2]] += px0
                b[:, [1, 3]] += py0
                m = TILE_OVERLAP / 2 / k
                cx0 = px0 + (m if tx > 0 else -1e9)
                cy0 = py0 + (m if ty > 0 else -1e9)
                cx1 = px1 - (m if tx + step < sw - TILE_OVERLAP else -1e9)
                cy1 = py1 - (m if ty + step < sh - TILE_OVERLAP else -1e9)
                cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
                keep = (cx >= cx0) & (cx < cx1) & (cy >= cy0) & (cy < cy1)
                for row in b[keep]:
                    lh = row[3] - row[1]
                    edge = (
                        row[0] < cx0 + lh
                        or row[2] > cx1 - lh
                        or row[1] < cy0 + lh
                        or row[3] > cy1 - lh
                    )
                    found.append(((ty, tx), list(row), bool(edge)))
        if not found:
            return np.zeros((0, 5), np.float32)
        tiles = [t for t, _, _ in found]
        boxes = [b for _, b, _ in found]
        alive = [True] * len(boxes)
        edge = [i for i, (_, _, e) in enumerate(found) if e]
        for a in edge:
            if not alive[a]:
                continue
            for c in edge:
                if c == a or not alive[c] or tiles[c] == tiles[a]:
                    continue
                A, C = boxes[a], boxes[c]
                hgt = min(A[3] - A[1], C[3] - C[1])
                vov = min(A[3], C[3]) - max(A[1], C[1])
                gap = max(A[0], C[0]) - min(A[2], C[2])
                if hgt > 0 and vov > 0.5 * hgt and gap < hgt:
                    boxes[a] = [
                        min(A[0], C[0]),
                        min(A[1], C[1]),
                        max(A[2], C[2]),
                        max(A[3], C[3]),
                        max(A[4], C[4]),
                    ]
                    alive[c] = False
        out = np.array([b for b, ok in zip(boxes, alive) if ok], np.float32)
        out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
        out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
        return out

    async def detect(self, gray: np.ndarray) -> np.ndarray:
        boxes, s = await self._detect_at(gray, self.long_side)
        if self.adaptive and len(boxes) >= 8:
            med_h = float(np.median(boxes[:, 3] - boxes[:, 1]))
            if med_h < ADAPTIVE_MIN_H:
                ls = (
                    int(
                        min(
                            ADAPTIVE_MAX_SIDE,
                            self.long_side * ADAPTIVE_TARGET_H / max(med_h, 1.0),
                        )
                    )
                    // 32
                    * 32
                )
                if ls > self.long_side:
                    boxes, s = await self._detect_at(gray, ls)
        if (
            max(gray.shape) > TILE_MIN_SIDE
            and len(boxes) >= 8
            and float(np.median(boxes[:, 3] - boxes[:, 1])) < ADAPTIVE_MIN_H
        ):
            return await self._detect_tiled(gray)
        if len(boxes):
            boxes[:, :4] /= s
            h, w = gray.shape
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return boxes

    async def detect_all(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._pic = None
        boxes = await self.detect(gray)
        pic = getattr(self, "_pic", None)
        if pic is None:
            return boxes, np.zeros((0, 4), np.float32)
        return boxes, picture_boxes(*pic, gray.shape)

    async def recognize(
        self,
        gray: np.ndarray,
        boxes: np.ndarray,
        batch: int = 64,
        vertical: bool = False,
    ) -> list[tuple[str, float, list]]:
        pool = getattr(self, "pool", None)
        window = getattr(self, "window", 1)
        dark = line_darkness(gray, boxes[:, :4], pool) if window > 1 else None
        crops = crop_lines(
            gray, boxes[:, :4], self.height, self.mask, pool=pool, dark=dark
        )
        tall = (
            crop_lines(
                gray, boxes[:, :4], self.height, window=window, pool=pool, dark=dark
            )
            if window > 1
            else crops
        )
        out: list = [("", 0.0, [])] * len(crops)
        groups = [(self.rec, self.vocab, list(range(len(crops))), False)]
        script_hw: list = []
        if vertical and "cjk" in self.groups:
            sess, vocab = self.groups["cjk"]
            groups = [(sess, vocab, list(range(len(crops))), True)]
        elif self.script is not None and crops:
            names, sure = await self.line_groups(crops, batch)
            script_hw = [j for j, g in enumerate(names) if g == "hw"]
            groups = [
                (
                    self.rec,
                    self.vocab,
                    [j for j, g in enumerate(names) if g == "base" or not sure[j]],
                    False,
                )
            ] + [
                (sess, vocab, [j for j, g in enumerate(names) if g == name], True)
                for name, (sess, vocab) in self.groups.items()
            ]
        hw_crops = hw_tall = None
        rec_hw = getattr(self, "rec_hw", None)
        gate = getattr(self, "hw_conf_gate", None)

        def hw_crops_for(sel):
            line = [None] * len(crops)
            tl = [None] * len(crops)
            sub = boxes[sel, :4]
            sel_dark = None if dark is None else [dark[j] for j in sel]
            for j, c in zip(
                sel,
                crop_lines(
                    gray, sub, self.hw_height, self.mask, pool=pool, dark=sel_dark
                ),
            ):
                line[j] = c
            if self.hw_window > 1:
                for j, c in zip(
                    sel,
                    crop_lines(
                        gray,
                        sub,
                        self.hw_height,
                        window=self.hw_window,
                        pool=pool,
                        dark=sel_dark,
                    ),
                ):
                    tl[j] = c
            else:
                tl = line
            return line, tl

        if rec_hw is not None and gate is None and not vertical and crops:
            hw = await self.hw_lines(crops, batch)
            base = groups[0]
            moved = [j for j in base[2] if hw[j]]
            if moved:
                groups[0] = (
                    base[0],
                    base[1],
                    [j for j in base[2] if not hw[j]],
                    base[3],
                )
                groups.append((rec_hw, self.vocab, moved, False))
                hw_crops, hw_tall = hw_crops_for(moved)
        if script_hw and rec_hw is not None and hw_crops is None:
            groups.append((rec_hw, self.vocab, script_hw, False))
            hw_crops, hw_tall = hw_crops_for(script_hw)
        best_conf = [-1.0] * len(crops)

        async def read(groups, force=False):
            for sess, vocab, sel, as_chars in groups:
                is_hw = rec_hw is not None and sess is rec_hw
                line = hw_crops if is_hw else crops
                for part in width_batches([line[j].shape[1] for j in sel], batch):
                    idx = [sel[i] for i in part]
                    src = hw_tall if is_hw else tall if sess is self.rec else crops
                    xscale = getattr(self, "xscale", {}).get(id(sess), 1.0)
                    arr, widths = pad_batch(widen([src[j] for j in idx], xscale))
                    lm = getattr(self, "lms", {}).get(id(sess))
                    use_lm = lm is not None
                    feed = {"x": arr, "widths": widths}
                    logits = None
                    if _has_logits(sess):
                        best, lengths, logits = await sess.run(OUT_LOGITS, feed)
                    else:
                        res = await sess.run(
                            OUT_GREEDY + (OUT_LM if use_lm else []), feed
                        )
                        best, pmax, lengths = res[:3]
                    stride = arr.shape[-1] / max(best.shape[1], 1)
                    for k, j in enumerate(idx):
                        n = int(lengths[k])
                        seq = best[k, :n]
                        keep = (seq != 0) & np.concatenate(
                            [[True], seq[1:] != seq[:-1]]
                        )
                        if logits is None:
                            pm = pmax[k, :n][keep]
                        else:
                            pm = peak_prob(logits[k, :n][keep])
                        x0, y0, x1, y1 = (float(v) for v in boxes[j, :4])
                        h = max(1.0, y1 - y0)
                        ix0 = np.floor(x0 - PAD_X * h)
                        cw = np.ceil(x1 + PAD_X * h) - ix0
                        f = cw / (line[j].shape[1] * xscale)
                        t = np.nonzero(keep)[0]
                        ids = seq[t].tolist()
                        conf = float(pm.mean()) if keep.any() else 0.0
                        if use_lm and MIN_CONF <= conf < lm[3]:
                            from indra_ocr.lm import beam_search

                            lmin = (
                                lm_inputs(logits[k, :n], floor=LM_CAND_FLOOR)
                                if logits is not None
                                else (res[3][k, :n], res[4][k, :n], res[5][k, :n])
                            )
                            ids, steps = beam_search(
                                *lmin,
                                lm[0],
                                lm[1],
                                lm[2],
                                LM_BEAM,
                                cand_floor=LM_CAND_FLOOR,
                            )
                            t = np.array(steps, np.int64)
                        xs = (ix0 + (t + 0.5) * stride * f).tolist()
                        toks = (
                            list(zip([vocab.chars[i - 1] for i in ids], xs))
                            if as_chars
                            else list(zip(ids, xs))
                        )
                        if conf <= best_conf[j] and not force:
                            continue
                        best_conf[j] = conf
                        out[j] = (
                            (vocab.decode(ids), conf, toks)
                            if conf >= MIN_CONF
                            else ("", conf, [])
                        )

        await read(groups)
        if rec_hw is not None and gate is not None and not vertical and crops:
            unsure = [j for j in groups[0][2] if best_conf[j] < gate]
            if unsure:
                hw = await self.hw_lines([crops[j] for j in unsure], batch)
                moved = [j for j, h in zip(unsure, hw) if h]
                if moved:
                    hw_crops, hw_tall = hw_crops_for(moved)
                    await read([(rec_hw, self.vocab, moved, False)], force=True)
        if getattr(self, "math", None) is not None and crops:
            cand = [
                j
                for j in range(len(crops))
                if out[j] is not None
                and (latin_line(out[j][0]) or self.math.writes(out[j][0]))
            ]
            flags = await self.math.flags([crops[j] for j in cand]) if cand else []
            math = [j for j, f in zip(cand, flags) if f]
            if math and self.math.gate_head is not None:
                probs = [p for p, f in zip(self.math.last_probs, flags) if f]
                drafts0 = [out[j][0] if out[j] is not None else "" for j in math]
                keep = self.math.gate(probs, drafts0, len(cand), "ocr")
                math = [j for j, k_flag in zip(math, keep) if k_flag]
            if math:
                drafts = [out[j][0] if out[j] is not None else "" for j in math]
                mread = await self.math.read(gray, boxes[math], drafts=drafts)
                for j, (text, conf), draft in zip(math, mread, drafts):
                    rconf = out[j][1] if out[j] is not None else 0.0
                    merged = self.math.accept(text, conf, draft, rconf)
                    if merged is not None:
                        self.math.accepted[merged] = (out[j], text, conf, draft, rconf)
                        xc = float(boxes[j, 0] + boxes[j, 2]) / 2
                        out[j] = (merged, 1.0, [(merged, xc)])
            if getattr(self, "math_span_img", None) is not None and not vertical:
                seen = set(cand)
                await self._read_span_img(
                    gray,
                    boxes,
                    out,
                    [j for j in range(len(crops)) if j not in seen],
                )
        return out

    async def _read_span_img(
        self, gray: np.ndarray, boxes: np.ndarray, out: list, idx: list
    ) -> None:
        idx = [
            j
            for j in idx
            if out[j] is not None
            and out[j][2]
            and any(c.isalpha() for c in out[j][0])
        ]
        if not idx:
            return
        tagger = self.math_span_img
        crops = crop_lines(gray, boxes[idx, :4], tagger.height)
        jobs = []
        for j, c, found in zip(idx, crops, await tagger.spans(crops)):
            jobs += [(j, *page_x(boxes[j], c.shape[1], xs)) for xs in found]
        if not jobs:
            return
        sb = np.array(
            [[x0, boxes[j, 1], x1, boxes[j, 3]] for j, x0, x1 in jobs], np.float32
        )
        for (j, x0, x1), (text, conf) in zip(jobs, await self.math.read(gray, sb)):
            t = text.strip()
            if (
                conf < MATH_MIN_CONF
                or t.count("$") != 2
                or not (t.startswith("$") and t.endswith("$"))
            ):
                continue
            if not (tagger.accept_plain or has_math(t)):
                continue
            toks = out[j][2]
            if not isinstance(toks[0][0], str):
                toks = [(self.vocab.decode([tk[0]]) or " ", tk[1]) for tk in toks]
            toks = splice(toks, x0, x1, t)
            out[j] = ("".join(tk[0] for tk in toks), out[j][1], toks)

    async def layer_gaps(
        self, gray: np.ndarray, boxes: np.ndarray, tokens: list[list]
    ) -> list[tuple[float | None, float, str]]:
        from indra_ocr.agree import forced_gaps, layer_text, target_ids, writes

        if not len(boxes):
            return []
        pool = getattr(self, "pool", None)
        window = getattr(self, "window", 1)
        dark = line_darkness(gray, boxes[:, :4], pool) if window > 1 else None
        crops = crop_lines(
            gray, boxes[:, :4], self.height, self.mask, pool=pool, dark=dark
        )
        tall = (
            crop_lines(
                gray, boxes[:, :4], self.height, window=window, pool=pool, dark=dark
            )
            if window > 1
            else crops
        )
        recs = {"base": (self.rec, self.vocab), **self.groups}
        if self.script is not None:
            names, sure = await self.line_groups(crops)
        else:
            names, sure = ["base"] * len(crops), [True] * len(crops)
        texts = {name: [layer_text(t, name == "rtl") for t in tokens] for name in recs}
        cands = [
            {g}
            | (
                {n for n, (_, v) in recs.items() if writes(texts[n][j], v)}
                if not s
                else set()
            )
            for j, (g, s) in enumerate(zip(names, sure))
        ]
        math_lines: set = set()
        todo: list = []
        for name, (sess, vocab) in recs.items():
            sel = [j for j, c in enumerate(cands) if name in c]
            if not sel:
                continue
            xscale = getattr(self, "xscale", {}).get(id(sess), 1.0)
            arr, widths = pad_batch(
                widen([(tall if sess is self.rec else crops)[j] for j in sel], xscale)
            )
            if any(o.name == "logits" for o in sess.get_outputs()):
                best, lengths, logits = await sess.run(
                    ["ids", "lengths", "logits"], {"x": arr, "widths": widths}
                )
                blank, topv, topi = _top_k(logits, int(lengths.max()))
            else:
                best, _, lengths, blank, topv, topi = await sess.run(
                    OUT_GREEDY + OUT_LM, {"x": arr, "widths": widths}
                )
            dollar = vocab.index.get("$")
            for k, j in enumerate(sel):
                n = int(lengths[k])
                if dollar is not None and (best[k, :n] == dollar).any():
                    math_lines.add(j)
                    continue
                ids = target_ids(texts[name][j], vocab, visual=name == "rtl")
                seq = best[k, :n]
                keep = (seq != 0) & np.concatenate([[True], seq[1:] != seq[:-1]])
                peak = np.exp(np.maximum(blank[k, :n], topv[k, :n, 0]))
                conf = float(peak[keep].mean()) if keep.any() else 0.0
                todo.append(
                    (j, conf, name, (blank[k, :n], topv[k, :n], topi[k, :n], ids))
                )
        out: list[tuple[float | None, float, str]] = [
            (float("inf"), 0.0, g) for g in names
        ]
        for (j, conf, name, _), g in zip(todo, forced_gaps([it for *_, it in todo])):
            if g < out[j][0]:
                out[j] = (g, conf, name)
        for j in math_lines:
            out[j] = (None, 0.0, names[j])
        return out

    async def hw_lines(self, crops: list, batch: int = 64) -> list[bool]:
        mode = os.environ.get("INDRA_HW_ROUTE", "")
        if mode in ("all", "none"):
            return [mode == "all"] * len(crops)
        if self.hw_cls is None:
            return [False] * len(crops)
        out = [False] * len(crops)
        for idx in width_batches([c.shape[1] for c in crops], batch):
            arr, widths = pad_batch([crops[j] for j in idx])
            p = (await self.hw_cls.run(None, {"x": arr, "widths": widths}))[0]
            for k, j in enumerate(idx):
                out[j] = bool(p[k] >= self.hw_route_min)
        return out

    async def line_groups(
        self, crops: list, batch: int = 64
    ) -> tuple[list[str], list[bool]]:
        out = ["base"] * len(crops)
        sure = [True] * len(crops)
        for idx in width_batches([c.shape[1] for c in crops], batch):
            arr, widths = pad_batch([crops[j] for j in idx])
            p = (await self.script.run(None, {"x": arr, "widths": widths}))[0]
            for k, j in enumerate(idx):
                names = getattr(self, "script_groups", GROUPS)
                pk_row = p[k]
                if p.ndim > 1 and "hw" in names:
                    h = names.index("hw")
                    if pk_row[h] < getattr(self, "hw_min", 0.0):
                        pk_row = pk_row.copy()
                        pk_row[h] = -1.0
                g = (
                    ("cjk" if p[k] > 0.5 else "base")
                    if p.ndim == 1
                    else names[int(pk_row.argmax())]
                )
                pk = (
                    max(float(p[k]), 1.0 - float(p[k]))
                    if p.ndim == 1
                    else float(pk_row.max())
                )
                out[j] = g if g in self.groups or g == "hw" else "base"
                sure[j] = pk > ROUTE_SURE
        return out, sure

    async def table_blocks(
        self, gray, boxes, rec, order, layout, geo, from_layer=False
    ) -> dict:
        t0 = time.perf_counter()
        out: dict = {}
        if from_layer and not self.tsr_rel_layer:
            out["ms"] = 0.0
            return out
        mirror = bool(self._page_rtl)
        for blk in split_blocks(order, layout[1]):
            if len(blk) < 2 or int(layout[0][blk].sum(0).argmax()) != TABLE:
                continue
            html = await _read_table_async(
                self.tsr_rel,
                gray,
                [(boxes[i, :4], unspliced(rec[i][2])) for i in blk],
                self._is_space,
                self._decode,
                mirror,
                self.tsr_rel_span,
                self.tsr_split,
                self.tsr_refine,
            )
            if html:
                out[tuple(blk)] = html
        out["ms"] = 1000 * (time.perf_counter() - t0)
        return out

    async def reading_order(
        self,
        boxes: np.ndarray,
        texts: list[str],
        wh: tuple[int, int],
        gray: np.ndarray | None = None,
        img_boxes: np.ndarray | None = None,
    ) -> tuple[list[int], tuple | None, np.ndarray | None]:
        if len(boxes) < 2 or self.order is None:
            order = order_xycut(boxes[:, :4]) if len(boxes) else []
            return order, None, None
        f = line_features(boxes[:, :4], wh, texts)[None]
        feed = {"feats": f, "mask": np.ones((1, len(boxes)), bool)}
        if getattr(self, "_order_thumbs", False):
            n = len(boxes)
            if gray is not None:
                src = boxes if img_boxes is None else img_boxes
                th, tw, interp = getattr(self, "_thumb", (THUMB_H, THUMB_W, "area"))
                feed["thumbs"] = line_thumbs(
                    gray, src[:, :4], th=th, tw=tw, interp=interp
                )[None]
                feed["has_img"] = np.ones((1, n), np.float32)
            else:
                th, tw, _ = getattr(self, "_thumb", (THUMB_H, THUMB_W, "area"))
                feed["thumbs"] = np.zeros((1, n, 1, th, tw), np.float32)
                feed["has_img"] = np.zeros((1, n), np.float32)
        outs = await self.order.run(None, feed)
        if len(outs) >= 3:
            cls, same = outs[1][0], outs[2][0]
            tab = outs[3][0] if len(outs) > 3 and self.table_heads else None
            order = decode_blocks_order(outs[0][0], same, boxes[:, :4], cls)
            return order, (cls, same, tab), outs[0][0]
        return decode_order(outs[0][0]), None, outs[0][0]

    async def orientation_probs(self, gray: np.ndarray) -> np.ndarray | None:
        if self.orient is None:
            return None
        return (await self.orient.run(None, {"x": orient_input(gray)[None, None]}))[0][
            0
        ]

    async def orientation(self, gray: np.ndarray) -> int:
        p = await self.orientation_probs(gray)
        if p is None:
            return 0
        k = int(p.argmax())
        return k if p[k] > self.orient_min else 0

    async def upright(
        self, gray: np.ndarray, turn: bool = True, k: int | None = None
    ) -> tuple[np.ndarray, int, float]:
        a = estimate_skew(gray, pool=getattr(self, "pool", None))
        if k is None:
            k = (
                await self.orientation(
                    rotate_page(gray, a) if abs(a) >= DESKEW_MIN else gray
                )
                if turn
                else 0
            )
        return self._turn(gray, k, a)

    async def __call__(
        self, gray: np.ndarray, turn: bool = True, rotation: int | None = None
    ) -> Page:
        t0 = time.perf_counter()
        small = preview(gray)
        a = estimate_skew(small, pool=getattr(self, "pool", None))
        k = 0
        if rotation is not None:
            k = quarter_turns(rotation)
        elif turn:
            p = await self.orientation_probs(
                rotate_page(small, a) if abs(a) >= DESKEW_MIN else small
            )
            if p is not None:
                k = int(p.argmax())
                if p[k] <= self.orient_min:
                    sideways = float(
                        p[1] + p[3] + (p[VERTICAL] if len(p) > VERTICAL else 0)
                    )
                    k = (
                        await self.read_turn(gray, a, small, p)
                        if sideways >= SIDEWAYS_MASS
                        else 0
                    )
                elif k == 2:
                    k = await self.read_half_turn(gray, a, small)
        orient_ms = 1000 * (time.perf_counter() - t0)
        page = await self._read(gray, k, a, small)
        page.timings["orient_ms"] += orient_ms
        return page

    async def read_turn(
        self, gray: np.ndarray, a: float, small: np.ndarray | None, p: np.ndarray
    ) -> int:
        async def longest(img):
            bx = await self.detect(img)
            return bx[np.argsort(-(bx[:, 2] - bx[:, 0]))[:SIDEWAYS_LINES]]

        async def conf(img, bx):
            if not len(bx):
                return 0.0
            return float(np.mean([c for _, c, _ in await self.recognize(img, bx)]))

        up, _, _ = self._turn(gray, 0, a, small)
        ccw, _, _ = self._turn(gray, 3, a, small)
        sel = await longest(ccw)
        h, w = ccw.shape[:2]
        cw = np.ascontiguousarray(ccw[::-1, ::-1])
        sel_cw = sel.copy()
        sel_cw[:, :4] = np.stack(
            [w - sel[:, 2], h - sel[:, 3], w - sel[:, 0], h - sel[:, 1]], 1
        )
        side = VERTICAL if len(p) > VERTICAL and p[VERTICAL] > p[3] else 3
        scores = {
            0: await conf(up, await longest(up)),
            1: await conf(cw, sel_cw),
            side: await conf(ccw, sel),
        }
        return max(scores, key=scores.get) if max(scores.values()) > 0 else 0

    async def read_half_turn(
        self, gray: np.ndarray, a: float, small: np.ndarray | None
    ) -> int:
        async def conf(img):
            bx = await self.detect(img)
            bx = bx[np.argsort(-(bx[:, 2] - bx[:, 0]))[:SIDEWAYS_LINES]]
            return (
                float(np.mean([c for _, c, _ in await self.recognize(img, bx)]))
                if len(bx)
                else 0.0
            )

        up, _, _ = self._turn(gray, 0, a, small)
        down, _, _ = self._turn(gray, 2, a, small)
        return 2 if await conf(down) > await conf(up) else 0

    async def _read(
        self, gray: np.ndarray, k: int, a: float, small: np.ndarray | None = None
    ) -> Page:
        t = {}
        t0 = time.perf_counter()
        gray, k, skew = self._turn(gray, k, a, small)
        t["orient_ms"] = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        boxes, pictures = await self.detect_all(gray)
        t["det_ms"] = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        vertical = k == VERTICAL
        rec = await self.recognize(gray, boxes, vertical=vertical)
        t["rec_ms"] = 1000 * (time.perf_counter() - t0)
        if getattr(self, "rot_gate", False) and not vertical and len(boxes):
            t0 = time.perf_counter()
            boxes, rec = await _read_rotated_async(
                self,
                gray,
                boxes,
                rec,
                pictures,
                MIN_CONF,
                cls=getattr(self, "rot_cls", None),
                det_in=getattr(self, "_det_in", None),
            )
            t["rot_ms"] = 1000 * (time.perf_counter() - t0)
        page = await self.assemble(
            (gray.shape[1], gray.shape[0]),
            boxes,
            rec,
            t,
            vertical=vertical,
            pictures=None if vertical else pictures,
            gray=gray,
        )
        page.rotation, page.skew = (0 if vertical else 90 * k, round(skew, 2))
        page.vertical = vertical
        if skew:
            wh = (gray.shape[1], gray.shape[0])
            for ln in page.lines:
                ln.box = unrotate_box(ln.box, skew, wh)
                for w in ln.words or ():
                    w.box = unrotate_box(w.box, skew, wh)
            for b in page.blocks:
                b["bbox"] = unrotate_box(b["bbox"], skew, wh)
        if vertical:
            W = gray.shape[0]

            def back(b):
                return [W - b[3], b[0], W - b[1], b[2]]

            for ln in page.lines:
                ln.box = back(ln.box)
                for w in ln.words or ():
                    w.box = back(w.box)
            for b in page.blocks:
                b["bbox"] = back(b["bbox"])
        return page

    async def assemble(
        self,
        wh,
        boxes: np.ndarray,
        rec: list,
        t: dict,
        vertical: bool = False,
        pictures: np.ndarray | None = None,
        gray: np.ndarray | None = None,
        from_layer: bool = False,
    ) -> Page:
        t0 = time.perf_counter()
        letters = [c for r in rec for c in r[0] if c.isalpha()]
        n_rtl = sum(is_rtl(c) for c in letters)
        self._page_rtl = n_rtl > len(letters) - n_rtl
        width = float(wh[0])

        def geo(b: np.ndarray) -> np.ndarray:
            if not self._page_rtl:
                return b
            m = np.array(b, np.float32).copy()
            m[..., 0], m[..., 2] = width - b[..., 2], width - b[..., 0]
            return m

        nb, nrec = [], []
        cuts = self.gutter_cuts(boxes, rec) if len(boxes) else []
        for b, (text, conf, toks), at in zip(boxes, rec, cuts):
            for bx, tx, tk in self.split_line(b, toks, SPLIT_GAP, at):
                nb.append(bx)
                nrec.append((tx, conf, tk))
        boxes, rec = tidy_lines(
            np.array(nb, np.float32).reshape(-1, 4),
            nrec,
            self._page_rtl,
            self.vocab.index.get(" "),
        )
        texts = [r[0] for r in rec]
        order, layout, _ = await self.reading_order(
            geo(boxes), self._order_texts(rec, texts), wh, gray, boxes
        )
        pend = getattr(getattr(self, "math", None), "accepted", None)
        if pend and layout is not None and self.math.accept_head is not None:
            rec = list(rec)
            in_table = layout[0].argmax(-1) == BLOCK_CLASSES.index("Table")
            back = False
            for i in np.flatnonzero(in_table):
                q = pend.get(rec[i][0])
                if (
                    q is not None
                    and q[0] is not None
                    and self.math.accept(*q[1:], in_table=1.0) is None
                ):
                    rec[i] = q[0]
                    back = True
            if back:
                texts = [r[0] for r in rec]
                order, layout, _ = await self.reading_order(
                    geo(boxes), self._order_texts(rec, texts), wh, gray, boxes
                )
        if pend is not None:
            pend.clear()
        if vertical and layout is not None:
            blocks = xycut_blocks(boxes[:, :4])
            order = [i for b in blocks for i in b]
            same = np.full((len(boxes), len(boxes)), -1.0, np.float32)
            for b in blocks:
                same[np.ix_(b, b)] = 1.0
            cls = layout[0].copy()
            for c in GRID_LABELS:
                cls[:, BLOCK_CLASSES.index(c)] = -1e4
            layout = (cls, same, None)
        elif layout is not None and layout[2] is not None:
            table_cls = BLOCK_CLASSES.index("Table")
            is_table = layout[0].argmax(-1) == table_cls
            if is_table.any():
                nb, nrec = [], []
                for i, (b, r) in enumerate(zip(boxes, rec)):
                    parts = (
                        self.split_line(b, r[2], CELL_GAP)
                        if is_table[i]
                        else [(b, r[0], r[2])]
                    )
                    for bx, tx, tk in parts:
                        nb.append(bx)
                        nrec.append((tx, r[1], tk))
                if len(nb) != len(boxes):
                    boxes = np.array(nb, np.float32).reshape(-1, 4)
                    rec = nrec
                    texts = [r[0] for r in rec]
                    order, layout, _ = await self.reading_order(
                        geo(boxes), self._order_texts(rec, texts), wh, gray, boxes
                    )
        note = "order=xycut" if vertical else "order=model"
        t["order_ms"] = 1000 * (time.perf_counter() - t0)
        t["total_ms"] = sum(v for k, v in t.items() if k != "total_ms")
        lines = [
            Line(
                [round(float(v), 1) for v in boxes[i, :4]],
                rec[i][0],
                round(rec[i][1], 4),
                self.line_words(boxes[i], rec[i])
                if getattr(self, "words", False)
                else None,
            )
            for i in order
        ]
        md, blocks = None, []
        if layout is not None:
            blocks = page_blocks(geo(boxes[:, :4]), texts, order, layout[0], layout[1])
            for b in blocks:
                b["bbox"] = [round(float(v), 1) for v in geo(np.array(b["bbox"]))]
            cells = {
                i: [
                    (list(geo(np.array(bx, np.float32))), tx)
                    for bx, tx, _ in self.split_line(boxes[i], rec[i][2], CELL_GAP)
                ]
                for i in range(len(boxes))
            }
            has_pics = pictures is not None and len(pictures)
            tables = (
                await self.table_blocks(gray, boxes, rec, order, layout, geo, from_layer)
                if self.tsr_rel is not None and gray is not None and not vertical
                else None
            )
            if tables:
                t["table_ms"] = tables.pop("ms")
            verifier = self.table_verify_layer if from_layer else self.table_verify
            if verifier is not None and not vertical:
                vtexts = self._order_texts(rec, texts)
                vcells = cells
                if vtexts is not texts and any(a != b for a, b in zip(vtexts, texts)):
                    vcells = {
                        i: [
                            (list(geo(np.array(bx, np.float32))), tx)
                            for bx, tx, _ in self.split_line(
                                boxes[i], unspliced(rec[i][2]), CELL_GAP
                            )
                        ]
                        if vtexts[i] != texts[i]
                        else cells[i]
                        for i in range(len(boxes))
                    }
                cls_v, tables = verifier.apply(
                    geo(boxes[:, :4]),
                    vtexts,
                    order,
                    layout[0],
                    layout[1],
                    layout[2],
                    vcells,
                    tables,
                    gray,
                )
                if cls_v is not layout[0]:
                    layout = (cls_v, layout[1], layout[2])
                    blocks = page_blocks(
                        geo(boxes[:, :4]), texts, order, layout[0], layout[1]
                    )
                    for b in blocks:
                        b["bbox"] = [
                            round(float(v), 1) for v in geo(np.array(b["bbox"]))
                        ]
            md = page_markdown(
                geo(boxes[:, :4]),
                texts,
                order,
                layout[0],
                layout[1],
                keep_furniture=self.furniture,
                cells=cells,
                tab=layout[2],
                pictures=geo(pictures) if has_pics else None,
                tables=tables,
            )
            if has_pics:
                for p in pictures:
                    cy = (p[1] + p[3]) / 2
                    at = next(
                        (
                            j
                            for j, b in enumerate(blocks)
                            if (b["bbox"][1] + b["bbox"][3]) / 2 > cy
                            and min(p[2], b["bbox"][2]) > max(p[0], b["bbox"][0])
                        ),
                        len(blocks),
                    )
                    blocks.insert(
                        at,
                        {
                            "label": "Picture",
                            "bbox": [round(float(v), 1) for v in p[:4]],
                            "text": "",
                        },
                    )
        elif len(boxes) < 2:
            md = "\n".join(texts)
        return Page(lines, t, md, note=note, blocks=blocks)
