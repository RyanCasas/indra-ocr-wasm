"""Asynchronous browser adaptation of Indra's math reader and span taggers.

The algorithms follow the pinned Apache-2.0 upstream in vendor/indra/indra_ocr;
inference calls yield to the browser event loop instead of blocking a worker.
Synchronous helpers remain inherited from upstream.
"""
from __future__ import annotations

import difflib
import numpy as np
from indra_ocr.math import (
    MathReader,
    MATH_MIN,
    MATH_MIN_CONF,
    EARLY_STOP_MARGIN,
    RESCORE_BELOW,
    RESCORE_BEAMS,
    RESCORE_W,
    BOS,
    EOS,
    N_SPECIAL,
    detokenize,
    _sig_draft,
    _sig_reading,
)
from indra_ocr.math_span import SpanTagger, BATCH as SPAN_BATCH
from indra_ocr.math_span_img import SpanImgTagger
from indra_ocr.line_mask import crop_lines
from indra_ocr.rec_preproc import pad_batch, width_batches


class WebMathReader(MathReader):
    def __init__(self, reader: MathReader):
        # Reuse the sessions and metadata already configured by OrtOCR.
        self.__dict__.update(vars(reader))

    async def flags(self, crops: list, batch: int = 64) -> list[bool]:
        """Per line crop (the recognizer's crop): does it hold math?"""
        out = [False] * len(crops)
        probs = [0.0] * len(crops)
        for idx in width_batches([c.shape[1] for c in crops], batch):
            arr, widths = pad_batch([crops[j] for j in idx])
            p = (await self.cls.run(None, {"x": arr, "widths": widths}))[0]
            for k, j in enumerate(idx):
                probs[j] = float(np.asarray(p[k]).reshape(-1)[0])
                out[j] = bool(p[k] > MATH_MIN)
        self.last_probs = probs
        return out

    async def _step(self, tok, t: int, sk, sv, ck, cv, mask):
        feed = {"token": tok, "pos": np.array(t, np.int64), "mask": mask}
        if self.split_kv:
            for i in range(self.layers):
                feed[f"self_k{i}"], feed[f"self_v{i}"] = sk[i], sv[i]
                feed[f"cross_k{i}"], feed[f"cross_v{i}"] = ck[i], cv[i]
            out = await self.step.run(
                None, {k: v for k, v in feed.items() if k in self.step_in}
            )
            L = self.layers
            return out[0], out[1 : 1 + L], out[1 + L : 1 + 2 * L]
        feed.update(self_k=sk, self_v=sv, cross_k=ck, cross_v=cv)
        logits, sk, sv = await self.step.run(
            None, {k: v for k, v in feed.items() if k in self.step_in}
        )
        return logits, sk, sv

    async def read(
        self,
        gray: np.ndarray,
        boxes: np.ndarray,
        batch: int = 64,
        drafts: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """(text with inline LaTeX, mean token probability) for each box."""
        crops = crop_lines(gray, boxes[:, :4], self.height, None)
        out = [("", 0.0)] * len(crops)
        widths = [c.shape[1] for c in crops]
        for idx in width_batches(widths, batch, max_ratio=4.0, max_area=16 * 64 * 640):
            arr, widths = pad_batch([crops[j] for j in idx])
            mem, mask = await self.enc.run(None, {"x": arr, "widths": widths})
            feed = {"memory": mem, "mask": mask}
            names = self.inputs["math_dec_init.onnx"]
            ck, cv = await self.init.run(
                None, {k: v for k, v in feed.items() if k in names}
            )
            B = len(idx)
            sk, sv, ck, cv = self._caches(ck, cv, B)
            tok = np.full(B, BOS, np.int64)
            seqs: list[list[int]] = [[] for _ in range(B)]
            probs: list[list[float]] = [[] for _ in range(B)]
            rows = np.arange(B)
            in_math = [False] * B
            text_like = [False] * B
            for t in range(self.max_tokens - 1):
                logits, sk, sv = await self._step(tok, t, sk, sv, ck, cv, mask)
                tok = logits.argmax(-1).astype(np.int64)
                e = np.exp(logits - logits.max(-1, keepdims=True))
                top = 1.0 / e.sum(-1)
                live = np.ones(len(rows), bool)
                for r, b in enumerate(rows):
                    probs[b].append(float(top[r]))
                    if tok[r] == EOS:
                        live[r] = False
                    elif (
                        len(probs[b]) >= 8
                        and np.mean(probs[b]) < MATH_MIN_CONF - EARLY_STOP_MARGIN
                    ):
                        live[r] = False
                    elif tok[r] >= N_SPECIAL:
                        seqs[b].append(int(tok[r]))
                        if self._text_like(b, self.itos[int(tok[r])], in_math):
                            text_like[b] = True
                            live[r] = False
                if not live.any():
                    break
                if not live.all():
                    rows, tok, mask = rows[live], tok[live], mask[live]
                    sk, sv = self._take(sk, live), self._take(sv, live)
                    ck, cv = self._take(ck, live), self._take(cv, live)
            for k, j in enumerate(idx):
                if text_like[k]:
                    continue
                text = detokenize([self.itos[i] for i in seqs[k]])
                out[j] = (text, float(np.mean(probs[k])) if probs[k] else 0.0)
        if self.rescore and drafts:
            unsure = [
                j
                for j, (text, conf) in enumerate(out)
                if text and conf < RESCORE_BELOW and drafts[j]
            ]
            if unsure:
                rescored = await self._rescore(
                    [crops[j] for j in unsure], [drafts[j] for j in unsure], batch
                )
                for j, r in zip(unsure, rescored):
                    out[j] = r
        return out

    async def _rescore(
        self, crops: list, drafts: list[str], batch: int = 64
    ) -> list[tuple[str, float]]:
        K = RESCORE_BEAMS
        res = [("", 0.0)] * len(crops)
        names = self.inputs["math_dec_init.onnx"]
        widths = [c.shape[1] for c in crops]
        for idx in width_batches(
            widths, max(1, batch // K), max_ratio=4.0, max_area=16 * 64 * 640
        ):
            arr, w = pad_batch([crops[j] for j in idx])
            mem, mask = await self.enc.run(None, {"x": arr, "widths": w})
            ck, cv = await self.init.run(
                None,
                {k: v for k, v in {"memory": mem, "mask": mask}.items() if k in names},
            )
            n = len(idx)
            beams = [[([], [], 0.0)] for _ in range(n)]
            done = [[] for _ in range(n)]
            live = list(range(n))
            rows = np.arange(n)
            sk, sv, ck, cv = self._caches(ck, cv, n)
            rck, rcv, rmask, key = ck, cv, mask, rows.tobytes()
            for t in range(self.max_tokens - 1):
                if rows.tobytes() != key:
                    rck, rcv = self._take(ck, rows), self._take(cv, rows)
                    rmask, key = mask[rows], rows.tobytes()
                tok = np.array(
                    [b[0][-1] if b[0] else BOS for line in live for b in beams[line]],
                    np.int64,
                )
                logits, sk, sv = await self._step(tok, t, sk, sv, rck, rcv, rmask)
                lp = logits - logits.max(-1, keepdims=True)
                lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
                top = np.argsort(-lp, -1)[:, :K]
                parents, nrows, nlive, r0 = [], [], [], 0
                for line in live:
                    cand = []
                    for b, (ids, pr, sc) in enumerate(beams[line]):
                        r = r0 + b
                        for i in top[r]:
                            cand.append((sc + float(lp[r, i]), r, b, int(i)))
                    r0 += len(beams[line])
                    cand.sort(key=lambda z: -z[0])
                    nxt = []
                    for sc, r, b, i in cand:
                        ids, pr, _ = beams[line][b]
                        p = float(np.exp(lp[r, i]))
                        if i == EOS:
                            done[line].append((ids, pr, sc))
                        elif i >= N_SPECIAL:
                            nxt.append((ids + [i], pr + [p], sc))
                            parents.append(r)
                        if len(nxt) == K:
                            break
                    if len(done[line]) >= K or not nxt:
                        del parents[len(parents) - len(nxt) :]
                        if not done[line]:
                            done[line] = nxt or beams[line]
                        continue
                    beams[line] = nxt
                    nlive.append(line)
                    nrows += [line] * len(nxt)
                live = nlive
                if not live:
                    break
                rows = np.array(nrows)
                sk, sv = self._take(sk, parents), self._take(sv, parents)
            for line in live:
                done[line] += beams[line]
            for line, j in enumerate(idx):
                ds = _sig_draft(drafts[j])

                def score(b):
                    text = detokenize([self.itos[i] for i in b[0]])
                    agree = difflib.SequenceMatcher(
                        None, ds, _sig_reading(text), autojunk=False
                    ).ratio()
                    return b[2] / max(1, len(b[0])) + RESCORE_W * agree

                best = max(done[line], key=score)
                res[j] = (
                    detokenize([self.itos[i] for i in best[0]]),
                    float(np.mean(best[1])) if best[1] else 0.0,
                )
        return res


class WebSpanTagger(SpanTagger):
    def __init__(self, tagger: SpanTagger):
        self.__dict__.update(vars(tagger))

    async def _packed(self, todo: list, enc: dict) -> dict:
        g = self.pack_gap
        T = sum(len(enc[j][0]) for j in todo) + g * (len(todo) + 1)
        ids = np.zeros((1, T), np.int64)
        geo = np.zeros((1, T, enc[todo[0]][1].shape[1]), np.float32)
        at, pos = {}, g
        for j in todo:
            a, x = enc[j]
            ids[0, pos : pos + len(a)], geo[0, pos : pos + len(a)] = a, x
            at[j] = pos
            pos += len(a) + g
        prob = (await self.sess.run(None, {"ids": ids, "geo": geo}))[0][0]
        return {j: prob[at[j] : at[j] + len(enc[j][0])] for j in todo}

    async def spans(self, lines: list) -> list[list[tuple[int, int]]]:
        out: list = [[] for _ in lines]
        todo = sorted((j for j, ch in enumerate(lines) if ch), key=lambda j: len(lines[j]))
        enc = {j: self.encode(lines[j]) for j in todo}
        probs = await self._packed(todo, enc) if self.pack_gap and todo else {}
        for s in range(0, len(todo) if not probs else 0, SPAN_BATCH):
            part = todo[s : s + SPAN_BATCH]
            T = max(len(enc[j][0]) for j in part)
            ids = np.zeros((len(part), T), np.int64)
            geo = np.zeros((len(part), T, enc[part[0]][1].shape[1]), np.float32)
            for r, j in enumerate(part):
                a, g = enc[j]
                ids[r, : len(a)], geo[r, : len(a)] = a, g
            prob = (await self.sess.run(None, {"ids": ids, "geo": geo}))[0]
            for r, j in enumerate(part):
                probs[j] = prob[r, : len(enc[j][0])]
        for j in todo:
            p = probs[j]
            read = p[:, 1] if p.ndim == 2 else None
            p = p[:, 0] if p.ndim == 2 else p
            start = None
            for i, v in enumerate(list(p) + [0.0]):
                if v >= self.threshold and start is None:
                    start = i
                elif v < self.threshold and start is not None:
                    if read is None or read[start:i].mean() >= self.read_threshold:
                        out[j].append((start, i))
                    start = None
        return out


class WebSpanImgTagger(SpanImgTagger):
    def __init__(self, tagger: SpanImgTagger):
        self.__dict__.update(vars(tagger))

    async def spans(self, crops: list, batch: int = 64) -> list[list[tuple[int, int]]]:
        out: list = [[] for _ in crops]
        for idx in width_batches([c.shape[1] for c in crops], batch):
            arr, widths = pad_batch([crops[j] for j in idx])
            prob = (await self.sess.run(None, {"x": arr, "widths": widths}))[0]
            for k, j in enumerate(idx):
                n = crops[j].shape[1] // self.stride
                out[j] = [
                    (a * self.stride, b * self.stride) for a, b in self.runs(prob[k][:n])
                ]
        return out
