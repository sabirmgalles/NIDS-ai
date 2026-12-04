"""Moteur temps réel : source de flux -> prétraitement -> inférence ONNX par micro-batch ->
prévention -> diffusion WebSocket. Un seul processus, une seule boucle asyncio."""
from __future__ import annotations

import asyncio
import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLASSES, FEATURES, Preprocessor, find_test_file, load_nsl_kdd
from .model import OnnxClassifier
from .prevention import PreventionEngine

TICK_S = 0.1
DEFAULT_SOURCE = "NSL-KDD KDDTest+ (jeu par défaut)"
ATTACKERS = [f"203.0.113.{i}" for i in range(2, 22)] + [f"198.51.100.{i}" for i in range(2, 12)]


def _sim_ip(i: int, attack: bool) -> str:
    """NSL-KDD ne contient AUCUNE adresse IP : on en simule de façon déterministe (démo de la prévention)."""
    if attack:
        return ATTACKERS[(i * 7919) % len(ATTACKERS)]
    return f"10.0.{i % 4}.{10 + (i * 31) % 200}"


class Engine:
    def __init__(self, models_dir="models", data_dir=None, rate=20, enforce=False, seed=7):
        md = Path(models_dir)
        self.pre = Preprocessor.load(md / "preprocessor.json")
        self.clf = OnnxClassifier(md / "nids.onnx")
        if self.clf.n_features != self.pre.n_features:
            raise RuntimeError(f"modèle attend {self.clf.n_features} features, préprocesseur en produit {self.pre.n_features}")
        self.metrics = json.loads((md / "metrics.json").read_text()) if (md / "metrics.json").exists() else {}
        df = load_nsl_kdd(find_test_file(data_dir))
        self.default_replay = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        self.replay = self.default_replay
        self.source_name, self.loop, self.finished = DEFAULT_SOURCE, True, False
        self.prevention = PreventionEngine(enforce=enforce)

        self.rate, self.paused = int(rate), False
        self._cursor = 0
        self._seq = 0
        self.t0 = time.time()
        self.total = self.alerts = self.truth_n = self.truth_ok = 0
        self.class_counts = Counter()
        self.recent = deque(maxlen=80)
        self.lat_ms = deque(maxlen=600)                       # latence par flux (ms)
        self.series = deque(maxlen=60)                        # [flux, alertes] par seconde
        self._sec_bucket = [0, 0]
        self.subs: set[asyncio.Queue] = set()
        self._task: asyncio.Task | None = None

    # ------------------------------------------------------------------ cœur : traiter un lot
    def process(self, df: pd.DataFrame, base_index: int = 0) -> list[dict]:
        t = time.perf_counter()
        proba = self.clf.predict_proba(self.pre.transform(df))
        per_flow_ms = (time.perf_counter() - t) * 1000 / max(1, len(df))
        pred = proba.argmax(1)
        now = time.time()
        has_truth = "family" in df.columns
        events = []
        for k, (row, p) in enumerate(zip(df.itertuples(index=False), pred)):
            label, conf = CLASSES[p], float(proba[k, p])
            attack = label != "Normal"
            given_ip = getattr(row, "src_ip", None) if "src_ip" in df.columns else None
            ip = given_ip if isinstance(given_ip, str) and given_ip else _sim_ip(base_index + k, attack)
            action = self.prevention.evaluate(ip, label, conf, now)
            ev = {"id": self._seq, "ts": now, "src_ip": ip, "protocol": row.protocol_type, "service": row.service,
                  "flag": row.flag, "label": label, "confidence": round(conf, 4), "is_attack": attack,
                  "action": action, "latency_ms": round(per_flow_ms, 4)}
            truth = row.family if has_truth else None
            if isinstance(truth, str):
                ev.update(true_label=truth, correct=bool(truth == label))
                self.truth_n += 1
                self.truth_ok += int(truth == label)
            self._seq += 1
            self.total += 1
            self.alerts += int(attack)
            self._sec_bucket[0] += 1
            self._sec_bucket[1] += int(attack)
            self.class_counts[label] += 1
            self.lat_ms.append(per_flow_ms)
            events.append(ev)
        self.recent.extend(events)
        return events

    def ingest(self, records: list[dict]) -> list[dict]:
        """Flux réels (capteur / API) : dicts avec les 41 features NSL-KDD (+ src_ip optionnel)."""
        df = pd.DataFrame(records)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"features manquantes : {missing[:5]}{'…' if len(missing) > 5 else ''}")
        events = self.process(df, base_index=self._seq)
        self._publish({"type": "events", "events": events})
        return events

    # ------------------------------------------------------------------ boucle temps réel
    async def run(self):
        next_t, last_stats, acc = time.perf_counter(), time.perf_counter(), 0.0
        while True:
            next_t += TICK_S
            await asyncio.sleep(max(0.0, next_t - time.perf_counter()))
            if time.perf_counter() - next_t > 1.0:            # grosse dérive (process suspendu) : on resynchronise
                next_t = time.perf_counter()
            if not self.paused:
                acc += self.rate * TICK_S
                n = int(acc)
                acc -= n
                if n and not self.loop:
                    n = min(n, len(self.replay) - self._cursor)
                    if n <= 0:                                # fichier importé entièrement rejoué
                        n, acc, self.finished, self.paused = 0, 0.0, True, True
                if n:
                    idx = (self._cursor + np.arange(n)) % len(self.replay)
                    events = self.process(self.replay.iloc[idx], base_index=self._cursor)
                    self._cursor += n
                    self._publish({"type": "events", "events": events})
            if time.perf_counter() - last_stats >= 1.0:
                last_stats = time.perf_counter()
                self.series.append(self._sec_bucket)
                self._sec_bucket = [0, 0]
                self.prevention.sweep()
                self._publish({"type": "stats", "stats": self.stats(), "blocks": self.prevention.active_blocks()})

    # ------------------------------------------------------------------ sources importées
    def reset_stats(self):
        self.total = self.alerts = self.truth_n = self.truth_ok = 0
        self.class_counts.clear(); self.recent.clear(); self.lat_ms.clear(); self.series.clear()
        self._sec_bucket = [0, 0]
        self.prevention.reset()

    def set_source(self, df, name, loop=False):
        self.replay, self._cursor = df.reset_index(drop=True), 0
        self.source_name, self.loop, self.finished, self.paused = name, loop, False, False
        self.reset_stats()
        self._publish({"type": "reset"})

    def reset_source(self):
        self.set_source(self.default_replay, DEFAULT_SOURCE, loop=True)

    def evaluate_batch(self, df) -> dict:
        """Analyse rapide d'un fichier entier (sans effet de bord : pas de blocage, pas de compteurs live)."""
        t = time.perf_counter()
        parts = [self.clf.predict_proba(self.pre.transform(df.iloc[i:i + 2000])) for i in range(0, len(df), 2000)]
        proba = np.concatenate(parts)
        pred = proba.argmax(1)
        dt = max(time.perf_counter() - t, 1e-9)
        out = {"rows": len(df), "seconds": round(dt, 3), "flows_per_s": int(len(df) / dt), "classes": CLASSES,
               "predicted": {c: int((pred == i).sum()) for i, c in enumerate(CLASSES)},
               "attacks_detected": int((pred != 0).sum()), "mean_confidence": round(float(proba.max(1).mean()), 4)}
        if "family" in df.columns:
            fam = df["family"].map({c: i for i, c in enumerate(CLASSES)})
            ok = fam.notna().to_numpy()
            if ok.any():
                y, p = fam[ok].astype(int).to_numpy(), pred[ok]
                cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
                np.add.at(cm, (y, p), 1)
                normal = y == 0
                out.update(labeled_rows=int(ok.sum()), accuracy=round(float((y == p).mean()), 4),
                           false_positive_rate=round(float((p[normal] != 0).mean()), 4) if normal.any() else None,
                           detection_rate=round(float((p[~normal] != 0).mean()), 4) if (~normal).any() else None,
                           confusion_matrix=cm.tolist(),
                           per_class_recall={c: (round(float(cm[i, i] / cm[i].sum()), 4) if cm[i].sum() else None)
                                             for i, c in enumerate(CLASSES)})
        return out

    def start(self):
        self._task = asyncio.create_task(self.run())

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    # ------------------------------------------------------------------ pub/sub (avec contre-pression)
    def subscribe(self) -> asyncio.Queue:
        q = asyncio.Queue(maxsize=200)
        self.subs.add(q)
        return q

    def unsubscribe(self, q):
        self.subs.discard(q)

    def _publish(self, msg):
        for q in list(self.subs):
            if q.full():                                     # client lent : on jette le plus ancien, jamais de blocage
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(msg)

    # ------------------------------------------------------------------ état
    def stats(self) -> dict:
        lat = np.fromiter(self.lat_ms, dtype=float) if self.lat_ms else np.zeros(1)
        last5 = list(self.series)[-5:]
        return {
            "uptime_s": round(time.time() - self.t0, 1), "total": self.total, "alerts": self.alerts,
            "rate_target": self.rate, "paused": self.paused,
            "flows_per_s": round(sum(s[0] for s in last5) / max(1, len(last5)), 1),
            "alerts_per_s": round(sum(s[1] for s in last5) / max(1, len(last5)), 1),
            "series": list(self.series), "class_counts": dict(self.class_counts),
            "live_accuracy": round(self.truth_ok / self.truth_n, 4) if self.truth_n else None,
            "latency_ms_p50": round(float(np.percentile(lat, 50)), 4),
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 4),
            "clients": len(self.subs), "blocked": len(self.prevention.active_blocks()),
            "enforce": self.prevention.enforce,
            "source_name": self.source_name, "source_total": len(self.replay), "loop": self.loop,
            "progress": round(min(1.0, self._cursor / max(1, len(self.replay))), 4), "finished": self.finished,
        }

    def snapshot(self) -> dict:
        return {"type": "hello", "classes": CLASSES, "metrics": self.metrics, "stats": self.stats(),
                "blocks": self.prevention.active_blocks(), "recent": list(self.recent)[-40:]}
