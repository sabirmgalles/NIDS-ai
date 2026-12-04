"""Moteur de prévention (IPS) : bloque une IP après plusieurs détections confiantes dans une fenêtre.

Par défaut DRY-RUN : on génère seulement la règle iptables. Le mode "enforce" (NIDS_ENFORCE=1)
exécute réellement la commande (root / NET_ADMIN requis). Les IP sont validées avec `ipaddress`
et la commande est passée en liste (pas de shell) -> pas d'injection de commande.
"""
from __future__ import annotations

import ipaddress
import subprocess
import threading
import time
from collections import defaultdict, deque

WHITELIST = [ipaddress.ip_network(n) for n in ("127.0.0.0/8", "10.0.0.0/8", "192.168.0.0/16")]


class PreventionEngine:
    def __init__(self, threshold=0.90, hits=3, window_s=30.0, ttl_s=120.0, enforce=False, max_audit=200):
        self.threshold, self.hits, self.window_s, self.ttl_s = threshold, hits, window_s, ttl_s
        self.enforce = enforce
        self._hits = defaultdict(deque)
        self._blocks = {}
        self._audit = deque(maxlen=max_audit)
        self._lock = threading.Lock()

    @staticmethod
    def _rule(ip, add=True):
        return ["iptables", "-A" if add else "-D", "INPUT", "-s", ip, "-j", "DROP"]

    def _exec(self, cmd):
        if not self.enforce:
            return False
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=3)
            return True
        except Exception:
            return False

    def evaluate(self, ip, label, confidence, now=None):
        """Retourne l'action : allowed | observed | blocked | already_blocked | whitelisted."""
        now = now if now is not None else time.time()
        if label == "Normal":
            return "allowed"
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return "observed"
        with self._lock:
            if any(addr in n for n in WHITELIST):
                return "whitelisted"
            if ip in self._blocks:
                return "already_blocked"
            if confidence < self.threshold:
                return "observed"
            dq = self._hits[ip]
            dq.append(now)
            while dq and now - dq[0] > self.window_s:
                dq.popleft()
            if len(dq) < self.hits:
                return "observed"
            cmd = self._rule(ip)
            executed = self._exec(cmd)
            self._blocks[ip] = {"ip": ip, "reason": label, "confidence": round(float(confidence), 4),
                                "blocked_at": now, "expires_at": now + self.ttl_s,
                                "rule": " ".join(cmd), "executed": executed}
            self._audit.appendleft({"ts": now, "event": "block", "ip": ip, "reason": label})
            self._hits.pop(ip, None)
            return "blocked"

    def unblock(self, ip, reason="manuel"):
        with self._lock:
            b = self._blocks.pop(ip, None)
            if not b:
                return False
            self._exec(self._rule(ip, add=False))
            self._audit.appendleft({"ts": time.time(), "event": "unblock", "ip": ip, "reason": reason})
            return True

    def reset(self):
        for ip in list(self._blocks):
            self.unblock(ip, "réinitialisation")
        with self._lock:
            self._hits.clear()

    def sweep(self, now=None):
        now = now if now is not None else time.time()
        for ip in [i for i, b in list(self._blocks.items()) if b["expires_at"] <= now]:
            self.unblock(ip, "expiration TTL")

    def active_blocks(self, now=None):
        now = now if now is not None else time.time()
        with self._lock:
            return [{**b, "expires_in_s": max(0.0, b["expires_at"] - now)} for b in self._blocks.values()]

    def audit_log(self, n=30):
        with self._lock:
            return list(self._audit)[:n]
