"""Model service used by the API, the UI, the drift reference builder and tests.

Loads the Phase-1 artifacts produced by the DVC pipeline (`models/baseline`, `models/charlm`):
  * the decision model (PRIMARY_MODEL, default `baseline`: best test ROC-AUC/F1 in Phase 1,
    4 MB, <1 ms per domain on CPU),
  * the generative char-LM, always loaded: its log-perplexity is reported for every request,
    gives per-character explanations, and is the main signal for drift monitoring.
The registered CANINE-LoRA model (MLflow Registry, Staging) stays available for offline/batch use;
it needs ~530 MB of base weights and ~45 ms per domain, too heavy for a free-tier CPU container.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from src.data.preprocess import domain_to_text
from src.monitoring.features import text_features

MAX_DOMAIN_LEN = 253
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*://")
_VALID = re.compile(r"^[a-z0-9._-]+$")


class InvalidDomain(ValueError):
    pass


def normalise_domain(raw: str) -> str:
    """'HTTPS://Mail.Example.com:443/path?q=1' -> 'mail.example.com'."""
    d = str(raw).strip().lower()
    d = _SCHEME.sub("", d)
    d = d.split("/")[0].split("?")[0].split("#")[0]
    d = d.rsplit("@", 1)[-1].split(":")[0].strip(".")
    if not d:
        raise InvalidDomain("empty domain")
    if len(d) > MAX_DOMAIN_LEN:
        raise InvalidDomain(f"domain longer than {MAX_DOMAIN_LEN} characters")
    if not _VALID.match(d):
        raise InvalidDomain("domain may only contain a-z, 0-9, '.', '-' and '_'")
    return d


def risk_label(prob: float, thresholds: tuple[float, float]) -> str:
    lo, hi = thresholds
    return "Low" if prob < lo else ("Medium" if prob < hi else "High")


@dataclass
class ModelService:
    model_dir: Path
    primary: str = "baseline"
    risk_thresholds: tuple[float, float] = (0.5, 0.85)
    loaded: dict[str, dict] = field(default_factory=dict)
    load_errors: dict[str, str] = field(default_factory=dict)
    loaded_at: float = field(default_factory=time.time)

    @classmethod
    def from_env(cls) -> ModelService:
        svc = cls(
            model_dir=Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[2] / "models")),
            primary=os.environ.get("PRIMARY_MODEL", "baseline"),
            risk_thresholds=tuple(float(x) for x in os.environ.get("RISK_THRESHOLDS", "0.5,0.85").split(",")),
        )
        svc.load()
        return svc

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        try:
            bundle = joblib.load(self.model_dir / "baseline" / "model.joblib")
            self.loaded["baseline"] = {"pipeline": bundle["pipeline"], "threshold": float(bundle["threshold"])}
        except Exception as e:  # noqa: BLE001
            self.load_errors["baseline"] = repr(e)
        try:
            from src.models.charlm import load_checkpoint

            model, calib, thr_prob = load_checkpoint(self.model_dir / "charlm" / "model.pt", "cpu")
            self.loaded["charlm"] = {"model": model, "calib": calib, "threshold": float(thr_prob)}
        except Exception as e:  # noqa: BLE001
            self.load_errors["charlm"] = repr(e)
        if self.primary not in self.loaded and self.loaded:
            self.load_errors["primary"] = f"{self.primary} unavailable, falling back to {next(iter(self.loaded))}"
            self.primary = next(iter(self.loaded))

    @property
    def ready(self) -> bool:
        return self.primary in self.loaded

    # --------------------------------------------------------------- inference
    def predict(self, domains: list[str], explain: bool = True) -> list[dict]:
        if not self.ready:
            raise RuntimeError(f"no model loaded: {self.load_errors}")
        norm = [normalise_domain(d) for d in domains]
        texts = [domain_to_text(d) or d for d in norm]
        scores: dict[str, np.ndarray] = {}
        lm_scores = None
        if "baseline" in self.loaded:
            scores["baseline"] = self.loaded["baseline"]["pipeline"].predict_proba(texts)[:, 1]
        if "charlm" in self.loaded:
            from src.models.charlm import score_texts

            lm = self.loaded["charlm"]
            lm_scores = score_texts(lm["model"], texts, "cpu")
            scores["charlm"] = lm["calib"](lm_scores)
        thr = self.loaded[self.primary]["threshold"]
        out = []
        for i, (raw, dom, text) in enumerate(zip(domains, norm, texts, strict=False)):
            prob = float(scores[self.primary][i])
            rec = {
                "domain": raw,
                "normalised_domain": dom,
                "text": text,
                "dga_probability": round(prob, 6),
                "is_dga": bool(prob >= thr),
                "risk": risk_label(prob, self.risk_thresholds),
                "model": self.primary,
                "model_scores": {k: round(float(v[i]), 6) for k, v in scores.items()},
                "lm_log_perplexity": None if lm_scores is None else round(float(lm_scores[i]), 4),
            }
            if explain and "charlm" in self.loaded:
                rec["char_surprise"] = self.char_surprise(text)
            out.append(rec)
        return out

    def char_surprise(self, text: str) -> list[dict]:
        from src.models.charlm import char_surprise

        pairs = char_surprise(self.loaded["charlm"]["model"], text)
        return [{"char": c, "surprise": round(s, 3)} for c, s in pairs]

    @staticmethod
    def monitoring_row(pred: dict) -> dict:
        row = text_features(pred["text"])
        row["lm_log_perplexity"] = pred["lm_log_perplexity"] if pred["lm_log_perplexity"] is not None else np.nan
        row["dga_probability"] = pred["dga_probability"]
        return row

    def info(self) -> dict:
        return {
            "primary_model": self.primary,
            "models_loaded": sorted(self.loaded),
            "thresholds": {k: v["threshold"] for k, v in self.loaded.items()},
            "risk_thresholds": list(self.risk_thresholds),
            "load_errors": self.load_errors,
            "model_dir": str(self.model_dir),
        }
