"""Constraint-feedback candidate proposer with optional Gemini/OpenAI providers."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Iterable

import numpy as np

from .design_space import DesignConfig, DesignSpace


class ConstraintFeedbackLLMAgent:
    def __init__(self, design_space: DesignSpace, provider: str = "heuristic_sim",
                 model: str | None = None, timeout: float = 20.0) -> None:
        self.design_space = design_space
        self.provider = provider
        self.model = model
        self.timeout = timeout

    def build_structured_prompt(self, top_valid_history: list[dict[str, Any]],
                                recent_violations: list[tuple[dict[str, Any], str]]) -> str:
        payload = {"instruksi": "Usulkan satu konfigurasi tiling yang valid dan efisien.",
                   "dimensi": {"M": self.design_space.M, "N": self.design_space.N,
                               "K": self.design_space.K},
                   "top_5_valid_history": top_valid_history[-5:],
                   "last_5_constraint_violations": [
                       {"config": c, "error_reason": e} for c, e in recent_violations[-5:]],
                   "schema": {"TM1": "int", "TN1": "int", "TK1": "int", "TM2": "int",
                              "TN2": "int", "TK2": "int", "loop_order": "MNK|MKN|NMK|NKM|KMN|KNM",
                              "PX": "int", "PY": "int", "B_L1_bytes": "int", "B_L2_kb": "int"}}
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _heuristic(self, rng: np.random.Generator,
                   violations: list[tuple[dict[str, Any], str]]) -> DesignConfig:
        # Repair by sampling factor-consistent points, biasing toward larger buffers
        # after memory-overflow feedback and smaller temporal tiles after RF overflow.
        for _ in range(80):
            candidate = self.design_space.sample(rng)
            tags = "|".join(reason for _, reason in violations[-5:])
            if "L1_RF_OVERFLOW" in tags and candidate.B_L1_bytes < 512:
                continue
            if "L2_SRAM_OVERFLOW" in tags and candidate.B_L2_kb < 256:
                continue
            if candidate.PX*candidate.PY > 1024:
                continue
            return candidate
        return self.design_space.sample(rng)

    def _request_json(self, prompt: str) -> dict[str, Any]:
        if self.provider == "gemini":
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY belum diatur")
            model = self.model or "gemini-2.0-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            body = {"contents": [{"parts": [{"text": prompt + "\nKeluarkan JSON konfigurasi saja."}]}],
                    "generationConfig": {"responseMimeType": "application/json"}}
            request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode())
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        if self.provider == "openai":
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY belum diatur")
            body = {"model": self.model or "gpt-4o-mini", "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}]}
            request = urllib.request.Request("https://api.openai.com/v1/chat/completions",
                data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
                "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode())
            return json.loads(raw["choices"][0]["message"]["content"])
        raise ValueError(f"Provider tidak dikenal: {self.provider}")

    def propose(self, rng: np.random.Generator,
                top_valid_history: list[dict[str, Any]],
                recent_violations: list[tuple[dict[str, Any], str]]) -> DesignConfig:
        if self.provider == "heuristic_sim":
            return self._heuristic(rng, recent_violations)
        prompt = self.build_structured_prompt(top_valid_history[-5:], recent_violations[-5:])
        try:
            data = self._request_json(prompt)
            candidate = DesignConfig.from_mapping(data)
            if not self.design_space.contains(candidate):
                raise ValueError("Konfigurasi LLM berada di luar domain desain")
            return candidate
        except (ValueError, KeyError, TypeError, urllib.error.URLError, TimeoutError, RuntimeError):
            # API failures are recoverable; retain the exact evaluation budget.
            return self._heuristic(rng, recent_violations)
