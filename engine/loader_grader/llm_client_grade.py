import os
import json
import re
import time
from typing import List, Dict, Optional, Tuple
import random
from openai import OpenAI



class Client:
    """
    Client for Gemini 2.5 Flash API via CursorAI.
    """

    CURSOR_API_KEY = ""
    CURSOR_BASE_URL = "https://api.cursorai.art/v1/"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: str = "gpt-5-mini"
    ):
        self.api_key = api_key or self.CURSOR_API_KEY
        self.base_url = base_url or self.CURSOR_BASE_URL
        self.model_name = model_name

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

        self.requests_per_minute = 60
        self.last_request_time = 0
        self.min_request_interval = 60.0 / self.requests_per_minute

    def _rate_limit(self):
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < self.min_request_interval:
            time.sleep(self.min_request_interval - time_since_last)

        self.last_request_time = time.time()

    def case_grading(self, case_vignette: str, max_retries: int = 5) -> dict:
        prompt = self._build_grading_prompt(case_vignette)

        for attempt in range(max_retries):
            try:
                self._rate_limit()

                resp = self.client.chat.completions.create( # type: ignore[]
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=6000,
                    reasoning_effort="low",
                    stream=False
                )


                data = json.loads(resp.choices[0].message.content)
                return data

            except Exception as e:
                error_str = str(e).lower()
                if ("429" in error_str) or ("timeout" in error_str):
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        print(f"Warning: grading failed ({attempt+1}/{max_retries}), retry in {wait_time}s: {e}")
                        time.sleep(wait_time)
                        continue
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"Warning: grading failed ({attempt+1}/{max_retries}), retry in {wait_time}s: {e}")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"LLM grading failed after {max_retries} attempts: {e}") from e

    def _build_grading_prompt(self, vignette: str) -> str:
        return (
            "You are a clinical vignette quality filter.\n"
            "Goal: grade vignette quality for symptom extraction and knowledge-base updating. Do it fast, no exceeding analysis.\n\n"
            "Rules:\n"
            "- Translate any non-English text in the case to English first.\n"
            "- Extract ONLY explicitly stated symptoms.\n"
            "- Only match POSITIVE findings (ignore 'no fever', 'without rash', etc.).\n"
            "- Only flag contradiction if BOTH values are explicitly present in the vignette. Do not infer missing vitals. Quote the conflicting snippets."
            "- Gate A: >=3 distinct symptoms, else UNCERTAIN.\n"
            "- Gate B: >=1 NON-GENERIC symptom (not just fever/fatigue/headache/nausea etc.), else UNCERTAIN.\n"
            "- Gate C: No vague statements;"
            "- Gate D: No implausible numbers;"
            "- Red flags (any -> LOW): contradiction; multiple implausible/extreme numbers or inconsistent units.\n"
            "- If Gates pass and no red flag: HIGH.\n"
            "- Think briefly.\n"
            "- Output ONLY valid JSON; no extra text. If unsure, be conservative.\n\n"
            "JSON schema:\n"
            "{\n"
            "  \"count\": 0,\n"
            "  \"terms\": [],\n"
            "  \"specific\": [],\n"
            "  \"moderate\": [],\n"
            "  \"generic\": [],\n"
            "  \"flags\": {\"contradiction\": false, \"implausible_values\": false},\n"
            "  \"grade\": \"HIGH\"|\"UNCERTAIN\"|\"LOW\",\n"
            "  \"why\": []\n"
            "}\n\n"
            "Here is the vignette:\n"
            f"{vignette}\n"
        )
