"""
LLM client for symptom extraction and matching via CursorAI.

Single-step approach:
  The LLM receives the case vignette, disease name, and the full candidate list.
  It extracts positive clinical findings, maps each to the best-matching
  candidate, and returns confirmed matches by name.

Symptom candidates are identified by their normalised name (no codes).
"""

import os
import json
import re
import time
from typing import Dict, List, Optional, Set
from openai import OpenAI


class GeminiClient:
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

    def match_symptoms_direct(
        self,
        case_vignette: str,
        disease_name: str,
        symptom_candidates: List[Dict[str, str]],
        max_retries: int = 3
    ) -> List[Dict]:
        """
        Extract symptoms from the case vignette and match them against KG candidates
        in a single LLM call.

        Args:
            case_vignette:      Clinical case text (may be Chinese).
            disease_name:       Disease name used as context.
            symptom_candidates: KG candidates to match against:
                                [{"name": "weight_loss"}, ...]
            max_retries:        Max retry attempts on transient errors.

        Returns:
            Deduplicated list of matched KG candidates:
            [{"name": "weight_loss", "confidence": 1.0, "evidence": "..."}, ...]
        """
        prompt = self._build_prompt(case_vignette, disease_name, symptom_candidates)

        for attempt in range(max_retries):
            try:
                self._rate_limit()

                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=3000,
                    stream=False
                )

                content = response.choices[0].message.content or ""
                return self._parse_response(content)

            except Exception as e:
                error_str = str(e)
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) * 2 if "429" in error_str or "timeout" in error_str.lower() else 2 ** attempt
                    print(f"  Warning: LLM call failed (attempt {attempt + 1}/{max_retries}), retrying in {wait_time}s: {e}")
                    time.sleep(wait_time)
                else:
                    raise Exception(f"Symptom extraction failed after {max_retries} attempts: {e}")

        return []

    def _build_prompt(
        self,
        case_vignette: str,
        disease_name: str,
        symptom_candidates: List[Dict[str, str]],
    ) -> str:
        """Build a single-step extraction + matching prompt.

        The candidate list uses normalised names as identifiers so the LLM
        can return them directly in its JSON output.
        """
        candidate_lines = "\n".join(
            f'  {i + 1}. {c["name"]}'
            for i, c in enumerate(symptom_candidates)
        )

        prompt = (
            f"You are analyzing a clinical case for disease: {disease_name}\n\n"
            "TASK: Identify which symptoms from the candidate list are present in the case vignette.\n\n"
            "CASE VIGNETTE:\n"
            f"{case_vignette}\n\n"
            "CANDIDATE SYMPTOMS (normalised names):\n"
            f"{candidate_lines}\n"
            "INSTRUCTIONS:\n"
            "1. Translate any non-English text in the case to English first.\n"
            "2. For EACH candidate symptom, determine if it is present in the case.\n"
            "3. Consider synonyms and paraphrases (e.g., 'high fever' matches 'fever', 'enlarged lymph nodes' matches 'lymphadenopathy').\n"
            "4. Only match POSITIVE findings (ignore 'no fever', 'without rash', etc.).\n"
            "5. Assign a confidence score (0-1) based on how clearly the symptom is described.\n"
            "6. Return ONLY a JSON array of present symptoms (do not include absent symptoms).\n"
            "7. Use the EXACT normalised name from the candidate list in your response.\n\n"
            "OUTPUT FORMAT (JSON only, no markdown):\n"
            "[\n"
            '  {"name": "weight_loss", "confidence": 0.95, "evidence": "losing weight without trying"},\n'
            '  {"name": "tachycardia", "confidence": 0.88, "evidence": "fast heartbeat"}\n'
            "]\n\n"
            "JSON OUTPUT:"
        )
        return prompt

    def _parse_response(self, response_text: str) -> List[Dict]:
        """Parse the LLM response into a list of matched candidates.

        Strips markdown fencing, extracts the JSON array, deduplicates by name,
        and returns results in the format expected by the extractor.
        """
        text = response_text.strip()

        # Strip markdown fences
        for prefix in ("```json", "```"):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        # Extract outermost JSON array
        m = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if m:
            text = m.group(0)

        try:
            data = json.loads(text)
            if not isinstance(data, list):
                return []

            seen: Set[str] = set()
            results: List[Dict] = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                name = item.get("name", "").strip()
                if not name or name in seen:
                    continue
                seen.add(name)
                results.append({
                    "name":       name,
                    "confidence": 1.0,
                    "evidence":   item.get("evidence", ""),
                })
            return results

        except json.JSONDecodeError as e:
            try:
                import datetime
                base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                log_dir = os.path.join(base_dir, "logs")
                os.makedirs(log_dir, exist_ok=True)
                fname = os.path.join(
                    log_dir,
                    f"llm_extraction_fail_{datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.txt",
                )
                with open(fname, "w", encoding="utf-8") as fh:
                    fh.write(f"Parse error: {e}\n\nRaw response:\n{text}\n")
            except Exception:
                pass
            return []


if __name__ == "__main__":
    print("Testing symptom extraction...")
    print("For comprehensive testing, please use: python test_direct_matching.py")
