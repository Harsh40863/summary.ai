import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap

# Load .env
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-flash-latest",
]
_RETRYABLE_STATUS_CODES = {404, 429, 500, 502, 503, 504}


def _candidate_models():
    configured = (os.getenv("GEMINI_MODEL") or GEMINI_MODEL or "").strip()
    ordered = []
    if configured:
        ordered.append(configured)
    for model in _FALLBACK_MODELS:
        if model not in ordered:
            ordered.append(model)
    return ordered


@traceable(name="llm.gemini_call", run_type="llm")
def call_gemini(
    prompt: str,
    system: str = None,
    temperature: float = 0.3,
    max_output_tokens: int = 2048,
    timeout: int = 20,
) -> str:
    """Call Google Gemini REST API using x-goog-api-key header with fast model failover."""
    api_key = os.getenv("GOOGLE_API_KEY") or GOOGLE_API_KEY
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not configured")

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    last_error = "No Gemini models available"
    for model in _candidate_models():
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if response.status_code in _RETRYABLE_STATUS_CODES:
                last_error = f"Model {model} returned HTTP {response.status_code}"
                print(f"Gemini failover: {last_error}")
                time.sleep(0.4)
                continue
            if not response.ok:
                raise RuntimeError(f"Gemini model {model} returned HTTP {response.status_code}")

            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                last_error = f"Model {model} returned no candidates"
                continue
            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts).strip()
            if text:
                return text
            last_error = f"Model {model} returned empty content"
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last_error = f"Model {model} timed out or failed to connect ({type(e).__name__})"
            print(f"Gemini failover: {last_error}")
            continue
        except RuntimeError:
            raise
        except Exception as e:
            last_error = f"Model {model} error ({type(e).__name__})"
            print(f"Gemini failover: {last_error}")
            continue

    raise RuntimeError(f"All Gemini models failed: {last_error}")


@traceable(name="llm.gemini_generate", run_type="llm")
def generate_answer_with_google(query, summary, doc_name, action_type="search"):
    context = f"From document '{doc_name}':\n{summary}\n"

    if action_type == "think":
        prompt = (
            f"You are an expert analytical assistant. The user asked: '{query}'.\n\n"
            f"Using only the context provided below, perform a deep, comprehensive analysis. "
            f"Draw underlying insights, evaluate implications, and explain the 'why' and 'how'. "
            f"Structure your response beautifully with clear paragraphs and markdown bullet points to make it highly readable.\n\n"
            f"{context}\nAnswer:"
        )
    else:
        prompt = (
            f"You are an expert factual assistant. The user asked: '{query}'.\n\n"
            f"{context}\n"
            "RULES FOR MAXIMUM PRECISION & RECALL:\n"
            "1. STRICT GROUNDING: Rely ONLY on facts, numbers, and statements directly present in the context above. Never extrapolate or assume.\n"
            "2. OUT-OF-DOMAIN HANDLING: If the context does not contain information to answer the question, or if the question is unrelated, respond EXACTLY: 'Based on the provided documents, there is no relevant information available to answer this question.'\n"
            "3. FULL COVERAGE: Answer all parts of the user question thoroughly using every relevant metric, figure, entity, and detail.\n"
            "4. PARTIAL COVERAGE: If the context answers only part of the question, state the answered part completely and explicitly note that the remaining details are not available in the documents.\n\n"
            "Answer:"
        )

    try:
        return call_gemini(prompt, temperature=0.5, max_output_tokens=2048)
    except Exception as e:
        return f"Error generating response: {e}"
