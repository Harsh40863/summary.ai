import sys
from pathlib import Path
from dotenv import load_dotenv

_think_dir = Path(__file__).resolve().parent
_backend_dir = _think_dir.parent
_summary_ai_dir = _backend_dir / "summary.ai"
for _p in (str(_backend_dir), str(_summary_ai_dir)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

load_dotenv(_think_dir / ".env")
load_dotenv(_backend_dir / ".env")

from rag.google_genai import call_gemini


def generate_report(topic: str, research: str) -> str:
    """Write a structured research report using Google Gemini."""
    system = "You are an expert research writer. Write clear, structured and insightful reports."
    prompt = f"""Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""
    return call_gemini(prompt, system=system, temperature=0.2)


def review_report(topic: str, report: str) -> str:
    """Critically review the generated research report using Google Gemini."""
    system = (
        "You are an expert research critic. Carefully evaluate the research report "
        "for factual accuracy, completeness, clarity, logical consistency, and quality of sources."
    )
    prompt = f"""Critically review the research report below.

Topic: {topic}

Research Report:
{report}

Evaluate the report for:
- Factual accuracy
- Missing or important information
- Logical consistency
- Quality and reliability of sources
- Clarity and structure
- Unsupported or potentially misleading claims

Provide specific corrections and improvements where necessary.

Be detailed, objective and professional."""
    return call_gemini(prompt, system=system, temperature=0.0)
