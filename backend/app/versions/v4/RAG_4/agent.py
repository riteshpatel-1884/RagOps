"""v4 agent: exposes ask(question) -> dict (used by main.py and the evaluation runner).
The generator (xAI Grok) is chosen from VERSIONS["v4"]["generator"] in toolkit/config.py."""
from app.versions.toolkit.rag_core import make_ask

from .indexing import pipeline

ask = make_ask(pipeline)