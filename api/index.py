"""Vercel serverless entrypoint for the Spam Classifier REST API.

Vercel cannot run the Streamlit dashboard (it needs a long-lived process and
WebSockets), but the FastAPI service in ``src/api.py`` runs fine as a Python
serverless function. This module exposes that same app.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Serverless filesystems are read-only outside /tmp, so the NLTK corpora listed
# in nltk.txt cannot be downloaded at runtime. ``transform_text`` removes all
# punctuation and digits before tokenizing, so a plain whitespace split yields
# the same tokens as Punkt for this pipeline.
import nltk
import nltk.tokenize

nltk.word_tokenize = lambda text, **kwargs: text.split()
nltk.tokenize.sent_tokenize = lambda text, **kwargs: [
    part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part
]

from src.api import app  # noqa: E402

# The ASGI app is picked up by Vercel's Python runtime.
