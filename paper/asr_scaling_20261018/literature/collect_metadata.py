"""Verify known primary-source identifiers; this is retrieval, not search discovery.

Run with the research-agents interpreter. Discovery lives in the SearXNG ledger.
No credentials, model weights, or datasets are accessed.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


class Meta(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = {}

    def handle_starttag(self, tag, attrs):
        if tag != "meta":
            return
        d = dict(attrs)
        key = d.get("name", d.get("property", ""))
        if key:
            self.tags.setdefault(key, []).append(d.get("content", ""))


ARXIV = [
    ("gulati2020conformer", "2005.08100", "Conformer: Convolution-augmented Transformer for Speech Recognition", "Interspeech", 2020),
    ("rekesh2023fastconformer", "2305.05084", "Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition", "IEEE ASRU", 2023),
    ("noroozi2024streaming", "2312.17279", "Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition", "IEEE ICASSP", 2024),
    ("yu2021fastemit", "2010.11148", "FastEmit: Low-latency Streaming ASR with Sequence-level Emission Regularization", "IEEE ICASSP", 2021),
    ("mahadeokar2021alignment", "2011.03072", "Alignment Restricted Streaming Recurrent Neural Network Transducer", "IEEE SLT", 2021),
    ("shinohara2022minimum", "2211.02333", "Minimum Latency Training of Sequence Transducers for Streaming End-to-End Speech Recognition", "Interspeech", 2022),
    ("li2025delayedkd", "2505.22069", "Delayed-KD: Delayed Knowledge Distillation based CTC for Low-Latency Streaming ASR", "Interspeech", 2025),
    ("kurata2019guiding", "1904.08311", "Guiding CTC Posterior Spike Timings for Improved Posterior Fusion and Knowledge Distillation", "Interspeech", 2019),
    ("hinton2015distilling", "1503.02531", "Distilling the Knowledge in a Neural Network", "arXiv preprint", 2015),
    ("kim2016sequence", "1606.07947", "Sequence-Level Knowledge Distillation", "EMNLP", 2016),
    ("hu2022lora", "2106.09685", "LoRA: Low-Rank Adaptation of Large Language Models", "ICLR", 2022),
    ("park2019specaugment", "1904.08779", "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition", "Interspeech", 2019),
    ("moonshine2024", "2410.15608", "Moonshine: Speech Recognition for Live Transcription and Voice Commands", "arXiv preprint", 2024),
    ("radford2023whisper", "2212.04356", "Robust Speech Recognition via Large-Scale Weak Supervision", "ICML", 2023),
    ("zheng2025sap", "2507.22047", "The Interspeech 2025 Speech Accessibility Project Challenge", "Interspeech", 2025),
    ("tian2023peakfirst", "2211.03284", "Peak-First CTC: Reducing the Peak Latency of CTC Models by Applying Peak-First Regularization", "IEEE ICASSP", 2023),
    ("tian2023bayesrisk", "2210.07499", "Bayes risk CTC: Controllable CTC alignment in Sequence-to-Sequence tasks", "ICLR", 2023),
    ("qwen3asr2026", "2601.21337", "Qwen3-ASR Technical Report", "arXiv preprint", 2026),
    ("vyas2024soap", "2409.11321", "SOAP: Improving and Stabilizing Shampoo using Adam", "arXiv preprint", 2024),
]


def verify_arxiv(row):
    key, ident, expected, venue, year = row
    url = f"https://arxiv.org/abs/{ident}"
    now = datetime.now(timezone.utc).isoformat()
    try:
        with urlopen(Request(url, headers={"User-Agent": "ASR-literature-verification/1"}), timeout=25) as r:
            raw = r.read()
            status = r.status
        p = Meta(); p.feed(raw.decode("utf-8", errors="replace"))
        title = p.tags.get("citation_title", [""])[0]
        authors = p.tags.get("citation_author", [])
        if title.lower().strip() != expected.lower().strip() or not authors:
            raise ValueError(f"metadata mismatch or absent authors: {title!r}")
        return dict(key=key, source_type="research_paper", title=title, authors=authors,
                    year=year, venue=venue, url=url, arxiv=ident,
                    doi=f"10.48550/arXiv.{ident}", verification="primary_metadata_verified",
                    verified_utc=now, http_status=status, retrieved_page_sha256=hashlib.sha256(raw).hexdigest(),
                    publication_date=p.tags.get("citation_date", [None])[0],
                    paper_pdf=p.tags.get("citation_pdf_url", [None])[0])
    except Exception as e:
        return dict(key=key, title=expected, arxiv=ident, year=year, venue=venue, url=url,
                    verification="failed", error=f"{type(e).__name__}: {e}", verified_utc=now)


def main():
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(verify_arxiv, ARXIV))
    (ROOT / "arxiv_metadata.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    for d in results:
        print(d["key"], d["verification"], d.get("error", ""))


if __name__ == "__main__":
    main()
