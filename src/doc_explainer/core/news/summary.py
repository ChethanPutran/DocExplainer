"""The few sentences of an issue: one request, and what of its answer can be kept."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

PAPERS, ABSTRACT, SENTENCES, LONGEST = 15, 900, 4, 400
SYSTEM = ("You tell a student of machine learning what the most discussed new papers of a few days were about. You know the papers only from the titles and abstracts you are given: "
          "use nothing else. Plain words, short sentences, no praise, no advice, no words such as breakthrough or revolutionary. Answer with JSON only.")
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_MARK = re.compile(r"\s*[\[(]?\bP\d+\b(?:\s*(?:,|and|&)\s*P\d+\b)*[\])]?")


def prompt(papers: Sequence[Mapping[str, Any]], chosen: Sequence[str], language: str) -> str:
    listed = "\n\n".join(f"P{n}: {p['title']}\n{p['abstract'][:ABSTRACT]}" for n, p in enumerate(papers, 1))
    ask = ", ".join(f"P{n}" for n, p in enumerate(papers, 1) if p["arxiv_id"] in chosen)
    return (f"THE PAPERS, the most discussed first\n\n{listed}\n\n"
            "Write as you would tell a friend. Your reader knows neural networks, but none of these lines of work, and has two minutes. Every technical term needs a few plain words that say what it is, or is left out. "
            "No list of methods.\n"
            "summary: three sentences, four at most. Each is about one problem that two or more of these papers work on: say in at most 35 words why it is a problem and the one idea they share, not what each of them does. A single paper only if it stands out. "
            "papers lists the papers the sentence is about; do not write P1 or a title in the sentence. The style, for other papers: \"Long texts are expensive for language models, because each "
            "word is compared with every other one; several papers keep a short running summary of the past instead.\"\n"
            f"why: for each of {ask} two complete, friendly sentences of 10 to 20 words each. The first is the problem in everyday words, the second what this paper does differently. Say what a thing does instead of "
            "its technical name: not \"a frozen policy\" but \"a robot controller that is not trained again\", not \"latent prediction\" but \"guessing the missing part in the network's own terms\". "
            "The style: \"Robots that learned with one camera fail with another. This one learns from how the objects move rather than from the picture.\"\n"
            'Shape: {"summary": [{"text": "...", "papers": ["P1", "P4"]}], "why": {"P1": "..."}}'
            + (f"\nWrite the texts in {language}. Names and technical terms may stay as they are." if language else ""))


def _numbers(text: str) -> set:
    out = set()
    for n in _NUMBER.findall(text):
        n = n.replace(",", "")
        out.add((n.rstrip("0").rstrip(".") if "." in n else n).lstrip("0") or "0")
    return out


def _sentence(value: Any, papers: Sequence[Mapping[str, Any]]) -> str:
    """Empty when it holds a number that none of its papers has."""
    text = " ".join(_MARK.sub("", value).split()) if isinstance(value, str) else ""
    given = " ".join(f"{p['title']} {p['abstract'][:ABSTRACT]}" for p in papers)
    return text[:LONGEST] if text and _numbers(text) <= _numbers(given) else ""


def read(answer: Mapping[str, Any], papers: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """(sentences with the papers they are about, arXiv id -> what the paper does)."""
    by_name = {f"P{n}": p for n, p in enumerate(papers, 1)}
    sentences = []
    given = answer.get("summary")
    for s in given if isinstance(given, list) else []:
        names = s.get("papers") if isinstance(s, dict) else None
        about = [by_name[n] for n in dict.fromkeys(map(str, names if isinstance(names, list) else [])) if n in by_name]
        text = _sentence(s.get("text"), about) if about else ""             # without a paper of the list nobody can check it
        if text:
            sentences.append({"text": text, "papers": [p["arxiv_id"] for p in about]})
    why = answer.get("why")
    whys = {by_name[n]["arxiv_id"]: _sentence(v, [by_name[n]]) for n, v in (why.items() if isinstance(why, dict) else ()) if n in by_name}
    return sentences[:SENTENCES], {i: t for i, t in whys.items() if t}
