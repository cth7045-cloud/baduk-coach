"""Extract structured Korean Go principles from 표준기력체계교과서(상/하) PDF pages via open-source Qwen2.5-VL OCR.

Because both textbook PDFs have corrupted ToUnicode CMaps, pages MUST be rendered to PNG
and parsed visually rather than via plain PDF text extraction.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import sys
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from baduk_coach.knowledge.textbook_kb import SKILL_LEVELS, TEXTBOOK_DOMAINS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EXTRACTION_PROMPT_KO = f"""당신은 한국기원 「표준기력체계교과서」 디지털 아카이브 구축 전문가입니다.
첨부된 교과서 1페이지 이미지를 정확히 읽고, 아래 JSON 스키마에 맞춰 **순수 JSON 객체 1개만** 출력하세요 (마크다운 코드블록 외 잡담 금지).

- `volume`: "상" 또는 "하"
- `page`: 정수 페이지 번호
- `level`: {SKILL_LEVELS} 중 하나 (목차·표지·단계 표기에 따라 정확히 매칭, 불분명하면 "중급")
- `domain`: {TEXTBOOK_DOMAINS} 중 하나
- `title`: 이 페이지가 다루는 단원 제목 (예: "되 단수로 모양 잡기", "소목 날일자굳힘의 공격")
- `core_principle`: 이 페이지의 핵심 바둑 원리를 1~2문장 한국어로 요약
- `key_terms`: 핵심 바둑 용어 리스트 (예: ["되단수", "빈삼각", "호구", "버림돌"])
- `diagrams`: 페이지 안의 각 도면 요약 리스트 (예: [{{"label": "1도", "role": "문제 상황", "summary": "백△ 단수 장면"}}, ...])
- `explanation_style_notes`: 도면 간 대비 방식과 인과 설명 특징 1문장
- `is_exercise`: 학습문제/연습문제 페이지면 true, 개념·해설 본문이나 목차면 false
"""


def _parse_page_range(spec: str, total_pages: int) -> list[int]:
    if not spec or spec.strip().lower() == "all":
        return list(range(1, total_pages + 1))
    pages: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = max(1, int(a_s)), min(total_pages, int(b_s))
            pages.extend(range(a, b + 1))
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                pages.append(p)
    return sorted(set(pages))


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in VLM output: {txt[:160]}")
    return json.loads(m.group(0))


def _infer_volume_label(pdf_path: Path) -> str:
    name = pdf_path.name
    if "(하)" in name or "_하" in name or "ha" in name.lower():
        return "하"
    return "상"


def _call_vllm_vision(
    img_bytes: bytes,
    prompt: str,
    base_url: str,
    model: str,
    api_key: str = "",
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    b64 = base64.b64encode(img_bytes).decode("ascii")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout_sec,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return _parse_json_object(content)


def deduplicate_kb_jsonl(input_jsonl: Path, output_jsonl: Path) -> int:
    """Merge multi-page entries sharing the same (volume, title) and write clean KB JSONL."""
    if not input_jsonl.exists():
        return 0
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, line in enumerate(input_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        title = str(obj.get("title") or "").strip()
        if not title or obj.get("is_exercise") is True:
            continue
        vol = str(obj.get("volume") or "상")
        key = (vol, title)
        if key not in by_key:
            by_key[key] = {
                "id": f"kb_{vol}_{len(by_key)+1:04d}",
                "volume": vol,
                "level": obj.get("level", "중급"),
                "domain": obj.get("domain", "전반 지식"),
                "title": title,
                "core_principle": str(obj.get("core_principle") or ""),
                "key_terms": list(dict.fromkeys(obj.get("key_terms") or [])),
                "diagram_pattern": " / ".join(
                    f"<{d.get('label', '')}> {d.get('summary', '')}".strip()
                    for d in (obj.get("diagrams") or [])
                    if isinstance(d, dict)
                ),
                "tags": list(dict.fromkeys(obj.get("key_terms") or [])),
                "pages": [obj.get("page")],
            }
        else:
            existing = by_key[key]
            for term in obj.get("key_terms") or []:
                if term not in existing["key_terms"]:
                    existing["key_terms"].append(term)
                    existing["tags"].append(term)
            if obj.get("page") not in existing["pages"]:
                existing["pages"].append(obj.get("page"))

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in by_key.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(by_key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 표준기력체계교과서(상/하) via Qwen2.5-VL OCR")
    parser.add_argument("--pdf", action="append", default=[], help="Textbook PDF path (repeatable)")
    parser.add_argument(
        "--output",
        default=str(ROOT / "data" / "textbook_kb" / "raw_pages.jsonl"),
        help="Resumable raw page-level JSONL output path",
    )
    parser.add_argument(
        "--kb-output",
        default=str(ROOT / "data" / "textbook_kb" / "textbook_principles.jsonl"),
        help="Deduplicated RAG Knowledge Base JSONL output path",
    )
    parser.add_argument("--pages", default="all", help="Page range e.g. '1-20' or 'all'")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--mode", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--dry-run", action="store_true", help="Render pages & validate pipeline without GPU/VLM calls")
    parser.add_argument("--dry-run-render-dir", default=str(ROOT / "renders" / "textbook_ocr_dryrun"))
    args = parser.parse_args()

    pdfs = [Path(p) for p in args.pdf] if args.pdf else [
        Path(r"C:\Users\cth70\OneDrive\Desktop\표준기력체계교과서(상)_배포용.pdf"),
        Path(r"C:\Users\cth70\OneDrive\Desktop\표준기력체계교과서(하)_배포용.pdf"),
    ]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load processed keys for resumability
    processed: set[tuple[str, int]] = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                processed.add((str(obj.get("volume", "")), int(obj.get("page", -1))))
            except (json.JSONDecodeError, ValueError, TypeError):
                continue

    if args.dry_run:
        try:
            import pymupdf  # type: ignore
        except ImportError:
            pymupdf = None
        existing_pdfs = [p for p in pdfs if p.exists()]
        rendered: list[str] = []
        if pymupdf is not None and existing_pdfs:
            render_dir = Path(args.dry_run_render_dir)
            render_dir.mkdir(parents=True, exist_ok=True)
            for pdf_p in existing_pdfs[:2]:
                doc = pymupdf.open(str(pdf_p))
                vol = _infer_volume_label(pdf_p)
                pages = _parse_page_range(args.pages if args.pages != "all" else "1,12", len(doc))
                for pno in pages[:2]:
                    pix = doc[pno - 1].get_pixmap(dpi=args.dpi)
                    img_file = render_dir / f"vol_{vol}_p{pno:03d}.png"
                    pix.save(str(img_file))
                    rendered.append(str(img_file))
                doc.close()
        summary = {
            "dry_run": True,
            "mode": args.mode,
            "model": args.model,
            "pdfs_checked": [str(p) for p in pdfs],
            "pdfs_found": [str(p) for p in existing_pdfs],
            "pymupdf_available": pymupdf is not None,
            "rendered_samples": rendered,
            "output_jsonl": str(out_path),
            "kb_output_jsonl": str(args.kb_output),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    import pymupdf  # type: ignore

    hf_model = None
    hf_processor = None
    if args.mode == "hf":
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        hf_processor = AutoProcessor.from_pretrained(args.model)
        hf_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        hf_model.eval()

    extracted_count = 0
    with out_path.open("a", encoding="utf-8") as fout:
        for pdf_p in pdfs:
            if not pdf_p.exists():
                print(f"[SKIP] Missing PDF: {pdf_p}", flush=True)
                continue
            vol = _infer_volume_label(pdf_p)
            doc = pymupdf.open(str(pdf_p))
            page_nums = _parse_page_range(args.pages, len(doc))
            print(f"[EXTRACT] {pdf_p.name} (vol={vol}, pages={len(page_nums)}/{len(doc)})", flush=True)

            for pno in page_nums:
                if (vol, pno) in processed:
                    continue
                pix = doc[pno - 1].get_pixmap(dpi=args.dpi)
                img_bytes = pix.tobytes("png")
                prompt = f"{EXTRACTION_PROMPT_KO}\n참고: 현재 파일은 '{vol}'권 {pno}페이지입니다."

                if args.mode == "vllm":
                    parsed = _call_vllm_vision(
                        img_bytes=img_bytes,
                        prompt=prompt,
                        base_url=args.base_url,
                        model=args.model,
                        api_key=args.api_key,
                    )
                else:
                    from io import BytesIO
                    from PIL import Image
                    import torch

                    pil_im = Image.open(BytesIO(img_bytes)).convert("RGB")
                    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                    chat_txt = hf_processor.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                    inputs = hf_processor(text=[chat_txt], images=[pil_im], padding=True, return_tensors="pt").to(
                        hf_model.device
                    )
                    with torch.no_grad():
                        out_ids = hf_model.generate(**inputs, max_new_tokens=1024, do_sample=False)
                    gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
                    raw_out = hf_processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
                    parsed = _parse_json_object(raw_out)

                parsed["volume"] = vol
                parsed["page"] = pno
                fout.write(json.dumps(parsed, ensure_ascii=False) + "\n")
                fout.flush()
                processed.add((vol, pno))
                extracted_count += 1
                if extracted_count % 20 == 0:
                    print(f"  -> extracted {extracted_count} pages (latest: {vol} p.{pno})", flush=True)
            doc.close()

    dedup_count = deduplicate_kb_jsonl(out_path, Path(args.kb_output))
    print(json.dumps({"extracted_new_pages": extracted_count, "deduplicated_kb_entries": dedup_count}, ensure_ascii=False))


if __name__ == "__main__":
    main()
