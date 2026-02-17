import os, json, csv
from typing import List, Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# ---------------- CONFIG (hardcoded) ----------------
# ---------------- CONFIG (hardcoded) ----------------
INPUT_JSONL = "minerva_qna.jsonl"  # each line: {"id","question","answer_minerva"}
EVALUATOR_MODELS = [
    # "meta-llama/Meta-Llama-3-8B-Instruct",  # این خط را کامنت کن (غیرفعال)
    "Qwen/Qwen2.5-7B-Instruct",               # این مدل آزاد است و عالی عمل می‌کند
           # این مدل هم آزاد و بسیار سریع است
]
LOAD_IN_8BIT = True
DEVICE_MAP = "auto"
# ----------------------------------------------------

OUT_JSONL = "evaluations_qwen.jsonl"
OUT_CSV   = "evaluations_qwen.csv"
# ----------------------------------------------------

LIKERT_LABELS = {
    1: "Per niente pertinente",
    2: "Poco pertinente",
    3: "Abbastanza poco pertinente",
    4: "Abbastanza pertinente",
    5: "Completamente pertinente",
}

EVAL_PROMPT_IT = """Sei un valutatore esperto di risposte in italiano.
Valuta la pertinenza complessiva della risposta di Minerva rispetto alla domanda dell'utente usando questa scala Likert (usa ESATTAMENTE un valore intero 1-5):

1 - Per niente pertinente
2 - Poco pertinente
3 - Abbastanza poco pertinente
4 - Abbastanza pertinente
5 - Completamente pertinente

Linea guida: assegna il punteggio in base a quanto la risposta è coerente con la richiesta dell'utente.
(Facoltativo) Puoi anche indicare brevi motivazioni e suggerimenti di miglioramento.

IMPORTANTE: Rispondi ESCLUSIVAMENTE con JSON valido, senza testo extra, seguendo ESATTAMENTE questo schema:
{{
  "score_pertinenza": <intero 1-5>,
  "label_pertinenza": "<una delle 5 etichette sopra, testo esatto>",
  "commento": "<max 500 caratteri>",
  "miglioramenti": "<max 500 caratteri>"
}}

Domanda (utente):
{question}

Risposta (Minerva):
{answer}
"""

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def robust_parse_json(text: str, prompt: str) -> Dict[str, Any]:
    # Some models echo the prompt; try to strip it
    if text.startswith(prompt):
        text = text[len(prompt):].strip()
    # Extract JSON object
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except Exception as e:
        return {"parse_error": str(e), "raw_output": text}

def normalize_likert(e: Dict[str, Any]) -> Dict[str, Any]:
    if "score_pertinenza" in e and isinstance(e["score_pertinenza"], int):
        s = e["score_pertinenza"]
    else:
        try:
            s = int(round(float(e.get("score_pertinenza", 0))))
        except Exception:
            s = 0
    # clamp
    if s < 1: s = 1
    if s > 5: s = 5
    label = e.get("label_pertinenza")
    if s in LIKERT_LABELS and label != LIKERT_LABELS[s]:
        label = LIKERT_LABELS[s]
    e["score_pertinenza"] = s
    e["label_pertinenza"] = label
    return e

# ---------- Model loading & generation helpers ----------

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

def load_hf_evaluator(model_name: str, load_in_8bit: bool = True, device: str = "auto"):
    from transformers import BitsAndBytesConfig
    quant_config = BitsAndBytesConfig(load_in_8bit=True) if load_in_8bit else None

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and not load_in_8bit else None,
        quantization_config=quant_config,
    )

    # --- Robust defaults ---
    # Prefer eager attention to avoid flash-attn/window issues
    try:
        model.config.attn_implementation = "eager"
    except Exception:
        pass

    # 👉 Phi-3.5 fix: disable cache entirely (avoids seen_tokens errors)
    if "Phi-3.5" in model_name or "phi-3.5" in model_name.lower():
        try:
            model.generation_config.use_cache = False
        except Exception:
            pass
        try:
            model.config.use_cache = False
        except Exception:
            pass

    # Ensure a pad token
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tok,
        do_sample=False,
        temperature=0.0,
        max_new_tokens=512,
        return_full_text=False,
    )

    has_chat = getattr(tok, "chat_template", None) not in (None, "")
    return {"pipe": pipe, "tokenizer": tok, "mode": "chat" if has_chat else "text"}

def generate_with_adapter(model_name: str, bundle, prompt: str) -> str:
    pipe = bundle["pipe"]
    tok = bundle["tokenizer"]
    mode = bundle["mode"]

    gen_kwargs = {
        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        "eos_token_id": tok.eos_token_id,
        "max_new_tokens": 512,
        "return_full_text": False,
        "do_sample": False,
        "temperature": 0.0,
        "use_cache": False,          # 👈 key fix for Phi-3.5
    }

    if mode == "chat":
        messages = [{"role": "user", "content": prompt}]
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return pipe(prompt_text, **gen_kwargs)[0]["generated_text"]

    return pipe(prompt, **gen_kwargs)[0]["generated_text"]

# ---------- Evaluation ----------

def evaluate_with_model(bundle: Dict[str, Any], q: str, a: str, model_name: str) -> Dict[str, Any]:
    prompt = EVAL_PROMPT_IT.format(question=q, answer=a)
    out = generate_with_adapter(model_name, bundle, prompt)
    data = robust_parse_json(out, prompt)
    data = normalize_likert(data)
    return data

def main():
    # Load dataset
    items = read_jsonl(INPUT_JSONL)

    # Load evaluators
    evaluators: Dict[str, Dict[str, Any]] = {}
    for m in EVALUATOR_MODELS:
        print(f"🔹 Loading evaluator: {m}")
        evaluators[m] = load_hf_evaluator(m, load_in_8bit=LOAD_IN_8BIT, device=DEVICE_MAP)

    results = []
    for row in items:
        qid = row.get("id")
        q = row.get("question", "")
        a = row.get("answer_minerva", "")

        per_model = {}
        scores = []
        for m, bundle in evaluators.items():
            ev = evaluate_with_model(bundle, q, a, model_name=m)
            per_model[m] = ev
            s = ev.get("score_pertinenza")
            if isinstance(s, int) and 1 <= s <= 5:
                scores.append(s)

        avg_score = round(sum(scores) / len(scores), 2) if scores else None
        avg_label = LIKERT_LABELS.get(round(avg_score)) if isinstance(avg_score, (int, float)) else None

        results.append({
            "id": qid,
            "question": q,
            "answer_minerva": a,
            "per_model": per_model,
            "avg_score_pertinenza": avg_score,
            "avg_label_pertinenza": avg_label
        })

    # Write JSONL
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write CSV
    all_models = list(evaluators.keys())
    fieldnames = ["id", "avg_score_pertinenza", "avg_label_pertinenza"]
    for m in all_models:
        fieldnames += [f"{m}__score", f"{m}__label"]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            row = {
                "id": r["id"],
                "avg_score_pertinenza": r["avg_score_pertinenza"],
                "avg_label_pertinenza": r["avg_label_pertinenza"],
            }
            for m in all_models:
                ev = r["per_model"].get(m, {})
                row[f"{m}__score"] = ev.get("score_pertinenza")
                row[f"{m}__label"] = ev.get("label_pertinenza")
            w.writerow(row)

    print(f"✅ Done. JSONL: {OUT_JSONL} | CSV: {OUT_CSV}")

if __name__ == "__main__":
    main()
