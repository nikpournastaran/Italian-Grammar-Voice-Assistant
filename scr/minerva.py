

import torch
import json
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ۲. بارگذاری مدل Minerva (با تنظیمات بهینه برای حافظه کلب)
model_id = "sapienzanlp/Minerva-7B-instruct-v1.0"
quant_config = BitsAndBytesConfig(
    load_in_4bit=True, 
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4"
)

print("⏳ در حال بارگذاری مدل (ممکن است چند دقیقه طول بکشد)...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant_config, device_map="auto")
print("✅ مدل با موفقیت بارگذاری شد.")

# ۳. تابع اصلی پردازش سوالات
def generate_minerva_qna(input_file, output_jsonl):
    print(f"--- شروع پردازش فایل: {input_file} ---")
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"❌ ارور: فایل {input_file} پیدا نشد! لطفاً آن را در کلب آپلود کنید.")
        return

    # جدا کردن سوالات (نسبت به تعداد خط تیره‌ها حساس نیست)
    raw_parts = re.split(r'-{10,}', content)
    questions = [p.strip() for p in raw_parts if "Domanda" in p]

    if not questions:
        print("❌ ارور: هیچ سوالی شناسایی نشد. فرمت فایل را چک کنید.")
        return

    print(f"🔍 تعداد {len(questions)} سوال پیدا شد. در حال پردازش...")

    with open(output_jsonl, 'w', encoding='utf-8') as outfile:
        for i, q_text in enumerate(questions):
            # جدا کردن بخش سوال از جواب احتمالی که در متن هست
            clean_question = q_text.split('\n"')[0]
            
            prompt = f"Analizza la seguente domanda grammaticale italiana. Scegli la risposta corretta e spiega.\nDomanda: {clean_question}\nRisposta:"
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=400,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )

            full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = full_response.split("Risposta:")[1].strip() if "Risposta:" in full_response else "No answer"

            entry = {
                "id": i + 1,
                "question": clean_question,
                "answer_minerva": answer
            }
            
            outfile.write(json.dumps(entry, ensure_ascii=False) + "\n")
            outfile.flush()
            print(f"✅ سوال {i+1} ذخیره شد.")

    print(f"--- ✨ عملیات با موفقیت تمام شد. فایل '{output_jsonl}' ساخته شد. ---")

# ۴. اجرای نهایی روی ۵ سوال شما
generate_minerva_qna("input_testuali_tipologia1.txt", "minerva_qna.jsonl")