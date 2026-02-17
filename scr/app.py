import gradio as gr
import whisper
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from langchain_community.llms import HuggingFacePipeline
from transformers import BitsAndBytesConfig
from gtts import gTTS
import os
import tempfile
import platform
import shutil
from datetime import datetime

# import  LangChain prompt
from langchain.prompts import PromptTemplate

LANG = "it"
WHISPER_MODEL = "small"
LLM_MODEL = "sapienzanlp/Minerva-7B-instruct-v1.0"

# versione finale che permette la registraazione audio a schermo e con salvataggio audio locale

def speak_text(text, lang="it"):
    tts = gTTS(text=text, lang=lang)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
        tts.save(fp.name)
        if platform.system() == "Darwin":
            os.system(f"afplay {fp.name}")
        elif platform.system() == "Windows":
            os.system(f"start {fp.name}")
        else:
            os.system(f"mpg123 {fp.name}")  # Linux

# Load Whisper and Minerva
whisper_model = whisper.load_model(WHISPER_MODEL)

quant_config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL,
    quantization_config=quant_config,
    device_map="auto"
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=80,   # ← shorter answers
    temperature=0.5,     # ← more focused
    top_p=0.85,          # ← more deterministic
    do_sample=True
)

llm = HuggingFacePipeline(pipeline=pipe)

# costruzione del prompt mediante langchain
prompt_template = PromptTemplate.from_template(
    "Tu sei un assistente vocale intelligente. Rispondi in modo preciso e non continuare la conversazione.\n"
    "Utente: {user_text}\n"
    "Assistente:"
)

def transcribe_and_respond(audio):
    # Salva audio in folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = "recorded_audio"
    os.makedirs(save_dir, exist_ok=True)
    saved_path = os.path.join(save_dir, f"input_{timestamp}.wav")
    shutil.copy(audio, saved_path)

    # Trascrizione con Whisper
    text = whisper_model.transcribe(audio)["text"]

    # Build del prompt con LangChain
    prompt = prompt_template.format(user_text=text)

    #  Generazione della risposta 
    raw_output = llm(prompt)
    response = raw_output[0] if isinstance(raw_output, list) else str(raw_output)
    
    #Pulizia output
    response = response.replace(prompt, "").strip()

    return f"Domanda: {text}\nRisposta: {response}"

# Definizione interfaccia
demo = gr.Interface(
    fn=transcribe_and_respond,
    inputs=gr.Audio(type="filepath", label="Registra la tua voce"),
    outputs="text",
    title="Voice Assistant (Whisper + Minerva)"
)

# Entry point
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
