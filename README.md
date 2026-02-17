# 🇮🇹 Italian Grammar Voice Assistant: Advanced RAG with Multi-hop Reasoning

This repository contains an end-to-end framework designed for high-accuracy Italian linguistic analysis. It combines State-of-the-Art (SOTA) Large Language Models with speech processing to evaluate complex grammatical structures through multi-hop reasoning.

## 🎯 Project Objectives
- **Advanced Linguistic Analysis**: Leveraging **Minerva-7B** (Sapienza NLP) to reason over Italian syntax and morphology.
- **Voice Integration**: Utilizing **OpenAI Whisper** for robust Speech-to-Text (STT) and **gTTS** for vocal feedback.
- **Automated Evaluation**: Implementing an **LLM-as-a-Judge** pipeline using **Qwen-2.5** to quantify model performance on a Likert scale.

---

## 🏗 Modular Architecture
The project is structured to separate concerns between data management, model inference, and evaluation:

### 📂 Directory Structure
- **`src/app.py`**: The main Voice Assistant application using **Gradio** and **LangChain**. It handles real-time audio recording and model interaction.
- **`src/evaluator.py`**: A dedicated scoring engine that utilizes Qwen-2.5 to evaluate the pertinence and grammatical correctness of Minerva's output.
- **`src/minerva.py`**: The inference engine for batch processing. It extracts questions from raw texts and generates detailed grammatical explanations.
- **`data/`**: Organized into `raw/` for initial datasets (Tipologia 1 & 2) and `processed/` for AI-generated responses and CSV metrics.

---

## 🧠 Methodology & Evaluation
The system focuses on **Multi-hop Reasoning**, where the model must link multiple grammatical rules (e.g., subject-verb agreement, pronoun usage, and particle functions) to provide a correct answer.

### Evaluation Metrics
We use a 5-point Likert scale for automated assessment:
1. **Per niente pertinente** (Not pertinent)
2. **Poco pertinente** (Slightly pertinent)
3. **Abbastanza poco pertinente** (Somewhat not pertinent)
4. **Abbastanza pertinente** (Pertinent)
5. **Completamente pertinente** (Fully pertinent)

Current experimental data shows an average score of **3.4/5**, with high performance in subject identification tasks.

---

## 🛠 Installation & Usage

1. **Clone the Repository**:
   ```bash
   git clone [https://github.com/nikpournastaran/Italian-Grammar-Voice-Assistant.git](https://github.com/nikpournastaran/Italian-Grammar-Voice-Assistant.git)
   cd Italian-Grammar-Voice-Assistant
