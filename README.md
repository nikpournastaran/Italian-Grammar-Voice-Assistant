# Italian Grammar Voice Assistant (Whisper + Minerva 7B)

This project is an AI-driven voice assistant specifically optimized for the Italian language. It can listen to users, reason about Italian grammar, and respond with high linguistic accuracy.

## 🚀 Key Features
- **Speech Recognition**: Powered by OpenAI Whisper (small).
- **Italian LLM**: Utilizing Sapienza's Minerva-7B-Instruct for native-level Italian processing.
- **Grammar Assessment**: Includes a specialized evaluation pipeline to test grammatical accuracy (Pronouns, Subjects, and Verb Tenses).

## 📊 Evaluation Results
The model's performance was evaluated using Llama-3 and Qwen as judges.
- **Tipologia 1**: Grammatical correctness and sentence structure.
- **Tipologia 2**: Subject identification and functional role of "che".



## 🛠️ Installation
1. Install dependencies: `pip install -r requirements.txt`
2. Run the application: `python app.py`