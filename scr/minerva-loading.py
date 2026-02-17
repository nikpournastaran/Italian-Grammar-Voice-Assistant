from huggingface_hub import HfApi, HfFolder

# 🔐 Replace this with your actual Hugging Face token
HF_TOKEN = "YOUR_HUGGINGFACE_TOKEN_HERE" # توکن را حذف کنید
#HF_TOKEN = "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"

# Save the token locally so future Hugging Face commands can use it
HfFolder.save_token(HF_TOKEN)

# Optional: test the token by checking your identity
api = HfApi()
user_info = api.whoami(token=HF_TOKEN)

print("✅ Logged in as:", user_info["name"])
