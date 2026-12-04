# test_hf_load.py  (CPU-friendly)
import traceback, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "meta-llama/Llama-3.2-3B-Instruct"   # ✅ public model id
DTYPE = torch.float32                # CPU: use float32
DEVICE_MAP = "cpu"                   # force CPU

print(f"Trying to load: {MODEL}")
print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

try:
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    print("Tokenizer loaded OK.")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        trust_remote_code=True,
        torch_dtype=DTYPE,
        device_map=DEVICE_MAP,
        low_cpu_mem_usage=True,
    )
    print("Model loaded OK.")

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Say hello in one short sentence."}],
        tokenize=False, add_generation_prompt=True
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    print("Generate OK.")
    print("\nOUTPUT:", tok.decode(out[0], skip_special_tokens=True))

except Exception:
    print("\nFAILED to load or generate.\n")
    traceback.print_exc()

