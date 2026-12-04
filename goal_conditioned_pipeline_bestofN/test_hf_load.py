# test_hf_load.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "meta-llama/Llama-3.2-3B-Instruct"
print("Trying to load:", MODEL)
print("Torch:", torch.__version__, "CUDA available:", torch.cuda.is_available())

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    trust_remote_code=True,
    torch_dtype=torch.float32,  # start CPU-safe
    device_map="cpu",
)
print("Model loaded OK.")
out = model.generate(**tok("Say hello in one short sentence.", return_tensors="pt").to(model.device),
                     max_new_tokens=12)
print("OUTPUT:", tok.decode(out[0], skip_special_tokens=True))


