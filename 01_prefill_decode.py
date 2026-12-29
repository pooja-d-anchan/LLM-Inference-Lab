import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "openai-community/gpt2"

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model = model.to(device).eval()

print("Model:", MODEL_ID)
print("Device:", device)
print("Parameters:", f"{model.num_parameters():,}")

prompt = "Efficient LLM inference requires"

input_ids = tokenizer(
    prompt,
    return_tensors="pt"
).input_ids.to(device)

with torch.inference_mode():

    # PREFILL: Process all input tokens
    output = model(
        input_ids=input_ids,
        use_cache=True,
        logits_to_keep=1
    )

    kv_cache = output.past_key_values

    # Predict first output token
    next_token = output.logits[:, -1, :].argmax(
        dim=-1, keepdim=True
    )

    print("\nPREFILL")
    print("Input shape:", input_ids.shape)
    print("Cached tokens:", kv_cache.get_seq_length())
    print("First token:", tokenizer.decode(next_token[0]))

    # DECODE: Process only the previously generated token
    output = model(
        input_ids=next_token,
        past_key_values=kv_cache,
        use_cache=True,
        logits_to_keep=1
    )

    second_token = output.logits[:, -1, :].argmax(
        dim=-1, keepdim=True
    )

    print("\nDECODE")
    print("Input shape:", next_token.shape)
    print("Cached tokens:", output.past_key_values.get_seq_length())
    print("Second token:", tokenizer.decode(second_token[0]))
