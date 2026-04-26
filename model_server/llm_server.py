"""
LLM API服务 - 使用transformers调用本地Qwen模型 + LoRA权重
"""
import os
import yaml
import json
import logging
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'config.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

app = FastAPI(title="Qwen LLM API")

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 500
    stream: Optional[bool] = False

class CompletionRequest(BaseModel):
    model: str
    prompt: str
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 500

model = None
tokenizer = None
lora_path = ""
use_lora = True


def load_model():
    global model, tokenizer, lora_path, use_lora
    logger.info("加载Qwen模型 + LoRA权重")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_model_path = config.get('BASE_MODEL_PATH', 'YOUR_BASE_MODEL_PATH')
    lora_path_cfg = config.get('LORA_PATH', 'YOUR_LORA_PATH')
    use_lora = config.get('USE_LORA', True)

    if base_model_path.startswith('./') or base_model_path.startswith('../'):
        base_model = os.path.normpath(os.path.join(script_dir, base_model_path))
    else:
        base_model = base_model_path

    if lora_path_cfg.startswith('./') or lora_path_cfg.startswith('../'):
        lora_path = os.path.normpath(os.path.join(script_dir, lora_path_cfg))
    else:
        lora_path = lora_path_cfg

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )

    lora_exists = use_lora and os.path.exists(lora_path) and len(os.listdir(lora_path)) > 0 and any(
        f.startswith('adapter') for f in os.listdir(lora_path)
    )
    if lora_exists:
        logger.info("加载LoRA权重...")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        logger.info("LoRA权重加载完成")
    else:
        logger.info("跳过LoRA加载")

    model.eval()
    logger.info("模型加载完成")


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    try:
        try:
            text = tokenizer.apply_chat_template(
                [m.dict() for m in request.messages],
                tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                [m.dict() for m in request.messages],
                tokenize=False, add_generation_prompt=True
            )

        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=request.max_tokens,
                temperature=request.temperature, do_sample=True, top_p=config.get('LLM_TOP_P', 0.9),
            )

        response_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)

        return {
            "id": f"chatcmpl-{os.urandom(8).hex()}",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": response_text.strip()}, "finish_reason": "stop"}],
            "model": request.model, "object": "chat.completion"
        }
    except Exception as e:
        logger.error(f"LLM调用失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/completions")
async def completions(request: CompletionRequest):
    try:
        text = request.prompt
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=request.max_tokens,
                temperature=request.temperature, do_sample=True, top_p=config.get('LLM_TOP_P', 0.9),
            )

        response_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)

        return {
            "id": f"cmpl-{os.urandom(8).hex()}",
            "choices": [{"index": 0, "text": response_text.strip(), "finish_reason": "stop"}],
            "model": request.model, "object": "text_completion"
        }
    except Exception as e:
        logger.error(f"LLM调用失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/models")
async def list_models():
    return {"data": [{"id": config.get('LLM_MODEL', 'Qwen3.5-4B-lora'), "object": "model", "created": 1234567890, "owned_by": "local"}]}


@app.get("/health")
async def health():
    return {"status": "ok", "model": "loaded"}


def main():
    load_model()
    port = config.get('LLM_SERVER_PORT', 8989)
    logger.info(f"启动API服务: http://0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
