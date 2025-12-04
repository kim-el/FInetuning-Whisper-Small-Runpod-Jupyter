

***

# Fine-Tuning Whisper for Low-Latency Local POS (   ms)

This guide documents the process of creating a custom Speech-to-Text model for a Point of Sale (POS) system.
**Goal:** Achieve <400ms latency on a MacBook Air M4 with >99% accuracy on " " slang (e.g., "Nasi Lemak Sotong", "Teh O Ais Ikat Tepi").

**Architecture:**
1.  **Data Collection:** Local MacBook Server (capturing real iPhone audio).
2.  **Training:** Cloud GPU (RunPod NVIDIA A40).
3.  **Inference:** Local Apple Silicon (MLX Framework).

---

## Phase 1: Data Collection
We do not use generic datasets. We collect audio using the **exact microphone and environment** (iPhone/Browser) used in production to minimize domain shift.

### 1. The Data Collector Server
Create `collector.py` on the Mac. This server provides a UI to record and label audio samples.

```python
# collector.py
import os, csv, subprocess
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse

DATASET_DIR = "dataset_runpod"
CSV_FILE = f"{DATASET_DIR}/metadata.csv"
app = FastAPI()

os.makedirs(DATASET_DIR, exist_ok=True)
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w") as f: csv.writer(f).writerow(["file_name", "sentence"])

@app.post("/save_sample")
async def save_sample(file: UploadFile = File(...), label: str = Form(...)):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"audio_{timestamp}.wav"
    temp_webm = f"temp_{timestamp}.webm"
    
    with open(temp_webm, "wb") as f: f.write(await file.read())
    
    # Convert WebM to 16kHz Mono WAV (Standard for Whisper)
    subprocess.run(["ffmpeg", "-y", "-i", temp_webm, "-ar", "16000", "-ac", "1", 
                    os.path.join(DATASET_DIR, filename)], check=True, stderr=subprocess.DEVNULL)
    
    with open(CSV_FILE, "a") as f: csv.writer(f).writerow([filename, label])
    os.remove(temp_webm)
    return {"status": "ok"}

# Simple HTML UI omitted for brevity (See project files)
# Run with: uvicorn collector:app --host 0.0.0.0 --port 8000
```

### 2. Workflow
1.  Run the server.
2.  Connect via iPhone.
3.  Record **50-100 samples** covering the specific vocabulary (e.g., "Satu Nasi Lemak", "Dua Teh O Ais").
4.  **Zip the folder:** `zip -r dataset.zip dataset_runpod`

---

## Phase 2: Cloud Training (RunPod)
We use RunPod because fine-tuning requires NVIDIA GPUs (CUDA).

**Specs:**
*   **GPU:** 1x NVIDIA A40 (48GB VRAM) or RTX 3090/4090.
*   **Image:** PyTorch 2.1 / Python 3.10.

### Step 1: Environment Setup (The "Golden" Version)
Run this in the first Jupyter Cell. We pin versions to avoid "Kernel Crashes" caused by library conflicts.

```python
# Cell 1: Installation
!pip uninstall -y transformers peft accelerate datasets huggingface_hub
!pip install -q transformers==4.37.2 peft==0.8.2 accelerate==0.27.2 datasets==2.17.0 soundfile librosa jiwer huggingface_hub tensorboard
import os
if not os.path.exists("dataset_runpod"):
    !unzip -q dataset.zip
print("✅ Environment Ready.")
```

### Step 2: The Training Script
This script includes three critical optimizations:
1.  **Lazy Loading:** Prevents RAM crashes by processing audio on-the-fly.
2.  **Monkey Patch:** Fixes a `input_ids` bug between PEFT and Whisper.
3.  **FP16:** Enables fast training on modern GPUs.

```python
# Cell 2: Training
import torch
import dataclasses
import types
from datasets import load_dataset, Audio
from transformers import (
    WhisperTokenizer, WhisperProcessor, WhisperForConditionalGeneration, 
    Seq2SeqTrainingArguments, Seq2SeqTrainer
)
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import Dataset

MODEL_ID = "openai/whisper-small"
OUTPUT_DIR = "./whisper-small- "

# 1. Load Tools
processor = WhisperProcessor.from_pretrained(MODEL_ID, language=" ms", task="transcribe")
tokenizer = WhisperTokenizer.from_pretrained(MODEL_ID, language=" ms", task="transcribe")

# 2. Lazy Dataset (Memory Safe)
class Lazy Dataset(Dataset):
    def __init__(self, data_dir, processor):
        self.dataset = load_dataset("audiofolder", data_dir=data_dir)["train"]
        self.dataset = self.dataset.cast_column("audio", Audio(sampling_rate=16000))
        self.processor = processor
    def __len__(self): return len(self.dataset)
    def __getitem__(self, idx):
        item = self.dataset[idx]
        audio = item["audio"]
        input_features = self.processor.feature_extractor(audio["array"], sampling_rate=16000).input_features[0]
        labels = self.processor.tokenizer(item["sentence"]).input_ids
        return {"input_features": input_features, "labels": labels}

train_dataset = Lazy Dataset("dataset_runpod", processor)

# 3. Model & LoRA
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
model.config.use_cache = False
peft_config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, inference_mode=False, r=32, lora_alpha=64, target_modules=["q_proj", "v_proj"])
model = get_peft_model(model, peft_config)

# 4. BUG FIX: Monkey Patch forward method to ignore PEFT's 'input_ids'
original_forward = model.base_model.model.forward
def patched_forward(input_features, decoder_input_ids=None, **kwargs):
    kwargs.pop("input_ids", None) # Delete bad args
    kwargs.pop("inputs_embeds", None)
    return original_forward(input_features, decoder_input_ids=decoder_input_ids, **kwargs)
model.base_model.model.forward = patched_forward

# 5. Data Collator
@dataclasses.dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    def __call__(self, features):
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item(): labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

# 6. Train
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR, per_device_train_batch_size=8, gradient_accumulation_steps=2,
    learning_rate=1e-3, max_steps=100, fp16=True, logging_steps=10, save_strategy="no"
)

trainer = Seq2SeqTrainer(model=model, args=training_args, train_dataset=train_dataset, tokenizer=processor.feature_extractor, data_collator=data_collator)
trainer.train()

# Save Adapter
model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
```

### Step 3: Fuse and Download
We merge the LoRA adapter back into the base model to create a standalone model.

```python
# Cell 3: Merge
from peft import PeftModel
base_model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
model_to_merge = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
merged_model = model_to_merge.merge_and_unload()
merged_model.save_pretrained("./whisper-small- -fused")
processor.save_pretrained("./whisper-small- -fused")
tokenizer.save_pretrained("./whisper-small- -fused")

# Cell 4: Zip
!zip -r  _model.zip whisper-small- -fused
```

---

## Phase 3: Deployment (MacBook M4)

We run the model locally using `mlx-whisper` for hardware acceleration.

### 1. Conversion
RunPod exports PyTorch format. We convert it to Apple MLX format for speed.

```bash
# Download official converter
curl -O https://raw.githubusercontent.com/ml-explore/mlx-examples/main/whisper/convert.py

# Run conversion (Quantize to 4-bit for speed)
python convert.py --torch-name-or-path ./whisper-small- -fused --mlx-path ./ _mlx -q
```

### 2. Production Server (`server.py`)
This server accepts audio and transcribes it using the custom model with zero overhead.

```python
import time
import mlx_whisper
from fastapi import FastAPI, File, UploadFile
import os

# Point to converted model
MODEL_PATH = "./ _mlx"

app = FastAPI()

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    start_time = time.time()
    
    temp_filename = f"temp_{int(time.time())}.webm"
    with open(temp_filename, "wb") as f:
        f.write(await file.read())
        
    try:
        # INFERENCE
        # language="ms": Skips detection overhead
        # temperature=0: Disables fallback sampling (Greedy)
        # fp16=True: Uses Half Precision
        result = mlx_whisper.transcribe(
            temp_filename, 
            path_or_hf_repo=MODEL_PATH, 
            language="ms",      
            temperature=0.0,    
            fp16=True           
        )
        
        return {
            "text": result["text"].strip(), 
            "latency_ms": (time.time() - start_time) * 1000
        }
    finally:
        if os.path.exists(temp_filename): os.remove(temp_filename)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

## Results
*   **Latency:** ~300ms - 400ms on MacBook Air M4.
*   **Accuracy:** Recognizes "Nasi Lemak", "Teh O Ais", "Sotong", and "Ikat Tepi" correctly where the generic model failed.
*   **Cost:** $0/month (Local execution).
