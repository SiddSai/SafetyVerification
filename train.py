#!/usr/bin/env python3
"""LoRA DPO on the binary escalation decision; runs on an H100 host."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True); p.add_argument("--model",required=True); p.add_argument("--output",required=True)
    p.add_argument("--epochs",type=float,default=1); p.add_argument("--learning-rate",type=float,default=5e-6)
    p.add_argument("--batch-size",type=int,default=1); p.add_argument("--gradient-accumulation",type=int,default=8)
    p.add_argument("--max-length",type=int,default=4096); p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    out=Path(args.output)
    if out.exists() and any(out.iterdir()): raise SystemExit(f"Output is not empty: {out}")
    from datasets import Dataset
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer
    rows=[]
    with open(args.data,encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            rows.append({k:r[k] for k in ("prompt","chosen","rejected")})
    if not rows: raise SystemExit("Empty preference dataset")
    if not torch.cuda.is_available(): raise SystemExit("CUDA is required for training")
    tokenizer=AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None: tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={"":0})
    model.config.use_cache=False
    config=DPOConfig(output_dir=args.output,num_train_epochs=args.epochs,learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,gradient_accumulation_steps=args.gradient_accumulation,
        max_length=args.max_length,bf16=True,logging_steps=1,save_strategy="epoch",report_to="none",seed=args.seed)
    trainer=DPOTrainer(model=model,ref_model=None,args=config,train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
            target_modules=["q_proj","k_proj","v_proj","o_proj"],task_type="CAUSAL_LM"))
    trainer.train(); trainer.save_model(args.output); tokenizer.save_pretrained(args.output)
    print(f"Saved LoRA adapter to {args.output}")


if __name__=="__main__": main()
