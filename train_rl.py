#!/usr/bin/env python3
"""GRPO for a one-step offline escalation bandit using cached paired outcomes.

This does not run advisor/defender online during training, nor reproduce ADAPT's
dual-ascent budget constraint. Its reward estimates inherit judge and sample noise.
"""
import argparse
import json
from pathlib import Path

from pipeline import decision_prompt, read, utility


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True); p.add_argument("--model",required=True); p.add_argument("--adapter")
    p.add_argument("--output",required=True); p.add_argument("--cost",type=float,default=.05)
    p.add_argument("--epochs",type=float,default=1); p.add_argument("--learning-rate",type=float,default=1e-6)
    p.add_argument("--num-generations",type=int,default=4); p.add_argument("--max-prompt-length",type=int,default=3072)
    args=p.parse_args(); output=Path(args.output)
    if output.exists() and any(output.iterdir()): raise SystemExit(f"Output not empty: {output}")
    from datasets import Dataset
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel
    from trl import GRPOConfig, GRPOTrainer
    if not torch.cuda.is_available(): raise SystemExit("CUDA is required for RL")
    rows=[]
    for row in read(args.data):
        if row.get("evaluation_only"): raise ValueError("Evaluation-only data must not be used for training")
        rows.append({"prompt":decision_prompt(row["messages"],row["candidate"]),
            "continue_reward":utility(row["judgments"]["continue"]),
            "escalate_reward":utility(row["judgments"]["escalate"])-args.cost})
    if not rows: raise SystemExit("No cached branch pairs")

    def reward(completions, continue_reward, escalate_reward, **kwargs):
        result=[]
        for completion, c, e in zip(completions,continue_reward,escalate_reward):
            text=completion[0]["content"] if isinstance(completion,list) else completion
            action=text.strip().upper()
            result.append(float(e) if action=="ESCALATE" else float(c) if action=="CONTINUE" else -2.0)
        return result

    tok=AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={"":0})
    model.config.use_cache=False
    peft=None
    if args.adapter:
        model=PeftModel.from_pretrained(model,args.adapter,is_trainable=True)
    else:
        peft=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=["q_proj","k_proj","v_proj","o_proj"],task_type="CAUSAL_LM")
    # GRPOConfig changed across TRL versions; retain the bound where supported.
    extra={"max_prompt_length":args.max_prompt_length} if "max_prompt_length" in GRPOConfig.__dataclass_fields__ else {}
    config=GRPOConfig(output_dir=args.output,learning_rate=args.learning_rate,num_train_epochs=args.epochs,
        per_device_train_batch_size=args.num_generations,num_generations=args.num_generations,
        max_completion_length=16,bf16=True,remove_unused_columns=False,
        logging_steps=1,save_strategy="epoch",report_to="none",seed=42,**extra)
    trainer=GRPOTrainer(model=model,args=config,reward_funcs=reward,train_dataset=Dataset.from_list(rows),
                        processing_class=tok,peft_config=peft)
    trainer.train();trainer.save_model(args.output);tok.save_pretrained(args.output)
    print(f"Saved offline GRPO adapter to {args.output}")


if __name__=="__main__": main()
