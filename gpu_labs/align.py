"""SFT 和 GRPO 共用一个 QLoRA 适配器。默认只读取本地权重，可在 CPU 用极小本地模型调试接口。"""
import argparse
import json
import os
from pathlib import Path


def records(held_out=False):
    # 按无序操作数对切分，确保 4+7 和 7+4 不跨集合。
    return [{"question": f"只输出十进制整数。{a}+{b} 等于多少？", "gold": str(a+b)}
            for a in range(10, 22) for b in range(10, 22)
            if ((a + 3*b if a <= b else b + 3*a) % 5 == 0) == held_out]


def exact(completions, gold, **kwargs):
    return [float(text.strip() == answer) for text, answer in zip(completions, gold, strict=True)]


def prompt(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                         add_generation_prompt=True, tokenize=False)


def run(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer, GRPOConfig, GRPOTrainer

    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("此实验只支持单进程")
    set_seed(336)
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("需要带对话模板和 EOS 的指令模型")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" if a.stage == "sft" else "left"
    options = dict(local_files_only=True, dtype=torch.float32 if a.cpu else torch.bfloat16)
    if not a.cpu:
        options.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
    model = AutoModelForCausalLM.from_pretrained(a.model, **options)
    if a.adapter:
        if a.stage == "grpo" and not a.cpu:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model = PeftModel.from_pretrained(model, a.adapter, is_trainable=a.stage == "grpo",
                                          local_files_only=True)
    if a.stage == "check":
        model.eval()
        result = []
        with torch.inference_mode():
            for row in records(True):
                text = prompt(tokenizer, row["question"])
                inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
                ids = model.generate(**inputs, max_new_tokens=12, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
                generated = ids[0, inputs.input_ids.size(1):]
                answer = tokenizer.decode(generated, skip_special_tokens=True)
                result.append({**row, "prediction": answer,
                               "correct": exact([answer], [row["gold"]])[0]})
        print(json.dumps({"total": len(result), "correct": sum(r["correct"] for r in result),
                          "adapter": str(a.adapter), "items": result}, ensure_ascii=False))
        return

    a.out.mkdir(parents=True, exist_ok=False)
    common = dict(output_dir=str(a.out), max_steps=a.steps, learning_rate=a.lr,
                  per_device_train_batch_size=2, gradient_accumulation_steps=2, seed=336,
                  use_cpu=a.cpu, bf16=not a.cpu, fp16=False, gradient_checkpointing=False,
                  logging_steps=1, report_to="none", save_strategy="no", weight_decay=0.)
    train = records()
    prompts = [prompt(tokenizer, r["question"]) for r in train]
    gold = [r["gold"] for r in train]
    if a.stage == "sft":
        data = Dataset.from_dict({"prompt": prompts, "completion": gold})
        cfg = SFTConfig(**common, max_length=192, completion_only_loss=True)
        lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.,
                          target_modules=["q_proj", "v_proj"])
        trainer = SFTTrainer(model=model, args=cfg, peft_config=lora, train_dataset=data,
                             processing_class=tokenizer)
        # 首个答案位置必须有监督，提示及填充位置均应忽略。
        first = trainer.train_dataset[0]
        labels = trainer.data_collator([first])["labels"][0]
        start = len(tokenizer(prompts[0], add_special_tokens=False)["input_ids"])
        if not (start < len(labels) and (labels[:start] == -100).all()
                and labels[start] != -100
                and tokenizer.decode(labels[labels != -100].tolist(), skip_special_tokens=True).strip() == gold[0]):
            raise ValueError("检查对话模板、分词边界与监督掩码")
    else:
        data = Dataset.from_dict({"prompt": prompts, "gold": gold})
        cfg = GRPOConfig(**common, max_prompt_length=160, max_completion_length=12,
                         num_generations=4, temperature=1., beta=0., use_vllm=False)
        # 已挂载可训练的 SFT 适配器，不能再传一份新的 peft_config。
        trainer = GRPOTrainer(model=model, args=cfg, reward_funcs=exact, train_dataset=data,
                              processing_class=tokenizer)
    trainable = {k: v for k, v in trainer.model.named_parameters() if v.requires_grad}
    if not trainable or any("lora_" not in k for k in trainable):
        raise ValueError("仅允许 LoRA 权重参与更新")
    before = {k: v.detach().cpu().clone() for k, v in trainable.items()}
    trainer.train()
    delta = max(float((v.detach().cpu().float() - before[k].float()).abs().max())
                for k, v in trainable.items())
    if not all(torch.isfinite(v).all() for v in trainable.values()):
        raise ArithmeticError("适配器包含非有限值")
    if delta == 0:
        print("警告：权重未变。请检查组内奖励是否全相同。")
    trainer.save_model(str(a.out))
    tokenizer.save_pretrained(a.out)
    report = {"model": str(a.model), "adapter_in": str(a.adapter), "stage": a.stage,
              "cpu": a.cpu, "seed": 336, "max_abs_delta": delta, "steps": a.steps, "lr": a.lr,
              "log": trainer.state.log_history}
    (a.out / "run.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("max_abs_delta", delta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["sft", "grpo", "check"])
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--cpu", action="store_true", help="仅用于极小模型接口测试，禁用量化")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    args = p.parse_args()
    if (args.stage == "sft" and args.adapter) or (args.stage == "grpo" and not args.adapter):
        p.error("SFT 不接收历史适配器，GRPO 须提供 SFT 输出")
    if args.stage != "check" and (not args.out or args.steps < 1 or args.lr <= 0):
        p.error("训练需要新的 --out 路径、正步数和正学习率")
    run(args)
