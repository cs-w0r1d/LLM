"""两次反传与一次更新。默认 NumPy，另加 --hf 可在 CPU 上训练一层 Llama 并断点续训。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

VOCAB = "始问甲乙答一二终"
EOS = VOCAB.index("终")
ROWS = ("始问甲答一终", "始问乙答二一终")


def encode(text):
    ids = [VOCAB.index(c) for c in text]
    return {"input_ids": ids, "labels": [-100] * 4 + ids[4:]}


def loss_and_grad(w, row):
    """四种固定前缀特征，只训练输出矩阵。位置 t 只见到截至 t 的输入。"""
    labels = np.asarray(row["labels"])[1:]
    positions = np.flatnonzero(labels != -100)
    ids = row["input_ids"]
    # 见到“答”时用问题甲或乙，之后用上个已读答案词元一或二。
    feature = [VOCAB[ids[t-1]] if t == 3 else VOCAB[ids[t]] for t in positions]
    indices = ["甲乙一二".index(c) for c in feature]
    logits = w[indices]
    scores = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=1, keepdims=True)
    target = (np.arange(len(positions)), labels[positions])
    loss_sum = -np.log(probs[target]).sum()
    probs[target] -= 1
    grad_sum = np.zeros_like(w)
    np.add.at(grad_sum, indices, probs)
    return loss_sum, grad_sum, len(positions)


def numpy_demo():
    rows = [encode(s) for s in ROWS]
    w = np.zeros((4, len(VOCAB)))
    m, v = np.zeros_like(w), np.zeros_like(w)
    for step in range(1, 9):
        parts = [loss_and_grad(w, row) for row in rows]
        count = sum(n for _, _, n in parts)
        loss = sum(s for s, _, _ in parts) / count
        grad = sum(g / count for _, g, _ in parts)
        norm = np.linalg.norm(grad)
        if step == 1:
            assert [n for _, _, n in parts] == [2, 3]
            np.testing.assert_allclose([loss, norm], [np.log(8), np.sqrt(7 * 7/8) / 5])
            # 初始逐词损失相同，错分母不改变这个标量，却会改变梯度。
            wrong_loss = np.mean([s / n for s, _, n in parts])
            wrong_grad = np.mean([g / n for _, g, n in parts], axis=0)
            np.testing.assert_allclose(wrong_loss, loss)
            assert not np.allclose(wrong_grad, grad)
            print(f"首步两种损失均为 {loss:.6f}，梯度差范数 {np.linalg.norm(wrong_grad-grad):.6f}")
            # 沿梯度方向做中心差分，核对累积梯度。
            def objective(weight):
                return sum(loss_and_grad(weight, row)[0] for row in rows) / count

            h = 1e-5
            directional = (objective(w + h * grad) - objective(w - h * grad)) / (2 * h)
            np.testing.assert_allclose(directional, norm**2, atol=1e-9)

        grad *= min(1., .25 / (norm + 1e-6))
        m = .9 * m + .1 * grad
        v = .999 * v + .001 * grad**2
        lr = .25 * (1 - (step - 1) / 8)
        w *= 1 - lr * .01
        w -= lr * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
        print(f"更新 {step} 前  有效目标 {count}  损失 {loss:.6f}  梯度范数 {norm:.6f}  lr {lr:.5f}")
    assert loss < np.log(8)
    for text in ROWS:
        output = text[:4]
        for _ in range(4):
            context = output[2] if output[-1] == "答" else output[-1]
            output += VOCAB[w["甲乙一二".index(context)].argmax()]
            if output[-1] == "终":
                break
        assert output == text
        print("贪心续写", output)


def hf_demo(export):
    """用合成的整数序列训练随机初始化的小模型。可选导出推理权重与验收样本。"""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

    torch.set_num_threads(1)
    torch.manual_seed(336)
    rows = [encode(s) for s in ROWS]

    def collate(batch):
        length = max(len(row["input_ids"]) for row in batch)
        ids = torch.full((len(batch), length), EOS)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(batch):
            n = len(row["input_ids"])
            ids[i, :n] = torch.tensor(row["input_ids"])
            labels[i, :n] = torch.tensor(row["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    config = LlamaConfig(vocab_size=len(VOCAB), hidden_size=64, intermediate_size=128,
                         num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                         max_position_embeddings=32, pad_token_id=EOS, eos_token_id=EOS,
                         bos_token_id=0, use_cache=False)
    model = LlamaForCausalLM(config)
    full = collate(rows)
    count = int((full["labels"][:, 1:] != -100).sum())
    assert count == 5
    # 相同初值，比较整批和逐微批反传。此处无 dropout。
    model(**full).loss.backward()
    baseline = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    for row in rows:
        model(**collate([row]), num_items_in_batch=count).loss.backward()
    for p, grad in zip(model.parameters(), baseline):
        torch.testing.assert_close(p.grad, grad, atol=2e-6, rtol=1e-4)
    model.zero_grad(set_to_none=True)
    print("整批与两次反传的各参数梯度一致")

    class TraceTrainer(Trainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            assert int(num_items_in_batch) == count
            loss = super().training_step(model, inputs, num_items_in_batch)
            if self.state.global_step == 0 and self.accelerator.sync_gradients:
                # 第二次 backward 返回，Trainer 外层循环还没裁剪梯度。
                for p, grad in zip(model.parameters(), baseline):
                    torch.testing.assert_close(p.grad, grad, atol=2e-6, rtol=1e-4)
                print("Trainer 第一次裁剪前的梯度与整批一致")
            return loss

    def train(net, directory, resume=None):
        args = TrainingArguments(
            output_dir=directory, use_cpu=True, report_to="none", seed=336, disable_tqdm=True,
            per_device_train_batch_size=1, gradient_accumulation_steps=2, max_steps=32,
            learning_rate=.01, lr_scheduler_type="linear", optim="adamw_torch",
            max_grad_norm=.25, weight_decay=.01, save_steps=16, logging_steps=16,
        )
        trainer = TraceTrainer(model=net, args=args, train_dataset=rows, data_collator=collate)
        trainer.train(resume_from_checkpoint=resume)
        assert trainer.state.global_step == 32

    with TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        train(model, str(run))
        resumed = LlamaForCausalLM(config)
        train(resumed, str(Path(tmp) / "replay"), str(run / "checkpoint-16"))
        for p, q in zip(model.parameters(), resumed.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)
        print("从第 16 步恢复与直达第 32 步的模型参数一致")
        # 重新从磁盘加载用于验收的推理权重。优化器状态留在训练临时目录中。
        target = export if export is not None else Path(tmp) / "model"
        target.mkdir(parents=True, exist_ok=True)
        if any(target.iterdir()):
            raise FileExistsError("导出目录须为空")
        resumed.config.use_cache = True
        resumed.generation_config.use_cache = True
        resumed.save_pretrained(target, safe_serialization=True)
        serving = LlamaForCausalLM.from_pretrained(target, local_files_only=True).eval()
        baseline = {"vocab": VOCAB, "eos_token_id": EOS, "max_new_tokens": 4, "cases": []}
        with torch.inference_mode():
            for text, row in zip(ROWS, rows):
                prompt = torch.tensor([row["input_ids"][:4]])
                outputs = serving.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                           do_sample=False, use_cache=True,
                                           max_new_tokens=baseline["max_new_tokens"])
                decoded = "".join(VOCAB[idx] for idx in outputs[0].tolist())
                print("Llama 贪心续写", decoded)
                assert decoded == text
                baseline["cases"].append({"prompt_token_ids": prompt[0].tolist(),
                                          "generated_token_ids": outputs[0, prompt.size(1):].tolist()})
        if export is not None:
            (target / "baseline.json").write_text(
                json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("已导出", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", action="store_true", help="额外运行 Transformers CPU 实验")
    parser.add_argument("--export", type=Path, metavar="DIR", help="配合 --hf 保存模型与贪心基线")
    args = parser.parse_args()
    if args.export is not None:
        if not args.hf:
            parser.error("--export 需要 --hf")
        if args.export.exists() and (not args.export.is_dir() or any(args.export.iterdir())):
            parser.error("导出路径必须不存在或是空目录")
    numpy_demo()
    if args.hf:
        hf_demo(args.export)
