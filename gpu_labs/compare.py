"""两次独立运行 lm-eval ARC-Easy，再按题目、提示及标签哈希对齐精度和生成耗时。"""
import argparse
import json
import statistics
import time
from pathlib import Path


def paired(before, after):
    if (before["mode"], after["mode"]) != ("bf16", "nf4"):
        raise ValueError("依次传入 BF16 和 NF4 结果")
    if before["setup"] != after["setup"]:
        raise ValueError("模型路径、设备、任务、版本、提示或生成设置不一致")
    x, y = before["scores"], after["scores"]
    if not x or x.keys() != y.keys():
        raise ValueError("两次题目集合不同，不能配对")
    up = sum(x[k] < y[k] for k in x)
    down = sum(x[k] > y[k] for k in x)
    return dict(n=len(x), gained=up, lost=down, delta_pp=100*(up-down)/len(x),
                generation_speedup=statistics.median(before["seconds"]) /
                statistics.median(after["seconds"]))


def score(lm, limit):
    from lm_eval import simple_evaluate
    result = simple_evaluate(model=lm, tasks=["arc_easy"], num_fewshot=0, batch_size=1,
                             apply_chat_template=False, limit=limit, log_samples=True,
                             bootstrap_iters=0, random_seed=336, numpy_random_seed=336,
                             torch_random_seed=336, fewshot_random_seed=336)
    rows = result["samples"]["arc_easy"]
    scores = {":".join([str(r["doc_id"]), r["doc_hash"], r["prompt_hash"], r["target_hash"]]):
              int(r["acc"]) for r in rows}
    if len(scores) != len(rows) or not scores:
        raise ValueError("题目键重复或没有题目")
    if abs(statistics.mean(scores.values()) - result["results"]["arc_easy"]["acc,none"]) > 1e-6:
        raise ValueError("逐题平均值与汇总值不一致")
    return scores


def configure_padding(tokenizer):
    """评分与计时共用同一个填充符，已有的 ID 0 也是有效值。"""
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("分词器缺少 PAD 和 EOS，请先指定可用的填充符")
        tokenizer.pad_token_id = tokenizer.eos_token_id


def measure(a):
    import torch
    from importlib.metadata import version
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    configure_padding(tokenizer)
    options = dict(dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
    if a.mode == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(a.model, **options).eval()
    if bool(getattr(model, "is_loaded_in_4bit", False)) != (a.mode == "nf4"):
        raise ValueError("实际加载的量化状态与预期不符")
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
    scores = score(lm, a.limit)
    # 另测单条相同提示的模型端预填充和定长贪心生成，不混入数据下载和判分。
    inputs = tokenizer("Describe the water cycle.", return_tensors="pt").to(model.device)
    setup = dict(model=str(a.model.resolve()), task="arc_easy", fewshot=0, limit=a.limit,
                 gpu=torch.cuda.get_device_name(), prompt_ids=inputs.input_ids[0].tolist(),
                 packages={k: version(k) for k in ("lm-eval", "transformers", "torch", "bitsandbytes")},
                 new_tokens=32, pad_token_id=tokenizer.pad_token_id)
    elapsed = []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for i in range(7):
            torch.cuda.synchronize()
            start = time.perf_counter()
            ids = model.generate(**inputs, min_new_tokens=32, max_new_tokens=32, do_sample=False,
                                 use_cache=True, pad_token_id=tokenizer.pad_token_id)
            torch.cuda.synchronize()
            duration = time.perf_counter()-start
            if ids.size(1) - inputs.input_ids.size(1) != 32:
                raise ValueError("生成长度不同")
            if i >= 2:
                elapsed.append(duration)
    report = dict(setup=setup, mode=a.mode, seconds=elapsed, acc=statistics.mean(scores.values()),
                  output_tokens_s=32/statistics.median(elapsed), peak_bytes=torch.cuda.max_memory_allocated())
    print(json.dumps(report))
    with a.out.open("x", encoding="utf-8") as handle:
        json.dump({**report, "scores": scores}, handle, ensure_ascii=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    run = modes.add_parser("run")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--mode", choices=["bf16", "nf4"], required=True)
    run.add_argument("--limit", type=int, default=32, help="取前 N 题，0 表示全量")
    run.add_argument("--out", type=Path, required=True)
    diff = modes.add_parser("diff")
    diff.add_argument("bf16", type=Path)
    diff.add_argument("nf4", type=Path)
    a = p.parse_args()
    if a.action == "run":
        if a.out.exists() or a.limit < 0:
            p.error("请传入新输出文件名且 limit ≥ 0")
        a.limit = a.limit or None
        measure(a)
    else:
        before = json.loads(a.bf16.read_text(encoding="utf-8"))
        after = json.loads(a.nf4.read_text(encoding="utf-8"))
        print(json.dumps(paired(before, after)))
