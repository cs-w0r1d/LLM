"""只验收 08.04 导出的单头微型 Llama，比较逐步贪心词元，含终止符。"""
import argparse
import json
from pathlib import Path


def read_artifact(folder):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    baseline = json.loads((folder / "baseline.json").read_text(encoding="utf-8"))
    expected = dict(model_type="llama", num_hidden_layers=1, num_attention_heads=1,
                    num_key_value_heads=1, hidden_size=64, vocab_size=8, eos_token_id=7)
    if any(config.get(k) != v for k, v in expected.items()) or not (folder / "model.safetensors").is_file():
        raise ValueError("请使用 08_train_step.py --hf --export 导出的微型模型")
    if baseline.get("vocab") != "始问甲乙答一二终" or baseline.get("eos_token_id") != 7:
        raise ValueError("词表与导出的配置不一致")
    if not baseline.get("cases"):
        raise ValueError("缺少 HF 基线样本")
    return config, baseline


def numpy_generate(folder, config, prompts, eos, limit):
    """直接从 safetensors 读取权重。逐词推进，两个请求的 KV 完全独立。"""
    import numpy as np
    from safetensors.numpy import load_file

    weights = load_file(folder / "model.safetensors")
    layer = "model.layers.0."
    width = config["hidden_size"]
    freq = config["rope_theta"] ** (-np.arange(0, width, 2, dtype=np.float32) / width)

    def norm(x, name):
        return weights[name+".weight"] * x / np.sqrt(np.mean(x*x) + config["rms_norm_eps"])

    def linear(x, name):
        return weights[layer+name+".weight"] @ x

    def rotate(x, position):
        left, right = np.split(x, 2)
        angles = position * freq
        c, s = np.cos(angles), np.sin(angles)
        return np.concatenate((left*c - right*s, right*c + left*s))

    def step(token, keys, values):
        pos = len(keys)
        x = weights["model.embed_tokens.weight"][token]
        h = norm(x, layer+"input_layernorm")
        q = rotate(linear(h, "self_attn.q_proj"), pos)
        keys.append(rotate(linear(h, "self_attn.k_proj"), pos))
        values.append(linear(h, "self_attn.v_proj"))
        scores = np.stack(keys) @ q / np.sqrt(np.float32(width))
        mass = np.exp(scores - scores.max())
        x = x + linear((mass / mass.sum()) @ np.stack(values), "self_attn.o_proj")
        h = norm(x, layer+"post_attention_layernorm")
        gate = linear(h, "mlp.gate_proj")
        product = gate / (1 + np.exp(-gate)) * linear(h, "mlp.up_proj")
        x = x + linear(product, "mlp.down_proj")
        return weights["lm_head.weight"] @ norm(x, "model.norm")

    answers = []
    for prompt in prompts:
        keys, values, generated = [], [], []
        for token in prompt:
            logits = step(token, keys, values)
        for i in range(limit):
            token = int(logits.argmax())
            generated.append(token)
            if token == eos or i + 1 == limit:
                break
            logits = step(token, keys, values)
        answers.append(generated)
    return answers


def vllm_generate(folder, config, prompts, eos, limit):
    from vllm import LLM, SamplingParams

    model = LLM(model=str(folder.resolve()), skip_tokenizer_init=True,
                dtype="float32", enforce_eager=True, max_num_seqs=2,
                max_model_len=config["max_position_embeddings"], generation_config="vllm",
                gpu_memory_utilization=0.3)
    params = SamplingParams(temperature=0, max_tokens=limit, detokenize=False,
                            stop_token_ids=[eos])
    results = model.generate([{"prompt_token_ids": ids} for ids in prompts], params, use_tqdm=False)
    if [result.prompt_token_ids for result in results] != prompts:
        raise ValueError("服务收到的提示 ID 或返回顺序与基线不符")
    return [list(result.outputs[0].token_ids) for result in results]


def compare(cases, answers):
    if len(answers) != len(cases) or not cases:
        raise ValueError("返回条数与基线不符或缺少样本")
    for row, output in zip(cases, answers):
        expected = row["generated_token_ids"]
        if output != expected:
            pos = next((i for i, (a, b) in enumerate(zip(output, expected)) if a != b),
                       min(len(output), len(expected)))
            raise ValueError(f"提示 {row['prompt_token_ids']} 第 {pos+1} 步分歧，HF={expected} 实际={output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--numpy", action="store_true", help="在训练环境用 NumPy 做独立 CPU 前向")
    args = parser.parse_args()
    config, baseline = read_artifact(args.folder)
    cases = baseline["cases"]
    prompts = [case["prompt_token_ids"] for case in cases]
    generate = numpy_generate if args.numpy else vllm_generate
    results = generate(args.folder, config, prompts, baseline["eos_token_id"], baseline["max_new_tokens"])
    compare(cases, results)
    for ids, output in zip(prompts, results):
        print(ids, "→", output, "".join(baseline["vocab"][i] for i in output))
    print("NumPy" if args.numpy else "vLLM", "与 HF 基线的生成 ID 逐个相同")
