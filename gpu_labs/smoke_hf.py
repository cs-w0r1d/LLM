"""只在 HF 选修环境运行，随机初始化微型模型以验证 API、掩码和适配器重载。"""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from align import records, run

    torch.manual_seed(336)
    torch.set_num_threads(1)
    text = "".join(r["question"] for r in records())
    symbols = ["[PAD]", "[UNK]", "[EOS]"] + sorted(set(text+"答0123456789"))
    tokenizer = Tokenizer(models.WordLevel({s:i for i,s in enumerate(symbols)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token=symbols[0],
                                  unk_token=symbols[1], eos_token=symbols[2],
                                  model_input_names=["input_ids", "attention_mask"])
    tok.chat_template = "{{ messages[0]['content'] + '答' }}"
    config = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        tiny = root / "tiny"
        Qwen2ForCausalLM(config).save_pretrained(tiny)
        tok.save_pretrained(tiny)
        for stage, source in (("sft", None), ("grpo", root/"sft"), ("check", root/"grpo")):
            run(Namespace(stage=stage, model=tiny, adapter=source,
                          cpu=True, out=root/stage, lr=.001, steps=1))


if __name__ == "__main__":
    main()
