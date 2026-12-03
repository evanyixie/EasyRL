"""第2.4节：从本地模型生成一条回答，不训练、不联网下载。

与 eval.py 的区别：本脚本检查单条生成链路，不计算数据集准确率。
运行方式与参数说明见 01-基础教程/02-单卡GRPO.md 第2.4节。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime
from experiment_io import metadata, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="本地完整模型目录或缓存快照目录")
    parser.add_argument("--text", default="计算 17 + 29。最后把答案写在 #### 后面。")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--out", default=None, help="记录文件，默认写入带时间戳的新JSON")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens 必须大于0")
    model_path = Path(args.model).expanduser()
    if not model_path.is_dir():
        parser.error(f"本地模型目录不存在：{model_path}")
    output = Path(args.out) if args.out else Path('06-实验产物/03-结果') / ('generate-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.json')
    if output.exists():
        parser.error('输出文件已存在，请使用新路径')

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("当前实验需要GPU，请以有卡模式启动并确认CUDA可用。")

    print("model_path =", model_path, flush=True)
    print("正在加载 tokenizer 和模型……", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, local_files_only=True,
    ).to("cuda")
    model.eval()

    # 1. 消息经模型自带模板格式化，再编码；避免重复添加特殊标记。
    messages = [{"role": "user", "content": args.text}]
    formatted_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(
        formatted_text, add_special_tokens=False, return_tensors="pt",
    ).to("cuda")

    # 2. 贪心解码：每一步选概率最大的token，不随机采样、不更新参数。
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
        )

    # 3. generate返回输入与生成序列的拼接，仅解码新生成的部分。
    input_length = inputs["input_ids"].shape[1]
    new_tokens = outputs[0, input_length:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    print("device =", model.device)
    print("question =", args.text)
    print("input_token_count =", input_length)
    print("generated_token_count =", len(new_tokens))
    print("answer:\n" + answer)
    write_json(output, metadata(args, model_path=str(model_path.resolve()),
        question=args.text, answer=answer, input_token_ids=inputs['input_ids'][0].tolist(),
        generated_token_ids=new_tokens.tolist(), device=str(model.device),
        generation_config=model.generation_config.to_dict()))
    print('结果记录:', output)
    if len(new_tokens) == args.max_new_tokens:
        print("注意：已达到生成长度上限，请检查回答是否完整。")


if __name__ == "__main__":
    main()
