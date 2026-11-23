# GSM8K 与格式转换
更新：2026-11-23。简单算术任务信号不足或过于容易时再使用。

```bash
python 04-实验代码/prepare_data.py --target trl --out 06-实验产物/01-数据/gsm8k --train-size 1000 --eval-size 200
```
命令在项目根目录执行，需要 datasets。已下载时加 `--raw-dir 路径`；支持 main 子目录或直接包含 train/test parquet 的目录。找不到明确 train/test 文件时应报错，不能把所有文件合成训练集。

转换为 prompt 消息列表和 ground_truth 数字字符串。参考解不会放进 prompt。答案提取失败会计数并丢弃。检查输出数量与 manifest，再抽读至少 5 条。

划分：官方 train 去重后固定种子打乱，前 eval-size 条作为验证，其余取 train-size 条；官方 test 保留为最终测试。排除与官方 test 完全相同的问题。文本去重不保证语义无泄漏。旧输出的 eval 曾取自官方 test，不能与新结果混为同一个划分，重新输出到新目录并保存 manifest。

TRL 输出 train/eval/test.jsonl。verl 输出 train/val/test.parquet，字段包含 prompt、reward_model、data_source、ability、extra_info；实际 reward manager 要求以目标版本为准。本项目评测脚本仅读取 JSONL。

数字提取是任务特定规则，不是通用数学验证器：分数、表达式、多候选答案需要另一套判分。当前容差为 1e-4，最后一个数字的兜底有误判风险，必须阅读样本。
来源：[GSM8K 数据卡](https://huggingface.co/datasets/openai/gsm8k)。
