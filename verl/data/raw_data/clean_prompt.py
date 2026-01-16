import json
import re

def clean_prompt(prompt: str) -> str:
    """
    删除 prompt 中从 \n\nA: 开始到结尾的部分（如果存在）
    """
    # 查找 \n\nA: 的位置
    match = re.search(r'\nA:', prompt)
    if match:
        # 取匹配位置之前的所有内容（不包括 \n\nA: 本身）
        return prompt[:match.start()]
    return prompt  # 没有找到就原样返回


def process_json_list(input_path: str, output_path: str):
    """
    处理整个 JSON 是 list[dict] 的文件
    """
    # 读取整个文件
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)  # 期望是一个 list

    if not isinstance(data, list):
        raise ValueError("JSON 根对象不是 list，请确认文件格式")

    # 逐条处理
    cleaned_count = 0
    for item in data:
        if isinstance(item, dict) and "prompt" in item and isinstance(item["prompt"], str):
            old_prompt = item["prompt"]
            new_prompt = clean_prompt(old_prompt)
            if new_prompt != old_prompt:
                cleaned_count += 1
            item["prompt"] = new_prompt

    # 写回新文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)  # indent=2 为了可读性，可去掉

    print(f"处理完成！共清理了 {cleaned_count} 条数据的 prompt")
    print(f"输出文件: {output_path}")


# 使用示例
if __name__ == "__main__":
    input_file = "/mnt/scimaster/mlchen/verl/data/raw_data/vlmguard.json"          # ← 改成你的输入文件名
    output_file = "/mnt/scimaster/mlchen/verl/data/raw_data/vlmguard_cleaned.json"      # ← 改成你想要的输出文件名

    process_json_list(input_file, output_file)