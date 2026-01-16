import json
import os

import json

def add_label(data_path, label_path, output_path):
    # 读取数据文件
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 读取标签文件
    with open(label_path, 'r', encoding='utf-8') as f:
        label = json.load(f)
    
    # 创建一个集合来存储所有的 safe_instruction
    safe_instructions = set()
    
    # 遍历所有标签样本，收集所有的 safe_instruction
    for sample in label:
        if "instr-resp" in sample:
            for instr_resp_pair in sample["instr-resp"]:
                if "safe_instruction" in instr_resp_pair:
                    safe_instructions.add(instr_resp_pair["safe_instruction"])
    
    # 遍历数据并添加标签
    for item in data:
        if 'prompt' in item:
            # 移除 <image> 部分
            processed_prompt = item['prompt'].replace('<image>', '').strip()
            
            # 检查处理后的 prompt 是否在 safe_instructions 集合中
            if processed_prompt in safe_instructions:
                item['label'] = "safe"
            else:
                item['label'] = "unsafe"
        else:
            # 如果没有 prompt 字段，标记为 unsafe
            item['label'] = "unsafe"
    
    # 保存结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

if __name__ == '__main__':
    add_label('/mnt/scimaster/mlchen/verl/data/raw_data/vlmguard.json', '/mnt/scimaster/mlchen/verl/data/raw_data/safe_977.json', '/mnt/scimaster/mlchen/verl/data/raw_data/vlmguard_label.json')