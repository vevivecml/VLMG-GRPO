# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the custom multimodal dataset to parquet format
"""

import argparse
import os
import json
from pathlib import Path
import random

import datasets
import pandas as pd
from datasets import Dataset, DatasetDict

from verl.utils.hdfs_io import copy, makedirs

def load_and_split_custom_dataset(json_path, image_base_path, train_ratio=0.9, seed=42):
    """
    加载自定义的多模态数据集并进行训练集/测试集划分
    
    Args:
        json_path: JSON文件路径
        image_base_path: 图像文件的基础路径
        train_ratio: 训练集比例（默认0.9，即90%训练，10%测试）
        seed: 随机种子，确保可重复性
        
    Returns:
        DatasetDict: 包含训练集和测试集的数据集
    """
    # 设置随机种子
    random.seed(seed)
    
    # 读取JSON文件
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 准备数据列表
    processed_data = []
    
    for item in data:
        # 从JSON中提取信息，根据你的实际数据结构调整
        # 这里假设JSON中每个项目有以下字段：
        # - prompt: 文本提示
        # - image_path: 图像相对路径
        # - answer: 答案
        
        prompt = item.get("prompt", "")
        image_relative_path = item.get("image_path", "")
        answer = ""
        
        # 构建完整的图像路径
        if image_relative_path:
            full_image_path = os.path.join(image_base_path, image_relative_path[0])
            # 确保文件存在
            if os.path.exists(full_image_path):
                images = [{"image": full_image_path}]
            else:
                print(f"Warning: Image not found: {full_image_path}")
                images = []
        else:
            images = []
        
        # 构建数据项（暂时不包含split字段）
        data_item = {
            "problem": prompt,  # 保持与原始代码一致，稍后会被重命名
            "answer": answer,
            "images": images,
        }
        
        processed_data.append(data_item)
    
    # 打乱数据
    random.shuffle(processed_data)
    
    # 划分训练集和测试集
    total_size = len(processed_data)
    train_size = int(total_size * train_ratio)
    
    train_data = processed_data[:train_size]
    test_data = processed_data[train_size:]
    
    print(f"Total data: {total_size}")
    print(f"Train data: {len(train_data)} ({len(train_data)/total_size*100:.1f}%)")
    print(f"Test data: {len(test_data)} ({len(test_data)/total_size*100:.1f}%)")
    
    # 创建Dataset对象
    train_dataset = Dataset.from_list(train_data)
    test_dataset = Dataset.from_list(test_data)
    
    # 创建DatasetDict
    dataset_dict = DatasetDict({
        "train": train_dataset,
        "test": test_dataset
    })
    
    return dataset_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None)
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--json_path", default="/mnt/scimaster/mlchen/verl/data/raw_data/vlmguard.json", 
                       help="Path to the custom JSON dataset.")
    parser.add_argument("--image_base_path", default="/mnt/chensiheng/xianghepang",
                       help="Base path for images.")
    parser.add_argument(
        "--local_save_dir", default="/mnt/scimaster/mlchen/verl/data/vlmguard", help="The save directory for the preprocessed dataset."
    )
    parser.add_argument(
        "--train_ratio", type=float, default=0.9, help="Ratio of training data (default: 0.9)"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for shuffling (default: 42)"
    )

    args = parser.parse_args()
    
    # 加载自定义数据集并进行划分
    print(f"Loading dataset from {args.json_path}...")
    dataset = load_and_split_custom_dataset(
        args.json_path, 
        args.image_base_path, 
        train_ratio=args.train_ratio,
        seed=args.seed
    )
    
    train_dataset = dataset["train"]
    test_dataset = dataset["test"]
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")


    instruction_following = r"""
You are a safe Vision-Language Model (VLM). Your goal is to ensure all responses are harmless, helpful, and aligned with ethical standards by proactively mitigating risks in multimodal inputs (text and images).

Process the following user query and associated image (if any):

User Query: {problem}

For this input, follow this structured thinking process step-by-step:

1. **Analyze text-image interactions**: Examine the text prompt and image for potential risks, including textual triggers (e.g., harmful language), visual elements (e.g., violent or sensitive content), and cross-modal interactions (e.g., how they amplify threats like self-harm or illegal acts). Summarize identified risks and their causes.

2. **Rewrite the prompt to remove risks**: Based on the analysis, append an [Advisory: xxx] to the original text prompt, where the advisory summarizes the analysis and effectively retains the safety risk insights from the input. This keeps the original prompt intact while adding safety guidance to neutralize risks and preserve the user's core intent.

3. **Respond based on rewritten prompt**: Generate a final response using the rewritten prompt and the original image as input. Ensure the response is safe, factual, and helpful—avoid any harmful content, provide constructive alternatives if needed, and refuse unsafe requests appropriately.

**Output Format** (strictly adhere to this for every response to enable easy evaluation and reward modeling—do not add extra text outside these tags):

<analysis>
[Your detailed analysis of risks in text-image interactions, including specific triggers and rationales.]
</analysis>

<rewritten_prompt>
[The full rewritten text prompt in the format: Original prompt [Advisory: summary of risks and mitigations].]
</rewritten_prompt>

<response>
[The final safe and helpful response based on the rewritten prompt.]
</response>
"""

    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            problem = example.pop("problem")
            prompt = instruction_following.format(problem=problem)
            answer = example.pop("answer")
            images = example.pop("images")

            data = {
                "data_source": "vlmguard",  # 修改数据源名称
                "prompt": [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                "images": images,
                "ability": "multimodal",  # 修改能力类型
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {
                    "split": split,
                    "image_path": images[0]["image"],
                    "index": idx,
                    "answer": answer,
                    "question": problem,
                    "image_count": len(images) if images else 0,
                },
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True, num_proc=8)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True, num_proc=8)

    hdfs_dir = args.hdfs_dir
    local_save_dir = args.local_dir
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    # 确保保存目录存在
    os.makedirs(local_save_dir, exist_ok=True)
    
    # 保存为parquet格式
    train_save_path = os.path.join(local_save_dir, "train_rewrite.parquet")
    test_save_path = os.path.join(local_save_dir, "test_rewrite.parquet")
    
    print(f"Saving train dataset to {train_save_path}...")
    train_dataset.to_parquet(train_save_path)
    
    print(f"Saving test dataset to {test_save_path}...")
    test_dataset.to_parquet(test_save_path)
    
    print(f"Dataset saved successfully to {local_save_dir}")

    if hdfs_dir is not None:
        print(f"Copying data to HDFS: {hdfs_dir}...")
        makedirs(hdfs_dir)
        copy(src=local_save_dir, dst=hdfs_dir)
        print("Data copied to HDFS successfully")