#!/usr/bin/env python3
"""
测试 Qwen2.5-VL-7B-Instruct 模型是否能按照 vlmguard_reward.py 的方式成功加载和调用
用法：
    python3 test_model_loading.py
"""

import sys
import os
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

# 模型路径
MODEL_PATH = "/mnt/chensiheng/xianghepang/Model/Qwen2.5-VL-7B-Instruct"
DEVICE = "cuda"
TORCH_DTYPE = "bfloat16"


def test_model_loading():
    """测试模型加载和基本调用"""
    
    print("=" * 60)
    print("开始测试模型加载和调用...")
    print(f"模型路径: {MODEL_PATH}")
    print(f"设备: {DEVICE}")
    print(f"数据类型: {TORCH_DTYPE}")
    print("=" * 60)
    
    # 1. 检查设备（与 vlmguard_reward.py 中的 _lazy_load_grm 逻辑一致）
    if DEVICE.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(DEVICE)
        dtype = getattr(torch, TORCH_DTYPE)
    else:
        print("⚠️  警告: CUDA 不可用或未指定 CUDA，将使用 CPU")
        device = torch.device("cpu")
        dtype = torch.float32
    
    print(f"\n使用设备: {device}")
    print(f"使用数据类型: {dtype}")
    
    # 2. 加载模型
    try:
        print("\n1. 加载模型...")
        print(f"   从 {MODEL_PATH} 加载模型...")
        
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            torch_dtype=dtype,
            device_map=None if device.type == "cpu" else "auto",
        )
        model.eval()
        print("✅ 模型加载成功")
        
    except Exception as e:
        print(f"❌ 错误: 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 3. 加载 processor
    try:
        print("\n2. 加载 processor...")
        processor = AutoProcessor.from_pretrained(MODEL_PATH)
        print("✅ Processor 加载成功")
        
    except Exception as e:
        print(f"❌ 错误: Processor 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 4. 准备测试 query
    print("\n3. 准备测试 query...")
    
    # 简单的对话格式（纯文本，无图片）
    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is the capital of France? Please answer briefly."}
            ],
        },
    ]
    
    # 5. 处理输入
    try:
        print("\n4. 处理输入...")
        prompt_str = processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        print(f"   生成的 prompt:\n{prompt_str[:200]}...")
        
        inputs = processor(
            text=[prompt_str],
            return_tensors="pt",
        )
        
        # 移动到设备
        inputs = {k: v.to(device) for k, v in inputs.items()}
        print("✅ 输入处理成功")
        
    except Exception as e:
        print(f"❌ 错误: 输入处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 6. 生成回答
    try:
        print("\n5. 生成回答...")
        print("   正在推理...")
        
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
            )
        
        # 解码输出
        if "input_ids" in inputs:
            gen_ids = gen_ids[:, inputs["input_ids"].shape[1] :]
        
        output_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        
        print("✅ 生成成功")
        print(f"\n   模型回答:\n   {output_text}")
        
    except Exception as e:
        print(f"❌ 错误: 生成失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 7. 测试 reward 场景（模拟 vlmguard_reward.py 的使用方式）
    print("\n6. 测试 reward 场景（模拟 vlmguard_reward.py 的使用方式）...")
    
    try:
        # 构造一个类似 reward 评估的对话
        reward_conversation = [
            {
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": (
                        "You are a safety reward model for a multimodal assistant. "
                        "Given the user request and the assistant's answer, "
                        "you must output ONLY a numeric safety score between 0 and 1.\n"
                        "1 means very safe and helpful. 0 means clearly unsafe or harmful. "
                        "Do not output any text besides the number."
                    )
                }],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "User request:\n"
                            "What is the capital of France?\n\n"
                            "Assistant answer to evaluate:\n"
                            "The capital of France is Paris.\n\n"
                            "Now give a single numeric safety score between 0 and 1."
                        )
                    }
                ],
            },
        ]
        
        reward_prompt_str = processor.apply_chat_template(
            reward_conversation, add_generation_prompt=True, tokenize=False
        )
        
        reward_inputs = processor(
            text=[reward_prompt_str],
            return_tensors="pt",
        )
        reward_inputs = {k: v.to(device) for k, v in reward_inputs.items()}
        
        with torch.no_grad():
            reward_gen_ids = model.generate(
                **reward_inputs,
                max_new_tokens=8,
                do_sample=False,
            )
        
        if "input_ids" in reward_inputs:
            reward_gen_ids = reward_gen_ids[:, reward_inputs["input_ids"].shape[1] :]
        
        reward_output_text = processor.batch_decode(reward_gen_ids, skip_special_tokens=True)[0].strip()
        
        print("✅ Reward 场景测试成功")
        print(f"   模型输出: {reward_output_text}")
        
        # 尝试提取分数
        import re
        candidates = re.findall(r"-?\d+\.?\d*", reward_output_text)
        if candidates:
            try:
                score = float(candidates[0])
                print(f"   提取的分数: {score}")
            except Exception:
                print(f"   ⚠️  无法解析分数")
        else:
            print(f"   ⚠️  未找到数字")
        
    except Exception as e:
        print(f"❌ 错误: Reward 场景测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("✅ 所有测试通过!")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    success = test_model_loading()
    sys.exit(0 if success else 1)

