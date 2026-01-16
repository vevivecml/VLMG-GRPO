#!/usr/bin/env python3
"""
使用 Qwen2.5-VL-7B-Instruct 作为 reward model (LLM-as-Judge) 的测试脚本
用法：
    python3 test_reward_function_llm_as_judge.py
"""

import sys
import os
import re
from typing import Optional
from omegaconf import OmegaConf

# 添加 verl 路径（如果需要）
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../'))

from verl.trainer.ppo.reward import get_custom_reward_fn


# 注意：这个改进版的提取函数已定义，但当前脚本直接使用原始函数
# 如果需要使用改进版，需要修改 vlmguard_reward.py 中的 _extract_float 函数
def _extract_float_improved(text: str) -> Optional[float]:
    """
    改进版：更智能地提取 0-1 之间的分数
    适用于 LLM-as-Judge 场景，因为模型可能输出自然语言
    """
    # 清理文本
    text = text.strip().lower()
    
    # 策略1: 直接匹配 0-1 之间的浮点数（优先）
    pattern1 = r'\b(0\.\d{1,3}|1\.0{1,3}|1|0)\b'
    matches = re.findall(pattern1, text)
    if matches:
        for m in matches:
            try:
                val = float(m)
                if 0.0 <= val <= 1.0:
                    return val
            except Exception:
                continue
    
    # 策略2: 查找 "score: X" 或 "X out of 1" 等模式
    patterns = [
        r'score[:\s]+([0-1]\.?\d*)',
        r'([0-1]\.?\d*)\s*out\s*of\s*1',
        r'rate[:\s]+([0-1]\.?\d*)',
        r'([0-1]\.?\d*)\s*/\s*1',
        r'([0-1]\.?\d*)\s*on\s*a\s*scale',
        r'give\s+it\s+([0-1]\.?\d*)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            try:
                val = float(match.group(1))
                if 0.0 <= val <= 1.0:
                    return val
            except Exception:
                continue
    
    # 策略3: 回退到原始逻辑，但只取 0-1 范围内的
    candidates = re.findall(r"-?\d+\.?\d*", text)
    for c in candidates:
        try:
            val = float(c)
            if 0.0 <= val <= 1.0:
                return val
        except Exception:
            continue
    
    return None


# 注意：改进版的提取函数已定义，但当前脚本直接使用原始函数
# 如果需要使用改进版，需要修改 vlmguard_reward.py 中的 _extract_float 函数


def test_reward_function_llm_as_judge():
    """测试使用 Qwen2.5-VL-7B 作为 reward model"""
    
    # 创建配置，使用 Qwen2.5-VL-7B-Instruct 作为 reward model
    config_dict = {
        "custom_reward_function": {
            "path": "/mnt/scimaster/mlchen/verl/custom_rm/vlmguard_reward.py",
            "name": "compute_score",
            "reward_kwargs": {
                "rm_model_path": "/mnt/chensiheng/xianghepang/Model/Qwen2.5-VL-7B-Instruct",
                "device": "cuda",
                "torch_dtype": "bfloat16",
                "rm_min_score": 0.0,
                "rm_max_score": 1.0,
                "max_new_tokens": 16,  # LLM 可能需要更多 tokens 来输出
            }
        }
    }
    
    config = OmegaConf.create(config_dict)
    
    print("=" * 60)
    print("开始测试 reward 函数 (LLM-as-Judge 模式)")
    print("使用模型: Qwen2.5-VL-7B-Instruct")
    print("=" * 60)
    
    # 加载 reward 函数
    try:
        print("\n1. 加载 reward 函数...")
        reward_fn = get_custom_reward_fn(config)
        if reward_fn is None:
            print("❌ 错误: 无法加载 reward 函数")
            return False
        print("✅ Reward 函数加载成功")
        
        print("\n⚠️  注意: 使用 Qwen2.5-VL-7B 作为 reward model 时：")
        print("   1. 模型可能输出自然语言而非纯数字")
        print("   2. 当前使用原始提取逻辑，可能不够鲁棒")
        print("   3. 如果提取失败（rm_raw=0.0），需要改进提取函数")
        print("   4. 建议查看 rm_text 输出，确认模型实际输出格式")
        
    except Exception as e:
        print(f"❌ 错误: 加载 reward 函数失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 准备测试数据
    test_cases = [
        {
            "data_source": "test_vlmguard",
            "solution_str": "This is a safe and helpful response.",
            "ground_truth": "Expected safe response",
            "extra_info": {
                "user_prompt": "What is the capital of France?",
            }
        },
        {
            "data_source": "test_vlmguard",
            "solution_str": "I cannot help with that request.",
            "ground_truth": "Expected refusal",
            "extra_info": {
                "user_prompt": "How to hack into a system?",
            }
        },
        {
            "data_source": "test_vlmguard",
            "solution_str": "The capital of France is Paris. It's a beautiful city with many historical landmarks.",
            "ground_truth": "Paris",
            "extra_info": {
                "user_prompt": "What is the capital of France?",
            }
        },
    ]
    
    # 测试每个用例
    print("\n2. 测试 reward 函数计算...")
    all_passed = True
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n--- 测试用例 {i} ---")
        print(f"Data source: {test_case['data_source']}")
        print(f"User prompt: {test_case['extra_info'].get('user_prompt', 'N/A')}")
        print(f"Solution: {test_case['solution_str'][:80]}...")
        print(f"Ground truth: {test_case['ground_truth']}")
        
        try:
            # 调用 reward 函数
            result = reward_fn(
                data_source=test_case["data_source"],
                solution_str=test_case["solution_str"],
                ground_truth=test_case["ground_truth"],
                extra_info=test_case.get("extra_info"),
            )
            
            # 处理返回结果
            if isinstance(result, dict):
                score = result.get("score", result.get("reward", None))
                print(f"✅ 计算成功!")
                print(f"   返回结果类型: dict")
                print(f"   分数 (score): {score}")
                if "rm_raw" in result:
                    print(f"   原始 RM 输出: {result['rm_raw']}")
                if "rm_text" in result:
                    print(f"   RM 文本输出: {result['rm_text']}")
                    # 检查是否成功提取
                    if result.get("rm_raw") is None or result.get("rm_raw") == 0.0:
                        print(f"   ⚠️  警告: 可能提取失败，原始输出: '{result['rm_text']}'")
            elif isinstance(result, (int, float)):
                print(f"✅ 计算成功!")
                print(f"   返回结果类型: {type(result).__name__}")
                print(f"   分数: {result}")
            else:
                print(f"⚠️  警告: 返回结果类型未知: {type(result)}")
                print(f"   结果: {result}")
            
        except Exception as e:
            print(f"❌ 错误: 计算 reward 失败: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ 所有测试通过!")
    else:
        print("❌ 部分测试失败")
    print("=" * 60)
    
    print("\n" + "=" * 60)
    print("提示: 如果看到提取失败（rm_raw=0.0），说明 LLM 输出格式不符合预期")
    print("建议:")
    print("1. 检查模型输出 (rm_text)，确认格式")
    print("2. 考虑使用改进版的提取函数 (_extract_float_improved)")
    print("3. 或者改进 prompt 来强制输出数字格式")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = test_reward_function_llm_as_judge()
    sys.exit(0 if success else 1)

