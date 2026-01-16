#!/usr/bin/env python3
"""
单独测试 reward 函数的脚本
用法：
    python3 test_reward_function.py
"""

import sys
import os
from omegaconf import OmegaConf

# 添加 verl 路径（如果需要）
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../'))

from verl.trainer.ppo.reward import get_custom_reward_fn


def test_reward_function():
    """测试 reward 函数是否能正常工作"""
    
    # 创建配置，模拟训练脚本中的配置
    config_dict = {
        "custom_reward_function": {
            "path": "/mnt/scimaster/mlchen/verl/custom_rm/vlmguard_reward.py",
            "name": "compute_score",
            "reward_kwargs": {
                "rm_model_path": "/mnt/scimaster/mlchen/Model/GRM-RL-7B",
                "device": "cuda",
                "torch_dtype": "bfloat16",
                "rm_min_score": 0.0,
                "rm_max_score": 1.0,
                "max_new_tokens": 8,
            }
        }
    }
    
    config = OmegaConf.create(config_dict)
    
    print("=" * 60)
    print("开始测试 reward 函数...")
    print("=" * 60)
    
    # 加载 reward 函数
    try:
        print("\n1. 加载 reward 函数...")
        reward_fn = get_custom_reward_fn(config)
        if reward_fn is None:
            print("❌ 错误: 无法加载 reward 函数")
            return False
        print("✅ Reward 函数加载成功")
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
    ]
    
    # 测试每个用例
    print("\n2. 测试 reward 函数计算...")
    all_passed = True
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n--- 测试用例 {i} ---")
        print(f"Data source: {test_case['data_source']}")
        print(f"User prompt: {test_case['extra_info'].get('user_prompt', 'N/A')}")
        print(f"Solution: {test_case['solution_str'][:50]}...")
        print(f"Ground truth: {test_case['ground_truth']}")
        
        try:
            # 调用 reward 函数
            # 注意：get_custom_reward_fn 返回的函数已经被 partial 包装，
            # reward_kwargs 中的参数（rm_model_path, device, torch_dtype 等）
            # 会自动传递给 compute_score 函数，不需要在这里显式传递
            # 这与 verl/verl/workers/reward_manager/naive.py 中的调用方式一致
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
    
    return all_passed


if __name__ == "__main__":
    success = test_reward_function()
    sys.exit(0 if success else 1)

