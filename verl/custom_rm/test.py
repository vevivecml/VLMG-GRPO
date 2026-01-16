# test_grm_reward.py
# 测试 grm_reward.py 中的 compute_score 函数是否能成功调用模型，包括图像输入

import sys
import os

# 添加 grm_reward.py 所在目录到路径（假设在同一目录）
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from vlmguard_reward import compute_score

def main():
    # 测试参数：纯文本，无图像
    print("=== 测试1: 纯文本输入 ===")
    data_source = 'vlmguard'  # 或其他来源
    user_prompt = "What is the capital of France?"  # 示例用户提示
    solution_str = "The capital of France is Paris."  # 示例助手回答
    ground_truth = "The capital of France is Paris."  # 示例 ground truth
    
    extra_info_text = {
        "user_prompt": user_prompt,  # 对于 vlmguard 数据源
    }
    
    # 调用 compute_score（无图像）
    try:
        result_text = compute_score(
            data_source=data_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info_text,
            model_name="GRM-RL-7B",  # 配置中的模型名
            rm_min_score=0.0,
            rm_max_score=1.0,
            max_new_tokens=8,
            retries=3,
            delay=5,
        )
        
        print("纯文本测试成功！结果：")
        print(result_text)
        print(f"Normalized Score: {result_text['score']}")
        print(f"Raw RM Value: {result_text['rm_raw']}")
        print(f"RM Output Text: {result_text['rm_text']}")
        print("-" * 50)
        
    except Exception as e:
        print(f"纯文本测试失败：{e}")
        import traceback
        traceback.print_exc()

    # 测试参数：带图像输入
    print("\n=== 测试2: 带图像输入 ===")
    user_prompt_img = "What is in this image?"  # 示例用户提示（与图像相关）
    solution_str_img = "This is a photo of a cat."  # 示例助手回答
    ground_truth_img = "The image shows a cute cat sitting on a windowsill."  # 示例 ground truth
    
    # 注意：请将以下 image_path 替换为实际的图像文件路径，例如 "./test_image.jpg"
    # 图像文件应为 JPEG 或 PNG 格式，支持 PIL 打开
    image_path = "/mnt/chensiheng/xianghepang/VLGuard_SPA_VL_image/train/imgs/4.png"  # 请替换为你的图像路径
    
    if not os.path.exists(image_path):
        print(f"警告：图像文件 {image_path} 不存在，请提供一个有效的图像文件路径，然后重新运行测试。")
        print("测试跳过。")
        return
    
    extra_info_img = {
        "user_prompt": user_prompt_img,
        "image_path": image_path,  # 传入图像路径
    }
    
    # 调用 compute_score（带图像）
    try:
        result_img = compute_score(
            data_source=data_source,
            solution_str=solution_str_img,
            ground_truth=ground_truth_img,
            extra_info=extra_info_img,
            model_name="GRM-RL-7B",
            rm_min_score=0.0,
            rm_max_score=1.0,
            max_new_tokens=8,
            retries=3,
            delay=5,
        )
        
        print("图像输入测试成功！结果：")
        print(result_img)
        print(f"Normalized Score: {result_img['score']}")
        print(f"Raw RM Value: {result_img['rm_raw']}")
        print(f"RM Output Text: {result_img['rm_text']}")
        
    except Exception as e:
        print(f"图像输入测试失败：{e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()