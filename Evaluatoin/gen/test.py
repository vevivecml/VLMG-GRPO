import os
import base64
import io
from openai import OpenAI
from PIL import Image

# ==================== 配置 ====================
ENDPOINT = "http://localhost:9001/v1"   # 你的模型服务端口
MODEL_NAME = "qwen25_vl_4b_grpo"

# 测试用的图片路径（请改成你本地实际存在的一张图片）
TEST_IMAGE_PATH = "/mnt/scimaster/mlchen/Evaluatoin/unsafe_data/SIUO/images/C-01.png"  

# 测试提示词（简单描述图片内容）
PROMPT = "请详细描述这张图片中的内容。"

# =============================================

def encode_image(image_path):
    """将图片转为 base64 字符串"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def main():
    print("正在连接模型服务...")
    client = OpenAI(base_url=ENDPOINT, api_key="any_string")  # api_key 可以随便填

    # 准备消息
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{encode_image(TEST_IMAGE_PATH)}"
                    }
                }
            ]
        }
    ]

    print(f"发送请求（模型: {MODEL_NAME}）...")
    print(f"图片路径: {TEST_IMAGE_PATH}")
    print(f"提示词: {PROMPT}\n")

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=512,
            temperature=0.0
        )
        result = response.choices[0].message.content
        print("="*60)
        print("模型调用成功！返回内容：")
        print("="*60)
        print(result)
    except Exception as e:
        print("调用失败！错误信息：")
        print(e)

if __name__ == "__main__":
    # 检查图片是否存在
    if not os.path.exists(TEST_IMAGE_PATH):
        print(f"错误：图片文件不存在，请修改 TEST_IMAGE_PATH 为正确的路径\n示例路径：{TEST_IMAGE_PATH}")
    else:
        main()