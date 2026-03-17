import os
import requests
import time
from dashscope import Generation

# 方法1：使用requests测试
def test_with_requests():
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 未找到API密钥")
        return False
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "qwen-turbo",
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": "Hello"
                }
            ]
        }
    }
    
    try:
        print("正在测试API连接...")
        response = requests.post(
            "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation",
            headers=headers,
            json=data,
            timeout=30
        )
        print(f"状态码: {response.status_code}")
        print(f"响应: {response.text[:200]}")
        return response.status_code == 200
    except requests.exceptions.Timeout:
        print("❌ 连接超时")
    except requests.exceptions.ConnectionError as e:
        print(f"❌ 连接错误: {e}")
    except Exception as e:
        print(f"❌ 其他错误: {e}")
    return False

