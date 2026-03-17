import yaml
import sys

def load_config():
    """加载 config.yaml 配置文件（全局唯一入口）"""
    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print("❌ 错误：未找到 config.yaml 配置文件，请检查文件路径！")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"❌ 错误：config.yaml 格式错误 - {str(e)}")
        sys.exit(1)

# 全局配置对象，供其他模块导入
config = load_config()