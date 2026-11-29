"""兼容旧训练入口；所有训练统一由YAML配置驱动，不再使用消费标记。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from tools.train import main

if __name__=='__main__':
    main()
