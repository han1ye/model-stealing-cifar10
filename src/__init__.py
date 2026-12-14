"""模型窃取实验包

层次结构（从上到下）：
    config   配置
    data     数据
    models   模型
    train    通用训练循环
    attack   攻击流程（查询 + 训练替代模型）
    evaluate 评估指标
    plots    结果图
    diagram  流程图
"""

__all__ = ["config", "data", "models", "train", "attack", "evaluate", "plots", "diagram"]
