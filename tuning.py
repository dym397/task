import time
import numpy as np
import pandas as pd
# 只导入存在的类
from dai1 import InstanceGenerator, ENSGAII

def run_tuning():
    print("开始高级调参 (兼容版)...")
    print("=" * 60)
    
    # 定义测试配置
    configs = [
        {"name": "基础配置", "pop": 100, "gen": 150, "ls": False},
        {"name": "中等配置", "pop": 100, "gen": 300, "ls": False},
        {"name": "增强配置", "pop": 100, "gen": 200, "ls": True},  # 开启局部搜索
        {"name": "高精配置", "pop": 150, "gen": 300, "ls": True},
    ]
    
    results = []
    generator = InstanceGenerator()
    instance = generator.generate_instance("medium", 7) # 使用中等规模算例
    
    for cfg in configs:
        print(f"\n正在测试: {cfg['name']} (种群:{cfg['pop']}, 迭代:{cfg['gen']}, 局部搜索:{cfg['ls']})")
        
        start_time = time.time()
        # 初始化算法
        algo = ENSGAII(instance, pop_size=cfg['pop'], max_gen=cfg['gen'])
        # 强制设置局部搜索开关
        algo.enable_local_search = cfg['ls']
        
        # 运行算法
        algo.run()
        runtime = time.time() - start_time
        
        # 获取最后一代的最优前沿
        # 注意：这里根据 dai.py 的逻辑获取 best_front_history
        if hasattr(algo, 'best_front_history') and algo.best_front_history:
            final_front = algo.best_front_history[-1]
            # 筛选可行解（约束违反量为0）
            valid_solutions = [s for s in final_front if getattr(s, 'constraint_violation', 0) == 0]
            sol_count = len(valid_solutions)
            
            if sol_count > 0:
                # 简单质量评估：我们取所有目标函数的平均值（因为是最小化问题，越小越好）
                # 注意：这只是一个简化的调参参考值
                avg_obj = np.mean([np.sum(s.objectives) for s in valid_solutions])
            else:
                avg_obj = float('inf')
        else:
            sol_count = 0
            avg_obj = float('inf')
            
        print(f"  -> 耗时: {runtime:.2f}s | 可行解数量: {sol_count} | 目标函数均值: {avg_obj:.2f}")
        
        results.append({
            "配置名称": cfg['name'],
            "种群": cfg['pop'],
            "迭代": cfg['gen'],
            "局部搜索": cfg['ls'],
            "运行耗时(s)": round(runtime, 2),
            "可行解数": sol_count,
            "质量参考(越小越好)": round(avg_obj, 2)
        })

    # 输出结果对比表
    print("\n" + "="*60)
    df = pd.DataFrame(results)
    # 按质量排序
    df = df.sort_values(by="质量参考(越小越好)")
    print("调参结果汇总 (按解质量排序):")
    print(df.to_string(index=False))
    
    # 保存结果
    df.to_csv("tuning_results.csv", index=False, encoding='utf_8_sig')
    print("\n结果已保存至 tuning_results.csv")

if __name__ == "__main__":
    run_tuning()