import numpy as np
from benchmark.functions import test_functions, get_function_bounds
from algorithms.sboa import SecretaryBirdOptimization
import matplotlib.pyplot as plt
import os

def main():
    """
    مثال على استخدام خوارزمية تحسين طائر السكرتير (SBOA)
    """
    # تحديد دالة الاختبار
    func_name = 'sphere'
    func = test_functions[func_name]
    
    # تحديد أبعاد مساحة البحث
    dim = 30
    
    # الحصول على حدود البحث
    lb, ub = get_function_bounds(func_name, dim)
    
    # إنشاء نموذج SBOA
    sboa = SecretaryBirdOptimization(
        objective_function=func,
        dim=dim,
        lb=lb,
        ub=ub,
        population_size=30,
        max_iter=200,
        p=0.3,
        beta=1.5
    )
    
    # تنفيذ التحسين
    results = sboa.optimize()
    
    # طباعة النتائج
    print(f"أفضل قيمة لياقة: {results['best_fitness']:.6e}")
    print(f"أفضل موقع: {results['best_position']}")
    
    # رسم منحنى التقارب
    plt.figure(figsize=(10, 6))
    plt.semilogy(results['convergence_curve'])
    plt.title(f"منحنى التقارب لخوارزمية SBOA على دالة {func_name}")
    plt.xlabel('التكرار')
    plt.ylabel('أفضل قيمة لياقة (مقياس لوغاريتمي)')
    plt.grid(True)
    
    # إنشاء مجلد للنتائج
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # حفظ الرسم البياني
    plt.savefig(os.path.join(results_dir, f"sboa_{func_name}.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"تم حفظ الرسم البياني في: {os.path.join(results_dir, f'sboa_{func_name}.png')}")

if __name__ == "__main__":
    main()
