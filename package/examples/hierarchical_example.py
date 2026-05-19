import numpy as np
from benchmark.functions import test_functions, get_function_bounds
from algorithms.hierarchical import HierarchicalOptimization
import matplotlib.pyplot as plt
import os

def main():
    """
    مثال على استخدام النهج الهرمي (SBOA لتحسين HO)
    """
    # تحديد دالة الاختبار
    func_name = 'rastrigin'
    func = test_functions[func_name]
    
    # تحديد أبعاد مساحة البحث
    dim = 30
    
    # الحصول على حدود البحث
    lb, ub = get_function_bounds(func_name, dim)
    
    # تحديد نطاقات معلمات HO المراد تحسينها
    ho_param_ranges = {
        'population_size': (10, 50),
        'a1': (1.0, 3.0),
        'a2': (0.5, 2.0)
    }
    
    # إنشاء نموذج النهج الهرمي
    hierarchical = HierarchicalOptimization(
        objective_function=func,
        dim=dim,
        lb=lb,
        ub=ub,
        ho_max_iter=200,
        sboa_max_iter=20,
        sboa_population_size=10,
        ho_param_ranges=ho_param_ranges
    )
    
    # تنفيذ التحسين
    results = hierarchical.optimize()
    
    # طباعة النتائج
    print(f"أفضل قيمة لياقة: {results['best_fitness']:.6e}")
    print(f"أفضل موقع: {results['best_position']}")
    print(f"أفضل معلمات HO: {results['best_ho_params']}")
    
    # رسم منحنى التقارب
    plt.figure(figsize=(10, 6))
    plt.semilogy(results['ho_convergence_curve'])
    plt.title(f"منحنى التقارب للنهج الهرمي على دالة {func_name}")
    plt.xlabel('التكرار')
    plt.ylabel('أفضل قيمة لياقة (مقياس لوغاريتمي)')
    plt.grid(True)
    
    # إنشاء مجلد للنتائج
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # حفظ الرسم البياني
    plt.savefig(os.path.join(results_dir, f"hierarchical_{func_name}.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"تم حفظ الرسم البياني في: {os.path.join(results_dir, f'hierarchical_{func_name}.png')}")

if __name__ == "__main__":
    main()
