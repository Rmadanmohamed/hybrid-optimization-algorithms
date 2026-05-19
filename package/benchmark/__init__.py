import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Tuple
import os

def plot_convergence(results: List[Dict[str, Any]], 
                     algorithm_names: List[str], 
                     title: str = "منحنى التقارب",
                     save_path: str = None) -> None:
    """
    رسم منحنى التقارب لمقارنة أداء الخوارزميات
    
    المعلمات:
        results: قائمة بنتائج التحسين لكل خوارزمية
        algorithm_names: قائمة بأسماء الخوارزميات
        title: عنوان الرسم البياني
        save_path: مسار لحفظ الرسم البياني (اختياري)
    """
    plt.figure(figsize=(10, 6))
    
    for i, result in enumerate(results):
        if 'convergence_curve' in result:
            plt.semilogy(result['convergence_curve'], label=algorithm_names[i])
        elif 'ho_convergence_curve' in result:
            plt.semilogy(result['ho_convergence_curve'], label=algorithm_names[i])
    
    plt.title(title)
    plt.xlabel('التكرار')
    plt.ylabel('أفضل قيمة لياقة (مقياس لوغاريتمي)')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
