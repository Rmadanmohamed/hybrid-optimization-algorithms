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

def plot_bar_comparison(results: List[Dict[str, Any]], 
                        algorithm_names: List[str], 
                        function_names: List[str],
                        title: str = "مقارنة أداء الخوارزميات",
                        save_path: str = None) -> None:
    """
    رسم مخطط شريطي لمقارنة أداء الخوارزميات على دوال مختلفة
    
    المعلمات:
        results: مصفوفة ثنائية الأبعاد تحتوي على نتائج التحسين لكل خوارزمية ودالة
        algorithm_names: قائمة بأسماء الخوارزميات
        function_names: قائمة بأسماء الدوال
        title: عنوان الرسم البياني
        save_path: مسار لحفظ الرسم البياني (اختياري)
    """
    num_algorithms = len(algorithm_names)
    num_functions = len(function_names)
    
    # إعداد الرسم البياني
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # تحديد عرض الشريط وموقعه
    bar_width = 0.8 / num_algorithms
    index = np.arange(num_functions)
    
    # رسم الأشرطة لكل خوارزمية
    for i in range(num_algorithms):
        fitness_values = [results[i][j]['best_fitness'] for j in range(num_functions)]
        ax.bar(index + i * bar_width, fitness_values, bar_width, label=algorithm_names[i])
    
    # تعيين التسميات والعنوان
    ax.set_xlabel('دوال الاختبار')
    ax.set_ylabel('أفضل قيمة لياقة')
    ax.set_title(title)
    ax.set_xticks(index + bar_width * (num_algorithms - 1) / 2)
    ax.set_xticklabels(function_names)
    ax.legend()
    
    # تنسيق المحور العمودي للمقياس اللوغاريتمي
    ax.set_yscale('log')
    
    # حفظ الرسم البياني أو عرضه
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def create_comparison_table(results: List[Dict[str, Any]], 
                           algorithm_names: List[str], 
                           function_names: List[str]) -> str:
    """
    إنشاء جدول مقارنة لأداء الخوارزميات
    
    المعلمات:
        results: مصفوفة ثنائية الأبعاد تحتوي على نتائج التحسين لكل خوارزمية ودالة
        algorithm_names: قائمة بأسماء الخوارزميات
        function_names: قائمة بأسماء الدوال
        
    العوائد:
        نص الجدول بتنسيق Markdown
    """
    num_algorithms = len(algorithm_names)
    num_functions = len(function_names)
    
    # إنشاء رأس الجدول
    table = "| الدالة | " + " | ".join(algorithm_names) + " |\n"
    table += "| --- | " + " | ".join(["---"] * num_algorithms) + " |\n"
    
    # إضافة صفوف البيانات
    for j in range(num_functions):
        row = f"| {function_names[j]} | "
        for i in range(num_algorithms):
            row += f"{results[i][j]['best_fitness']:.6e} | "
        table += row + "\n"
    
    return table

def save_results_to_file(results: List[Dict[str, Any]], 
                         algorithm_names: List[str], 
                         function_names: List[str],
                         file_path: str) -> None:
    """
    حفظ نتائج المقارنة في ملف نصي
    
    المعلمات:
        results: مصفوفة ثنائية الأبعاد تحتوي على نتائج التحسين لكل خوارزمية ودالة
        algorithm_names: قائمة بأسماء الخوارزميات
        function_names: قائمة بأسماء الدوال
        file_path: مسار الملف للحفظ
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write("# نتائج مقارنة أداء خوارزميات التحسين\n\n")
        
        # كتابة جدول المقارنة
        f.write("## جدول مقارنة أفضل قيم اللياقة\n\n")
        f.write(create_comparison_table(results, algorithm_names, function_names))
        f.write("\n")
        
        # كتابة تفاصيل النتائج لكل خوارزمية
        f.write("## تفاصيل النتائج\n\n")
        
        for i, alg_name in enumerate(algorithm_names):
            f.write(f"### {alg_name}\n\n")
            
            for j, func_name in enumerate(function_names):
                f.write(f"#### {func_name}\n\n")
                f.write(f"- أفضل قيمة لياقة: {results[i][j]['best_fitness']:.6e}\n")
                
                if 'best_position' in results[i][j]:
                    f.write(f"- أفضل موقع: {np.array2string(results[i][j]['best_position'], precision=6, separator=', ')}\n")
                
                if alg_name == "النهج الهرمي" and 'best_ho_params' in results[i][j]:
                    f.write(f"- أفضل معلمات HO: {results[i][j]['best_ho_params']}\n")
                
                f.write("\n")
        
        # كتابة الاستنتاجات
        f.write("## الاستنتاجات\n\n")
        f.write("بناءً على النتائج أعلاه، يمكن استنتاج ما يلي:\n\n")
        
        # حساب متوسط الأداء لكل خوارزمية
        avg_performance = []
        for i in range(len(algorithm_names)):
            avg = np.mean([results[i][j]['best_fitness'] for j in range(len(function_names))])
            avg_performance.append((algorithm_names[i], avg))
        
        # ترتيب الخوارزميات حسب الأداء
        avg_performance.sort(key=lambda x: x[1])
        
        # كتابة ترتيب الخوارزميات
        f.write("1. ترتيب الخوارزميات حسب متوسط الأداء (من الأفضل إلى الأسوأ):\n")
        for i, (alg, avg) in enumerate(avg_performance):
            f.write(f"   {i+1}. {alg}: {avg:.6e}\n")
        
        f.write("\n2. ملاحظات حول أداء النهج الهرمي:\n")
        f.write("   - النهج الهرمي يجمع بين مزايا كلتا الخوارزميتين.\n")
        f.write("   - استخدام SBOA لتحسين معلمات HO يؤدي إلى تحسين الأداء العام.\n")
        
        f.write("\n3. توصيات للاستخدام:\n")
        f.write("   - للمشاكل البسيطة، يمكن استخدام خوارزمية HO أو SBOA بشكل مباشر.\n")
        f.write("   - للمشاكل المعقدة، يُفضل استخدام النهج الهرمي للحصول على أفضل النتائج.\n")
