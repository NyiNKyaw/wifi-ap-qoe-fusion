# heatmap_gui.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class HeatmapGeneratorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("CSV热力图生成器")
        self.root.geometry("900x700")
        
        # 默认值
        self.csv_file = ""
        self.output_file = "heatmap_output.png"
        self.color_map = "viridis"
        self.fig_size = (12, 8)
        self.show_values = False
        
        self.create_widgets()
        
    def create_widgets(self):
        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 标题
        title_label = ttk.Label(main_frame, text="CSV热力图生成器", font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # 文件选择区域
        file_frame = ttk.LabelFrame(main_frame, text="文件设置", padding="10")
        file_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # CSV文件选择
        ttk.Label(file_frame, text="CSV文件:").grid(row=0, column=0, sticky=tk.W)
        self.csv_path_entry = ttk.Entry(file_frame, width=50)
        self.csv_path_entry.grid(row=0, column=1, padx=(5, 5))
        ttk.Button(file_frame, text="浏览...", command=self.browse_csv).grid(row=0, column=2)
        
        # 输出文件设置
        ttk.Label(file_frame, text="输出文件:").grid(row=1, column=0, sticky=tk.W, pady=(10, 0))
        self.output_path_entry = ttk.Entry(file_frame, width=50)
        self.output_path_entry.insert(0, self.output_file)
        self.output_path_entry.grid(row=1, column=1, padx=(5, 5), pady=(10, 0))
        ttk.Button(file_frame, text="浏览...", command=self.browse_output).grid(row=1, column=2, pady=(10, 0))
        
        # 参数设置区域
        param_frame = ttk.LabelFrame(main_frame, text="热力图参数", padding="10")
        param_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 颜色映射选择
        ttk.Label(param_frame, text="颜色映射:").grid(row=0, column=0, sticky=tk.W)
        self.cmap_combo = ttk.Combobox(param_frame, values=['viridis', 'coolwarm', 'YlOrRd', 'RdYlBu', 'Blues', 'Greens', 'Reds', 'Purples'])
        self.cmap_combo.set(self.color_map)
        self.cmap_combo.grid(row=0, column=1, padx=(5, 5), sticky=tk.W)
        
        # 图像大小
        ttk.Label(param_frame, text="图像大小:").grid(row=1, column=0, sticky=tk.W, pady=(10, 0))
        size_frame = ttk.Frame(param_frame)
        size_frame.grid(row=1, column=1, padx=(5, 5), pady=(10, 0), sticky=tk.W)
        
        ttk.Label(size_frame, text="宽:").pack(side=tk.LEFT)
        self.width_spin = ttk.Spinbox(size_frame, from_=5, to=30, width=5, value=str(self.fig_size[0]))
        self.width_spin.pack(side=tk.LEFT, padx=(2, 10))
        
        ttk.Label(size_frame, text="高:").pack(side=tk.LEFT)
        self.height_spin = ttk.Spinbox(size_frame, from_=5, to=30, width=5, value=str(self.fig_size[1]))
        self.height_spin.pack(side=tk.LEFT, padx=(2, 0))
        
        # 显示数值选项
        self.show_values_var = tk.BooleanVar(value=self.show_values)
        ttk.Checkbutton(param_frame, text="在热力图上显示数值", variable=self.show_values_var).grid(row=2, column=0, columnspan=2, pady=(10, 0), sticky=tk.W)
        
        # 按钮区域
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=3, pady=(10, 0))
        
        ttk.Button(button_frame, text="生成热力图", command=self.generate_heatmap).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_frame, text="查看数据", command=self.show_data).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_frame, text="清除", command=self.clear_all).pack(side=tk.LEFT)
        
        # 日志区域
        log_frame = ttk.LabelFrame(main_frame, text="运行日志", padding="10")
        log_frame.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=10, width=80)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
    def browse_csv(self):
        filename = filedialog.askopenfilename(
            title="选择CSV文件",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
        )
        if filename:
            self.csv_file = filename
            self.csv_path_entry.delete(0, tk.END)
            self.csv_path_entry.insert(0, filename)
            
            # 自动生成输出文件名
            base_name = os.path.splitext(os.path.basename(filename))[0]
            self.output_file = f"{base_name}_heatmap.png"
            self.output_path_entry.delete(0, tk.END)
            self.output_path_entry.insert(0, self.output_file)
    
    def browse_output(self):
        filename = filedialog.asksaveasfilename(
            title="保存热力图",
            defaultextension=".png",
            filetypes=[("PNG图片", "*.png"), ("所有文件", "*.*")]
        )
        if filename:
            self.output_file = filename
            self.output_path_entry.delete(0, tk.END)
            self.output_path_entry.insert(0, filename)
    
    def log_message(self, message):
        """添加消息到日志"""
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()
    
    def generate_heatmap(self):
        """生成热力图"""
        # 获取输入值
        self.csv_file = self.csv_path_entry.get()
        self.output_file = self.output_path_entry.get()
        self.color_map = self.cmap_combo.get()
        self.fig_size = (float(self.width_spin.get()), float(self.height_spin.get()))
        self.show_values = self.show_values_var.get()
        
        self.log_message("=" * 50)
        self.log_message("开始生成热力图...")
        
        # 检查文件是否存在
        if not self.csv_file or not os.path.exists(self.csv_file):
            messagebox.showerror("错误", "请选择有效的CSV文件！")
            self.log_message("错误: CSV文件无效或不存在")
            return
        
        try:
            # 读取CSV文件
            self.log_message(f"读取文件: {os.path.basename(self.csv_file)}")
            df = pd.read_csv(self.csv_file, index_col=0)
            
            self.log_message(f"数据形状: {df.shape} (行数, 列数)")
            self.log_message(f"行标签: {df.index.tolist()[:5]}")
            self.log_message(f"列标签: {df.columns.tolist()[:5]}")
            
            # 创建热力图
            self.log_message("创建热力图...")
            plt.figure(figsize=self.fig_size, dpi=100)
            
            sns.heatmap(df.values,
                        cmap=self.color_map,
                        annot=self.show_values,
                        fmt=".1f",
                        cbar=True,
                        linewidths=0.5,
                        linecolor='gray',
                        xticklabels=df.columns.tolist(),
                        yticklabels=df.index.tolist())
            
            # 设置标题和标签
            plt.title(f'热力图: {os.path.basename(self.csv_file)}', fontsize=14, pad=20)
            plt.xlabel('列', fontsize=12)
            plt.ylabel('行', fontsize=12)
            
            # 调整标签角度
            plt.xticks(rotation=45, ha='right')
            
            # 调整布局并保存
            plt.tight_layout()
            plt.savefig(self.output_file, bbox_inches='tight', dpi=100)
            plt.show()
            
            self.log_message(f"✓ 热力图已保存到: {self.output_file}")
            self.log_message("✓ 生成完成！")
            
            messagebox.showinfo("成功", f"热力图已生成并保存到:\n{self.output_file}")
            
        except Exception as e:
            self.log_message(f"✗ 错误: {str(e)}")
            messagebox.showerror("错误", f"生成热力图时出错:\n{str(e)}")
    
    def show_data(self):
        """显示数据预览"""
        csv_file = self.csv_path_entry.get()
        
        if not csv_file or not os.path.exists(csv_file):
            messagebox.showerror("错误", "请先选择CSV文件！")
            return
        
        try:
            df = pd.read_csv(csv_file, index_col=0)
            
            # 创建新窗口显示数据
            data_window = tk.Toplevel(self.root)
            data_window.title("数据预览")
            data_window.geometry("800x400")
            
            # 创建文本框显示数据
            text_widget = scrolledtext.ScrolledText(data_window, width=100, height=20)
            text_widget.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
            # 显示数据信息
            text_widget.insert(tk.END, f"文件: {os.path.basename(csv_file)}\n")
            text_widget.insert(tk.END, f"数据形状: {df.shape} (行数, 列数)\n")
            text_widget.insert(tk.END, "=" * 80 + "\n\n")
            
            # 显示前20行数据
            text_widget.insert(tk.END, df.head(20).to_string())
            
            text_widget.config(state=tk.DISABLED)
            
        except Exception as e:
            messagebox.showerror("错误", f"读取数据时出错:\n{str(e)}")
    
    def clear_all(self):
        """清除所有输入"""
        self.csv_path_entry.delete(0, tk.END)
        self.output_path_entry.delete(0, tk.END)
        self.output_path_entry.insert(0, "heatmap_output.png")
        self.cmap_combo.set("viridis")
        self.width_spin.delete(0, tk.END)
        self.width_spin.insert(0, "12")
        self.height_spin.delete(0, tk.END)
        self.height_spin.insert(0, "8")
        self.show_values_var.set(False)
        self.log_text.delete(1.0, tk.END)

def main():
    root = tk.Tk()
    app = HeatmapGeneratorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()