import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


class DataAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Анализ данных")
        self.root.geometry("800x600")
        self.df = None
        self.create_widgets()

    def create_widgets(self):
        top_frame = ttk.Frame(self.root)
        top_frame.pack(pady=10)

        ttk.Button(top_frame, text="1. Загрузить данные", command=self.load_data).pack(side='left', padx=5)
        ttk.Button(top_frame, text="2. Очистить вывод", command=self.clear_output).pack(side='left', padx=5)
        ttk.Button(top_frame, text="3. Обработать данные", command=self.process_data).pack(side='left', padx=5)
        ttk.Button(top_frame, text="4. Показать графики", command=self.show_plots).pack(side='left', padx=5)

        self.output_text = scrolledtext.ScrolledText(self.root, width=90, height=30)
        self.output_text.pack(padx=10, pady=10, fill='both', expand=True)

        self.status_label = ttk.Label(self.root, text="Готов к работе")
        self.status_label.pack(pady=5)

    def log(self, message):
        self.output_text.insert('end', message + '\n')
        self.output_text.see('end')

    def clear_output(self):
        self.output_text.delete(1.0, 'end')
        self.status_label.config(text="Вывод очищен")

    def load_data(self):
        filename = filedialog.askopenfilename(
            title="Выберите CSV-файл",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not filename:
            return

        try:
            self.clear_output()
            self.df = pd.read_csv(filename, sep=',')
            self.log("=== ДАННЫЕ ЗАГРУЖЕНЫ ===")
            self.log(f"Файл: {filename}")
            self.log(f"Размер: {self.df.shape[0]} строк, {self.df.shape[1]} столбцов")
            self.log(f"\nСтолбцы и их типы:")
            for col in self.df.columns:
                dtype = self.df[col].dtype
                missing = self.df[col].isnull().sum()
                self.log(f"  {col}: {dtype}" + (f" (пропусков: {missing})" if missing else ""))
            self.status_label.config(text="Данные загружены")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить файл:\n{str(e)}")

    def _numeric_cols(self):
        return self.df.select_dtypes(include=[np.number]).columns.tolist()

    def _categorical_cols(self):
        return self.df.select_dtypes(exclude=[np.number]).columns.tolist()

    def process_data(self):
        if self.df is None:
            messagebox.showwarning("Предупреждение", "Сначала загрузите данные!")
            return

        self.clear_output()
        self.log("=== ОБРАБОТКА ДАННЫХ ===")

        duplicates = self.df.duplicated().sum()
        self.log(f"\n1. ДУБЛИКАТЫ:")
        self.log(f"   Найдено: {duplicates}")
        if duplicates > 0:
            self.df = self.df.drop_duplicates()
            self.log(f"   Удалены. Осталось строк: {self.df.shape[0]}")

        numeric_cols = self._numeric_cols()
        categorical_cols = self._categorical_cols()

        self.log(f"\n2. ПРОПУСКИ:")
        for col in numeric_cols:
            missing = self.df[col].isnull().sum()
            if missing > 0:
                mean_val = self.df[col].mean()
                self.df[col].fillna(mean_val, inplace=True)
                self.log(f"   {col}: {missing} пропусков -> среднее {mean_val:.2f}")
        for col in categorical_cols:
            missing = self.df[col].isnull().sum()
            if missing > 0:
                mode_val = self.df[col].mode()[0]
                self.df[col].fillna(mode_val, inplace=True)
                self.log(f"   {col}: {missing} пропусков -> мода '{mode_val}'")

        if not numeric_cols:
            self.log("\n   Числовых столбцов не найдено")
        else:
            self.log(f"\n3. ЧИСЛОВЫЕ СТОЛБЦЫ:")
            for col in numeric_cols:
                self.log(f"\n   {col}:")
                self.log(f"      Среднее: {self.df[col].mean():.2f}")
                self.log(f"      Медиана: {self.df[col].median():.2f}")
                self.log(f"      Std:     {self.df[col].std():.2f}")
                self.log(f"      Мин:     {self.df[col].min():.2f}")
                self.log(f"      Макс:    {self.df[col].max():.2f}")
                self.log(f"      ������: {self.df[col].max() - self.df[col].min():.2f}")

        if not categorical_cols:
            self.log("\n   Категориальных столбцов не найдено")
        else:
            self.log(f"\n4. КАТЕГОРИАЛЬНЫЕ СТОЛБЦЫ:")
            for col in categorical_cols:
                self.log(f"\n   {col}:")
                counts = self.df[col].value_counts()
                for val, cnt in counts.items():
                    self.log(f"      {val}: {cnt} ({cnt/len(self.df)*100:.1f}%)")

        if numeric_cols and categorical_cols:
            self.log(f"\n5. СРЕДНИЕ ЗНАЧЕНИЯ ПО КАТЕГОРИЯМ:")
            target = numeric_cols[0]
            for cat_col in categorical_cols[:3]:
                self.log(f"\n   Среднее {target} по {cat_col}:")
                means = self.df.groupby(cat_col)[target].mean()
                for val, mean_val in means.items():
                    self.log(f"      {val}: {mean_val:.2f}")

        self.log("\n=== ОБРАБОТКА ЗАВЕРШЕНА ===")
        self.status_label.config(text="Обработка данных завершена")

    def show_plots(self):
        if self.df is None or len(self.df) == 0:
            messagebox.showwarning("Предупреждение", "Сначала загрузите данные!")
            return

        try:
            numeric_cols = self._numeric_cols()
            categorical_cols = self._categorical_cols()

            plots = []

            for col in numeric_cols[:5]:
                plots.append(('hist', col, None))

            for col in categorical_cols[:3]:
                plots.append(('bar', col, None))

            if len(numeric_cols) >= 2:
                plots.append(('corr', None, None))

            if numeric_cols and categorical_cols:
                plots.append(('box', numeric_cols[0], categorical_cols[0]))

            if len(numeric_cols) >= 2:
                plots.append(('scatter', numeric_cols[0], numeric_cols[1]))

            plots = plots[:10]

            if not plots:
                messagebox.showwarning("Предупреждение", "Нет данных для визуализации")
                return

            plot_window = tk.Toplevel(self.root)
            plot_window.title("Визуализация данных")
            plot_window.state('zoomed')

            canvas_frame = ttk.Frame(plot_window)
            canvas_frame.pack(fill='both', expand=True, padx=10, pady=10)

            n = len(plots)
            cols = 2
            rows = (n + 1) // 2
            fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
            axes = axes.flatten() if n > 1 else [axes]

            for i, (plot_type, col1, col2) in enumerate(plots):
                ax = axes[i]
                if plot_type == 'hist':
                    ax.hist(self.df[col1].dropna(), bins=20, color='skyblue',
                            edgecolor='black', alpha=0.7)
                    ax.set_title(f'Распределение: {col1}', fontsize=11, fontweight='bold')
                    ax.set_xlabel(col1)
                    ax.set_ylabel('Количество')

                elif plot_type == 'bar':
                    counts = self.df[col1].value_counts()
                    x = range(len(counts))
                    ax.bar(x, counts.values)
                    ax.set_xticks(x)
                    ax.set_xticklabels([str(v) for v in counts.index], rotation=45)
                    ax.set_title(f'Распределение: {col1}', fontsize=11, fontweight='bold')
                    ax.set_ylabel('Количество')

                elif plot_type == 'corr':
                    sns.heatmap(self.df[numeric_cols].corr(), annot=True,
                                cmap='coolwarm', center=0, ax=ax, fmt='.2f')
                    ax.set_title('Корреляционная матрица', fontsize=11, fontweight='bold')

                elif plot_type == 'box':
                    sns.boxplot(x=self.df[col2], y=self.df[col1], ax=ax)
                    ax.set_title(f'{col1} по {col2}', fontsize=11, fontweight='bold')
                    ax.set_xlabel(col2)
                    ax.set_ylabel(col1)

                elif plot_type == 'scatter':
                    ax.scatter(self.df[col1], self.df[col2], alpha=0.6)
                    ax.set_xlabel(col1)
                    ax.set_ylabel(col2)
                    ax.set_title(f'{col1} vs {col2}', fontsize=11, fontweight='bold')

            for i in range(n, len(axes)):
                axes[i].set_visible(False)

            fig.tight_layout()

            canvas = FigureCanvasTkAgg(fig, master=canvas_frame)
            canvas.draw()

            toolbar = NavigationToolbar2Tk(canvas, canvas_frame)
            toolbar.update()

            toolbar.pack(side='top', fill='x')
            canvas.get_tk_widget().pack(fill='both', expand=True)

        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось построить графики:\n{str(e)}")


def main():
    root = tk.Tk()
    app = DataAnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
