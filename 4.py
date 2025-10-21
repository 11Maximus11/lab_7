import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from scipy import ndimage
import os

class ImageProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Обработка изображений: ФНЧ и ФВЧ")
        self.root.geometry("1000x700")

        # Исходное изображение и результаты
        self.original_image = None
        self.result_fnch = None
        self.result_fvch = None

        # Интерфейс
        self.create_widgets()

    def create_widgets(self):
        # Кнопки
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        self.btn_load = tk.Button(btn_frame, text="Загрузить изображение", command=self.load_image)
        self.btn_load.pack(side=tk.LEFT, padx=5)

        self.btn_fnch = tk.Button(btn_frame, text="Применить ФНЧ (левая/правая)", command=self.apply_fnch, state=tk.DISABLED)
        self.btn_fnch.pack(side=tk.LEFT, padx=5)

        self.btn_fvch = tk.Button(btn_frame, text="Применить ФВЧ (Робертс - Прюитт)", command=self.apply_fvch, state=tk.DISABLED)
        self.btn_fvch.pack(side=tk.LEFT, padx=5)

        self.btn_save_fnch = tk.Button(btn_frame, text="Сохранить ФНЧ", command=lambda: self.save_image(self.result_fnch), state=tk.DISABLED)
        self.btn_save_fnch.pack(side=tk.LEFT, padx=5)

        self.btn_save_fvch = tk.Button(btn_frame, text="Сохранить ФВЧ", command=lambda: self.save_image(self.result_fvch), state=tk.DISABLED)
        self.btn_save_fvch.pack(side=tk.LEFT, padx=5)

        # Область отображения
        self.canvas_frame = tk.Frame(self.root)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.canvas_original = tk.Canvas(self.canvas_frame, bg='lightgray', width=300, height=300)
        self.canvas_original.pack(side=tk.LEFT, padx=5)

        self.canvas_fnch = tk.Canvas(self.canvas_frame, bg='lightgray', width=300, height=300)
        self.canvas_fnch.pack(side=tk.LEFT, padx=5)

        self.canvas_fvch = tk.Canvas(self.canvas_frame, bg='lightgray', width=300, height=300)
        self.canvas_fvch.pack(side=tk.LEFT, padx=5)

        self.label_info = tk.Label(self.root, text="Загрузите изображение", anchor="w")
        self.label_info.pack(fill=tk.X, padx=10, pady=5)

    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.ppm")]
        )
        if not file_path:
            return

        try:
            self.original_image = Image.open(file_path).convert('RGB')
            self.display_image(self.original_image, self.canvas_original)
            self.btn_fnch.config(state=tk.NORMAL)
            self.btn_fvch.config(state=tk.NORMAL)
            self.label_info.config(text=f"Загружено: {os.path.basename(file_path)} | Размер: {self.original_image.size}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить изображение:\n{e}")

    def display_image(self, pil_image, canvas):
        # Масштабируем для отображения
        max_size = (300, 300)
        img_thumb = pil_image.copy()
        img_thumb.thumbnail(max_size, Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(img_thumb)

        canvas.image = tk_img  # Сохраняем ссылку
        canvas.create_image(150, 150, image=tk_img)

    def apply_fnch(self):
        if self.original_image is None:
            return

        img_np = np.array(self.original_image)  # shape: (H, W, 3)
        h, w, _ = img_np.shape

        # Разделяем каналы
        R = img_np[:, :, 0].astype(np.float32)
        G = img_np[:, :, 1].astype(np.float32)
        B = img_np[:, :, 2].astype(np.float32)

        # Создаём копии для результата
        R_out = R.copy()
        G_out = G.copy()
        B_out = B.copy()

        mid_x = w // 2

        # Левая половина: применяем ФНЧ к R и G
        left_mask = slice(None), slice(0, mid_x)
        R_out[left_mask] = self.gaussian_filter_adaptive(R[left_mask])
        G_out[left_mask] = self.gaussian_filter_adaptive(G[left_mask])

        # Правая половина: применяем ФНЧ к G и B
        right_mask = slice(None), slice(mid_x, w)
        G_out[right_mask] = self.gaussian_filter_adaptive(G[right_mask])
        B_out[right_mask] = self.gaussian_filter_adaptive(B[right_mask])

        # Собираем обратно
        result = np.stack([R_out, G_out, B_out], axis=2)
        result = np.clip(result, 0, 255).astype(np.uint8)
        self.result_fnch = Image.fromarray(result)
        self.display_image(self.result_fnch, self.canvas_fnch)
        self.btn_save_fnch.config(state=tk.NORMAL)

    def gaussian_filter_adaptive(self, channel):
        """Применяет гауссов ФНЧ с адаптивной сигмой (пример упрощён — фиксированная сигма)"""
        # В упрощённой версии используем фиксированный ФНЧ (например, sigma=2)
        # Для полного соответствия примеру можно сделать сигму зависящей от расстояния до центра,
        # но это сильно усложнит и замедлит. Здесь — базовая реализация.
        return ndimage.gaussian_filter(channel, sigma=2.0)

    def apply_fvch(self):
        if self.original_image is None:
            return

        img_gray = np.array(self.original_image.convert('L')).astype(np.float32)

        # ФВЧ Робертса
        roberts_x = np.array([[1, 0], [0, -1]])
        roberts_y = np.array([[0, 1], [-1, 0]])
        gx = ndimage.convolve(img_gray, roberts_x, mode='constant', cval=0.0)
        gy = ndimage.convolve(img_gray, roberts_y, mode='constant', cval=0.0)
        roberts = np.hypot(gx, gy)

        # ФВЧ Прюитта
        prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
        gx_p = ndimage.convolve(img_gray, prewitt_x, mode='constant', cval=0.0)
        gy_p = ndimage.convolve(img_gray, prewitt_y, mode='constant', cval=0.0)
        prewitt = np.hypot(gx_p, gy_p)

        # Разность: |Робертс - Прюитт|
        diff = np.abs(roberts - prewitt)
        diff = np.clip(diff, 0, 255)
        diff_uint8 = diff.astype(np.uint8)

        # Преобразуем в RGB для отображения
        self.result_fvch = Image.fromarray(diff_uint8).convert('RGB')
        self.display_image(self.result_fvch, self.canvas_fvch)
        self.btn_save_fvch.config(state=tk.NORMAL)

    def save_image(self, image_to_save):
        if image_to_save is None:
            messagebox.showwarning("Предупреждение", "Нет изображения для сохранения")
            return

        filename = filedialog.asksaveasfilename(
            title="Сохранить изображение",
            defaultextension=".ppm",
            filetypes=[
                ("PPM files (P3)", "*.ppm"),
                ("PNG files", "*.png"),
                ("JPEG files", "*.jpg"),
                ("All files", "*.*")
            ]
        )

        if not filename:
            return

        try:
            if filename.lower().endswith('.ppm'):
                self.write_ppm_file(image_to_save, filename)
                messagebox.showinfo("Успех", f"Изображение сохранено в формате PPM (P3):\n{filename}")
            else:
                image_to_save.save(filename)
                messagebox.showinfo("Успех", f"Изображение сохранено:\n{filename}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить файл:\n{e}")

    def write_ppm_file(self, pil_image, filename):
        """Сохраняет изображение в текстовом формате PPM (P3)."""
        img_np = np.array(pil_image)
        height, width = img_np.shape[:2]

        with open(filename, 'w', encoding='utf-8') as f:
            f.write("P3\n")
            f.write("# Обработанное изображение — ФНЧ/ФВЧ\n")
            f.write(f"# Размер: {width} x {height}\n")
            f.write("255\n")

            for y in range(height):
                row = img_np[y]
                rgb_line = []
                for pixel in row:
                    r, g, b = pixel[0], pixel[1], pixel[2]
                    rgb_line.append(f"{r} {g} {b}")
                f.write(" ".join(rgb_line) + "\n")

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageProcessorApp(root)
    root.mainloop()