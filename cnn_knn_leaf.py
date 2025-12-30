import os
import torch
import numpy as np
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import cv2
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import ImageTk
import threading

# =========================
# CONFIG
# =========================
DATASET_PATH = "dataset_test"
IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# PREPROCESSING
# =========================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# LOAD CNN PRETRAINED
# =========================
model = models.resnet18(pretrained=True)
model.fc = torch.nn.Identity()  # hapus classifier
model = model.to(DEVICE)
model.eval()

# =========================
# FEATURE EXTRACTION
# =========================
def extract_feature(image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feature = model(img)
    return feature.squeeze().cpu().numpy()

def extract_feature_from_frame(frame):
    """Ekstrak fitur dari frame OpenCV"""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feature = model(img)
    return feature.squeeze().cpu().numpy()

# =========================
# BUILD PROTOTYPES
# =========================
def build_prototypes(dataset_path, shots=5):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path '{dataset_path}' tidak ditemukan!")
    
    prototypes = {}
    all_features = []
    all_labels = []
    
    print(f"\n Scanning folder: {dataset_path}")
    class_folders = [f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))]
    
    if not class_folders:
        raise ValueError(f"Tidak ada folder kelas di dalam '{dataset_path}'!\n"
                        f"   Struktur yang benar:\n"
                        f"   {dataset_path}/\n"
                        f"   ├── kelas_1/\n"
                        f"   │   ├── gambar1.jpg\n"
                        f"   │   └── gambar2.jpg\n"
                        f"   └── kelas_2/\n"
                        f"       ├── gambar1.jpg\n"
                        f"       └── gambar2.jpg")
    
    print(f"Ditemukan {len(class_folders)} kelas: {class_folders}")

    for class_name in class_folders:
        class_dir = os.path.join(dataset_path, class_name)
        
        # Filter hanya file gambar
        all_files = os.listdir(class_dir)
        image_files = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        if not image_files:
            print(f" Kelas '{class_name}': Tidak ada gambar (total file: {len(all_files)})")
            continue
        
        images = image_files[:shots]
        print(f"✓  Kelas '{class_name}': {len(images)} gambar")

        features = []
        for img_name in images:
            img_path = os.path.join(class_dir, img_name)
            try:
                feat = extract_feature(img_path)
                features.append(feat)
                all_features.append(feat)
                all_labels.append(class_name)
            except Exception as e:
                print(f" Gagal ekstrak {img_name}: {e}")
                continue

        if features:
            prototypes[class_name] = np.mean(features, axis=0)
        else:
            print(f" Kelas '{class_name}': Tidak ada fitur yang berhasil diekstrak")

    if not prototypes:
        raise ValueError(f"GAGAL! Tidak ada prototype yang berhasil dibuat.\n"
                        f"   Pastikan:\n"
                        f"   1. Folder '{dataset_path}' ada\n"
                        f"   2. Ada subfolder untuk setiap kelas\n"
                        f"   3. Setiap subfolder berisi gambar (.jpg/.png)")

    return prototypes, np.array(all_features), np.array(all_labels)

# =========================
# PREDICTION
# =========================
def predict(image_path, prototypes):
    if not prototypes:
        raise ValueError("Prototypes kosong! Dataset tidak ter-load.")
    
    query_feat = extract_feature(image_path)
    scores = {}

    for cls, proto in prototypes.items():
        sim = cosine_similarity(
            query_feat.reshape(1, -1),
            proto.reshape(1, -1)
        )[0][0]
        scores[cls] = sim

    if not scores:
        raise ValueError("Tidak ada scores yang dihitung")
    
    pred_class = max(scores, key=scores.get)
    return pred_class, scores

def predict_from_frame(frame, prototypes):
    """Prediksi dari frame kamera"""
    if not prototypes:
        raise ValueError("Prototypes kosong! Dataset tidak ter-load.")
    
    query_feat = extract_feature_from_frame(frame)
    scores = {}

    for cls, proto in prototypes.items():
        sim = cosine_similarity(
            query_feat.reshape(1, -1),
            proto.reshape(1, -1)
        )[0][0]
        scores[cls] = sim

    if not scores:
        raise ValueError("Tidak ada scores yang dihitung")
    
    pred_class = max(scores, key=scores.get)
    return pred_class, scores

# =========================
# VISUALIZATION (PCA)
# =========================
def visualize_features(features, labels):
    if len(features) == 0:
        messagebox.showerror("Error", "Tidak ada data untuk divisualisasikan!\nPastikan dataset ter-load dengan benar.")
        return
    
    if len(features) < 2:
        messagebox.showerror("Error", "Minimal 2 sampel diperlukan untuk PCA!")
        return
    
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(features)

    plt.figure(figsize=(10, 7))
    unique_labels = np.unique(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
    
    for cls, color in zip(unique_labels, colors):
        idx = labels == cls
        plt.scatter(reduced[idx, 0], reduced[idx, 1], label=cls, s=150, alpha=0.7, 
                   edgecolors='black', linewidths=1.5, color=color)

    plt.legend(fontsize=11, loc='best')
    plt.title("Visualisasi Fitur Daun (PCA)", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Principal Component 1", fontsize=13)
    plt.ylabel("Principal Component 2", fontsize=13)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.show()

# =========================
# GUI APPLICATION
# =========================
class LeafClassifierApp:
    def __init__(self, root, prototypes):
        self.root = root
        self.root.title("Sistem Klasifikasi Daun - Visi Komputer")
        self.root.geometry("1000x700")
        self.root.configure(bg='#2c3e50')
        
        self.prototypes = prototypes
        self.cap = None
        self.is_camera_running = False
        self.frame_count = 0
        self.last_pred = "---"
        self.last_scores = {}
        
        # Header
        header = tk.Frame(root, bg='#34495e', height=80)
        header.pack(fill=tk.X, padx=10, pady=10)
        
        title_label = tk.Label(header, text=" Sistem Klasifikasi Daun", 
                              font=("Arial", 24, "bold"), bg='#34495e', fg='#ecf0f1')
        title_label.pack(pady=15)
        
        # Main Container
        main_container = tk.Frame(root, bg='#2c3e50')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Left Panel - Camera Feed
        left_panel = tk.Frame(main_container, bg='#34495e', relief=tk.RAISED, borderwidth=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        cam_label = tk.Label(left_panel, text=" Camera Feed", 
                            font=("Arial", 14, "bold"), bg='#34495e', fg='#ecf0f1')
        cam_label.pack(pady=10)
        
        self.video_label = tk.Label(left_panel, bg='#2c3e50')
        self.video_label.pack(padx=10, pady=10)
        
        # Right Panel - Results
        right_panel = tk.Frame(main_container, bg='#34495e', relief=tk.RAISED, borderwidth=2, width=350)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5)
        right_panel.pack_propagate(False)
        
        result_label = tk.Label(right_panel, text="Hasil Klasifikasi", 
                               font=("Arial", 14, "bold"), bg='#34495e', fg='#ecf0f1')
        result_label.pack(pady=10)
        
        # Prediction Display
        self.pred_frame = tk.Frame(right_panel, bg='#2c3e50', relief=tk.SUNKEN, borderwidth=2)
        self.pred_frame.pack(padx=10, pady=10, fill=tk.X)
        
        tk.Label(self.pred_frame, text="Kelas Terdeteksi:", 
                font=("Arial", 11, "bold"), bg='#2c3e50', fg='#bdc3c7').pack(pady=5)
        
        self.pred_label = tk.Label(self.pred_frame, text="---", 
                                   font=("Arial", 18, "bold"), bg='#2c3e50', fg='#2ecc71')
        self.pred_label.pack(pady=5)
        
        tk.Label(self.pred_frame, text="Confidence Score:", 
                font=("Arial", 11, "bold"), bg='#2c3e50', fg='#bdc3c7').pack(pady=5)
        
        self.confidence_label = tk.Label(self.pred_frame, text="0.00%", 
                                        font=("Arial", 14), bg='#2c3e50', fg='#3498db')
        self.confidence_label.pack(pady=5)
        
        # Scores Display
        scores_frame = tk.Frame(right_panel, bg='#2c3e50', relief=tk.SUNKEN, borderwidth=2)
        scores_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        tk.Label(scores_frame, text="Semua Skor Similarity:", 
                font=("Arial", 11, "bold"), bg='#2c3e50', fg='#bdc3c7').pack(pady=5)
        
        self.scores_text = tk.Text(scores_frame, height=10, width=30, 
                                   font=("Courier", 10), bg='#34495e', fg='#ecf0f1',
                                   relief=tk.FLAT)
        self.scores_text.pack(padx=5, pady=5, fill=tk.BOTH, expand=True)
        
        # Control Panel
        control_panel = tk.Frame(root, bg='#34495e', height=100)
        control_panel.pack(fill=tk.X, padx=10, pady=10)
        
        btn_style = {'font': ("Arial", 11, "bold"), 'width': 15, 'height': 2}
        
        self.btn_camera = tk.Button(control_panel, text="Buka Kamera", 
                                    command=self.toggle_camera, bg='#27ae60', fg='white', **btn_style)
        self.btn_camera.pack(side=tk.LEFT, padx=10, pady=10)
        
        btn_capture = tk.Button(control_panel, text=" Capture & Analisis", 
                               command=self.capture_image, bg='#3498db', fg='white', **btn_style)
        btn_capture.pack(side=tk.LEFT, padx=10, pady=10)
        
        btn_file = tk.Button(control_panel, text=" Pilih File", 
                            command=self.select_file, bg='#9b59b6', fg='white', **btn_style)
        btn_file.pack(side=tk.LEFT, padx=10, pady=10)
        
        btn_viz = tk.Button(control_panel, text="Visualisasi PCA", 
                           command=self.show_visualization, bg='#e74c3c', fg='white', **btn_style)
        btn_viz.pack(side=tk.LEFT, padx=10, pady=10)
        
        # Status Bar
        self.status_label = tk.Label(root, text="Status: Siap", 
                                    font=("Arial", 10), bg='#34495e', fg='#ecf0f1', 
                                    relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)
    
    def toggle_camera(self):
        if not self.is_camera_running:
            self.start_camera()
        else:
            self.stop_camera()
    
    def start_camera(self):
        # Coba beberapa camera index
        for camera_idx in [0, 1, 2]:
            self.cap = cv2.VideoCapture(camera_idx)
            if self.cap.isOpened():
                # Set resolusi kamera
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                break
        
        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Error", "Tidak dapat membuka kamera!\nPastikan kamera terhubung dan tidak digunakan aplikasi lain.")
            return
        
        self.is_camera_running = True
        self.btn_camera.config(text="⏹️ Stop Kamera", bg='#e74c3c')
        self.status_label.config(text="Status: Kamera aktif - Real-time detection")
        
        # Mulai update camera dengan delay
        self.root.after(100, self.update_camera)
    
    def stop_camera(self):
        self.is_camera_running = False
        if self.cap:
            self.cap.release()
        self.video_label.config(image='', bg='#2c3e50')
        self.btn_camera.config(text="📷 Buka Kamera", bg='#27ae60')
        self.status_label.config(text="Status: Kamera dimatikan")
        
        # Reset display
        self.pred_label.config(text="---")
        self.confidence_label.config(text="0.00%")
        self.scores_text.delete(1.0, tk.END)
    
    def update_camera(self):
        if not self.is_camera_running or not self.cap:
            return
            
        try:
            ret, frame = self.cap.read()
            if not ret:
                self.status_label.config(text="Status: Error membaca frame kamera")
                self.root.after(100, self.update_camera)
                return
            
            # Resize untuk display
            display_frame = cv2.resize(frame, (640, 480))
            
            # Prediksi real-time (setiap 10 frame untuk performa)
            if not hasattr(self, 'frame_count'):
                self.frame_count = 0
            
            self.frame_count += 1
            
            if self.frame_count % 10 == 0:  # Prediksi setiap 10 frame
                try:
                    pred_class, scores = predict_from_frame(frame, self.prototypes)
                    self.last_pred = pred_class
                    self.last_scores = scores
                    
                    # Update hasil
                    self.update_results(pred_class, scores)
                except Exception as e:
                    print(f"Error prediksi: {e}")
                    self.last_pred = "Error"
                    self.last_scores = {}
            
            # Tampilkan hasil di frame
            if hasattr(self, 'last_pred'):
                cv2.putText(display_frame, f"Prediksi: {self.last_pred}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                if hasattr(self, 'last_scores') and self.last_pred in self.last_scores:
                    cv2.putText(display_frame, f"Confidence: {self.last_scores[self.last_pred]*100:.1f}%", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Tambahkan border hijau untuk menunjukkan kamera aktif
            cv2.rectangle(display_frame, (0, 0), (639, 479), (0, 255, 0), 3)
            
            # Convert untuk Tkinter
            frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
            
        except Exception as e:
            print(f"Error dalam update_camera: {e}")
            self.status_label.config(text=f"Status: Error - {str(e)}")
        
        # Schedule next update (30 FPS)
        if self.is_camera_running:
            self.root.after(33, self.update_camera)
    
    def capture_image(self):
        if not self.is_camera_running or not self.cap:
            messagebox.showwarning("Warning", "Silakan buka kamera terlebih dahulu!")
            return
        
        ret, frame = self.cap.read()
        if ret:
            # Simpan sementara
            temp_path = "temp_capture.jpg"
            cv2.imwrite(temp_path, frame)
            
            # Prediksi
            pred_class, scores = predict(temp_path, self.prototypes)
            self.update_results(pred_class, scores)
            
            self.status_label.config(text=f"Status: Gambar di-capture dan dianalisis - Hasil: {pred_class}")
            messagebox.showinfo("Hasil Capture", 
                              f"Kelas: {pred_class}\nConfidence: {scores[pred_class]*100:.2f}%")
    
    def select_file(self):
        file_path = filedialog.askopenfilename(
            title="Pilih Gambar Daun",
            filetypes=[("Image files", "*.jpg *.jpeg *.png"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                pred_class, scores = predict(file_path, self.prototypes)
                self.update_results(pred_class, scores)
                
                # Tampilkan gambar
                img = Image.open(file_path)
                img.thumbnail((640, 480))
                imgtk = ImageTk.PhotoImage(img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
                
                self.status_label.config(text=f"Status: File dianalisis - Hasil: {pred_class}")
            except Exception as e:
                messagebox.showerror("Error", f"Gagal memproses gambar: {str(e)}")
    
    def update_results(self, pred_class, scores):
        self.pred_label.config(text=pred_class)
        self.confidence_label.config(text=f"{scores[pred_class]*100:.2f}%")
        
        # Update scores text
        self.scores_text.delete(1.0, tk.END)
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        for cls, score in sorted_scores:
            self.scores_text.insert(tk.END, f"{cls}: {score:.4f}\n")
    
    def show_visualization(self):
        self.status_label.config(text="Status: Menampilkan visualisasi PCA...")
        visualize_features(features, labels)
    
    def on_closing(self):
        self.stop_camera()
        self.root.destroy()

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    print("=" * 60)
    print("  SISTEM KLASIFIKASI DAUN - VISI KOMPUTER")
    print("=" * 60)
    
    # Validasi dataset path
    if not os.path.exists(DATASET_PATH):
        print(f"\n❌ ERROR: Folder '{DATASET_PATH}' tidak ditemukan!")
        print("\n📋 Cara menggunakan:")
        print(f"   1. Buat folder '{DATASET_PATH}' di direktori yang sama dengan script ini")
        print("   2. Di dalam folder tersebut, buat subfolder untuk setiap kelas daun")
        print("   3. Masukkan gambar daun ke dalam subfolder masing-masing")
        print("\n📁 Contoh struktur:")
        print(f"   {DATASET_PATH}/")
        print("   ├── daun_mangga/")
        print("   │   ├── mangga1.jpg")
        print("   │   ├── mangga2.jpg")
        print("   │   └── mangga3.jpg")
        print("   ├── daun_jambu/")
        print("   │   ├── jambu1.jpg")
        print("   │   └── jambu2.jpg")
        print("   └── daun_pepaya/")
        print("       ├── pepaya1.jpg")
        print("       └── pepaya2.jpg")
        input("\n⏎ Tekan Enter untuk keluar...")
        exit(1)
    
    try:
        print("\n[1/3] Membangun prototype kelas...")
        print("─" * 60)
        prototypes, features, labels = build_prototypes(DATASET_PATH, shots=5)
        print("─" * 60)
        print(f"Berhasil! {len(prototypes)} kelas ter-load")
        print(f"Total fitur: {len(features)}")
        
        if len(prototypes) == 0:
            raise ValueError("Tidak ada kelas yang berhasil dimuat!")
        
        print("\n[2/3] Menginisialisasi GUI...")
        root = tk.Tk()
        app = LeafClassifierApp(root, prototypes)
        
        print("\n[3/3] ✓ Aplikasi siap digunakan!")
        print("\nFitur yang tersedia:")
        print("  • Real-time detection dengan kamera")
        print("  • Capture dan analisis gambar")
        print("  • Upload file gambar")
        print("  • Visualisasi PCA")
        print("\n" + "=" * 60)
        
        root.protocol("WM_DELETE_WINDOW", app.on_closing)
        root.mainloop()
        
    except Exception as e:
        print(f"\n ERROR: {str(e)}")
        print("\n Tips:")
        print("  - Pastikan setiap folder kelas berisi minimal 1 gambar")
        print("  - Format gambar yang didukung: .jpg, .jpeg, .png, .bmp")
        print("  - Pastikan gambar tidak corrupt")
        input("\n⏎ Tekan Enter untuk keluar...")
        exit(1)