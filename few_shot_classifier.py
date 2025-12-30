import os
import torch
import numpy as np
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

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

# =========================
# BUILD PROTOTYPES
# =========================
def build_prototypes(dataset_path, shots=5):
    prototypes = {}
    all_features = []
    all_labels = []

    for class_name in os.listdir(dataset_path):
        class_dir = os.path.join(dataset_path, class_name)
        images = os.listdir(class_dir)[:shots]

        features = []
        for img_name in images:
            img_path = os.path.join(class_dir, img_name)
            feat = extract_feature(img_path)
            features.append(feat)

            all_features.append(feat)
            all_labels.append(class_name)

        prototypes[class_name] = np.mean(features, axis=0)

    return prototypes, np.array(all_features), np.array(all_labels)

# =========================
# PREDICTION
# =========================
def predict(image_path, prototypes):
    query_feat = extract_feature(image_path)
    scores = {}

    for cls, proto in prototypes.items():
        sim = cosine_similarity(
            query_feat.reshape(1, -1),
            proto.reshape(1, -1)
        )[0][0]
        scores[cls] = sim

    pred_class = max(scores, key=scores.get)
    return pred_class, scores

# =========================
# VISUALIZATION (PCA)
# =========================
def visualize_features(features, labels):
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(features)

    plt.figure(figsize=(6, 5))
    for cls in np.unique(labels):
        idx = labels == cls
        plt.scatter(reduced[idx, 0], reduced[idx, 1], label=cls)

    plt.legend()
    plt.title("Visualisasi Fitur Daun (PCA)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.show()

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    print("Membangun prototype kelas...")
    prototypes, features, labels = build_prototypes(DATASET_PATH, shots=5)

    print("Visualisasi fitur...")
    visualize_features(features, labels)

    # contoh test
    test_image = input("Masukkan path gambar daun uji: ")
    pred, scores = predict(test_image, prototypes)

    print("\nHasil Prediksi:")
    print("Prediksi kelas :", pred)
    print("Similarity score:")
    for k, v in scores.items():
        print(f"{k} : {v:.4f}")
