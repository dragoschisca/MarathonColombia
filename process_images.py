import os
import random
from PIL import Image
from torchvision import transforms
import shutil

# =========================
# 1️⃣ Setări directoare
# =========================
train_dir = "data/train"
val_dir = "data/val"
augmented_dir = "data/train_augmented"  # unde vor fi salvate imaginile augmentate
os.makedirs(augmented_dir, exist_ok=True)

classes = os.listdir(train_dir)

# =========================
# 2️⃣ Parametri augmentare
# =========================
augment_transform = transforms.Compose([
    transforms.RandomRotation(15),  # rotire ±15°
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # luminozitate/contrast
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1))  # translatie + zoom
])



# =========================
# 3️⃣ Curățare și copiere
# =========================
def is_blurry(image_path, threshold=50):
    """Detectează imaginile neclare."""
    import cv2
    img = cv2.imread(image_path, 0)
    return cv2.Laplacian(img, cv2.CV_64F).var() < threshold


for cls in classes:
    class_dir = os.path.join(train_dir, cls)
    images = os.listdir(class_dir)

    # Crează director pentru clasa în augmented_dir
    out_cls_dir = os.path.join(augmented_dir, cls)
    os.makedirs(out_cls_dir, exist_ok=True)

    for img_name in images:
        img_path = os.path.join(class_dir, img_name)

        # Curățare: șterge imaginile prea neclare
        if is_blurry(img_path):
            print(f"Șters imagine neclară: {img_path}")
            continue

        # Copiere imagine curată în directorul augmentat
        shutil.copy(img_path, out_cls_dir)

# =========================
# 4️⃣ Echilibrarea claselor
# =========================
# Determină clasa cu cele mai multe imagini
num_images_per_class = {cls: len(os.listdir(os.path.join(augmented_dir, cls))) for cls in classes}
max_count = max(num_images_per_class.values())

for cls in classes:
    cls_path = os.path.join(augmented_dir, cls)
    images = os.listdir(cls_path)
    num_to_add = max_count - len(images)

    for i in range(num_to_add):
        img_name = random.choice(images)
        img = Image.open(os.path.join(cls_path, img_name))

        # Aplică augmentare și salvează
        aug_img = augment_transform(img)
        aug_img.save(os.path.join(cls_path, f"aug_{i}_{img_name}"))

# =========================
# 5️⃣ Validare
# =========================
# Asigură-te că setul de validare rămâne neatins
for cls in os.listdir(val_dir):
    print(f"{cls}: {len(os.listdir(os.path.join(val_dir, cls)))} imagini")

print("✅ Preprocesare și augmentare completă!")
