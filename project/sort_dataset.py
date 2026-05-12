import os, shutil

SOURCE_DIR = r"C:\Users\colli\Downloads\dogs-vs-cats\train\train"  # ← change this to where your extracted images are

DIRS = [
    "project/data/train/cats", "project/data/train/dogs",
    "project/data/validation/cats", "project/data/validation/dogs"
]
for d in DIRS:
    os.makedirs(d, exist_ok=True)

cat_imgs = sorted([f for f in os.listdir(SOURCE_DIR) if f.startswith("cat")])
dog_imgs = sorted([f for f in os.listdir(SOURCE_DIR) if f.startswith("dog")])

def copy_images(file_list, dest, count):
    for fname in file_list[:count]:
        shutil.copy(os.path.join(SOURCE_DIR, fname), os.path.join(dest, fname))

copy_images(cat_imgs, "project/data/train/cats",      800)
copy_images(cat_imgs[800:], "project/data/validation/cats", 200)
copy_images(dog_imgs, "project/data/train/dogs",      800)
copy_images(dog_imgs[800:], "project/data/validation/dogs", 200)

print("Done! Dataset sorted successfully.")