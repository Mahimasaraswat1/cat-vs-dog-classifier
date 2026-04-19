import os
import shutil
import random

base_dir = "dataset"
cat_dir = "/Users/muskansaraswat/Downloads/PetImages/Cat"
dog_dir = "/Users/muskansaraswat/Downloads/PetImages/Dog"

cats = os.listdir(cat_dir)
dogs = os.listdir(dog_dir)

random.shuffle(cats)
random.shuffle(dogs)

split_ratio = 0.8

def split_and_copy(files, source, category):
    split = int(len(files) * split_ratio)
    train_files = files[:split]
    test_files = files[split:]

    for f in train_files:
        shutil.copy(os.path.join(source, f), f"{base_dir}/train/{category}/{f}")
    
    for f in test_files:
        shutil.copy(os.path.join(source, f), f"{base_dir}/test/{category}/{f}")

split_and_copy(cats, cat_dir, "cats")
split_and_copy(dogs, dog_dir, "dogs")

print("Dataset ready!")