import zipfile
import os

zip_path = r"c:\Users\11326\Desktop\Data agent\TQA-Bench\symDataset.zip"
extract_path = r"c:\Users\11326\Desktop\Data agent\TQA-Bench"

print(f"Extracting {zip_path} to {extract_path}")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)
print("Done!")
