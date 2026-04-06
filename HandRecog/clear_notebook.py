import json

# Load the notebook
with open('keypoint_classification_EN.ipynb', 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# Clear outputs from all cells
for cell in notebook['cells']:
    if 'outputs' in cell:
        cell['outputs'] = []

# Save the notebook
with open('keypoint_classification_EN.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Notebook outputs cleared.")
