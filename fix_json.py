import json
with open('rainfall_prediction.ipynb', 'r') as f:
    nb = json.load(f)

for cell in nb.get('cells', []):
    if 'id' in cell:
        del cell['id']

with open('rainfall_prediction.ipynb', 'w') as f:
    json.dump(nb, f, indent=2)
