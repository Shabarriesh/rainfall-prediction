import json

with open('rainfall_prediction.ipynb', 'r') as f:
    nb = json.load(f)

new_cells = []
for cell in nb.get('cells', []):
    source = ''.join(cell.get('source', []))
    if 'df_downsampled' in source:
        continue # skip any old cells referencing df_downsampled that weren't cleaned up
    new_cells.append(cell)

nb['cells'] = new_cells

with open('rainfall_prediction.ipynb', 'w') as f:
    json.dump(nb, f, indent=2)
