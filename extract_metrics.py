import json

with open('rainfall_prediction.ipynb', 'r') as f:
    nb = json.load(f)

for cell in nb.get('cells', []):
    if cell.get('cell_type') == 'code':
        source = "".join(cell.get('source', []))
        outputs = cell.get('outputs', [])
        for out in outputs:
            if out.get('output_type') == 'stream':
                text = "".join(out.get('text', []))
                if 'class distribution' in source or 'Confusion Matrix' in source or 'cross_val_score' in source or 'loaded model' in source:
                    print(f"--- Output for:\n{source[:50]}...\n---\n{text}")
