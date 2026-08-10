import nbformat
import json

def process_notebook(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    new_cells = []
    
    # 1. Problem Statement
    new_cells.append(nbformat.v4.new_markdown_cell('# Rainfall Prediction Using Machine Learning\n\n## 1. Problem Statement\nPredicting rainfall is essential for planning and resource management. This project builds a predictive model to classify whether it will rain based on weather features.'))

    # Iterate through original cells and modify them
    i = 0
    while i < len(nb.cells):
        cell = nb.cells[i]
        source = cell.source
        
        # Drop imports if it's the very first code cell
        if 'import numpy as np' in source:
            source = source.replace('import pickle', 'import joblib\nfrom sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score')
            cell.source = source
            new_cells.append(cell)
            i += 1
            continue

        if '/content/Rainfall.csv' in source:
            new_cells.append(nbformat.v4.new_markdown_cell('## 2. Dataset\nThe dataset contains daily weather attributes. Target is `rainfall`.'))
            new_cells.append(nbformat.v4.new_markdown_cell('## 3. Data Loading\nLoading the dataset from local path.'))
            source = source.replace('/content/Rainfall.csv', './Rainfall.csv')
            cell.source = source
            new_cells.append(cell)
            i += 1
            continue

        if 'df.isnull().sum()' in source and 'df.head()' not in source and len(new_cells) < 15:
            # We are near data cleaning
            # Let's check if we already added Data Cleaning header
            if not any('## 4. Data Cleaning' in c.source for c in new_cells if c.cell_type == 'markdown'):
                new_cells.append(nbformat.v4.new_markdown_cell('## 4. Data Cleaning\nHandling missing values and unnecessary columns.'))

        if 'sns.set(style=' in source:
            new_cells.append(nbformat.v4.new_markdown_cell('## 5. Exploratory Data Analysis\nVisualizing the distribution of features.'))

        if 'df.drop(columns=[\'maxtemp\', \'temparature\', \'mintemp\'])' in source:
            new_cells.append(nbformat.v4.new_markdown_cell('## 6. Feature Engineering and Feature Selection\nDropping `maxtemp`, `temparature`, and `mintemp` due to high correlation and redundancy.'))
            
        if 'df_majority = df[df.rainfall == 1]' in source:
            # We are at the class balancing part. We need to replace all these cells up to train_test_split.
            # Skip cells until we find train_test_split
            while i < len(nb.cells) and 'train_test_split' not in nb.cells[i].source:
                i += 1
            
            # Now i is at train_test_split. Skip it as well.
            i += 1
            
            # Insert our new cells for train_test_split and class balancing
            new_cells.append(nbformat.v4.new_markdown_cell('## 7. Train-Test Split\nSplit features and target first to prevent data leakage.'))
            split_code = (
                "X = df.drop(columns=['rainfall'])\n"
                "y = df['rainfall']\n\n"
                "print('Original class distribution:')\n"
                "print(y.value_counts())\n\n"
                "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"
            )
            new_cells.append(nbformat.v4.new_code_cell(split_code))
            
            new_cells.append(nbformat.v4.new_markdown_cell('## 8. Class Balancing\nBalancing ONLY the training data using downsampling of the majority class.'))
            balance_code = (
                "train_data = pd.concat([X_train, y_train], axis=1)\n"
                "df_majority = train_data[train_data.rainfall == 1]\n"
                "df_minority = train_data[train_data.rainfall == 0]\n\n"
                "df_majority_downsampled = resample(df_majority, replace=False, n_samples=len(df_minority), random_state=42)\n"
                "train_data_downsampled = pd.concat([df_majority_downsampled, df_minority])\n"
                "train_data_downsampled = train_data_downsampled.sample(frac=1, random_state=42).reset_index(drop=True)\n\n"
                "X_train = train_data_downsampled.drop(columns=['rainfall'])\n"
                "y_train = train_data_downsampled['rainfall']\n\n"
                "print('Training class distribution after balancing:')\n"
                "print(y_train.value_counts())\n\n"
                "print('Untouched Test set class distribution:')\n"
                "print(y_test.value_counts())"
            )
            new_cells.append(nbformat.v4.new_code_cell(balance_code))
            continue
            
        if 'RandomForestClassifier(random_state=42)' in source:
            new_cells.append(nbformat.v4.new_markdown_cell('## 9. Random Forest Model\nSetting up the Random Forest Classifier.'))
            
        if 'GridSearchCV(' in source:
            new_cells.append(nbformat.v4.new_markdown_cell('## 10. Hyperparameter Tuning with GridSearchCV\nFinding the best hyperparameters.'))
            
        if 'cross_val_score(' in source:
            new_cells.append(nbformat.v4.new_markdown_cell('## 11. Cross-Validation\nEvaluating model consistency.'))
            
        if 'confusion_matrix(' in source:
            new_cells.append(nbformat.v4.new_markdown_cell('## 12. Model Evaluation\nEvaluating accuracy, precision, recall, f1-score, and ROC-AUC on the untouched test set.'))
            eval_code = (
                "y_pred = best_rf_model.predict(X_test)\n"
                "y_pred_proba = best_rf_model.predict_proba(X_test)[:, 1]\n\n"
                "print('Confusion Matrix:')\n"
                "print(confusion_matrix(y_test, y_pred))\n"
                "print('\\nClassification Report:')\n"
                "print(classification_report(y_test, y_pred))\n\n"
                "acc = accuracy_score(y_test, y_pred)\n"
                "prec = precision_score(y_test, y_pred)\n"
                "rec = recall_score(y_test, y_pred)\n"
                "f1 = f1_score(y_test, y_pred)\n"
                "roc_auc = roc_auc_score(y_test, y_pred_proba)\n\n"
                "print(f'Accuracy: {acc:.4f}')\n"
                "print(f'Precision: {prec:.4f}')\n"
                "print(f'Recall: {rec:.4f}')\n"
                "print(f'F1-score: {f1:.4f}')\n"
                "print(f'ROC-AUC Score: {roc_auc:.4f}')"
            )
            new_cells.append(nbformat.v4.new_code_cell(eval_code))
            i += 1
            # Skip the next few cells that might be empty or redundant
            while i < len(nb.cells) and ('accuracy_score' in nb.cells[i].source or 'y_pred =' in nb.cells[i].source):
                i += 1
            continue

        if 'input_data = (' in source:
            new_cells.append(nbformat.v4.new_markdown_cell('## 13. Sample Prediction\nDemonstrating a sample prediction using the trained model based on learned weather patterns.'))
            
        if 'model_data = {' in source or 'pickle.dump(' in source:
            new_cells.append(nbformat.v4.new_markdown_cell('## 14. Model Saving\nSaving the trained model using joblib.'))
            save_code = (
                "# save model\n"
                "joblib.dump(best_rf_model, 'rainfall_random_forest.joblib')\n\n"
                "# demonstrate loading the model\n"
                "loaded_model = joblib.load('rainfall_random_forest.joblib')\n"
                "loaded_pred = loaded_model.predict(input_df)\n"
                "print('Prediction from loaded model:', 'rainfall' if loaded_pred[0] == 1 else 'no rainfall')"
            )
            new_cells.append(nbformat.v4.new_code_cell(save_code))
            
            new_cells.append(nbformat.v4.new_markdown_cell('## 15. Conclusion\nThe model successfully identifies patterns indicative of rainfall using the Random Forest algorithm.'))
            break

        # Remove redundant markdown cells
        if cell.cell_type == 'markdown' and '**model evaluation**' in source:
            i += 1
            continue
        if cell.cell_type == 'markdown' and '**Exploratary data analysis(EDA)**' in source:
            i += 1
            continue
        if cell.cell_type == 'markdown' and '**Data Collection and processing**' in source:
            i += 1
            continue
        if cell.cell_type == 'markdown' and '# importing the dependencies' in source:
            i += 1
            continue

        new_cells.append(cell)
        i += 1

    nb.cells = new_cells
    
    with open(file_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

if __name__ == '__main__':
    process_notebook('/Users/shabarriesharjarapu/Desktop/Reduce the amount of push notification/rainfall-prediction/rainfall_prediction.ipynb')
