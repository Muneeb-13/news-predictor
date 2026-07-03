# Predicting High-Popularity Online News with Business-Aligned Machine Learning

This is the final M516 Business Project in Big Data & AI submission folder. The project predicts whether an online news article is likely to reach the top quartile of social shares, using the UCI Online News Popularity dataset.

## Project Links

- Dataset page: https://archive.ics.uci.edu/dataset/332/online+news+popularity
- Dataset DOI: https://doi.org/10.24432/C5NS3V
- Direct dataset download used by the code: https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip
- Demo video link: add your uploaded video link here after recording.

## Why This Topic Is Stronger

The previous TikTok project used a very small dataset, which made the metrics unstable. This rebuilt project uses a well-known public dataset with about 39k news articles, 58 predictive features, no missing values reported by UCI, and an academic citation. It also adds a business-specific decision rule: missing a genuinely high-potential article is treated as more costly than sending an extra article for human review.

## Folder Structure

```text
final_submission_online_news_popularity/
  data/                         # downloaded dataset after running the script
  docs/video_script.md           # 3-5 minute demo guide
  outputs/                       # generated metrics, figures, predictions, model
  report/                        # final report PDF
  src/train.py                   # full reproducible ML pipeline
  requirements.txt
  README.md
```

## How To Run

Create and activate a Python environment, then install requirements:

```bash
pip install -r requirements.txt
```

Run the full pipeline:

```bash
python src/train.py
```

The script downloads the UCI dataset automatically, trains the models, selects a final threshold using validation data, and writes all outputs into `outputs/`.

## Main Results

The final business decision model is `random_forest`, selected by validation business cost. The default 0.50 threshold gives a conservative model, while the selected 0.28 threshold is better aligned with the business use case because it catches more high-potential articles.

Key test-set result at the business threshold:

- Recall: about 0.84 for high-popularity articles
- Precision: about 0.34
- F1-score: about 0.48
- ROC-AUC: about 0.72

Interpretation: the system is useful as a first-pass editorial/promotion filter. It should not automatically spend budget; it should shortlist candidate articles for human review because false positives are still common.

## Important Output Files

- `outputs/cv_metrics.csv`: cross-validation metrics for all real models
- `outputs/test_metrics_default_threshold.csv`: held-out test metrics at threshold 0.50
- `outputs/model_threshold_selection_validation.csv`: validation-based business threshold selection
- `outputs/threshold_sweep_validation.csv`: threshold sweep table
- `outputs/test_predictions.csv`: test predictions and probabilities
- `outputs/feature_importance.csv`: permutation-importance results
- `outputs/best_model.joblib`: saved final model
- `outputs/model_comparison.png`: model comparison figure
- `outputs/confusion_matrix_business_threshold.png`: final confusion matrix figure
- `outputs/feature_importance.png`: explainability figure

## Citation

Fernandes, K., Vinagre, P., Cortez, P., & Sernadela, P. (2015). Online News Popularity [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NS3V
