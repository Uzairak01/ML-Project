# Bank Customer Exit Prediction: A Leakage-Safe Comparison of Linear, Instance-Based, and Ensemble Classifiers

**Authors:** Uzair Ahmad Khan, Sayed Farasat Ali Chisti  
**Course:** Machine Learning Project  
**Date:** 30 November 2026

## Abstract

Retail banks lose deposits, product fees, and future lending relationships when account holders close or migrate their business. This project treats that attrition event as a supervised binary classification problem on the public Bank Customer Churn Modelling table (10,000 customers; 20.37% leavers). After dropping identifier fields, the remaining demographic, product, and activity attributes were split 70/30 with stratification and prepared with a training-only `ColumnTransformer` (z-score scaling of six continuous fields, one-hot encoding of geography and gender, and passthrough of the two binary flags). Six learners were scored on the same 3,000-row hold-out set: a majority-class Dummy baseline, Logistic Regression, k-nearest neighbours, a single decision tree, Random Forest, and XGBoost. Untuned Random Forest produced the strongest overall ranking (accuracy 86.83%, ROC-AUC 0.8652), yet it recovered fewer than half of the true leavers. Five-fold GridSearchCV with F1 selection and minority-class weighting then raised churn recall to 69% for Random Forest (`n_estimators=200`, `max_depth=12`, `min_samples_split=5`, `class_weight="balanced"`) and 72% for XGBoost (`n_estimators=200`, `max_depth=7`, `learning_rate=0.03`, `scale_pos_weight` equal to the training retained-to-churn ratio). The cost of that recall is lower precision and a drop in accuracy to 84% and 83%, respectively. Product holdings, membership activity, age, balance, and German geography dominate XGBoost’s gain ranking. The practical implication is that the operating model should be chosen from the bank’s relative cost of a missed leaver versus an unnecessary retention contact, not from accuracy alone.

**Index Terms—** bank attrition, binary classification, class imbalance, Random Forest, XGBoost, GridSearchCV.

## I. Introduction

A closed account is not only a lost relationship. It also removes a source of cheap funding, card interchange, and cross-sell inventory, and it forces the institution to spend on acquisition that is typically several times more expensive than keeping an existing customer. Predictive screening cannot explain a person’s motives, but it can flag accounts whose observed profile resembles historical leavers so that relationship managers act while the account is still open.

The modelling difficulty is structural rather than merely computational. In this file, 7,963 customers remain and 2,037 leave, so a constant “stay” rule already scores 79.63% accuracy and contributes nothing to retention. Any serious comparison therefore has to report precision, recall, F1, ROC-AUC, and the two-by-two error counts together. Published CRM work makes the same point: the metric that matters is the one that matches the retention decision, not a single headline percentage [1], [2].

Three questions organise the study.

1. Do the recorded demographics and account statistics contain a usable exit signal beyond the majority-class rule?
2. After imbalance-aware tuning, which ensemble recovers more actual leavers without collapsing the credibility of alerts?
3. Which prepared attributes does the stronger boosting model rely on most, and how should those associations be interpreted?

The corresponding engineering goals are a reproducible split-before-fit pipeline, a six-model hold-out benchmark, and F1-oriented grid search on the two tree ensembles with explicit minority weighting.

## II. Related Work

Linear probability models remain common in subscription and banking attrition studies because coefficients map cleanly onto managerial language [3]–[5]. That transparency comes with a restriction: additive log-odds cannot represent interactions such as “inactive German customers who hold a single product.” Distance-based rules (kNN) and a lone decision tree add non-linearity, but kNN inherits the scale of each column and a single tree is high-variance.

Bagging and boosting were introduced precisely to stabilise and sequentially correct tree errors [6]–[8]. Random Forest averages de-correlated trees [6]. Gradient boosting, and XGBoost in particular, adds regularisation and an efficient split search [9]. Contemporary telecom comparisons still place forests and boosted trees among the strongest tabular options, while stressing that ranking is dataset- and metric-specific [10]–[12].

Because leavers are the minority, empirical-risk minimisation on 0–1 error tends to ignore them [13]. Oversampling methods such as SMOTE can rebalance the training surface [14], provided they never see validation or test rows. This project instead uses cost-sensitive learning: balanced class weights inside Random Forest and `scale_pos_weight` inside XGBoost. Those mechanisms change the training loss without manufacturing synthetic customers.

Finally, a retention score that cannot be audited is difficult to deploy. SHAP values and model-agnostic diagnostics such as DALEX provide local and global explanations [15], [16]. Recent banking and telecom papers likewise insist on leakage-safe encoding and explicit interpretation [17], [18]. The present notebook reports global XGBoost gain importances as a first attribution layer, not as causal effects.

## III. Methodology

### A. Source table and health checks

The Kaggle Bank Customer Churn Modelling file contains 10,000 rows and 14 columns. A full-column audit found zero missing cells and zero duplicate records. Numeric summaries used in the notebook include a mean credit score of 650.5 (range 350–850), mean age 38.9 years (18–92), mean tenure 5.0 years, mean balance about 76,486 (with a large mass at zero), mean product count 1.53, credit-card ownership of 70.6%, active-member rate of 51.5%, and mean estimated salary near 100,090. The binary target `Exited` averages 0.2037.

`RowNumber`, `CustomerId`, and `Surname` were discarded after inspection. They label the row or the person; they do not describe transferable behaviour. Ten predictors remain: `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, and `EstimatedSalary`.

Exploratory plots were drawn on these raw units, before scaling or encoding, and written to the report folder:

- [target class counts](EDA_Target_Distribution.png)
- [churn by geography, gender, product count, and activity](EDA_Categorical_Features.png)
- [age, balance, credit score, and salary by outcome](EDA_Numerical_Distributions.png)
- [pairwise correlations among numeric fields](EDA_Correlation_Matrix.png)

Those views are diagnostic, not features fed to the models. They show a clear minority-class problem and suggest that activity, product mix, age, and country co-vary with exit more visibly than salary or tenure.

### B. Split and preparation

Predictors `X` and label `y` were divided with `test_size=0.30`, `random_state=42`, and `stratify=y`, yielding 7,000 training rows and 3,000 test rows. The hold-out set contains 2,389 retained customers and 611 leavers, matching the original 20.37% exit rate.

A scikit-learn `ColumnTransformer` applies three treatments:

- `StandardScaler` on `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, and `EstimatedSalary`,
- `OneHotEncoder(drop="first", handle_unknown="ignore")` on `Geography` and `Gender`,
- `remainder="passthrough"` for `HasCrCard` and `IsActiveMember`.

The fitted matrix has 11 columns. The transformer is fitted on `X_train` only and then applied to `X_test`, so test means, standard deviations, and category sets cannot leak into training [19]. Dropping the first dummy avoids a perfect linear dependence among geography and gender indicators.

### C. Learners and search

| Role | Algorithm | Notes |
| :--- | :--- | :--- |
| No-skill reference | DummyClassifier (`most_frequent`) | Always predicts the majority training label |
| Linear baseline | Logistic Regression (`max_iter=1000`) | Additive log-odds |
| Local baseline | KNeighborsClassifier | Default neighbours on scaled inputs |
| Rule baseline | DecisionTreeClassifier | Single unpruned tree |
| Bagging ensemble | RandomForestClassifier | Untuned, then class-weighted grid search |
| Boosting ensemble | XGBClassifier (`eval_metric="logloss"`) | Untuned, then `scale_pos_weight` grid search |

All six default models share the same prepared matrices. Tuning is restricted to the two ensembles. Random Forest is searched over `n_estimators ∈ {100, 200}`, `max_depth ∈ {6, 12, 18}`, and `min_samples_split ∈ {2, 5}` with `class_weight="balanced"`. XGBoost is searched over `n_estimators ∈ {100, 200}`, `max_depth ∈ {3, 5, 7}`, and `learning_rate ∈ {0.03, 0.1}` with

$$\texttt{scale\_pos\_weight} = n_{\text{retained, train}} / n_{\text{churned, train}}.$$

Both searches use five-fold `GridSearchCV`, `scoring="f1"`, and `n_jobs=-1`. Cross-validation inside the training partition reduces dependence on one arbitrary validation cut [20]. Software: pandas [21], scikit-learn [19], XGBoost [9], Matplotlib, and Seaborn.

Selected settings from the executed notebook:

- Random Forest: `{max_depth: 12, min_samples_split: 5, n_estimators: 200}`
- XGBoost: `{learning_rate: 0.03, max_depth: 7, n_estimators: 200}`

## IV. Evaluation Metrics

With TP, FP, TN, and FN denoting the four confusion-matrix cells,

$$
\begin{aligned}
\text{Accuracy} &= (TP+TN)/(TP+TN+FP+FN),\\
\text{Precision} &= TP/(TP+FP),\\
\text{Recall} &= TP/(TP+FN),\\
F_1 &= 2\cdot\text{Precision}\cdot\text{Recall}/(\text{Precision}+\text{Recall}).
\end{aligned}
$$

Accuracy answers “how often is the label right?” Precision answers “when the model raises a churn alert, how often is it right?” Recall answers “of the customers who actually left, how many did the model surface?” F1 is the harmonic mean of the last two. ROC-AUC summarises ranking quality across thresholds [22].

For a retention desk, a false negative is a silent departure; a false positive is an extra call or offer. This study therefore treats churn-class recall as the primary operating concern and still reports precision, F1, accuracy, and ROC-AUC so that a high-recall rule that floods the desk with false alarms is visible.

## V. Results and Discussion

**TABLE I. Default models on the 3,000-row stratified hold-out set**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (Dummy) | 0.7963 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.8130 | 0.6316 | 0.1964 | 0.2996 | 0.7881 |
| K-Nearest Neighbors | 0.8447 | 0.6845 | 0.4403 | 0.5359 | 0.8069 |
| Decision Tree | 0.7917 | 0.4888 | 0.4992 | 0.4939 | 0.6828 |
| Random Forest (default) | 0.8683 | 0.7842 | 0.4877 | 0.6014 | 0.8652 |
| XGBoost (default) | 0.8637 | 0.7371 | 0.5139 | 0.6056 | 0.8487 |

The dummy row is the numerical proof that accuracy is not a retention metric: 79.63% correct labels coincide with zero recovered leavers and an AUC of 0.50. Logistic Regression improves ranking (AUC 0.7881) but still finds only 19.64% of the 611 test leavers. kNN raises recall to 44.03% with a usable precision of 68.45%. The unregularised tree reaches about 50% recall but is the weakest discriminator (AUC 0.6828) and even falls below the dummy on accuracy. Default Random Forest leads accuracy, precision, and AUC; default XGBoost leads recall and F1. The grouped-bar chart [Model_Performance_Comparison.png](Model_Performance_Comparison.png) makes that trade-off visible.

**TABLE II. Imbalance-aware GridSearchCV models (F1 selection, five training folds)**

| Model | Best hyperparameters | Accuracy | Churn precision | Churn recall | Churn F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Tuned Random Forest | `max_depth=12`, `min_samples_split=5`, `n_estimators=200`, balanced weights | 0.84 | 0.59 | 0.69 | 0.64 |
| Tuned XGBoost | `learning_rate=0.03`, `max_depth=7`, `n_estimators=200`, `scale_pos_weight` | 0.83 | 0.56 | 0.72 | 0.63 |

Class-0 (retained) scores remain high in both reports (precision 0.92; recall 0.88 for the forest and 0.85 for XGBoost). The change relative to Table I is concentrated on the minority class: forest recall moves from 48.8% to 69%, and XGBoost recall from 51.4% to 72%. Accuracy falls because more retained customers are now flagged. That is the intended effect of `class_weight="balanced"` and `scale_pos_weight`, not an implementation error.

On this hold-out set, tuned XGBoost is the recall-oriented choice (72% of leavers recovered). Tuned Random Forest is slightly more conservative: higher accuracy, higher churn precision (0.59 vs 0.56), and a marginally higher F1 (0.64 vs 0.63). If outreach is cheap relative to the lifetime value of a saved account, XGBoost is the better operating point. If the retention team is capacity-constrained, the forest wastes fewer contacts per true leaver. The four-panel [evaluation figure](Model_Evaluation_Plots.png) shows both confusion matrices, overlayed ROC curves against the no-skill diagonal, and the top ten XGBoost gain scores.

Gain importance is an association ranking on the transformed columns, not a causal ranking. In the executed notebook, product count, active-member status, age, balance, and geography (especially the Germany indicator after `drop="first"`) sit at the top of that list. Credit score, tenure, salary, and card ownership contribute less. Those patterns are consistent with the raw EDA, but they do not license statements such as “adding a product causes churn” or “Germany causes churn.” A production system would still need SHAP explanations, probability calibration, subgroup fairness checks, and a threshold chosen from an explicit cost matrix.

## VI. Conclusion and Future Work

Question 1 is supported: every learning model except the dummy improves on chance ranking, and both default ensembles exceed 0.84 ROC-AUC (0.8652 for Random Forest). The recorded fields therefore carry a real exit signal, while remaining far from perfect individual forecasts. The scores should assist, not replace, relationship decisions.

Question 2 depends on the loss the bank assigns to each error type. After F1-guided, imbalance-aware search, XGBoost attains the higher churn recall (72%) and Random Forest the better precision–F1–accuracy bundle (accuracy 84%, precision 0.59, F1 0.64). Neither default model would have been an acceptable recall-focused deployment.

Question 3 is answered by the XGBoost gain chart: holdings intensity, activity, age, balance, and country membership are the dominant predictive attributes in this snapshot.

Limits follow from the data, not only from the algorithms. The table is a single cross-section with a binary exit flag. It contains no event timestamps, complaint logs, app usage, or records of whether a retention offer was accepted. Future work should therefore use time-respecting validation, sequence models on transaction streams, calibrated probabilities, SHAP dashboards, and a bank-specific cost threshold. A randomised retention trial is the only way to show that acting on the score reduces attrition rather than merely correlating with it.

## References

[1] J. Hadden, A. Tiwari, R. Roy, and D. Ruta, “Computer assisted customer churn management,” *Computers & Operations Research*, vol. 34, no. 10, pp. 2902–2917, 2007, doi: 10.1016/j.cor.2005.11.007.  
[2] S. A. Neslin *et al.*, “Defection detection,” *Journal of Marketing Research*, vol. 43, no. 2, pp. 204–211, 2006, doi: 10.1509/jmkr.43.2.204.  
[3] K. Coussement and D. Van den Poel, “Churn prediction in subscription services,” *Expert Systems with Applications*, vol. 34, no. 1, pp. 313–327, 2008, doi: 10.1016/j.eswa.2006.09.038.  
[4] B. C. M. Lemmens and C. Croux, “Bagging and boosting classification trees to predict churn,” *Journal of Marketing Research*, vol. 43, no. 2, pp. 276–286, 2006, doi: 10.1509/jmkr.43.2.276.  
[5] W. Verbeke *et al.*, “Building comprehensible customer churn prediction models,” *Expert Systems with Applications*, vol. 38, no. 3, pp. 2354–2364, 2011, doi: 10.1016/j.eswa.2010.08.023.  
[6] L. Breiman, “Random forests,” *Machine Learning*, vol. 45, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.  
[7] Y. Freund and R. E. Schapire, “A decision-theoretic generalization of on-line learning,” *Journal of Computer and System Sciences*, vol. 55, no. 1, pp. 119–139, 1997.  
[8] J. H. Friedman, “Greedy function approximation,” *The Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.  
[9] T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. KDD*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.  
[10] R. Krishna *et al.*, “Application of machine learning techniques for churn prediction,” *Results in Engineering*, vol. 24, Art. 103165, 2024, doi: 10.1016/j.rineng.2024.103165.  
[11] K. C. Mouli *et al.*, “An analysis on classification models for customer churn prediction,” *Cogent Engineering*, vol. 11, Art. 2378877, 2024, doi: 10.1080/23311916.2024.2378877.  
[12] M. A. S. and P. M. S., “Explaining customer churn prediction in telecom,” *Machine Learning with Applications*, vol. 17, Art. 100567, 2024, doi: 10.1016/j.mlwa.2024.100567.  
[13] H. He and E. A. Garcia, “Learning from imbalanced data,” *IEEE Trans. Knowledge and Data Engineering*, vol. 21, no. 9, pp. 1263–1284, 2009, doi: 10.1109/TKDE.2008.239.  
[14] N. V. Chawla *et al.*, “SMOTE: Synthetic minority over-sampling technique,” *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002, doi: 10.1613/jair.953.  
[15] S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in *Proc. NeurIPS*, 2017.  
[16] P. Biecek, “DALEX: Explainers for complex predictive models in R,” *Journal of Machine Learning Research*, vol. 19, no. 84, pp. 1–5, 2018.  
[17] M. A. H. *et al.*, “Bank customer churn prediction using a reproducible and explainable ML framework,” in *Proc. IEEE QPAIN*, 2026, doi: 10.1109/QPAIN69676.2026.11545595.  
[18] I. Zerine *et al.*, “Explainable churn prediction in telecom with tabular ML,” *Discover Artificial Intelligence*, vol. 6, Art. 263, 2026, doi: 10.1007/s44163-026-00983-0.  
[19] F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *JMLR*, vol. 12, pp. 2825–2830, 2011.  
[20] R. Kohavi, “A study of cross-validation and bootstrap for accuracy estimation and model selection,” in *Proc. IJCAI*, 1995, pp. 1137–1143.  
[21] W. McKinney, “Data structures for statistical computing in Python,” in *Proc. SciPy*, 2010, pp. 56–61.  
[22] T. Fawcett, “An introduction to ROC analysis,” *Pattern Recognition Letters*, vol. 27, no. 8, pp. 861–874, 2006, doi: 10.1016/j.patrec.2005.10.010.
