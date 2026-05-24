# NutriLens — Project Observations

> Discoveries, decisions, and to-dos are noted while working. When writing reports, copy the relevant paragraphs into the corresponding sections.

---

## Day 1 (Date: YYYY-MM-DD)

### Dataset facts (for Report §2)
- Total images: 16,643
- Classes: 11
- Splits: train 9,866 / val 3,430 / test 3,347 (≈ 59/21/20%)
- Class imbalance ratio: **5.3×** (Dessert 2500 vs Rice 472)
- Median minimum-side: **512 px** (resize to 224 is safe)

### Label ambiguity findings (for Report §2 + §4 + §7)
- Pizza appears in `Bread` class (also visually overlaps Meat, Dairy)
- French fries / potato dishes appear in `Bread` class
- Cheesecake / cream-based items appear in `Dairy product` class
- → Motivates Top-3 metric as complement to Top-1
- → Provides natural upper bound on achievable accuracy

### Predicted confusion pairs (verify against confusion matrix in Day 2-3)
- Rice ↔ Noodles-Pasta (fried versions look alike)
- Fried food ↔ Vegetable-Fruit (fries vs other potato/veg)
- Bread ↔ Meat / Dessert (pizza, sweet breads)
- Soup ↔ Dairy product (creamy soups)
- Dessert ↔ Dairy product (cheesecake)

### Naive baseline result
- Majority class: Dessert (or Soup, tied at 2500)
- Macro-F1: **0.0236**
- Top-1 Accuracy: **14.94%**
- Top-3 Accuracy: 0.3678 (not meaningful for naive)

### Decisions made
- venv (not conda), Python 3.12
- Stratified split: skipped, used dataset-provided split
- Primary metric: Macro-F1 (due to class imbalance)
- Real-world test set: ~35 images, deferred to Day 2 evening

### TODO before Day 2
- [ ] Browse 5 prior work abstracts, refine `references.bib`
- [ ] (optional) start collecting real-world test set

---

## Day 2 (Date: YYYY-MM-DD)

### CLIP feature extraction
- Model: ViT-B/32 pretrained on OpenAI weights
- Device: ...
- Time: ...
- Output dims: 512

### XGBoost + Optuna tuning
- Best Macro-F1 (val): ...
- Best hyperparameters: ...
- Test set results: ...

### Observations
- ...

---

## Day 3
(待填)

---

## Day 4
(待填)

---

## Day 5
(待填)