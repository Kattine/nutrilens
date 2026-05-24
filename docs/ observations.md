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

## Day 2

### CLIP feature extraction
- Model: ViT-B/32 (OpenAI weights)
- Device: MPS (Apple Silicon)
- Output dims: 512 (L2-normalized)
- Time: ~5-8 min for all splits

### XGBoost + Optuna (40 trials)
- Val Macro-F1: 0.9680
- Test Macro-F1: **0.9724**
- Test Top-1: 0.9719
- Test Top-3: 0.9958

### Best hyperparameters
- max_depth=9, lr=0.170, n_estimators=229
- subsample=0.82, colsample_bytree=0.65
- min_child_weight=9, reg_lambda=0.01

### Key finding
- Frozen CLIP + XGB > Singla 2016 GoogLeNet (83.6%) by +13.6pp
- All per-class F1 > 0.95
- **Benchmark is saturated** → reframe narrative: focus on interpretability and real-world robustness, not accuracy

### Predicted vs actual confusion pairs
- Predicted Rice↔Noodles confusion → DID NOT MATERIALIZE (Rice F1 = 0.9845)
- Predicted Bread/Dessert/Dairy ambiguity → CONFIRMED (lowest 3 classes)
- New finding: Egg is unexpectedly hard (varied forms)

### TODO before Day 3
- [ ] Collect ~35 real-world test images
- [ ] Run CLIP feature extraction on real-world set too

---

## Day 3
(待填)

---

## Day 4
(待填)

---

## Day 5
(待填)