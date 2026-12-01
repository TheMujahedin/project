ΓΙΑΒΗΣ ΓΕΩΡΓΙΟΣ 1115202200297 ΛΩΛΑΣ ΔΗΜΗΤΡΙΟΣ 11151300087
# Ανάκτηση Εικόνων με Γεωμετρική Επαλήθευση και Επανακατάταξη (CBIR)

Σύστημα ανάκτησης εικόνων βάσει περιεχομένου (Content-Based Image Retrieval - CBIR) δύο σταδίων σε C++ (C++17)

---

## 1. Αρχιτεκτονική Συστήματος (Δύο Στάδια)

Το σύστημα συνδυάζει την ταχύτητα προσεγγιστικής αναζήτησης διανυσμάτων με την ακρίβεια της επιπεδικής προβολικής γεωμετρίας:

1. **1ο Στάδιο — Ταχεία Ανάκτηση Υποψηφίων (BoVW & Ευρετήρια ANN):**
   * Εξαγωγή τοπικών χαρακτηριστικών **SIFT** ($S=500$ κορυφαία keypoints ανά εικόνα) και κατασκευή $L_2$-κανονικοποιημένων διανυσμάτων **Bag-of-Visual-Words (BoVW)** επί οπτικού λεξικού $K=256$ λέξεων.
   * Υποστήριξη 5 μεθόδων ευρετηρίασης και αναζήτησης:
     * **Exact Search** (`-exact`)
     * **Locality Sensitive Hashing** (`-lsh`)
     * **Randomized Projection Hypercube** (`-hypercube`)
     * **Inverted File Flat** (`-ivfflat`)
     * **Inverted File with Product Quantization** (`-ivfpq`)
   * Ανάκτηση των κορυφαίων $C$ υποψηφίων εικόνων ($\text{Top}_C(Q)$) για κάθε ερώτημα $Q$.

2. **2ο Στάδιο — Γεωμετρική Επαλήθευση & Επανακατάταξη (Spatial Verification):**
   * Για κάθε υποψήφιο $I_j \in \text{Top}_C(Q)$, εκτελείται αντιστοίχιση επί του συνόλου των εξαγόμενων SIFT descriptors με κριτήριο απόρριψης ασάφειας **Lowe Ratio Test** ($d_1 < \rho \cdot d_2$).
   * Εκτίμηση επιπεδικής προβολικής ομογραφίας $H \in \mathbb{R}^{3 \times 3}$ μέσω **Normalized Direct Linear Transform (DLT 4 σημείων)** και **Adaptive RANSAC** (με κατώφλι επαναπροβολής $\tau$, πιθανότητα εμπιστοσύνης $p$ και μέγιστο όριο επαναλήψεων $T$).
   * Τελικός επανυπολογισμός (DLT refit) της ομογραφίας επί όλων των inliers και λεξικογραφική επανακατάταξη των υποψηφίων κατά:
     1. Φθίνον πλήθος γεωμετρικών inliers,
     2. Αύξον διάμεσο σφάλμα επαναπροβολής (median reprojection error),
     3. Αρχική σειρά ανάκτησης του 1ου σταδίου.

---

## 2. Δομή Αρχείων Έργου

* `main.cpp`: Διαχείριση ορισμάτων γραμμής εντολών, φόρτωση συνόλων δεδομένων (HPatches & MIRFlickr-25K), εκτέλεση των 2 σταδίων, υπολογισμός μετρικών αξιολόγησης (`Recall@5`, `Recall@10`, `MAP@10`, `ValidHomographyRate`, `AccurateHomographyRate5px`, `MeanCornerErrorPx`) και καταγραφή αποτελεσμάτων.
* `geometry.h` / `geometry.cpp`: Υλοποίηση Lowe Ratio Test, κανονικοποίησης σημείων (Hartley normalization), Normalized DLT (SVD), Adaptive RANSAC, υπολογισμού σφάλματος επαναπροβολής και εκτίμησης σφάλματος γωνιών (corner error) έναντι των ground-truth ομογραφιών του HPatches.
* `sift_extractor.h` / `sift_extractor.cpp`: Εξαγωγή SIFT keypoints και 128-διάστατων descriptors (με υποστήριξη δυαδικής προσωρινής αποθήκευσης/caching για επιτάχυνση επαναλαμβανόμενων πειραμάτων).
* `bovw.h` / `bovw.cpp`: Εκπαίδευση/φόρτωση οπτικού λεξικού (K-Means) και κβαντισμός SIFT descriptors σε διανύσματα BoVW.
* `lsh.h` / `lsh.cpp`, `hypercube.h` / `hypercube.cpp`, `ivfflat.h` / `ivfflat.cpp`, `ivfpq.h` / `ivfpq.cpp`: Υλοποιήσεις των δομών δεδομένων και αλγορίθμων αναζήτησης πλησιέστερων γειτόνων.
* `Makefile`: Κανόνες μεταγλώττισης του εκτελέσιμου `./verify`.
* `run_experiments.sh`: Script αυτοματοποιημένης εκτέλεσης των 32 πειραματικών ρυθμίσεων (Validation & Test sets).
* `generate_plots.py`: Script Python (`pandas`, `matplotlib`) για τη δημιουργία των συγκεντρωτικών πινάκων (`summary_results.csv`, `illum_vs_viewpoint.csv`) και των γραφημάτων αξιολόγησης (`.png`).
* `exp_results/`: Φάκελος με τα αναλυτικά αρχεία εξόδου (`.txt`) και των 32 εκτελέσεων.

---

## 3. Απαιτήσεις & Μεταγλώττιση (Build)

### Προαπαιτούμενα
* Μεταγλωττιστής `g++` με υποστήριξη **C++17** (και OpenMP εφόσον χρησιμοποιείται)
* Βιβλιοθήκη **OpenCV** (`libopencv-dev`, `pkg-config --cflags --libs opencv4`)
* Python 3 με βιβλιοθήκες `numpy`, `pandas`, `matplotlib` (για τα γραφήματα)

### Μεταγλώττιση
```bash
make clean && make
```
Μετά την επιτυχή μεταγλώττιση παράγεται το εκτελέσιμο `./verify`.

---

## 4. Οδηγίες Εκτέλεσης

### Γενική Σύνταξη
```bash
./verify -hp <hpatches_dir> -mir <mirflickr_dir> -split <split_file> \
         -vocab <K> -S <max_sift> -D <num_distractors> -set <validation|test> \
         <method_flags> -C <candidates> -rho <ratio> -tau <thresh_px> \
         -T <max_iters> -p <confidence> -adaptive <0|1> -seed <seed> -o <output_file>
```

### Παραδείγματα Εκτέλεσης (Test Set, $D = 25.000$)

* **Exact Search:**
  ```bash
  ./verify -hp hpatches -mir ../mirflickr -split split.txt -vocab 256 -S 500 -D 25000 \
           -set test -exact -C 50 -rho 0.8 -tau 3.0 -T 2000 -p 0.99 -adaptive 1 -seed 1 \
           -o exp_results/test_exact_D25000.txt
  ```

* **LSH:**
  ```bash
  ./verify -hp hpatches -mir ../mirflickr -split split.txt -vocab 256 -S 500 -D 25000 \
           -set test -lsh -k 4 -L 5 -w 0.05 -C 50 -rho 0.8 -tau 3.0 -T 2000 -p 0.99 \
           -adaptive 1 -seed 1 -o exp_results/test_lsh_D25000.txt
  ```

* **Hypercube:**
  ```bash
  ./verify -hp hpatches -mir ../mirflickr -split split.txt -vocab 256 -S 500 -D 25000 \
           -set test -hypercube -kproj 10 -w 0.05 -M 1500 -probes 30 -C 50 -rho 0.8 \
           -tau 3.0 -T 2000 -p 0.99 -adaptive 1 -seed 1 -o exp_results/test_hypercube_D25000.txt
  ```

* **IVFFlat:**
  ```bash
  ./verify -hp hpatches -mir ../mirflickr -split split.txt -vocab 256 -S 500 -D 25000 \
           -set test -ivfflat -kclusters 158 -nprobe 8 -C 50 -rho 0.8 -tau 3.0 -T 2000 \
           -p 0.99 -adaptive 1 -seed 1 -o exp_results/test_ivfflat_D25000.txt
  ```

* **IVFPQ:**
  ```bash
  ./verify -hp hpatches -mir ../mirflickr -split split.txt -vocab 256 -S 500 -D 25000 \
           -set test -ivfpq -kclusters 158 -nprobe 8 -M 16 -nbits 8 -C 50 -rho 0.8 \
           -tau 3.0 -T 2000 -p 0.99 -adaptive 1 -seed 1 -o exp_results/test_ivfpq_D25000.txt
  ```

### Αναπαραγωγή Πειραμάτων & Γραφημάτων
Για την εκτέλεση ολόκληρου του πειραματικού πρωτοκόλλου (12 πειράματα Validation Set + 20 πειράματα Test Set) και την εξαγωγή των συγκεντρωτικών CSV/PNG:
```bash
bash run_experiments.sh
python3 generate_plots.py
```

---

## 5. Σύνοψη Αποτελεσμάτων (Test Set, $D = 25.000$)

* **Βέλτιστες Υπερπαράμετροι (Validation Set):** $C = 50$, $\rho = 0.8$, $\tau = 3.0\text{ px}$, $T = 2000$, $p = 0.99$.
* **Βελτίωση Ανάκτησης:** Το `MeanMAP@10` αυξάνεται από **`0.0589`** (1ο στάδιο BoVW) σε **`0.4174`** (2ο στάδιο RANSAC) σε όλες τις μεθόδους (`+608%`).
* **Illumination vs Viewpoint:** Στις ακολουθίες μεταβολής φωτισμού (`i_*`), το `MAP@10` αυξάνεται από **`0.1231`** σε **`0.8727`**, ενώ στις ακολουθίες μεγάλης μεταβολής οπτικής γωνίας (`v_*`) παραμένει **`0.0000`** λόγω αδυναμίας του BoVW 1ου σταδίου να ανακτήσει τις σχετικές εικόνες εντός $\text{Top}_{50}(Q)$.
* **Ακρίβεια Ομογραφίας:** **`43.48%`** έγκυρες ομογραφίες (`ValidHomographyRate`) και **`40.87%`** ακριβείς ομογραφίες με μέσο σφάλμα γωνιών $< 5\text{ px}$ (`AccurateHomographyRate5px`).
