#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <filesystem>
#include <cmath>
#include <unordered_map>
#include <random>
#include <iomanip>

namespace fs = std::filesystem;

#include "features.h"
#include "geometry.h"
#include "metrics.h"
#include "ExactSearch.h"
#include "lsh.h"
#include "hypercube.h"
#include "ivfflat.h"
#include "ivfpq.h"

struct SplitInfo {
    std::string seq_name;
    std::string set_type; // "train", "validation", "test"
};

struct RankedCandidate {
    std::string id;
    int initial_rank;
    bool valid_homography = false;
    int inliers = 0;
    double median_error = -1.0; // -1.0 => NA
    Eigen::Matrix3d H = Eigen::Matrix3d::Identity();
};

std::vector<SplitInfo> read_split_file(const std::string& path) {
    std::vector<SplitInfo> splits;
    std::ifstream infile(path);
    std::string line;
    while (std::getline(infile, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string seq, type;
        if (ss >> seq >> type) {
            if (!type.empty() && type.back() == '.') type.pop_back();
            splits.push_back({seq, type});
        }
    }
    return splits;
}

void load_mir_bow_cache(const std::string& cache_file, std::vector<ImageRecord>& cached_mir) {
    std::ifstream in(cache_file, std::ios::binary);
    if (!in.is_open()) return;

    size_t count = 0;
    if (!in.read(reinterpret_cast<char*>(&count), sizeof(count))) return;
    cached_mir.resize(count);

    for (size_t i = 0; i < count; ++i) {
        size_t id_len = 0;
        in.read(reinterpret_cast<char*>(&id_len), sizeof(id_len));
        cached_mir[i].id.resize(id_len);
        in.read(&cached_mir[i].id[0], id_len);

        cached_mir[i].sequence_id = "";
        cached_mir[i].img_index = 0;
        cached_mir[i].is_query = false;

        size_t vec_len = 0;
        in.read(reinterpret_cast<char*>(&vec_len), sizeof(vec_len));
        cached_mir[i].bow_vec.resize(vec_len);
        in.read(reinterpret_cast<char*>(cached_mir[i].bow_vec.data()), vec_len * sizeof(float));
    }
}

void save_mir_bow_cache(const std::string& cache_file, const std::vector<ImageRecord>& cached_mir) {
    std::ofstream out(cache_file, std::ios::binary);
    if (!out.is_open()) return;

    size_t count = cached_mir.size();
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));

    for (size_t i = 0; i < count; ++i) {
        size_t id_len = cached_mir[i].id.size();
        out.write(reinterpret_cast<const char*>(&id_len), sizeof(id_len));
        out.write(cached_mir[i].id.data(), id_len);

        size_t vec_len = cached_mir[i].bow_vec.size();
        out.write(reinterpret_cast<const char*>(&vec_len), sizeof(vec_len));
        out.write(reinterpret_cast<const char*>(cached_mir[i].bow_vec.data()), vec_len * sizeof(float));
    }
}

int main(int argc, char* argv[]) {
    // Κοινές παράμετροι 1ης εργασίας
    std::string hp_dir, mir_dir, split_file, set_type = "validation", output_file = "results.txt";
    int vocab_K = 256;
    int S_max = 500;
    int D_mir = 1000;
    unsigned int seed = 42;

    // Μέθοδος ανάκτησης
    std::string method = "exact";

    // Παράμετροι μεθόδων ανάκτησης
    int lsh_k = 4, lsh_L = 5;
    double lsh_w = 0.05;

    int cube_kproj = 10, cube_M = 500, cube_probes = 10;
    double cube_w = 0.05;

    int ivf_kclusters = -1, ivf_nprobe = 5;
    int pq_M = 16, pq_nbits = 8;

    // Νέες παράμετροι 2ης εργασίας (Γεωμετρική επαλήθευση & RANSAC)
    int C_cand = 50;
    double rho = 0.8;
    double tau = 3.0;
    int T_max = 2000;
    double p_conf = 0.99;
    int adaptive_flag = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-hp" && i + 1 < argc) hp_dir = argv[++i];
        else if (arg == "-mir" && i + 1 < argc) mir_dir = argv[++i];
        else if (arg == "-split" && i + 1 < argc) split_file = argv[++i];
        else if (arg == "-vocab" && i + 1 < argc) vocab_K = std::stoi(argv[++i]);
        else if (arg == "-S" && i + 1 < argc) S_max = std::stoi(argv[++i]);
        else if (arg == "-D" && i + 1 < argc) D_mir = std::stoi(argv[++i]);
        else if (arg == "-set" && i + 1 < argc) set_type = argv[++i];
        else if (arg == "-o" && i + 1 < argc) output_file = argv[++i];
        else if (arg == "-seed" && i + 1 < argc) seed = static_cast<unsigned int>(std::stoul(argv[++i]));
        else if (arg == "-exact") method = "exact";
        else if (arg == "-lsh") method = "lsh";
        else if (arg == "-hypercube") method = "hypercube";
        else if (arg == "-ivfflat") method = "ivfflat";
        else if (arg == "-ivfpq") method = "ivfpq";
        else if (arg == "-k" && i + 1 < argc) lsh_k = std::stoi(argv[++i]);
        else if (arg == "-L" && i + 1 < argc) lsh_L = std::stoi(argv[++i]);
        else if (arg == "-w" && i + 1 < argc) {
            double w_val = std::stod(argv[++i]);
            lsh_w = w_val;
            cube_w = w_val;
        }
        else if (arg == "-kproj" && i + 1 < argc) cube_kproj = std::stoi(argv[++i]);
        else if (arg == "-M" && i + 1 < argc) {
            int m_val = std::stoi(argv[++i]);
            cube_M = m_val;
            pq_M = m_val;
        }
        else if (arg == "-probes" && i + 1 < argc) cube_probes = std::stoi(argv[++i]);
        else if (arg == "-kclusters" && i + 1 < argc) ivf_kclusters = std::stoi(argv[++i]);
        else if (arg == "-nprobe" && i + 1 < argc) ivf_nprobe = std::stoi(argv[++i]);
        else if (arg == "-nbits" && i + 1 < argc) pq_nbits = std::stoi(argv[++i]);
        // Νέες παράμετροι
        else if (arg == "-C" && i + 1 < argc) C_cand = std::stoi(argv[++i]);
        else if (arg == "-rho" && i + 1 < argc) rho = std::stod(argv[++i]);
        else if (arg == "-tau" && i + 1 < argc) tau = std::stod(argv[++i]);
        else if (arg == "-T" && i + 1 < argc) T_max = std::stoi(argv[++i]);
        else if (arg == "-p" && i + 1 < argc) p_conf = std::stod(argv[++i]);
        else if (arg == "-adaptive" && i + 1 < argc) adaptive_flag = std::stoi(argv[++i]);
    }

    if ((method == "ivfflat" || method == "ivfpq") && ivf_kclusters <= 0) {
        std::cerr << "Σφάλμα: Η παράμετρος -kclusters είναι υποχρεωτική για " << method << "!" << std::endl;
        return 1;
    }
    if (C_cand < 10) {
        std::cerr << "Σφάλμα: Η παράμετρος -C πρέπει να είναι >= 10." << std::endl;
        return 1;
    }

    std::cout << "[1/5] Φόρτωση split αρχείου..." << std::endl;
    auto splits = read_split_file(split_file);

    // 1. Οπτικό λεξικό (ίδιο με 1η εργασία)
    VisualVocabulary vocab(vocab_K);
    std::string vocab_file = "vocab_" + std::to_string(vocab_K) + ".bin";

    if (vocab.load(vocab_file)) {
        std::cout << "[2/5] Φόρτωση αποθηκευμένου λεξικού (" << vocab_file << ")..." << std::endl;
    } else {
        std::cout << "[2/5] Εκπαίδευση νέου οπτικού λεξικού..." << std::endl;
        std::vector<cv::Mat> train_descriptors;
        for (const auto& sp : splits) {
            if (sp.set_type == "train") {
                for (int img_idx = 1; img_idx <= 6; ++img_idx) {
                    std::string path = hp_dir + "/" + sp.seq_name + "/" + std::to_string(img_idx) + ".ppm";
                    cv::Mat desc = extract_sift_descriptors(path);
                    if (!desc.empty()) {
                        if (desc.rows > S_max) {
                            desc = desc.rowRange(0, S_max).clone();
                        }
                        train_descriptors.push_back(desc);
                    }
                }
            }
        }
        vocab.train(train_descriptors, 20, seed);
        vocab.save(vocab_file);
        train_descriptors.clear();
    }

    // 2. Εξαγωγή / Φόρτωση SIFT keypoints+descriptors και BoVW
    std::cout << "[3/5] Προετοιμασία SIFT δεδομένων και BoVW διανυσμάτων..." << std::endl;
    std::unordered_map<std::string, SiftData> sift_store;

    // Cache SIFT για το τρέχον HPatches set (validation ή test)
    std::string hp_sift_cache = "sift_hp_" + set_type + ".bin";
    bool hp_cache_loaded = load_sift_cache(hp_sift_cache, sift_store);
    bool hp_cache_dirty = false;

    std::vector<ImageRecord> queries;
    std::vector<ImageRecord> database;

    for (const auto& sp : splits) {
        if (sp.set_type == set_type) {
            for (int img_idx = 1; img_idx <= 6; ++img_idx) {
                std::string img_id = sp.seq_name + "/" + std::to_string(img_idx);
                if (!hp_cache_loaded || sift_store.find(img_id) == sift_store.end()) {
                    std::string path = hp_dir + "/" + sp.seq_name + "/" + std::to_string(img_idx) + ".ppm";
                    sift_store[img_id] = extract_sift_full(path);
                    hp_cache_dirty = true;
                }

                const SiftData& sd = sift_store[img_id];
                auto vec = vocab.compute_bow_vector(sd.descriptors);

                ImageRecord rec;
                rec.sequence_id = sp.seq_name;
                rec.img_index = img_idx;
                rec.id = img_id;
                rec.bow_vec = std::move(vec);

                if (img_idx == 1) {
                    rec.is_query = true;
                    queries.push_back(std::move(rec));
                } else {
                    rec.is_query = false;
                    database.push_back(std::move(rec));
                }
            }
        }
    }
    if (hp_cache_dirty) {
        save_sift_cache(hp_sift_cache, sift_store);
    }

    // Φόρτωση/εξαγωγή BoVW & SIFT για MIRFlickr-25K
    std::vector<ImageRecord> cached_mir_bow;
    std::string mir_bow_cache_file = "mir_cache_" + std::to_string(vocab_K) + ".bin";
    load_mir_bow_cache(mir_bow_cache_file, cached_mir_bow);

    std::unordered_map<std::string, SiftData> mir_sift_store;
    std::string mir_sift_cache_file = "sift_mir.bin";
    load_sift_cache(mir_sift_cache_file, mir_sift_store);

    bool mir_bow_dirty = false;
    bool mir_sift_dirty = false;

    int cur_mir_id = 1;
    int valid_mir_collected = 0;

    while (valid_mir_collected < D_mir && cur_mir_id <= 25000) {
        std::string filename = "im" + std::to_string(cur_mir_id) + ".jpg";
        std::string path = mir_dir + "/" + filename;

        bool has_sift = (mir_sift_store.find(filename) != mir_sift_store.end());
        if (!has_sift && fs::exists(path)) {
            SiftData sd = extract_sift_full(path);
            if (!sd.descriptors.empty()) {
                mir_sift_store[filename] = std::move(sd);
                has_sift = true;
                mir_sift_dirty = true;
            }
        }

        if (has_sift) {
            // Βρίσκουμε ή υπολογίζουμε το BoVW vector
            ImageRecord rec;
            if (valid_mir_collected < static_cast<int>(cached_mir_bow.size()) &&
                cached_mir_bow[valid_mir_collected].id == filename) {
                rec = cached_mir_bow[valid_mir_collected];
            } else {
                rec.sequence_id = "";
                rec.img_index = 0;
                rec.id = filename;
                rec.is_query = false;
                rec.bow_vec = vocab.compute_bow_vector(mir_sift_store[filename].descriptors);
                if (valid_mir_collected < static_cast<int>(cached_mir_bow.size())) {
                    cached_mir_bow[valid_mir_collected] = rec;
                } else {
                    cached_mir_bow.push_back(rec);
                }
                mir_bow_dirty = true;
            }

            database.push_back(std::move(rec));
            sift_store[filename] = mir_sift_store[filename];
            valid_mir_collected++;

            if (valid_mir_collected % 2500 == 0) {
                std::cout << "Φορτώθηκαν " << valid_mir_collected << " / " << D_mir << " έγκυρες εικόνες MIR..." << std::endl;
            }
        }
        cur_mir_id++;
    }

    if (mir_bow_dirty) save_mir_bow_cache(mir_bow_cache_file, cached_mir_bow);
    if (mir_sift_dirty) save_sift_cache(mir_sift_cache_file, mir_sift_store);
    mir_sift_store.clear();

    std::cout << "Μέγεθος βάσης: " << database.size() << " | Έγκυρες MIR: " << valid_mir_collected
              << " | Queries: " << queries.size() << std::endl;

    // 3. Κατασκευή ευρετηρίου ανάκτησης
    std::cout << "[4/5] Κατασκευή ευρετηρίου (" << method << ")..." << std::endl;
    ExactSearch exact_idx(database);
    LSHIndex lsh_idx(database, lsh_k, lsh_L, lsh_w, vocab_K, seed);
    HypercubeIndex cube_idx(database, cube_kproj, cube_w, cube_M, cube_probes, vocab_K, seed);
    IVFFlatIndex ivfflat_idx(database, ivf_kclusters, ivf_nprobe, vocab_K);
    IVFPQIndex ivfpq_idx(database, ivf_kclusters, ivf_nprobe, pq_M, pq_nbits, vocab_K);

    if (method == "lsh") lsh_idx.build();
    else if (method == "hypercube") cube_idx.build();
    else if (method == "ivfflat") ivfflat_idx.train_and_build(20, seed);
    else if (method == "ivfpq") ivfpq_idx.train_and_build(20, seed);

    // 4. Ανάκτηση, Γεωμετρική Επαλήθευση (RANSAC) & Επανακατάταξη
    std::cout << "[5/5] Εκτέλεση αναζήτησης και γεωμετρικής επαλήθευσης (C=" << C_cand << ")..." << std::endl;
    std::ofstream outfile(output_file);
    outfile << std::fixed << std::setprecision(6);

    std::string method_print = method;
    std::transform(method_print.begin(), method_print.end(), method_print.begin(), ::toupper);
    outfile << method_print << "\n";

    std::mt19937 rng(seed);
    bool adaptive = (adaptive_flag != 0);

    double sum_before_r5 = 0.0, sum_before_r10 = 0.0, sum_before_ap10 = 0.0;
    double sum_after_r5  = 0.0, sum_after_r10  = 0.0, sum_after_ap10  = 0.0;
    double sum_cand_time_ms = 0.0, sum_verif_time_ms = 0.0;

    int total_relevant_pairs = static_cast<int>(queries.size()) * 5; // 23 * 5 = 115
    int valid_homography_count = 0;
    int accurate_homography_5px_count = 0;
    double sum_corner_error = 0.0;
    int queries_fewer_than_C = 0;

    for (const auto& q : queries) {
        // Στάδιο 1: Ανάκτηση Top-C υποψηφίων
        auto t_cand_start = std::chrono::high_resolution_clock::now();
        std::vector<std::string> initial_candidates;

        if (method == "exact") initial_candidates = exact_idx.search(q.bow_vec, C_cand);
        else if (method == "lsh") initial_candidates = lsh_idx.search(q.bow_vec, C_cand);
        else if (method == "hypercube") initial_candidates = cube_idx.search(q.bow_vec, C_cand);
        else if (method == "ivfflat") initial_candidates = ivfflat_idx.search(q.bow_vec, C_cand);
        else if (method == "ivfpq") initial_candidates = ivfpq_idx.search(q.bow_vec, C_cand);

        auto t_cand_end = std::chrono::high_resolution_clock::now();
        double cand_ms = std::chrono::duration<double, std::milli>(t_cand_end - t_cand_start).count();
        sum_cand_time_ms += cand_ms;

        if (static_cast<int>(initial_candidates.size()) < C_cand) {
            queries_fewer_than_C++;
        }

        // Στάδιο 2: Γεωμετρική επαλήθευση & επανακατάταξη
        auto t_verif_start = std::chrono::high_resolution_clock::now();

        const SiftData& q_sift = sift_store.at(q.id);
        std::vector<RankedCandidate> ranked_list;
        ranked_list.reserve(initial_candidates.size());

        for (size_t idx = 0; idx < initial_candidates.size(); ++idx) {
            const std::string& cand_id = initial_candidates[idx];
            RankedCandidate rc;
            rc.id = cand_id;
            rc.initial_rank = static_cast<int>(idx);

            auto it_sift = sift_store.find(cand_id);
            if (it_sift != sift_store.end()) {
                VerificationResult vres = verify_pair_ransac(
                    q_sift, it_sift->second, rho, tau, T_max, p_conf, adaptive, rng
                );
                if (vres.valid) {
                    rc.valid_homography = true;
                    rc.inliers = vres.inliers;
                    rc.median_error = vres.median_error;
                    rc.H = vres.H;
                } else {
                    rc.valid_homography = false;
                    rc.inliers = 0;
                    rc.median_error = -1.0;
                }
            }
            ranked_list.push_back(std::move(rc));
        }

        // Ταξινόμηση κατά:
        // 1) Φθίνον πλήθος τελικών inliers
        // 2) Μικρότερο διάμεσο σφάλμα επαναπροβολής (όταν υπάρχουν έγκυροι inliers)
        // 3) Αρχική σειρά ανάκτησης
        std::sort(ranked_list.begin(), ranked_list.end(), [](const RankedCandidate& a, const RankedCandidate& b) {
            if (a.inliers != b.inliers) {
                return a.inliers > b.inliers;
            }
            if (a.inliers > 0 && b.inliers > 0 && std::abs(a.median_error - b.median_error) > 1e-12) {
                return a.median_error < b.median_error;
            }
            return a.initial_rank < b.initial_rank;
        });

        auto t_verif_end = std::chrono::high_resolution_clock::now();
        double verif_ms = std::chrono::duration<double, std::milli>(t_verif_end - t_verif_start).count();
        sum_verif_time_ms += verif_ms;

        // Αξιολόγηση ακρίβειας ομογραφίας για τα σχετικά ζεύγη I_2..I_6 εντός Top_C(Q)
        for (const auto& rc : ranked_list) {
            if (is_relevant(q.sequence_id, rc.id) && rc.valid_homography) {
                valid_homography_count++;
                // Εξαγωγή δείκτη εικόνας j (π.χ. από "v_bird/3" -> 3)
                size_t slash_pos = rc.id.find('/');
                if (slash_pos != std::string::npos) {
                    int img_j = std::stoi(rc.id.substr(slash_pos + 1));
                    std::string gt_path = hp_dir + "/" + q.sequence_id + "/H_1_" + std::to_string(img_j);
                    Eigen::Matrix3d H_gt;
                    if (load_gt_homography(gt_path, H_gt)) {
                        double c_err = compute_corner_error(rc.H, H_gt, q_sift.width, q_sift.height);
                        if (std::isfinite(c_err)) {
                            sum_corner_error += c_err;
                            if (c_err < 5.0) {
                                accurate_homography_5px_count++;
                            }
                        }
                    }
                }
            }
        }

        // Λίστα IDs μετά την επανακατάταξη
        std::vector<std::string> after_ids;
        after_ids.reserve(ranked_list.size());
        for (const auto& rc : ranked_list) {
            after_ids.push_back(rc.id);
        }

        // Εγγραφή αποτελεσμάτων για το query Q στο ζητούμενο format
        outfile << "Query: " << q.sequence_id << "\n";
        outfile << "Candidates: " << initial_candidates.size() << "\n";

        size_t limit_before = std::min<size_t>(10, initial_candidates.size());
        for (size_t r = 0; r < limit_before; ++r) {
            outfile << "Before-Rank-" << (r + 1) << ": " << initial_candidates[r] << "\n";
        }

        size_t limit_after = std::min<size_t>(10, ranked_list.size());
        for (size_t r = 0; r < limit_after; ++r) {
            outfile << "After-Rank-" << (r + 1) << ": " << ranked_list[r].id << "\n";
            outfile << "After-Inliers-" << (r + 1) << ": " << ranked_list[r].inliers << "\n";
            if (ranked_list[r].valid_homography && ranked_list[r].median_error >= 0.0) {
                outfile << "After-MedianError-" << (r + 1) << ": " << ranked_list[r].median_error << "\n";
            } else {
                outfile << "After-MedianError-" << (r + 1) << ": NA\n";
            }
        }

        double b_r5 = compute_recall_at_n(q.sequence_id, initial_candidates, 5);
        double b_r10 = compute_recall_at_n(q.sequence_id, initial_candidates, 10);
        double b_ap10 = compute_ap_at_10(q.sequence_id, initial_candidates);

        double a_r5 = compute_recall_at_n(q.sequence_id, after_ids, 5);
        double a_r10 = compute_recall_at_n(q.sequence_id, after_ids, 10);
        double a_ap10 = compute_ap_at_10(q.sequence_id, after_ids);

        sum_before_r5 += b_r5;
        sum_before_r10 += b_r10;
        sum_before_ap10 += b_ap10;

        sum_after_r5 += a_r5;
        sum_after_r10 += a_r10;
        sum_after_ap10 += a_ap10;

        outfile << "Before-Recall@5: " << b_r5 << "\n";
        outfile << "Before-Recall@10: " << b_r10 << "\n";
        outfile << "Before-AP@10: " << b_ap10 << "\n";
        outfile << "After-Recall@5: " << a_r5 << "\n";
        outfile << "After-Recall@10: " << a_r10 << "\n";
        outfile << "After-AP@10: " << a_ap10 << "\n";
    }

    int Q_cnt = static_cast<int>(queries.size());
    if (Q_cnt > 0) {
        double avg_cand_ms = sum_cand_time_ms / Q_cnt;
        double avg_verif_ms = sum_verif_time_ms / Q_cnt;
        double avg_tot_ms = avg_cand_ms + avg_verif_ms;

        double valid_rate = (total_relevant_pairs > 0)
            ? static_cast<double>(valid_homography_count) / total_relevant_pairs : 0.0;
        double acc_rate_5px = (total_relevant_pairs > 0)
            ? static_cast<double>(accurate_homography_5px_count) / total_relevant_pairs : 0.0;

        outfile << "MeanBeforeRecall@5: " << (sum_before_r5 / Q_cnt) << "\n";
        outfile << "MeanBeforeRecall@10: " << (sum_before_r10 / Q_cnt) << "\n";
        outfile << "MeanBeforeMAP@10: " << (sum_before_ap10 / Q_cnt) << "\n";
        outfile << "MeanAfterRecall@5: " << (sum_after_r5 / Q_cnt) << "\n";
        outfile << "MeanAfterRecall@10: " << (sum_after_r10 / Q_cnt) << "\n";
        outfile << "MeanAfterMAP@10: " << (sum_after_ap10 / Q_cnt) << "\n";
        outfile << "AverageCandidateTimeMs: " << avg_cand_ms << "\n";
        outfile << "AverageVerificationTimeMs: " << avg_verif_ms << "\n";
        outfile << "AverageTotalTimeMs: " << avg_tot_ms << "\n";
        outfile << "ValidHomographyRate: " << valid_rate << "\n";
        outfile << "AccurateHomographyRate5px: " << acc_rate_5px << "\n";
        if (valid_homography_count > 0) {
            outfile << "MeanCornerErrorPx: " << (sum_corner_error / valid_homography_count) << "\n";
        } else {
            outfile << "MeanCornerErrorPx: NA\n";
        }
    }

    std::cout << "Ολοκληρώθηκε! Queries με < C υποψηφίους: " << queries_fewer_than_C
              << " | Έξοδος: " << output_file << std::endl;
    return 0;
}