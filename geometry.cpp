#include "geometry.h"
#include <cmath>
#include <algorithm>
#include <limits>
#include <numeric>

namespace {

// Σταθερές αριθμητικής ευστάθειας και γεωμετρικών φίλτρων
constexpr double EPS_NUM = 1e-12;  // Αποφυγή διαίρεσης με μηδέν / ιδιαζόντων πινάκων
constexpr double EPS_DIST = 1e-6;  // Ελάχιστη ευκλείδεια απόσταση (px) για διακριτά σημεία
constexpr double EPS_AREA = 1e-3;  // Ελάχιστο εμβαδόν τριγώνου (px^2) για μη συνευθειακότητα

// Ελέγχει αν όλα τα στοιχεία ενός πίνακα 3x3 είναι πεπερασμένα (όχι NaN ή Inf)
bool is_finite_matrix(const Eigen::Matrix3d& M) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(M(r, c))) return false;
        }
    }
    return true;
}

// Υπολογίζει το διπλάσιο εμβαδόν του τριγώνου (p1, p2, p3) μέσω εξωτερικού γινομένου 2D
double twice_triangle_area(const Eigen::Vector2d& p1, const Eigen::Vector2d& p2, const Eigen::Vector2d& p3) {
    return std::abs((p2.x() - p1.x()) * (p3.y() - p1.y()) - (p2.y() - p1.y()) * (p3.x() - p1.x()));
}

// Επικυρώνει ότι 4 επιλεγμένα σημεία αποτελούν έγκυρο τετράπλευρο γενικής θέσης:
// 1. Δεν υπάρχουν ταυτόσημα/διπλότυπα σημεία
// 2. Καμία τριάδα από τις 4 δυνατές (4 ανά 3) δεν είναι συνευθειακή
bool is_valid_quad(const Eigen::Vector2d pts[4]) {
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if ((pts[i] - pts[j]).norm() < EPS_DIST) {
                return false;
            }
        }
    }
    const int triplets[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
    for (int t = 0; t < 4; ++t) {
        double area2 = twice_triangle_area(pts[triplets[t][0]], pts[triplets[t][1]], pts[triplets[t][2]]);
        if (area2 < EPS_AREA) {
            return false;
        }
    }
    return true;
}

// Ελέγχει τη διατήρηση προσανατολισμού (orientation preserving) για όλες τις τριάδες σημείων.
// Απορρίπτει ανεστραμμένες ("twisted") ομογραφίες που δεν αντιστοιχούν σε φυσικό επίπεδο μετασχηματισμό.
bool preserves_orientation(const Eigen::Vector2d src[4], const Eigen::Vector2d dst[4]) {
    auto cross_sign = [](const Eigen::Vector2d& a, const Eigen::Vector2d& b, const Eigen::Vector2d& c) {
        double v = (b.x() - a.x()) * (c.y() - a.y()) - (b.y() - a.y()) * (c.x() - a.x());
        return (v > 0.0) ? 1 : ((v < 0.0) ? -1 : 0);
    };
    const int triplets[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
    for (int t = 0; t < 4; ++t) {
        int s1 = cross_sign(src[triplets[t][0]], src[triplets[t][1]], src[triplets[t][2]]);
        int s2 = cross_sign(dst[triplets[t][0]], dst[triplets[t][1]], dst[triplets[t][2]]);
        if (s1 == 0 || s2 == 0 || s1 != s2) {
            return false;
        }
    }
    return true;
}

// Κατασκευάζει τον πίνακα κανονικοποίησης Hartley T (3x3):
// Μεταφέρει το κέντρο βάρους των σημείων στο (0,0) και κλιμακώνει ώστε η μέση απόσταση να ισούται με sqrt(2).
bool compute_normalization_matrix(const std::vector<Eigen::Vector2d>& pts, Eigen::Matrix3d& T_out) {
    if (pts.empty()) return false;

    Eigen::Vector2d centroid(0.0, 0.0);
    for (const auto& p : pts) {
        centroid += p;
    }
    centroid /= static_cast<double>(pts.size());

    double mean_dist = 0.0;
    for (const auto& p : pts) {
        mean_dist += (p - centroid).norm();
    }
    mean_dist /= static_cast<double>(pts.size());

    if (!std::isfinite(mean_dist) || mean_dist < EPS_NUM) {
        return false;
    }

    double scale = std::sqrt(2.0) / mean_dist;
    T_out << scale, 0.0, -scale * centroid.x(),
             0.0, scale, -scale * centroid.y(),
             0.0,   0.0, 1.0;

    return is_finite_matrix(T_out);
}

// Ελέγχει ότι η ομογραφία H είναι πεπερασμένη, αντιστρέψιμη (det != 0) και καλά εξαρτημένη (condition number <= 1e12)
bool is_valid_homography(const Eigen::Matrix3d& H) {
    if (!is_finite_matrix(H)) return false;
    double det = H.determinant();
    if (!std::isfinite(det) || std::abs(det) < EPS_NUM) return false;

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H);
    const auto& s = svd.singularValues();
    if (s(2) < EPS_NUM || (s(0) / s(2)) > 1e12) {
        return false;
    }
    return true;
}

} // namespace

// Αντιστοίχιση 128-διάστατων SIFT descriptors με 2-NN αναζήτηση και κριτήριο λόγου Lowe (d1 < rho * d2)
std::vector<Match> match_descriptors_lowe(
    const cv::Mat& desc_query,
    const cv::Mat& desc_target,
    double rho
) {
    std::vector<Match> matches;
    if (desc_query.empty() || desc_target.empty() || desc_target.rows < 2) {
        return matches;
    }

    const int n_q = desc_query.rows;
    const int n_t = desc_target.rows;
    matches.reserve(n_q);

    for (int i = 0; i < n_q; ++i) {
        const float* q_ptr = desc_query.ptr<float>(i);
        double best_d1_sq = std::numeric_limits<double>::max();
        double best_d2_sq = std::numeric_limits<double>::max();
        int best_idx = -1;

        // Εύρεση 1ου (best_d1) και 2ου (best_d2) πλησιέστερου γείτονα σε ευκλείδεια απόσταση
        for (int j = 0; j < n_t; ++j) {
            const float* t_ptr = desc_target.ptr<float>(j);
            double dist_sq = 0.0;
            for (int d = 0; d < 128; ++d) {
                double diff = static_cast<double>(q_ptr[d]) - static_cast<double>(t_ptr[d]);
                dist_sq += diff * diff;
            }

            if (dist_sq < best_d1_sq) {
                best_d2_sq = best_d1_sq;
                best_d1_sq = dist_sq;
                best_idx = j;
            } else if (dist_sq < best_d2_sq) {
                best_d2_sq = dist_sq;
            }
        }

        // Φιλτράρισμα αμφίβολων αντιστοιχίσεων μέσω του λόγου Lowe
        if (best_idx != -1 && best_d2_sq > EPS_NUM) {
            double d1 = std::sqrt(best_d1_sq);
            double d2 = std::sqrt(best_d2_sq);
            if (d1 < rho * d2) {
                matches.push_back({i, best_idx, d1, d2});
            }
        }
    }

    return matches;
}

// Εκτίμηση ομογραφίας H (3x3) μέσω Normalized Direct Linear Transform (Normalized DLT)
// Για n >= 4 ζεύγη σημείων (x_i -> x'_i), επιλύει το ομογενές σύστημα A*h = 0 μέσω SVD
bool compute_normalized_dlt(
    const std::vector<Eigen::Vector2d>& src_pts,
    const std::vector<Eigen::Vector2d>& dst_pts,
    Eigen::Matrix3d& H_out
) {
    const size_t n = src_pts.size();
    if (n < 4 || n != dst_pts.size()) return false;

    // Βήμα 1: Κανονικοποίηση συντεταγμένων Hartley για αριθμητική ευστάθεια
    Eigen::Matrix3d T, T_prime;
    if (!compute_normalization_matrix(src_pts, T) || !compute_normalization_matrix(dst_pts, T_prime)) {
        return false;
    }

    // Βήμα 2: Κατασκευή του γραμμικού συστήματος A (2n x 9) στις κανονικοποιημένες συντεταγμένες
    Eigen::MatrixXd A(2 * n, 9);
    for (size_t i = 0; i < n; ++i) {
        Eigen::Vector3d p_h(src_pts[i].x(), src_pts[i].y(), 1.0);
        Eigen::Vector3d q_h(dst_pts[i].x(), dst_pts[i].y(), 1.0);

        Eigen::Vector3d p_n = T * p_h;
        Eigen::Vector3d q_n = T_prime * q_h;

        double x = p_n.x(), y = p_n.y();
        double u = q_n.x(), v = q_n.y();

        A.row(2 * i)     << -x, -y, -1.0,  0.0,  0.0,  0.0, u * x, u * y, u;
        A.row(2 * i + 1) <<  0.0,  0.0,  0.0, -x, -y, -1.0, v * x, v * y, v;
    }

    // Βήμα 3: Λύση ελαχίστων τετραγώνων via SVD (τελευταία στήλη του V)
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    Eigen::VectorXd h = svd.matrixV().col(8);

    Eigen::Matrix3d H_n;
    H_n << h(0), h(1), h(2),
           h(3), h(4), h(5),
           h(6), h(7), h(8);

    if (!is_valid_homography(H_n)) return false;

    // Βήμα 4: Αποκανονικοποίηση H = T'^{-1} * H_n * T και κανονικοποίηση ως προς H(2,2)
    H_out = T_prime.inverse() * H_n * T;
    if (!is_valid_homography(H_out)) return false;

    if (std::abs(H_out(2, 2)) > EPS_NUM) {
        H_out /= H_out(2, 2);
    }

    return is_valid_homography(H_out);
}

// Πλήρης αγωγός γεωμετρικής επαλήθευσης ζεύγους εικόνων:
// Lowe matching -> Adaptive RANSAC (4-point Normalized DLT) -> Refit στα τελικά inliers
VerificationResult verify_pair_ransac(
    const SiftData& query_sift,
    const SiftData& target_sift,
    double rho,
    double tau,
    int max_iters,
    double p,
    bool adaptive,
    std::mt19937& rng
) {
    VerificationResult res;
    std::vector<Match> matches = match_descriptors_lowe(query_sift.descriptors, target_sift.descriptors, rho);
    const size_t M = matches.size();
    if (M < 4) {
        return res; // Απαιτούνται τουλάχιστον 4 αντιστοιχίσεις για 8 βαθμούς ελευθερίας
    }

    std::vector<Eigen::Vector2d> all_src(M), all_dst(M);
    for (size_t i = 0; i < M; ++i) {
        const auto& pt_q = query_sift.pts[matches[i].query_idx];
        const auto& pt_t = target_sift.pts[matches[i].target_idx];
        all_src[i] = Eigen::Vector2d(pt_q.x, pt_q.y);
        all_dst[i] = Eigen::Vector2d(pt_t.x, pt_t.y);
    }

    int N_iters = max_iters;
    int best_inlier_count = 0;
    double best_median_err = std::numeric_limits<double>::max();
    std::vector<int> best_inliers;

    std::uniform_int_distribution<size_t> dist(0, M - 1);
    int iter = 0;

    // Κύριος βρόχος RANSAC
    while (iter < N_iters) {
        ++iter;

        // Τυχαία δειγματοληψία 4 διακριτών αντιστοιχίσεων
        size_t idx[4];
        int picked = 0;
        int guard = 0;
        while (picked < 4 && guard < 100) {
            ++guard;
            size_t candidate = dist(rng);
            bool duplicate = false;
            for (int k = 0; k < picked; ++k) {
                if (idx[k] == candidate) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                idx[picked++] = candidate;
            }
        }
        if (picked < 4) continue;

        Eigen::Vector2d sample_src[4], sample_dst[4];
        for (int k = 0; k < 4; ++k) {
            sample_src[k] = all_src[idx[k]];
            sample_dst[k] = all_dst[idx[k]];
        }

        // Απόρριψη εκφυλισμένων/συνευθειακών τετράδων ή αντεστραμμένου προσανατολισμού
        if (!is_valid_quad(sample_src) || !is_valid_quad(sample_dst) || !preserves_orientation(sample_src, sample_dst)) {
            continue;
        }

        std::vector<Eigen::Vector2d> v_src(sample_src, sample_src + 4);
        std::vector<Eigen::Vector2d> v_dst(sample_dst, sample_dst + 4);

        Eigen::Matrix3d H_cand;
        if (!compute_normalized_dlt(v_src, v_dst, H_cand)) {
            continue;
        }

        // Υπολογισμός σφάλματος επαναπροβολής ||x'_i - pi(H * x_i)||_2 < tau για όλα τα M matches
        std::vector<int> current_inliers;
        std::vector<double> current_errors;
        current_inliers.reserve(M);
        current_errors.reserve(M);

        bool invalid_proj = false;
        for (size_t i = 0; i < M; ++i) {
            Eigen::Vector3d p_h(all_src[i].x(), all_src[i].y(), 1.0);
            Eigen::Vector3d proj = H_cand * p_h;

            if (!std::isfinite(proj.z()) || std::abs(proj.z()) < EPS_NUM) {
                if (i == idx[0] || i == idx[1] || i == idx[2] || i == idx[3]) {
                    invalid_proj = true;
                    break;
                }
                continue;
            }

            Eigen::Vector2d projected_pt(proj.x() / proj.z(), proj.y() / proj.z());
            if (!std::isfinite(projected_pt.x()) || !std::isfinite(projected_pt.y())) continue;

            double err = (all_dst[i] - projected_pt).norm();
            if (err < tau) {
                current_inliers.push_back(static_cast<int>(i));
                current_errors.push_back(err);
            }
        }

        if (invalid_proj) continue;

        int inlier_cnt = static_cast<int>(current_inliers.size());
        if (inlier_cnt >= 4) {
            std::nth_element(current_errors.begin(), current_errors.begin() + inlier_cnt / 2, current_errors.end());
            double med_err = current_errors[inlier_cnt / 2];

            // Επιλογή καλύτερου μοντέλου με κριτήριο μέγιστων inliers και tie-breaker το διάμεσο σφάλμα
            if (inlier_cnt > best_inlier_count || (inlier_cnt == best_inlier_count && med_err < best_median_err)) {
                best_inlier_count = inlier_cnt;
                best_median_err = med_err;
                best_inliers = std::move(current_inliers);

                // Προσαρμοστική ενημέρωση επαναλήψεων: T_new = ceil(log(1 - p) / log(1 - w^4))
                if (adaptive) {
                    double w_hat = static_cast<double>(best_inlier_count) / static_cast<double>(M);
                    if (w_hat >= 1.0 - EPS_NUM) {
                        N_iters = iter;
                    } else if (w_hat > EPS_NUM) {
                        double w4 = std::pow(w_hat, 4);
                        if (w4 > EPS_NUM) {
                            double denom = std::log(1.0 - w4);
                            if (denom < -EPS_NUM) {
                                int t_new = static_cast<int>(std::ceil(std::log(1.0 - p) / denom));
                                N_iters = std::min(max_iters, std::max(iter, t_new));
                            }
                        }
                    }
                }
            }
        }
    }

    if (best_inlier_count < 4) {
        return res;
    }

    // Τελική επανεκτίμηση (Refit) με Normalized DLT πάνω στο σύνολο όλων των inliers
    std::vector<Eigen::Vector2d> refit_src, refit_dst;
    refit_src.reserve(best_inliers.size());
    refit_dst.reserve(best_inliers.size());
    for (int idx_in : best_inliers) {
        refit_src.push_back(all_src[idx_in]);
        refit_dst.push_back(all_dst[idx_in]);
    }

    Eigen::Matrix3d H_refit;
    if (!compute_normalized_dlt(refit_src, refit_dst, H_refit)) {
        return res;
    }

    // Επανυπολογισμός τελικών inliers και διάμεσου σφάλματος μετά το refit
    std::vector<int> final_inliers;
    std::vector<double> final_errors;
    final_inliers.reserve(M);
    final_errors.reserve(M);

    for (size_t i = 0; i < M; ++i) {
        Eigen::Vector3d p_h(all_src[i].x(), all_src[i].y(), 1.0);
        Eigen::Vector3d proj = H_refit * p_h;
        if (!std::isfinite(proj.z()) || std::abs(proj.z()) < EPS_NUM) continue;

        Eigen::Vector2d projected_pt(proj.x() / proj.z(), proj.y() / proj.z());
        if (!std::isfinite(projected_pt.x()) || !std::isfinite(projected_pt.y())) continue;

        double err = (all_dst[i] - projected_pt).norm();
        if (err < tau) {
            final_inliers.push_back(static_cast<int>(i));
            final_errors.push_back(err);
        }
    }

    if (final_inliers.size() < 4) {
        return res;
    }

    std::sort(final_errors.begin(), final_errors.end());
    size_t mid = final_errors.size() / 2;
    double final_median = (final_errors.size() % 2 == 1)
                              ? final_errors[mid]
                              : 0.5 * (final_errors[mid - 1] + final_errors[mid]);

    res.valid = true;
    res.H = H_refit;
    res.inliers = static_cast<int>(final_inliers.size());
    res.median_error = final_median;
    res.inlier_indices = std::move(final_inliers);
    return res;
}

// Υπολογίζει το μέσο ευκλείδειο σφάλμα των 4 γωνιών της εικόνας αναφοράς (0,0), (w-1,0), (w-1,h-1), (0,h-1)
// μεταξύ της εκτιμώμενης ομογραφίας H_est και της ground-truth H_gt
double compute_corner_error(
    const Eigen::Matrix3d& H_est,
    const Eigen::Matrix3d& H_gt,
    int img_width,
    int img_height
) {
    const double w = static_cast<double>(img_width - 1);
    const double h = static_cast<double>(img_height - 1);
    const Eigen::Vector3d corners[4] = {
        {0.0, 0.0, 1.0},
        {w,   0.0, 1.0},
        {w,   h,   1.0},
        {0.0, h,   1.0}
    };

    double sum_err = 0.0;
    for (int i = 0; i < 4; ++i) {
        Eigen::Vector3d p_est = H_est * corners[i];
        Eigen::Vector3d p_gt  = H_gt  * corners[i];

        if (std::abs(p_est.z()) < EPS_NUM || std::abs(p_gt.z()) < EPS_NUM) {
            return std::numeric_limits<double>::infinity();
        }

        Eigen::Vector2d c_est(p_est.x() / p_est.z(), p_est.y() / p_est.z());
        Eigen::Vector2d c_gt (p_gt.x()  / p_gt.z(),  p_gt.y()  / p_gt.z());
        sum_err += (c_est - c_gt).norm();
    }
    return sum_err / 4.0;
}