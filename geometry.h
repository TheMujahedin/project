#ifndef GEOMETRY_H
#define GEOMETRY_H

#include <vector>
#include <random>
#include <opencv2/core.hpp>
#include <Eigen/Dense>
#include "dataset.h"

// Αντιστοίχιση SIFT μεταξύ εικόνας ερωτήματος (query) και υποψήφιας εικόνας (target)
struct Match {
    int query_idx;   // Δείκτης keypoint στην query εικόνα
    int target_idx;  // Δείκτης keypoint στην target εικόνα
    double d1;       // Απόσταση πλησιέστερου γείτονα
    double d2;       // Απόσταση 2ου πλησιέστερου γείτονα
};

// Αποτέλεσμα γεωμετρικής επαλήθευσης ζεύγους εικόνων μέσω RANSAC + Normalized DLT
struct VerificationResult {
    bool valid = false;                                         // true αν βρέθηκε έγκυρη ομογραφία με >= 4 inliers
    Eigen::Matrix3d H = Eigen::Matrix3d::Identity();            // Εκτιμώμενος πίνακας ομογραφίας 3x3
    int inliers = 0;                                            // Πλήθος τελικών γεωμετρικών inliers (m)
    double median_error = std::numeric_limits<double>::max();   // Διάμεσο σφάλμα επαναπροβολής (px) στα inliers
    std::vector<int> inlier_indices;                            // Δείκτες inliers επί των αρχικών matches
};

// Αντιστοίχιση descriptors με κριτήριο λόγου Lowe (d1 < rho * d2)
std::vector<Match> match_descriptors_lowe(
    const cv::Mat& desc_query,
    const cv::Mat& desc_target,
    double rho
);

// Υπολογισμός ομογραφίας 3x3 μέσω κανονικοποιημένου Direct Linear Transform (Normalized DLT)
bool compute_normalized_dlt(
    const std::vector<Eigen::Vector2d>& src_pts,
    const std::vector<Eigen::Vector2d>& dst_pts,
    Eigen::Matrix3d& H_out
);

// Εκτίμηση ομογραφίας και inliers με προσαρμοστικό RANSAC (4-point Normalized DLT + refit)
VerificationResult verify_pair_ransac(
    const SiftData& query_sift,
    const SiftData& target_sift,
    double rho,
    double tau,
    int max_iters,
    double p,
    bool adaptive,
    std::mt19937& rng
);

// Αξιολόγηση γεωμετρικής ακρίβειας ομογραφίας H_est έναντι της ground-truth H_gt στις 4 γωνίες
double compute_corner_error(
    const Eigen::Matrix3d& H_est,
    const Eigen::Matrix3d& H_gt,
    int img_width,
    int img_height
);

#endif // GEOMETRY_H