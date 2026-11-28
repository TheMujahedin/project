#ifndef GEOMETRY_H
#define GEOMETRY_H

#include "features.h"
#include <Eigen/Dense>
#include <vector>
#include <utility>
#include <random>

struct Match {
    int query_idx;
    int target_idx;
    double dist1;
    double dist2;
};

struct VerificationResult {
    bool valid = false;
    Eigen::Matrix3d H = Eigen::Matrix3d::Identity();
    int inliers = 0;
    double median_error = -1.0; // -1.0 σημαίνει NA
    std::vector<int> inlier_indices;
};

// Αντιστοίχιση SIFT descriptors με Ευκλείδεια απόσταση και κριτήριο Lowe (d1 < rho * d2)
std::vector<Match> match_descriptors_lowe(
    const cv::Mat& desc_query,
    const cv::Mat& desc_target,
    double rho
);

// Υπολογισμός ομογραφίας με κανονικοποιημένο DLT και SVD (Eigen)
bool compute_normalized_dlt(
    const std::vector<Eigen::Vector2d>& src_pts,
    const std::vector<Eigen::Vector2d>& dst_pts,
    Eigen::Matrix3d& H_out
);

// Εκτέλεση RANSAC (με προαιρετικό adaptive όριο) και Refit πάνω στα inliers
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

// Υπολογισμός Corner Error (σε pixels) για την αξιολόγηση έναντι της H_GT
double compute_corner_error(
    const Eigen::Matrix3d& H_est,
    const Eigen::Matrix3d& H_gt,
    int img_width,
    int img_height
);

#endif // GEOMETRY_H