#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <ceres/autodiff_cost_function.h>
#include <Eigen/Eigenvalues>

/* Edge residual shared by both articulation models */

// Square-root factor L (W = L * L^T) of the homogeneous second-moment matrix
// W = sum_k [y_k; 1] [y_k; 1]^T of the points y_k an edge was measured on.
// `information` is the 6x6 matrix accumulated from the rows [-[y_k]x | I] of those
// points (rotation first, then translation), from which the moments are recovered:
//   top-left block  = sum_k (|y_k|^2 I - y_k y_k^T)
//   top-right block = sum_k [y_k]x
//   bottom-right    = (number of points) * I
inline Eigen::Matrix4d MomentSqrtFromInformation(const Eigen::Matrix<double, 6, 6>& information) {
    const Eigen::Matrix3d a = information.topLeftCorner<3, 3>();
    const Eigen::Matrix3d b = information.topRightCorner<3, 3>();
    const Eigen::Vector3d sum_y(b(2, 1), b(0, 2), b(1, 0));

    Eigen::Matrix4d w;
    w.topLeftCorner<3, 3>() = 0.5 * a.trace() * Eigen::Matrix3d::Identity() - a;
    w.topRightCorner<3, 1>() = sum_y;
    w.bottomLeftCorner<1, 3>() = sum_y.transpose();
    w(3, 3) = information.bottomRightCorner<3, 3>().trace() / 3.0;

    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eig(0.5 * (w + w.transpose()));
    const Eigen::Vector4d sqrt_eigenvalues = eig.eigenvalues().cwiseMax(0.0).cwiseSqrt();
    return eig.eigenvectors() * sqrt_eigenvalues.asDiagonal();
}

// Residual (12x1) between the estimated relative motion (q_est, t_est) and the measured one
// (q_meas, t_meas) of an edge. Its squared norm is the sum of squared distances between the
// positions the two motions give to the points the edge was measured on:
//   sum_k |T_est T_meas^-1 y_k - y_k|^2 = |[R_err - I, t_err] L|_F^2,   T_err = T_est T_meas^-1.
// This holds for errors of any size and wherever the points lie relative to the world origin,
// so the cost of an edge grows monotonically with the angle (or displacement) by which it is violated.
template <typename T>
inline void PointSetMotionResidual(const Eigen::Quaternion<T>& q_est,
                                   const Eigen::Matrix<T, 3, 1>& t_est,
                                   const Eigen::Quaterniond& q_meas,
                                   const Eigen::Vector3d& t_meas,
                                   const Eigen::Matrix4d& moment_sqrt,
                                   const T& scale,
                                   T* residuals_ptr) {
    const Eigen::Quaternion<T> q_err = q_est * q_meas.conjugate().cast<T>();
    const Eigen::Matrix<T, 3, 1> t_err = t_est - q_err * t_meas.cast<T>();

    Eigen::Matrix<T, 3, 4> motion_error;
    motion_error.template block<3, 3>(0, 0) =
        q_err.toRotationMatrix() - Eigen::Matrix<T, 3, 3>::Identity();
    motion_error.template block<3, 1>(0, 3) = t_err;

    Eigen::Map<Eigen::Matrix<T, 3, 4>> residuals(residuals_ptr);
    residuals = scale * (motion_error * moment_sqrt.cast<T>());
}

/* Revolute articulated motion */

// Revolute (hinge) joint residual: the state theta is the rotation angle about the hinge through
// the point p along the unit axis a.
struct CertainRevoluteModelResidual {
    CertainRevoluteModelResidual(const Eigen::Quaterniond& q_ij, const Eigen::Vector3d& t_ij,
                       const Eigen::Matrix4d& moment_sqrt)
        : q_ij_(q_ij), t_ij_(t_ij), moment_sqrt_(moment_sqrt) {}

    template <typename T>
    bool operator()(const T* const theta_i,
                    const T* const theta_j,
                    const T* const axis_ptr,
                    const T* const pivot_ptr,
                    T* residuals_ptr) const {
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> a(axis_ptr);  // SphereManifold keeps this unit-length
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> p(pivot_ptr);

        // Relative motion between the two states: rotation by (theta_j - theta_i) about the hinge.
        const Eigen::Quaternion<T> q_ij_est(Eigen::AngleAxis<T>(theta_j[0] - theta_i[0], a));
        const Eigen::Matrix<T, 3, 1> t_ij_est = p - q_ij_est * p;

        PointSetMotionResidual(q_ij_est, t_ij_est, q_ij_, t_ij_, moment_sqrt_, T(1.0), residuals_ptr);

        return true;
    }

    const Eigen::Quaterniond q_ij_;
    const Eigen::Vector3d t_ij_;
    const Eigen::Matrix4d moment_sqrt_;
};

ceres::CostFunction* CreateCertainRevoluteModelResidual(const Eigen::Quaterniond& q_ij,
                                                     const Eigen::Vector3d& t_ij,
                                                     const Eigen::Matrix4d& moment_sqrt) {
    return new ceres::AutoDiffCostFunction<CertainRevoluteModelResidual, 12, 1, 1, 3, 3>(
        new CertainRevoluteModelResidual(q_ij, t_ij, moment_sqrt)
    );
}

// As CertainRevoluteModelResidual, scaled by the confidence l_ij of the edge.
struct UnCertainRevoluteModelResidual {
    UnCertainRevoluteModelResidual(const Eigen::Quaterniond& q_ij, const Eigen::Vector3d& t_ij,
                       const Eigen::Matrix4d& moment_sqrt)
        : q_ij_(q_ij), t_ij_(t_ij), moment_sqrt_(moment_sqrt) {}

    template <typename T>
    bool operator()(const T* const theta_i,
                    const T* const theta_j,
                    const T* const axis_ptr,
                    const T* const pivot_ptr,
                    const T* const l_ij,
                    T* residuals_ptr) const {
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> a(axis_ptr);  // SphereManifold keeps this unit-length
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> p(pivot_ptr);

        T confidence = ceres::sqrt(l_ij[0]);

        const Eigen::Quaternion<T> q_ij_est(Eigen::AngleAxis<T>(theta_j[0] - theta_i[0], a));
        const Eigen::Matrix<T, 3, 1> t_ij_est = p - q_ij_est * p;

        PointSetMotionResidual(q_ij_est, t_ij_est, q_ij_, t_ij_, moment_sqrt_, confidence, residuals_ptr);

        return true;
    }

    const Eigen::Quaterniond q_ij_;
    const Eigen::Vector3d t_ij_;
    const Eigen::Matrix4d moment_sqrt_;
};

ceres::CostFunction* CreateUnCertainRevoluteModelResidual(const Eigen::Quaterniond& q_ij,
                                                     const Eigen::Vector3d& t_ij,
                                                     const Eigen::Matrix4d& moment_sqrt) {
    return new ceres::AutoDiffCostFunction<UnCertainRevoluteModelResidual, 12, 1, 1, 3, 3, 1>(
        new UnCertainRevoluteModelResidual(q_ij, t_ij, moment_sqrt)
    );
}

// Line-process prior (1x1) on the confidence l_ij of an uncertain edge: it pulls the confidence
// towards 1, and the weight mu decides how much disagreement an edge may have before it is
// switched off.
struct RegularizationCost {
    RegularizationCost(double mu) : mu_(mu) {}

    template <typename T>
    bool operator()(const T* const l_ij, T* residual) const {
        residual[0] = ceres::sqrt(T(mu_)) * (ceres::sqrt(l_ij[0]) - T(1.0));
        return true;
    }

    double mu_;
};

ceres::CostFunction* CreateRegularizationCost(double mu) {
    return new ceres::AutoDiffCostFunction<RegularizationCost, 1, 1>(
        new RegularizationCost(mu));
}

// Prior on the state change between two nodes: residual (1x1) = weight * ((s_j - s_i) - change).
// It decides state changes that no edge measures: with change = 0 and a small weight the state
// stays as it is unless edges between other nodes say otherwise.
struct StateChangeResidual {
    StateChangeResidual(double change, double weight) : change_(change), weight_(weight) {}

    template <typename T>
    bool operator()(const T* const state_i,
                    const T* const state_j,
                    T* residual) const {
        residual[0] = T(weight_) * (state_j[0] - state_i[0] - T(change_));
        return true;
    }

    double change_;
    double weight_;
};

ceres::CostFunction* CreateStateChangeResidual(double change, double weight) {
    return new ceres::AutoDiffCostFunction<StateChangeResidual, 1, 1, 1>(
        new StateChangeResidual(change, weight));
}


/* Prismatic articulated motion */

// Prismatic (slider) joint residual.
// State at configuration d (linear displacement) has:
//   - Rotation: Identity
//   - Translation: t(d) = d * a, where a is the unit joint axis in world (or model) frame.
// The measured relative transform between i and j is (q_ij_, t_ij_).
// The predicted relative is:
//   q_ij_est = I (identity)
//   t_ij_est = (d_j - d_i) * a
//
// Residual (12x1): PointSetMotionResidual of the predicted against the measured relative motion.
struct CertainPrismaticModelResidual {
    CertainPrismaticModelResidual(const Eigen::Quaterniond& q_ij,
                                  const Eigen::Vector3d& t_ij,
                                  const Eigen::Matrix4d& moment_sqrt)
        : q_ij_(q_ij), t_ij_(t_ij), moment_sqrt_(moment_sqrt) {}

    template <typename T>
    bool operator()(const T* const disp_i,        // displacement at i (meters)
                    const T* const disp_j,        // displacement at j (meters)
                    const T* const axis_ptr,      // unit axis
                    T* residuals_ptr) const
    {
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> a(axis_ptr);  // SphereManifold keeps this unit-length

        // Relative transform estimate between i and j: no rotation, translation along the axis.
        const Eigen::Quaternion<T> q_ij_est = Eigen::Quaternion<T>::Identity();
        const Eigen::Matrix<T, 3, 1> t_ij_est = (disp_j[0] - disp_i[0]) * a;

        PointSetMotionResidual(q_ij_est, t_ij_est, q_ij_, t_ij_, moment_sqrt_, T(1.0), residuals_ptr);

        return true;
    }

    const Eigen::Quaterniond q_ij_;
    const Eigen::Vector3d t_ij_;
    const Eigen::Matrix4d moment_sqrt_;
};

// Residuals: 12. Parameter blocks: 1 (d_i), 1 (d_j), 3 (axis)
inline ceres::CostFunction* CreateCertainPrismaticModelResidual(
        const Eigen::Quaterniond& q_ij,
        const Eigen::Vector3d& t_ij,
        const Eigen::Matrix4d& moment_sqrt)
{
    return new ceres::AutoDiffCostFunction<CertainPrismaticModelResidual, 12, 1, 1, 3>(
        new CertainPrismaticModelResidual(q_ij, t_ij, moment_sqrt)
    );
}

// As CertainPrismaticModelResidual, scaled by the confidence l_ij of the edge.
struct UnCertainPrismaticModelResidual {
    UnCertainPrismaticModelResidual(const Eigen::Quaterniond& q_ij,
                                  const Eigen::Vector3d& t_ij,
                                  const Eigen::Matrix4d& moment_sqrt)
        : q_ij_(q_ij), t_ij_(t_ij), moment_sqrt_(moment_sqrt) {}

    template <typename T>
    bool operator()(const T* const disp_i,        // displacement at i (meters)
                    const T* const disp_j,        // displacement at j (meters)
                    const T* const axis_ptr,      // unit axis
                    const T* const l_ij,
                    T* residuals_ptr) const
    {
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> a(axis_ptr);  // SphereManifold keeps this unit-length

        T confidence = ceres::sqrt(l_ij[0]);

        // Relative transform estimate between i and j: no rotation, translation along the axis.
        const Eigen::Quaternion<T> q_ij_est = Eigen::Quaternion<T>::Identity();
        const Eigen::Matrix<T, 3, 1> t_ij_est = (disp_j[0] - disp_i[0]) * a;

        PointSetMotionResidual(q_ij_est, t_ij_est, q_ij_, t_ij_, moment_sqrt_, confidence, residuals_ptr);

        return true;
    }

    const Eigen::Quaterniond q_ij_;
    const Eigen::Vector3d t_ij_;
    const Eigen::Matrix4d moment_sqrt_;
};

// Residuals: 12. Parameter blocks: 1 (d_i), 1 (d_j), 3 (axis), 1 (confidence)
inline ceres::CostFunction* CreateUnCertainPrismaticModelResidual(
        const Eigen::Quaterniond& q_ij,
        const Eigen::Vector3d& t_ij,
        const Eigen::Matrix4d& moment_sqrt)
{
    return new ceres::AutoDiffCostFunction<UnCertainPrismaticModelResidual, 12, 1, 1, 3, 1>(
        new UnCertainPrismaticModelResidual(q_ij, t_ij, moment_sqrt)
    );
}
