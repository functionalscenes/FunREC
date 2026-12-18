#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <vector>
#include <unordered_map>
#include <iostream>
#include "part_pgo_cost_function.h"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include <algorithm>

namespace py = pybind11;

// Outcome of a solve, returned to Python so that callers can check it.
inline py::dict SummaryToDict(const ceres::Solver::Summary& summary) {
    py::dict result;
    result["usable"] = summary.IsSolutionUsable();
    result["termination"] = std::string(ceres::TerminationTypeToString(summary.termination_type));
    result["initial_cost"] = summary.initial_cost;
    result["final_cost"] = summary.final_cost;
    result["iterations"] = static_cast<int>(summary.iterations.size());
    result["num_threads"] = summary.num_threads_used;
    return result;
}

// Edge constraint: relative transformation between two nodes
struct PoseGraphEdge {
    int id1, id2;  // Connected node indices
    Eigen::Quaterniond relative_rotation;
    Eigen::Vector3d relative_translation;
    Eigen::Matrix<double, 6, 6> information;  // Rotation first, then translation
    std::shared_ptr<double> confidence;  // In [0, 1]; optimized if the edge is uncertain
    bool uncertain;

    PoseGraphEdge(int i1, int i2, const Eigen::Quaterniond& r, const Eigen::Vector3d& t,
        const Eigen::Matrix<double, 6, 6>& info, std::shared_ptr<double> confidence, bool uncertain = false)
        : id1(i1), id2(i2), relative_rotation(r.normalized()), relative_translation(t),
        information(info), confidence(confidence), uncertain(uncertain) {}

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

// Prior on the state change between two nodes (see StateChangeResidual)
struct StateChangePrior {
    int id1, id2;
    double change;
    double weight;
};

// Pose graph of a hinged part: one angle per node, one shared axis and pivot
class RevolutePoseGraphOptimizer {
public:
    std::unordered_map<int, double> nodes;
    std::vector<PoseGraphEdge> edges;
    std::vector<StateChangePrior> state_change_priors;
    Eigen::Vector3d art_axis;
    Eigen::Vector3d pivot_point;

    void addNode(int id, const double& theta) {
        nodes[id] = theta;
    }

    void set_articulation_axis(const Eigen::Vector3d& axis) {
        art_axis = axis.normalized();  // Ensure unit norm
    }

    void set_pivot_point(const Eigen::Vector3d& pivot) {
        pivot_point = pivot;
    }

    void addEdge(int id1, int id2, const Eigen::Quaterniond& r, const Eigen::Vector3d& t,
        const Eigen::Matrix<double, 6, 6>& info, double confidence = 1.0, bool uncertain = false) {

        std::shared_ptr<double> conf_ptr = std::make_shared<double>(confidence);
        edges.emplace_back(id1, id2, r, t, info, conf_ptr, uncertain);
    }

    void addStateChangePrior(int id1, int id2, double change, double weight) {
        state_change_priors.push_back({id1, id2, change, weight});
    }

    // Weight of the line process, see Section 5 of [Choi et al. 2015]
    double ComputeLineProcessWeight(double max_correspondence_distance, double preference_loop_closure) {
        int n_edges = (int) edges.size();
        double average_number_of_correspondences = 0.0;
        double preference_loop_closure_ = preference_loop_closure;
        double max_correspondence_distance_ = max_correspondence_distance;
        for (int iter_edge = 0; iter_edge < n_edges; iter_edge++) {
            double number_of_correspondences = edges[iter_edge].information(5,5);
            average_number_of_correspondences += number_of_correspondences;
        }
        average_number_of_correspondences /= (double)n_edges;
        double line_process_weight =
            preference_loop_closure_ *
            pow(max_correspondence_distance_, 2) *
            average_number_of_correspondences;

        return line_process_weight;
    }

    void pruneGraph(double prune_confidence_thr = 0.25) {
        std::cout << "Pruning edges with confidence < " << prune_confidence_thr << std::endl;

        std::vector<PoseGraphEdge> kept_edges;

        for (const auto& edge : edges) {
            // Keep all certain edges
            if (!edge.uncertain) {
                kept_edges.push_back(edge);
                continue;
            }

            // If it's uncertain and confidence is high enough, keep it
            double thr = *(edge.confidence);
            if (edge.confidence && thr > prune_confidence_thr) {
                kept_edges.push_back(edge);
            }
        }

        edges = std::move(kept_edges);  // Replace with pruned list
        std::cout << "Pruned graph: " << "#nodes: " << nodes.size() << " | #edges: " << edges.size() << std::endl;
    }

    py::dict optimize(double max_correspondence_distance = 0.005, double preference_loop_closure = 1.0, int iterations = 200, int num_threads = 1) {
        std::cout << "Starting Pose Graph Optimization..." << std::endl;
        std::cout << "Initial graph: " << "#nodes: " << nodes.size() << " | #edges: " << edges.size() << std::endl;

        ceres::Problem problem;
        ceres::LossFunction* loss_function = nullptr;  // Squared loss
        ceres::Manifold* sphere_manifold = new ceres::SphereManifold<3>;

        double mu = ComputeLineProcessWeight(max_correspondence_distance, preference_loop_closure);
        std::cout << "Mu: " << mu << std::endl;

        // Add pose graph constraints
        for (const auto& edge : edges) {
            const Eigen::Matrix4d moment_sqrt = MomentSqrtFromInformation(edge.information);
            if (!edge.uncertain) {
                problem.AddResidualBlock(
                    CreateCertainRevoluteModelResidual(edge.relative_rotation, edge.relative_translation, moment_sqrt),
                    loss_function,
                    &nodes[edge.id1], &nodes[edge.id2],
                    art_axis.data(), pivot_point.data()
                );
            }
            else {
                double *conf_ptr = edge.confidence.get();

                problem.AddResidualBlock(
                    CreateUnCertainRevoluteModelResidual(edge.relative_rotation, edge.relative_translation, moment_sqrt),
                    loss_function,
                    &nodes[edge.id1], &nodes[edge.id2],
                    art_axis.data(), pivot_point.data(),
                    conf_ptr
                );

                // Add regularization on l_ij
                problem.AddResidualBlock(
                    CreateRegularizationCost(mu),
                    loss_function,
                    conf_ptr
                );

                // Enforce confidence to stay within [0,1]
                problem.SetParameterLowerBound(conf_ptr, 0, 0.000001);
                problem.SetParameterUpperBound(conf_ptr, 0, 1.0);
            }

        }

        for (const auto& prior : state_change_priors) {
            problem.AddResidualBlock(
                CreateStateChangeResidual(prior.change, prior.weight),
                loss_function,
                &nodes[prior.id1], &nodes[prior.id2]
            );
        }

        // The angles are plain reals. An edge depends on them only through the rotation between its
        // two nodes, which leaves each angle free by full turns; the caller makes the sequence
        // continuous.
        // Nodes that no edge or prior refers to are not part of the problem; they keep their value.

        // Keep the axis at unit length. Without edges it is not part of the problem.
        if (problem.HasParameterBlock(art_axis.data())) {
            problem.SetManifold(art_axis.data(), sphere_manifold);
        } else {
            delete sphere_manifold;
        }

        // Fix the state of node 0
        if (problem.HasParameterBlock(&nodes[0])) {
            problem.SetParameterBlockConstant(&nodes[0]);
        }

        // Solver options
        ceres::Solver::Options options;
        options.minimizer_type = ceres::TRUST_REGION;
        options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
        options.function_tolerance = 1e-12;
        options.parameter_tolerance = 1e-12;

        options.max_num_iterations = iterations;
        options.num_threads = std::max(1, num_threads);

        options.minimizer_progress_to_stdout = true;

        // Solve the problem
        ceres::Solver::Summary summary;
        ceres::Solve(options, &problem, &summary);
        std::cout << summary.BriefReport() << std::endl;

        std::cout << "Pose Graph Optimization Completed!" << std::endl;

        return SummaryToDict(summary);
    }

};

// Pose graph of a sliding part: one displacement per node, one shared axis
class PrismaticPoseGraphOptimizer {
public:
    std::unordered_map<int, double> nodes;
    std::vector<PoseGraphEdge> edges;
    std::vector<StateChangePrior> state_change_priors;
    Eigen::Vector3d art_axis;

    void addNode(int id, const double& d) {
        nodes[id] = d;
    }

    void set_articulation_axis(const Eigen::Vector3d& axis) {
        art_axis = axis.normalized();  // Ensure unit norm
    }

    void addEdge(int id1, int id2, const Eigen::Quaterniond& r, const Eigen::Vector3d& t,
        const Eigen::Matrix<double, 6, 6>& info, double confidence = 1.0, bool uncertain = false) {

        std::shared_ptr<double> conf_ptr = std::make_shared<double>(confidence);
        edges.emplace_back(id1, id2, r, t, info, conf_ptr, uncertain);
    }

    void addStateChangePrior(int id1, int id2, double change, double weight) {
        state_change_priors.push_back({id1, id2, change, weight});
    }

    // Weight of the line process, see Section 5 of [Choi et al. 2015]
    double ComputeLineProcessWeight(double max_correspondence_distance, double preference_loop_closure) {
        int n_edges = (int) edges.size();
        double average_number_of_correspondences = 0.0;
        double preference_loop_closure_ = preference_loop_closure;
        double max_correspondence_distance_ = max_correspondence_distance;
        for (int iter_edge = 0; iter_edge < n_edges; iter_edge++) {
            double number_of_correspondences = edges[iter_edge].information(5,5);
            average_number_of_correspondences += number_of_correspondences;
        }
        average_number_of_correspondences /= (double)n_edges;
        double line_process_weight =
            preference_loop_closure_ *
            pow(max_correspondence_distance_, 2) *
            average_number_of_correspondences;

        return line_process_weight;
    }

    void pruneGraph(double prune_confidence_thr = 0.25) {
        std::cout << "Pruning edges with confidence < " << prune_confidence_thr << std::endl;

        std::vector<PoseGraphEdge> kept_edges;

        for (const auto& edge : edges) {
            // Keep all certain edges
            if (!edge.uncertain) {
                kept_edges.push_back(edge);
                continue;
            }

            // If it's uncertain and confidence is high enough, keep it
            double thr = *(edge.confidence);
            if (edge.confidence && thr > prune_confidence_thr) {
                kept_edges.push_back(edge);
            }
        }

        edges = std::move(kept_edges);  // Replace with pruned list
        std::cout << "Pruned graph: " << "#nodes: " << nodes.size() << " | #edges: " << edges.size() << std::endl;
    }

    py::dict optimize(double max_correspondence_distance = 0.005, double preference_loop_closure = 1.0, int iterations = 200, int num_threads = 1) {
        std::cout << "Starting Pose Graph Optimization..." << std::endl;
        std::cout << "Initial graph: " << "#nodes: " << nodes.size() << " | #edges: " << edges.size() << std::endl;

        ceres::Problem problem;
        ceres::LossFunction* loss_function = nullptr;  // Squared loss
        ceres::Manifold* sphere_manifold = new ceres::SphereManifold<3>;

        double mu = ComputeLineProcessWeight(max_correspondence_distance, preference_loop_closure);
        std::cout << "Mu: " << mu << std::endl;

        // Add pose graph constraints
        for (const auto& edge : edges) {
            const Eigen::Matrix4d moment_sqrt = MomentSqrtFromInformation(edge.information);
            if (!edge.uncertain) {
                problem.AddResidualBlock(
                    CreateCertainPrismaticModelResidual(edge.relative_rotation, edge.relative_translation, moment_sqrt),
                    loss_function,
                    &nodes[edge.id1], &nodes[edge.id2],
                    art_axis.data()
                );
            }
            else {
                double *conf_ptr = edge.confidence.get();

                problem.AddResidualBlock(
                    CreateUnCertainPrismaticModelResidual(edge.relative_rotation, edge.relative_translation, moment_sqrt),
                    loss_function,
                    &nodes[edge.id1], &nodes[edge.id2],
                    art_axis.data(),
                    conf_ptr
                );

                // Add regularization on l_ij
                problem.AddResidualBlock(
                    CreateRegularizationCost(mu),
                    loss_function,
                    conf_ptr
                );

                // Enforce confidence to stay within [0,1]
                problem.SetParameterLowerBound(conf_ptr, 0, 0.000001);
                problem.SetParameterUpperBound(conf_ptr, 0, 1.0);
            }

        }

        for (const auto& prior : state_change_priors) {
            problem.AddResidualBlock(
                CreateStateChangeResidual(prior.change, prior.weight),
                loss_function,
                &nodes[prior.id1], &nodes[prior.id2]
            );
        }

        // Keep the axis at unit length. Without edges it is not part of the problem.
        if (problem.HasParameterBlock(art_axis.data())) {
            problem.SetManifold(art_axis.data(), sphere_manifold);
        } else {
            delete sphere_manifold;
        }

        // Fix the state of node 0
        if (problem.HasParameterBlock(&nodes[0])) {
            problem.SetParameterBlockConstant(&nodes[0]);
        }

        // Solver options
        ceres::Solver::Options options;
        options.minimizer_type = ceres::TRUST_REGION;
        options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
        options.function_tolerance = 1e-12;
        options.parameter_tolerance = 1e-12;

        options.max_num_iterations = iterations;
        options.num_threads = std::max(1, num_threads);

        options.minimizer_progress_to_stdout = true;

        // Solve the problem
        ceres::Solver::Summary summary;
        ceres::Solve(options, &problem, &summary);
        std::cout << summary.BriefReport() << std::endl;

        std::cout << "Pose Graph Optimization Completed!" << std::endl;

        return SummaryToDict(summary);
    }

};

// Python bindings
PYBIND11_MODULE(part_pgo, m) {
    m.doc() = "Pose Graph Optimization Python Bindings using Ceres & Pybind11";
    // Checked by funrec/_ceres/__init__.py against the version the Python code expects, so that a
    // build from older sources is reported. Raise both together when the Python code starts to
    // rely on a change made here.
    m.attr("INTERFACE_VERSION") = 1;

    py::class_<RevolutePoseGraphOptimizer>(m, "RevolutePoseGraphOptimizer")
        .def(py::init<>())
        .def("add_node", &RevolutePoseGraphOptimizer::addNode)
        .def("set_articulation_axis", &RevolutePoseGraphOptimizer::set_articulation_axis)
        .def("set_articulation_pivot", &RevolutePoseGraphOptimizer::set_pivot_point)

        .def("add_edge", [](RevolutePoseGraphOptimizer& self, int id1, int id2,
            const Eigen::Vector4d& q, const Eigen::Vector3d& t,
            const Eigen::Matrix<double, 6, 6>& info,
            double confidence, bool uncertain) {
            self.addEdge(id1, id2, Eigen::Quaterniond(q(3), q(0), q(1), q(2)), t, info, confidence, uncertain);
        })
        .def("add_state_change_prior", &RevolutePoseGraphOptimizer::addStateChangePrior)
        .def("optimize", &RevolutePoseGraphOptimizer::optimize, py::arg("max_correspondence_distance") = 0.005,
            py::arg("preference_loop_closure") = 1.0, py::arg("iterations") = 200,
            py::arg("num_threads") = 1)
        .def("prune_graph", &RevolutePoseGraphOptimizer::pruneGraph, py::arg("prune_confidence_thr") = 0.25)

        .def("get_optimized_poses", [](const RevolutePoseGraphOptimizer& self) {
            std::vector<std::tuple<int, Eigen::Vector4d, Eigen::Vector3d>> poses;
            for (const auto& [id, theta] : self.nodes) {
                Eigen::AngleAxisd aa(theta, self.art_axis.normalized());
                Eigen::Matrix3d R = aa.toRotationMatrix();
                Eigen::Vector3d t = (Eigen::Matrix3d::Identity() - R) * self.pivot_point;

                Eigen::Quaterniond q(R);
                Eigen::Vector4d quat(q.x(), q.y(), q.z(), q.w());
                poses.emplace_back(id, quat, t);
            }
            return poses;
        })
        .def("get_optimized_states", [](const RevolutePoseGraphOptimizer& self) {
            std::vector<std::tuple<int, double>> poses;
            for (const auto& [id, theta] : self.nodes) {
                poses.emplace_back(id, theta);
            }
            return poses;
        })
        .def("get_articulation_axis", [](const RevolutePoseGraphOptimizer& self) {
            return self.art_axis.normalized();
        }, "Get the optimized articulation axis (unit vector)")

        .def("get_articulation_pivot", [](const RevolutePoseGraphOptimizer& self) {
            return self.pivot_point;
        }, "Get the optimized pivot point")

        .def("get_edge_confidences", [](const RevolutePoseGraphOptimizer& self) {
            std::vector<std::tuple<int, int, double>> edge_confidences;
            for (const auto& edge : self.edges) {
                double conf = edge.confidence ? *(edge.confidence) : 0.0;
                edge_confidences.emplace_back(edge.id1, edge.id2, conf);
            }
            return edge_confidences;
        });


    py::class_<PrismaticPoseGraphOptimizer>(m, "PrismaticPoseGraphOptimizer")
        .def(py::init<>())
        .def("add_node", &PrismaticPoseGraphOptimizer::addNode)
        .def("set_articulation_axis", &PrismaticPoseGraphOptimizer::set_articulation_axis)

        .def("add_edge", [](PrismaticPoseGraphOptimizer& self, int id1, int id2,
            const Eigen::Vector4d& q, const Eigen::Vector3d& t,
            const Eigen::Matrix<double, 6, 6>& info,
            double confidence, bool uncertain) {
            self.addEdge(id1, id2, Eigen::Quaterniond(q(3), q(0), q(1), q(2)), t, info, confidence, uncertain);
        })
        .def("add_state_change_prior", &PrismaticPoseGraphOptimizer::addStateChangePrior)
        .def("optimize", &PrismaticPoseGraphOptimizer::optimize, py::arg("max_correspondence_distance") = 0.005,
            py::arg("preference_loop_closure") = 1.0, py::arg("iterations") = 200,
            py::arg("num_threads") = 1)
        .def("prune_graph", &PrismaticPoseGraphOptimizer::pruneGraph, py::arg("prune_confidence_thr") = 0.25)

        .def("get_optimized_poses", [](const PrismaticPoseGraphOptimizer& self) {
            std::vector<std::tuple<int, Eigen::Vector4d, Eigen::Vector3d>> poses;
            const Eigen::Vector3d a = self.art_axis.normalized();
            for (const auto& [id, d] : self.nodes) {
                Eigen::Vector3d t = d * a;

                const Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
                Eigen::Vector4d quat(q.x(), q.y(), q.z(), q.w());
                poses.emplace_back(id, quat, t);
            }
            return poses;
        })
        .def("get_optimized_states", [](const PrismaticPoseGraphOptimizer& self) {
            std::vector<std::tuple<int, double>> poses;
            for (const auto& [id, d] : self.nodes) {
                poses.emplace_back(id, d);
            }
            return poses;
        })
        .def("get_articulation_axis", [](const PrismaticPoseGraphOptimizer& self) {
            return self.art_axis.normalized();
        }, "Get the optimized articulation axis (unit vector)")

        .def("get_edge_confidences", [](const PrismaticPoseGraphOptimizer& self) {
            std::vector<std::tuple<int, int, double>> edge_confidences;
            for (const auto& edge : self.edges) {
                double conf = edge.confidence ? *(edge.confidence) : 0.0;
                edge_confidences.emplace_back(edge.id1, edge.id2, conf);
            }
            return edge_confidences;
        });
}
