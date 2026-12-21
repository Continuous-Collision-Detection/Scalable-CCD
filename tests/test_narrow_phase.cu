#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/catch_approx.hpp>

#include "io.hpp"
#include "ground_truth.hpp"

#include <scalable_ccd/config.hpp>

#include <scalable_ccd/cuda/ccd.cuh>
#include <scalable_ccd/cuda/narrow_phase/narrow_phase.cuh>
#include <scalable_ccd/utils/logger.hpp>
#include <scalable_ccd/utils/profiler.hpp>

#include <filesystem>
namespace fs = std::filesystem;

TEST_CASE("Test CUDA narrow phase", "[gpu][cuda][narrow_phase]")
{
    using namespace scalable_ccd;
    using namespace scalable_ccd::cuda;

    const fs::path data(SCALABLE_CCD_DATA_DIR);

    const fs::path file_t0 =
        data / "cloth-ball" / "frames" / "cloth_ball92.ply";
    const fs::path file_t1 =
        data / "cloth-ball" / "frames" / "cloth_ball93.ply";

    const fs::path vf_ground_truth =
        data / "cloth-ball" / "boxes" / "92vf.json";
    const fs::path ee_ground_truth =
        data / "cloth-ball" / "boxes" / "92ee.json";

    // ------------------------------------------------------------------------
    // Load meshes

    Eigen::MatrixXd vertices_t0, vertices_t1;
    Eigen::MatrixXi edges, faces;
    parse_mesh(file_t0, file_t1, vertices_t0, vertices_t1, faces, edges);

    constexpr bool allow_zero_toi = true;
    constexpr Scalar min_distance = 0;
    constexpr int max_iterations = -1;
    constexpr Scalar tolerance = 1e-6;
    constexpr Scalar memory_limit_GB = 0;

#ifdef SCALABLE_CCD_TOI_PER_QUERY
    std::vector<std::tuple<int, int, Scalar>> collisions;
#endif

    Scalar toi =
        ccd(vertices_t0, vertices_t1, edges, faces, min_distance,
            max_iterations, tolerance, allow_zero_toi,
#ifdef SCALABLE_CCD_TOI_PER_QUERY
            collisions,
#endif
            memory_limit_GB);

#ifdef SCALABLE_CCD_TOI_PER_QUERY
    for (const auto& [i, j, _toi] : collisions) {
        CHECK(toi <= _toi);
    }
#endif

    CHECK(toi == Catch::Approx(3.814697265625e-06));

#ifdef SCALABLE_CCD_WITH_PROFILER
    profiler().data()["memory_limit_GB"] = memory_limit_GB;
    profiler().data()["toi"] = toi;
    profiler().print();
#endif
}
TEST_CASE(
    "A query that runs out of checks still reports its collision",
    "[gpu][cuda][narrow_phase]")
{
    using namespace scalable_ccd;
    using namespace scalable_ccd::cuda;

    // n-body-simulation step 18, edge-edge query 32691: a short edge sweeps
    // through the interior of a static one at t* = 0.905303408..., and the
    // search needs more than 1e7 checks to resolve it at tolerance 1e-6.
    const long long rows[8][6] = {
        { 1535259, 1048576, 15812951, 4194304, -11202463, 8388608 },
        { 12138847, 8388608, 15812951, 4194304, -1403869, 1048576 },
        { 10031817, 16777216, 9, 8, -6054737, 4194304 },
        { 10195009, 8388608, 15, 16, -10195009, 8388608 },
        { 8616843, 8388608, 11626737, 16777216, -662777, 524288 },
        { 4236809, 4194304, 11626737, 16777216, -10632921, 8388608 },
        { 10031817, 16777216, 9, 8, -6054737, 4194304 },
        { 10195009, 8388608, 15, 16, -10195009, 8388608 },
    };
    Eigen::MatrixXd V0(4, 3), V1(4, 3);
    for (int i = 0; i < 4; ++i) {
        for (int d = 0; d < 3; ++d) {
            V0(i, d) = double(rows[i][2 * d]) / double(rows[i][2 * d + 1]);
            V1(i, d) =
                double(rows[4 + i][2 * d]) / double(rows[4 + i][2 * d + 1]);
        }
    }
    Eigen::MatrixXi E(2, 2), F(1, 3);
    E << 0, 1, 2, 3;
    F << 0, 1, 2;
    const Scalar t_star = 0.9053034080819917;

    const int max_iterations = GENERATE(-1, int(1e7));

    const DeviceMatrix<Scalar> d_V0(V0), d_V1(V1);
    const DeviceMatrix<int> d_E(E), d_F(F);
    const thrust::device_vector<int2> overlaps(1, make_int2(0, 1));
#ifdef SCALABLE_CCD_TOI_PER_QUERY
    std::vector<std::tuple<int, int, Scalar>> collisions;
#endif
    Scalar toi = 1;
    narrow_phase<false>(
        d_V0, d_V1, d_E, d_F, overlaps, /*threads=*/1024, max_iterations,
        /*tol=*/1e-6, /*minimum_separation_distance=*/0,
        /*allow_zero_toi=*/true, std::make_shared<MemoryHandler>(),
#ifdef SCALABLE_CCD_TOI_PER_QUERY
        collisions,
#endif
        toi);

    CHECK(toi < 1);
    CHECK(toi <= t_star);
}
