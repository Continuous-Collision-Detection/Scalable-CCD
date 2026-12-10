#pragma once

#include <scalable_ccd/config.hpp>
#include <scalable_ccd/cuda/scalar.cuh>

namespace scalable_ccd::cuda {

struct CCDData {
    Vector3 v0s;
    Vector3 v1s;
    Vector3 v2s;
    Vector3 v3s;
    Vector3 v0e;
    Vector3 v1e;
    Vector3 v2e;
    Vector3 v3e;
    Array3 err; // error bound of each query, calculated from each scene
    Array3 tol; // domain tolerance to help decide which dimension to split
    Scalar ms;  // minimum separation (in the query's local scale)
    /// @brief The power-of-two factor that maps the query's world
    /// coordinates to its local, recentered coordinates (see
    /// normalize_query). World-unit inputs (co-domain tolerance, minimum
    /// separation) are multiplied by it; the outputs (t, u, v) are
    /// dimensionless and unaffected.
    Scalar scale = 1;
#ifdef SCALABLE_CCD_TOI_PER_QUERY
    Scalar toi;
    int aid;
    int bid;
#endif
    int nbr_checks = 0;
};

#ifdef __CUDACC__

/// @brief Recenter a query at its bounding-box midpoint and rescale it by a
/// power of two so that its largest coordinate magnitude lies in (1/2, 1].
///
/// The co-domain function is translation-invariant and homogeneous of
/// degree 1 in the eight input points, and multiplication by a power of two
/// is exact in floating point, so the roots (t, u, v) are unchanged. The
/// numerical-error bound, however, is computed from the coordinate
/// magnitudes (err = C * eps * max(|x|, 1)^3 per axis): evaluated on world
/// coordinates it grows cubically with the query's distance from the
/// origin, while on the normalized coordinates it reduces to the constant
/// C * eps. This keeps the inclusion test sharp for scenes of any position
/// and size instead of only near the unit cube.
///
/// The recentering subtraction rounds each local coordinate by at most half
/// an ulp; get_numerical_error adds an allowance for that input
/// perturbation on top of the evaluation bound.
///
/// @param data The query to normalize in place (points, ms, and scale).
__device__ inline void normalize_query(CCDData& data)
{
    Vector3* const points[8] = {
        &data.v0s, &data.v1s, &data.v2s, &data.v3s,
        &data.v0e, &data.v1e, &data.v2e, &data.v3e,
    };

    Vector3 box_min = *points[0];
    Vector3 box_max = *points[0];
    for (int i = 1; i < 8; i++) {
        box_min = box_min.cwiseMin(*points[i]);
        box_max = box_max.cwiseMax(*points[i]);
    }
    const Vector3 mid = Scalar(0.5) * (box_min + box_max);

    Scalar extent = 0;
    for (int i = 0; i < 8; i++) {
        *points[i] -= mid;
        extent = max(extent, points[i]->cwiseAbs().maxCoeff());
    }

    // 2^(-ceil(log2(extent))) maps extent into (1/2, 1]; the multiplication
    // is exact. Guard degenerate (point) queries and non-finite input.
    data.scale = 1;
    if (extent > 0 && isfinite(extent)) {
        data.scale = exp2(-ceil(log2(extent)));
        for (int i = 0; i < 8; i++) {
            *points[i] *= data.scale;
        }
        data.ms *= data.scale;
    }
}

#endif // __CUDACC__

} // namespace scalable_ccd::cuda