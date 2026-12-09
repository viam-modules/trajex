// trajex C ABI boost.test suite.
//
// Scope: the shim layer (marshaling, lifetime, key/dtype/shape
// validation, error reporting). The underlying TOTG algorithm has its
// own test coverage; this suite intentionally treats `totg_generate` as
// a glue function and validates only sanity-level invariants on its
// output -- not golden values.

#define BOOST_TEST_MODULE viam_trajex_capi
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include <viam/trajex/capi/capi.h>

namespace {

// RAII handle for viam_trajex_tensor_map_t. unique_ptr with a custom
// deleter is the standard pattern; the alias keeps test bodies readable.
struct tensor_map_deleter {
    void operator()(viam_trajex_tensor_map_t* p) const noexcept {
        viam_trajex_tensor_map_destroy(p);
    }
};
using map_owner = std::unique_ptr<viam_trajex_tensor_map_t, tensor_map_deleter>;

map_owner make_map() {
    map_owner m{viam_trajex_tensor_map_create()};
    BOOST_TEST_REQUIRE(m);
    return m;
}

// RAII handle for the heap-allocated diagnostic string returned by
// viam_trajex_totg_generate.
struct error_string_deleter {
    void operator()(const char* p) const noexcept {
        viam_trajex_string_destroy(p);
    }
};
using error_string = std::unique_ptr<const char, error_string_deleter>;

// Pair of (status, owned-error) returned by run_totg(). Lets callers
// inspect both fields without worrying about the const char* lifetime.
struct totg_result {
    int status = 0;
    error_string error;
};

// Wrap viam_trajex_totg_generate so the diagnostic-string lifetime is
// always RAII-managed even on success (where error.get() is nullptr,
// which the deleter no-ops).
totg_result run_totg(const viam_trajex_tensor_map_t* inputs,
                     viam_trajex_tensor_map_t* outputs,
                     const viam_trajex_kinematics_chain_t* chain = nullptr) {
    const char* raw = nullptr;
    const int status = viam_trajex_totg_generate(chain, inputs, outputs, &raw);
    return {status, error_string{raw}};
}

// Aggregate the four view-out fields into one struct so test bodies can
// query a key cleanly in a single line.
struct view_fields {
    viam_trajex_dtype_t dtype = VIAM_TRAJEX_DTYPE_F64;
    std::size_t rank = 0;
    const std::size_t* dims = nullptr;
    const void* data = nullptr;
};

view_fields view_required(const viam_trajex_tensor_map_t* m, const char* key) {
    view_fields v;
    const int ret = viam_trajex_tensor_map_view(m, key, &v.dtype, &v.rank, &v.dims, &v.data);
    BOOST_TEST_REQUIRE(ret == 0);
    return v;
}

// Populate the given input map with a minimal valid TOTG input set: 3
// waypoints in 2-DOF space, modest limits, modest tolerance. Used as
// the baseline for the end-to-end test and as the starting point for
// error-path tests that override a single key.
void populate_simple_totg_inputs(viam_trajex_tensor_map_t* inputs) {
    // clang-format off
    const std::vector<double> waypoints = {
        0.0, 0.0,
        1.0, 0.5,
        2.0, 1.0,
    };
    // clang-format on
    const std::vector<std::size_t> waypoints_dims = {3, 2};
    BOOST_TEST_REQUIRE(
        viam_trajex_tensor_map_insert_f64(inputs, viam_trajex_totg_key_waypoints_rads, 2, waypoints_dims.data(), waypoints.data()) == 0);

    const std::vector<double> velocity_limits = {1.0, 1.0};
    const std::vector<double> acceleration_limits = {1.0, 1.0};
    const std::vector<std::size_t> dof_dims = {2};
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_f64(
                           inputs, viam_trajex_totg_key_velocity_limits_rads_per_sec, 1, dof_dims.data(), velocity_limits.data()) == 0);
    BOOST_TEST_REQUIRE(
        viam_trajex_tensor_map_insert_f64(
            inputs, viam_trajex_totg_key_acceleration_limits_rads_per_sec2, 1, dof_dims.data(), acceleration_limits.data()) == 0);

    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(inputs, viam_trajex_totg_key_path_tolerance_delta_rads, 0.01) == 0);
}

// viam_trajex_totg_generate requires a sample rate, and viam_trajex_totg_trajectory_create refuses
// one, so tests that generate add it to the shared inputs separately, after creating any handle
// from them.
void insert_sampling_rate(viam_trajex_tensor_map_t* inputs, double frequency_hz = 100.0) {
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(inputs, viam_trajex_totg_key_trajectory_sampling_freq_hz, frequency_hz) ==
                       0);
}

// RAII handle for viam_trajex_totg_streaming_session_t.
struct streaming_session_deleter {
    void operator()(viam_trajex_totg_streaming_session_t* p) const noexcept {
        viam_trajex_totg_streaming_session_destroy(p);
    }
};
using session_owner = std::unique_ptr<viam_trajex_totg_streaming_session_t, streaming_session_deleter>;

// Minimal valid streaming session: 2 DOF, modest limits, 100 Hz.
session_owner make_streaming_session() {
    const auto options = make_map();
    const std::vector<double> velocity_limits = {1.0, 1.0};
    const std::vector<double> acceleration_limits = {1.0, 1.0};
    const std::vector<std::size_t> dof_dims = {2};
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_f64(
                           options.get(), viam_trajex_totg_key_velocity_limits_rads_per_sec, 1, dof_dims.data(), velocity_limits.data()) ==
                       0);
    BOOST_TEST_REQUIRE(
        viam_trajex_tensor_map_insert_f64(
            options.get(), viam_trajex_totg_key_acceleration_limits_rads_per_sec2, 1, dof_dims.data(), acceleration_limits.data()) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(options.get(), viam_trajex_totg_key_path_tolerance_delta_rads, 0.01) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(options.get(), viam_trajex_totg_key_trajectory_sampling_freq_hz, 100.0) ==
                       0);

    const char* raw = nullptr;
    session_owner session{viam_trajex_totg_streaming_session_create(nullptr, options.get(), &raw)};
    const error_string owned_error{raw};
    BOOST_TEST_REQUIRE(session);
    return session;
}

// Wrap a flat list of 2-DOF waypoint coordinates into a batch map for extend().
map_owner make_waypoint_batch(const std::vector<double>& coordinates) {
    auto batch = make_map();
    const std::vector<std::size_t> dims = {coordinates.size() / 2, 2};
    BOOST_TEST_REQUIRE(
        viam_trajex_tensor_map_insert_f64(batch.get(), viam_trajex_totg_key_waypoints_rads, 2, dims.data(), coordinates.data()) == 0);
    return batch;
}

// RAII handles for the kinematic chain builder and chain.
struct chain_builder_deleter {
    void operator()(viam_trajex_kinematics_chain_builder_t* p) const noexcept {
        viam_trajex_kinematics_chain_builder_destroy(p);
    }
};
using chain_builder_owner = std::unique_ptr<viam_trajex_kinematics_chain_builder_t, chain_builder_deleter>;

struct chain_deleter {
    void operator()(viam_trajex_kinematics_chain_t* p) const noexcept {
        viam_trajex_kinematics_chain_destroy(p);
    }
};
using chain_owner = std::unique_ptr<viam_trajex_kinematics_chain_t, chain_deleter>;

constexpr double k_identity_rotation[4] = {1.0, 0.0, 0.0, 0.0};
constexpr double k_z_axis[3] = {0.0, 0.0, 1.0};

// Two 1m planar links rotating about z, ending in a 1m fixed flange, built through the C ABI.
chain_owner make_planar_2link_chain() {
    const chain_builder_owner builder{viam_trajex_kinematics_chain_builder_create()};
    BOOST_TEST_REQUIRE(builder);
    const double base[3] = {0.0, 0.0, 0.0};
    const double link[3] = {1.0, 0.0, 0.0};
    BOOST_TEST_REQUIRE(viam_trajex_kinematics_chain_builder_extend_rotational(builder.get(), base, k_identity_rotation, k_z_axis) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_kinematics_chain_builder_extend_rotational(builder.get(), link, k_identity_rotation, k_z_axis) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_kinematics_chain_builder_extend_fixed(builder.get(), link, k_identity_rotation) == 0);

    const char* raw = nullptr;
    chain_owner chain{viam_trajex_kinematics_chain_builder_build(builder.get(), &raw)};
    const error_string owned_error{raw};
    BOOST_TEST_REQUIRE(chain);
    return chain;
}

std::array<double, 3> end_position(const viam_trajex_kinematics_chain_t* chain, const double* q, std::size_t n_q) {
    std::array<double, 3> position{};
    const char* raw = nullptr;
    const int status = viam_trajex_kinematics_chain_end_position(chain, q, n_q, position.data(), &raw);
    const error_string owned_error{raw};
    BOOST_TEST_REQUIRE(status == 0);
    return position;
}

double end_linear_speed(const viam_trajex_kinematics_chain_t* chain, const double* q, const double* q_dot, std::size_t n_q) {
    double speed = -1.0;
    const char* raw = nullptr;
    const int status = viam_trajex_kinematics_chain_end_linear_speed(chain, q, q_dot, n_q, &speed, &raw);
    const error_string owned_error{raw};
    BOOST_TEST_REQUIRE(status == 0);
    return speed;
}

// Returns the fastest the chain's end moved at any sample of a 2-DOF output map, from each sample's
// configuration and joint velocities.
double peak_tcp_speed(const viam_trajex_kinematics_chain_t* chain, const viam_trajex_tensor_map_t* outputs) {
    const auto configurations = view_required(outputs, viam_trajex_totg_key_configurations_rads);
    const auto velocities = view_required(outputs, viam_trajex_totg_key_velocities_rads_per_sec);
    const auto* q = static_cast<const double*>(configurations.data);
    const auto* q_dot = static_cast<const double*>(velocities.data);
    double peak = 0.0;
    for (std::size_t i = 0; i < configurations.dims[0]; ++i) {
        peak = std::max(peak, end_linear_speed(chain, q + (i * 2), q_dot + (i * 2), 2));
    }
    return peak;
}

// A 2-DOF move on the planar 2-link where the joints are loose and the acceleration is small, so
// a tight TCP cap is what binds.
constexpr double k_tcp_cap = 0.3;

void populate_tcp_bound_limits(viam_trajex_tensor_map_t* inputs) {
    const std::vector<double> velocity_limits = {100.0, 100.0};
    const std::vector<double> acceleration_limits = {0.05, 0.05};
    const std::vector<std::size_t> dof_dims = {2};
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_f64(
                           inputs, viam_trajex_totg_key_velocity_limits_rads_per_sec, 1, dof_dims.data(), velocity_limits.data()) == 0);
    BOOST_TEST_REQUIRE(
        viam_trajex_tensor_map_insert_f64(
            inputs, viam_trajex_totg_key_acceleration_limits_rads_per_sec2, 1, dof_dims.data(), acceleration_limits.data()) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(inputs, viam_trajex_totg_key_path_tolerance_delta_rads, 0.001) == 0);
}

std::vector<double> tcp_bound_waypoints() {
    return {0.0, 2.0, 10.0, 0.0};
}

void populate_tcp_bound_inputs(viam_trajex_tensor_map_t* inputs) {
    populate_tcp_bound_limits(inputs);
    const auto waypoints = tcp_bound_waypoints();
    const std::vector<std::size_t> dims = {2, 2};
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_f64(inputs, viam_trajex_totg_key_waypoints_rads, 2, dims.data(), waypoints.data()) ==
                       0);
}

}  // namespace

// ============================================================================
// Tensor map round-trip
// ============================================================================

BOOST_AUTO_TEST_CASE(scalar_f64_roundtrip) {
    const auto m = make_map();
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(m.get(), "k", 3.14) == 0);

    const auto v = view_required(m.get(), "k");
    BOOST_TEST(v.dtype == VIAM_TRAJEX_DTYPE_F64);
    BOOST_TEST(v.rank == 1U);
    BOOST_TEST_REQUIRE(v.dims != nullptr);
    BOOST_TEST(v.dims[0] == 1U);
    BOOST_TEST_REQUIRE(v.data != nullptr);
    BOOST_TEST(*static_cast<const double*>(v.data) == 3.14);
}

BOOST_AUTO_TEST_CASE(scalar_i64_roundtrip) {
    const auto m = make_map();
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_i64(m.get(), "k", std::int64_t{42}) == 0);

    const auto v = view_required(m.get(), "k");
    BOOST_TEST(v.dtype == VIAM_TRAJEX_DTYPE_I64);
    BOOST_TEST(v.rank == 1U);
    BOOST_TEST_REQUIRE(v.dims != nullptr);
    BOOST_TEST(v.dims[0] == 1U);
    BOOST_TEST_REQUIRE(v.data != nullptr);
    BOOST_TEST(*static_cast<const std::int64_t*>(v.data) == 42);
}

BOOST_AUTO_TEST_CASE(array_f64_2d_roundtrip) {
    const auto m = make_map();
    const std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const std::vector<std::size_t> dims = {2, 3};

    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_f64(m.get(), "k", 2, dims.data(), data.data()) == 0);

    const auto v = view_required(m.get(), "k");
    BOOST_TEST(v.dtype == VIAM_TRAJEX_DTYPE_F64);
    BOOST_TEST(v.rank == 2U);
    BOOST_TEST(v.dims[0] == 2U);
    BOOST_TEST(v.dims[1] == 3U);

    const auto* out = static_cast<const double*>(v.data);
    for (std::size_t i = 0; i < data.size(); ++i) {
        BOOST_TEST(out[i] == data[i]);
    }
}

BOOST_AUTO_TEST_CASE(array_i64_1d_roundtrip) {
    const auto m = make_map();
    const std::vector<std::int64_t> data = {10, 20, 30, 40};
    const std::vector<std::size_t> dims = {4};

    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_i64(m.get(), "k", 1, dims.data(), data.data()) == 0);

    const auto v = view_required(m.get(), "k");
    BOOST_TEST(v.dtype == VIAM_TRAJEX_DTYPE_I64);
    BOOST_TEST(v.rank == 1U);
    BOOST_TEST(v.dims[0] == 4U);

    const auto* out = static_cast<const std::int64_t*>(v.data);
    for (std::size_t i = 0; i < data.size(); ++i) {
        BOOST_TEST(out[i] == data[i]);
    }
}

// ============================================================================
// Replace-on-duplicate
// ============================================================================

BOOST_AUTO_TEST_CASE(replace_on_duplicate_changes_value) {
    const auto m = make_map();
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(m.get(), "k", 1.0) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(m.get(), "k", 2.0) == 0);

    const auto v = view_required(m.get(), "k");
    BOOST_TEST(v.dtype == VIAM_TRAJEX_DTYPE_F64);
    BOOST_TEST(*static_cast<const double*>(v.data) == 2.0);
}

BOOST_AUTO_TEST_CASE(replace_on_duplicate_changes_dtype) {
    const auto m = make_map();
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(m.get(), "k", 1.0) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_i64(m.get(), "k", std::int64_t{99}) == 0);

    const auto v = view_required(m.get(), "k");
    BOOST_TEST(v.dtype == VIAM_TRAJEX_DTYPE_I64);
    BOOST_TEST(*static_cast<const std::int64_t*>(v.data) == 99);
}

// ============================================================================
// View pointer stability
// ============================================================================

// Per the documented contract, view-returned pointers remain valid until
// the map is destroyed or the corresponding key is replaced. Insertions
// of *other* keys must not invalidate the pointers. This depends on
// std::unordered_map's element-pointer-stability guarantee; if a future
// maintainer swaps the container, this test catches the regression.
BOOST_AUTO_TEST_CASE(view_pointer_stable_across_other_inserts) {
    const auto m = make_map();
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(m.get(), "a", 1.0) == 0);
    const auto v1 = view_required(m.get(), "a");

    // Insert several other keys, exercising any rehash that might happen.
    for (int i = 0; i < 32; ++i) {
        const std::string key = "filler_" + std::to_string(i);
        BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(m.get(), key.c_str(), static_cast<double>(i)) == 0);
    }

    const auto v2 = view_required(m.get(), "a");
    BOOST_TEST(v1.data == v2.data);
    BOOST_TEST(v1.dims == v2.dims);
    BOOST_TEST(*static_cast<const double*>(v2.data) == 1.0);
}

// Positive-direction check on the replacement contract: viewing after a
// replace returns the new data. We deliberately don't test the
// invalidated-pointer side -- dereferencing the old pointer would be
// undefined behavior, not a portable testable condition.
BOOST_AUTO_TEST_CASE(view_after_key_replacement_returns_new_data) {
    const auto m = make_map();
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(m.get(), "k", 1.0) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(m.get(), "k", 7.0) == 0);

    const auto v = view_required(m.get(), "k");
    BOOST_TEST(*static_cast<const double*>(v.data) == 7.0);
}

// ============================================================================
// Tensor map error paths
// ============================================================================

BOOST_AUTO_TEST_CASE(view_missing_key_returns_one) {
    const auto m = make_map();
    viam_trajex_dtype_t dtype = VIAM_TRAJEX_DTYPE_F64;
    std::size_t rank = 0;
    const std::size_t* dims = nullptr;
    const void* data = nullptr;
    const int ret = viam_trajex_tensor_map_view(m.get(), "missing", &dtype, &rank, &dims, &data);
    BOOST_TEST(ret == 1);
}

BOOST_AUTO_TEST_CASE(insert_rejects_null_handle) {
    BOOST_TEST(viam_trajex_tensor_map_insert_scalar_f64(nullptr, "k", 1.0) == -1);
}

BOOST_AUTO_TEST_CASE(insert_rejects_null_key) {
    const auto m = make_map();
    BOOST_TEST(viam_trajex_tensor_map_insert_scalar_f64(m.get(), nullptr, 1.0) == -1);
}

BOOST_AUTO_TEST_CASE(insert_rejects_zero_rank) {
    const auto m = make_map();
    BOOST_TEST(viam_trajex_tensor_map_insert(m.get(), "k", VIAM_TRAJEX_DTYPE_F64, 0, nullptr, nullptr) == -1);
}

BOOST_AUTO_TEST_CASE(view_rejects_null_handle) {
    viam_trajex_dtype_t dtype = VIAM_TRAJEX_DTYPE_F64;
    std::size_t rank = 0;
    const std::size_t* dims = nullptr;
    const void* data = nullptr;
    BOOST_TEST(viam_trajex_tensor_map_view(nullptr, "k", &dtype, &rank, &dims, &data) == -1);
}

BOOST_AUTO_TEST_CASE(destroy_null_is_noop) {
    // Documented as no-op; should not crash.
    viam_trajex_tensor_map_destroy(nullptr);
    viam_trajex_string_destroy(nullptr);
}

// ============================================================================
// totg_generate end-to-end sanity
// ============================================================================

BOOST_AUTO_TEST_CASE(totg_generate_basic_sanity) {
    const auto inputs = make_map();
    const auto outputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    insert_sampling_rate(inputs.get());

    const auto result = run_totg(inputs.get(), outputs.get());
    BOOST_TEST_REQUIRE(result.status == 0);
    BOOST_TEST_REQUIRE(!result.error);

    const auto times = view_required(outputs.get(), viam_trajex_totg_key_sample_times_sec);
    const auto configurations = view_required(outputs.get(), viam_trajex_totg_key_configurations_rads);
    const auto velocities = view_required(outputs.get(), viam_trajex_totg_key_velocities_rads_per_sec);
    const auto accelerations = view_required(outputs.get(), viam_trajex_totg_key_accelerations_rads_per_sec2);

    // All outputs are F64 per the schema.
    BOOST_TEST(times.dtype == VIAM_TRAJEX_DTYPE_F64);
    BOOST_TEST(configurations.dtype == VIAM_TRAJEX_DTYPE_F64);
    BOOST_TEST(velocities.dtype == VIAM_TRAJEX_DTYPE_F64);
    BOOST_TEST(accelerations.dtype == VIAM_TRAJEX_DTYPE_F64);

    // Ranks per the schema: times is 1D, the rest are 2D.
    BOOST_TEST_REQUIRE(times.rank == 1U);
    BOOST_TEST_REQUIRE(configurations.rank == 2U);
    BOOST_TEST_REQUIRE(velocities.rank == 2U);
    BOOST_TEST_REQUIRE(accelerations.rank == 2U);

    // n_samples is consistent across all four streams; n_dof matches the
    // input's velocity_limits.size() (here, 2).
    const std::size_t n_samples = times.dims[0];
    BOOST_TEST(n_samples > 0U);
    BOOST_TEST(configurations.dims[0] == n_samples);
    BOOST_TEST(configurations.dims[1] == 2U);
    BOOST_TEST(velocities.dims[0] == n_samples);
    BOOST_TEST(velocities.dims[1] == 2U);
    BOOST_TEST(accelerations.dims[0] == n_samples);
    BOOST_TEST(accelerations.dims[1] == 2U);

    // Sample times are monotonically increasing and start at t=0.
    const auto* t = static_cast<const double*>(times.data);
    BOOST_TEST(t[0] == 0.0);
    for (std::size_t i = 1; i < n_samples; ++i) {
        BOOST_TEST(t[i] > t[i - 1]);
    }

    // Endpoint configurations match the first and last waypoints
    // exactly (the trajectory must start and end at the requested
    // waypoints; if a glue bug transposed or scrambled the joint axes,
    // these break).
    const auto* c = static_cast<const double*>(configurations.data);
    BOOST_TEST(c[0] == 0.0);
    BOOST_TEST(c[1] == 0.0);
    const std::size_t last = (n_samples - 1) * 2;
    BOOST_TEST(c[last + 0] == 2.0);
    BOOST_TEST(c[last + 1] == 1.0);

    // No NaN or Inf anywhere.
    const auto all_finite = [](const double* arr, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(arr[i])) {
                return false;
            }
        }
        return true;
    };
    BOOST_TEST(all_finite(t, n_samples));
    BOOST_TEST(all_finite(c, n_samples * 2));
    BOOST_TEST(all_finite(static_cast<const double*>(velocities.data), n_samples * 2));
    BOOST_TEST(all_finite(static_cast<const double*>(accelerations.data), n_samples * 2));

    // Velocities are within the per-joint limits (small absolute
    // tolerance for floating-point slack). Acceleration is intentionally
    // not validated against limits -- known accel boundary violations in
    // trajex would force tolerance-tuning we don't want to be on the
    // hook for here.
    constexpr double k_velocity_tolerance = 1e-6;
    const auto* v = static_cast<const double*>(velocities.data);
    for (std::size_t s = 0; s < n_samples; ++s) {
        BOOST_TEST(std::abs(v[(s * 2) + 0]) <= 1.0 + k_velocity_tolerance);
        BOOST_TEST(std::abs(v[(s * 2) + 1]) <= 1.0 + k_velocity_tolerance);
    }
}

// ============================================================================
// totg_generate error paths
// ============================================================================

BOOST_AUTO_TEST_CASE(totg_generate_rejects_null_inputs) {
    const auto outputs = make_map();
    const auto result = run_totg(nullptr, outputs.get());
    BOOST_TEST(result.status == -1);
    BOOST_TEST_REQUIRE(result.error);
    BOOST_TEST(std::string(result.error.get()).size() > 0U);
}

BOOST_AUTO_TEST_CASE(totg_generate_rejects_null_outputs) {
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    const auto result = run_totg(inputs.get(), nullptr);
    BOOST_TEST(result.status == -1);
    BOOST_TEST_REQUIRE(result.error);
    BOOST_TEST(std::string(result.error.get()).size() > 0U);
}

BOOST_AUTO_TEST_CASE(totg_generate_missing_required_input) {
    // Construct an input map with only one of the four required keys
    // populated; the missing waypoints_rads should be the diagnostic.
    const auto inputs = make_map();
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(inputs.get(), viam_trajex_totg_key_path_tolerance_delta_rads, 0.01) == 0);

    const auto outputs = make_map();
    const auto result = run_totg(inputs.get(), outputs.get());
    BOOST_TEST(result.status == -1);
    BOOST_TEST_REQUIRE(result.error);
    BOOST_TEST(std::string(result.error.get()).find("waypoints_rads") != std::string::npos);
}

BOOST_AUTO_TEST_CASE(totg_generate_wrong_dtype_on_required_input) {
    // Build the simple input set, then overwrite waypoints_rads with an
    // I64 tensor instead of F64. The schema check should reject.
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    const std::vector<std::int64_t> bad = {0, 1, 2, 3};
    const std::vector<std::size_t> dims = {2, 2};
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_i64(inputs.get(), viam_trajex_totg_key_waypoints_rads, 2, dims.data(), bad.data()) ==
                       0);

    const auto outputs = make_map();
    const auto result = run_totg(inputs.get(), outputs.get());
    BOOST_TEST(result.status == -1);
    BOOST_TEST_REQUIRE(result.error);
    BOOST_TEST(std::string(result.error.get()).find("waypoints_rads") != std::string::npos);
}

BOOST_AUTO_TEST_CASE(totg_generate_wrong_shape_on_velocity_limits) {
    // Build the simple input set, then overwrite velocity_limits with a
    // 1D [3] tensor instead of 1D [2]. n_dof is derived from
    // velocity_limits, so the mismatch should surface against
    // waypoints_rads.shape[1] or acceleration_limits.size().
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    const std::vector<double> bad = {1.0, 1.0, 1.0};
    const std::vector<std::size_t> dims = {3};
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_f64(
                           inputs.get(), viam_trajex_totg_key_velocity_limits_rads_per_sec, 1, dims.data(), bad.data()) == 0);

    const auto outputs = make_map();
    const auto result = run_totg(inputs.get(), outputs.get());
    BOOST_TEST(result.status == -1);
    BOOST_TEST_REQUIRE(result.error);
    BOOST_TEST(std::string(result.error.get()).size() > 0U);
}

// ============================================================================
// Streaming session reporting parameters
//
// The session's behavior is covered by the C++ suite and its cgo binding by the
// Go suite. What neither of those can reach is the shim's handling of the
// reporting out-parameters, so that is all this section covers.
// ============================================================================

BOOST_AUTO_TEST_CASE(streaming_extend_accepts_null_reporting_parameters) {
    // The three reporting parameters are documented as optional. The Go binding always passes
    // all three, so nothing else in the tree exercises the NULL path, and getting it wrong
    // would be a crash rather than a wrong answer.
    const auto session = make_streaming_session();
    const auto batch = make_waypoint_batch({0.0, 0.0, 1.0, 0.0, 1.0, 1.0});

    const char* raw = nullptr;
    const int status = viam_trajex_totg_streaming_session_extend(session.get(), batch.get(), nullptr, nullptr, nullptr, &raw);
    const error_string owned_error{raw};
    BOOST_TEST(status == 0);
}

BOOST_AUTO_TEST_CASE(streaming_extend_leaves_reporting_parameters_untouched_on_failure) {
    // A call that failed has no outcome to describe, so the header promises it writes nothing
    // but error_out. A Go caller cannot observe this, since it discards the result whenever
    // the error is non-nil, which makes this the only place the contract can be checked.
    const auto session = make_streaming_session();
    const auto first = make_waypoint_batch({0.0, 0.0, 1.0, 0.0, 1.0, 1.0});
    {
        const char* raw = nullptr;
        const int status = viam_trajex_totg_streaming_session_extend(session.get(), first.get(), nullptr, nullptr, nullptr, &raw);
        const error_string owned_error{raw};
        BOOST_TEST_REQUIRE(status == 0);
    }

    // Seeded with values the call could not legitimately produce for this scenario.
    auto kind = VIAM_TRAJEX_TOTG_STREAMING_SESSION_EXTEND_NOOP;
    constexpr double k_sentinel = -12345.0;
    double branch_slack_sec = k_sentinel;
    double delta_total_duration_sec = k_sentinel;

    // First waypoint does not match the session's last, so the seam check rejects the batch.
    const auto mismatched = make_waypoint_batch({9.0, 9.0, 8.0, 8.0});
    const char* raw = nullptr;
    const int status = viam_trajex_totg_streaming_session_extend(
        session.get(), mismatched.get(), &kind, &branch_slack_sec, &delta_total_duration_sec, &raw);
    const error_string owned_error{raw};

    BOOST_TEST_REQUIRE(status == -1);
    BOOST_TEST(kind == VIAM_TRAJEX_TOTG_STREAMING_SESSION_EXTEND_NOOP);
    BOOST_TEST(branch_slack_sec == k_sentinel);
    BOOST_TEST(delta_total_duration_sec == k_sentinel);
}

// ============================================================================
// Kinematic chain
//
// The chain's kinematics are covered by the C++ suite. This section covers what
// the shim adds: marshaling the arrays, consuming the builder, and reporting.
// ============================================================================

BOOST_AUTO_TEST_CASE(kinematics_chain_end_position_matches_planar_geometry) {
    const auto chain = make_planar_2link_chain();

    const double straight[2] = {0.0, 0.0};
    const auto p = end_position(chain.get(), straight, 2);
    BOOST_TEST(p[0] == 2.0, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(std::abs(p[1]) < 1e-12);
    BOOST_TEST(std::abs(p[2]) < 1e-12);

    const double raised[2] = {std::numbers::pi / 2.0, 0.0};
    const auto r = end_position(chain.get(), raised, 2);
    BOOST_TEST(std::abs(r[0]) < 1e-12);
    BOOST_TEST(r[1] == 2.0, boost::test_tools::tolerance(1e-12));
}

BOOST_AUTO_TEST_CASE(kinematics_chain_build_consumes_the_builder) {
    const chain_builder_owner builder{viam_trajex_kinematics_chain_builder_create()};
    BOOST_TEST_REQUIRE(builder);
    const double origin[3] = {0.0, 0.0, 0.0};
    BOOST_TEST_REQUIRE(viam_trajex_kinematics_chain_builder_extend_rotational(builder.get(), origin, k_identity_rotation, k_z_axis) == 0);

    const char* raw = nullptr;
    const chain_owner chain{viam_trajex_kinematics_chain_builder_build(builder.get(), &raw)};
    const error_string first_error{raw};
    BOOST_TEST_REQUIRE(chain);
    BOOST_TEST(!first_error);

    BOOST_TEST(viam_trajex_kinematics_chain_builder_extend_fixed(builder.get(), origin, k_identity_rotation) == -1);

    raw = nullptr;
    const chain_owner again{viam_trajex_kinematics_chain_builder_build(builder.get(), &raw)};
    const error_string second_error{raw};
    BOOST_TEST(!again);
    BOOST_TEST_REQUIRE(second_error);
    BOOST_TEST(std::string(second_error.get()).find("already been built") != std::string::npos);
}

// A build that fails names the joint, and still spends the builder.
BOOST_AUTO_TEST_CASE(kinematics_chain_build_reports_an_invalid_joint) {
    const chain_builder_owner builder{viam_trajex_kinematics_chain_builder_create()};
    BOOST_TEST_REQUIRE(builder);
    const double origin[3] = {0.0, 0.0, 0.0};
    const double zero_axis[3] = {0.0, 0.0, 0.0};
    BOOST_TEST_REQUIRE(viam_trajex_kinematics_chain_builder_extend_fixed(builder.get(), origin, k_identity_rotation) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_kinematics_chain_builder_extend_translational(builder.get(), origin, k_identity_rotation, zero_axis) ==
                       0);

    const char* raw = nullptr;
    const chain_owner chain{viam_trajex_kinematics_chain_builder_build(builder.get(), &raw)};
    const error_string owned_error{raw};
    BOOST_TEST(!chain);
    BOOST_TEST_REQUIRE(owned_error);
    BOOST_TEST(std::string(owned_error.get()).find("joint 1") != std::string::npos);

    BOOST_TEST(viam_trajex_kinematics_chain_builder_extend_fixed(builder.get(), origin, k_identity_rotation) == -1);
}

BOOST_AUTO_TEST_CASE(kinematics_chain_builder_rejects_null_arguments) {
    const chain_builder_owner builder{viam_trajex_kinematics_chain_builder_create()};
    BOOST_TEST_REQUIRE(builder);
    const double origin[3] = {0.0, 0.0, 0.0};
    BOOST_TEST(viam_trajex_kinematics_chain_builder_extend_fixed(nullptr, origin, k_identity_rotation) == -1);
    BOOST_TEST(viam_trajex_kinematics_chain_builder_extend_fixed(builder.get(), nullptr, k_identity_rotation) == -1);
    BOOST_TEST(viam_trajex_kinematics_chain_builder_extend_rotational(builder.get(), origin, nullptr, k_z_axis) == -1);
    BOOST_TEST(viam_trajex_kinematics_chain_builder_extend_translational(builder.get(), origin, k_identity_rotation, nullptr) == -1);

    const char* raw = nullptr;
    BOOST_TEST(viam_trajex_kinematics_chain_builder_build(nullptr, &raw) == nullptr);
    const error_string owned_error{raw};
    BOOST_TEST(owned_error);

    viam_trajex_kinematics_chain_builder_destroy(nullptr);
    viam_trajex_kinematics_chain_destroy(nullptr);
}

BOOST_AUTO_TEST_CASE(kinematics_chain_end_position_rejects_a_wrong_joint_count) {
    const auto chain = make_planar_2link_chain();
    const double q[3] = {0.0, 0.0, 0.0};
    double out[3] = {};
    const char* raw = nullptr;
    BOOST_TEST(viam_trajex_kinematics_chain_end_position(chain.get(), q, 3, out, &raw) == -1);
    const error_string owned_error{raw};
    BOOST_TEST(owned_error);
}

// A chain of fixed joints alone has no joint vector, so q may be NULL with n_q zero, and the end
// sits wherever the fixed origins put it.
BOOST_AUTO_TEST_CASE(kinematics_chain_end_position_with_no_moving_joints) {
    const chain_builder_owner builder{viam_trajex_kinematics_chain_builder_create()};
    BOOST_TEST_REQUIRE(builder);
    const double first[3] = {1.0, 2.0, 3.0};
    const double second[3] = {0.5, 0.0, -1.0};
    BOOST_TEST_REQUIRE(viam_trajex_kinematics_chain_builder_extend_fixed(builder.get(), first, k_identity_rotation) == 0);
    BOOST_TEST_REQUIRE(viam_trajex_kinematics_chain_builder_extend_fixed(builder.get(), second, k_identity_rotation) == 0);

    const char* raw = nullptr;
    const chain_owner chain{viam_trajex_kinematics_chain_builder_build(builder.get(), &raw)};
    const error_string owned_error{raw};
    BOOST_TEST_REQUIRE(chain);

    const auto p = end_position(chain.get(), nullptr, 0);
    BOOST_TEST(p[0] == 1.5, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(p[1] == 2.0, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(p[2] == 2.0, boost::test_tools::tolerance(1e-12));

    BOOST_TEST(end_linear_speed(chain.get(), nullptr, nullptr, 0) == 0.0);
}

// With the arm straight out along x, the end is two metres from the first joint and one metre from
// the second. Turning either joint alone moves the end at that radius times the joint's rate. Turning
// them at equal and opposite rates holds the second link's direction fixed, and the end then moves
// with the second joint.
BOOST_AUTO_TEST_CASE(kinematics_chain_end_linear_speed_matches_planar_geometry) {
    const auto chain = make_planar_2link_chain();
    const double straight[2] = {0.0, 0.0};

    const double first_joint[2] = {1.5, 0.0};
    BOOST_TEST(end_linear_speed(chain.get(), straight, first_joint, 2) == 3.0, boost::test_tools::tolerance(1e-12));

    const double second_joint[2] = {0.0, 1.5};
    BOOST_TEST(end_linear_speed(chain.get(), straight, second_joint, 2) == 1.5, boost::test_tools::tolerance(1e-12));

    const double opposed[2] = {1.5, -1.5};
    BOOST_TEST(end_linear_speed(chain.get(), straight, opposed, 2) == 1.5, boost::test_tools::tolerance(1e-12));

    const double at_rest[2] = {0.0, 0.0};
    BOOST_TEST(end_linear_speed(chain.get(), straight, at_rest, 2) == 0.0);
}

BOOST_AUTO_TEST_CASE(kinematics_chain_end_linear_speed_rejects_bad_arguments) {
    const auto chain = make_planar_2link_chain();
    const double q[3] = {0.0, 0.0, 0.0};
    const double q_dot[3] = {1.0, 0.0, 0.0};
    double out = 0.0;

    const auto rejects = [&](const viam_trajex_kinematics_chain_t* c, const double* qq, const double* qd, std::size_t n, double* o) {
        const char* raw = nullptr;
        const int status = viam_trajex_kinematics_chain_end_linear_speed(c, qq, qd, n, o, &raw);
        const error_string owned_error{raw};
        return status == -1 && owned_error;
    };
    BOOST_TEST(rejects(chain.get(), q, q_dot, 3, &out));
    BOOST_TEST(rejects(nullptr, q, q_dot, 2, &out));
    BOOST_TEST(rejects(chain.get(), nullptr, q_dot, 2, &out));
    BOOST_TEST(rejects(chain.get(), q, nullptr, 2, &out));
    BOOST_TEST(rejects(chain.get(), q, q_dot, 2, nullptr));
}

// ============================================================================
// TCP limits through the C ABI
// ============================================================================

BOOST_AUTO_TEST_CASE(totg_generate_respects_a_tcp_cap) {
    const auto chain = make_planar_2link_chain();
    const auto inputs = make_map();
    populate_tcp_bound_inputs(inputs.get());
    insert_sampling_rate(inputs.get());
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(inputs.get(), viam_trajex_totg_key_tcp_max_linear_speed, k_tcp_cap) == 0);

    const auto outputs = make_map();
    const auto result = run_totg(inputs.get(), outputs.get(), chain.get());
    BOOST_TEST_REQUIRE(result.status == 0);

    const double peak = peak_tcp_speed(chain.get(), outputs.get());
    BOOST_TEST(peak <= k_tcp_cap * (1.0 + 1e-3));
    BOOST_TEST(peak > k_tcp_cap * 0.99);  // and the cap was reached
}

BOOST_AUTO_TEST_CASE(totg_generate_rejects_a_tcp_cap_without_a_chain) {
    const auto inputs = make_map();
    populate_tcp_bound_inputs(inputs.get());
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(inputs.get(), viam_trajex_totg_key_tcp_max_linear_speed, k_tcp_cap) == 0);

    const auto outputs = make_map();
    const auto result = run_totg(inputs.get(), outputs.get());
    BOOST_TEST(result.status == -1);
    BOOST_TEST_REQUIRE(result.error);
    BOOST_TEST(std::string(result.error.get()).find("kinematic chain") != std::string::npos);
}

// The chain is checked against the DOF whether or not a cap is set, so the call that hands over
// the wrong chain is the one that hears about it.
BOOST_AUTO_TEST_CASE(totg_generate_rejects_a_chain_with_the_wrong_dof) {
    const chain_builder_owner builder{viam_trajex_kinematics_chain_builder_create()};
    BOOST_TEST_REQUIRE(builder);
    const double origin[3] = {0.0, 0.0, 0.0};
    BOOST_TEST_REQUIRE(viam_trajex_kinematics_chain_builder_extend_rotational(builder.get(), origin, k_identity_rotation, k_z_axis) == 0);
    const chain_owner one_joint{viam_trajex_kinematics_chain_builder_build(builder.get(), nullptr)};
    BOOST_TEST_REQUIRE(one_joint);

    const auto inputs = make_map();
    populate_tcp_bound_inputs(inputs.get());
    const auto outputs = make_map();
    const auto result = run_totg(inputs.get(), outputs.get(), one_joint.get());
    BOOST_TEST(result.status == -1);
    BOOST_TEST_REQUIRE(result.error);
    BOOST_TEST(std::string(result.error.get()).find("degrees of freedom") != std::string::npos);
}

// Having kinematics is a property of the caller and wanting a cap a property of the call, so a
// chain without a cap is legal and changes nothing.
BOOST_AUTO_TEST_CASE(totg_generate_with_a_chain_and_no_cap_is_uncapped) {
    const auto chain = make_planar_2link_chain();
    const auto inputs = make_map();
    populate_tcp_bound_inputs(inputs.get());
    insert_sampling_rate(inputs.get());

    const auto with_chain = make_map();
    BOOST_TEST_REQUIRE(run_totg(inputs.get(), with_chain.get(), chain.get()).status == 0);
    const auto without_chain = make_map();
    BOOST_TEST_REQUIRE(run_totg(inputs.get(), without_chain.get()).status == 0);

    const auto a = view_required(with_chain.get(), viam_trajex_totg_key_configurations_rads);
    const auto b = view_required(without_chain.get(), viam_trajex_totg_key_configurations_rads);
    BOOST_TEST_REQUIRE(a.dims[0] == b.dims[0]);
    const auto* ac = static_cast<const double*>(a.data);
    const auto* bc = static_cast<const double*>(b.data);
    BOOST_TEST(std::equal(ac, ac + (a.dims[0] * 2), bc));
}

// The session copies what it needs from the chain, so the chain is destroyed as soon as the
// session exists, and the cap still holds.
BOOST_AUTO_TEST_CASE(streaming_session_with_kinematics_respects_a_tcp_cap) {
    const auto options = make_map();
    populate_tcp_bound_limits(options.get());
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(options.get(), viam_trajex_totg_key_trajectory_sampling_freq_hz, 100.0) ==
                       0);
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(options.get(), viam_trajex_totg_key_tcp_max_linear_speed, k_tcp_cap) == 0);

    session_owner session;
    {
        const auto chain = make_planar_2link_chain();
        const char* raw = nullptr;
        session.reset(viam_trajex_totg_streaming_session_create(chain.get(), options.get(), &raw));
        const error_string owned_error{raw};
        BOOST_TEST_REQUIRE(session);
    }

    const auto batch = make_waypoint_batch(tcp_bound_waypoints());
    const char* raw = nullptr;
    BOOST_TEST_REQUIRE(viam_trajex_totg_streaming_session_extend(session.get(), batch.get(), nullptr, nullptr, nullptr, &raw) == 0);
    const error_string extend_error{raw};

    double remaining = 0.0;
    viam_trajex_totg_streaming_session_remaining_total_duration_sec(session.get(), &remaining);
    const auto outputs = make_map();
    raw = nullptr;
    BOOST_TEST_REQUIRE(viam_trajex_totg_streaming_session_sample_at_least(session.get(), remaining, outputs.get(), &raw) == 0);
    const error_string sample_error{raw};

    const auto chain = make_planar_2link_chain();
    const double peak = peak_tcp_speed(chain.get(), outputs.get());
    BOOST_TEST(peak <= k_tcp_cap * (1.0 + 1e-3));
    BOOST_TEST(peak > k_tcp_cap * 0.99);
}

BOOST_AUTO_TEST_CASE(streaming_session_rejects_a_tcp_cap_without_kinematics) {
    const auto options = make_map();
    populate_tcp_bound_limits(options.get());
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(options.get(), viam_trajex_totg_key_trajectory_sampling_freq_hz, 100.0) ==
                       0);
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(options.get(), viam_trajex_totg_key_tcp_max_linear_speed, k_tcp_cap) == 0);

    const char* raw = nullptr;
    const session_owner session{viam_trajex_totg_streaming_session_create(nullptr, options.get(), &raw)};
    const error_string owned_error{raw};
    BOOST_TEST(!session);
    BOOST_TEST_REQUIRE(owned_error);
    BOOST_TEST(std::string(owned_error.get()).find("kinematic chain") != std::string::npos);
}

// ============================================================================
// Trajectory handle
// ============================================================================

namespace {

struct trajectory_deleter {
    void operator()(viam_trajex_totg_trajectory_t* p) const noexcept {
        viam_trajex_totg_trajectory_destroy(p);
    }
};
using trajectory_owner = std::unique_ptr<viam_trajex_totg_trajectory_t, trajectory_deleter>;

trajectory_owner make_trajectory(const viam_trajex_tensor_map_t* inputs) {
    const char* raw = nullptr;
    trajectory_owner trajectory{viam_trajex_totg_trajectory_create(nullptr, inputs, &raw)};
    const error_string owned_error{raw};
    BOOST_TEST_REQUIRE(static_cast<bool>(trajectory), (owned_error ? owned_error.get() : "no diagnostic"));
    return trajectory;
}

double duration_of(const viam_trajex_totg_trajectory_t* trajectory) {
    double duration = 0.0;
    viam_trajex_totg_trajectory_duration_sec(trajectory, &duration);
    return duration;
}

map_owner make_sampling_options(double frequency_hz, std::optional<double> target_duration_sec = std::nullopt) {
    auto options = make_map();
    BOOST_TEST_REQUIRE(
        viam_trajex_tensor_map_insert_scalar_f64(options.get(), viam_trajex_totg_key_trajectory_sampling_freq_hz, frequency_hz) == 0);
    if (target_duration_sec) {
        BOOST_TEST_REQUIRE(
            viam_trajex_tensor_map_insert_scalar_f64(options.get(), viam_trajex_totg_key_target_duration_sec, *target_duration_sec) == 0);
    }
    return options;
}

totg_result sample_trajectory(const viam_trajex_totg_trajectory_t* trajectory,
                              const viam_trajex_tensor_map_t* options,
                              viam_trajex_tensor_map_t* outputs) {
    const char* raw = nullptr;
    const int status = viam_trajex_totg_trajectory_sample(trajectory, options, outputs, &raw);
    return {status, error_string{raw}};
}

// A second, shorter 2-DOF motion, for tests that synchronize two trajectories.
void replace_with_short_waypoints(viam_trajex_tensor_map_t* inputs) {
    // clang-format off
    const std::vector<double> waypoints = {
        0.0, 0.0,
        0.5, 0.2,
    };
    // clang-format on
    const std::vector<std::size_t> waypoints_dims = {2, 2};
    BOOST_TEST_REQUIRE(
        viam_trajex_tensor_map_insert_f64(inputs, viam_trajex_totg_key_waypoints_rads, 2, waypoints_dims.data(), waypoints.data()) == 0);
}

std::vector<double> sample_times(const viam_trajex_tensor_map_t* outputs) {
    const auto times = view_required(outputs, viam_trajex_totg_key_sample_times_sec);
    const auto* t = static_cast<const double*>(times.data);
    return {t, t + times.dims[0]};
}

}  // namespace

BOOST_AUTO_TEST_CASE(trajectory_sample_matches_generate) {
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    const auto trajectory = make_trajectory(inputs.get());

    // Generated and sampled at the same rate, the two should match exactly.
    insert_sampling_rate(inputs.get(), 100.0);
    const auto generated = make_map();
    BOOST_TEST_REQUIRE(run_totg(inputs.get(), generated.get()).status == 0);

    const auto options = make_sampling_options(100.0);
    const auto sampled = make_map();
    BOOST_TEST_REQUIRE(sample_trajectory(trajectory.get(), options.get(), sampled.get()).status == 0);

    for (const char* key : {viam_trajex_totg_key_sample_times_sec,
                            viam_trajex_totg_key_configurations_rads,
                            viam_trajex_totg_key_velocities_rads_per_sec,
                            viam_trajex_totg_key_accelerations_rads_per_sec2}) {
        BOOST_TEST_CONTEXT(key) {
            const auto a = view_required(generated.get(), key);
            const auto b = view_required(sampled.get(), key);
            BOOST_TEST_REQUIRE(a.rank == b.rank);
            std::size_t count = 1;
            for (std::size_t d = 0; d < a.rank; ++d) {
                BOOST_TEST_REQUIRE(a.dims[d] == b.dims[d]);
                count *= a.dims[d];
            }
            const auto* x = static_cast<const double*>(a.data);
            const auto* y = static_cast<const double*>(b.data);
            for (std::size_t i = 0; i < count; ++i) {
                BOOST_TEST(x[i] == y[i]);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(trajectory_samples_one_period_apart_over_a_target_duration) {
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    const auto trajectory = make_trajectory(inputs.get());

    constexpr double k_frequency = 100.0;
    const double target = 1.5 * duration_of(trajectory.get());
    const auto options = make_sampling_options(k_frequency, target);
    const auto outputs = make_map();
    BOOST_TEST_REQUIRE(sample_trajectory(trajectory.get(), options.get(), outputs.get()).status == 0);

    const auto times = sample_times(outputs.get());
    const auto ticks = static_cast<std::size_t>(std::ceil(target * k_frequency));
    BOOST_TEST_REQUIRE(times.size() == ticks + 1);
    for (std::size_t k = 0; k < times.size(); ++k) {
        BOOST_TEST(std::abs(times[k] - (static_cast<double>(k) / k_frequency)) < 1e-9);
    }

    // The last sample lands on the last waypoint.
    const auto configurations = view_required(outputs.get(), viam_trajex_totg_key_configurations_rads);
    const auto* c = static_cast<const double*>(configurations.data);
    BOOST_TEST(c[(ticks * 2) + 0] == 2.0);
    BOOST_TEST(c[(ticks * 2) + 1] == 1.0);
}

BOOST_AUTO_TEST_CASE(trajectories_sampled_to_a_common_duration_finish_together) {
    const auto long_inputs = make_map();
    populate_simple_totg_inputs(long_inputs.get());
    const auto short_inputs = make_map();
    populate_simple_totg_inputs(short_inputs.get());
    replace_with_short_waypoints(short_inputs.get());

    const auto long_trajectory = make_trajectory(long_inputs.get());
    const auto short_trajectory = make_trajectory(short_inputs.get());
    const double long_duration = duration_of(long_trajectory.get());
    const double short_duration = duration_of(short_trajectory.get());
    BOOST_TEST_REQUIRE(short_duration < long_duration);

    const auto options = make_sampling_options(100.0, std::max(long_duration, short_duration));
    const auto long_outputs = make_map();
    const auto short_outputs = make_map();
    BOOST_TEST_REQUIRE(sample_trajectory(long_trajectory.get(), options.get(), long_outputs.get()).status == 0);
    BOOST_TEST_REQUIRE(sample_trajectory(short_trajectory.get(), options.get(), short_outputs.get()).status == 0);

    const auto long_times = sample_times(long_outputs.get());
    const auto short_times = sample_times(short_outputs.get());
    BOOST_TEST_REQUIRE(long_times.size() == short_times.size());
    BOOST_TEST(std::abs(long_times.back() - short_times.back()) < 1e-9);
}

BOOST_AUTO_TEST_CASE(generate_rejects_a_target_duration) {
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(inputs.get(), viam_trajex_totg_key_target_duration_sec, 10.0) == 0);

    const auto outputs = make_map();
    const auto result = run_totg(inputs.get(), outputs.get());
    BOOST_TEST(result.status == -1);
    BOOST_TEST_REQUIRE(result.error);
    BOOST_TEST(std::string(result.error.get()).find(viam_trajex_totg_key_target_duration_sec) != std::string::npos);
}

BOOST_AUTO_TEST_CASE(trajectory_create_rejects_sampling_inputs) {
    for (const char* key : {viam_trajex_totg_key_trajectory_sampling_freq_hz, viam_trajex_totg_key_target_duration_sec}) {
        BOOST_TEST_CONTEXT(key) {
            const auto inputs = make_map();
            populate_simple_totg_inputs(inputs.get());
            BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(inputs.get(), key, 1.0) == 0);

            const char* raw = nullptr;
            const trajectory_owner trajectory{viam_trajex_totg_trajectory_create(nullptr, inputs.get(), &raw)};
            const error_string owned_error{raw};
            BOOST_TEST(!trajectory);
            BOOST_TEST_REQUIRE(owned_error);
            BOOST_TEST(std::string(owned_error.get()).find("controls sampling") != std::string::npos);
        }
    }
}

BOOST_AUTO_TEST_CASE(generate_and_trajectory_sample_require_a_rate) {
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());

    const auto generated = make_map();
    const auto generate_result = run_totg(inputs.get(), generated.get());
    BOOST_TEST(generate_result.status == -1);
    BOOST_TEST_REQUIRE(generate_result.error);
    BOOST_TEST(std::string(generate_result.error.get()).find(viam_trajex_totg_key_trajectory_sampling_freq_hz) != std::string::npos);

    const auto trajectory = make_trajectory(inputs.get());
    const auto options = make_map();
    const auto sampled = make_map();
    const auto sample_result = sample_trajectory(trajectory.get(), options.get(), sampled.get());
    BOOST_TEST(sample_result.status == -1);
    BOOST_TEST_REQUIRE(sample_result.error);
    BOOST_TEST(std::string(sample_result.error.get()).find(viam_trajex_totg_key_trajectory_sampling_freq_hz) != std::string::npos);
}

BOOST_AUTO_TEST_CASE(trajectory_sample_rejects_a_target_shorter_than_the_trajectory) {
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    const auto trajectory = make_trajectory(inputs.get());

    const auto options = make_sampling_options(100.0, 0.5 * duration_of(trajectory.get()));
    const auto outputs = make_map();
    const auto result = sample_trajectory(trajectory.get(), options.get(), outputs.get());
    BOOST_TEST(result.status == -1);
    BOOST_TEST(static_cast<bool>(result.error));

    // A failed sample leaves the outputs as they were, empty here.
    view_fields v;
    BOOST_TEST(viam_trajex_tensor_map_view(outputs.get(), viam_trajex_totg_key_sample_times_sec, &v.dtype, &v.rank, &v.dims, &v.data) != 0);
}

BOOST_AUTO_TEST_CASE(trajectory_handle_rejects_null_arguments) {
    const char* raw = nullptr;
    const trajectory_owner trajectory{viam_trajex_totg_trajectory_create(nullptr, nullptr, &raw)};
    const error_string create_error{raw};
    BOOST_TEST(!trajectory);
    BOOST_TEST(static_cast<bool>(create_error));

    const auto options = make_sampling_options(100.0);
    const auto outputs = make_map();
    BOOST_TEST(sample_trajectory(nullptr, options.get(), outputs.get()).status == -1);

    viam_trajex_totg_trajectory_destroy(nullptr);
}

BOOST_AUTO_TEST_CASE(trajectory_with_kinematics_respects_a_tcp_cap_and_slows_under_it) {
    const auto chain = make_planar_2link_chain();
    const auto inputs = make_map();
    populate_tcp_bound_inputs(inputs.get());
    BOOST_TEST_REQUIRE(viam_trajex_tensor_map_insert_scalar_f64(inputs.get(), viam_trajex_totg_key_tcp_max_linear_speed, k_tcp_cap) == 0);

    const char* raw = nullptr;
    const trajectory_owner trajectory{viam_trajex_totg_trajectory_create(chain.get(), inputs.get(), &raw)};
    const error_string owned_error{raw};
    BOOST_TEST_REQUIRE(static_cast<bool>(trajectory));

    // At full speed the TCP rides the cap, as it does for viam_trajex_totg_generate.
    constexpr double k_frequency = 100.0;
    const auto full_speed = make_sampling_options(k_frequency);
    const auto full_outputs = make_map();
    BOOST_TEST_REQUIRE(sample_trajectory(trajectory.get(), full_speed.get(), full_outputs.get()).status == 0);
    const double full_peak = peak_tcp_speed(chain.get(), full_outputs.get());
    BOOST_TEST(full_peak <= k_tcp_cap * (1.0 + 1e-3));
    BOOST_TEST(full_peak > k_tcp_cap * 0.99);

    // Stretched, TCP speed scales with the traversal rate, so the peak should sit at the cap times
    // that rate.
    const double optimal = duration_of(trajectory.get());
    const double target = 2.0 * optimal;
    const double rate = (optimal * k_frequency) / std::ceil(target * k_frequency);
    const auto stretched = make_sampling_options(k_frequency, target);
    const auto stretched_outputs = make_map();
    BOOST_TEST_REQUIRE(sample_trajectory(trajectory.get(), stretched.get(), stretched_outputs.get()).status == 0);
    const double stretched_peak = peak_tcp_speed(chain.get(), stretched_outputs.get());
    BOOST_TEST(stretched_peak <= rate * k_tcp_cap * (1.0 + 1e-3));
    BOOST_TEST(stretched_peak > rate * k_tcp_cap * 0.99);
}

BOOST_AUTO_TEST_CASE(generate_samples_on_a_fixed_clock) {
    // Checked directly, rather than against the trajectory handle that generate is built on. The
    // handle is used here only to learn the trajectory's duration.
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    const auto trajectory = make_trajectory(inputs.get());

    constexpr double k_period = 1.0 / 100.0;
    insert_sampling_rate(inputs.get(), 1.0 / k_period);
    const auto outputs = make_map();
    BOOST_TEST_REQUIRE(run_totg(inputs.get(), outputs.get()).status == 0);

    const auto ticks = static_cast<std::size_t>(std::ceil(duration_of(trajectory.get()) / k_period));

    const auto times = sample_times(outputs.get());
    BOOST_TEST_REQUIRE(times.size() == ticks + 1);
    for (std::size_t k = 0; k < times.size(); ++k) {
        BOOST_TEST(std::abs(times[k] - (static_cast<double>(k) * k_period)) < 1e-12);
    }

    const auto configurations = view_required(outputs.get(), viam_trajex_totg_key_configurations_rads);
    const auto velocities = view_required(outputs.get(), viam_trajex_totg_key_velocities_rads_per_sec);
    const auto* q = static_cast<const double*>(configurations.data);
    const auto* v = static_cast<const double*>(velocities.data);
    BOOST_TEST(q[0] == 0.0);
    BOOST_TEST(q[1] == 0.0);
    BOOST_TEST(q[(ticks * 2) + 0] == 2.0);
    BOOST_TEST(q[(ticks * 2) + 1] == 1.0);

    // Played one per period, the positions are samples of a motion whose acceleration is within the
    // unit limit, so a central difference is within `k_period / 2` of the reported velocity. We
    // allow twice that.
    for (std::size_t k = 1; k < ticks; ++k) {
        for (std::size_t i = 0; i < 2; ++i) {
            const double central = (q[((k + 1) * 2) + i] - q[((k - 1) * 2) + i]) / (2.0 * k_period);
            BOOST_TEST(std::abs(central - v[(k * 2) + i]) <= k_period * 1.01);
        }
    }
}

BOOST_AUTO_TEST_CASE(trajectory_sample_rejects_null_options) {
    const auto inputs = make_map();
    populate_simple_totg_inputs(inputs.get());
    const auto trajectory = make_trajectory(inputs.get());

    const auto outputs = make_map();
    const auto result = sample_trajectory(trajectory.get(), nullptr, outputs.get());
    BOOST_TEST(result.status == -1);
    BOOST_TEST(static_cast<bool>(result.error));
}
