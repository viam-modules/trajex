///
/// @file
///
/// @brief trajex C ABI: stable, language-agnostic entry points for invoking trajex from non-C++ callers (cgo, FFI, etc.).
///
/// The contract documented here is the source of truth -- there is no separate IDL or schema artifact.
///
/// ## Naming
///
/// Shared infrastructure carries the prefix `viam_trajex_`. Algorithm entry points additionally carry the C++ namespace
/// segment of the algorithm they invoke, e.g. `viam_trajex_totg_*`.
///
/// ## Return values
///
/// All entry points return `int` status codes. The convention is `0` on success, `-1` on error (bad arguments,
/// allocation failure, or any caught exception), and `1` reserved for expected non-error non-success outcomes --
/// currently only `viam_trajex_tensor_map_view` uses `1` to signal a missing key. Per-function documentation lists
/// which codes each entry point produces.
///
/// ## Destruction
///
/// All `*_destroy` entry points accept NULL as a no-op, consistent with `free(NULL)`.
///
/// ## Error reporting
///
/// Entry points that construct something or run an algorithm produce a diagnostic via their `error_out` parameter. The
/// tensor-map operations and the kinematic chain builder's `extend_*` calls report failure as a coarse-grained `-1`
/// return without diagnostic; documented failure modes are listed per function.
///
/// ## Threading
///
/// The library carries no global mutable state. Calls into independent `viam_trajex_tensor_map_t` handles from
/// different threads need no external synchronization. Concurrent operations on the same handle are the caller's
/// responsibility, matching the model of `std::map`.
///

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <viam/trajex/capi/export.h>

// Portable spelling for the C99 `restrict` qualifier. In C99+ it is a keyword; in C++ it is not standard, and we
// deliberately decline the non-standard `__restrict` extension here -- the C++ expansion is empty, so C++ callers honor
// distinctness by documentation alone. The macro is wrapped in #pragma push_macro / pop_macro so an inclusion does not
// silently clobber any prior caller-side definition.
#pragma push_macro("VIAM_TRAJEX_RESTRICT")
#ifdef VIAM_TRAJEX_RESTRICT
#undef VIAM_TRAJEX_RESTRICT
#endif
#ifdef __cplusplus
#define VIAM_TRAJEX_RESTRICT
#else
#define VIAM_TRAJEX_RESTRICT restrict
#endif

#ifdef __cplusplus
extern "C" {
#endif

///
/// @defgroup viam_trajex_dtype Tensor element data type
/// @{
///

///
/// Element data type carried in a tensor.
///
/// Append-only; existing integer values are stable across future additions.
///
typedef enum {                  // NOLINT(performance-enum-size)
    VIAM_TRAJEX_DTYPE_F64 = 1,  ///< IEEE 754 double-precision binary floating point
    VIAM_TRAJEX_DTYPE_I64 = 2,  ///< Signed 64-bit two's-complement integer
} viam_trajex_dtype_t;

/// @}

///
/// @defgroup viam_trajex_tensor_map Named tensor map
///
/// Opaque handle to a key -> tensor map. Used to pass heterogeneous inputs into the algorithm entry points and to
/// receive their outputs.
///
/// @{
///

///
/// Opaque tensor map handle. Construct via `viam_trajex_tensor_map_create`; release via
/// `viam_trajex_tensor_map_destroy`.
///
typedef struct viam_trajex_tensor_map viam_trajex_tensor_map_t;

///
/// Construct an empty tensor map.
///
/// The caller owns the returned handle and must release it via `viam_trajex_tensor_map_destroy`.
///
/// @return Newly-allocated tensor map handle, or NULL on allocation failure.
///
VIAM_TRAJEX_CAPI_API viam_trajex_tensor_map_t* viam_trajex_tensor_map_create(void);

///
/// Destroy a tensor map and release all owned tensor storage.
///
/// @param tensor_map Map to destroy. NULL is a no-op.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_tensor_map_destroy(viam_trajex_tensor_map_t* tensor_map);

///
/// Insert a tensor into the map, copying the caller's buffer.
///
/// If `key` is already present, the existing entry is replaced transactionally: the new entry is fully allocated and
/// populated before the prior entry is freed, so a mid-call allocation failure leaves the prior entry intact.
///
/// @param tensor_map Map handle. Must not be NULL.
///
/// @param key Insertion key. Must be a NUL-terminated string, not NULL.
///
/// @param dtype Element type of the tensor.
///
/// @param rank Number of dimensions. Must be 1 or 2.
///
/// @param dims Array of `rank` size_t values describing the shape. All values must be >= 1. Must not be NULL.
///
/// @param data Pointer to the raw tensor data of `sizeof(dtype) * prod(dims)` bytes. Must not be NULL.
///
/// @return 0 on success. -1 on bad arguments or allocation failure (no
///         diagnostic).
///
VIAM_TRAJEX_CAPI_API int viam_trajex_tensor_map_insert(
    viam_trajex_tensor_map_t* tensor_map, const char* key, viam_trajex_dtype_t dtype, size_t rank, const size_t* dims, const void* data);

///
/// Insert a double-precision floating-point tensor.
///
/// Convenience wrapper around `viam_trajex_tensor_map_insert` with `dtype` fixed at `VIAM_TRAJEX_DTYPE_F64` and a typed
/// data pointer in place of `const void*`. Semantics (transactional replace, error reporting) are identical to the
/// generic form.
///
/// @param tensor_map Map handle. Must not be NULL.
///
/// @param key Insertion key. Must be a NUL-terminated string, not NULL.
///
/// @param rank Number of dimensions. Must be 1 or 2.
///
/// @param dims Array of `rank` size_t values describing the shape. All values must be >= 1. Must not be NULL.
///
/// @param data Pointer to `prod(dims)` double values. Must not be NULL.
///
/// @return 0 on success. -1 on bad arguments or allocation failure (no diagnostic).
///
VIAM_TRAJEX_CAPI_API int viam_trajex_tensor_map_insert_f64(
    viam_trajex_tensor_map_t* tensor_map, const char* key, size_t rank, const size_t* dims, const double* data);

///
/// Insert a signed 64-bit integer tensor.
///
/// Convenience wrapper around `viam_trajex_tensor_map_insert` with `dtype` fixed at `VIAM_TRAJEX_DTYPE_I64` and a typed
/// data pointer in place of `const void*`. Semantics (transactional replace, error reporting) are identical to the
/// generic form.
///
/// @param tensor_map Map handle. Must not be NULL.
///
/// @param key Insertion key. Must be a NUL-terminated string, not NULL.
///
/// @param rank Number of dimensions. Must be 1 or 2.
///
/// @param dims Array of `rank` size_t values describing the shape. All values must be >= 1. Must not be NULL.
///
/// @param data Pointer to `prod(dims)` int64_t values. Must not be NULL.
///
/// @return 0 on success. -1 on bad arguments or allocation failure (no
///         diagnostic).
///
VIAM_TRAJEX_CAPI_API int viam_trajex_tensor_map_insert_i64(
    viam_trajex_tensor_map_t* tensor_map, const char* key, size_t rank, const size_t* dims, const int64_t* data);

///
/// Insert a double-precision floating-point scalar (shape `[1]`).
///
/// Convenience wrapper around `viam_trajex_tensor_map_insert_f64` that stores `value` as a rank-1 shape-`[1]` tensor --
/// the schema convention for scalar inputs. Semantics (transactional replace, error reporting) are identical to the
/// underlying form.
///
/// @param tensor_map Map handle. Must not be NULL.
///
/// @param key Insertion key. Must be a NUL-terminated string, not NULL.
///
/// @param value Scalar value to store.
///
/// @return 0 on success. -1 on bad arguments or allocation failure (no diagnostic).
///
VIAM_TRAJEX_CAPI_API int viam_trajex_tensor_map_insert_scalar_f64(viam_trajex_tensor_map_t* tensor_map, const char* key, double value);

///
/// Insert a signed 64-bit integer scalar (shape `[1]`).
///
/// Convenience wrapper around `viam_trajex_tensor_map_insert_i64` that stores `value` as a rank-1 shape-`[1]` tensor --
/// the schema convention for scalar inputs. Semantics (transactional replace, error reporting) are identical to the
/// underlying form.
///
/// @param tensor_map Map handle. Must not be NULL.
///
/// @param key Insertion key. Must be a NUL-terminated string, not NULL.
///
/// @param value Scalar value to store.
///
/// @return 0 on success. -1 on bad arguments or allocation failure (no diagnostic).
///
VIAM_TRAJEX_CAPI_API int viam_trajex_tensor_map_insert_scalar_i64(viam_trajex_tensor_map_t* tensor_map, const char* key, int64_t value);

///
/// View a tensor by key, returning pointers into the map's owned storage.
///
/// No copy is performed: `*dims_out` points at the map's internal shape buffer and `*data_out` points at the map's
/// internal data buffer. Both pointers remain valid until the map is destroyed or the corresponding key is replaced
/// (via another insert). Callers must not write through the returned pointers; the storage is conceptually read-only
/// from outside the map.
///
/// To retain the data past the map's lifetime, copy it out: the caller knows the byte count from `*rank_out`,
/// `*dims_out`, and `*dtype_out`.
///
/// @param tensor_map Map handle. Must not be NULL.
///
/// @param key Tensor key. Must be a NUL-terminated string, not NULL.
///
/// @param dtype_out Receives the element type on success. Must not be NULL.
///
/// @param rank_out Receives the rank on success (always 1 or 2). Must not be NULL.
///
/// @param dims_out Receives a pointer to the shape array (size `*rank_out`). Must not be NULL.
///
/// @param data_out Receives a pointer to the raw data buffer. Must not be NULL.
///
/// @return 0 on success. 1 if no tensor with the given key is present.  -1 on internal error or bad arguments.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_tensor_map_view(const viam_trajex_tensor_map_t* tensor_map,
                                                     const char* key,
                                                     viam_trajex_dtype_t* dtype_out,
                                                     size_t* rank_out,
                                                     const size_t** dims_out,
                                                     const void** data_out);

/// @}

///
/// @defgroup viam_trajex_string Strings
/// @{
///

///
/// Release a heap-allocated string returned by the trajex C ABI.
///
/// @param string String to release. NULL is a no-op.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_string_destroy(const char* string);

/// @}

///
/// @defgroup viam_trajex_kinematics_chain Kinematic chain
///
/// A serial kinematic chain, for limits stated in task space such as a TCP speed cap.
///
/// A chain is assembled one joint at a time through a builder, from the base to the end effector, and the `extend_*`
/// call used for each joint says how it moves. Every joint has an origin, the rigid transform from the previous frame:
/// a translation `xyz` and a quaternion `wxyz` in w, x, y, z order (Hamilton convention), applied before the joint's
/// motion. A rotating joint turns about its `axis` by an angle in radians; a translating joint slides along its `axis`
/// by a displacement in the length unit of the translations. Neither quaternions nor axes need be unit length.
///
/// Units are the caller's: whatever length unit the translations use, a TCP speed cap is in that unit per second. The
/// capped point is the origin of the chain's last frame, so a chain should end at the point the caller wants limited,
/// with a fixed joint if need be.
///
/// Entry points that take a chain read it during the call and do not retain it, so the caller may destroy it as soon
/// as they return.
///
/// @{
///

///
/// Opaque kinematic chain builder handle. Construct via `viam_trajex_kinematics_chain_builder_create`; release via
/// `viam_trajex_kinematics_chain_builder_destroy`.
///
typedef struct viam_trajex_kinematics_chain_builder viam_trajex_kinematics_chain_builder_t;

///
/// Opaque kinematic chain handle. Construct via `viam_trajex_kinematics_chain_builder_build`; release via
/// `viam_trajex_kinematics_chain_destroy`.
///
typedef struct viam_trajex_kinematics_chain viam_trajex_kinematics_chain_t;

///
/// Construct an empty builder.
///
/// @return Newly-allocated builder handle, or NULL on allocation failure.
///
VIAM_TRAJEX_CAPI_API viam_trajex_kinematics_chain_builder_t* viam_trajex_kinematics_chain_builder_create(void);

///
/// Destroy a builder, whether or not it has been built.
///
/// @param builder Builder to destroy. NULL is a no-op.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_kinematics_chain_builder_destroy(viam_trajex_kinematics_chain_builder_t* builder);

///
/// Append a fixed joint.
///
/// @param builder Builder handle. Must not be NULL.
///
/// @param xyz Translation of the joint's origin. Must not be NULL.
///
/// @param wxyz Rotation of the joint's origin. Must not be NULL.
///
/// @return 0 on success. -1 on a NULL argument, a builder that has already been built, or allocation failure (no
///         diagnostic). Invalid values are reported by `viam_trajex_kinematics_chain_builder_build`, which knows the
///         joint's index.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_kinematics_chain_builder_extend_fixed(viam_trajex_kinematics_chain_builder_t* builder,
                                                                           const double xyz[3],
                                                                           const double wxyz[4]);

///
/// Append a revolute or continuous joint.
///
/// @param builder Builder handle. Must not be NULL.
///
/// @param xyz Translation of the joint's origin. Must not be NULL.
///
/// @param wxyz Rotation of the joint's origin. Must not be NULL.
///
/// @param axis Axis of rotation in the joint's frame. Must not be NULL.
///
/// @return As for `viam_trajex_kinematics_chain_builder_extend_fixed`.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_kinematics_chain_builder_extend_rotational(viam_trajex_kinematics_chain_builder_t* builder,
                                                                                const double xyz[3],
                                                                                const double wxyz[4],
                                                                                const double axis[3]);

///
/// Append a prismatic joint.
///
/// @param builder Builder handle. Must not be NULL.
///
/// @param xyz Translation of the joint's origin. Must not be NULL.
///
/// @param wxyz Rotation of the joint's origin. Must not be NULL.
///
/// @param axis Axis of translation in the joint's frame. Must not be NULL.
///
/// @return As for `viam_trajex_kinematics_chain_builder_extend_fixed`.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_kinematics_chain_builder_extend_translational(viam_trajex_kinematics_chain_builder_t* builder,
                                                                                   const double xyz[3],
                                                                                   const double wxyz[4],
                                                                                   const double axis[3]);

///
/// Validate the appended joints and build the chain.
///
/// Building consumes the builder whether or not it succeeds. Afterwards the only valid call on it is
/// `viam_trajex_kinematics_chain_builder_destroy`: `extend_*` calls return -1, and a second build returns NULL.
///
/// @param builder Builder handle. Must not be NULL.
///
/// @param error_out On NULL return, receives a newly-allocated NUL-terminated diagnostic string the caller releases via
///                  `viam_trajex_string_destroy`. On success, `*error_out` is set to NULL. May be NULL if the caller
///                  does not need a diagnostic.
///
/// @return Newly-allocated chain handle, or NULL if the builder is NULL or already built, if no joints were appended, if
///         a joint has a non-finite translation, a zero or non-finite quaternion, or a zero or non-finite axis, or on
///         allocation failure.
///
VIAM_TRAJEX_CAPI_API viam_trajex_kinematics_chain_t* viam_trajex_kinematics_chain_builder_build(
    viam_trajex_kinematics_chain_builder_t* builder, const char** error_out);

///
/// Destroy a chain.
///
/// @param chain Chain to destroy. NULL is a no-op.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_kinematics_chain_destroy(viam_trajex_kinematics_chain_t* chain);

///
/// Compute the position of the chain's last frame at joint positions q.
///
/// Trajex does not need this itself. It exists so that a caller can compare the chain it built against its own forward
/// kinematics, which is the way to check that origins, axes, orientations and units went in as intended.
///
/// @param chain Chain handle. Must not be NULL.
///
/// @param q One element per rotating or translating joint, in chain order. May be NULL only if `n_q` is zero.
///
/// @param n_q Number of elements in `q`. Must equal the chain's number of rotating and translating joints.
///
/// @param out Receives the position, in the length unit of the chain's translations. Must not be NULL.
///
/// @param error_out On `-1` return, receives a newly-allocated diagnostic string the caller releases via
///                  `viam_trajex_string_destroy`. On success, `*error_out` is set to NULL. May be NULL.
///
/// @return 0 on success, -1 on a NULL argument, a wrong `n_q`, or a caught exception.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_kinematics_chain_end_position(
    const viam_trajex_kinematics_chain_t* chain, const double* q, size_t n_q, double out[3], const char** error_out);

///
/// Compute the linear speed of the chain's last frame at joint positions q and joint velocities q_dot.
///
/// This is the speed a TCP limit caps. Trajex does not need this itself. It exists so that a caller can measure or
/// plot that speed, for instance at the samples of a TCP-limited trajectory.
///
/// @param chain Chain handle. Must not be NULL.
///
/// @param q One element per rotating or translating joint, in chain order. May be NULL only if `n_q` is zero.
///
/// @param q_dot The velocity of each joint in `q`, in the same order. May be NULL only if `n_q` is zero.
///
/// @param n_q Number of elements in each of `q` and `q_dot`. Must equal the chain's number of rotating and translating
///            joints.
///
/// @param out Receives the speed, in the length unit of the chain's translations per unit of time of `q_dot`. Must not
///            be NULL.
///
/// @param error_out On `-1` return, receives a newly-allocated diagnostic string the caller releases via
///                  `viam_trajex_string_destroy`. On success, `*error_out` is set to NULL. May be NULL.
///
/// @return 0 on success, -1 on a NULL argument, a wrong `n_q`, or a caught exception.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_kinematics_chain_end_linear_speed(
    const viam_trajex_kinematics_chain_t* chain, const double* q, const double* q_dot, size_t n_q, double* out, const char** error_out);

/// @}

///
/// @defgroup viam_trajex_totg TOTG: time-optimal trajectory generation
///
/// Stateless one-shot trajectory generation following the Kunz & Stilman TOTG algorithm.
///
/// @{
///

///
/// @name Schema key constants
///
/// String constants for the input and output keys honored by `viam_trajex_totg_generate`. Callers can reference these
/// in place of hard-coded string literals. The string values are part of the stable ABI. They match the keys of the
/// trajex `service::mlmodel::infer` schema, except for `viam_trajex_totg_key_tcp_max_linear_speed`, which the service
/// does not accept because it has no way to receive a kinematic chain.
///
/// @{
///

VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_acceleration_limits_rads_per_sec2[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_accelerations_rads_per_sec2[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_configurations_rads[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_path_colinearization_ratio[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_path_tolerance_delta_rads[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_sample_times_sec[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_target_duration_sec[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_tcp_max_linear_speed[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_trajectory_sampling_freq_hz[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_velocities_rads_per_sec[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_velocity_limits_rads_per_sec[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_waypoint_deduplication_tolerance_rads[];
VIAM_TRAJEX_CAPI_API extern const char viam_trajex_totg_key_waypoints_rads[];

/// @}

///
/// Generate a time-optimal trajectory from a waypoint sequence using the Kunz & Stilman TOTG algorithm.
///
/// Equivalent to `viam_trajex_totg_trajectory_create` followed by `viam_trajex_totg_trajectory_sample` at
/// `trajectory_sampling_freq_hz` over the trajectory's own duration, without keeping the trajectory. See
/// `viam_trajex_totg_trajectory_sample` for how samples are placed and labelled.
///
/// On success, any prior contents of `outputs` are replaced by the generated output tensors. On failure, `outputs` is
/// left unchanged.
///
/// `inputs` and `outputs` must refer to distinct map handles. The `restrict` qualifier on each parameter (active in C
/// only; expanded to nothing in C++) makes this a type-level contract in C; C++ callers honor it by documentation
/// alone.
///
/// ## Required inputs
///
/// Entry point returns nonzero with diagnostic if absent.
///
/// | Key | Dtype | Shape | Meaning |
/// |-----|-------|-------|---------|
/// | `waypoints_rads` | F64 | `[n_waypoints, n_dof]` | Joint configurations to follow, in radians |
/// | `velocity_limits_rads_per_sec` | F64 | `[n_dof]` | Per-joint maximum velocity; defines DOF |
/// | `acceleration_limits_rads_per_sec2` | F64 | `[n_dof]` | Per-joint maximum acceleration |
/// | `path_tolerance_delta_rads` | F64 | `[1]` | Path-blending tolerance |
///
/// ## Optional inputs
///
/// Default applied if absent; supplied value used verbatim otherwise (no sentinel encoding).
///
/// | Key | Dtype | Shape | Default | Meaning |
/// |-----|-------|-------|---------|---------|
/// | `path_colinearization_ratio` | F64 | `[1]` | `0.0` (off) | Colinearization aggressiveness |
/// | `waypoint_deduplication_tolerance_rads` | F64 | `[1]` | `1e-5` | Waypoints closer than this are merged |
/// | `trajectory_sampling_freq_hz` | F64 | `[1]` | `100.0` | Output sample rate in Hz |
/// | `tcp_max_linear_speed` | F64 | `[1]` | none | Cap on the TCP's speed; requires `chain` |
///
/// `target_duration_sec` is rejected. Choosing one needs the trajectory's own duration, which only the trajectory
/// handle API reveals.
///
/// ## Outputs
///
/// Always present on success.
///
/// | Key | Dtype | Shape | Meaning |
/// |-----|-------|-------|---------|
/// | `sample_times_sec` | F64 | `[n_samples]` | Sample timestamps from `t=0`, one sampling period apart, seconds |
/// | `configurations_rads` | F64 | `[n_samples, n_dof]` | Joint positions at each sample |
/// | `velocities_rads_per_sec` | F64 | `[n_samples, n_dof]` | Joint velocities at each sample |
/// | `accelerations_rads_per_sec2` | F64 | `[n_samples, n_dof]` | Joint accelerations at each sample |
///
/// ## Cross-input rules
///
/// - DOF is derived from `velocity_limits_rads_per_sec.size()`.
/// - `acceleration_limits_rads_per_sec2.size()` must equal DOF.
/// - `waypoints_rads.shape[1]` must equal DOF.
/// - If `chain` is given, its number of rotating and translating joints must equal DOF, whether or not a cap is set.
/// - `tcp_max_linear_speed` is an error without `chain`. A chain without it is legal: having kinematics is a property
///   of the caller, while wanting a cap is a property of the call.
///
/// @param chain Kinematics of the arm and whatever it carries, or NULL if the caller has none. Read during the call and
///              not retained.
///
/// @param inputs Input tensor map carrying the required and optional keys documented above. Must not be NULL.
///
/// @param outputs Caller-allocated output tensor map (via `viam_trajex_tensor_map_create`). On success its contents are
///                replaced by the generated output tensors; on failure its contents are unchanged. Must not be NULL and
///                must be distinct from `inputs`.
///
/// @param error_out On `-1` return, receives a newly-allocated NUL-terminated diagnostic string the caller releases via
///                  `viam_trajex_string_destroy`. On success, `*error_out` is set to NULL. May be NULL if the caller
///                  does not need a diagnostic.
///
/// @return 0 on success, -1 on failure.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_totg_generate(const viam_trajex_kinematics_chain_t* chain,
                                                   const viam_trajex_tensor_map_t* VIAM_TRAJEX_RESTRICT inputs,
                                                   viam_trajex_tensor_map_t* VIAM_TRAJEX_RESTRICT outputs,
                                                   const char** error_out);

/// @}

///
/// @defgroup viam_trajex_totg_trajectory TOTG: trajectory handle
///
/// Trajectory generation with sampling as a separate step. A trajectory is computed once by
/// `viam_trajex_totg_trajectory_create`, its time-optimal duration can be read with
/// `viam_trajex_totg_trajectory_duration_sec`, and it can then be sampled any number of times by
/// `viam_trajex_totg_trajectory_sample`, at any rate and over any duration no shorter than its own.
///
/// Knowing the duration before sampling is what lets trajectories planned independently be made to
/// finish together. Sampling each with the same `target_duration_sec` and sample rate gives each the
/// same number of samples, so they finish on the same tick.
///
/// @{
///

///
/// Opaque trajectory handle. Construct via `viam_trajex_totg_trajectory_create`; release via
/// `viam_trajex_totg_trajectory_destroy`.
///
typedef struct viam_trajex_totg_trajectory viam_trajex_totg_trajectory_t;

///
/// Compute a time-optimal trajectory without sampling it.
///
/// Takes the inputs of `viam_trajex_totg_generate` other than the ones that control sampling, with
/// the same defaults and cross-input rules. Sampling is chosen per call to
/// `viam_trajex_totg_trajectory_sample`, so `trajectory_sampling_freq_hz` and `target_duration_sec`
/// are rejected here rather than silently ignored.
///
/// ## Required inputs
///
/// | Key | Dtype | Shape | Meaning |
/// |-----|-------|-------|---------|
/// | `waypoints_rads` | F64 | `[n_waypoints, n_dof]` | Joint configurations to follow, in radians |
/// | `velocity_limits_rads_per_sec` | F64 | `[n_dof]` | Per-joint maximum velocity |
/// | `acceleration_limits_rads_per_sec2` | F64 | `[n_dof]` | Per-joint maximum acceleration |
/// | `path_tolerance_delta_rads` | F64 | `[1]` | Path-blending tolerance |
///
/// ## Optional inputs
///
/// | Key | Dtype | Shape | Default | Meaning |
/// |-----|-------|-------|---------|---------|
/// | `path_colinearization_ratio` | F64 | `[1]` | `0.0` (off) | Colinearization aggressiveness |
/// | `waypoint_deduplication_tolerance_rads` | F64 | `[1]` | `1e-5` | Waypoints closer than this are merged |
/// | `tcp_max_linear_speed` | F64 | `[1]` | none | Cap on the TCP's speed; requires `chain` |
///
/// @param chain Kinematics of the arm and whatever it carries, or NULL if the caller has none. Read
///              during the call and not retained.
///
/// @param inputs Tensor map carrying the keys above. Must not be NULL. Read during the call and not
///               retained.
///
/// @param error_out On NULL return, receives a newly-allocated NUL-terminated diagnostic string the
///                  caller releases via `viam_trajex_string_destroy`. May be NULL if the caller does
///                  not need a diagnostic.
///
/// @return Newly-allocated trajectory handle, or NULL on bad arguments, allocation failure, or a
///         caught exception during generation.
///
VIAM_TRAJEX_CAPI_API viam_trajex_totg_trajectory_t* viam_trajex_totg_trajectory_create(const viam_trajex_kinematics_chain_t* chain,
                                                                                       const viam_trajex_tensor_map_t* inputs,
                                                                                       const char** error_out);

///
/// Destroy a trajectory and release all owned resources.
///
/// @param trajectory Trajectory to destroy. NULL is a no-op.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_trajectory_destroy(viam_trajex_totg_trajectory_t* trajectory);

///
/// Read a trajectory's time-optimal duration.
///
/// @param trajectory Trajectory to query. Must not be NULL.
///
/// @param out Receives the duration in seconds. Must not be NULL.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_trajectory_duration_sec(const viam_trajex_totg_trajectory_t* trajectory, double* out);

///
/// Sample a trajectory once per period of a fixed clock, over a chosen duration.
///
/// The duration is rounded up to a whole number of periods, `n = ceil(target_duration_sec *
/// trajectory_sampling_freq_hz)`, and the trajectory is traversed uniformly at the speed that makes
/// it last exactly `n` periods. The `n + 1` samples are one period apart, the first at time zero on
/// the first waypoint and the last at `n` periods on the last waypoint. Velocities and accelerations
/// are those of the traversal as sampled, so they agree with the configurations played one per
/// period. A uniform slowdown keeps every joint velocity, joint acceleration and TCP speed limit the
/// trajectory satisfies.
///
/// The traversal is never faster than the trajectory's time-optimal duration allows. With the
/// default target, it is the trajectory at full speed, stretched by less than one period to fit the
/// clock.
///
/// On success, any prior contents of `outputs` are replaced. On failure, `outputs` is left unchanged.
///
/// ## Optional inputs
///
/// The sample rate defaults to the same value as for `viam_trajex_totg_generate`, so a trajectory sampled with no
/// options matches what `viam_trajex_totg_generate` would have produced from the same inputs.
///
/// | Key | Dtype | Shape | Default | Meaning |
/// |-----|-------|-------|---------|---------|
/// | `trajectory_sampling_freq_hz` | F64 | `[1]` | `100.0` | Sample rate in Hz |
/// | `target_duration_sec` | F64 | `[1]` | the trajectory's | Duration to traverse in; not shorter than the trajectory's |
///
/// ## Outputs
///
/// The same four keys `viam_trajex_totg_generate` produces.
///
/// @param trajectory Trajectory to sample. Must not be NULL.
///
/// @param options Tensor map carrying the keys above. Must not be NULL and must be distinct from
///                `outputs`.
///
/// @param outputs Caller-allocated output tensor map. On success its contents are replaced by the
///                samples; on failure they are unchanged. Must not be NULL.
///
/// @param error_out On `-1` return, receives a newly-allocated NUL-terminated diagnostic string the
///                  caller releases via `viam_trajex_string_destroy`. On success, `*error_out` is
///                  set to NULL. May be NULL if the caller does not need a diagnostic.
///
/// @return 0 on success, -1 on failure.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_totg_trajectory_sample(const viam_trajex_totg_trajectory_t* trajectory,
                                                            const viam_trajex_tensor_map_t* VIAM_TRAJEX_RESTRICT options,
                                                            viam_trajex_tensor_map_t* VIAM_TRAJEX_RESTRICT outputs,
                                                            const char** error_out);

/// @}

///
/// @defgroup viam_trajex_totg_streaming TOTG: streaming session
///
/// Stateful, incremental trajectory generation. Waypoint batches arrive over time via
/// `extend`; samples are pulled via `sample_next` / `sample_at_least`. The session
/// internally manages pivots (smooth re-plan onto a new trajectory when admissible) and
/// rebases (start a fresh chain when the prior active drains while batches are queued).
///
/// All entry points operate on an opaque session handle constructed by
/// `viam_trajex_totg_streaming_session_create` and released by
/// `viam_trajex_totg_streaming_session_destroy`. The library carries no global state;
/// independent sessions on different threads need no synchronization, but concurrent
/// operations on the same session are the caller's responsibility.
///
/// Streaming reuses the schema keys from `viam_trajex_totg_generate` for waypoint and
/// sample-output tensors. The only streaming-specific addition is a tighter contract
/// on the sample rate (required at session construction rather than optional).
///
/// @{
///

///
/// Opaque streaming session handle. Construct via
/// `viam_trajex_totg_streaming_session_create`; release via
/// `viam_trajex_totg_streaming_session_destroy`.
///
typedef struct viam_trajex_totg_streaming_session viam_trajex_totg_streaming_session_t;

///
/// Construct a streaming session from a tensor map carrying the session's fixed
/// configuration. Inputs map is consumed read-only and may be freed by the caller as
/// soon as this entry point returns.
///
/// ## Required inputs
///
/// | Key | Dtype | Shape | Meaning |
/// |-----|-------|-------|---------|
/// | `velocity_limits_rads_per_sec` | F64 | `[n_dof]` | Per-joint maximum velocity; defines DOF |
/// | `acceleration_limits_rads_per_sec2` | F64 | `[n_dof]` | Per-joint maximum acceleration |
/// | `path_tolerance_delta_rads` | F64 | `[1]` | Path-blending tolerance |
/// | `trajectory_sampling_freq_hz` | F64 | `[1]` | Sample rate in Hz (required for streaming) |
///
/// ## Optional inputs
///
/// | Key | Dtype | Shape | Default | Meaning |
/// |-----|-------|-------|---------|---------|
/// | `path_colinearization_ratio` | F64 | `[1]` | `0.0` (off) | Colinearization aggressiveness |
/// | `tcp_max_linear_speed` | F64 | `[1]` | none | Cap on the TCP's speed; requires `chain` |
///
/// As for `viam_trajex_totg_generate`, the chain is a parameter rather than an entry in `options`,
/// because a chain reached by string key could be misspelled into silence, and a session that
/// quietly runs uncapped is the worst way for a safety limit to fail. If `chain` is given, its
/// number of rotating and translating joints must equal the DOF, whether or not a cap is set, and
/// `tcp_max_linear_speed` is an error without it. The session copies what it needs from the
/// chain, so the caller may destroy the chain as soon as this returns.
///
/// @param chain Kinematics of the arm and whatever it carries, or NULL if the caller has none.
///
/// @param options Tensor map carrying the configuration keys above. Must not be NULL.
///
/// @param error_out On NULL return, receives a newly-allocated NUL-terminated diagnostic
///                  string the caller releases via `viam_trajex_string_destroy`. May be
///                  NULL if the caller does not need a diagnostic.
///
/// @return Newly-allocated session handle, or NULL on bad arguments, allocation failure,
///         or a caught exception during construction.
///
VIAM_TRAJEX_CAPI_API viam_trajex_totg_streaming_session_t* viam_trajex_totg_streaming_session_create(
    const viam_trajex_kinematics_chain_t* chain, const viam_trajex_tensor_map_t* options, const char** error_out);

///
/// Destroy a streaming session and release all owned resources.
///
/// @param session Session to destroy. NULL is a no-op.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_streaming_session_destroy(viam_trajex_totg_streaming_session_t* session);

///
/// How `viam_trajex_totg_streaming_session_extend` handled a batch.
///
/// A batch either builds the session's first trajectory, replaces the active trajectory
/// with one that incorporates it, or joins staged motion that follows the active trajectory
/// once it has been sampled through. The difference matters to a caller pacing its own
/// sends: a pivot is invisible to the arm, but a stage means the active trajectory runs to
/// its end, where the arm's velocity reaches zero before the staged motion begins.
///
/// The two values for the batch that starts staging distinguish the reasons a pivot was
/// refused. One says the call arrived after the point it needed to change had already been
/// handed out; the other says it arrived in time but carried less than one sample period of
/// motion. The remedies differ, so the values do too.
///
/// These correspond one-to-one with `viam::trajex::totg::streaming::session::extend_result::kinds`.
///
/// Append-only; existing integer values are stable across future additions.
///
typedef enum {                                                            // NOLINT(performance-enum-size)
    VIAM_TRAJEX_TOTG_STREAMING_SESSION_EXTEND_FIRST_BUILD = 0,            ///< Built the session's first trajectory
    VIAM_TRAJEX_TOTG_STREAMING_SESSION_EXTEND_PIVOT = 1,                  ///< Replaced the active trajectory; sampling continues unbroken
    VIAM_TRAJEX_TOTG_STREAMING_SESSION_EXTEND_STAGED_BRANCH_SAMPLED = 2,  ///< Staged; sampling had already passed the branch
    VIAM_TRAJEX_TOTG_STREAMING_SESSION_EXTEND_STAGED_UNSAMPLABLE = 3,     ///< Staged; less than one sample period of motion added
    VIAM_TRAJEX_TOTG_STREAMING_SESSION_EXTEND_STAGED_AGAIN = 4,           ///< Staged; session was already staging
    VIAM_TRAJEX_TOTG_STREAMING_SESSION_EXTEND_NOOP = 5,                   ///< Nothing beyond the seam waypoint; session unchanged
} viam_trajex_totg_streaming_session_extend_kind_t;

///
/// Add a waypoint batch to the session. The batch either pivots the active trajectory
/// (a smooth re-plan onto one that incorporates it) or stages to follow the active
/// trajectory. It can pivot only when the session is not staging and the point where the
/// batch changes the motion still lies ahead of the most recently emitted sample. Which
/// happened, and the timing behind it, is reported through the optional out parameters
/// below.
///
/// On the first call, the batch bootstraps the initial trajectory. On subsequent calls,
/// `batch[0]` must compare bit-exactly equal to the session's most recently stored
/// waypoint (the "seam" requirement); the seam is dropped before the remainder is
/// absorbed. Callers are responsible for deduplicating adjacent waypoints in the batch.
///
/// On a `-1` return only `error_out` is written. The reporting parameters are left as the
/// caller supplied them and must not be read, since a call that failed has no outcome to
/// describe.
///
/// ## Required inputs
///
/// | Key | Dtype | Shape | Meaning |
/// |-----|-------|-------|---------|
/// | `waypoints_rads` | F64 | `[n_waypoints, n_dof]` | Waypoint batch including seam |
///
/// @param session Session handle. Must not be NULL.
///
/// @param batch Tensor map carrying the waypoints batch. Must not be NULL and must not
///              alias any tensor map the caller is using elsewhere on this thread.
///
/// @param kind_out Receives how the batch was handled. May be NULL.
///
/// @param branch_slack_sec_out Receives, in seconds, the time between the most recently
///                              emitted sample and the branch, the point at which the
///                              trajectory that would incorporate the batch first differs
///                              from the active trajectory. A pivot is only possible while
///                              the branch is still ahead of sampling, so this is the
///                              margin the call had. Positive means it arrived that much
///                              ahead of the deadline; negative means sampling had already
///                              passed the branch, which forces a stage. Only the calls that
///                              decide between pivoting and staging report it, namely
///                              PIVOT, STAGED_BRANCH_SAMPLED and STAGED_UNSAMPLABLE; for
///                              the rest, NaN is written. May be NULL.
///
/// @param delta_total_duration_sec_out Receives, in seconds, how much the call changed
///                                     `viam_trajex_totg_streaming_session_remaining_total_duration_sec`,
///                                     which is how much it added to the motion the session
///                                     has yet to sample. It is zero for NOOP. Comparing this
///                                     against the interval between calls says whether the
///                                     caller is adding motion faster than sampling consumes
///                                     it. It can be negative, because a pivot's replacement
///                                     covers the shared part of the path faster than its
///                                     predecessor did. Always written on success. May be
///                                     NULL.
///
/// @param error_out On `-1` return, receives a newly-allocated diagnostic string the
///                  caller releases via `viam_trajex_string_destroy`. May be NULL.
///
/// @return 0 on success, -1 on bad arguments or any caught exception (seam mismatch,
///         DOF mismatch, a batch that cannot be built into the active trajectory or the
///         staged motion, etc.). The session is unchanged by a call that fails.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_totg_streaming_session_extend(viam_trajex_totg_streaming_session_t* session,
                                                                   const viam_trajex_tensor_map_t* batch,
                                                                   viam_trajex_totg_streaming_session_extend_kind_t* kind_out,
                                                                   double* branch_slack_sec_out,
                                                                   double* delta_total_duration_sec_out,
                                                                   const char** error_out);

///
/// Stop the session pivoting, so that every later `extend` stages its batch and reports
/// STAGED_AGAIN until the next rebase.
///
/// The cost of an `extend` grows with the motion added since staging last began, or since
/// the session started if it never has. Calling this starts that growth over, at the price
/// of the arm's velocity reaching zero at the end of the active trajectory before the staged
/// motion begins. After the rebase, `extend` pivots again.
///
/// Calling this while already staging has no effect, and neither does calling it before the
/// first `extend`, since the first batch always builds the first trajectory.
///
/// @param session Session handle. Must not be NULL.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_streaming_session_start_staging(viam_trajex_totg_streaming_session_t* session);

///
/// Pull up to `n` samples from the session, writing them into `outputs`. Any prior
/// contents of `outputs` are replaced. If the session is exhausted (no more samples
/// available), `outputs` will carry zero-length sample tensors.
///
/// If staged motion is waiting when the active trajectory reaches its end, the sample at
/// that instant comes from the staged motion. It has zero velocity, as the end of the
/// active trajectory would, but carries the acceleration the staged motion starts with
/// rather than zero.
///
/// ## Outputs
///
/// | Key | Dtype | Shape | Meaning |
/// |-----|-------|-------|---------|
/// | `sample_times_sec` | F64 | `[k]` | Sample timestamps in global time (`k <= n`) |
/// | `configurations_rads` | F64 | `[k, n_dof]` | Joint positions at each sample |
/// | `velocities_rads_per_sec` | F64 | `[k, n_dof]` | Joint velocities at each sample |
/// | `accelerations_rads_per_sec2` | F64 | `[k, n_dof]` | Joint accelerations at each sample |
///
/// @param session Session handle. Must not be NULL.
///
/// @param n Maximum number of samples to produce.
///
/// @param outputs Caller-allocated output tensor map. Contents replaced on success; left
///                unchanged on failure. Must not be NULL and must be distinct from any
///                input map.
///
/// @param error_out On `-1` return, receives a newly-allocated diagnostic string the
///                  caller releases via `viam_trajex_string_destroy`. May be NULL.
///
/// @return 0 on success, -1 on bad arguments or caught exception.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_totg_streaming_session_sample_next(viam_trajex_totg_streaming_session_t* session,
                                                                        size_t n,
                                                                        viam_trajex_tensor_map_t* outputs,
                                                                        const char** error_out);

///
/// Pull samples until the most recent sample's time is at least
/// `current_time + horizon_sec`, writing them into `outputs`. Returns fewer samples if
/// the session is exhausted. See `viam_trajex_totg_streaming_session_sample_next` for
/// the output schema.
///
/// @param session Session handle. Must not be NULL.
///
/// @param horizon_sec Minimum amount of trajectory time to advance before stopping.
///
/// @param outputs Caller-allocated output tensor map. Contents replaced on success.
///
/// @param error_out See `sample_next`.
///
/// @return 0 on success, -1 on bad arguments or caught exception.
///
VIAM_TRAJEX_CAPI_API int viam_trajex_totg_streaming_session_sample_at_least(viam_trajex_totg_streaming_session_t* session,
                                                                            double horizon_sec,
                                                                            viam_trajex_tensor_map_t* outputs,
                                                                            const char** error_out);

///
/// @name Session status accessors
///
/// Scalar getters for session state. These cannot fail given a non-NULL handle; the
/// session is either valid or its destruction has been called and using the handle
/// is undefined behavior. Passing NULL for `session` or for an output pointer is
/// undefined.
///
/// @{
///

///
/// Global time of the most recently emitted sample, or zero if no samples have been
/// emitted yet.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_streaming_session_current_time_sec(const viam_trajex_totg_streaming_session_t* session,
                                                                              double* out);

///
/// Cumulative count of trajectories the session has installed as active (first build +
/// each pivot + each rebase). Zero for a fresh session before the first `extend`.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_streaming_session_generation_count(const viam_trajex_totg_streaming_session_t* session,
                                                                              int64_t* out);

///
/// Nonzero iff the session has an active trajectory (any successful `extend` has
/// occurred). Zero iff fresh.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_streaming_session_has_active_trajectory(const viam_trajex_totg_streaming_session_t* session,
                                                                                   int* out);

///
/// Duration of the active trajectory in seconds. Returns zero if no active trajectory.
///
/// This is the trajectory's own length, measured from its own origin, and not a position
/// in the session's global time. Subtracting `viam_trajex_totg_streaming_session_current_time_sec`
/// from it therefore means nothing once the session has rebased at least once, since the
/// two are then expressed in different frames. Callers wanting the unsampled remainder
/// should use `viam_trajex_totg_streaming_session_remaining_active_duration_sec`.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_streaming_session_active_duration_sec(const viam_trajex_totg_streaming_session_t* session,
                                                                                 double* out);

///
/// Unsampled time left in the active trajectory, in seconds, or zero if there is none.
///
/// This counts only the active trajectory, not staged motion, so it drains toward zero
/// while batches are staged even though the session still has work queued, and jumps back
/// up when that work becomes active at the rebase. A caller pacing itself against this
/// number needs to know that. `viam_trajex_totg_streaming_session_remaining_total_duration_sec`
/// counts the staged motion too.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_streaming_session_remaining_active_duration_sec(
    const viam_trajex_totg_streaming_session_t* session, double* out);

///
/// Motion the session has yet to sample, in seconds, staged motion included, or zero if there
/// is none.
///
/// This is the end of the staged motion in global time, or of the active trajectory if
/// nothing is staged, less the time of the most recently emitted sample.
///
VIAM_TRAJEX_CAPI_API void viam_trajex_totg_streaming_session_remaining_total_duration_sec(
    const viam_trajex_totg_streaming_session_t* session, double* out);

/// @}

/// @}

#ifdef __cplusplus
}  // extern "C"
#endif

#pragma pop_macro("VIAM_TRAJEX_RESTRICT")
