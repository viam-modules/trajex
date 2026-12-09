//go:build !windows

package totg

/*
#cgo CFLAGS: -I${SRCDIR}/../artifacts/include

#include <viam/trajex/capi/capi.h>
*/
import "C"

import (
	"context"

	"github.com/pkg/errors"

	trajex "github.com/viam-modules/trajex/go"
	"github.com/viam-modules/trajex/go/kinematics"
)

// Trajectory is a Go-owned handle to a trajectory computed but not yet
// sampled. Sampling is a separate step, so the trajectory's time-optimal
// duration is known before choosing how to sample it, and it can be sampled
// any number of times. That is what allows trajectories planned for different
// arms to be made to finish together: sample each with the same
// KeyTargetDurationSec and KeyTrajectorySamplingFreqHz and they produce the
// same number of samples.
//
// Close must be called (typically via defer) to release the underlying C
// resource.
type Trajectory struct {
	handle *C.viam_trajex_totg_trajectory_t
}

// NewTrajectory computes a trajectory from the named-tensor inputs map without
// sampling it. The inputs are those of Generate other than the ones that
// control sampling: KeyTrajectorySamplingFreqHz and KeyTargetDurationSec are
// rejected, since they belong to Sample. See the trajex C ABI header for the
// full schema. The inputs map is only read during the call.
//
// NewTrajectory honors ctx as Generate does.
func NewTrajectory(ctx context.Context, inputs *trajex.TensorMap) (*Trajectory, error) {
	return newTrajectory(ctx, nil, inputs)
}

// NewTrajectoryWithKinematics behaves like NewTrajectory, but also takes a
// kinematic chain describing the arm, which is what allows inputs to carry
// limits such as KeyTCPMaxLinearSpeed. The requirements on the chain are those
// of GenerateWithKinematics, and it may likewise be released as soon as the
// call returns.
func NewTrajectoryWithKinematics(ctx context.Context, chain *kinematics.Chain, inputs *trajex.TensorMap) (*Trajectory, error) {
	// As in GenerateWithKinematics, a null chain would quietly become a call
	// without kinematics, which hides a mistake on the caller's part.
	chainHandle := (*C.viam_trajex_kinematics_chain_t)(chain.UnsafeHandle())
	if chainHandle == nil {
		return nil, errors.New("trajex/totg: NewTrajectoryWithKinematics requires a kinematic chain that is not nil and has not been released")
	}
	return newTrajectory(ctx, chainHandle, inputs)
}

func newTrajectory(ctx context.Context, chain *C.viam_trajex_kinematics_chain_t, inputs *trajex.TensorMap) (*Trajectory, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	inHandle := (*C.viam_trajex_tensor_map_t)(inputs.UnsafeHandle())
	var errOut *C.char
	h := C.viam_trajex_totg_trajectory_create(chain, inHandle, &errOut)
	if h == nil {
		msg := C.GoString(errOut)
		C.viam_trajex_string_destroy(errOut)
		return nil, errors.Errorf("trajex/totg: NewTrajectory failed: %s", msg)
	}
	// The trajectory was built, but the caller has stopped waiting for it.
	if err := ctx.Err(); err != nil {
		C.viam_trajex_totg_trajectory_destroy(h)
		return nil, err
	}
	return &Trajectory{handle: h}, nil
}

// Close releases the underlying C trajectory. Safe to call on a nil receiver
// and idempotent: subsequent calls are no-ops.
func (t *Trajectory) Close() {
	if t == nil || t.handle == nil {
		return
	}
	C.viam_trajex_totg_trajectory_destroy(t.handle)
	t.handle = nil
}

// DurationSec returns the trajectory's time-optimal duration in seconds.
//
// It is a float64 rather than a time.Duration so that it can be passed back as
// KeyTargetDurationSec exactly. Truncating it to whole nanoseconds would yield
// a target slightly shorter than the trajectory, which Sample rejects.
func (t *Trajectory) DurationSec() float64 {
	var out C.double
	C.viam_trajex_totg_trajectory_duration_sec(t.handle, &out)
	return float64(out)
}

// Sample samples the trajectory once per period of a fixed clock, writing the
// samples into outputs under the same keys Generate produces. The options map
// may carry KeyTrajectorySamplingFreqHz, defaulting to the rate Generate uses,
// and KeyTargetDurationSec, in seconds, to traverse the trajectory more slowly
// than its time-optimal duration. The duration is rounded up to a whole number
// of periods, the first sample lands on the first waypoint and the last on the
// last, and velocities and accelerations describe the motion as sampled. See
// the trajex C ABI header for the details.
//
// On failure, outputs is left unchanged. Sample honors ctx as Generate does.
func (t *Trajectory) Sample(ctx context.Context, options, outputs *trajex.TensorMap) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	optHandle := (*C.viam_trajex_tensor_map_t)(options.UnsafeHandle())
	outHandle := (*C.viam_trajex_tensor_map_t)(outputs.UnsafeHandle())
	var errOut *C.char
	rc := C.viam_trajex_totg_trajectory_sample(t.handle, optHandle, outHandle, &errOut)
	if rc != 0 {
		msg := C.GoString(errOut)
		C.viam_trajex_string_destroy(errOut)
		return errors.Errorf("trajex/totg: Sample failed: %s", msg)
	}
	return ctx.Err()
}
