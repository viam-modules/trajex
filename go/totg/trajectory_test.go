//go:build !windows && cgo

package totg_test

import (
	"context"
	"math"
	"strings"
	"testing"

	"go.viam.com/test"

	trajex "github.com/viam-modules/trajex/go"
	"github.com/viam-modules/trajex/go/totg"
)

// buildTrajectoryInputs constructs trajectory inputs for 2 DOF waypoints,
// without the sampling keys that NewTrajectory refuses. Caller must Close it.
func buildTrajectoryInputs(t *testing.T, waypoints []float64) *trajex.TensorMap {
	t.Helper()
	in, err := trajex.NewTensorMap()
	test.That(t, err, test.ShouldBeNil)
	test.That(t, in.InsertFloat64s(totg.KeyWaypointsRads, []uint64{uint64(len(waypoints) / 2), 2}, waypoints), test.ShouldBeNil)
	test.That(t, in.InsertFloat64s(totg.KeyVelocityLimitsRadsPerSec, []uint64{2}, []float64{1.0, 1.0}), test.ShouldBeNil)
	test.That(t, in.InsertFloat64s(totg.KeyAccelerationLimitsRadsPerSec2, []uint64{2}, []float64{1.0, 1.0}), test.ShouldBeNil)
	test.That(t, in.InsertScalarFloat64(totg.KeyPathToleranceDeltaRads, 0.1), test.ShouldBeNil)
	return in
}

var (
	longWaypoints  = []float64{0.0, 0.0, 1.0, 1.0, 2.0, 0.0}
	shortWaypoints = []float64{0.0, 0.0, 0.5, 0.2}
)

func newTrajectory(t *testing.T, waypoints []float64) *totg.Trajectory {
	t.Helper()
	in := buildTrajectoryInputs(t, waypoints)
	defer in.Close()
	traj, err := totg.NewTrajectory(context.Background(), in)
	test.That(t, err, test.ShouldBeNil)
	return traj
}

// durationSec returns traj's duration, failing the test if it cannot be read.
func durationSec(t *testing.T, traj *totg.Trajectory) float64 {
	t.Helper()
	d, err := traj.DurationSec()
	test.That(t, err, test.ShouldBeNil)
	return d
}

// sampleTimes samples traj at frequencyHz, over targetSec when it is positive,
// and returns the sample times.
func sampleTimes(t *testing.T, traj *totg.Trajectory, frequencyHz, targetSec float64) []float64 {
	t.Helper()
	opts, err := trajex.NewTensorMap()
	test.That(t, err, test.ShouldBeNil)
	defer opts.Close()
	test.That(t, opts.InsertScalarFloat64(totg.KeyTrajectorySamplingFreqHz, frequencyHz), test.ShouldBeNil)
	if targetSec > 0 {
		test.That(t, opts.InsertScalarFloat64(totg.KeyTargetDurationSec, targetSec), test.ShouldBeNil)
	}

	out, err := trajex.NewTensorMap()
	test.That(t, err, test.ShouldBeNil)
	defer out.Close()
	test.That(t, traj.Sample(context.Background(), opts, out), test.ShouldBeNil)

	_, times, ok, err := out.ViewFloat64s(totg.KeySampleTimesSec)
	test.That(t, err, test.ShouldBeNil)
	test.That(t, ok, test.ShouldBeTrue)
	return append([]float64(nil), times...)
}

func TestTrajectorySampleMatchesGenerate(t *testing.T) {
	in := buildMinimalInputs(t)
	defer in.Close()
	generated, err := trajex.NewTensorMap()
	test.That(t, err, test.ShouldBeNil)
	defer generated.Close()
	test.That(t, totg.Generate(context.Background(), in, generated), test.ShouldBeNil)

	// buildMinimalInputs uses the same waypoints and samples at 100 Hz.
	traj := newTrajectory(t, longWaypoints)
	defer traj.Close()

	_, want, ok, err := generated.ViewFloat64s(totg.KeySampleTimesSec)
	test.That(t, err, test.ShouldBeNil)
	test.That(t, ok, test.ShouldBeTrue)
	test.That(t, sampleTimes(t, traj, 100.0, 0), test.ShouldResemble, want)
}

func TestTrajectoriesSampledToACommonDurationFinishTogether(t *testing.T) {
	long := newTrajectory(t, longWaypoints)
	defer long.Close()
	short := newTrajectory(t, shortWaypoints)
	defer short.Close()
	test.That(t, durationSec(t, short), test.ShouldBeLessThan, durationSec(t, long))

	const frequencyHz = 100.0
	target := math.Max(durationSec(t, long), durationSec(t, short))
	longTimes := sampleTimes(t, long, frequencyHz, target)
	shortTimes := sampleTimes(t, short, frequencyHz, target)

	test.That(t, len(shortTimes), test.ShouldEqual, len(longTimes))
	test.That(t, shortTimes[len(shortTimes)-1], test.ShouldAlmostEqual, longTimes[len(longTimes)-1], 1e-9)
	for i, s := range shortTimes {
		test.That(t, s, test.ShouldAlmostEqual, float64(i)/frequencyHz, 1e-9)
	}
}

func TestNewTrajectoryRejectsSamplingKeys(t *testing.T) {
	for _, key := range []string{totg.KeyTrajectorySamplingFreqHz, totg.KeyTargetDurationSec} {
		t.Run(key, func(t *testing.T) {
			in := buildTrajectoryInputs(t, longWaypoints)
			defer in.Close()
			test.That(t, in.InsertScalarFloat64(key, 1.0), test.ShouldBeNil)

			traj, err := totg.NewTrajectory(context.Background(), in)
			test.That(t, traj, test.ShouldBeNil)
			test.That(t, err, test.ShouldNotBeNil)
			test.That(t, strings.Contains(err.Error(), "controls sampling"), test.ShouldBeTrue)
		})
	}
}

func TestTrajectorySampleRejectsATargetShorterThanTheTrajectory(t *testing.T) {
	traj := newTrajectory(t, longWaypoints)
	defer traj.Close()

	opts, err := trajex.NewTensorMap()
	test.That(t, err, test.ShouldBeNil)
	defer opts.Close()
	test.That(t, opts.InsertScalarFloat64(totg.KeyTrajectorySamplingFreqHz, 100.0), test.ShouldBeNil)
	test.That(t, opts.InsertScalarFloat64(totg.KeyTargetDurationSec, durationSec(t, traj)/2), test.ShouldBeNil)

	out, err := trajex.NewTensorMap()
	test.That(t, err, test.ShouldBeNil)
	defer out.Close()
	test.That(t, traj.Sample(context.Background(), opts, out), test.ShouldNotBeNil)
}

func TestTrajectoryContextAlreadyCancelled(t *testing.T) {
	in := buildTrajectoryInputs(t, longWaypoints)
	defer in.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	traj, err := totg.NewTrajectory(ctx, in)
	test.That(t, traj, test.ShouldBeNil)
	test.That(t, err, test.ShouldEqual, context.Canceled)
}

func TestTrajectoryCloseIsIdempotent(t *testing.T) {
	traj := newTrajectory(t, longWaypoints)
	traj.Close()
	traj.Close()

	var nilTrajectory *totg.Trajectory
	nilTrajectory.Close()
}

func TestTrajectoryDurationSecAfterCloseIsAnError(t *testing.T) {
	traj := newTrajectory(t, longWaypoints)
	traj.Close()
	_, err := traj.DurationSec()
	test.That(t, err, test.ShouldNotBeNil)

	var nilTrajectory *totg.Trajectory
	_, err = nilTrajectory.DurationSec()
	test.That(t, err, test.ShouldNotBeNil)
}

func TestGenerateAndSampleRequireARate(t *testing.T) {
	in := buildTrajectoryInputs(t, longWaypoints)
	defer in.Close()
	generated, err := trajex.NewTensorMap()
	test.That(t, err, test.ShouldBeNil)
	defer generated.Close()
	err = totg.Generate(context.Background(), in, generated)
	test.That(t, err, test.ShouldNotBeNil)
	test.That(t, strings.Contains(err.Error(), totg.KeyTrajectorySamplingFreqHz), test.ShouldBeTrue)

	traj := newTrajectory(t, longWaypoints)
	defer traj.Close()
	opts, err := trajex.NewTensorMap()
	test.That(t, err, test.ShouldBeNil)
	defer opts.Close()
	sampled, err := trajex.NewTensorMap()
	test.That(t, err, test.ShouldBeNil)
	defer sampled.Close()
	err = traj.Sample(context.Background(), opts, sampled)
	test.That(t, err, test.ShouldNotBeNil)
	test.That(t, strings.Contains(err.Error(), totg.KeyTrajectorySamplingFreqHz), test.ShouldBeTrue)
}
