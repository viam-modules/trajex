//go:build !windows && cgo

// Package rdk turns RDK's kinematic models into trajex joints. It is the one
// place in this module that knows what an RDK model is; everything else
// describes kinematic chains. Lengths are in millimetres and angles in
// radians, as in RDK.
package rdk

import (
	"github.com/golang/geo/r3"
	"github.com/pkg/errors"
	"go.viam.com/rdk/referenceframe"
	"go.viam.com/rdk/spatialmath"

	"github.com/viam-modules/trajex/go/kinematics"
)

var errMovesNothing = errors.New("chain moves no joint, so the tool center point never moves and there is nothing to cap")

// JointsFromModel describes the chain from the base of m out to a tool center
// point as trajex joints for kinematics.NewChain, ending in a fixed joint.
// Joint limits stay m.DoF(), in the order the chain's joints take positions.
//
// tcp is the pose of the tool center point in the model's output frame, in
// millimetres, so a cap in metres per second is multiplied by 1000 first. Only
// the caller knows what is on the arm, so it is always given, and
// spatialmath.NewZeroPose() caps the end of the arm itself.
//
// Every input of m has to be a joint on the path to its output frame, in
// order, since the chain takes the model's positions as they are. A finger
// off the path and a model over a frame system of parts, which carries each
// part as one frame, are errors. A machine's chain comes from
// FrameSystem.ChainFrom and JointsFromChain.
func JointsFromModel(m referenceframe.Model, tcp spatialmath.Pose) ([]kinematics.Joint, error) {
	if m == nil {
		return nil, errors.New("trajex/rdk: model is nil")
	}
	chain, err := m.Chain()
	if err != nil {
		return nil, errors.Wrapf(err, "trajex/rdk: model %q", m.Name())
	}
	joints, inputs, err := jointsFromChain(chain, tcp)
	if err != nil {
		return nil, errors.Wrapf(err, "trajex/rdk: model %q", m.Name())
	}
	inOrder := len(inputs) == len(m.DoF())
	for i, input := range inputs {
		inOrder = inOrder && input == i
	}
	if !inOrder {
		return nil, errors.Errorf(
			"trajex/rdk: model %q takes %d positions, but the path to its output frame moves joints %v at positions %v, so positions meant for the model would drive the wrong joints",
			m.Name(), len(m.DoF()), movingNames(chain), inputs)
	}
	if len(inputs) == 0 {
		return nil, errors.Wrapf(errMovesNothing, "trajex/rdk: model %q", m.Name())
	}
	return joints, nil
}

// JointsFromChain describes a chain of RDK frames, as Model.Chain or
// FrameSystem.ChainFrom returns it, as trajex joints for kinematics.NewChain,
// ending in a fixed joint that carries tcp past the last frame. The second
// result says for each position of the chain which input feeds it, into the
// model's inputs or the vector the schema lays out, so a caller gathers a
// waypoint's positions through it.
//
// A joint that follows another and a moving frame that is neither revolute
// nor prismatic are errors, since trajex cannot drive them. So is a chain that
// moves no joint, which means the caller has the wrong frames in hand.
func JointsFromChain(chain []referenceframe.ChainFrame, tcp spatialmath.Pose) ([]kinematics.Joint, []int, error) {
	joints, inputs, err := jointsFromChain(chain, tcp)
	if err != nil {
		return nil, nil, errors.Wrap(err, "trajex/rdk")
	}
	if len(inputs) == 0 {
		return nil, nil, errors.Wrap(errMovesNothing, "trajex/rdk")
	}
	return joints, inputs, nil
}

// RDK keeps its joint frame types unexported and gives each its axis through
// one method, so these are what we assert to tell a joint's kind.
type (
	revolute interface {
		RotationAxis() r3.Vector
	}
	prismatic interface {
		TranslationAxis() r3.Vector
	}
)

func jointsFromChain(chain []referenceframe.ChainFrame, tcp spatialmath.Pose) ([]kinematics.Joint, []int, error) {
	if tcp == nil {
		return nil, nil, errors.New("tcp pose is nil; pass spatialmath.NewZeroPose() to cap the end of the chain itself")
	}

	// trajex attaches the fixed transform ahead of a joint to that joint as its
	// origin, whereas RDK models fixed transforms as frames of their own, so we
	// compose the static frames between two joints and hand the result to the second
	var joints []kinematics.Joint
	var inputs []int
	origin := spatialmath.NewZeroPose()
	for _, cf := range chain {
		name := cf.Frame.Name()
		dof := len(cf.Frame.DoF())
		if dof == 0 {
			pose, err := cf.Frame.Transform([]referenceframe.Input{})
			if err != nil {
				return nil, nil, errors.Wrapf(err, "frame %q", name)
			}
			origin = spatialmath.Compose(origin, pose)
			continue
		}
		if cf.Mimic != nil {
			return nil, nil, errors.Errorf("joint %q follows another joint, which trajex cannot express", name)
		}
		var joint func(xyz [3]float64, wxyz [4]float64, axis [3]float64) kinematics.Joint
		var axis r3.Vector
		switch f := cf.Frame.(type) {
		case revolute:
			joint, axis = kinematics.RotationalJoint, f.RotationAxis()
		case prismatic:
			joint, axis = kinematics.TranslationalJoint, f.TranslationAxis()
		default:
			return nil, nil, errors.Errorf(
				"frame %q takes %d positions and is neither a revolute nor a prismatic joint, which trajex cannot express", name, dof)
		}
		if dof != 1 {
			return nil, nil, errors.Errorf("frame %q has one axis but takes %d positions, which trajex cannot express", name, dof)
		}
		xyz, wxyz := components(origin)
		joints = append(joints, joint(xyz, wxyz, [3]float64{axis.X, axis.Y, axis.Z}))
		origin = spatialmath.NewZeroPose()
		inputs = append(inputs, cf.Offset)
	}

	// whatever follows the last joint and the tool center point make the final
	// fixed joint, added even when both are the identity so every chain has
	// the same shape
	xyz, wxyz := components(spatialmath.Compose(origin, tcp))
	return append(joints, kinematics.FixedJoint(xyz, wxyz)), inputs, nil
}

func movingNames(chain []referenceframe.ChainFrame) []string {
	var names []string
	for _, cf := range chain {
		if len(cf.Frame.DoF()) > 0 {
			names = append(names, cf.Frame.Name())
		}
	}
	return names
}

// components splits a pose into the translation and w, x, y, z quaternion
// that trajex takes as a joint's origin.
func components(p spatialmath.Pose) ([3]float64, [4]float64) {
	t := p.Point()
	q := p.Orientation().Quaternion()
	return [3]float64{t.X, t.Y, t.Z}, [4]float64{q.Real, q.Imag, q.Jmag, q.Kmag}
}
