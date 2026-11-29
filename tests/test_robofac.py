import importlib.util
import unittest

import numpy as np

try:
    if importlib.util.find_spec("h5py") is None:   # the adapter needs it; skip these tests without it
        raise ImportError("h5py")
    from robofac.adapter import parse_folder
    from robofac.benchmark import rule_answer
    from robofac.events import face_misalignment, gripper_intervals
    from robofac.kinematics import tcp_pose
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


class Phase:
    def __init__(self, phases):
        self.phases = phases


@unittest.skipUnless(AVAILABLE, "h5py not installed")
class RoboFACAdapterTests(unittest.TestCase):
    def test_folder_names_give_subtask_and_error(self):
        self.assertEqual(parse_folder("StackCube-v1/grasp_view0_gripper_error"), ("grasp", "Grasping error"))
        self.assertEqual(parse_folder("PushCube-v1/close_gripper_view0_close_late"), ("grasp", "Timing error"))
        self.assertEqual(parse_folder("PullCubeTool-v1/lower_tool_view0_position_offset"), ("place", "Position deviation"))
        self.assertEqual(parse_folder("PickCube-v1/view0"), (None, None))

    def test_face_misalignment_is_symmetric_modulo_90_degrees(self):
        self.assertAlmostEqual(face_misalignment(10, 0), 10)
        self.assertAlmostEqual(face_misalignment(80, 0), 10)
        self.assertAlmostEqual(face_misalignment(0, 90), 0)

    def test_gripper_intervals(self):
        width = np.array([0.08] * 5 + [0.07, 0.06, 0.05, 0.04, 0.04, 0.04] + [0.05, 0.06, 0.08, 0.08])
        closes, opens = gripper_intervals(width)
        self.assertEqual(closes, [(5, 9)])
        self.assertEqual(opens[0][0], 11)

    def test_forward_kinematics_zero_pose_height(self):
        state = np.zeros(31)
        state[3] = 1.0  # identity base orientation
        position, rotation = tcp_pose(state)
        # Zero joint angles: the arm points up; the tool tip sits about 1.03 m above the base, 8.8 cm forward.
        self.assertAlmostEqual(position[0], 0.088, places=3)
        self.assertAlmostEqual(position[2], 0.333 + 0.316 + 0.384 - 0.107 - 0.1034, places=3)

    def test_rule_answer_uses_the_first_failed_phase(self):
        run = Phase([{"phase": "reach", "outcome": "ok", "finding": ""},
                     {"phase": "grasp", "outcome": "failed", "finding": "loose grip: fingers did not squeeze the object"},
                     {"phase": "lift", "outcome": "failed", "finding": "object slipped out of the grip"}])
        self.assertEqual(rule_answer(run)["subtask"], "grasp")
        self.assertEqual(rule_answer(run)["error_type"], "Grasping error")



@unittest.skipUnless(AVAILABLE, "h5py not installed")
class ConsolidationTests(unittest.TestCase):
    def test_likely_cause_needs_support_and_a_clear_majority(self):
        from robofac.consolidate import likely_cause
        from tmem.semantic import Fact, SemanticMemory

        class FakeRun:
            task = "StackCube"
            phases = [{"phase": "reach", "outcome": "failed", "finding": "position offset at approach"}]

        semantic = SemanticMemory()
        semantic.add_fact(Fact("C1", "StackCube/reach/position offset at approach", "caused_by",
                               {"counts": [["grasp", "Position deviation", 10], ["reach", "Position deviation", 3]], "total": 13},
                               episodes=["a/p1"], support=13))
        self.assertEqual(likely_cause(semantic, FakeRun())[:2], ("grasp", "Position deviation"))
        weak = SemanticMemory()
        weak.add_fact(Fact("C1", "StackCube/reach/position offset at approach", "caused_by",
                           {"counts": [["grasp", "Position deviation", 5], ["reach", "Position deviation", 4]], "total": 9},
                           episodes=["a/p1"], support=9))
        self.assertIsNone(likely_cause(weak, FakeRun()))   # 5/9 is below the 60 percent share


class RealWorldHelperTests(unittest.TestCase):
    def test_label_maps_to_the_plan_step_it_names(self):
        from robofac.realworld import best_step
        steps = ["Reach for the cube on the table.", "Grasp the cube.", "Lift the cube.", "Put down the cube in the box."]
        self.assertEqual(best_step(steps, "Reach for the cube on the table."), steps[0])
        self.assertEqual(best_step(steps, "Put down the cube in the box."), steps[3])
        self.assertIsNone(best_step(steps, "Insert the spoon into the fork slot."))

    def test_frame_descriptions_become_timestamped_episodes(self):
        from tmem.memory import Query
        from robofac.realworld import build_memory
        runs = [{"run_id": "SO100-x-000001"}]
        captions = {"SO100-x-000001": [{"t": 0.0, "text": "Gripper open above the cube."}, {"t": 1.5, "text": "Gripper closed on nothing."}]}
        memory = build_memory(runs, captions)
        latest = memory.retrieve(Query(subject="SO100-x-000001", latest=True))[0]
        self.assertEqual(latest.id, "SO100-x-000001/f2")
        self.assertIn("At 1.5 s the camera saw", latest.observations[0].text)


class TrackedStateTests(unittest.TestCase):
    def test_rules_over_tracked_cube_motion(self):
        from robofac.realworld_state import diagnose
        run = {"plan_steps": ["Reach for the cube.", "Grasp the cube.", "Put down the cube in the box."],
               "error_options": ["Orientation deviation.", "Grasping error.", "Position deviation."]}
        base = {"target": "the box", "start_to_target": 4.0}
        carried = diagnose(run, {**base, "moved": 5.0, "to_target": 2.5})
        self.assertEqual((carried["subtask"], carried["error_type"]), ("Put down the cube in the box.", "Position deviation."))
        slipped = diagnose(run, {**base, "moved": 0.6, "to_target": 4.2})
        self.assertEqual((slipped["subtask"], slipped["error_type"]), ("Reach for the cube.", "Grasping error."))
        missed = diagnose(run, {**base, "moved": 0.02, "to_target": 4.0})
        self.assertEqual((missed["subtask"], missed["error_type"]), ("Reach for the cube.", "Position deviation."))

    def test_colour_masks_find_a_red_cube_and_ignore_a_thin_red_cable(self):
        from robofac.track import blob, largest, masks, solid
        frame = np.full((120, 160, 3), 80, dtype=np.uint8)      # grey mat
        frame[50:70, 60:80] = (220, 30, 30)                     # 20 x 20 red cube
        frame[10:12, 0:160] = (220, 30, 30)                     # 2-pixel red cable
        found = blob(largest(solid(masks(frame)["red"])))
        self.assertAlmostEqual(found[0], 69.5, delta=1.0)
        self.assertAlmostEqual(found[1], 59.5, delta=1.0)


if __name__ == "__main__":
    unittest.main()
