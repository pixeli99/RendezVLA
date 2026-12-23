import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.instruction_generator import InstructionGenerator


def test_task_without_object_names():
    task = {"task": "long_horizon", "objects": [], "containers": ["box"]}
    text = InstructionGenerator.generate_instruction(json.dumps(task))
    assert " the object and " in text and text.endswith(" the box.")


def test_named_object_is_used():
    text = InstructionGenerator.generate_instruction({"task": "pick", "objects": ["red can"]})
    assert text.endswith(" the red can.")
