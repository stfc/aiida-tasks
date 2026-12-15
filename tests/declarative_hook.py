"""A hook module for tests/test_declarative_task.py."""

from aiida_tasks.task import Prediction


def predict(task, inputs, ctx):
    return Prediction(quantities={"calcjobs": 7.0})


def classify(task, node):
    return "partial"


def envelope_warnings(task, node):
    return [f"{task.id} hooked"]
