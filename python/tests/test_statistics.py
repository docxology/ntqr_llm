"""@author: Andrés Corrada-Emmanuel."""

# from ntqr import Labels
from ntqr.labels import Labels
from ntqr.statistics import AnswerKeyVariables, MClassifiersVariables

labels = ("ax", "by")
classifiers = ("ci", "cj")


def test_n1_r2_variables():
    vars = MClassifiersVariables(labels, classifiers[:1])


def test_answer_key_variables_labels_and_equality():
    labels_a = Labels(("a", "b"))
    labels_b = Labels(("a", "c"))
    akv_a = AnswerKeyVariables(labels_a)
    akv_b = AnswerKeyVariables(labels_b)

    assert akv_a.labels == labels_a
    assert akv_a == AnswerKeyVariables(labels_a)
    assert akv_a != akv_b
