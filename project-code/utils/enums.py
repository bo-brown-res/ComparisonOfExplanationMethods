from enum import Enum


class Tasks(Enum):
    BINARY = 1 # Output shape -> Batch x 1 x N_Classes(2)
    MULTICLASS = 2 # Output shape -> Batch x 1 x N_Classes
    REGRESSION = 3  # Output shape -> Batch x 1 x 1
    SEQUENCE_BINARY = 4 # Output shape -> Batch x Time x N_Classes(2)
    SEQUENCE_MULTICLASS = 5 # Output shape -> Batch x Time x N_Classes
    SEQUENCE_REGRESSION = 6 # Output shape -> Batch x Time x 1
    MULTILABEL_BINARY = 7 # Output shape -> Batch x N_Labels x 2

    @staticmethod
    def getNames():
        return [x.name for x in list(Tasks)]

    @staticmethod
    def REQUIRES_LABEL(x):
        return x in Tasks._REQUIRES_LABEL

    @staticmethod
    def IS_SEQUENCE(x):
        return x in Tasks._SEQUENCE_TASKS

    @staticmethod
    def IS_BINARY(x):
        return x in Tasks._BINARY_TASKS

    @staticmethod
    def IS_MULTICLASS(x):
        return x in Tasks._MULTICLASS_TASKS

    @staticmethod
    def IS_MULTILABEL(x):
        return x in Tasks._MULTILABEL_TASKS

    @staticmethod
    def IS_REGRESSION(x):
        return x in Tasks._REGRESSION_TASKS

# Define frozensets after class creation so they contain actual enum members
Tasks._REQUIRES_LABEL = frozenset({Tasks.BINARY, Tasks.MULTICLASS, Tasks.SEQUENCE_BINARY, Tasks.SEQUENCE_MULTICLASS, Tasks.MULTILABEL_BINARY})
Tasks._SEQUENCE_TASKS = frozenset({Tasks.SEQUENCE_BINARY, Tasks.SEQUENCE_MULTICLASS, Tasks.SEQUENCE_REGRESSION})
Tasks._BINARY_TASKS = frozenset({Tasks.BINARY, Tasks.SEQUENCE_BINARY, Tasks.MULTILABEL_BINARY})
Tasks._MULTICLASS_TASKS = frozenset({Tasks.MULTICLASS, Tasks.SEQUENCE_MULTICLASS})
Tasks._MULTILABEL_TASKS = frozenset({Tasks.MULTILABEL_BINARY})
Tasks._REGRESSION_TASKS = frozenset({Tasks.REGRESSION, Tasks.SEQUENCE_REGRESSION})


class ExplainSampling(Enum):
    BALANCE_90_10 = 1
    RANDOM = 2

    @staticmethod
    def getNames():
        return [x.name for x in list(ExplainSampling)]
