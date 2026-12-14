from testbook import testbook


def test_split_dataset():
    with testbook("split.ipynb", execute=True) as tb:
        X = tb.value("X.tolist()")
        Y = tb.value("Y.tolist()")
        X_train = tb.value("X_train.tolist()")
        X_val = tb.value("X_val.tolist()")
        X_test = tb.value("X_test.tolist()")
        Y_train = tb.value("Y_train.tolist()")
        Y_val = tb.value("Y_val.tolist()")
        Y_test = tb.value("Y_test.tolist()")

        assert [len(X_train), len(X_val), len(X_test)] == [70, 20, 10]
        assert [len(Y_train), len(Y_val), len(Y_test)] == [70, 20, 10]

        split_X = [*X_train, *X_val, *X_test]
        split_Y = [*Y_train, *Y_val, *Y_test]
        split_samples = sorted(zip(map(tuple, split_X), split_Y))
        original_samples = sorted(zip(map(tuple, X), Y))
        assert split_samples == original_samples
