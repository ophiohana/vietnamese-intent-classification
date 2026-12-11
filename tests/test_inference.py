
import unittest

from src.inference.predict_nb import NBClassifier
from src.inference.predict_svm import SVMClassifier
from src.inference.predict_ann import ANNClassifier


class TestModelInference(unittest.TestCase):

    def test_all_models(self):

        classifiers = [
            NBClassifier,
            SVMClassifier,
            ANNClassifier
        ]

        for classifier_class in classifiers:

            for version in ("original", "clean"):

                with self.subTest(
                    model=classifier_class.__name__,
                    version=version
                ):

                    classifier = classifier_class(version)

                    result = classifier.predict(
                        "Giá vé máy bay là bao nhiêu?"
                    )

                    self.assertIn(
                        result["predicted_intent"],
                        classifier.model.classes_
                        if hasattr(classifier.model, "classes_")
                        else classifier.encoder.classes_
                    )

                    self.assertEqual(
                        len(result["top_predictions"]),
                        3
                    )

                    with self.assertRaises(ValueError):
                        classifier.predict("   ")

                    with self.assertRaises(ValueError):
                        classifier.predict("zzzxxyyy999")

                    print(
                        classifier_class.__name__,
                        version,
                        result["predicted_intent"]
                    )


if __name__ == "__main__":
    unittest.main()
