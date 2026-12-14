import unittest

from nlp_preprocessing import preprocess_text


class TestNLP(unittest.TestCase):

    def test_normal_text(self):
        self.assertEqual(
            preprocess_text("Hello World"),
            ['hello', 'world']
        )

    def test_stop_words(self):
        self.assertEqual(
            preprocess_text("The cats are running"),
            ['cat', 'run']
        )

    def test_stemming(self):
        self.assertEqual(
            preprocess_text("Students are studying books"),
            ['student', 'studi', 'book']
        )

    def test_numbers(self):
        self.assertEqual(
            preprocess_text("123 Hello 456"),
            ['hello']
        )

    def test_special_characters(self):
        self.assertEqual(
            preprocess_text("Hello !!! World @#$"),
            ['hello', 'world']
        )

    def test_script_validation(self):
        self.assertEqual(
            preprocess_text("Hello नमस्ते World"),
            ['hello', 'world']
        )

    def test_empty_input(self):
        self.assertEqual(
            preprocess_text(""),
            []
        )

    def test_nlp_text(self):
        self.assertEqual(
            preprocess_text("Python is amazing"),
            ['python', 'amaz']
        )


if __name__ == "__main__":
    unittest.main()
