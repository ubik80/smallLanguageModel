import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from generate_random_text import generate_next_sentence
from terminal import generate_response


class GenerateNextSentenceTests(unittest.TestCase):
    def setUp(self):
        self.runtime = SimpleNamespace(tkn_to_idx={})
        self.sentences = ["A repeated sentence."]

    @patch("generate_random_text.generate_response")
    @patch("generate_random_text.build_encoder_sequence", return_value=[1, 2])
    @patch("generate_random_text.retrieve_context", return_value=([], []))
    def test_selects_first_new_sentence_from_response(
        self, retrieve_context, build_encoder_sequence, generate_response
    ):
        generate_response.return_value = (
            "A repeated sentence. A new sentence follows.",
            [],
        )

        result = generate_next_sentence(self.runtime, self.sentences)

        self.assertEqual(result, "A new sentence follows.")

    @patch("generate_random_text.generate_response", return_value=("A new sentence.", []))
    @patch("generate_random_text.build_encoder_sequence", return_value=[1, 2])
    @patch("generate_random_text.retrieve_context", return_value=([], []))
    def test_uses_latest_sentence_as_current_text(
        self, retrieve_context, build_encoder_sequence, generate_response
    ):
        generate_next_sentence(
            self.runtime, ["An earlier sentence.", "The current sentence."]
        )

        self.assertEqual(
            build_encoder_sequence.call_args.kwargs["current_text"],
            "The current sentence.",
        )


class GenerateResponseTests(unittest.TestCase):
    def test_eos_is_blocked_until_minimum_token_count(self):
        runtime = SimpleNamespace(
            pad_id=0,
            sos_id=1,
            unk_id=2,
            sep_id=3,
            eos_id=4,
            idx_to_tkn={},
            predict_step=lambda *_: _FakeLogits(),
        )
        forbidden_ids_by_step = []

        def sample_token(*, forbidden_ids, **kwargs):
            forbidden_ids_by_step.append(forbidden_ids)
            return 5 if runtime.eos_id in forbidden_ids else runtime.eos_id

        with (
            patch("terminal.sample_top_p", side_effect=sample_token),
            patch("terminal.decode_tokens", return_value="generated"),
            patch("terminal.tf.convert_to_tensor", side_effect=lambda value: value),
        ):
            response_text, response_ids = generate_response(
                runtime, [6], min_tokens=2
            )

        self.assertEqual(response_text, "generated")
        self.assertEqual(response_ids, [5, 5])
        self.assertIn(runtime.eos_id, forbidden_ids_by_step[0])
        self.assertIn(runtime.eos_id, forbidden_ids_by_step[1])
        self.assertNotIn(runtime.eos_id, forbidden_ids_by_step[2])


class _FakeLogits:
    def __getitem__(self, _):
        return self

    def numpy(self):
        return np.zeros(8)


if __name__ == "__main__":
    unittest.main()