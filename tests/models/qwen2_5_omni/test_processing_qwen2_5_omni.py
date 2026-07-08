# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
#
# Licensed under the Apache License, Version 2.0 (the "License"),
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import inspect
import unittest

import numpy as np
from huggingface_hub import hf_hub_download

from transformers import (
    Qwen2_5OmniProcessor,
)
from transformers.testing_utils import (
    require_av,
    require_librosa,
    require_torch,
    require_torchaudio,
    require_torchvision,
    require_vision,
)
from transformers.utils import is_torch_available

from ...test_processing_common import ProcessorTesterMixin, url_to_local_path


if is_torch_available():
    import torch


@require_vision
@require_torch
@require_torchaudio
@require_torchvision
class Qwen2_5OmniProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Qwen2_5OmniProcessor
    model_id = "Qwen/Qwen2.5-Omni-7B"

    video_unstructured_max_length = 690
    video_text_kwargs_max_length = 690
    video_text_kwargs_override_max_length = 690

    @classmethod
    def _setup_image_processor(cls):
        image_processor_class = cls._get_component_class_from_processor("image_processor")
        return image_processor_class.from_pretrained(
            cls.model_id, size={"shortest_edge": 28 * 28, "longest_edge": 56 * 56}
        )

    @classmethod
    def _setup_video_processor(cls):
        video_processor_class = cls._get_component_class_from_processor("video_processor")
        return video_processor_class.from_pretrained(
            cls.model_id, size={"shortest_edge": 12 * 12, "longest_edge": 28 * 28}
        )

    def prepare_audio_inputs(self, batch_size: int = 3):
        """This function prepares a list of numpy audios."""
        audio_inputs = [np.random.rand(160000) * 2 - 1] * batch_size
        return audio_inputs

    @require_torch
    def _test_apply_chat_template(
        self,
        modality: str,
        batch_size: int,
        return_tensors: str,
        input_name: str,
        processor_name: str,
        input_data: list[str],
    ):
        processor = self.get_processor()
        if processor.chat_template is None:
            self.skipTest("Processor has no chat template")

        if processor_name not in self.processor_class.get_attributes():
            self.skipTest(f"{processor_name} attribute not present in {self.processor_class}")

        batch_messages = [
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Describe this."}],
                },
            ]
        ] * batch_size

        # Test that jinja can be applied
        formatted_prompt = processor.apply_chat_template(batch_messages, add_generation_prompt=True, tokenize=False)
        self.assertEqual(len(formatted_prompt), batch_size)

        # Test that tokenizing with template and directly with `self.tokenizer` gives same output
        formatted_prompt_tokenized = processor.apply_chat_template(
            batch_messages, add_generation_prompt=True, tokenize=True, return_tensors=return_tensors
        )
        add_special_tokens = True
        if processor.tokenizer.bos_token is not None and formatted_prompt[0].startswith(processor.tokenizer.bos_token):
            add_special_tokens = False
        tok_output = processor.tokenizer(
            formatted_prompt, return_tensors=return_tensors, add_special_tokens=add_special_tokens
        )
        expected_output = tok_output.input_ids
        self.assertListEqual(expected_output.tolist(), formatted_prompt_tokenized.tolist())

        # Test that kwargs passed to processor's `__call__` are actually used
        tokenized_prompt_100 = processor.apply_chat_template(
            batch_messages,
            add_generation_prompt=True,
            tokenize=True,
            padding="max_length",
            truncation=True,
            return_tensors=return_tensors,
            max_length=100,
        )
        self.assertEqual(len(tokenized_prompt_100[0]), 100)

        # Test that `return_dict=True` returns text related inputs in the dict
        out_dict_text = processor.apply_chat_template(
            batch_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors=return_tensors,
        )
        self.assertTrue(all(key in out_dict_text for key in ["input_ids", "attention_mask"]))
        self.assertEqual(len(out_dict_text["input_ids"]), batch_size)
        self.assertEqual(len(out_dict_text["attention_mask"]), batch_size)

        # Test that with modality URLs and `return_dict=True`, we get modality inputs in the dict
        for idx, url in enumerate(input_data[:batch_size]):
            batch_messages[idx][0]["content"] = [batch_messages[idx][0]["content"][0], {"type": modality, "url": url}]

        out_dict = processor.apply_chat_template(
            batch_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors=return_tensors,
            num_frames=2,  # by default no more than 2 frames, otherwise too slow
        )
        input_name = getattr(self, input_name)
        self.assertTrue(input_name in out_dict)
        self.assertEqual(len(out_dict["input_ids"]), batch_size)
        self.assertEqual(len(out_dict["attention_mask"]), batch_size)

        if modality == "video":
            # qwen pixels don't scale with bs same way as other models, calculate expected video token count based on video_grid_thw
            expected_video_token_count = 0
            for thw in out_dict["video_grid_thw"]:
                expected_video_token_count += thw[0] * thw[1] * thw[2]
            mm_len = expected_video_token_count
        elif modality == "audio":
            mm_len = batch_size
        else:
            mm_len = batch_size * 1564
        self.assertEqual(len(out_dict[input_name]), mm_len)

        return_tensor_to_type = {"pt": torch.Tensor, "np": np.ndarray, None: list}
        for k in out_dict:
            self.assertIsInstance(out_dict[k], return_tensor_to_type[return_tensors])

    @require_av
    def test_apply_chat_template_video_frame_sampling(self):
        processor = self.get_processor()
        if processor.chat_template is None:
            self.skipTest("Processor has no chat template")

        signature = inspect.signature(processor.__call__)
        if "videos" not in {*signature.parameters.keys()} or (
            signature.parameters.get("videos") is not None
            and signature.parameters["videos"].annotation == inspect._empty
        ):
            self.skipTest("Processor doesn't accept videos at input")

        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is shown in this video?"},
                    ],
                },
            ]
        ]

        formatted_prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        self.assertEqual(len(formatted_prompt), 1)

        formatted_prompt_tokenized = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        expected_output = processor.tokenizer(formatted_prompt, return_tensors=None).input_ids
        self.assertListEqual(expected_output, formatted_prompt_tokenized)

        out_dict = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
        self.assertListEqual(list(out_dict.keys()), ["input_ids", "attention_mask"])

        # Add video URL for return dict and load with `num_frames` arg
        messages[0][0]["content"].append(
            {
                "type": "video",
                "url": url_to_local_path(
                    "https://huggingface.co/datasets/raushan-testing-hf/videos-test/resolve/main/tiny_video.mp4"
                ),
            }
        )
        num_frames = 3
        out_dict_with_video = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            num_frames=num_frames,
        )
        self.assertTrue(self.videos_input_name in out_dict_with_video)
        # Qwen pixel values are flattened, verify length matches video_grid_thw
        expected_video_tokens = sum(thw[0] * thw[1] * thw[2] for thw in out_dict_with_video["video_grid_thw"])
        self.assertEqual(len(out_dict_with_video[self.videos_input_name]), expected_video_tokens)

        # Load with `fps` arg
        fps = 1
        out_dict_with_video = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            fps=fps,
        )
        self.assertTrue(self.videos_input_name in out_dict_with_video)
        expected_video_tokens = sum(thw[0] * thw[1] * thw[2] for thw in out_dict_with_video["video_grid_thw"])
        self.assertEqual(len(out_dict_with_video[self.videos_input_name]), expected_video_tokens)

        # Load with `fps` and `num_frames` args, should raise an error
        with self.assertRaises(ValueError):
            out_dict_with_video = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                fps=fps,
                num_frames=num_frames,
            )

        # Load without any arg should load the whole video
        out_dict_with_video = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
        )
        self.assertTrue(self.videos_input_name in out_dict_with_video)
        expected_video_tokens = sum(thw[0] * thw[1] * thw[2] for thw in out_dict_with_video["video_grid_thw"])
        self.assertEqual(len(out_dict_with_video[self.videos_input_name]), expected_video_tokens)

        # Load video as a list of frames (i.e. images). NOTE: each frame should have same size
        # because we assume they come from one video
        messages[0][0]["content"][-1] = {
            "type": "video",
            "url": [
                url_to_local_path(
                    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/australia.jpg"
                ),
                url_to_local_path(
                    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/australia.jpg"
                ),
            ],
        }
        out_dict_with_video = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
        )
        self.assertTrue(self.videos_input_name in out_dict_with_video)
        expected_video_tokens = sum(thw[0] * thw[1] * thw[2] for thw in out_dict_with_video["video_grid_thw"])
        self.assertEqual(len(out_dict_with_video[self.videos_input_name]), expected_video_tokens)

        # When the inputs are frame URLs/paths we expect that those are already
        # sampled and will raise an error is asked to sample again.
        with self.assertRaisesRegex(
            ValueError, "Sampling frames from a list of images is not supported! Set `do_sample_frames=False`"
        ):
            out_dict_with_video = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                do_sample_frames=True,
            )

    @require_librosa
    @require_av
    def test_chat_template_audio_from_video(self):
        processor = self.get_processor()
        if processor.chat_template is None:
            self.skipTest("Processor has no chat template")

        signature = inspect.signature(processor.__call__)
        if "videos" not in {*signature.parameters.keys()} or (
            signature.parameters.get("videos") is not None
            and signature.parameters["videos"].annotation == inspect._empty
        ):
            self.skipTest(f"{self.processor_class} does not support video inputs")

        if "feature_extractor" not in self.processor_class.get_attributes():
            self.skipTest(f"feature_extractor attribute not present in {self.processor_class}")

        video_file_path = hf_hub_download(
            repo_id="raushan-testing-hf/videos-test", filename="sample_demo_1.mp4", repo_type="dataset"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "path": video_file_path},
                    {"type": "text", "text": "Which of these animals is making the sound?"},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "It is a cow."}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Tell me all about this animal."},
                ],
            },
        ]

        formatted_prompt = processor.apply_chat_template([messages], add_generation_prompt=True, tokenize=False)
        self.assertEqual(len(formatted_prompt), 1)  # batch size=1

        out_dict = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            load_audio_from_video=True,
        )
        self.assertTrue(self.audio_input_name in out_dict)
        self.assertTrue(self.videos_input_name in out_dict)

        # should always have input_ids and attention_mask
        self.assertEqual(len(out_dict["input_ids"]), 1)  # batch-size=1
        self.assertEqual(len(out_dict["attention_mask"]), 1)  # batch-size=1
        self.assertEqual(len(out_dict[self.audio_input_name]), 1)  # 1 audio in the conversation
        # Qwen pixel values are flattened, verify length matches video_grid_thw
        expected_video_tokens = sum(thw[0] * thw[1] * thw[2] for thw in out_dict["video_grid_thw"])
        self.assertEqual(len(out_dict[self.videos_input_name]), expected_video_tokens)  # 1 video in the conversation


@require_torch
@require_torchvision
class Qwen2_5OmniProcessorStreamingTest(unittest.TestCase):
    """Streaming (time-chunked) processing must reproduce the offline `__call__` outputs token by token.

    Components are built locally (tiny byte-level tokenizer), so these tests run without hub access.
    """

    specials = {
        "audio_token": "<|AUDIO|>",
        "image_token": "<|IMAGE|>",
        "video_token": "<|VIDEO|>",
        "vision_bos_token": "<|vision_bos|>",
        "vision_eos_token": "<|vision_eos|>",
        "audio_bos_token": "<|audio_bos|>",
        "audio_eos_token": "<|audio_eos|>",
    }
    size = {"shortest_edge": 28 * 28, "longest_edge": 56 * 56}

    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer, models, pre_tokenizers

        from transformers import Qwen2TokenizerFast, WhisperFeatureExtractor
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
        from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        tiny_bpe = Tokenizer(models.BPE(vocab={char: i for i, char in enumerate(alphabet)}, merges=[]))
        tiny_bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer = Qwen2TokenizerFast(tokenizer_object=tiny_bpe, extra_special_tokens=dict(cls.specials))
        tokenizer.add_special_tokens({"additional_special_tokens": list(cls.specials.values()) + ["<|fim_pad|>"]})
        cls.processor = Qwen2_5OmniProcessor(
            Qwen2VLImageProcessor(), Qwen2VLVideoProcessor(), WhisperFeatureExtractor(feature_size=128), tokenizer
        )

    def _make_audio(self, seconds, rng):
        audio = (rng.standard_normal(int(seconds * 16000)) * 0.1).astype(np.float32)
        # loudest sample first so the streaming (running) log-mel clamp equals the offline global clamp
        audio[0] = 1.0
        return audio

    def _make_frames(self, seconds, rng, fps=2.0):
        return rng.integers(0, 255, (int(seconds * fps), 64, 48, 3), dtype=np.uint8)

    def _offline(self, audio=None, videos=None, use_audio_in_video=False, **kwargs):
        if videos is not None:
            text = self.specials["vision_bos_token"] + self.specials["video_token"] + self.specials["vision_eos_token"]
        else:
            text = self.specials["audio_bos_token"] + self.specials["audio_token"] + self.specials["audio_eos_token"]
        return self.processor(
            text=text,
            audio=[audio] if audio is not None else None,
            videos=[videos] if videos is not None else None,
            use_audio_in_video=use_audio_in_video,
            size=self.size,
            do_sample_frames=False,
            **kwargs,
        )

    @staticmethod
    def _cat(chunks, key, axis):
        arrays = [np.asarray(chunk[key]) for chunk in chunks if key in chunk]
        return np.concatenate(arrays, axis=axis) if arrays else None

    def _real_mel(self, offline):
        num_real = int(np.asarray(offline["feature_attention_mask"]).sum())
        return np.asarray(offline["input_features"])[:, :, :num_real]

    def test_stream_av_matches_offline(self):
        rng = np.random.default_rng(0)
        audio = self._make_audio(4.4, rng)  # trailing partial chunk
        frames = self._make_frames(4.0, rng)  # video shorter than audio
        offline = self._offline(audio=audio, videos=frames, use_audio_in_video=True)

        state = self.processor.init_stream(use_audio_in_video=True, fps=2.0, size=self.size)
        chunks, frames_list, audio_pos, frame_pos, step = [], list(frames), 0, 0, 8000
        while audio_pos < len(audio) or frame_pos < len(frames_list):
            piece_audio = audio[audio_pos : audio_pos + step] if audio_pos < len(audio) else None
            piece_frames = frames_list[frame_pos : frame_pos + 1] if frame_pos < len(frames_list) else None
            audio_pos, frame_pos = audio_pos + step, frame_pos + 1
            final = audio_pos >= len(audio) and frame_pos >= len(frames_list)
            chunks.append(
                self.processor.process_stream_chunk(state, audio=piece_audio, videos=piece_frames, final=final)
            )
        chunks.append(self.processor.close_stream(state))

        stream_ids = [token for chunk in chunks for token in chunk["input_ids"][0]]
        self.assertEqual(stream_ids, list(offline["input_ids"][0]))
        self.assertTrue(np.array_equal(self._cat(chunks, "input_features", -1), self._real_mel(offline)))
        self.assertTrue(
            np.array_equal(self._cat(chunks, "pixel_values_videos", 0), np.asarray(offline["pixel_values_videos"]))
        )
        stream_grids = self._cat(chunks, "video_grid_thw", 0)
        offline_grid = np.asarray(offline["video_grid_thw"])
        self.assertEqual(int(stream_grids[:, 0].sum()), int(offline_grid[0, 0]))
        self.assertTrue((stream_grids[:, 1:] == offline_grid[0, 1:]).all())

    def test_stream_av_matches_offline_one_second_chunks(self):
        rng = np.random.default_rng(4)
        audio = self._make_audio(3.4, rng)  # trailing partial chunk
        frames = self._make_frames(3.0, rng)
        offline = self._offline(audio=audio, videos=frames, use_audio_in_video=True, seconds_per_chunk=1.0)

        state = self.processor.init_stream(use_audio_in_video=True, fps=2.0, seconds_per_chunk=1.0, size=self.size)
        chunks, frames_list, audio_pos, frame_pos, step = [], list(frames), 0, 0, 8000
        while audio_pos < len(audio) or frame_pos < len(frames_list):
            piece_audio = audio[audio_pos : audio_pos + step] if audio_pos < len(audio) else None
            piece_frames = frames_list[frame_pos : frame_pos + 1] if frame_pos < len(frames_list) else None
            audio_pos, frame_pos = audio_pos + step, frame_pos + 1
            final = audio_pos >= len(audio) and frame_pos >= len(frames_list)
            chunks.append(
                self.processor.process_stream_chunk(state, audio=piece_audio, videos=piece_frames, final=final)
            )
        chunks.append(self.processor.close_stream(state))

        self.assertEqual(state.tokens_per_chunk, 25)  # 1 s windows: 25 audio tokens / 100 mel frames per window
        self.assertGreaterEqual(state.windows_emitted, 4)
        stream_ids = [token for chunk in chunks for token in chunk["input_ids"][0]]
        self.assertEqual(stream_ids, list(offline["input_ids"][0]))
        self.assertTrue(np.array_equal(self._cat(chunks, "input_features", -1), self._real_mel(offline)))
        self.assertTrue(
            np.array_equal(self._cat(chunks, "pixel_values_videos", 0), np.asarray(offline["pixel_values_videos"]))
        )
        stream_grids = self._cat(chunks, "video_grid_thw", 0)
        offline_grid = np.asarray(offline["video_grid_thw"])
        self.assertEqual(int(stream_grids[:, 0].sum()), int(offline_grid[0, 0]))
        self.assertTrue((stream_grids[:, 1:] == offline_grid[0, 1:]).all())

    def test_stream_audio_only_matches_offline(self):
        rng = np.random.default_rng(1)
        audio = self._make_audio(5.3, rng)
        offline = self._offline(audio=audio)

        state = self.processor.init_stream(use_audio_in_video=False)
        chunks = []
        for start in range(0, len(audio), 8000):
            final = start + 8000 >= len(audio)
            chunks.append(self.processor.process_stream_chunk(state, audio=audio[start : start + 8000], final=final))
        chunks.append(self.processor.close_stream(state))

        stream_ids = [token for chunk in chunks for token in chunk["input_ids"][0]]
        self.assertEqual(stream_ids, list(offline["input_ids"][0]))
        self.assertTrue(np.array_equal(self._cat(chunks, "input_features", -1), self._real_mel(offline)))

    def test_stream_video_only_matches_offline(self):
        rng = np.random.default_rng(2)
        frames = self._make_frames(3.5, rng)  # 7 frames: odd, the final flush repeats the last frame
        offline = self._offline(videos=frames)

        state = self.processor.init_stream(use_audio_in_video=False, fps=2.0, size=self.size)
        chunks, frames_list = [], list(frames)
        for start in range(0, len(frames_list), 3):
            final = start + 3 >= len(frames_list)
            chunks.append(
                self.processor.process_stream_chunk(state, videos=frames_list[start : start + 3], final=final)
            )
        chunks.append(self.processor.close_stream(state))

        stream_ids = [token for chunk in chunks for token in chunk["input_ids"][0]]
        self.assertEqual(stream_ids, list(offline["input_ids"][0]))
        self.assertTrue(
            np.array_equal(self._cat(chunks, "pixel_values_videos", 0), np.asarray(offline["pixel_values_videos"]))
        )

    def test_build_duplex_sequence(self):
        rng = np.random.default_rng(3)
        audio = self._make_audio(4.0, rng)
        frames = self._make_frames(4.0, rng)
        tokenizer = self.processor.tokenizer

        duplex = self.processor.build_duplex_sequence(
            audio=audio,
            videos=frames,
            text_segments={0: "hi", 1: "ok"},
            prefix_text="sys",
            suffix_text="end",
            size=self.size,
        )
        input_ids, labels = list(duplex["input_ids"][0]), list(duplex["labels"][0])
        eow_id = tokenizer.convert_tokens_to_ids("<|fim_pad|>")

        # only the per-chunk assistant text and its closing token are supervised
        supervised = [token for token, label in zip(input_ids, labels) if label != -100]
        hi_ids = tokenizer("hi", add_special_tokens=False)["input_ids"]
        ok_ids = tokenizer("ok", add_special_tokens=False)["input_ids"]
        self.assertEqual(supervised, hi_ids + [eow_id] + ok_ids + [eow_id])

        # stripping the assistant slots yields exactly the offline media layout
        offline = self._offline(audio=audio, videos=frames, use_audio_in_video=True)
        prefix_len = len(tokenizer("sys", add_special_tokens=False)["input_ids"])
        suffix_len = len(tokenizer("end", add_special_tokens=False)["input_ids"])
        media_ids = [token for token, label in zip(input_ids, labels) if label == -100][prefix_len:-suffix_len]
        self.assertEqual(media_ids, list(offline["input_ids"][0]))

        # a single final call sees the complete audio, so the features are bit-identical to offline
        self.assertTrue(np.array_equal(np.asarray(duplex["input_features"]), self._real_mel(offline)))
        self.assertTrue(
            np.array_equal(np.asarray(duplex["pixel_values_videos"]), np.asarray(offline["pixel_values_videos"]))
        )

        # unknown chunk indices are rejected
        with self.assertRaises(ValueError):
            self.processor.build_duplex_sequence(audio=audio, videos=frames, text_segments={9: "late"}, size=self.size)
